"""Client for the public BPS "kode relasi" service (https://sig.bps.go.id/kode-relasi).

It bridges BPS region codes with Kemendagri (PUM) codes per period, for province (``prov``),
regency (``kab``), district (``kec``) and village (``desa``) level. The result is a plain
table you can use as a :class:`~bakuwil.Reference` or to translate codes.

Notes
-----
* Kemendagri codes are returned in their dotted form (``11.09.07.2008``). For regencies the
  service sometimes drops a trailing zero (``11.1`` for ``11.10``); it is repaired here.
  ``kode_dagri`` holds the repaired dotted code, ``kode_dagri_flat`` the same without dots.
* Fetching every village means one request per district (~7,300). Responses are cached on
  disk (``cache_dir``) and requests are rate-limited; please keep the defaults polite.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .._utils import RateLimiter, logger

BASE_URL = "https://sig.bps.go.id/api/v1/kode-relasi"
LEVELS = ("prov", "kab", "kec", "desa")
_ENDPOINT = {"prov": "provinces", "kab": "regencies", "kec": "districts", "desa": "villages"}
_SEG_WIDTH = (2, 2, 2, 4)
_LEVEL_ALIASES = {
    "provinsi": "prov", "province": "prov", "provinces": "prov", "prov": "prov",
    "kabupaten": "kab", "kabkota": "kab", "regency": "kab", "regencies": "kab", "kab": "kab",
    "kecamatan": "kec", "district": "kec", "districts": "kec", "kec": "kec",
    "desa": "desa", "kelurahan": "desa", "village": "desa", "villages": "desa",
}


def _level(level: str) -> str:
    try:
        return _LEVEL_ALIASES[level.lower()]
    except KeyError:
        raise ValueError(f"Unknown level {level!r}; use one of {LEVELS}") from None


def fix_dagri_code(code: Any, level: str) -> str | None:
    """Repair and canonicalise a Kemendagri code to dotted form (``11.10``, ``11.09.07.2008``).

    Handles the float-style truncation (``"11.1"`` -> ``"11.10"``) and undotted codes from
    older periods (``"1110"`` -> ``"11.10"``).
    """
    if code is None or (isinstance(code, float) and pd.isna(code)):
        return None
    s = str(code).strip()
    if not s:
        return None
    lvl = LEVELS.index(_level(level))
    if "." not in s:
        segs, i = [], 0
        for w in _SEG_WIDTH[: lvl + 1]:
            segs.append(s[i : i + w])
            i += w
        segs = [x for x in segs if x]
    else:
        segs = s.split(".")
    out = []
    for k, seg in enumerate(segs):
        w = _SEG_WIDTH[k] if k < len(_SEG_WIDTH) else len(seg)
        if len(seg) < w:
            # a trailing segment that lost zeros (float formatting) -> pad right; otherwise left
            seg = seg.ljust(w, "0") if k == len(segs) - 1 and k == 1 else seg.zfill(w)
        out.append(seg)
    return ".".join(out)


class BPSKodeRelasi:
    """BPS <-> Kemendagri region code bridging.

    Parameters
    ----------
    periode_bps : BPS period, e.g. ``"2025_1"`` (see :meth:`periods`).
    periode_dagri : Kemendagri period, e.g. ``"2025"`` (the API calls it ``periode_pum``).
    cache_dir : directory for cached JSON responses (``None`` = no disk cache).
    min_interval : seconds between requests (default 0.2).
    max_workers : parallel requests (default 4).
    """

    def __init__(self, periode_bps: str = "2025_1", periode_dagri: str = "2025",
                 cache_dir: str | os.PathLike | None = "~/.cache/bakuwil/bps",
                 min_interval: float = 0.2, max_workers: int = 4, timeout: float = 30.0,
                 base_url: str = BASE_URL, user_agent: str | None = None):
        self.periode_bps = str(periode_bps)
        self.periode_dagri = str(periode_dagri)
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(os.path.expanduser(cache_dir)) if cache_dir else None
        self.limiter = RateLimiter(min_interval)
        self.max_workers = max(1, int(max_workers))
        self.timeout = timeout
        s = requests.Session()
        retry = Retry(total=5, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))
        s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=max(10, self.max_workers)))
        from .. import __version__

        s.headers.update({"Accept": "application/json",
                          "User-Agent": user_agent or f"bakuwil/{__version__} (+https://pypi.org/project/bakuwil/)"})
        self.session = s

    # ------------------------------------------------------------------ raw requests
    def _get(self, path: str, params: dict | None = None, use_cache: bool = True) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        key = hashlib.sha1(json.dumps([url, params or {}], sort_keys=True).encode()).hexdigest()
        cpath = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if use_cache and cpath is not None and cpath.exists():
            return json.loads(cpath.read_text(encoding="utf-8"))
        self.limiter.wait()
        r = self.session.get(url, params=params, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        if cpath is not None:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data

    def _period_params(self) -> dict[str, str]:
        return {"periode_bps": self.periode_bps, "periode_pum": self.periode_dagri}

    def periods(self, use_cache: bool = False) -> pd.DataFrame:
        """Available (periode_bps, periode_dagri) combinations."""
        rows = self._get("period-mapping", use_cache=use_cache)
        df = pd.DataFrame([{"periode_bps": r.get("periode_bps"), "periode_dagri": r.get("periode_kl"),
                            "bridging": (r.get("bridging") or {}).get("nama_bridging")} for r in rows])
        return df

    def children(self, level: str, parent: str | None = None) -> pd.DataFrame:
        """Rows of one level under ``parent`` (BPS code of the parent; none for provinces)."""
        lvl = _level(level)
        if lvl != "prov" and not parent:
            raise ValueError(f"level {lvl!r} needs a parent BPS code")
        path = _ENDPOINT[lvl] + (f"/{parent}" if lvl != "prov" else "")
        df = pd.DataFrame(self._get(path, self._period_params()))
        return self._tidy(df, lvl)

    def provinces(self) -> pd.DataFrame:
        return self.children("prov")

    def regencies(self, prov_code: str) -> pd.DataFrame:
        return self.children("kab", prov_code)

    def districts(self, kab_code: str) -> pd.DataFrame:
        return self.children("kec", kab_code)

    def villages(self, kec_code: str) -> pd.DataFrame:
        return self.children("desa", kec_code)

    @staticmethod
    def _tidy(df: pd.DataFrame, lvl: str) -> pd.DataFrame:
        cols = ["kode_bps", "nama_bps", "kode_dagri", "kode_dagri_flat", "nama_dagri", "level", "periode_bps", "periode_dagri"]
        if df.empty:
            return pd.DataFrame(columns=cols)
        df = df.rename(columns={"kode_pum": "kode_dagri_raw", "nama_pum": "nama_dagri", "periode_pum": "periode_dagri"})
        df["kode_dagri"] = [fix_dagri_code(c, lvl) for c in df.get("kode_dagri_raw", pd.Series([None] * len(df)))]
        df["kode_dagri_flat"] = df["kode_dagri"].str.replace(".", "", regex=False)
        df["level"] = lvl
        df["kode_bps"] = df["kode_bps"].astype(str)
        return df[[c for c in cols if c in df.columns] + (["kode_dagri_raw"] if "kode_dagri_raw" in df else [])]

    # ------------------------------------------------------------------ bulk
    def _fan_out(self, level: str, parents: Sequence[str], desc: str) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        errors: list[tuple[str, str]] = []
        from tqdm.auto import tqdm

        with ThreadPoolExecutor(self.max_workers) as ex:
            futs = {ex.submit(self.children, level, p): p for p in parents}
            for f in tqdm(as_completed(futs), total=len(futs), desc=desc, unit="req"):
                try:
                    frames.append(f.result())
                except Exception as exc:  # noqa: BLE001
                    errors.append((futs[f], str(exc)))
        if errors:
            logger.warning("BPS: %d %s requests failed (first: %s). Re-run to retry; successes are cached.",
                           len(errors), level, errors[0])
        frames = [f for f in frames if not f.empty]
        if not frames:
            return self._tidy(pd.DataFrame(), level)
        return pd.concat(frames, ignore_index=True).sort_values("kode_bps", kind="stable").reset_index(drop=True)

    def fetch(self, level: str = "desa", parents: str | Iterable[str] | None = None, wide: bool = True) -> pd.DataFrame:
        """Fetch every region down to ``level``.

        Parameters
        ----------
        level : ``prov`` | ``kab`` | ``kec`` | ``desa`` (aliases like ``kecamatan`` work).
        parents : restrict to these BPS codes (any level above ``level``), e.g. ``"11"`` or
            ``["3201", "3202"]``.
        wide : return one row per region of ``level`` with parent columns
            (``kode_prov_bps``, ``nama_prov_bps``, ``kode_prov_dagri`` ...). With ``wide=False``
            a long table of every level is returned.
        """
        target = LEVELS.index(_level(level))
        if isinstance(parents, str):
            parents = [parents]
        parents = [str(p) for p in parents] if parents else None

        prov = self.provinces()
        if parents:
            prov = prov[prov["kode_bps"].isin({p[:2] for p in parents})]
        levels = {"prov": prov}
        current = prov
        for li in range(1, target + 1):
            lvl = LEVELS[li]
            par_codes = current["kode_bps"].tolist()
            df = self._fan_out(lvl, par_codes, desc=f"BPS {lvl}")
            if parents:
                width = {"kab": 4, "kec": 7, "desa": 10}[lvl]
                keep = [p for p in parents if len(p) >= width]
                if keep:
                    df = df[df["kode_bps"].map(lambda c: any(c.startswith(p[:width]) or p.startswith(c) for p in keep))]
            levels[lvl] = df
            current = df

        if not wide:
            return pd.concat([levels[l] for l in LEVELS[: target + 1]], ignore_index=True)
        return self._widen(levels, LEVELS[target])

    @staticmethod
    def _widen(levels: dict[str, pd.DataFrame], target: str) -> pd.DataFrame:
        width = {"prov": 2, "kab": 4, "kec": 7, "desa": 10}
        base = levels[target].copy()
        out = pd.DataFrame({
            f"kode_{target}_bps": base["kode_bps"].values,
            f"nama_{target}_bps": base["nama_bps"].values,
            f"kode_{target}_dagri": base["kode_dagri"].values,
            f"kode_{target}_dagri_flat": base["kode_dagri_flat"].values,
            f"nama_{target}_dagri": base["nama_dagri"].values,
        })
        for lvl in LEVELS[: LEVELS.index(target)]:
            par = levels[lvl].drop_duplicates("kode_bps").set_index("kode_bps")
            key = out[f"kode_{target}_bps"].str[: width[lvl]]
            out[f"kode_{lvl}_bps"] = key.values
            out[f"nama_{lvl}_bps"] = key.map(par["nama_bps"]).values
            out[f"kode_{lvl}_dagri"] = key.map(par["kode_dagri"]).values
            out[f"nama_{lvl}_dagri"] = key.map(par["nama_dagri"]).values
        order = []
        for lvl in LEVELS[: LEVELS.index(target) + 1]:
            order += [c for c in out.columns if c.startswith(f"kode_{lvl}_") or c.startswith(f"nama_{lvl}_")]
        out = out[order]
        out["periode_bps"] = base["periode_bps"].values if "periode_bps" in base else None
        out["periode_dagri"] = base["periode_dagri"].values if "periode_dagri" in base else None
        return out

    def to_reference(self, level: str = "desa", parents: str | Iterable[str] | None = None,
                     names: str = "both", normalizer: Any = "id_admin", **kwargs: Any):
        """Fetch and wrap as a :class:`~bakuwil.Reference` keyed on the BPS code.

        ``names``: ``"bps"``, ``"dagri"`` or ``"both"`` (Kemendagri names become aliases).
        """
        from ..reference import Reference

        lvl = _level(level)
        df = self.fetch(lvl, parents=parents, wide=True)
        name_col = f"nama_{lvl}_bps" if names in ("bps", "both") else f"nama_{lvl}_dagri"
        aliases = [f"nama_{lvl}_dagri"] if names == "both" else []
        return Reference(df, name_col=name_col, code_col=f"kode_{lvl}_bps", alias_cols=aliases,
                         normalizer=normalizer, label=f"bps_{lvl}_{self.periode_bps}", **kwargs)
