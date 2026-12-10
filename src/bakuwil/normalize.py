"""Text normalisation for place names.

A :class:`Normalizer` is a small, configurable, picklable pipeline:

1. unicode folding (``é`` -> ``e``) and case folding
2. ordered substring / regex replacements (e.g. legacy spellings ``DJ`` -> ``J``)
3. punctuation removal (optionally digits too)
4. *whole-word* stopword removal (``KAB``, ``KOTA`` ... -- never inside ``KOTAWARINGIN``)
5. abbreviation expansion (``KEP`` -> ``KEPULAUAN``)
6. whitespace collapsing

Presets give sensible starting points; everything can be overridden.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping

import pandas as pd

# --------------------------------------------------------------------------- presets
_PRESETS: dict[str, dict[str, Any]] = {
    "none": dict(case=None, strip_accents=False, remove_punct=False),
    "basic": dict(),
    # Indonesian administrative names (BPS / Kemendagri style)
    "id_admin": dict(
        stopwords=[
            "PROVINSI", "PROV", "KABUPATEN", "KAB", "KOTA", "KOTAMADYA", "KOTA ADMINISTRASI",
            "KOTA ADM", "ADM", "ADMINISTRASI", "KECAMATAN", "KEC", "DISTRIK",
            "KELURAHAN", "KEL", "DESA", "DS",
        ],
        # removed words that still carry meaning: KAB. BOGOR vs KOTA BOGOR
        markers={"KABUPATEN": "KAB", "KAB": "KAB", "KOTA": "KOTA", "KOTAMADYA": "KOTA",
                 "KOTA ADMINISTRASI": "KOTA", "KOTA ADM": "KOTA", "ADM": "KOTA", "ADMINISTRASI": "KOTA",
                 "PROVINSI": "PROV", "PROV": "PROV", "KECAMATAN": "KEC", "KEC": "KEC", "DISTRIK": "KEC",
                 "KELURAHAN": "KEL", "KEL": "KEL", "DESA": "DESA", "DS": "DESA"},
        abbreviations={"KEP": "KEPULAUAN", "KEPL": "KEPULAUAN", "JABAR": "JAWA BARAT", "JATENG": "JAWA TENGAH",
                       "JATIM": "JAWA TIMUR", "DKI": "DKI", "DIY": "DI YOGYAKARTA", "NTB": "NUSA TENGGARA BARAT",
                       "NTT": "NUSA TENGGARA TIMUR", "SUMUT": "SUMATERA UTARA", "SUMBAR": "SUMATERA BARAT",
                       "SUMSEL": "SUMATERA SELATAN", "KALBAR": "KALIMANTAN BARAT", "KALTIM": "KALIMANTAN TIMUR",
                       "KALSEL": "KALIMANTAN SELATAN", "KALTENG": "KALIMANTAN TENGAH", "KALTARA": "KALIMANTAN UTARA",
                       "SULSEL": "SULAWESI SELATAN", "SULUT": "SULAWESI UTARA", "SULTENG": "SULAWESI TENGAH",
                       "SULTRA": "SULAWESI TENGGARA", "SULBAR": "SULAWESI BARAT", "BABEL": "KEPULAUAN BANGKA BELITUNG",
                       "KEPRI": "KEPULAUAN RIAU", "D I": "DI", "DAERAH ISTIMEWA": "DI"},
    ),
    # Indonesian legacy (pre-1972 / Dutch) spellings -> modern EYD spelling
    "id_legacy_spelling": dict(
        replacements=[("OE", "U"), ("DJ", "J"), ("TJ", "C"), ("SJ", "SY"), ("NJ", "NY"), ("CH", "KH")],
    ),
    # Generic English-speaking admin words
    "en_admin": dict(
        stopwords=["PROVINCE", "STATE", "COUNTY", "DISTRICT", "MUNICIPALITY", "CITY OF", "CITY", "TOWN",
                   "TOWNSHIP", "VILLAGE", "REGION", "PARISH", "BOROUGH", "OF"],
        markers={"COUNTY": "COUNTY", "CITY": "CITY", "CITY OF": "CITY", "TOWN": "TOWN", "TOWNSHIP": "TOWN",
                 "VILLAGE": "VILLAGE", "STATE": "STATE", "PROVINCE": "STATE", "DISTRICT": "DISTRICT",
                 "MUNICIPALITY": "CITY", "BOROUGH": "BOROUGH", "PARISH": "PARISH"},
        abbreviations={"ST": "SAINT", "MT": "MOUNT", "FT": "FORT", "N": "NORTH", "S": "SOUTH", "E": "EAST", "W": "WEST"},
    ),
}


@dataclass
class Normalizer:
    """Configurable place-name normaliser.

    Parameters
    ----------
    case : ``"upper"`` | ``"lower"`` | None
    strip_accents : fold unicode accents to ASCII.
    replacements : ordered ``(old, new)`` pairs applied as plain substring replacements after
        case folding, or ``(pattern, repl, "re")`` triples for regular expressions.
    remove_punct : replace punctuation with spaces.
    keep_digits : keep 0-9 (set False to mimic "letters only").
    stopwords : words/phrases removed as *whole words* (multi-word phrases allowed).
    abbreviations : whole-word expansions applied before stopword removal.
    markers : ``{stopword: class}`` -- stopwords that still distinguish regions of the same
        name (``KAB. BOGOR`` vs ``KOTA BOGOR``). They are removed for scoring like other
        stopwords, but when several regions tie, a candidate sharing the query's marker
        class wins (see :meth:`markers_of`).
    """

    case: str | None = "upper"
    strip_accents: bool = True
    replacements: list[tuple] = field(default_factory=list)
    remove_punct: bool = True
    keep_digits: bool = True
    stopwords: list[str] = field(default_factory=list)
    abbreviations: dict[str, str] = field(default_factory=dict)
    markers: dict[str, str] = field(default_factory=dict)
    collapse_whitespace: bool = True

    def __post_init__(self) -> None:
        self._compile()

    # ------------------------------------------------------------------ construction
    @classmethod
    def preset(cls, *names: str, **overrides: Any) -> "Normalizer":
        """Build from one or more presets (merged left-to-right) plus overrides.

        ``Normalizer.preset("id_admin", "id_legacy_spelling", extra_stopwords=["GAMPONG"])``
        """
        cfg: dict[str, Any] = {}
        for n in names or ("basic",):
            if n not in _PRESETS:
                raise ValueError(f"Unknown preset {n!r}. Available: {sorted(_PRESETS)}")
            for k, v in _PRESETS[n].items():
                if isinstance(v, list):
                    cfg[k] = list(cfg.get(k, [])) + list(v)
                elif isinstance(v, dict):
                    cfg[k] = {**cfg.get(k, {}), **v}
                else:
                    cfg[k] = v
        extra_sw = overrides.pop("extra_stopwords", None)
        extra_ab = overrides.pop("extra_abbreviations", None)
        extra_rep = overrides.pop("extra_replacements", None)
        cfg.update(overrides)
        if extra_sw:
            cfg["stopwords"] = list(cfg.get("stopwords", [])) + list(extra_sw)
        if extra_ab:
            cfg["abbreviations"] = {**cfg.get("abbreviations", {}), **dict(extra_ab)}
        if extra_rep:
            cfg["replacements"] = list(cfg.get("replacements", [])) + [tuple(r) for r in extra_rep]
        return cls(**cfg)

    @staticmethod
    def presets() -> list[str]:
        return sorted(_PRESETS)

    @classmethod
    def from_config(cls, cfg: "Normalizer | Mapping[str, Any] | str | None") -> "Normalizer":
        if cfg is None:
            return cls()
        if isinstance(cfg, Normalizer):
            return cfg
        if isinstance(cfg, str):
            return cls.preset(*[p.strip() for p in cfg.split("+")])
        cfg = dict(cfg)
        presets = cfg.pop("preset", None) or cfg.pop("presets", None)
        if presets:
            if isinstance(presets, str):
                presets = [presets]
            return cls.preset(*presets, **cfg)
        return cls(**cfg)

    def with_(self, **changes: Any) -> "Normalizer":
        return replace(self, **changes)

    # ------------------------------------------------------------------ core
    def _fold(self, s: str) -> str:
        if self.case == "upper":
            return s.upper()
        if self.case == "lower":
            return s.lower()
        return s

    def _compile(self) -> None:
        self._reps = []
        for r in self.replacements:
            r = tuple(r)
            if len(r) == 3 and r[2] == "re":
                self._reps.append((re.compile(r[0], re.IGNORECASE), r[1], True))
            else:
                self._reps.append((self._fold(str(r[0])), self._fold(str(r[1])), False))
        if self.abbreviations:
            abbr = {self._fold(k): self._fold(v) for k, v in self.abbreviations.items()}
            keys = sorted(abbr, key=len, reverse=True)
            self._abbr_map = abbr
            self._abbr_re = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, keys)) + r")(?!\w)")
        else:
            self._abbr_re = None
        if self.stopwords:
            sw = sorted({self._fold(w) for w in self.stopwords}, key=len, reverse=True)
            self._sw_re = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(w).replace(r"\ ", r"\s+") for w in sw) + r")(?!\w)")
        else:
            self._sw_re = None
        if self.markers:
            mk = {self._fold(k): v for k, v in self.markers.items()}
            keys = sorted(mk, key=len, reverse=True)
            self._mk_map = {" ".join(k.split()): v for k, v in mk.items()}
            self._mk_re = re.compile(r"(?<!\w)(" + "|".join(re.escape(k).replace(r"\ ", r"\s+") for k in keys) + r")(?!\w)")
        else:
            self._mk_re = None
        self._punct_re = re.compile(r"[^\w\s]" if self.keep_digits else r"[^A-Za-z\s]", re.UNICODE)

    def __setstate__(self, state):  # keep picklable for multiprocessing
        self.__dict__.update(state)
        self._compile()

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def __call__(self, text: Any) -> str:
        return self.normalize(text)

    def _pre(self, text: Any) -> str:
        """Everything except stopword removal."""
        if text is None or (isinstance(text, float) and pd.isna(text)):
            return ""
        s = str(text)
        if self.strip_accents:
            s = unicodedata.normalize("NFKD", s)
            s = "".join(c for c in s if not unicodedata.combining(c))
        s = self._fold(s)
        for old, new, is_re in self._reps:
            s = old.sub(new, s) if is_re else s.replace(old, new)
        if self.remove_punct:
            s = self._punct_re.sub(" ", s).replace("_", " ")
            if not self.keep_digits:
                s = re.sub(r"\d", " ", s)
        if self.collapse_whitespace:
            s = " ".join(s.split())
        if self._abbr_re is not None:
            s = self._abbr_re.sub(lambda m: self._abbr_map[m.group(1)], s)
        return s

    def normalize(self, text: Any, keep_if_empty: bool = True) -> str:
        """Normalise one value. If stopword removal would leave nothing, the unstripped text is
        kept when ``keep_if_empty`` (right for reference names: a village called "KOTA"), or
        ``""`` is returned (right for queries: "Kota" alone says nothing about the place)."""
        s = self._pre(text)
        if self._sw_re is not None:
            stripped = self._sw_re.sub(" ", s)
            if stripped.strip():
                s = stripped
            elif not keep_if_empty:
                return ""
        if self.collapse_whitespace:
            s = " ".join(s.split())
        return s

    def markers_of(self, text: Any) -> str:
        """Marker classes present in ``text`` as a sorted, comma-joined string ("" if none).

        ``Normalizer.preset("id_admin").markers_of("Kab. Bogor") -> "KAB"``
        """
        if self._mk_re is None:
            return ""
        s = self._pre(text)
        found = {self._mk_map.get(" ".join(m.split()), "") for m in self._mk_re.findall(s)}
        found.discard("")
        return ",".join(sorted(found))

    def normalize_series(self, values: Iterable[Any], keep_if_empty: bool = True) -> pd.Series:
        """Normalise many values, computing each distinct value once."""
        return self._map_series(values, lambda v: self.normalize(v, keep_if_empty))

    def markers_series(self, values: Iterable[Any]) -> pd.Series:
        return self._map_series(values, self.markers_of)

    @staticmethod
    def _map_series(values: Iterable[Any], fn) -> pd.Series:
        ser = values if isinstance(values, pd.Series) else pd.Series(list(values))
        ser = ser.astype(object)
        uniq = pd.unique(ser)
        mapping = {u: fn(u) for u in uniq if not (isinstance(u, float) and pd.isna(u)) and u is not None}
        return ser.map(mapping).fillna("").astype(object)


def normalize(text: Any, preset: str = "basic") -> str:
    """Convenience one-off normalisation."""
    return Normalizer.preset(preset).normalize(text)
