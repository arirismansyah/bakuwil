"""Reverse geocoding: coordinates -> region.

* :class:`PointMatcher` -- offline: overlay points on *your* boundary polygons. Fast, no API,
  coordinates never leave the machine. Can also check declared codes against the location.
* :class:`ReverseGeocodeMatcher` -- online: ask a provider for the address at each point,
  then match that address (or chosen parts of it) to the reference with any matcher.
"""

from __future__ import annotations

import os
import string
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..io import read_boundaries
from ..matchers.base import BaseMatcher, UniqueOutput
from ..normalize import Normalizer
from ..reference import Reference
from ..result import Cols, Status, StepResult
from ._common import code_mapper, coerce_code_transform, coord_key, parse_coords
from .cache import GeocodeCache
from .overlay import points_in_polygons
from .providers import BaseGeocoder, make_geocoder

_ISSUE_NOTES = {"missing": "no coordinates", "zero": "coordinates are (0, 0)", "invalid": "invalid coordinates"}


class _CoordsMixin:
    """Shared coordinate handling: lat/lon or a combined column, cleaned by parse_coords."""

    def _init_coords(self, lat_col, lon_col, coords_col, fix_swapped, drop_zero, precision):
        if coords_col is None and (lat_col is None or lon_col is None):
            raise ValueError("Give lat_col and lon_col, or coords_col")
        self.lat_col, self.lon_col, self.coords_col = lat_col, lon_col, coords_col
        self.fix_swapped, self.drop_zero, self.precision = fix_swapped, drop_zero, int(precision)

    def _coords(self, data: pd.DataFrame) -> pd.DataFrame:
        c = parse_coords(data, self.lat_col, self.lon_col, self.coords_col, self.fix_swapped, self.drop_zero)
        ok = c["lat"].notna()
        c["key"] = ""
        c.loc[ok, "key"] = [coord_key(a, b, self.precision) for a, b in zip(c.loc[ok, "lat"], c.loc[ok, "lon"])]
        return c

    def _coords_label(self) -> str:
        return self.coords_col or f"{self.lat_col},{self.lon_col}"

    def _coords_params(self) -> dict[str, Any]:
        p = {"coords": self._coords_label(), "precision": self.precision}
        if not self.fix_swapped:
            p["fix_swapped"] = False
        return p

    @staticmethod
    def _apply_issues(df: pd.DataFrame, coords: pd.DataFrame) -> None:
        issue = coords["issue"].values
        for i, iss in enumerate(issue):
            if iss is None or (isinstance(iss, float) and np.isnan(iss)):
                continue
            if iss == "swapped":
                note = df.iat[i, df.columns.get_loc(Cols.NOTE)]
                df.iat[i, df.columns.get_loc(Cols.NOTE)] = "lat/lon swapped" + (f"; {note}" if isinstance(note, str) and note else "")
                continue
            df.iat[i, df.columns.get_loc(Cols.STATUS)] = Status.ERROR if iss == "invalid" else Status.EMPTY
            df.iat[i, df.columns.get_loc(Cols.NOTE)] = _ISSUE_NOTES.get(iss, iss)


class PointMatcher(_CoordsMixin, BaseMatcher):
    """Assign each coordinate to the polygon containing it, then to a reference region.

    Parameters
    ----------
    boundaries : GeoDataFrame or path (shp, zip, gpkg, geojson, parquet, csv with WKT ...).
    boundary_code_col : polygon attribute holding the region code.
    lat_col, lon_col : coordinate columns, or ``coords_col`` with ``"lat, lon"`` text.
    reference_code_col : reference column the polygon code corresponds to (default: its code).
    code_transform : function, or int = keep that many leading characters (village -> district).
    snap_distance : metres; points just outside every polygon (coast, border) go to the nearest
        polygon within this distance, scored ``snap_score`` instead of 100.
    validate : ``{source_col: reference_col}`` -- compare codes/names the record *declares*
        with the region its coordinates fall in. Adds ``geo_check`` = ``consistent`` /
        ``inconsistent`` / ``no_declared`` / ``not_located`` (one pair), or
        ``geo_check_<source_col>`` per pair. Comparison ignores case, spaces and punctuation;
        ``validate_transform`` (function or int prefix) is applied to both sides first.
    fix_swapped, drop_zero, precision : see :func:`~bakuwil.geocode.parse_coords`.
    """

    method = "point"
    default_threshold = 0.0

    def __init__(
        self,
        boundaries: Any,
        boundary_code_col: str,
        *args: Any,
        lat_col: str | None = None,
        lon_col: str | None = None,
        coords_col: str | None = None,
        reference_code_col: str | None = None,
        code_transform: Callable[[Any], Any] | int | None = None,
        snap_distance: float | None = None,
        snap_score: float = 90.0,
        validate: Mapping[str, str] | None = None,
        validate_transform: Callable[[Any], Any] | int | None = None,
        fix_swapped: bool = True,
        drop_zero: bool = True,
        precision: int = 6,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self._init_coords(lat_col, lon_col, coords_col, fix_swapped, drop_zero, precision)
        self._boundaries_src = boundaries
        self._boundaries = None
        self.boundary_code_col = boundary_code_col
        self.reference_code_col = reference_code_col
        self.code_transform, self._code_transform_desc = coerce_code_transform(code_transform)
        self.snap_distance = snap_distance
        self.snap_score = float(snap_score)
        self.validate = dict(validate or {})
        self.validate_transform, self._validate_desc = coerce_code_transform(validate_transform)

    @property
    def boundaries(self):
        if self._boundaries is None:
            self._boundaries = read_boundaries(self._boundaries_src)
            if self.boundary_code_col not in self._boundaries.columns:
                raise KeyError(f"boundary_code_col {self.boundary_code_col!r} not in boundaries: {list(self._boundaries.columns)}")
        return self._boundaries

    def _needs_column(self) -> bool:
        return False

    def _build_queries(self, data: pd.DataFrame, norm: Normalizer) -> pd.Series:
        return self._cur_coords["key"]

    def match(self, data, column=None, reference=None, **kwargs) -> StepResult:
        for src in self.validate:
            if src not in data.columns:
                raise KeyError(f"validate source column {src!r} not found in data")
        self._cur_coords = self._coords(data)
        res = super().match(data, column, reference, **kwargs)
        self._apply_issues(res.data, self._cur_coords)
        res.column = self._coords_label()
        if self.validate and reference is not None:
            res.extra["validation"] = self._validate(res, reference)
        return res

    def _match_unique(self, queries: pd.DataFrame, ref_table: pd.DataFrame, reference: Reference) -> UniqueOutput:
        ll = queries["q"].str.split(",", expand=True).astype(float)
        pts = pd.DataFrame({"lat": ll[0].values, "lon": ll[1].values})
        pts = points_in_polygons(pts, self.boundaries, self.boundary_code_col, snap_distance=self.snap_distance)
        to_pos = code_mapper(reference, ref_table, self.reference_code_col, self.code_transform)
        cands, status, notes, extra = [], [], [], []
        for code, how in zip(pts[self.boundary_code_col].values, pts["overlay"].values):
            extra.append({"geo_boundary_code": code, "geo_overlay": how})
            if code is None or (isinstance(code, float) and np.isnan(code)):
                cands.append([]); status.append(Status.NO_CANDIDATE); notes.append("point outside all boundaries")
                continue
            pos = to_pos(code)
            if pos is None:
                cands.append([]); status.append(Status.NO_CANDIDATE); notes.append("polygon code not in reference/block")
                continue
            score = 100.0 if how == "within" else self.snap_score
            cands.append([(pos, max(score, self.threshold))]); status.append(None)
            notes.append(None if how == "within" else f"snapped to nearest polygon (≤{self.snap_distance:g} m)")
        return UniqueOutput(candidates=cands, extra=pd.DataFrame(extra), status=status, notes=notes)

    # ------------------------------------------------------------------ validation
    def _canon(self, v: Any) -> str | None:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        s = str(v).strip()
        if not s:
            return None
        if self.validate_transform:
            s = str(self.validate_transform(s))
        return "".join(ch for ch in s.upper() if ch.isalnum()) or None

    def _validate(self, res: StepResult, reference: Reference) -> dict[str, dict[str, int]]:
        df = res.data
        matched = (df[Cols.STATUS] == Status.MATCHED).values
        rows = reference.rows_for_codes(df[Cols.CODE].values)
        summary: dict[str, dict[str, int]] = {}
        single = len(self.validate) == 1
        for src, ref_col in self.validate.items():
            if ref_col not in reference.data.columns:
                raise KeyError(f"validate reference column {ref_col!r} not in reference")
            ref_vals = reference.data[ref_col].values
            out = []
            for i, (decl, ok, r) in enumerate(zip(df[src].values, matched, rows)):
                d = self._canon(decl)
                if d is None:
                    out.append("no_declared")
                elif not ok or r < 0:
                    out.append("not_located")
                else:
                    out.append("consistent" if d == self._canon(ref_vals[r]) else "inconsistent")
            col = "geo_check" if single else f"geo_check_{src}"
            df[col] = out
            summary[col] = {k: int(v) for k, v in pd.Series(out).value_counts().items()}
        return summary

    def params(self) -> dict[str, Any]:
        p = {**self._coords_params(), "boundary_code_col": self.boundary_code_col}
        if self._code_transform_desc:
            p["code_transform"] = self._code_transform_desc
        if self.snap_distance:
            p["snap_distance"] = self.snap_distance
        if self.validate:
            p["validate"] = self.validate
        if self.block_on:
            p["block_on"] = self.block_on
        return p


class ReverseGeocodeMatcher(_CoordsMixin, BaseMatcher):
    """Ask a geocoder for the address at each point, then match that text to the reference.

    Parameters
    ----------
    geocoder : provider instance (:class:`NominatimGeocoder`, :class:`PhotonGeocoder`,
        :class:`GoogleGeocoder`, :class:`GeopyGeocoder`, :class:`CallableGeocoder`) or a
        provider name plus ``geocoder_kwargs``.
    lat_col, lon_col / coords_col : coordinates.
    fields : which part of the address to match --

        * ``None`` (default): the full address text
        * a list of component keys tried in order, first non-empty wins, e.g.
          ``["county", "city"]`` (Nominatim/Photon) or ``["administrative_area_level_2"]`` (Google)
        * a template over components, e.g. ``"{county}, {state}"``

    matcher : matcher used on that text (default ``FuzzyMatcher("token_set_ratio", threshold=90)``).
        It sees every ``rev_<component>`` column too, so it can block on them, e.g.
        ``FuzzyMatcher(block_on={"rev_state": "nama_prov"})``.
    cache : SQLite path; reverse results are cached per rounded point (``precision``).

    Adds ``rev_text`` (the matched text), ``rev_<component>`` columns (when
    ``keep_components``) and ``geo_address``.
    """

    method = "reverse"
    default_threshold = 0.0

    def __init__(
        self,
        geocoder: BaseGeocoder | str,
        *args: Any,
        lat_col: str | None = None,
        lon_col: str | None = None,
        coords_col: str | None = None,
        fields: Sequence[str] | str | None = None,
        matcher: BaseMatcher | None = None,
        keep_components: bool = True,
        cache: GeocodeCache | str | os.PathLike | None = None,
        geocoder_kwargs: dict | None = None,
        fix_swapped: bool = True,
        drop_zero: bool = True,
        precision: int = 6,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self._init_coords(lat_col, lon_col, coords_col, fix_swapped, drop_zero, precision)
        self.geocoder = make_geocoder(geocoder, **(geocoder_kwargs or {}))
        self.fields = fields
        if matcher is None:
            from ..matchers.fuzzy import FuzzyMatcher

            matcher = FuzzyMatcher("token_set_ratio", threshold=90, show_progress=self.show_progress)
        self.matcher = matcher
        self.keep_components = keep_components
        self.cache = GeocodeCache.coerce(cache)

    def _text(self, hit: dict | None) -> str:
        if not hit:
            return ""
        comps = hit.get("components") or {}
        if self.fields is None:
            return str(hit.get("address") or "")
        if isinstance(self.fields, str):
            keys = [f for _, f, _, _ in string.Formatter().parse(self.fields) if f]
            vals = {k: comps.get(k) or "" for k in keys}
            text = self.fields.format(**vals)
            return " ".join(text.replace(" ,", ",").split()).strip(" ,")
        for k in self.fields:
            if comps.get(k):
                return str(comps[k])
        return ""

    def match(self, data: pd.DataFrame, column: str | None = None, reference: Reference | None = None, *,
              weight_col: str | None = None, step: str | None = None) -> StepResult:
        t0 = time.perf_counter()
        step = step or self.name
        if reference is None:
            raise ValueError("ReverseGeocodeMatcher.match() needs a reference")
        coords = self._coords(data)
        ok = coords["key"] != ""
        pts = list(dict.fromkeys(zip(coords.loc[ok, "lat"], coords.loc[ok, "lon"])))
        hits = self.geocoder.reverse_many(pts, cache=self.cache, show_progress=self.show_progress,
                                          precision=self.precision)

        tmp = data.copy()
        firsts = [(hits.get(k) or [None])[0] if k else None for k in coords["key"]]
        tmp["rev_text"] = [self._text(h) for h in firsts]
        tmp["geo_address"] = [h.get("address") if h else None for h in firsts]
        if self.keep_components:
            keys: list[str] = []
            for h in firsts:
                for k in (h or {}).get("components", {}) or {}:
                    if k not in keys:
                        keys.append(k)
            for k in keys:
                tmp[f"rev_{k}"] = [((h or {}).get("components") or {}).get(k) for h in firsts]

        res = self.matcher.match(tmp, "rev_text", reference, weight_col=weight_col, step=step)
        df = res.data
        for i, k in enumerate(coords["key"].values):
            if not k:
                continue
            if hits.get(k) is None:
                df.iat[i, df.columns.get_loc(Cols.STATUS)] = Status.ERROR
                df.iat[i, df.columns.get_loc(Cols.NOTE)] = "reverse geocoding request failed"
            elif not tmp["rev_text"].iat[i]:
                df.iat[i, df.columns.get_loc(Cols.STATUS)] = Status.NO_CANDIDATE
                df.iat[i, df.columns.get_loc(Cols.NOTE)] = ("nothing found at this point" if not hits.get(k)
                                                             else f"address has none of {self.fields}")
        self._apply_issues(df, coords)
        unm = df[Cols.STATUS] != Status.MATCHED
        df.loc[unm, [Cols.CODE, Cols.NAME]] = None
        df[Cols.METHOD] = f"reverse:{self.geocoder.name}+{self.matcher.method}"
        res.method = df[Cols.METHOD].iat[0] if len(df) else self.method
        res.column = "rev_text"
        res.params = self.params()
        res.input_cols = list(data.columns)
        res.extra["n_unique_points"] = len(pts)
        res.elapsed = time.perf_counter() - t0
        return res

    def params(self) -> dict[str, Any]:
        inner = {k: v for k, v in self.matcher.params().items() if k not in ("candidates",)}
        return {**self.geocoder.params(), **self._coords_params(), "fields": self.fields,
                "matcher": self.matcher.method, **{f"matcher_{k}": v for k, v in inner.items()}}
