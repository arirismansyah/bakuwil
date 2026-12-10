"""Geocoding as a matching step: text -> coordinates -> polygon -> reference region."""

from __future__ import annotations

import os
import string
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..io import read_boundaries
from ..normalize import Normalizer
from ..reference import NAMECOL, ROW, Reference
from ..result import Status
from ..matchers.base import BaseMatcher, UniqueOutput
from .cache import GeocodeCache
from .overlay import points_in_polygons
from .providers import BaseGeocoder, make_geocoder


class GeocodeMatcher(BaseMatcher):
    """Geocode free text, overlay the point on *your* boundary polygons, and map the polygon
    to a reference region.

    Parameters
    ----------
    geocoder : a provider instance (:class:`NominatimGeocoder`, :class:`PhotonGeocoder`, ...)
        or a provider name plus ``geocoder_kwargs``.
    boundaries : GeoDataFrame or path to any boundary file (shp, zip, gpkg, geojson, parquet).
    boundary_code_col : polygon attribute holding the region code.
    reference_code_col : reference column the polygon code corresponds to (default: the
        reference's ``code_col``).
    code_transform : optional function applied to the polygon code first, or an ``int`` to
        keep only that many leading characters (e.g. village polygons -> district code ``7``).
    query_template : build the geocoding query from several columns, e.g.
        ``"{village}, {district}, {regency}, Indonesia"``. Defaults to the main column (plus
        ``suffix``).
    suffix : appended to each query (e.g. ``", Indonesia"``).
    try_all_hits : walk through the provider's hits until one lands inside a polygon that
        maps to the reference (default True).
    snap_distance : metres; assign points just outside every polygon to the nearest one.
    cache : path to a SQLite cache file (strongly recommended -- runs become resumable).
    """

    method = "geocode"
    default_threshold = 0.0

    def __init__(
        self,
        geocoder: BaseGeocoder | str,
        boundaries: Any,
        boundary_code_col: str,
        *args: Any,
        reference_code_col: str | None = None,
        code_transform: Callable[[Any], Any] | int | None = None,
        query_template: str | None = None,
        suffix: str = "",
        try_all_hits: bool = True,
        snap_distance: float | None = None,
        cache: GeocodeCache | str | os.PathLike | None = None,
        geocoder_kwargs: dict | None = None,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.geocoder = make_geocoder(geocoder, **(geocoder_kwargs or {}))
        self._boundaries_src = boundaries
        self._boundaries = None
        self.boundary_code_col = boundary_code_col
        self.reference_code_col = reference_code_col
        if isinstance(code_transform, int):
            n = code_transform
            self.code_transform = lambda c, n=n: str(c)[:n]
            self._code_transform_desc = f"prefix[{n}]"
        else:
            self.code_transform = code_transform
            self._code_transform_desc = getattr(code_transform, "__name__", None) if code_transform else None
        self.query_template = query_template
        self.suffix = suffix
        self.try_all_hits = try_all_hits
        self.snap_distance = snap_distance
        self.cache = GeocodeCache.coerce(cache)
        self._data_for_queries: pd.DataFrame | None = None

    @property
    def boundaries(self):
        if self._boundaries is None:
            self._boundaries = read_boundaries(self._boundaries_src, columns=None)
            if self.boundary_code_col not in self._boundaries.columns:
                raise KeyError(f"boundary_code_col {self.boundary_code_col!r} not in boundaries: {list(self._boundaries.columns)}")
        return self._boundaries

    def _needs_column(self) -> bool:
        # queries are built from raw text (template or column), never the normalised form
        return False

    def _template_fields(self) -> list[str]:
        if not self.query_template:
            return []
        return [f for _, f, _, _ in string.Formatter().parse(self.query_template) if f]

    def _build_queries(self, data: pd.DataFrame, norm: Normalizer) -> pd.Series:
        if self.query_template is None:
            col = self._current_column
            if col is None or col not in data.columns:
                raise KeyError(f"Column {col!r} not found in data (or give query_template)")
            vals = data[[col]].astype(object).where(data[[col]].notna(), "").astype(str).reset_index(drop=True)
            q = vals[col].str.strip()
        else:
            fields = self._template_fields()
            missing = [f for f in fields if f not in data.columns]
            if missing:
                raise KeyError(f"query_template fields not in data: {missing}")
            vals = data[fields].astype(object).where(data[fields].notna(), "").astype(str).reset_index(drop=True)
            q = vals.apply(lambda r: self.query_template.format(**r.to_dict()), axis=1)
            q = q.str.replace(r"(\s*,\s*)+", ", ", regex=True).str.strip(" ,")
        has_text = vals.apply(lambda r: any(v.strip() for v in r), axis=1)
        return (q + self.suffix).where(has_text, "")

    def match(self, data, column=None, reference=None, **kwargs):
        self._current_column = column
        return super().match(data, column, reference, **kwargs)

    def _match_unique(self, queries: pd.DataFrame, ref_table: pd.DataFrame, reference: Reference) -> UniqueOutput:
        qs = queries["q"].tolist()
        hits = self.geocoder.geocode_many(qs, cache=self.cache, show_progress=self.show_progress)

        rows = []
        for qi, q in enumerate(qs):
            for rank, h in enumerate(hits.get(q) or []):
                rows.append({"qi": qi, "rank": rank, "lat": h.get("lat"), "lon": h.get("lon"),
                             "address": h.get("address"), "confidence": h.get("confidence")})
        pts = pd.DataFrame(rows, columns=["qi", "rank", "lat", "lon", "address", "confidence"])
        if len(pts):
            pts = points_in_polygons(pts, self.boundaries, self.boundary_code_col,
                                     snap_distance=self.snap_distance)
        else:
            pts[self.boundary_code_col] = None
            pts["overlay"] = None

        # polygon code -> reference row -> position in this reference slice (prefer main name)
        ref_col = self.reference_code_col or reference.code_col
        ref_codes = reference.data[ref_col].astype(str).values
        code_to_row: dict[str, int] = {}
        for i, c in enumerate(ref_codes):
            code_to_row.setdefault(c, i)
        slice_pos: dict[int, int] = {}
        for pos, row, nc in zip(ref_table.index.values, ref_table[ROW].values, ref_table[NAMECOL].values):
            if row not in slice_pos or nc == reference.name_col:
                slice_pos[int(row)] = int(pos)

        def to_pos(code):
            if code is None or (isinstance(code, float) and np.isnan(code)):
                return None
            c = self.code_transform(code) if self.code_transform else code
            row = code_to_row.get(str(c))
            return None if row is None else slice_pos.get(row)

        pts["pos"] = [to_pos(c) for c in pts[self.boundary_code_col]] if len(pts) else []

        cands, status, notes, extra_rows = [], [], [], []
        grouped = {k: g.sort_values("rank") for k, g in pts.groupby("qi")} if len(pts) else {}
        for qi, q in enumerate(qs):
            g = grouped.get(qi)
            info = {"geo_lat": None, "geo_lon": None, "geo_address": None, "geo_boundary_code": None, "geo_overlay": None,
                    "geo_n_hits": 0 if hits.get(q) is not None else None}
            if hits.get(q) is None:
                cands.append([]); status.append(Status.ERROR); notes.append("geocoding request failed"); extra_rows.append(info)
                continue
            if g is None or g.empty:
                cands.append([]); status.append(Status.NO_CANDIDATE); notes.append("not found by geocoder"); extra_rows.append(info)
                continue
            info["geo_n_hits"] = int(len(g))
            chosen = None
            for _, h in (g.iterrows() if self.try_all_hits else g.head(1).iterrows()):
                if h["pos"] is not None and not pd.isna(h["pos"]):
                    chosen = h
                    break
            first = g.iloc[0] if chosen is None else chosen
            info.update({"geo_lat": first["lat"], "geo_lon": first["lon"], "geo_address": first["address"],
                         "geo_boundary_code": first[self.boundary_code_col], "geo_overlay": first["overlay"]})
            extra_rows.append(info)
            if chosen is None:
                inside = g[self.boundary_code_col].notna().any()
                cands.append([]); status.append(Status.NO_CANDIDATE)
                notes.append("polygon code not in reference/block" if inside else "point outside all boundaries")
                continue
            conf = chosen["confidence"]
            score = 100.0 if conf is None or pd.isna(conf) else float(np.clip(conf, 0, 1) * 100)
            cands.append([(int(chosen["pos"]), max(score, self.threshold))])
            status.append(None)
            notes.append(f"hit #{int(chosen['rank']) + 1} ({chosen['overlay']})")
        return UniqueOutput(candidates=cands, extra=pd.DataFrame(extra_rows), status=status, notes=notes)

    def params(self) -> dict[str, Any]:
        p = {**self.geocoder.params(), "boundary_code_col": self.boundary_code_col,
             "query_template": self.query_template, "suffix": self.suffix, "try_all_hits": self.try_all_hits}
        if self._code_transform_desc:
            p["code_transform"] = self._code_transform_desc
        if self.snap_distance:
            p["snap_distance"] = self.snap_distance
        if self.block_on:
            p["block_on"] = self.block_on
        return p
