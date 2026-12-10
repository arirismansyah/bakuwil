"""Point-in-polygon overlay against the user's own boundary data."""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd

from .._utils import optional_import
from ..io import read_boundaries


def points_in_polygons(
    points: pd.DataFrame,
    boundaries: Any,
    code_col: str,
    lon_col: str = "lon",
    lat_col: str = "lat",
    keep_cols: Sequence[str] | None = None,
    points_crs: str = "EPSG:4326",
    snap_distance: float | None = None,
    predicate: str = "within",
) -> pd.DataFrame:
    """Attach the polygon (``code_col`` and ``keep_cols``) containing each point.

    Parameters
    ----------
    boundaries : GeoDataFrame or any path :func:`bakuwil.io.read_boundaries` reads
        (shp, zip, gpkg, geojson, parquet ...).
    snap_distance : metres; points outside every polygon (e.g. on the coastline) are
        assigned to the nearest polygon within this distance.

    Returns ``points`` (same index) plus ``code_col``, ``keep_cols`` and ``overlay`` in
    {"within", "nearest", None}.
    """
    gpd = optional_import("geopandas", "geo")
    polys = read_boundaries(boundaries)
    if polys.crs is None:
        polys = polys.set_crs(points_crs)
    keep = [c for c in (keep_cols or []) if c != code_col]
    polys = polys[[code_col, *keep, polys.geometry.name]]

    pts = points.copy()
    valid = pts[lon_col].notna() & pts[lat_col].notna()
    out = pts.copy()
    for c in [code_col, *keep]:
        out[c] = None
    out["overlay"] = None
    if not valid.any():
        return out

    g = gpd.GeoDataFrame(pts.loc[valid, []].copy(),
                         geometry=gpd.points_from_xy(pts.loc[valid, lon_col].astype(float), pts.loc[valid, lat_col].astype(float)),
                         crs=points_crs)
    if polys.crs != g.crs:
        g = g.to_crs(polys.crs)
    j = gpd.sjoin(g, polys, how="left", predicate=predicate)
    j = j[~j.index.duplicated(keep="first")]
    hit = j[code_col].notna()
    for c in [code_col, *keep]:
        out.loc[j.index[hit], c] = j.loc[hit, c].values
    out.loc[j.index[hit], "overlay"] = "within"

    if snap_distance and (~hit).any():
        miss = g.loc[j.index[~hit]]
        metric = miss.estimate_utm_crs() if miss.crs.is_geographic else miss.crs
        near = gpd.sjoin_nearest(miss.to_crs(metric), polys.to_crs(metric), how="left",
                                 max_distance=snap_distance, distance_col="_dist")
        near = near[~near.index.duplicated(keep="first")]
        ok = near[code_col].notna()
        for c in [code_col, *keep]:
            out.loc[near.index[ok], c] = near.loc[ok, c].values
        out.loc[near.index[ok], "overlay"] = "nearest"
    return out
