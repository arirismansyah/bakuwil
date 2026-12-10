"""Helpers shared by the geocode, point and reverse-geocode steps."""

from __future__ import annotations

import re
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..reference import NAMECOL, ROW, Reference


def coerce_code_transform(code_transform: Callable[[Any], Any] | int | None) -> tuple[Callable | None, str | None]:
    """An int ``n`` means "keep the first n characters" (village code -> district code)."""
    if code_transform is None:
        return None, None
    if isinstance(code_transform, int):
        n = code_transform
        return (lambda c, n=n: str(c)[:n]), f"prefix[{n}]"
    return code_transform, getattr(code_transform, "__name__", "custom")


def code_mapper(reference: Reference, ref_table: pd.DataFrame, ref_col: str | None,
                transform: Callable | None) -> Callable[[Any], int | None]:
    """Return ``f(polygon_code) -> position in ref_table`` (None when not in this slice)."""
    col = ref_col or reference.code_col
    code_to_row: dict[str, int] = {}
    for i, c in enumerate(reference.data[col].astype(str).values):
        code_to_row.setdefault(c, i)
    slice_pos: dict[int, int] = {}
    for pos, row, nc in zip(ref_table.index.values, ref_table[ROW].values, ref_table[NAMECOL].values):
        if row not in slice_pos or nc == reference.name_col:  # prefer the main-name entry
            slice_pos[int(row)] = int(pos)

    def to_pos(code: Any) -> int | None:
        if code is None or (isinstance(code, float) and np.isnan(code)):
            return None
        c = transform(code) if transform else code
        row = code_to_row.get(str(c))
        return None if row is None else slice_pos.get(row)

    return to_pos


def _is_blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip())


_NUM = re.compile(r"^[+-]?\d+(?:[.,]\d+)?$")


def _to_float(v: Any) -> float | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (int, float, np.number)):
        return float(v)
    s = str(v).strip().replace("−", "-")  # unicode minus
    if not s:
        return None
    if _NUM.match(s):
        return float(s.replace(",", "."))  # "-6,5912" (comma decimal)
    try:
        return float(s)
    except ValueError:
        return None


def parse_coords(data: pd.DataFrame, lat_col: str | None = None, lon_col: str | None = None,
                 coords_col: str | None = None, fix_swapped: bool = True,
                 drop_zero: bool = True) -> pd.DataFrame:
    """Clean coordinates -> DataFrame(lat, lon, issue) aligned positionally with ``data``.

    * ``coords_col`` holds ``"lat, lon"`` / ``"lat lon"`` / ``"lat;lon"`` text; otherwise
      ``lat_col`` + ``lon_col`` are used.
    * Comma decimals (``-6,59``) and unicode minus signs are accepted.
    * ``fix_swapped``: when the latitude is impossible but would be valid as a longitude
      (and vice versa), the pair is swapped (``issue = "swapped"``).
    * ``drop_zero``: ``(0, 0)`` is treated as missing (a common placeholder).
    ``issue`` is None for good points, else ``missing`` / ``invalid`` / ``zero`` / ``swapped``.
    """
    n = len(data)
    if coords_col is not None:
        if coords_col not in data.columns:
            raise KeyError(f"coords_col {coords_col!r} not found in data")
        lats, lons, blank = [], [], []
        for v in data[coords_col].values:
            if _is_blank(v):
                lats.append(None); lons.append(None); blank.append(True); continue
            blank.append(False)
            s = str(v).strip().strip("()[]")
            parts = [p for p in re.split(r"\s*[;|]\s*|\s*,\s+|\s+|,(?=\s*[+-]?\d)", s) if p]
            if len(parts) == 4 and all(_NUM.match(p) for p in parts):  # "-6,59, 106,8" comma decimals
                parts = [f"{parts[0]}.{parts[1]}", f"{parts[2]}.{parts[3]}"]
            if len(parts) != 2:
                lats.append(float("nan")); lons.append(float("nan")); continue
            lats.append(_to_float(parts[0])); lons.append(_to_float(parts[1]))
    else:
        for c in (lat_col, lon_col):
            if c is None or c not in data.columns:
                raise KeyError(f"coordinate column {c!r} not found in data (give lat_col+lon_col or coords_col)")
        lats = [_to_float(v) for v in data[lat_col].values]
        lons = [_to_float(v) for v in data[lon_col].values]
        blank = [_is_blank(a) and _is_blank(b) for a, b in zip(data[lat_col].values, data[lon_col].values)]

    out_lat = np.full(n, np.nan)
    out_lon = np.full(n, np.nan)
    issue: list[str | None] = [None] * n
    for i, (la, lo) in enumerate(zip(lats, lons)):
        if blank[i]:
            issue[i] = "missing"
            continue
        if la is None or lo is None or np.isnan(la) or np.isnan(lo):
            issue[i] = "invalid"
            continue
        if drop_zero and la == 0 and lo == 0:
            issue[i] = "zero"
            continue
        ok = -90 <= la <= 90 and -180 <= lo <= 180
        if not ok and fix_swapped and -90 <= lo <= 90 and -180 <= la <= 180:
            la, lo = lo, la
            issue[i] = "swapped"
            ok = True
        if not ok:
            issue[i] = "invalid"
            continue
        out_lat[i], out_lon[i] = la, lo
    return pd.DataFrame({"lat": out_lat, "lon": out_lon, "issue": pd.Series(issue, dtype=object)})


def coord_key(lat: float, lon: float, precision: int = 6) -> str:
    return f"{round(float(lat), precision):.{precision}f},{round(float(lon), precision):.{precision}f}"
