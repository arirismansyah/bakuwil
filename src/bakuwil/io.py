"""Reading and writing tables and boundary files in many formats.

Tables:      csv, tsv, txt, xlsx/xls, parquet, feather, json, jsonl/ndjson, pickle, SQL INSERT dumps
Boundaries:  shp, gpkg, geojson, fgb, kml, zip-ed shapefile, (geo)parquet, feather, or a CSV with WKT
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

from ._utils import optional_import

TABLE_FORMATS = ("csv", "tsv", "xlsx", "parquet", "feather", "json", "jsonl", "pickle")
GEO_FORMATS = ("gpkg", "geojson", "shp", "geoparquet", "fgb")

_EXT_ALIASES = {
    "txt": "csv",
    "xls": "xlsx",
    "xlsm": "xlsx",
    "pq": "parquet",
    "ndjson": "jsonl",
    "pkl": "pickle",
    "sql": "sql",
}


def _fmt_from_path(path: str | os.PathLike) -> str:
    ext = Path(path).suffix.lower().lstrip(".")
    return _EXT_ALIASES.get(ext, ext)


# --------------------------------------------------------------------------- tables
def read_table(
    path: str | os.PathLike | pd.DataFrame,
    format: str | None = None,
    dtype: Any = str,
    **kwargs: Any,
) -> pd.DataFrame:
    """Read a tabular file into a DataFrame.

    By default every column is read as string (``dtype=str``) so region codes such as
    ``"0101"`` keep their leading zeros. Pass ``dtype=None`` to let pandas infer types.
    """
    if isinstance(path, pd.DataFrame):
        return path
    fmt = (format or _fmt_from_path(path)).lower()
    if fmt in ("csv", "tsv"):
        sep = kwargs.pop("sep", "\t" if fmt == "tsv" else ",")
        return pd.read_csv(path, sep=sep, dtype=dtype, keep_default_na=kwargs.pop("keep_default_na", True), **kwargs)
    if fmt == "xlsx":
        optional_import("openpyxl", "excel")
        return pd.read_excel(path, dtype=dtype, **kwargs)
    if fmt == "parquet":
        df = pd.read_parquet(path, **kwargs)
        return _apply_dtype(df, dtype)
    if fmt == "feather":
        return _apply_dtype(pd.read_feather(path, **kwargs), dtype)
    if fmt == "json":
        return pd.read_json(path, dtype=dtype, **kwargs)
    if fmt == "jsonl":
        return pd.read_json(path, lines=True, dtype=dtype, **kwargs)
    if fmt == "pickle":
        return pd.read_pickle(path, **kwargs)
    if fmt == "sql":
        return read_sql_inserts(path)
    raise ValueError(f"Unsupported table format: {fmt!r}")


def _apply_dtype(df: pd.DataFrame, dtype: Any) -> pd.DataFrame:
    if dtype is str:
        geom = [c for c in df.columns if str(df[c].dtype) == "geometry"]
        cols = [c for c in df.columns if c not in geom]
        df[cols] = df[cols].astype("string").astype(object).where(df[cols].notna(), None)
    return df


def write_table(df: pd.DataFrame, path: str | os.PathLike, format: str | None = None, **kwargs: Any) -> Path:
    """Write a DataFrame (or GeoDataFrame) to ``path``; the format comes from the extension
    unless ``format`` is given. Parent directories are created. Returns the written path."""
    path = Path(path)
    fmt = (format or _fmt_from_path(path)).lower()
    path.parent.mkdir(parents=True, exist_ok=True)
    is_geo = _is_geodataframe(df)

    if fmt in GEO_FORMATS or (fmt == "parquet" and is_geo and kwargs.pop("geo", True)):
        return _write_geo(df, path, fmt)
    if is_geo:  # drop/convert geometry for plain table formats
        df = _geometry_to_wkt(df)
    df = _sanitize_for_write(df)

    if fmt == "csv":
        df.to_csv(path, index=False, quoting=kwargs.pop("quoting", csv.QUOTE_NONNUMERIC), **kwargs)
    elif fmt == "tsv":
        df.to_csv(path, index=False, sep="\t", **kwargs)
    elif fmt == "xlsx":
        optional_import("openpyxl", "excel")
        df.to_excel(path, index=False, **kwargs)
    elif fmt == "parquet":
        df.to_parquet(path, index=False, **kwargs)
    elif fmt == "feather":
        df.reset_index(drop=True).to_feather(path, **kwargs)
    elif fmt == "json":
        df.to_json(path, orient="records", force_ascii=False, indent=kwargs.pop("indent", 2), **kwargs)
    elif fmt == "jsonl":
        df.to_json(path, orient="records", lines=True, force_ascii=False, **kwargs)
    elif fmt == "pickle":
        df.to_pickle(path, **kwargs)
    else:
        raise ValueError(f"Unsupported output format: {fmt!r}")
    return path


def write_many(df: pd.DataFrame, base: str | os.PathLike, formats: Iterable[str]) -> list[Path]:
    """Write ``df`` once per format: ``base`` + ``.<ext>``."""
    out = []
    for fmt in formats:
        fmt = fmt.lower().lstrip(".")
        ext = {"geoparquet": "parquet", "pickle": "pkl"}.get(fmt, fmt)
        out.append(write_table(df, f"{base}.{ext}", format=fmt))
    return out


def _sanitize_for_write(df: pd.DataFrame) -> pd.DataFrame:
    """Make object columns holding lists/dicts serialisable for csv/parquet/excel."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            sample = df[c].dropna().head(50)
            if any(isinstance(v, (list, dict, tuple, set)) for v in sample):
                import json

                df[c] = df[c].map(lambda v: json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (list, dict, tuple, set)) else v)
            elif any(type(v).__module__.startswith("shapely") for v in sample):
                df[c] = df[c].map(lambda v: v.wkt if hasattr(v, "wkt") else v)
    return df


def _is_geodataframe(df: Any) -> bool:
    return type(df).__name__ == "GeoDataFrame"


def _geometry_to_wkt(df: Any) -> pd.DataFrame:
    out = pd.DataFrame(df).copy()
    for c in out.columns:
        if str(out[c].dtype) == "geometry":
            out[c] = out[c].map(lambda g: g.wkt if g is not None and not getattr(g, "is_empty", False) else None)
    return out


def _write_geo(df: Any, path: Path, fmt: str) -> Path:
    gpd = optional_import("geopandas", "geo")
    if not _is_geodataframe(df):
        raise TypeError("Geo formats need a GeoDataFrame (with a geometry column).")
    gdf = df.copy()
    # only one geometry column is allowed in most drivers
    extra_geoms = [c for c in gdf.columns if str(gdf[c].dtype) == "geometry" and c != gdf.geometry.name]
    for c in extra_geoms:
        gdf[c] = gdf[c].map(lambda g: g.wkt if g is not None else None)
    if fmt in ("parquet", "geoparquet"):
        gdf.to_parquet(path if path.suffix else path.with_suffix(".parquet"), index=False)
    else:
        driver = {"gpkg": "GPKG", "geojson": "GeoJSON", "shp": "ESRI Shapefile", "fgb": "FlatGeobuf"}[fmt]
        gdf.to_file(path, driver=driver)
    _ = gpd
    return path


# --------------------------------------------------------------------------- boundaries
def read_boundaries(
    path: str | os.PathLike | Any,
    layer: str | None = None,
    columns: Sequence[str] | None = None,
    crs: str | None = None,
    wkt_col: str = "geometry",
    **kwargs: Any,
):
    """Read administrative boundary polygons from any common spatial format.

    Supports anything GDAL/pyogrio reads (shp, zip-ed shp, gpkg, geojson, fgb, kml, ...),
    GeoParquet / Feather, and CSV/Excel with a WKT geometry column (``wkt_col``).
    Returns a GeoDataFrame. Pass an existing GeoDataFrame to have it returned as-is.
    """
    gpd = optional_import("geopandas", "geo")
    if _is_geodataframe(path):
        gdf = path
    else:
        p = str(path)
        fmt = _fmt_from_path(p)
        if fmt == "parquet":
            gdf = gpd.read_parquet(p, columns=columns, **kwargs)
        elif fmt == "feather":
            gdf = gpd.read_feather(p, columns=columns, **kwargs)
        elif fmt in ("csv", "tsv", "xlsx"):
            df = read_table(p, format=fmt)
            gdf = gpd.GeoDataFrame(df, geometry=gpd.GeoSeries.from_wkt(df.pop(wkt_col)), crs=crs or "EPSG:4326")
        else:
            if fmt == "zip" and not p.startswith("zip://"):
                p = f"zip://{p}"
            gdf = gpd.read_file(p, layer=layer, columns=columns, **kwargs)
    if crs is not None and gdf.crs is None:
        gdf = gdf.set_crs(crs)
    return gdf


# --------------------------------------------------------------------------- SQL dump parsing
_INSERT_RE = re.compile(
    r"INSERT\s+INTO\s+[`\"\[]?[\w.]+[`\"\]]?\s*(?:\((.*?)\))?\s*VALUES\s*(.*?);\s*(?=INSERT|$)",
    re.IGNORECASE | re.DOTALL,
)


def read_sql_inserts(path: str | os.PathLike, encoding: str = "utf-8") -> pd.DataFrame:
    """Parse ``INSERT INTO t (a, b) VALUES (...), (...);`` statements into a DataFrame.

    Handles quoted strings with commas, escaped quotes, NULL and multi-row VALUES.
    """
    text = Path(path).read_text(encoding=encoding)
    columns: list[str] | None = None
    rows: list[list[Any]] = []
    for cols, values in _INSERT_RE.findall(text):
        if cols and columns is None:
            columns = [c.strip().strip("`\"'[] ") for c in cols.split(",")]
        rows.extend(_parse_value_tuples(values))
    if not rows:
        raise ValueError("No INSERT statements found in file")
    return pd.DataFrame(rows, columns=columns, dtype=object)


def _parse_value_tuples(s: str) -> list[list[Any]]:
    out, cur, val = [], None, []
    in_q, q, i, depth = False, "", 0, 0
    while i < len(s):
        ch = s[i]
        if in_q:
            if ch == "\\" and i + 1 < len(s):
                val.append(s[i + 1])
                i += 2
                continue
            if ch == q:
                if i + 1 < len(s) and s[i + 1] == q:  # doubled quote
                    val.append(q)
                    i += 2
                    continue
                in_q = False
            else:
                val.append(ch)
        elif ch in ("'", '"'):
            in_q, q = True, ch
            val.append("\0")  # marker: value was quoted
        elif ch == "(":
            depth += 1
            if depth == 1:
                cur, val = [], []
            else:
                val.append(ch)
        elif ch == ")":
            depth -= 1
            if depth == 0 and cur is not None:
                cur.append(_coerce("".join(val)))
                out.append(cur)
                cur = None
            else:
                val.append(ch)
        elif ch == "," and depth == 1:
            cur.append(_coerce("".join(val)))
            val = []
        elif depth >= 1:
            val.append(ch)
        i += 1
    return out


def _coerce(raw: str) -> Any:
    if raw.lstrip().startswith("\0"):
        return raw.strip().lstrip("\0")
    v = raw.strip()
    if v.upper() == "NULL" or v == "":
        return None
    if re.fullmatch(r"-?\d+", v) and not (len(v) > 1 and v.startswith("0")):
        return int(v)
    if re.fullmatch(r"-?\d+\.\d+", v):
        return float(v)
    return v
