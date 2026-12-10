"""Reference (gazetteer) data: the user's own list of regions to match against."""

from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .io import read_table
from .normalize import Normalizer

CODE = "_rm_code"
NAME = "_rm_name"
NORM = "_rm_norm"
ROW = "_rm_ref_row"
NAMECOL = "_rm_name_col"
MARKERS = "_rm_markers"


class Reference:
    """A table of target regions (any country, any level).

    Parameters
    ----------
    data : DataFrame or path to any table/boundary file (csv, xlsx, parquet, shp, gpkg ...).
    name_col : column with the primary region name.
    code_col : column with the unique region code / id.
    alias_cols : extra name columns that should *also* match to the same row
        (e.g. ``["nama_dagri"]`` next to ``name_col="nama_bps"``, or a column of alternative
        names). Cells may contain several aliases separated by ``alias_sep``.
    keep_cols : columns of the reference attached to matched records (default: all).
    normalizer : :class:`Normalizer`, preset name (``"id_admin"``) or dict.
    filter : optional pandas query string to restrict the reference (``"level == 'kec'"``).
    """

    def __init__(
        self,
        data: pd.DataFrame | str | os.PathLike,
        name_col: str,
        code_col: str,
        alias_cols: Sequence[str] | None = None,
        keep_cols: Sequence[str] | None = None,
        normalizer: Normalizer | str | dict | None = None,
        alias_sep: str | None = "|",
        filter: str | None = None,
        label: str | None = None,
    ):
        if not isinstance(data, pd.DataFrame):
            data = read_table(data) if not str(data).lower().endswith((".shp", ".gpkg", ".geojson", ".zip", ".fgb")) else _read_geo_attrs(data)
        if filter:
            data = data.query(filter)
        data = pd.DataFrame(data).reset_index(drop=True)
        for c in [name_col, code_col, *(alias_cols or [])]:
            if c not in data.columns:
                raise KeyError(f"Column {c!r} not found in reference. Available: {list(data.columns)}")
        self.data = data
        self.name_col = name_col
        self.code_col = code_col
        self.alias_cols = list(alias_cols or [])
        self.keep_cols = list(keep_cols) if keep_cols is not None else [c for c in data.columns if str(data[c].dtype) != "geometry"]
        self.normalizer = Normalizer.from_config(normalizer)
        self.alias_sep = alias_sep
        self.label = label or name_col
        self._build()

    # ------------------------------------------------------------------ internals
    def _build(self) -> None:
        frames = []
        for col in [self.name_col, *self.alias_cols]:
            s = self.data[col]
            f = pd.DataFrame({ROW: np.arange(len(self.data)), NAME: s.values, NAMECOL: col})
            if self.alias_sep and col != self.name_col:
                f[NAME] = f[NAME].map(lambda v: [x.strip() for x in str(v).split(self.alias_sep)] if pd.notna(v) else [None])
                f = f.explode(NAME)
            frames.append(f)
        t = pd.concat(frames, ignore_index=True)
        t = t[t[NAME].notna() & (t[NAME].astype(str).str.strip() != "")]
        t[CODE] = self.data[self.code_col].astype(str).values[t[ROW].values]
        t[NORM] = self.normalizer.normalize_series(t[NAME]).values
        t[MARKERS] = self.normalizer.markers_series(t[NAME]).values
        t = t[t[NORM] != ""].drop_duplicates([ROW, NORM]).reset_index(drop=True)
        self.table = t

    # ------------------------------------------------------------------ API
    @property
    def names(self) -> list[str]:
        return self.table[NORM].tolist()

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        return (f"Reference({self.label!r}, rows={len(self.data)}, names={len(self.table)}, "
                f"code_col={self.code_col!r}, name_col={self.name_col!r}, aliases={self.alias_cols})")

    def block_values(self, col: str, normalize: bool = True) -> pd.Series:
        """Values of a reference column aligned with :attr:`table` (for blocking)."""
        vals = self.data[col].values[self.table[ROW].values]
        s = pd.Series(vals, index=self.table.index)
        return self.normalizer.normalize_series(s) if normalize else s.astype(str)

    def attributes(self, ref_rows: Sequence[int] | np.ndarray, cols: Sequence[str] | None = None) -> pd.DataFrame:
        """Reference attributes for the given row positions (``-1`` -> all-null row)."""
        cols = list(cols) if cols is not None else self.keep_cols
        rows = np.asarray(ref_rows, dtype="float")
        valid = ~np.isnan(rows) & (rows >= 0)
        out = pd.DataFrame(index=range(len(rows)), columns=cols, dtype=object)
        if valid.any():
            sub = self.data.iloc[rows[valid].astype(int)][cols].reset_index(drop=True)
            out.loc[np.where(valid)[0], cols] = sub.values
        return out

    def code_of(self, ref_rows) -> np.ndarray:
        codes = self.data[self.code_col].astype(str).values
        return np.array([codes[int(r)] if r is not None and not pd.isna(r) and r >= 0 else None for r in ref_rows], dtype=object)

    def name_of(self, ref_rows) -> np.ndarray:
        names = self.data[self.name_col].values
        return np.array([names[int(r)] if r is not None and not pd.isna(r) and r >= 0 else None for r in ref_rows], dtype=object)

    def rows_for_codes(self, codes: Sequence[Any]) -> np.ndarray:
        """Map codes to reference row positions (-1 when unknown)."""
        idx = {c: i for i, c in enumerate(self.data[self.code_col].astype(str).values)}
        return np.array([idx.get(str(c), -1) if c is not None and not pd.isna(c) else -1 for c in codes])

    @classmethod
    def from_file(cls, path: str | os.PathLike, name_col: str, code_col: str, **kwargs: Any) -> "Reference":
        return cls(path, name_col=name_col, code_col=code_col, **kwargs)

    @classmethod
    def from_config(cls, cfg: "Reference | dict") -> "Reference":
        if isinstance(cfg, Reference):
            return cfg
        cfg = dict(cfg)
        data = cfg.pop("path", None) if "data" not in cfg else cfg.pop("data")
        read_kwargs = cfg.pop("read", {}) or {}
        if isinstance(data, (str, os.PathLike)) and read_kwargs:
            data = read_table(data, **read_kwargs)
        return cls(data, **cfg)


def _read_geo_attrs(path) -> pd.DataFrame:
    from .io import read_boundaries

    gdf = read_boundaries(path)
    df = pd.DataFrame(gdf.drop(columns=gdf.geometry.name))
    return df.astype("string").astype(object).where(df.notna(), None)
