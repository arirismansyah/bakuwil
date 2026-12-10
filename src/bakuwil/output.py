"""Where and how results are written."""

from __future__ import annotations

import datetime as _dt
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from ._utils import logger, slugify
from .io import write_many
from .result import StepResult


@dataclass
class OutputConfig:
    """Output settings.

    Parameters
    ----------
    dir : base output directory.
    formats : table formats for data files: csv, tsv, xlsx, parquet, feather, json, jsonl,
        pickle; and for GeoDataFrames also gpkg, geojson, shp, geoparquet, fgb.
    name : file stem of the final combined result.
    save_steps : write each step's matched / unmatched rows to ``<dir>/steps/``.
    save_unmatched : also write the final unmatched rows to ``<name>_unmatched.*``.
    reports : report formats: html, json, md, xlsx.
    timestamp : put everything under ``<dir>/<YYYYmmdd_HHMMSS>/``.
    columns : optional list of columns to keep in written data (match_* columns always kept).
    """

    dir: str | os.PathLike = "bakuwil_output"
    formats: tuple[str, ...] = ("parquet",)
    name: str = "result"
    save_steps: bool = True
    save_unmatched: bool = True
    reports: tuple[str, ...] = ("html", "json", "md")
    timestamp: bool = False
    columns: tuple[str, ...] | None = None
    _resolved: Path | None = field(default=None, repr=False, compare=False)

    @classmethod
    def coerce(cls, value: "OutputConfig | str | os.PathLike | Mapping[str, Any] | None") -> "OutputConfig":
        if value is None:
            return cls()
        if isinstance(value, OutputConfig):
            return value
        if isinstance(value, Mapping):
            v = dict(value)
            for k in ("formats", "reports", "columns"):
                if k in v and v[k] is not None:
                    v[k] = tuple([v[k]] if isinstance(v[k], str) else v[k])
            return cls(**v)
        return cls(dir=value)

    def with_(self, **changes: Any) -> "OutputConfig":
        return replace(self, **changes)

    @property
    def path(self) -> Path:
        if self._resolved is None:
            p = Path(self.dir)
            if self.timestamp:
                p = p / _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            self._resolved = p
        return self._resolved

    def _select(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.columns:
            return df
        keep = [c for c in self.columns if c in df.columns]
        keep += [c for c in df.columns if c.startswith("match_") and c not in keep]
        return df[keep]

    def write(self, df: pd.DataFrame, stem: str, subdir: str | None = None) -> list[Path]:
        base = self.path / subdir / stem if subdir else self.path / stem
        paths = write_many(self._select(df), base, self.formats)
        for p in paths:
            logger.info("wrote %s", p)
        return paths

    def save_step(self, res: StepResult, split: bool = True, index: int | None = None) -> dict[str, list[Path]]:
        stem = f"{index:02d}_{slugify(res.step)}" if index is not None else slugify(res.step)
        out: dict[str, list[Path]] = {}
        sub = "steps" if index is not None else None
        if split:
            out["matched"] = self.write(res.matched, f"{stem}_matched", sub)
            out["unmatched"] = self.write(res.unmatched, f"{stem}_unmatched", sub)
        else:
            out["data"] = self.write(res.data, stem, sub)
        if self.reports and index is None:
            rep = res.report
            paths = []
            for f in self.reports:
                p = self.path / f"{stem}_report.{ {'markdown': 'md', 'excel': 'xlsx'}.get(f, f) }"
                if f == "html":
                    rep.to_html(p)
                elif f == "json":
                    rep.to_json(p)
                elif f in ("md", "markdown"):
                    rep.to_markdown(p)
                elif f in ("xlsx", "excel"):
                    rep.to_frame().to_excel(p, index=False)
                paths.append(p)
            out["report"] = paths
        return out
