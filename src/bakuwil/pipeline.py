"""Compose matchers into a pipeline (cascade) or compare them side by side."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from ._utils import logger
from .matchers.base import BaseMatcher
from .output import OutputConfig
from .reference import Reference
from .report import PipelineReport, StepReport
from .result import Cols, Status, StepResult

_ROW = "_rm_row"


@dataclass
class Step:
    """One pipeline step: a matcher plus optional per-step column/reference overrides."""

    matcher: BaseMatcher
    column: str | None = None
    reference: Reference | None = None
    name: str | None = None
    enabled: bool = True


@dataclass
class PipelineResult:
    data: pd.DataFrame
    steps: list[StepResult]
    report: PipelineReport
    output_paths: dict[str, Any] = field(default_factory=dict)

    @property
    def matched(self) -> pd.DataFrame:
        return self.data[self.data[Cols.STATUS] == Status.MATCHED]

    @property
    def unmatched(self) -> pd.DataFrame:
        return self.data[self.data[Cols.STATUS] != Status.MATCHED]

    def step(self, name: str) -> StepResult:
        for s in self.steps:
            if s.step == name:
                return s
        raise KeyError(name)

    def save(self, output: OutputConfig | str | Any) -> dict[str, Any]:
        cfg = OutputConfig.coerce(output)
        paths: dict[str, Any] = {"result": cfg.write(self.data, cfg.name)}
        if cfg.save_unmatched:
            paths["unmatched"] = cfg.write(self.unmatched, f"{cfg.name}_unmatched")
        if cfg.save_steps:
            for i, s in enumerate(self.steps, 1):
                paths[f"step_{i}"] = cfg.save_step(s, index=i)
        if cfg.reports:
            paths["report"] = self.report.save(cfg.path, cfg.reports)
        self.output_paths = paths
        return paths

    def __repr__(self) -> str:
        return (f"PipelineResult(rows={len(self.data)}, matched={len(self.matched)} "
                f"({self.report.match_rate:.1%}), steps={[s.step for s in self.steps]})")


class Pipeline:
    """Run matchers as a cascade: each step only sees rows the previous steps left unmatched.

    >>> pipe = (Pipeline(reference=ref, column="kecamatan", output="out/")
    ...         .add(ExactMatcher())
    ...         .add(FuzzyMatcher("token_set_ratio", threshold=92))
    ...         .add(GeocodeMatcher(...), column="alamat"))
    >>> res = pipe.run(df)

    Parameters
    ----------
    reference, column : defaults for steps that don't override them.
    weight_col : numeric column (e.g. counts) used for weighted coverage in reports.
    output : :class:`OutputConfig`, a directory, a dict, or ``None`` (nothing written).
    """

    def __init__(self, steps: Iterable[Step | BaseMatcher] | None = None, reference: Reference | None = None,
                 column: str | None = None, weight_col: str | None = None,
                 output: OutputConfig | str | dict | None = None, name: str = "pipeline"):
        self.steps: list[Step] = []
        self.reference = reference
        self.column = column
        self.weight_col = weight_col
        self.output = OutputConfig.coerce(output) if output is not None else None
        self.name = name
        for s in steps or []:
            self.steps.append(s if isinstance(s, Step) else Step(s))

    def add(self, matcher: BaseMatcher, column: str | None = None, reference: Reference | None = None,
            name: str | None = None) -> "Pipeline":
        self.steps.append(Step(matcher, column, reference, name))
        return self

    def __repr__(self) -> str:
        return f"Pipeline({[self._step_name(s, i) for i, s in enumerate(self.steps)]})"

    def _step_name(self, s: Step, i: int) -> str:
        return s.name or s.matcher.name

    def run(self, data: pd.DataFrame, save: bool = True) -> PipelineResult:
        if not self.steps:
            raise ValueError("Pipeline has no steps")
        t0 = time.perf_counter()
        orig_index = data.index
        work = data.reset_index(drop=True).copy()
        work[_ROW] = np.arange(len(work))
        input_cols = list(work.columns)

        names: list[str] = []
        for i, s in enumerate(self.steps):
            n = self._step_name(s, i)
            base, k = n, 2
            while n in names:
                n, k = f"{base}_{k}", k + 1
            names.append(n)

        done: list[pd.DataFrame] = []
        results: list[StepResult] = []
        remaining = work
        last_unmatched: pd.DataFrame | None = None
        for s, name in zip(self.steps, names):
            if not s.enabled:
                continue
            if remaining.empty:
                logger.info("[pipeline] nothing left to match; skipping %s", name)
                break
            ref = s.reference or self.reference
            col = s.column or self.column
            logger.info("[pipeline] step %s on %d rows", name, len(remaining))
            res = s.matcher.match(remaining[input_cols], col, ref, weight_col=self.weight_col, step=name)
            res.input_cols = [c for c in input_cols if c != _ROW]
            results.append(res)
            done.append(res.matched)
            last_unmatched = res.unmatched
            remaining = res.unmatched[input_cols]

        frames = done + ([last_unmatched] if last_unmatched is not None and len(last_unmatched) else [])
        final = pd.concat(frames, ignore_index=True, sort=False) if frames else work.assign(**{Cols.STATUS: Status.NOT_RUN})
        final = final.sort_values(_ROW, kind="stable")
        final.index = orig_index[final[_ROW].values]
        final = final.drop(columns=[_ROW])
        um = final[Cols.STATUS] != Status.MATCHED
        if Cols.STEP in final:
            final["match_last_step"] = final[Cols.STEP]
            final.loc[um, Cols.STEP] = None
        # tidy column order: input, match_*, everything else
        orig = [c for c in input_cols if c != _ROW]
        mcols = [c for c in (*Cols.ALL, Cols.NOTE, Cols.CANDIDATES, "match_last_step") if c in final.columns]
        rest = [c for c in final.columns if c not in orig and c not in mcols]
        final = final[orig + mcols + rest]
        for r in results:
            r.data = r.data.drop(columns=[_ROW], errors="ignore")

        elapsed = time.perf_counter() - t0
        reports = [StepReport.from_result(r) for r in results]
        report = PipelineReport.build(final, reports, elapsed, self.weight_col,
                                      meta={"pipeline": self.name, "steps": [r.step for r in results],
                                            "default_column": self.column,
                                            "reference": repr(self.reference) if self.reference is not None else None})
        out = PipelineResult(final, results, report)
        if save and self.output is not None:
            out.save(self.output)
        logger.info("[pipeline] done: %d/%d matched (%.1f%%) in %.1fs", report.n_matched, report.n_input,
                    report.match_rate * 100, elapsed)
        return out

    # ------------------------------------------------------------------ config
    @classmethod
    def from_config(cls, config: dict | str | Path) -> "Pipeline":
        from .config import pipeline_from_config

        return pipeline_from_config(config)[0]


# --------------------------------------------------------------------------- comparison
@dataclass
class Comparison:
    """Side-by-side results of several matchers run on the same data."""

    data: pd.DataFrame
    results: dict[str, StepResult]
    summary: pd.DataFrame
    agreement: pd.DataFrame

    def save(self, output: OutputConfig | str) -> list[Path]:
        cfg = OutputConfig.coerce(output)
        paths = cfg.write(self.data, f"{cfg.name}_comparison")
        paths += cfg.write(self.summary, f"{cfg.name}_comparison_summary")
        paths += cfg.write(self.agreement.reset_index().rename(columns={"index": "method"}), f"{cfg.name}_comparison_agreement")
        return paths


def compare(data: pd.DataFrame, column: str, reference: Reference, matchers: Sequence[BaseMatcher],
            truth_col: str | None = None, weight_col: str | None = None) -> Comparison:
    """Run each matcher on *all* rows and compare.

    Returns per-row codes/scores per method, a summary (match rate, time and -- when
    ``truth_col`` holds known-correct codes -- precision / recall / F1), and a pairwise
    agreement matrix (share of rows where both methods matched and chose the same code).
    """
    out = data.copy()
    results: dict[str, StepResult] = {}
    rows = []
    for m in matchers:
        name = m.name if m.name not in results else f"{m.name}_{len(results)}"
        r = m.match(data, column, reference, weight_col=weight_col, step=name)
        results[name] = r
        ok = r.data[Cols.STATUS].eq(Status.MATCHED).values
        out[f"{name}__code"] = r.data[Cols.CODE].values
        out[f"{name}__score"] = r.data[Cols.SCORE].values
        out[f"{name}__status"] = r.data[Cols.STATUS].values
        row = {"method": name, "algorithm": m.method, "match_rate": ok.mean() if len(ok) else 0.0,
               "matched": int(ok.sum()), "ambiguous": int((r.data[Cols.STATUS] == Status.AMBIGUOUS).sum()),
               "elapsed_sec": round(r.elapsed, 3)}
        if truth_col:
            truth = data[truth_col].astype(object).where(data[truth_col].notna(), None).astype(str).values
            has_truth = data[truth_col].notna().values
            pred = r.data[Cols.CODE].astype(str).values
            correct = ok & has_truth & (pred == truth)
            n_pred = int((ok & has_truth).sum())
            row["precision"] = correct.sum() / n_pred if n_pred else np.nan
            row["recall"] = correct.sum() / has_truth.sum() if has_truth.sum() else np.nan
            p, rc = row["precision"], row["recall"]
            row["f1"] = 2 * p * rc / (p + rc) if p and rc and not np.isnan(p) and not np.isnan(rc) else np.nan
        rows.append(row)
    names = list(results)
    agr = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            ca, cb = out[f"{a}__code"], out[f"{b}__code"]
            both = ca.notna() & cb.notna()
            agr.loc[a, b] = float((ca[both] == cb[both]).mean()) if both.any() else np.nan
    if len(names) > 1:
        codes = out[[f"{n}__code" for n in names]]
        out["n_methods_matched"] = codes.notna().sum(axis=1)
        out["methods_agree"] = codes.apply(lambda r: r.dropna().nunique() <= 1 and r.notna().any(), axis=1)
    return Comparison(out, results, pd.DataFrame(rows), agr)
