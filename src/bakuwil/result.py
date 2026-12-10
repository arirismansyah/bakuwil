"""Result container shared by every matching step."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


class Cols:
    """Names of the columns every step adds to the data."""

    CODE = "match_code"
    NAME = "match_name"
    SCORE = "match_score"
    STATUS = "match_status"
    METHOD = "match_method"
    STEP = "match_step"
    QUERY = "match_query"
    CANDIDATES = "match_candidates"
    NOTE = "match_note"

    ALL = (CODE, NAME, SCORE, STATUS, METHOD, STEP, QUERY)


class Status:
    MATCHED = "matched"
    BELOW_THRESHOLD = "below_threshold"
    AMBIGUOUS = "ambiguous"
    NO_CANDIDATE = "no_candidate"
    EMPTY = "empty"
    ERROR = "error"
    NOT_RUN = "not_run"


@dataclass
class StepResult:
    """Output of one matcher run.

    ``data`` holds every input row plus the ``match_*`` columns (see :class:`Cols`) and the
    reference attributes of the matched region. Use :attr:`matched` / :attr:`unmatched` to
    split, :attr:`report` for statistics and :meth:`save` to persist.
    """

    data: pd.DataFrame
    step: str
    method: str
    column: str | None
    params: dict[str, Any] = field(default_factory=dict)
    elapsed: float = 0.0
    weight_col: str | None = None
    ref_cols: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    input_cols: list[str] = field(default_factory=list)

    @property
    def matched(self) -> pd.DataFrame:
        return self.data[self.data[Cols.STATUS] == Status.MATCHED]

    @property
    def unmatched(self) -> pd.DataFrame:
        return self.data[self.data[Cols.STATUS] != Status.MATCHED]

    @property
    def remaining(self) -> pd.DataFrame:
        """Unmatched rows with only the original input columns -- feed this to the next step."""
        cols = self.input_cols or [c for c in self.data.columns if not c.startswith("match_") and c not in self.ref_cols]
        return self.unmatched[cols]

    @property
    def match_rate(self) -> float:
        return float((self.data[Cols.STATUS] == Status.MATCHED).mean()) if len(self.data) else 0.0

    @property
    def report(self):
        from .report import StepReport

        return StepReport.from_result(self)

    def summary(self) -> pd.DataFrame:
        return self.report.to_frame()

    def save(
        self,
        output: "str | os.PathLike | Any",
        formats: Iterable[str] | None = None,
        split: bool = True,
        reports: Iterable[str] | None = None,
    ) -> dict[str, list[Path]]:
        """Save this step's data (and optionally matched/unmatched splits and reports).

        ``output`` is a directory path or an :class:`~bakuwil.output.OutputConfig`.
        """
        from .output import OutputConfig

        cfg = OutputConfig.coerce(output)
        if formats is not None:
            cfg = cfg.with_(formats=tuple(formats))
        if reports is not None:
            cfg = cfg.with_(reports=tuple(reports))
        return cfg.save_step(self, split=split)

    def __repr__(self) -> str:
        return (f"StepResult(step={self.step!r}, method={self.method!r}, rows={len(self.data)}, "
                f"matched={len(self.matched)}, rate={self.match_rate:.1%}, elapsed={self.elapsed:.2f}s)")
