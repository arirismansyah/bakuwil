"""Combine several scoring methods into one score."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .base import ScoringMatcher


class EnsembleMatcher(ScoringMatcher):
    """Weighted combination of other scoring matchers' scores.

    ``EnsembleMatcher([(FuzzyMatcher("token_set_ratio"), 0.4), (TfidfMatcher(), 0.3),
    (PhoneticMatcher(), 0.3)], threshold=85)``

    Parameters
    ----------
    members : list of ``(matcher, weight)`` or plain matchers (weight 1).
    how : ``"weighted_mean"`` (default), ``"max"``, ``"min"`` or ``"geometric_mean"``.
    """

    method = "ensemble"
    default_threshold = 85.0

    def __init__(self, members: Sequence[Any], *args: Any, how: str = "weighted_mean", **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.members: list[tuple[ScoringMatcher, float]] = []
        for m in members:
            matcher, w = (m if isinstance(m, (tuple, list)) else (m, 1.0))
            if not isinstance(matcher, ScoringMatcher):
                raise TypeError(f"Ensemble members must be scoring matchers, got {type(matcher).__name__}")
            self.members.append((matcher, float(w)))
        if how not in ("weighted_mean", "max", "min", "geometric_mean"):
            raise ValueError("how must be weighted_mean, max, min or geometric_mean")
        self.how = how

    def prepare(self, choices: list[str]) -> None:
        for m, _ in self.members:
            m.prepare(choices)

    def score_matrix(self, queries: list[str], choices: list[str]) -> np.ndarray:
        mats = [np.asarray(m.score_matrix(queries, choices), dtype=np.float32) for m, _ in self.members]
        w = np.array([w for _, w in self.members], dtype=np.float32)
        if self.how == "max":
            return np.max(mats, axis=0)
        if self.how == "min":
            return np.min(mats, axis=0)
        if self.how == "geometric_mean":
            logs = sum(wi * np.log(np.clip(m, 1e-6, None) / 100.0) for m, wi in zip(mats, w)) / w.sum()
            return np.exp(logs) * 100.0
        return sum(m * wi for m, wi in zip(mats, w)) / w.sum()

    def params(self) -> dict[str, Any]:
        return {"how": self.how, "members": [{"method": m.method, "weight": w, **{k: v for k, v in m.params().items() if k not in ("threshold", "tie_break", "candidates")}}
                                             for m, w in self.members], **super().params()}
