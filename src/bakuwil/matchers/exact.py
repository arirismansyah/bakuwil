"""Deterministic matching: equality of normalised names (optionally within blocks)."""

from __future__ import annotations

import pandas as pd

from ..reference import NORM, Reference
from .base import BaseMatcher, UniqueOutput


class ExactMatcher(BaseMatcher):
    """Exact match on normalised names (the "deterministic" step).

    With ``normalizer=Normalizer(case="upper", remove_punct=False, strip_accents=False)`` this
    reproduces a strict uppercase-equality join; with a preset such as ``"id_admin"`` prefixes
    like ``KAB.`` / ``KOTA`` are ignored. Names shared by several regions are reported as
    ``ambiguous`` unless ``tie_break`` says otherwise (``"shortest_code"`` reproduces the
    old "take the shortest code" rule).
    """

    method = "exact"
    default_threshold = 100.0

    def _match_unique(self, queries: pd.DataFrame, ref_table: pd.DataFrame, reference: Reference) -> UniqueOutput:
        index: dict[str, list[int]] = {}
        for pos, name in zip(ref_table.index.values, ref_table[NORM].values):
            index.setdefault(name, []).append(int(pos))
        cands = [[(p, 100.0) for p in index.get(q, [])] for q in queries["q"].values]
        return UniqueOutput(candidates=cands)
