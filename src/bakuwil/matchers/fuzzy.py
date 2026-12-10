"""String-similarity ("probabilistic") matching with RapidFuzz scorers."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from rapidfuzz import fuzz, process
from rapidfuzz.distance import (
    DamerauLevenshtein,
    Indel,
    Jaro,
    JaroWinkler,
    LCSseq,
    Levenshtein,
    OSA,
    Prefix,
)

from .base import ScoringMatcher

# name -> (scorer, scale) ; normalized_similarity returns 0..1 so scale to 0..100
SCORERS: dict[str, tuple[Callable, float]] = {
    "ratio": (fuzz.ratio, 1.0),
    "partial_ratio": (fuzz.partial_ratio, 1.0),
    "token_sort_ratio": (fuzz.token_sort_ratio, 1.0),
    "token_set_ratio": (fuzz.token_set_ratio, 1.0),
    "partial_token_sort_ratio": (fuzz.partial_token_sort_ratio, 1.0),
    "partial_token_set_ratio": (fuzz.partial_token_set_ratio, 1.0),
    "wratio": (fuzz.WRatio, 1.0),
    "qratio": (fuzz.QRatio, 1.0),
    "jaro": (Jaro.normalized_similarity, 100.0),
    "jaro_winkler": (JaroWinkler.normalized_similarity, 100.0),
    "levenshtein": (Levenshtein.normalized_similarity, 100.0),
    "damerau_levenshtein": (DamerauLevenshtein.normalized_similarity, 100.0),
    "osa": (OSA.normalized_similarity, 100.0),
    "indel": (Indel.normalized_similarity, 100.0),
    "lcs": (LCSseq.normalized_similarity, 100.0),
    "prefix": (Prefix.normalized_similarity, 100.0),
}


def available_scorers() -> list[str]:
    return sorted(SCORERS)


class FuzzyMatcher(ScoringMatcher):
    """Best match by string similarity.

    Parameters
    ----------
    scorer : one of :func:`available_scorers` or a callable ``f(a, b) -> 0..100``.
        Quick guide:

        * ``wratio`` -- robust default for messy free text (what the original notebooks used)
        * ``token_set_ratio`` / ``token_sort_ratio`` -- word order / extra words don't matter
        * ``partial_ratio`` -- the name is embedded in longer text ("RSUD KAB BOGOR JABAR")
        * ``jaro_winkler`` -- short names, typos near the end, shared prefixes
        * ``levenshtein`` / ``damerau_levenshtein`` / ``osa`` -- plain edit distance (typos, swaps)
    threshold : minimum score to accept (default 90).
    workers : parallel threads for the score matrix (-1 = all cores).
    """

    method = "fuzzy"

    def __init__(self, scorer: str | Callable[[str, str], float] = "wratio", *args: Any, workers: int = -1, **kwargs: Any):
        super().__init__(*args, **kwargs)
        if isinstance(scorer, str):
            key = scorer.lower()
            if key not in SCORERS:
                raise ValueError(f"Unknown scorer {scorer!r}. Available: {available_scorers()}")
            self._scorer, self._scale = SCORERS[key]
            self.scorer_name = key
        else:
            self._scorer, self._scale = scorer, 1.0
            self.scorer_name = getattr(scorer, "__name__", "custom")
        self.workers = workers
        self.method = f"fuzzy:{self.scorer_name}"  # step name stays "fuzzy" unless given

    def score_matrix(self, queries: list[str], choices: list[str]) -> np.ndarray:
        m = process.cdist(queries, choices, scorer=self._scorer, workers=self.workers, dtype=np.float32)
        return m * self._scale if self._scale != 1.0 else m

    def params(self) -> dict[str, Any]:
        return {"scorer": self.scorer_name, **super().params()}
