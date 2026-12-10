"""TF-IDF character n-gram cosine similarity.

Down-weights very common fragments ("KOTA", "BARU", "JAYA") and copes well with
abbreviations, joined/split words and long noisy strings. Fast on large references.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._utils import optional_import
from .base import ScoringMatcher


class TfidfMatcher(ScoringMatcher):
    """Cosine similarity of TF-IDF vectors (x100).

    Parameters
    ----------
    analyzer : ``"char_wb"`` (default, n-grams inside word boundaries), ``"char"`` or ``"word"``.
    ngram_range : n-gram sizes, default (2, 4).
    threshold : default 80 (cosine 0.80).
    """

    method = "tfidf"
    default_threshold = 80.0

    def __init__(self, *args: Any, analyzer: str = "char_wb", ngram_range: tuple[int, int] = (2, 4),
                 sublinear_tf: bool = True, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.analyzer = analyzer
        self.ngram_range = tuple(ngram_range)
        self.sublinear_tf = sublinear_tf
        self._fitted_on: int | None = None

    def prepare(self, choices: list[str]) -> None:
        text = optional_import("sklearn.feature_extraction.text", "tfidf")
        key = hash(tuple(choices))
        if self._fitted_on == key:
            return
        self._vec = text.TfidfVectorizer(analyzer=self.analyzer, ngram_range=self.ngram_range,
                                         sublinear_tf=self.sublinear_tf, lowercase=False, dtype=np.float32)
        self._choice_mat = self._vec.fit_transform(choices)
        self._fitted_on = key

    def score_matrix(self, queries: list[str], choices: list[str]) -> np.ndarray:
        qm = self._vec.transform(queries)
        sim = (qm @ self._choice_mat.T).toarray()
        return np.clip(sim * 100.0, 0, 100)

    def params(self) -> dict[str, Any]:
        return {"analyzer": self.analyzer, "ngram_range": list(self.ngram_range), **super().params()}
