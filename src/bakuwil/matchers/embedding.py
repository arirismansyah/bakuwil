"""Semantic similarity with sentence embeddings (optional, ``bakuwil[embedding]``)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .._utils import optional_import
from .base import ScoringMatcher


class EmbeddingMatcher(ScoringMatcher):
    """Cosine similarity of text embeddings (x100).

    Useful when names differ in wording rather than spelling (translations, descriptive
    names). Either give a sentence-transformers ``model`` name or your own ``encoder``
    callable ``f(list[str]) -> np.ndarray`` (any embedding API works that way).
    """

    method = "embedding"
    default_threshold = 85.0

    def __init__(self, model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", *args: Any,
                 encoder: Callable[[list[str]], Any] | None = None, batch_size: int = 256, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.model_name = model
        self.batch_size = batch_size
        self._encoder = encoder
        self._cache_key = None

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self._encoder is None:
            st = optional_import("sentence_transformers", "embedding")
            model = st.SentenceTransformer(self.model_name)
            self._encoder = lambda t: model.encode(t, batch_size=self.batch_size, show_progress_bar=False)
        v = np.asarray(self._encoder(texts), dtype=np.float32)
        return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)

    def prepare(self, choices: list[str]) -> None:
        key = hash(tuple(choices))
        if key != self._cache_key:
            self._choice_vecs = self._encode(choices)
            self._cache_key = key

    def score_matrix(self, queries: list[str], choices: list[str]) -> np.ndarray:
        return np.clip(self._encode(queries) @ self._choice_vecs.T * 100.0, 0, 100)

    def params(self) -> dict[str, Any]:
        return {"model": self.model_name if self._encoder is None or self.model_name else "custom", **super().params()}
