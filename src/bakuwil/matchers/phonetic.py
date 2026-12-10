"""Phonetic matching: compare how names *sound*, robust to spelling variants
(``TJIREBON`` / ``CIREBON``, ``SOERABAJA`` / ``SURABAYA``, ``PEKALONGAN`` / ``PEKALONGGAN``).
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Callable

import numpy as np
from rapidfuzz import process

from .._utils import optional_import
from .base import ScoringMatcher
from .fuzzy import SCORERS

_SOUNDEX = str.maketrans({**{c: "1" for c in "BFPV"}, **{c: "2" for c in "CGJKQSXZ"},
                          **{c: "3" for c in "DT"}, "L": "4", "M": "5", "N": "5", "R": "6"})


def soundex(word: str) -> str:
    """Classic American Soundex (4 chars)."""
    w = re.sub(r"[^A-Z]", "", word.upper())
    if not w:
        return ""
    digits = w.translate(_SOUNDEX)
    out, prev = [w[0]], digits[0]
    for ch, d in zip(w[1:], digits[1:]):
        if d.isdigit() and d != prev:
            out.append(d)
        if ch not in "HW":
            prev = d
    return ("".join(out) + "000")[:4]


_ID_RULES = [("OE", "U"), ("DJ", "J"), ("TJ", "C"), ("SJ", "SY"), ("NJ", "NY"), ("CH", "KH"),
             ("KH", "H"), ("SY", "S"), ("NY", "N"), ("NG", "N"), ("PH", "F"), ("Q", "K"), ("X", "KS"),
             ("Z", "S"), ("V", "F"),
             # pre-1972 'J' is today's 'Y' (SOERABAJA/SURABAYA); both become a vowel-like 'I'
             ("J", "Y"), ("Y", "I"), ("W", "U"), ("C", "K")]


def skeleton_id(word: str) -> str:
    """A light Indonesian/Malay phonetic key: legacy spellings -> EYD, merges similar sounds,
    drops non-initial vowels and collapses repeated letters."""
    w = re.sub(r"[^A-Z]", "", word.upper())
    if not w:
        return ""
    for a, b in _ID_RULES:
        w = w.replace(a, b)
    first, rest = w[0], re.sub(r"[AEIOU]", "", w[1:])
    return re.sub(r"(.)\1+", r"\1", first + rest)


def _jelly(fn_name: str) -> Callable[[str], str]:
    jf = optional_import("jellyfish", "phonetic")
    return getattr(jf, fn_name)


ALGORITHMS: dict[str, Callable[[], Callable[[str], str]]] = {
    "soundex": lambda: soundex,
    "skeleton_id": lambda: skeleton_id,
    "metaphone": lambda: _jelly("metaphone"),
    "nysiis": lambda: _jelly("nysiis"),
    "mra": lambda: _jelly("match_rating_codex"),
}


class PhoneticMatcher(ScoringMatcher):
    """Encode each word phonetically, then compare the encodings with a string scorer.

    Parameters
    ----------
    algorithm : ``"skeleton_id"`` (built-in, tuned for Indonesian/Malay), ``"soundex"``
        (built-in), or with ``bakuwil[phonetic]``: ``"metaphone"``, ``"nysiis"``, ``"mra"``.
    scorer : string scorer for the encoded strings (default ``token_sort_ratio``).
    blend : weight of the phonetic score; the rest comes from the same scorer on the plain
        normalised text. 1.0 = pure phonetic (more collisions), default 0.6.
    """

    method = "phonetic"
    default_threshold = 88.0

    def __init__(self, algorithm: str = "skeleton_id", *args: Any, scorer: str = "token_sort_ratio",
                 blend: float = 0.6, workers: int = -1, **kwargs: Any):
        super().__init__(*args, **kwargs)
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm {algorithm!r}. Available: {sorted(ALGORITHMS)}")
        self.algorithm = algorithm
        self._encode_word = ALGORITHMS[algorithm]()
        self.scorer_name = scorer
        self._scorer, self._scale = SCORERS[scorer]
        self.blend = float(blend)
        self.workers = workers
        self.method = f"phonetic:{algorithm}"

    def encode(self, text: str) -> str:
        return _encode_cached(self._encode_word, text)

    def score_matrix(self, queries: list[str], choices: list[str]) -> np.ndarray:
        qe = [self.encode(q) for q in queries]
        ce = [self.encode(c) for c in choices]
        ph = process.cdist(qe, ce, scorer=self._scorer, workers=self.workers, dtype=np.float32) * self._scale
        if self.blend >= 1.0:
            return ph
        raw = process.cdist(queries, choices, scorer=self._scorer, workers=self.workers, dtype=np.float32) * self._scale
        return self.blend * ph + (1 - self.blend) * raw

    def params(self) -> dict[str, Any]:
        return {"algorithm": self.algorithm, "scorer": self.scorer_name, "blend": self.blend, **super().params()}


@lru_cache(maxsize=200_000)
def _encode_cached(fn: Callable[[str], str], text: str) -> str:
    return " ".join(e for e in (fn(w) for w in text.split()) if e)
