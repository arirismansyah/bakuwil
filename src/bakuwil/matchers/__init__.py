"""Matching methods. Every matcher has ``.match(data, column, reference) -> StepResult``."""

from .base import BaseMatcher, ScoringMatcher, UniqueOutput
from .embedding import EmbeddingMatcher
from .ensemble import EnsembleMatcher
from .exact import ExactMatcher
from .fellegi_sunter import FellegiSunterMatcher
from .fuzzy import FuzzyMatcher, available_scorers
from .phonetic import PhoneticMatcher, skeleton_id, soundex
from .tfidf import TfidfMatcher

__all__ = [
    "BaseMatcher", "ScoringMatcher", "UniqueOutput", "ExactMatcher", "FuzzyMatcher", "TfidfMatcher",
    "PhoneticMatcher", "EnsembleMatcher", "FellegiSunterMatcher", "EmbeddingMatcher",
    "available_scorers", "soundex", "skeleton_id",
]
