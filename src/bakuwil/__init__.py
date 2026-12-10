"""bakuwil -- match messy place names to your own administrative/region reference data.

Building blocks (each usable on its own or inside a :class:`Pipeline`):

* :class:`Normalizer` -- configurable name cleaning (presets for Indonesian admin names ...)
* :class:`Reference` -- your region list (any file format, any country), with aliases
* Matchers -- :class:`ExactMatcher`, :class:`FuzzyMatcher`, :class:`TfidfMatcher`,
  :class:`PhoneticMatcher`, :class:`EnsembleMatcher`, :class:`FellegiSunterMatcher`,
  :class:`EmbeddingMatcher`, :class:`~bakuwil.geocode.GeocodeMatcher`,
  :class:`~bakuwil.geocode.PointMatcher`, :class:`~bakuwil.geocode.ReverseGeocodeMatcher`,
  :class:`~bakuwil.llm.LLMMatcher`
* :class:`Pipeline` / :func:`compare` -- cascade or compare methods, with reports
* :class:`OutputConfig` -- where and in which formats to write results and reports
* :class:`~bakuwil.sources.BPSKodeRelasi` -- public BPS<->Kemendagri code bridging
"""

__version__ = "0.2.0"

from .io import read_boundaries, read_sql_inserts, read_table, write_table
from .matchers import (
    BaseMatcher,
    EmbeddingMatcher,
    EnsembleMatcher,
    ExactMatcher,
    FellegiSunterMatcher,
    FuzzyMatcher,
    PhoneticMatcher,
    ScoringMatcher,
    TfidfMatcher,
    available_scorers,
)
from .normalize import Normalizer, normalize
from .output import OutputConfig
from .pipeline import Comparison, Pipeline, PipelineResult, Step, compare
from .reference import Reference
from .report import PipelineReport, StepReport
from .result import Cols, Status, StepResult


def __getattr__(name: str):  # lazy access to optional-dependency modules
    if name in ("GeocodeMatcher", "NominatimGeocoder", "PhotonGeocoder", "GoogleGeocoder", "CallableGeocoder",
                "GeopyGeocoder", "GeocodeCache", "points_in_polygons", "PointMatcher",
                "ReverseGeocodeMatcher", "parse_coords"):
        from . import geocode

        return getattr(geocode, name)
    if name in ("LLMMatcher", "ClaudeLLM", "CallableLLM"):
        from . import llm

        return getattr(llm, name)
    if name == "BPSKodeRelasi":
        from .sources import BPSKodeRelasi

        return BPSKodeRelasi
    raise AttributeError(name)


__all__ = [
    "__version__", "read_table", "write_table", "read_boundaries", "read_sql_inserts",
    "Normalizer", "normalize", "Reference", "OutputConfig", "Pipeline", "PipelineResult", "Step",
    "compare", "Comparison", "StepReport", "PipelineReport", "StepResult", "Cols", "Status",
    "BaseMatcher", "ScoringMatcher", "ExactMatcher", "FuzzyMatcher", "TfidfMatcher", "PhoneticMatcher",
    "EnsembleMatcher", "FellegiSunterMatcher", "EmbeddingMatcher", "available_scorers",
    "GeocodeMatcher", "PointMatcher", "ReverseGeocodeMatcher", "NominatimGeocoder", "PhotonGeocoder", "GoogleGeocoder", "CallableGeocoder",
    "LLMMatcher", "ClaudeLLM", "CallableLLM", "BPSKodeRelasi",
]
