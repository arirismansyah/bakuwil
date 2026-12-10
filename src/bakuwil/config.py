"""Build pipelines from YAML / JSON / dict configs (used by the CLI)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from ._utils import optional_import
from .io import read_table
from .matchers import (
    EmbeddingMatcher,
    EnsembleMatcher,
    ExactMatcher,
    FellegiSunterMatcher,
    FuzzyMatcher,
    PhoneticMatcher,
    TfidfMatcher,
)
from .output import OutputConfig
from .reference import Reference

MATCHERS = {
    "exact": ExactMatcher,
    "deterministic": ExactMatcher,
    "fuzzy": FuzzyMatcher,
    "tfidf": TfidfMatcher,
    "phonetic": PhoneticMatcher,
    "ensemble": EnsembleMatcher,
    "fellegi_sunter": FellegiSunterMatcher,
    "fs": FellegiSunterMatcher,
    "embedding": EmbeddingMatcher,
}


def load_config(config: dict | str | os.PathLike) -> dict[str, Any]:
    if isinstance(config, dict):
        return config
    p = Path(config)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        yaml = optional_import("yaml", "yaml")
        cfg = yaml.safe_load(text)
    else:
        cfg = json.loads(text)
    cfg.setdefault("_base_dir", str(p.parent.resolve()))
    return cfg


def _path(cfg: dict, p: Any) -> Any:
    if isinstance(p, str) and not os.path.isabs(p) and "://" not in p and cfg.get("_base_dir"):
        cand = Path(cfg["_base_dir"]) / p
        return str(cand)
    return p


def build_matcher(spec: dict[str, Any], cfg: dict | None = None) -> tuple[Any, dict[str, Any]]:
    """Return (matcher, step_overrides) from a step spec ``{type: fuzzy, scorer: ..., column: ...}``."""
    cfg = cfg or {}
    spec = dict(spec)
    typ = spec.pop("type").lower()
    overrides = {k: spec.pop(k) for k in ("column", "reference", "name") if k in spec}
    if "name" in overrides:
        spec["name"] = overrides["name"]
    if typ == "ensemble":
        members = []
        for m in spec.pop("members"):
            m = dict(m)
            w = m.pop("weight", 1.0)
            members.append((build_matcher(m, cfg)[0], w))
        return EnsembleMatcher(members, **spec), overrides
    if typ == "geocode":
        from .geocode import GeocodeMatcher, make_geocoder

        g = dict(spec.pop("geocoder"))
        provider = g.pop("provider")
        geocoder = make_geocoder(provider, **g)
        spec["boundaries"] = _path(cfg, spec["boundaries"])
        if spec.get("cache"):
            spec["cache"] = _path(cfg, spec["cache"])
        return GeocodeMatcher(geocoder, **spec), overrides
    if typ in ("point", "reverse_geocode", "reverse"):
        from .geocode import PointMatcher, ReverseGeocodeMatcher, make_geocoder

        if spec.get("cache"):
            spec["cache"] = _path(cfg, spec["cache"])
        if typ == "point":
            spec["boundaries"] = _path(cfg, spec["boundaries"])
            return PointMatcher(**spec), overrides
        g = dict(spec.pop("geocoder"))
        geocoder = make_geocoder(g.pop("provider"), **g)
        if "matcher" in spec:
            spec["matcher"] = build_matcher(spec["matcher"], cfg)[0]
        return ReverseGeocodeMatcher(geocoder, **spec), overrides
    if typ == "llm":
        from .llm import LLMMatcher

        llm_cfg = dict(spec.pop("llm", {}) or {})
        if "candidate_matcher" in spec:
            spec["candidate_matcher"] = build_matcher(spec["candidate_matcher"], cfg)[0]
        if spec.get("cache"):
            spec["cache"] = _path(cfg, spec["cache"])
        backend = llm_cfg.pop("backend", None) or llm_cfg.pop("provider", None)
        return LLMMatcher(llm=backend, llm_kwargs=llm_cfg, **spec), overrides
    if typ not in MATCHERS:
        raise ValueError(f"Unknown step type {typ!r}. Available: {sorted(MATCHERS) + ['geocode', 'point', 'reverse_geocode', 'llm']}")
    return MATCHERS[typ](**spec), overrides


def build_reference(spec: dict[str, Any], cfg: dict) -> Reference:
    spec = dict(spec)
    if "bps" in spec:
        from .sources import BPSKodeRelasi

        b = dict(spec.pop("bps"))
        level = b.pop("level", "desa")
        parents = b.pop("parents", None)
        names = b.pop("names", "both")
        return BPSKodeRelasi(**b).to_reference(level, parents=parents, names=names, **spec)
    spec["data"] = read_table(_path(cfg, spec.pop("path")), **(spec.pop("read", {}) or {}))
    return Reference(**spec)


def pipeline_from_config(config: dict | str | os.PathLike):
    """-> (Pipeline, input DataFrame or None)"""
    from .pipeline import Pipeline

    cfg = load_config(config)
    refs: dict[str, Reference] = {}
    ref_cfg = cfg.get("reference")
    default_ref = build_reference(ref_cfg, cfg) if ref_cfg else None
    for name, spec in (cfg.get("references") or {}).items():
        refs[name] = build_reference(spec, cfg)

    out = cfg.get("output")
    if isinstance(out, dict) and "dir" in out:
        out = {**out, "dir": _path(cfg, out["dir"])}
    elif isinstance(out, str):
        out = _path(cfg, out)
    pipe = Pipeline(reference=default_ref, column=cfg.get("column"), weight_col=cfg.get("weight_col"),
                    output=out, name=cfg.get("name", "pipeline"))
    for spec in cfg.get("steps", []):
        m, ov = build_matcher(spec, cfg)
        ref = ov.get("reference")
        if isinstance(ref, str):
            if ref not in refs:
                raise KeyError(f"Step references unknown reference {ref!r}; define it under 'references'")
            ref = refs[ref]
        pipe.add(m, column=ov.get("column"), reference=ref, name=ov.get("name"))

    data = None
    inp = cfg.get("input")
    if inp:
        inp = dict(inp) if isinstance(inp, dict) else {"path": inp}
        data = read_table(_path(cfg, inp.pop("path")), **inp)
    return pipe, data


EXAMPLE_CONFIG = """\
# bakuwil pipeline config
name: birthplace-matching
input:
  path: data/places.xlsx          # csv, xlsx, parquet, json, sql dump ...
column: place_of_birth            # default column for every step
weight_col: count                 # optional: numeric weights for coverage stats

reference:                        # your own region list (any country)
  path: data/regions.parquet
  name_col: region_name
  code_col: region_code
  alias_cols: [alt_name]
  normalizer: {preset: [id_admin, id_legacy_spelling]}
# or, for Indonesia, the public BPS-Kemendagri bridging table:
# reference:
#   bps: {level: kab, periode_bps: "2025_1", periode_dagri: "2025"}

steps:
  - type: exact
    tie_break: flag
  - type: fuzzy
    scorer: token_set_ratio
    threshold: 92
  - type: ensemble
    threshold: 85
    members:
      - {type: fuzzy, scorer: jaro_winkler, weight: 0.4}
      - {type: tfidf, weight: 0.3}
      - {type: phonetic, algorithm: skeleton_id, weight: 0.3}
  # - type: geocode
  #   geocoder: {provider: nominatim, user_agent: "my-project/1.0 (me@example.org)", country_codes: id}
  #   boundaries: data/boundaries.gpkg
  #   boundary_code_col: region_code
  #   cache: cache/geocode.sqlite
  # - type: point                 # coordinates -> your polygons (offline)
  #   lat_col: latitude
  #   lon_col: longitude
  #   boundaries: data/boundaries.gpkg
  #   boundary_code_col: region_code
  #   validate: {declared_code: region_code}
  # - type: reverse_geocode       # coordinates -> provider address -> match
  #   lat_col: latitude
  #   lon_col: longitude
  #   geocoder: {provider: nominatim, user_agent: "my-project/1.0 (me@example.org)"}
  #   fields: [county, city]
  #   cache: cache/reverse.sqlite
  # - type: llm                   # any model: claude:..., openai:..., gemini:..., ollama:..., litellm:...
  #   llm: {backend: "claude:claude-opus-5-5", effort: low}
  #   # llm: {backend: "ollama:qwen2.5:7b"}                      # local, no key
  #   # llm: {backend: "openai_compatible", model: my-model, base_url: "http://gpu-box:8000/v1"}
  #   ref_context_cols: [parent_name]
  #   cache: cache/llm.sqlite

output:
  dir: output/
  formats: [parquet, csv]         # csv tsv xlsx parquet feather json jsonl pickle
  reports: [html, json, md, xlsx]
  save_steps: true
  timestamp: false
"""
