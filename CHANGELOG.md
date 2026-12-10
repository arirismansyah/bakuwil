# Changelog

## 0.1.0 (unreleased)

First release.

- `Normalizer` with presets (`basic`, `id_admin`, `id_legacy_spelling`, `en_admin`), whole-word stopwords,
  abbreviations, regex/substring replacements.
- `Reference` from any table/boundary file with alias name columns.
- Matchers: `ExactMatcher`, `FuzzyMatcher` (16 RapidFuzz scorers), `TfidfMatcher`, `PhoneticMatcher`,
  `EnsembleMatcher`, `FellegiSunterMatcher` (EM-estimated m/u), `EmbeddingMatcher`.
- Blocking, ambiguity detection / tie-breaking, query de-duplication, ranked candidates.
- `GeocodeMatcher` with Nominatim, Photon, Google, geopy and callable providers, SQLite cache,
  rate limiting, point-in-polygon overlay with optional snapping, code transforms.
- `LLMMatcher` (Claude via the anthropic SDK, or any callable) choosing from a reference shortlist,
  with cached decisions.
- `Pipeline` cascades, `compare()` with precision/recall/F1 and agreement matrix.
- Step and pipeline reports as HTML, Markdown, JSON, Excel; outputs in csv, tsv, xlsx, parquet,
  feather, json, jsonl, pickle and geo formats via `OutputConfig`.
- `BPSKodeRelasi` client for the public BPS <-> Kemendagri code bridging service.
- CLI: `bakuwil run | init | bps | convert`.
