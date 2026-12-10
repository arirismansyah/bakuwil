# Changelog

## 0.2.0 (2026-12-10)

### Added
- **Reverse geocoding.**
  - `PointMatcher`: assigns coordinates to *your* boundary polygons and then to reference regions,
    offline. With `validate=` it checks declared codes or names against the location (`geo_check`:
    consistent / inconsistent / no_declared / not_located).
  - `ReverseGeocodeMatcher`: gets the address at each point from a provider, then matches the full
    address, chosen components or a template with any matcher (which can block on `rev_*` components).
  - `reverse()` / `reverse_many()` on every geocoder: Nominatim `/reverse`, Photon `/reverse`,
    Google `latlng=` (with `result_type=`), geopy, and `CallableGeocoder(reverse_fn=...)`.
    Results are cached per rounded point.
  - `parse_coords()`: accepts comma decimals, a combined `"lat, lon"` column and unicode minus signs.
    Detects swapped lat/lon, `(0, 0)` placeholders and invalid values.
- Config step types `point` and `reverse_geocode`.
- Reports render small summary tables from step extras (e.g. validation counts).

### Fixed
- Geocoders now send a `bakuwil/<version>` User-Agent by default (`user_agent=` to override).
  Photon rejected the default `python-requests` agent with HTTP 403, so `PhotonGeocoder` failed
  on the public server.

## 0.1.1 (2026-12-10)

- README restyled: badges, report screenshot, provider tables, FAQ; links now absolute so they work on PyPI.
- HTML report: pipeline info shown as readable text instead of raw JSON; empty score bins no longer draw a bar.

## 0.1.0 (2026-12-10)

First release.

- `Normalizer` with presets (`basic`, `id_admin`, `id_legacy_spelling`, `en_admin`), KAB/KOTA-style markers that resolve ties, whole-word stopwords,
  abbreviations, regex/substring replacements.
- `Reference` from any table/boundary file with alias name columns.
- Matchers: `ExactMatcher`, `FuzzyMatcher` (16 RapidFuzz scorers), `TfidfMatcher`, `PhoneticMatcher`,
  `EnsembleMatcher`, `FellegiSunterMatcher` (EM-estimated m/u), `EmbeddingMatcher`.
- Blocking, ambiguity detection / tie-breaking, query de-duplication, ranked candidates.
- `GeocodeMatcher` with Nominatim, Photon, Google, geopy and callable providers, SQLite cache,
  rate limiting, Google quota retries / fail-fast on bad keys / 30-day cache expiry, point-in-polygon overlay with optional snapping, code transforms.
- `LLMMatcher` choosing from a reference shortlist with cached decisions, for any model: Claude
  (anthropic SDK), any OpenAI-compatible server (OpenAI, Azure, Gemini, Ollama, vLLM, OpenRouter, Groq, ...),
  LiteLLM, or a callable; `"provider:model"` shortcuts.
- `Pipeline` cascades, `compare()` with precision/recall/F1 and agreement matrix.
- Step and pipeline reports as HTML, Markdown, JSON, Excel; outputs in csv, tsv, xlsx, parquet,
  feather, json, jsonl, pickle and geo formats via `OutputConfig`.
- `BPSKodeRelasi` client for the public BPS <-> Kemendagri code bridging service.
- CLI: `bakuwil run | init | bps | convert`.
