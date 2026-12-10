# Changelog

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
