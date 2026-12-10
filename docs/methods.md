# Matching methods: what to use when

All scores are 0–100. Thresholds below are starting points. Tune them on a labelled sample with `rm.compare(..., truth_col=...)`, and read the score distribution in each step report.

## Deterministic

**`ExactMatcher`**: equality after normalisation. Fast and safe; ties between different regions become `ambiguous`.

- **Strict vs. tolerant:** with `normalizer=Normalizer(case="upper", remove_punct=False, strip_accents=False)` it is a strict uppercase join. With the `id_admin` preset, `Kab. Bogor` = `KABUPATEN BOGOR` = `Bogor`.
- **Old notebook behaviour:** `tie_break="shortest_code"` reproduces the old "take the shortest code" rule.

## String similarity (`FuzzyMatcher(scorer=...)`)

| scorer | good for | typical threshold |
|---|---|---|
| `wratio` | general messy free text (a weighted mix of the ratios below) | 88–92 |
| `token_set_ratio` | extra or missing words, different word order (`Bogor Kab` ↔ `Kab Bogor Jawa Barat`) | 90–95 |
| `token_sort_ratio` | word order only | 88–92 |
| `partial_ratio`, `partial_token_set_ratio` | the name is embedded in longer text (`RSUD KAB BOGOR`) | 92–95 (false positives on short names) |
| `jaro_winkler` | short names, typos towards the end, shared prefixes | 90–94 |
| `levenshtein`, `damerau_levenshtein`, `osa` | plain typing errors; Damerau/OSA also count swapped letters | 85–90 |
| `indel`, `lcs`, `ratio`, `qratio` | classic edit-based ratios | 85–90 |
| `prefix` | names truncated by a field-length limit | 90+ |

`candidates=` sets how many distinct names are kept per query, and `min_candidate_score=` prunes them. Distinct queries are scored once: 1,000,000 rows with 5,000 distinct spellings cost 5,000 comparisons against the reference.

## TF-IDF (`TfidfMatcher`)

Cosine similarity of character n-grams (2–4, within word boundaries by default). Fragments common in your reference (`KOTA`, `BARU`, `JAYA`) automatically count for less. Robust to glued or split words (`KOTABANDUNG`) and to long noisy strings. Threshold ~75–85.

## Phonetic (`PhoneticMatcher`)

Encodes each word by sound before comparing, then blends that with the plain score (`blend=0.6`):

- **`skeleton_id`** (built in): an Indonesian/Malay key that maps pre-1972 spellings to modern ones (`OE→U`, `DJ→J`, `TJ→C`, old `J→Y`) and merges similar sounds.
- **`soundex`** (built in), and `metaphone`, `nysiis`, `mra` (need `bakuwil[phonetic]`): English-centric keys.

It catches `TJIREBON`/`CIREBON`, `SOERABAJA`/`SURABAYA` and `SIMEULEU`/`SIMEULUE`. On its own it collides more, so keep the threshold high (88–95) or use it inside an ensemble.

## Ensemble (`EnsembleMatcher`)

Weighted mean (or `max`, `min`, `geometric_mean`) of several scoring matchers' scores. A good general default is Jaro-Winkler 0.4 + TF-IDF 0.3 + phonetic 0.3, at a threshold of ~85.

## Fellegi–Sunter (`FellegiSunterMatcher`)

The classic probabilistic record-linkage model, and the right tool when **several fields** are available (village + district + regency) and names repeat.

1. **Candidates:** for each record, candidate regions are pre-selected on the main name (`candidates=20`).
2. **Agreement levels:** each field gets an agreement level from a similarity (`comparator="jaro_winkler"`) cut at `levels=(1.0, 0.92, 0.80)`.
3. **EM estimation:** EM estimates, per field and level, *m* = P(agreement | true match) and *u* = P(agreement | non-match), plus the match prevalence.
4. **Posterior:** each pair gets the posterior P(match | agreement pattern). `match_score` is that probability × 100 (threshold ~90).

Check `matcher.match_weights()` to see how much each field contributes (log2 m/u). With few candidate pairs (< `min_pairs`), EM is skipped and the defaults are used, or pass `m=`, `u=` and `prior=` yourself.

## Embeddings (`EmbeddingMatcher`)

Cosine similarity of sentence embeddings (default: multilingual MiniLM, or any `encoder=` function). Useful when names differ in *wording* rather than spelling: translations, descriptive names. Needs `bakuwil[embedding]`.

## Geocoding (`GeocodeMatcher`)

Use it when the text describes a place that is not itself in the reference: a hospital, a street, a hamlet. The steps are text → coordinates (geocoder) → polygon (your boundaries) → reference code.

- **Scoring:** a point inside a polygon scores 100, or the provider's confidence × 100 when it gives one (Google).
- **Blocking as a check:** `block_on` turns the geocoder into a check. A point that falls outside the record's known regency is rejected.
- **Geocoder quality:** quality depends on the geocoder and on how specific the query is. Use `query_template` to add context (district, regency, country).

## Reverse geocoding (`PointMatcher`, `ReverseGeocodeMatcher`)

For records that already carry coordinates.

- **`PointMatcher`:** point-in-polygon against your boundaries. It is exact (score 100, or `snap_score` for snapped points), offline and fast. With `validate=` it turns into a data-quality check: it compares the code or name the record declares with the region its coordinates fall in.
- **`ReverseGeocodeMatcher`:** use it when you have no polygons. Quality depends on the provider's address data and on choosing the right `fields`. Pair it with a parent block (`block_on={"rev_city": ...}`) so a district name that exists in many regencies is not guessed.

## LLM (`LLMMatcher`)

Best for the long tail: facility names, local or colloquial names, heavy abbreviations, mixed languages.

- **Shortlist only:** the model only chooses among the shortlist built from your reference, and may answer "none".
- **Context:** give it record context (`context_cols`) and parent regions of each candidate (`ref_context_cols`).
- **Threshold:** it is applied to the model's stated confidence (default 70).
- **Running cost:** decisions are cached, so put the cheaper methods before it in the pipeline.

## Suggested cascades

- **Clean admin names (government lists):** exact → fuzzy `token_set_ratio` 92 → phonetic 90.
- **Free text with parents available:** exact (blocked) → Fellegi–Sunter on name + parents → fuzzy (blocked) → LLM.
- **Records with GPS:** `PointMatcher` with `validate=` first, then text matching for rows without usable coordinates.
- **Free text, no parents (birth places, addresses):** exact on regency → fuzzy on regency → geocode with template → LLM. Match the finest level (village) only with blocking or context. Nationwide village-name matching without context produces false positives.
