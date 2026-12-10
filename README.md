# bakuwil

Match messy place names, such as birth places, addresses or district names typed by hand, to **your own** administrative / region reference data.

The package grew out of a geocoding workflow for Indonesian civil-registration data, but nothing in it is Indonesia-specific. Bring any reference table (country, state, district, village, health facility …) in any format, plus optional boundary polygons.

Each stage is its own module. Run a single stage, chain stages into a pipeline of your own design, or compare methods side by side. Every stage produces a report and writes outputs wherever you choose, in the formats you choose.

| Stage | Class | What it does |
|---|---|---|
| Normalise | `Normalizer` | Upper-casing, accent folding, punctuation, **whole-word** stopwords (`KAB.`, `KOTA` …), abbreviations, legacy spellings |
| Reference | `Reference` | Your region list from any file. Several name columns (e.g. BPS + Kemendagri names) act as aliases |
| Deterministic | `ExactMatcher` | Equality of normalised names, ambiguity detection |
| Probabilistic | `FuzzyMatcher` | 16 string scorers (WRatio, token-set, Jaro-Winkler, Levenshtein, …) |
| | `TfidfMatcher` | Character n-gram TF-IDF cosine |
| | `PhoneticMatcher` | Soundex / Metaphone / NYSIIS / built-in Indonesian-Malay key |
| | `EnsembleMatcher` | Weighted combination of the above |
| | `FellegiSunterMatcher` | Multi-field probabilistic record linkage, m/u estimated with EM |
| | `EmbeddingMatcher` | Semantic similarity with sentence embeddings |
| Geocoding | `GeocodeMatcher` | Nominatim / Photon / Google / geopy / any function → point → **your** polygons → reference code |
| LLM | `LLMMatcher` | An LLM picks from a shortlist of your reference candidates (it never invents codes) |
| Orchestration | `Pipeline`, `compare` | Cascades, side-by-side method comparison with precision/recall |
| Reports & output | `StepReport`, `PipelineReport`, `OutputConfig` | HTML / Markdown / JSON / Excel reports; csv, xlsx, parquet, feather, json, gpkg … |
| Public data | `BPSKodeRelasi` | BPS ↔ Kemendagri code bridging from `sig.bps.go.id/kode-relasi` |

## Installation

```bash
pip install bakuwil                 # core: exact, fuzzy, phonetic, ensemble, Fellegi-Sunter, reports
pip install "bakuwil[geo]"          # geocoding + polygon overlay (geopandas)
pip install "bakuwil[excel,tfidf]"  # Excel I/O, TF-IDF matcher
pip install "bakuwil[llm]"          # LLM matcher (Claude via the anthropic SDK)
pip install "bakuwil[all]"          # everything except sentence-transformers
```

Python ≥ 3.10.

## Quick start

```python
import bakuwil as rm

ref = rm.Reference(
    "regions.parquet",              # csv, xlsx, parquet, shp, gpkg, … or a DataFrame
    name_col="region_name",
    code_col="region_code",
    alias_cols=["alt_name"],        # extra names for the same region
    normalizer="id_admin",          # preset, dict, or rm.Normalizer(...)
)
data = rm.read_table("places.xlsx")  # all columns read as text, so leading zeros survive

pipe = (
    rm.Pipeline(reference=ref, column="place_of_birth", weight_col="count",
                output={"dir": "output/", "formats": ["parquet", "xlsx"],
                        "reports": ["html", "md", "json", "xlsx"]})
    .add(rm.ExactMatcher())
    .add(rm.FuzzyMatcher("token_set_ratio", threshold=92))
    .add(rm.PhoneticMatcher(threshold=90))
)
res = pipe.run(data)

res.data          # every input row + match_code, match_name, match_score, match_status, match_step, …
res.unmatched     # what is left for manual review
res.report.funnel()
```

Output layout:

```
output/
├── result.parquet / result.xlsx               all rows, in input order, input index kept
├── result_unmatched.parquet / .xlsx
├── report.html / report.md / report.json / report.xlsx
└── steps/01_exact_matched.parquet, 01_exact_unmatched.parquet, 02_fuzzy_…
```

### Each stage on its own

Every matcher has the same call: `matcher.match(data, column, reference) -> StepResult`.

```python
step = rm.FuzzyMatcher("jaro_winkler", threshold=90, top_k=5).match(df, "kecamatan", ref)
step.matched, step.unmatched, step.match_rate
step.report.to_html("fuzzy_report.html")
step.save("out/fuzzy", formats=["csv", "parquet"], reports=["html", "json"])

# continue by hand with the rows that are left (original columns only)
nxt = rm.PhoneticMatcher().match(step.remaining, "kecamatan", ref)
```

### Result columns

| column | meaning |
|---|---|
| `match_code`, `match_name` | matched reference region (null when not matched) |
| `match_score` | 0–100: similarity, or posterior probability × 100 (Fellegi–Sunter), or confidence × 100 (LLM) |
| `match_status` | `matched`, `below_threshold`, `ambiguous`, `no_candidate`, `empty`, `error` |
| `match_method`, `match_step` | algorithm and step that produced the match |
| `match_query` | normalised text that was matched |
| `match_note` | ties, geocoder hit used, LLM reason, … |
| `match_candidates` | ranked shortlist (with `top_k=`) |
| reference columns | the matched region's attributes (`ref_cols=`, `ref_prefix=`) |

Rows where several *different* regions tie for the best score are flagged `ambiguous` instead of being matched by chance. Choose `tie_break="shortest_code"` or `"first"` to force a pick.

Administrative words removed during normalisation still settle ties. `Kab. Bogor` and `Kota Bogor` both normalise to `BOGOR`, but the query's `KAB`/`KOTA` marker picks the right region. A bare `Bogor` stays ambiguous, and a query made only of such words (`"Kota"`) counts as `empty`. Markers are defined per preset (`Normalizer(markers={...})`).

## Choosing a method

`compare()` runs several methods on the same rows. If you have a sample with known codes, it reports precision, recall and F1, plus how often each pair of methods agrees:

```python
cmp = rm.compare(sample, "place", ref, [
    rm.ExactMatcher(),
    rm.FuzzyMatcher("wratio", threshold=90),
    rm.FuzzyMatcher("token_set_ratio", threshold=92, name="tokenset"),
    rm.TfidfMatcher(threshold=80),
    rm.PhoneticMatcher(threshold=88),
], truth_col="true_code")
cmp.summary      # match rate, precision, recall, f1, time per method
cmp.agreement    # method × method agreement
```

See [docs/methods.md](docs/methods.md) for what each method is good at, and for typical thresholds.

### Repeated names: blocking and multi-field linkage

Village and district names repeat a lot. Narrow the search with information you already have:

```python
# 1) blocking: only compare within the known parent (code or name)
rm.FuzzyMatcher(block_on={"kab_code": "kode_kab"}, block_normalize=False)

# 2) hierarchical: match the regency first, then block the district search on it
kab = rm.FuzzyMatcher().match(df, "kabupaten", ref_kab)
df["kab_code"] = kab.data["match_code"]
kec = rm.FuzzyMatcher(block_on={"kab_code": "kode_kab"}, block_normalize=False).match(df, "kecamatan", ref_kec)

# 3) Fellegi-Sunter: weigh several fields together; m/u learned from the data (EM)
fs = rm.FellegiSunterMatcher({"kabupaten": "nama_kab", "provinsi": "nama_prov"}, threshold=90)
res = fs.match(df, "kecamatan", ref_kec)
fs.match_weights()   # fitted m, u and log2(m/u) per field and agreement level
```

## Geocoding with your own boundaries

```python
from bakuwil.geocode import GeocodeMatcher, NominatimGeocoder, PhotonGeocoder

geo = GeocodeMatcher(
    NominatimGeocoder(user_agent="my-project/1.0 (me@example.org)", country_codes="id"),
    boundaries="villages.gpkg",            # shp, zip, gpkg, geojson, (geo)parquet, csv with WKT …
    boundary_code_col="village_code",
    code_transform=7,                      # village polygons → 7-digit district codes in the reference
    query_template="{village}, {district}, {regency}, Indonesia",
    snap_distance=500,                     # metres; rescue points just off the coast/border
    cache="cache/geocode.sqlite",          # resumable; repeated queries are free
)
pipe.add(geo, name="geocode")
```

The matcher walks through the provider's hits until one falls inside a polygon that maps to your reference (and to the block, if `block_on` is set). The coordinates, address and polygon code are kept in `geo_*` columns.

Usage policies: the public Nominatim server allows **at most 1 request per second** and requires an identifying `user_agent`. `bakuwil` enforces that limit when it sees the public URL. Self-host Nominatim or Photon for large jobs (`url=`), or use `GoogleGeocoder(api_key=…)`, `GeopyGeocoder(any_geopy_geocoder)` or `CallableGeocoder(fn)`.

## LLM-assisted matching

For the hard remainder: a fuzzy matcher builds a shortlist from your reference, and the model picks one candidate or answers "none". Decisions are validated against the shortlist and cached.

```python
from bakuwil.llm import LLMMatcher, ClaudeLLM

llm = LLMMatcher(
    ClaudeLLM(model="claude-opus-5-5", effort="low"),
    n_candidates=8,
    context_cols=["full_address"],              # extra record context shown to the model
    ref_context_cols=["nama_kab", "nama_prov"], # parent regions shown with each candidate
    instructions="Values are Indonesian birth places; some are hospital names.",
    cache="cache/llm.sqlite",
    threshold=70,                               # minimum confidence × 100
)
pipe.add(llm, name="llm")
```

- **Credentials:** `ClaudeLLM` uses the official `anthropic` SDK. Sign in once with `ant auth login`, or set `ANTHROPIC_API_KEY`.
- **Refusal fallback:** server-side refusal fallback is on by default (`fallbacks="default"`); turn it off with `fallbacks=None`.
- **Cost:** a run costs roughly one request per `batch_size` unresolved names, and token usage is recorded in the step report. Run the cheaper steps first so only the leftovers reach the LLM.
- **Other models:** pass any function as the backend: `LLMMatcher(lambda system, user, schema: call_my_model(...))`.

## Public BPS ↔ Kemendagri code bridging (Indonesia)

Fetches the public table at <https://sig.bps.go.id/kode-relasi>. No account or cookies are needed.

```python
from bakuwil import BPSKodeRelasi

bps = BPSKodeRelasi(periode_bps="2025_1", periode_dagri="2025")
bps.periods()                          # available period pairs
bps.regencies("11")                    # one level under a parent
df = bps.fetch("desa", parents="32")   # every village of Jawa Barat, wide format with parent columns
ref = bps.to_reference("kec")          # Reference keyed on the BPS code, Kemendagri names as aliases
```

```bash
bakuwil bps periods
bakuwil bps fetch --level kec --periode-bps 2025_1 --periode-dagri 2025 -o kec.parquet -o kec.xlsx
```

- **Code repair:** Kemendagri codes come back dotted (`11.09.07.2008`). The service sometimes drops a trailing zero (`11.1` instead of `11.10`), which is repaired, and `kode_*_dagri_flat` has the undotted form.
- **Caching:** responses are cached under `~/.cache/bakuwil/bps`, so re-runs are offline.
- **Request load:** a nationwide village fetch is about 7,300 requests, so keep the default rate limit.

Boundary polygons are **not** bundled. Use your own (shp, gpkg, geojson, parquet, …).

## Config files and CLI

```bash
bakuwil init my_pipeline.yaml       # example config with every option
bakuwil run my_pipeline.yaml        # --input / --output override the config
bakuwil convert data.sql data.parquet
```

```yaml
input: {path: data/places.xlsx}
column: place_of_birth
reference:
  path: data/regions.parquet
  name_col: region_name
  code_col: region_code
  normalizer: {preset: [id_admin, id_legacy_spelling]}
steps:
  - {type: exact}
  - {type: fuzzy, scorer: token_set_ratio, threshold: 92}
  - type: ensemble
    threshold: 85
    members:
      - {type: fuzzy, scorer: jaro_winkler, weight: 0.4}
      - {type: tfidf, weight: 0.3}
      - {type: phonetic, weight: 0.3}
output: {dir: output/, formats: [parquet, csv], reports: [html, json]}
```

Several references can be defined under `references:` and selected per step with `reference: <name>`.

## Normalisation

```python
rm.Normalizer.presets()   # ['basic', 'en_admin', 'id_admin', 'id_legacy_spelling', 'none']
n = rm.Normalizer.preset("id_admin", "id_legacy_spelling",
                         extra_stopwords=["GAMPONG", "NAGARI"],
                         extra_replacements=[(r"\bSEI\b", "SUNGAI", "re")])
n("Kab. Kotawaringin Barat")   # 'KOTAWARINGIN BARAT'  (stopwords are whole words only)
n("Soerabaja")                 # 'SURABAJA'
n("Sei Tamaluku")              # 'SUNGAI TAMALUKU'
```

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[all,dev]"
.venv/bin/pytest                # offline tests
.venv/bin/pytest -m network     # + live BPS API
```

## License

MIT
