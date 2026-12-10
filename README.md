# bakuwil

[![PyPI](https://img.shields.io/pypi/v/bakuwil)](https://pypi.org/project/bakuwil/)
[![Python](https://img.shields.io/pypi/pyversions/bakuwil)](https://pypi.org/project/bakuwil/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)

Match **messy place names** (birth places, addresses, district names typed by hand) to **your own administrative or region reference data**, and get every row back with a code, a score and a reason.

The package grew out of a geocoding workflow for Indonesian civil-registration data, but nothing in it is Indonesia-specific. You bring any reference table, in any format, plus optional boundary polygons. The table can list countries, states, districts, villages, health facilities or anything else with a name and a code.

<img src="https://raw.githubusercontent.com/arirismansyah/bakuwil/main/docs/images/report.png" alt="bakuwil pipeline report: funnel per matching step, match rate and status" width="100%">

## ✨ Features

* **Every stage is a module**: normalise → exact → fuzzy / probabilistic → geocode → LLM. Run one stage on its own, or chain them into a pipeline of your own design.
* **Pick your probabilistic method**: 16 string scorers, TF-IDF, phonetic (with an Indonesian/Malay key for old spellings like *Soerabaja*), ensembles, **Fellegi–Sunter** record linkage with EM, and embeddings.
* **Compare methods** on a labelled sample: precision, recall, F1 and agreement per method.
* **Geocoding with your own boundaries**: Nominatim, Photon, **Google**, any geopy geocoder or your own function. Points are overlaid on *your* polygons (shp, gpkg, geojson, parquet …), and a SQLite cache makes runs resumable.
* **Reverse geocoding**: coordinates → region with your polygons (offline), including a check of declared codes against GPS. Or coordinates → address from a provider → matched to your reference.
* **LLM-assisted matching with any model**: Claude, OpenAI, Gemini, Azure, Ollama, vLLM, OpenRouter, Groq, LiteLLM … The model picks only from candidates in your reference, so it never invents codes.
* **Careful by default**: ties between different regions are flagged `ambiguous` instead of guessed, and `Kab. Bogor` vs `Kota Bogor` is settled by the `KAB`/`KOTA` marker.
* **Reports for every step**: HTML, Markdown, JSON or Excel, with a funnel, score distribution, most frequent unmatched values and weighted coverage.
* **Output where and how you want**: csv, xlsx, parquet, feather, json, gpkg …, with per-step matched/unmatched files.
* **Public BPS ↔ Kemendagri code bridging** for Indonesia, straight from `sig.bps.go.id`.
* **Config file + CLI**: `bakuwil run pipeline.yaml`.

---

## 🛠️ Requirements

* **Python 3.10** or newer
* Optional, per feature: `geopandas` (geocoding/overlay), `openpyxl` (Excel), `scikit-learn` (TF-IDF), an LLM provider, a Google Maps API key. See the extras below.

## 🚀 Installation

```bash
pip install bakuwil
```

| Extra | Adds | Install |
|---|---|---|
| *(core)* | exact, fuzzy, phonetic, ensemble, Fellegi–Sunter, reports, BPS client, OpenAI-compatible LLMs | `pip install bakuwil` |
| `geo` | geocoding + polygon overlay | `pip install "bakuwil[geo]"` |
| `excel` | read/write `.xlsx` | `pip install "bakuwil[excel]"` |
| `tfidf` | TF-IDF matcher | `pip install "bakuwil[tfidf]"` |
| `phonetic` | Metaphone / NYSIIS / MRA | `pip install "bakuwil[phonetic]"` |
| `claude` | Claude via the `anthropic` SDK | `pip install "bakuwil[claude]"` |
| `litellm` | any LiteLLM provider (Bedrock, Vertex, …) | `pip install "bakuwil[litellm]"` |
| `embedding` | sentence-transformers | `pip install "bakuwil[embedding]"` |
| `all` | everything except `embedding` and `litellm` | `pip install "bakuwil[all]"` |

---

## ⚡ Quick start

```python
import bakuwil as bw

ref = bw.Reference(
    "regions.parquet",              # csv, xlsx, parquet, shp, gpkg … or a DataFrame
    name_col="region_name",
    code_col="region_code",
    alias_cols=["alt_name"],        # extra names for the same region
    normalizer="id_admin",          # preset, dict, or bw.Normalizer(...)
)
data = bw.read_table("places.xlsx")  # all columns read as text: leading zeros survive

pipe = (
    bw.Pipeline(reference=ref, column="place_of_birth", weight_col="count",
                output={"dir": "output/", "formats": ["parquet", "xlsx"],
                        "reports": ["html", "md", "json", "xlsx"]})
    .add(bw.ExactMatcher())
    .add(bw.FuzzyMatcher("token_set_ratio", threshold=92))
    .add(bw.PhoneticMatcher(threshold=90))
)
res = pipe.run(data)

res.data             # every input row + match_code, match_name, match_score, match_status, match_step …
res.unmatched        # what is left for manual review
res.report.funnel()  # matched per step, cumulative rate, time
```

Each step only receives the rows the previous steps couldn't match. The output folder looks like this:

```
output/
├── result.parquet / result.xlsx          all rows, input order and index kept
├── result_unmatched.parquet / .xlsx
├── report.html / .md / .json / .xlsx
└── steps/01_exact_matched.parquet, 01_exact_unmatched.parquet, 02_fuzzy_…
```

---

## 🧩 Building blocks

| Stage | Class | What it does |
|---|---|---|
| Normalise | `Normalizer` | Case and accent folding, punctuation, **whole-word** stopwords (`KAB.`, `KOTA` …), abbreviations, legacy spellings |
| Reference | `Reference` | Your region list from any file. Several name columns (e.g. BPS + Kemendagri names) act as aliases |
| Deterministic | `ExactMatcher` | Equality of normalised names, with ambiguity detection |
| Probabilistic | `FuzzyMatcher`, `TfidfMatcher`, `PhoneticMatcher`, `EnsembleMatcher`, `FellegiSunterMatcher`, `EmbeddingMatcher` | See [choosing a method](#-choosing-a-method) |
| Geocoding | `GeocodeMatcher` | Text → coordinates → **your** polygon → reference code |
| Reverse geocoding | `PointMatcher`, `ReverseGeocodeMatcher` | Coordinates → your polygon (offline), or coordinates → provider address → reference |
| LLM | `LLMMatcher` | A model picks from a shortlist of your reference candidates |
| Orchestration | `Pipeline`, `compare` | Cascades; side-by-side method comparison |
| Output | `OutputConfig`, `StepReport`, `PipelineReport` | Where files go, which formats, which reports |
| Public data | `BPSKodeRelasi` | BPS ↔ Kemendagri code bridging |

Every matcher works the same way: `matcher.match(data, column, reference) -> StepResult`.

```python
step = bw.FuzzyMatcher("jaro_winkler", threshold=90, top_k=5).match(df, "kecamatan", ref)
step.matched, step.unmatched, step.match_rate
step.report.to_html("fuzzy_report.html")
step.save("out/fuzzy", formats=["csv", "parquet"], reports=["html", "json"])

# continue by hand with the rows that are left (original columns only)
nxt = bw.PhoneticMatcher().match(step.remaining, "kecamatan", ref)
```

<details>
<summary>Columns added to your data</summary>

| Column | Meaning |
|---|---|
| `match_code`, `match_name` | Matched reference region (null when not matched) |
| `match_score` | 0–100: similarity, or posterior probability × 100 (Fellegi–Sunter), or confidence × 100 (LLM) |
| `match_status` | `matched`, `below_threshold`, `ambiguous`, `no_candidate`, `empty`, `error` |
| `match_method`, `match_step` | Algorithm and step that produced the match |
| `match_query` | The normalised text that was matched |
| `match_note` | Ties, marker used, geocoder hit, LLM reason … |
| `match_candidates` | Ranked shortlist (with `top_k=`) |
| `geo_*` | Coordinates, address and polygon code (geocode step) |
| reference columns | Attributes of the matched region (`ref_cols=`, `ref_prefix=`) |

</details>

---

## 🔎 Choosing a method

| Method | Good for | Typical threshold |
|---|---|---|
| `ExactMatcher()` | Clean official names | 100 |
| `FuzzyMatcher("wratio")` | General messy free text | 88–92 |
| `FuzzyMatcher("token_set_ratio")` | Extra or missing words, word order | 90–95 |
| `FuzzyMatcher("jaro_winkler")` | Short names, typos near the end | 90–94 |
| `FuzzyMatcher("partial_ratio")` | The name is embedded in longer text (`RSUD KAB BOGOR`) | 92–95 |
| `TfidfMatcher()` | Glued or split words (`KOTABANDUNG`), long noisy strings | 75–85 |
| `PhoneticMatcher()` | Spelling variants, old spellings (`TJIREBON` → `CIREBON`) | 88–95 |
| `EnsembleMatcher([...])` | A balanced mix of the above | ~85 |
| `FellegiSunterMatcher({...})` | Several fields (village + district + regency), repeated names | ~90 (probability × 100) |
| `EmbeddingMatcher()` | Different *wording*: translations, descriptive names | ~85 |

All 16 string scorers are listed by `bw.available_scorers()`. The [methods guide](https://github.com/arirismansyah/bakuwil/blob/main/docs/methods.md) explains each method and suggests cascades.

Not sure which one fits your data? Measure it on a sample with known codes:

```python
cmp = bw.compare(sample, "place", ref, [
    bw.ExactMatcher(),
    bw.FuzzyMatcher("wratio", threshold=90),
    bw.FuzzyMatcher("token_set_ratio", threshold=92, name="tokenset"),
    bw.TfidfMatcher(threshold=80),
    bw.PhoneticMatcher(threshold=88),
], truth_col="true_code")

cmp.summary      # match rate, precision, recall, f1, time per method
cmp.agreement    # method × method agreement
```

### 🏘️ Repeated names

Village and district names repeat a lot. Narrow the search with what you already know:

```python
# Blocking: only compare within the known parent (code or name)
bw.FuzzyMatcher(block_on={"kab_code": "kode_kab"}, block_normalize=False)

# Hierarchical: match the regency first, then block the district search on it
kab = bw.FuzzyMatcher().match(df, "kabupaten", ref_kab)
df["kab_code"] = kab.data["match_code"]
kec = bw.FuzzyMatcher(block_on={"kab_code": "kode_kab"}, block_normalize=False).match(df, "kecamatan", ref_kec)

# Fellegi-Sunter: weigh several fields together; m/u probabilities learned with EM
fs = bw.FellegiSunterMatcher({"kabupaten": "nama_kab", "provinsi": "nama_prov"}, threshold=90)
res = fs.match(df, "kecamatan", ref_kec)
fs.match_weights()   # fitted m, u and log2(m/u) per field and agreement level
```

Words removed during normalisation still settle ties. `Kab. Bogor` and `Kota Bogor` both normalise to `BOGOR`, but the `KAB`/`KOTA` marker in the query picks the right region. A bare `Bogor` stays `ambiguous`, and a query made only of such words (`"Kota"`) counts as `empty`.

---

## 🌍 Geocoding with your own boundaries

```python
from bakuwil.geocode import GeocodeMatcher, NominatimGeocoder

geo = GeocodeMatcher(
    NominatimGeocoder(user_agent="my-project/1.0 (me@example.org)", country_codes="id"),
    boundaries="villages.gpkg",           # shp, zip, gpkg, geojson, (geo)parquet, csv with WKT …
    boundary_code_col="village_code",
    code_transform=7,                     # village polygon code → 7-digit district code in the reference
    query_template="{village}, {district}, {regency}, Indonesia",
    snap_distance=500,                    # metres: rescue points just off the coast or a border
    cache="cache/geocode.sqlite",         # resumable; repeated queries are free
)
pipe.add(geo, name="geocode")
```

The matcher tries the provider's hits in order until one falls inside a polygon that maps to your reference, and to the block if `block_on` is set. Coordinates, address and polygon code are kept in the `geo_*` columns.

| Provider | Class | Key | Default pace |
|---|---|---|---|
| OpenStreetMap Nominatim | `NominatimGeocoder(user_agent=...)` | none, but a `user_agent` naming your app is required | 1 req/s on the public server (enforced) |
| Photon (Komoot) | `PhotonGeocoder()` | none | 2 req/s |
| Google Maps | `GoogleGeocoder()` | `GOOGLE_MAPS_API_KEY` or `api_key=` | 4 parallel requests |
| Any geopy geocoder | `GeopyGeocoder(geopy_obj)` | per service | 1 req/s |
| Your own function | `CallableGeocoder(fn)` | – | – |

<details>
<summary>Using Google</summary>

```python
from bakuwil.geocode import GoogleGeocoder

google = GoogleGeocoder(components="country:ID", region="id", language="id")  # key from GOOGLE_MAPS_API_KEY
geo = GeocodeMatcher(google, boundaries="villages.gpkg", boundary_code_col="village_code",
                     cache="cache/google.sqlite")
```

* The key must have the **Geocoding API** enabled. Requests are billed by Google.
* `OVER_QUERY_LIMIT` is retried with backoff. A rejected key (`REQUEST_DENIED`) stops the run at once instead of failing every row.
* Cached Google results are re-fetched after **30 days**, in line with Google Maps Platform terms on temporary caching. Check the terms that apply to you, and set `cache_max_age_days=` if needed.
* The key is never written to the cache or to reports.

</details>

> For big jobs, self-host Nominatim or Photon (`url=`) rather than loading the public servers.

---

## 📍 Reverse geocoding (coordinates → region)

Use this when your records already have coordinates (survey GPS, facility locations …).

### Offline, with your own polygons: `PointMatcher`

```python
from bakuwil.geocode import PointMatcher

pt = PointMatcher(
    boundaries="villages.gpkg", boundary_code_col="village_code",
    lat_col="latitude", lon_col="longitude",      # or coords_col="gps" holding "-6.59, 106.79"
    code_transform=7,                             # village polygon → district code in the reference
    snap_distance=200,                            # metres: points just off the coast or a border
    validate={"declared_kab": "kode_kab"},        # check what the record declares against its location
)
res = pt.match(df, None, ref_kec)
res.data[["latitude", "longitude", "match_code", "geo_check"]]
res.extra["validation"]   # {'geo_check': {'consistent': 9120, 'inconsistent': 312, 'not_located': 41, ...}}
```

* No API calls: it runs as a fast spatial join, and the coordinates never leave your machine.
* Messy coordinates are cleaned first: comma decimals (`-6,59`), swapped lat/lon (noted as `lat/lon swapped`), `(0, 0)` placeholders and unreadable values (`empty` / `error`, with the reason in `match_note`).
* `geo_check` is one of `consistent`, `inconsistent`, `no_declared` or `not_located`. With several `validate` pairs you get one `geo_check_<column>` per pair. The counts appear in the step report.

### Online, via a provider: `ReverseGeocodeMatcher`

Use this when you don't have polygons, or need the address itself. The provider returns an address, and that text is matched to your reference with any matcher.

```python
from bakuwil.geocode import ReverseGeocodeMatcher, NominatimGeocoder

rev = ReverseGeocodeMatcher(
    NominatimGeocoder(user_agent="my-project/1.0 (me@example.org)"),
    lat_col="latitude", lon_col="longitude",
    fields=["city_district", "suburb"],           # address parts to match, first non-empty wins
    matcher=bw.FuzzyMatcher("token_set_ratio", threshold=90,
                            block_on={"rev_city": "nama_kab"}),  # check the parent too
    cache="cache/reverse.sqlite",
)
res = rev.match(df, None, ref_kec)   # adds rev_text, rev_<component> columns and geo_address
```

* `fields` can be `None` (the full address), a list of component keys tried in order, or a template like `"{county}, {state}"`.
* Every address component becomes a `rev_<key>` column, so the inner matcher can block on it.
* Providers: `NominatimGeocoder` (`reverse_zoom=`), `PhotonGeocoder`, `GoogleGeocoder` (`result_type="administrative_area_level_2"`), `GeopyGeocoder`, `CallableGeocoder(reverse_fn=...)`.

> Component names differ between providers and countries. In Jakarta, Nominatim puts the district (*kecamatan*) in `suburb` while Photon calls it `district`, and Photon's `state` can be coarse (`"Jawa"`). Run a small sample first and look at the `rev_*` columns before picking `fields` and blocks.

---

## 🤖 LLM-assisted matching (any model)

For the hard remainder: a fuzzy matcher builds a shortlist from your reference, and the model picks one candidate or answers "none". Answers are validated against the shortlist and cached.

```python
from bakuwil.llm import LLMMatcher

llm = LLMMatcher(
    "openai:<model>",                           # or any provider below
    n_candidates=8,
    context_cols=["full_address"],              # extra record context shown to the model
    ref_context_cols=["nama_kab", "nama_prov"], # parent regions shown with each candidate
    instructions="Values are Indonesian birth places; some are hospital names.",
    cache="cache/llm.sqlite",
    threshold=70,                               # minimum confidence × 100
)
pipe.add(llm, name="llm")
```

| You write | Talks to | Key (environment variable) |
|---|---|---|
| `"claude:claude-opus-5-5"` | Anthropic Claude (official SDK, needs `[claude]`) | `ANTHROPIC_API_KEY` or `ant auth login` |
| `"openai:<model>"` | OpenAI | `OPENAI_API_KEY` |
| `"gemini:<model>"` | Google Gemini | `GEMINI_API_KEY` |
| `"azure:<deployment>"` + `llm_kwargs={"base_url": ...}` | Azure OpenAI | `AZURE_OPENAI_API_KEY` |
| `"ollama:<model>"`, `"lmstudio:…"`, `"vllm:…"`, `"llamacpp:…"` | Local servers | – |
| `"openrouter:…"`, `"groq:…"`, `"together:…"`, `"deepseek:…"`, `"mistral:…"` | Hosted APIs | `<PROVIDER>_API_KEY` |
| `"openai_compatible"` + `model=`, `base_url=` | Any other OpenAI-compatible server | `api_key=` / `api_key_env=` |
| `"litellm:<model>"` | Anything LiteLLM supports (Bedrock, Vertex …) | per LiteLLM |
| a function `fn(system, user, schema)` | Your own code | – |

<details>
<summary>How it handles different models</summary>

* **JSON output**: it asks for a strict JSON schema first. If the server doesn't support that, it falls back to JSON mode and then to plain prompting, and remembers what works.
* **Messy replies**: answers wrapped in ```` ``` ````, surrounded by prose or containing `<think>` blocks are still read. A malformed answer gets one corrective retry.
* **Usage tracking**: token counts and request numbers are recorded in the step report (`res.step("llm").extra["llm_usage"]`).
* **Cost control**: run the cheaper steps first, so only the leftovers reach the model. Lower `batch_size` if replies get truncated.

</details>

---

## 🇮🇩 BPS ↔ Kemendagri code bridging

Fetches the public table at [sig.bps.go.id/kode-relasi](https://sig.bps.go.id/kode-relasi). No account or cookies are needed.

```python
from bakuwil import BPSKodeRelasi

bps = BPSKodeRelasi(periode_bps="2025_1", periode_dagri="2025")
bps.periods()                          # available period pairs
bps.regencies("11")                    # one level under a parent
df = bps.fetch("desa", parents="32")   # every village of Jawa Barat, with parent columns
ref = bps.to_reference("kec")          # Reference keyed on the BPS code, Kemendagri names as aliases
```

```bash
bakuwil bps periods
bakuwil bps fetch --level kec --periode-bps 2025_1 --periode-dagri 2025 -o kec.parquet -o kec.xlsx
```

* Kemendagri codes come back dotted (`11.09.07.2008`). The service sometimes drops a trailing zero (`11.1` for `11.10`); this is repaired. `kode_*_dagri_flat` has the undotted form.
* Responses are cached in `~/.cache/bakuwil/bps`, so re-runs work offline.
* A nationwide village fetch is about 7,300 requests: please keep the default rate limit.

> Boundary polygons are **not** bundled. Use your own (shp, gpkg, geojson, parquet …).

---

## ⚙️ Config file & CLI

```bash
bakuwil init my_pipeline.yaml       # example config with every option
bakuwil run my_pipeline.yaml        # --input / --output override the config
bakuwil convert data.sql data.parquet
```

<details>
<summary>Example <code>pipeline.yaml</code></summary>

```yaml
input: {path: data/places.xlsx}
column: place_of_birth
weight_col: count

reference:
  path: data/regions.parquet
  name_col: region_name
  code_col: region_code
  normalizer: {preset: [id_admin, id_legacy_spelling]}
# or, for Indonesia:
# reference:
#   bps: {level: kab, periode_bps: "2025_1", periode_dagri: "2025"}

steps:
  - {type: exact}
  - {type: fuzzy, scorer: token_set_ratio, threshold: 92}
  - type: ensemble
    threshold: 85
    members:
      - {type: fuzzy, scorer: jaro_winkler, weight: 0.4}
      - {type: tfidf, weight: 0.3}
      - {type: phonetic, weight: 0.3}
  - type: llm
    llm: {backend: "ollama:qwen2.5:7b"}
    cache: cache/llm.sqlite

output: {dir: output/, formats: [parquet, csv], reports: [html, json]}
```

Several references can be defined under `references:` and picked per step with `reference: <name>`.

</details>

---

## 🔤 Normalisation

```python
bw.Normalizer.presets()   # ['basic', 'en_admin', 'id_admin', 'id_legacy_spelling', 'none']

n = bw.Normalizer.preset("id_admin", "id_legacy_spelling",
                         extra_stopwords=["GAMPONG", "NAGARI"],
                         extra_replacements=[(r"\bSEI\b", "SUNGAI", "re")])
n("Kab. Kotawaringin Barat")   # 'KOTAWARINGIN BARAT'  (stopwords are removed as whole words only)
n("Soerabaja")                 # 'SURABAJA'
n("Sei Tamaluku")              # 'SUNGAI TAMALUKU'
n.markers_of("Kab. Bogor")     # 'KAB'
```

---

## ❓ FAQ

**Does it only work for Indonesia?**
No. Use any reference table and the `basic` or `en_admin` preset, or define your own stopwords, abbreviations and markers. The Indonesian presets and the BPS client are extras.

**Why is a row `ambiguous` instead of matched?**
Several *different* regions scored the same (e.g. a village name that exists in many districts). Add `block_on=` or more fields (Fellegi–Sunter), or force a pick with `tie_break="shortest_code"` / `"first"`.

**How do I choose thresholds?**
Run `bw.compare(..., truth_col=...)` on a few hundred rows with known codes. Then read the score distribution in each step report.

**My data already has GPS coordinates. Can I check them against the declared region?**
Yes. Use `PointMatcher(..., validate={"declared_code": "region_code"})` and read the `geo_check` column. It runs fully offline against your own polygons.

**Can I stop a long geocoding or LLM run and continue later?**
Yes. Give the step a `cache=` path; finished queries are reused on the next run.

**Is my data sent anywhere?**
Only by the steps you add: geocoding sends query text to the geocoder you chose, and the LLM step sends unresolved names, their context columns and candidates to your model. Everything else runs locally.

---

## 📦 Dependencies

* [`pandas`](https://pandas.pydata.org/), [`numpy`](https://numpy.org/), [`pyarrow`](https://arrow.apache.org/): data handling and parquet
* [`rapidfuzz`](https://github.com/rapidfuzz/RapidFuzz): fast string similarity
* `requests`, `tqdm`, `pydantic`: HTTP, progress bars, validation
* Optional: `geopandas` / `shapely` / `pyogrio`, `openpyxl`, `scikit-learn`, `jellyfish`, `anthropic`, `litellm`, `sentence-transformers`, `pyyaml`

## 🤝 Credits

* **[BPS SIG kode-relasi](https://sig.bps.go.id/kode-relasi)**: public BPS ↔ Kemendagri region code bridging
* **[OpenStreetMap](https://www.openstreetmap.org/copyright)** contributors via [Nominatim](https://nominatim.org/) and [Photon](https://photon.komoot.io/)
* **[RapidFuzz](https://github.com/rapidfuzz/RapidFuzz)** and **[GeoPandas](https://geopandas.org/)**
* Fellegi, I. P. & Sunter, A. B. (1969). *A Theory for Record Linkage.* JASA 64(328).

## 🛠️ Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[all,dev]"
.venv/bin/pytest                # offline tests
.venv/bin/pytest -m network     # + live BPS API
```

## 📝 Changelog

See [CHANGELOG.md](https://github.com/arirismansyah/bakuwil/blob/main/CHANGELOG.md).

## 📄 License

This project is licensed under the **MIT License**. See [LICENSE](https://github.com/arirismansyah/bakuwil/blob/main/LICENSE).
