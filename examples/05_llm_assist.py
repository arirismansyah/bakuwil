"""Resolve the hard remainder with an LLM choosing among reference candidates (needs bakuwil[llm]).

Authenticate once with `ant auth login` (or set ANTHROPIC_API_KEY).
"""

import bakuwil as rm
from bakuwil.llm import ClaudeLLM, LLMMatcher

ref = rm.Reference("data/regencies.parquet", name_col="nama_kab", code_col="kode_kab",
                   alias_cols=["nama_kab_dagri"], normalizer="id_admin")
data = rm.read_table("data/places.xlsx")

llm = LLMMatcher(
    ClaudeLLM(model="claude-opus-5-5", effort="low"),
    ref_context_cols=["nama_prov"],
    instructions="Values are Indonesian birth places written by hand; some are hospitals or foreign cities.",
    cache="cache/llm.sqlite",
    threshold=75,
)

pipe = (rm.Pipeline(reference=ref, column="place", output="output/05_llm")
        .add(rm.ExactMatcher())
        .add(rm.FuzzyMatcher("wratio", threshold=92))
        .add(llm, name="llm"))
res = pipe.run(data)
print(res.report.funnel())
print(res.step("llm").extra["llm_usage"])
