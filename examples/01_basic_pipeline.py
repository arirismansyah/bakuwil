"""Exact -> fuzzy -> phonetic cascade on a small inline dataset, with reports."""

import pandas as pd

import bakuwil as rm

reference = pd.DataFrame({
    "code": ["3201", "3271", "6201", "6202", "3171", "1101", "1102"],
    "name": ["KAB. BOGOR", "KOTA BOGOR", "KAB. KOTAWARINGIN BARAT", "KAB. KOTAWARINGIN TIMUR",
             "KOTA ADM. JAKARTA SELATAN", "KAB. SIMEULUE", "KAB. ACEH SINGKIL"],
    "alt_name": [None, None, None, None, "JAKSEL", None, None],
})
places = pd.DataFrame({
    "place": ["Kab Bogor", "kotawaringin barat", "Jaksel", "Simeuleu", "Aceh Singkel",
              "Djakarta Selatan", "Kotawaringin Brt", "Bogor", "Mars"],
    "count": [5, 3, 2, 1, 1, 1, 4, 7, 1],
})

ref = rm.Reference(reference, name_col="name", code_col="code", alias_cols=["alt_name"],
                   normalizer="id_admin+id_legacy_spelling")

pipe = (
    rm.Pipeline(reference=ref, column="place", weight_col="count",
                output={"dir": "output/01_basic", "formats": ["csv", "parquet"], "reports": ["html", "md"]})
    .add(rm.ExactMatcher())
    .add(rm.FuzzyMatcher("token_set_ratio", threshold=90))
    .add(rm.PhoneticMatcher(threshold=85))
)
res = pipe.run(places)

print(res.data[["place", "match_code", "match_name", "match_score", "match_status", "match_step"]])
print(res.report.funnel())
print("Open output/01_basic/report.html for the full report")
