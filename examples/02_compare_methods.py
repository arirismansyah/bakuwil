"""Compare methods on a labelled sample: precision / recall / F1 and agreement."""

import pandas as pd

import bakuwil as rm

ref = rm.Reference(pd.DataFrame({
    "code": ["3201", "3271", "6201", "6202", "3171", "1101", "1102", "3578"],
    "name": ["KAB. BOGOR", "KOTA BOGOR", "KAB. KOTAWARINGIN BARAT", "KAB. KOTAWARINGIN TIMUR",
             "KOTA ADM. JAKARTA SELATAN", "KAB. SIMEULUE", "KAB. ACEH SINGKIL", "KOTA SURABAYA"],
}), name_col="name", code_col="code", normalizer="id_admin+id_legacy_spelling")

sample = pd.DataFrame({
    "place": ["Kab. Bogor", "Kotawaringin Brt", "Jakarta Sel.", "Simeuleu", "Aceh Singkel", "Soerabaja", "Mars"],
    "truth": ["3201", "6201", "3171", "1101", "1102", "3578", None],
})

cmp = rm.compare(sample, "place", ref, [
    rm.ExactMatcher(),
    rm.FuzzyMatcher("wratio", threshold=88),
    rm.FuzzyMatcher("jaro_winkler", threshold=90, name="jaro_winkler"),
    rm.TfidfMatcher(threshold=60),
    rm.PhoneticMatcher(threshold=85),
    rm.EnsembleMatcher([(rm.FuzzyMatcher("jaro_winkler"), 0.4), (rm.TfidfMatcher(), 0.3), (rm.PhoneticMatcher(), 0.3)],
                       threshold=75),
], truth_col="truth")

print(cmp.summary.round(3).to_string(index=False))
print(cmp.agreement.round(2))
