import numpy as np
import pandas as pd
import pytest

from bakuwil import (
    EnsembleMatcher,
    ExactMatcher,
    FellegiSunterMatcher,
    FuzzyMatcher,
    PhoneticMatcher,
    Reference,
    Status,
    TfidfMatcher,
    available_scorers,
)
from bakuwil.matchers import skeleton_id, soundex


def _df(*vals, col="x"):
    return pd.DataFrame({col: list(vals)})


def test_exact_ambiguity_flag_and_tiebreak(kab_ref):
    r = ExactMatcher().match(_df("Bogor", "Kab Bogor", "Kotawaringin Barat", "", None), "x", kab_ref)
    st = r.data["match_status"].tolist()
    # "BOGOR" is both KAB. BOGOR and KOTA BOGOR once prefixes are stripped; "Kab" settles it
    assert st == [Status.AMBIGUOUS, Status.MATCHED, Status.MATCHED, Status.EMPTY, Status.EMPTY]
    r2 = ExactMatcher(tie_break="shortest_code").match(_df("Bogor"), "x", kab_ref)
    assert r2.data["match_code"].iloc[0] == "3201"


def test_exact_keeps_index_and_attaches_reference(kab_ref):
    df = pd.DataFrame({"x": ["jaksel", "aceh singkil"]}, index=[10, 20])
    r = ExactMatcher().match(df, "x", kab_ref)
    assert list(r.data.index) == [10, 20]
    assert r.data.loc[10, "match_code"] == "3171"
    assert r.data.loc[20, "prov"] == "ACEH"
    assert r.report.n_matched == 2


def test_source_column_collision_gets_suffix(kab_ref):
    df = pd.DataFrame({"x": ["jaksel"], "prov": ["mine"]})
    r = ExactMatcher().match(df, "x", kab_ref)
    assert r.data["prov"].iloc[0] == "mine" and r.data["prov_ref"].iloc[0] == "DKI JAKARTA"


@pytest.mark.parametrize("scorer", available_scorers())
def test_fuzzy_every_scorer_runs(kab_ref, scorer):
    r = FuzzyMatcher(scorer, threshold=0).match(_df("aceh singkel"), "x", kab_ref)
    assert r.data["match_code"].iloc[0] == "1102"


def test_fuzzy_threshold_and_candidates(kab_ref):
    r = FuzzyMatcher("token_set_ratio", threshold=90, top_k=3).match(_df("Aceh Singkel", "zzz"), "x", kab_ref)
    assert r.data["match_status"].tolist() == [Status.MATCHED, Status.BELOW_THRESHOLD]
    cands = r.data["match_candidates"].iloc[0]
    assert cands[0]["code"] == "1102" and len(cands) <= 3


def test_dedup_counts_unique_queries(kab_ref):
    r = FuzzyMatcher().match(_df(*(["aceh singkil"] * 50 + ["simeulue"] * 50)), "x", kab_ref)
    assert r.extra["n_unique_queries"] == 2
    assert (r.data["match_status"] == Status.MATCHED).all()


def test_blocking_disambiguates_repeated_names(kec_ref):
    df = pd.DataFrame({"kec": ["Sukamaju", "Sukamaju", "Sukamaju"], "kab": ["3201", "3273", None]})
    r = ExactMatcher(block_on={"kab": "kode_kab"}, block_normalize=False).match(df, "kec", kec_ref)
    assert r.data["match_code"].tolist()[:2] == ["3201020", "3273010"]
    assert r.data["match_status"].iloc[2] == Status.AMBIGUOUS  # block missing -> whole ref -> tie
    r2 = ExactMatcher(block_on={"kab": "kode_kab"}, block_normalize=False, block_missing="skip").match(df, "kec", kec_ref)
    assert r2.data["match_status"].iloc[2] == Status.NO_CANDIDATE


def test_block_value_not_in_reference(kec_ref):
    df = pd.DataFrame({"kec": ["Sukamaju"], "kab": ["9999"]})
    r = FuzzyMatcher(block_on={"kab": "kode_kab"}, block_normalize=False).match(df, "kec", kec_ref)
    assert r.data["match_status"].iloc[0] == Status.NO_CANDIDATE


def test_tfidf(kab_ref):
    r = TfidfMatcher(threshold=50).match(_df("kotawaringin brt", "jkt selatan"), "x", kab_ref)
    assert r.data["match_code"].iloc[0] == "6201"


def test_phonetic_helpers_and_matcher(kab_ref):
    assert soundex("Robert") == "R163" and soundex("Rupert") == "R163"
    assert skeleton_id("TJIREBON") == skeleton_id("CIREBON")
    assert skeleton_id("SOERABAJA") == skeleton_id("SURABAYA")
    r = PhoneticMatcher(threshold=80).match(_df("Simeuleu"), "x", kab_ref)
    assert r.data["match_code"].iloc[0] == "1101"


def test_ensemble(kab_ref):
    m = EnsembleMatcher([(FuzzyMatcher("jaro_winkler"), 0.5), (TfidfMatcher(), 0.3), (PhoneticMatcher(), 0.2)], threshold=70)
    r = m.match(_df("Kotawaringin Timr"), "x", kab_ref)
    assert r.data["match_code"].iloc[0] == "6202"
    with pytest.raises(TypeError):
        EnsembleMatcher([ExactMatcher()])


def test_fellegi_sunter_uses_extra_fields(kec_df):
    # many records so EM has data; district names repeat across regencies
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(150):
        i = rng.integers(len(kec_df))
        rows.append({"kec": kec_df.nama_kec[i].title(), "kab": kec_df.nama_kab[i].lower(), "truth": kec_df.kode_kec[i]})
    rows.append({"kec": "Sukamaju", "kab": "bandung", "truth": "3273010"})
    rows.append({"kec": "Sukamaju", "kab": "kab bogor", "truth": "3201020"})
    df = pd.DataFrame(rows)
    ref = Reference(kec_df, name_col="nama_kec", code_col="kode_kec", normalizer="id_admin")
    fs = FellegiSunterMatcher({"kab": "nama_kab"}, threshold=50, candidates=6, min_pairs=20)
    r = fs.match(df, "kec", ref)
    assert r.data["match_code"].iloc[-2] == "3273010"
    assert r.data["match_code"].iloc[-1] == "3201020"
    ok = r.data["match_status"] == Status.MATCHED
    assert (r.data.loc[ok, "match_code"] == df.loc[ok, "truth"]).mean() > 0.95
    w = fs.match_weights()
    assert set(w["field"]) == {"name", "kab"}
    assert "fellegi_sunter" in r.extra and r.extra["fellegi_sunter"]["iterations"] > 0


def test_errors(kab_ref):
    with pytest.raises(KeyError):
        ExactMatcher().match(_df("a"), "nope", kab_ref)
    with pytest.raises(ValueError):
        FuzzyMatcher("nope")
    with pytest.raises(ValueError):
        ExactMatcher(tie_break="random")


def test_marker_resolves_kab_vs_kota_tie(kab_ref):
    r = ExactMatcher().match(_df("Kab. Bogor", "Kota Bogor", "Kabupaten Bogor", "Bogor", "KOTABOGOR"), "x", kab_ref)
    assert r.data["match_code"].tolist()[:3] == ["3201", "3271", "3201"]
    assert "resolved by marker" in r.data["match_note"].iloc[0]
    assert r.data["match_status"].iloc[3] == Status.AMBIGUOUS  # no marker -> stays ambiguous
    f = FuzzyMatcher("token_set_ratio", threshold=80).match(_df("Kota Bogr"), "x", kab_ref)
    assert f.data["match_code"].iloc[0] == "3271"


def test_query_of_only_admin_words_is_empty(kab_ref):
    r = FuzzyMatcher("wratio", threshold=0).match(_df("KOTA", "Kabupaten"), "x", kab_ref)
    assert (r.data["match_status"] == Status.EMPTY).all()
