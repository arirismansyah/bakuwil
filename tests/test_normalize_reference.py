import pickle

import pandas as pd

from bakuwil import Normalizer, Reference


def test_stopwords_are_whole_words_only():
    n = Normalizer.preset("id_admin")
    assert n("KAB. KOTAWARINGIN BARAT") == "KOTAWARINGIN BARAT"  # old substring bug -> "WARINGIN BARAT"
    assert n("Kota Adm. Jakarta Selatan") == "JAKARTA SELATAN"
    assert n("Kabupaten  Bogor!!") == "BOGOR"


def test_never_strips_to_empty_and_handles_missing():
    n = Normalizer.preset("id_admin")
    assert n("Kota") == "KOTA"
    assert n(None) == ""
    assert n(float("nan")) == ""


def test_legacy_spelling_and_accents():
    n = Normalizer.preset("id_admin", "id_legacy_spelling")
    assert n("Soerabaja") == "SURABAJA"
    assert n("Tjirebon") == "CIREBON"
    assert Normalizer()("Bogotá D.C.") == "BOGOTA D C"


def test_overrides_and_from_config():
    n = Normalizer.from_config({"preset": "id_admin", "extra_stopwords": ["GAMPONG"], "keep_digits": False})
    assert n("Gampong Blang 2") == "BLANG"
    assert Normalizer.from_config("id_admin+id_legacy_spelling")("Kab. Djember") == "JEMBER"


def test_normalizer_pickles():
    n = Normalizer.preset("id_admin")
    n2 = pickle.loads(pickle.dumps(n))
    assert n2("KAB. BOGOR") == "BOGOR"


def test_reference_aliases(kab_ref):
    t = kab_ref.table
    # "JAKARTA SELATAN KOTA" normalises to the same key as the main name and is de-duplicated
    assert sorted(t.loc[t["_rm_ref_row"] == 4, "_rm_norm"]) == ["JAKARTA SELATAN", "JAKSEL"]
    attrs = kab_ref.attributes([0, -1], ["kode", "prov"])
    assert attrs.iloc[0]["kode"] == "3201" and pd.isna(attrs.iloc[1]["kode"])


def test_reference_filter(kab_df):
    ref = Reference(kab_df, name_col="nama", code_col="kode", filter="prov == 'ACEH'")
    assert len(ref) == 2


def test_markers():
    n = Normalizer.preset("id_admin")
    assert n.markers_of("Kab. Bogor") == "KAB"
    assert n.markers_of("KOTA ADM. JAKARTA SELATAN") == "KOTA"
    assert n.markers_of("Kabupaten Kotawaringin Barat") == "KAB"
    assert n.markers_of("Bogor") == ""
    assert Normalizer().markers_of("Kab. Bogor") == ""
