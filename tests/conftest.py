import pandas as pd
import pytest

from bakuwil import Reference


@pytest.fixture
def kab_df():
    return pd.DataFrame({
        "kode": ["3201", "3271", "6201", "6202", "3171", "1101", "1102", "3273"],
        "nama": ["KAB. BOGOR", "KOTA BOGOR", "KAB. KOTAWARINGIN BARAT", "KAB. KOTAWARINGIN TIMUR",
                 "KOTA ADM. JAKARTA SELATAN", "KAB. SIMEULUE", "KAB. ACEH SINGKIL", "KOTA BANDUNG"],
        "alias": [None, None, None, None, "JAKSEL|JAKARTA SELATAN KOTA", None, None, None],
        "prov": ["JAWA BARAT", "JAWA BARAT", "KALIMANTAN TENGAH", "KALIMANTAN TENGAH", "DKI JAKARTA",
                 "ACEH", "ACEH", "JAWA BARAT"],
    })


@pytest.fixture
def kab_ref(kab_df):
    return Reference(kab_df, name_col="nama", code_col="kode", alias_cols=["alias"], normalizer="id_admin")


@pytest.fixture
def kec_df():
    # repeated district names in different regencies
    return pd.DataFrame({
        "kode_kec": ["3201010", "3201020", "3271010", "3273010", "3273020", "1101010"],
        "nama_kec": ["CIBINONG", "SUKAMAJU", "BOGOR SELATAN", "SUKAMAJU", "CIBEUNYING", "TEUPAH SELATAN"],
        "kode_kab": ["3201", "3201", "3271", "3273", "3273", "1101"],
        "nama_kab": ["KAB. BOGOR", "KAB. BOGOR", "KOTA BOGOR", "KOTA BANDUNG", "KOTA BANDUNG", "KAB. SIMEULUE"],
    })


@pytest.fixture
def kec_ref(kec_df):
    return Reference(kec_df, name_col="nama_kec", code_col="kode_kec", normalizer="id_admin")
