import pytest

from bakuwil.sources import BPSKodeRelasi, fix_dagri_code


@pytest.mark.parametrize("raw,level,expected", [
    ("11.1", "kab", "11.10"),       # float-style truncation seen in the API
    ("11.09", "kab", "11.09"),
    ("1110", "kab", "11.10"),       # undotted codes from older periods
    ("11.09.07", "kec", "11.09.07"),
    ("11.09.07.2008", "desa", "11.09.07.2008"),
    ("1109072008", "desa", "11.09.07.2008"),
    ("11", "prov", "11"),
    (None, "kab", None),
])
def test_fix_dagri_code(raw, level, expected):
    assert fix_dagri_code(raw, level) == expected


class FakeResp:
    def __init__(self, data):
        self._d = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._d


DATA = {
    "provinces": [{"kode_bps": "11", "nama_bps": "ACEH", "kode_pum": "11", "nama_pum": "ACEH", "periode_bps": "2025_1", "periode_pum": "2025", "level": "prov"}],
    "regencies/11": [
        {"kode_bps": "1101", "nama_bps": "KAB. SIMEULUE", "kode_pum": "11.09", "nama_pum": "KABUPATEN SIMEULUE", "periode_bps": "2025_1", "periode_pum": "2025", "level": "kab"},
        {"kode_bps": "1102", "nama_bps": "KAB. ACEH SINGKIL", "kode_pum": "11.1", "nama_pum": "KABUPATEN ACEH SINGKIL", "periode_bps": "2025_1", "periode_pum": "2025", "level": "kab"}],
    "districts/1101": [{"kode_bps": "1101010", "nama_bps": "TEUPAH SELATAN", "kode_pum": "11.09.07", "nama_pum": "TEUPAH SELATAN", "periode_bps": "2025_1", "periode_pum": "2025", "level": "kec"}],
    "districts/1102": [{"kode_bps": "1102010", "nama_bps": "PULAU BANYAK", "kode_pum": "11.10.01", "nama_pum": "PULAU BANYAK", "periode_bps": "2025_1", "periode_pum": "2025", "level": "kec"}],
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    c = BPSKodeRelasi(cache_dir=tmp_path, min_interval=0)
    calls = []

    def get(url, params=None, timeout=None):
        path = url.split("/kode-relasi/")[1]
        calls.append(path)
        assert params == {"periode_bps": "2025_1", "periode_pum": "2025"}
        return FakeResp(DATA[path])

    monkeypatch.setattr(c.session, "get", get)
    c.calls = calls
    return c


def test_fetch_wide_and_cache(client):
    df = client.fetch("kecamatan")
    assert df["kode_kec_bps"].tolist() == ["1101010", "1102010"]
    row = df.set_index("kode_kec_bps").loc["1102010"]
    assert row["kode_kab_dagri"] == "11.10" and row["nama_kab_bps"] == "KAB. ACEH SINGKIL"
    assert row["kode_prov_bps"] == "11" and row["kode_kec_dagri_flat"] == "111001"
    n = len(client.calls)
    client.fetch("kec")
    assert len(client.calls) == n  # served from disk cache


def test_fetch_parent_filter_and_reference(client):
    df = client.fetch("kec", parents="1102")
    assert df["kode_kec_bps"].tolist() == ["1102010"]
    assert "districts/1101" not in client.calls
    ref = client.to_reference("kab")
    assert ref.code_col == "kode_kab_bps" and ref.alias_cols == ["nama_kab_dagri"]
    assert "ACEH SINGKIL" in set(ref.table["_rm_norm"])


def test_long_format(client):
    df = client.fetch("kab", wide=False)
    assert set(df["level"]) == {"prov", "kab"}


@pytest.mark.network
def test_live_api():
    c = BPSKodeRelasi(cache_dir=None)
    assert len(c.periods()) > 0
    kab = c.regencies("11")
    assert "11.10" in set(kab["kode_dagri"])
