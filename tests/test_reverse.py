import json

import numpy as np
import pandas as pd
import pytest

from bakuwil import ExactMatcher, FuzzyMatcher, Pipeline, Status

gpd = pytest.importorskip("geopandas")
from shapely.geometry import box  # noqa: E402

from bakuwil.geocode import (  # noqa: E402
    CallableGeocoder,
    GoogleGeocoder,
    NominatimGeocoder,
    PhotonGeocoder,
    PointMatcher,
    ReverseGeocodeMatcher,
    parse_coords,
)

# village polygons (10-digit codes); reference is district level (7 digits, see conftest kec_ref)
POLYS = gpd.GeoDataFrame({"iddesa": ["3201010001", "3273010002"]},
                         geometry=[box(106.0, -6.6, 107.0, -6.4), box(107.5, -7.0, 107.7, -6.8)], crs="EPSG:4326")


def test_parse_coords_variants():
    df = pd.DataFrame({"lat": ["-6,5", 106.5, "", 0, "abc", "−6.9", 95],
                       "lon": ["106,5", -6.5, None, 0, 1, "107.6", 200]})
    c = parse_coords(df, "lat", "lon")
    assert c["lat"].iloc[0] == -6.5 and c["lon"].iloc[0] == 106.5
    assert c["issue"].tolist()[1:] == ["swapped", "missing", "zero", "invalid", None, "invalid"]
    assert c["lat"].iloc[5] == -6.9  # unicode minus
    c2 = parse_coords(pd.DataFrame({"c": ["-6.5, 106.5", "-6,5, 106,5", "(-6.9;107.6)", "1 2 3"]}), coords_col="c")
    assert c2["lat"].tolist()[:3] == [-6.5, -6.5, -6.9] and c2["issue"].iloc[3] == "invalid"


@pytest.fixture
def points():
    return pd.DataFrame({
        "lat": [-6.5, -6.9, 106.5, "-6,45", -6.39, 0, None, "x", -6.5],
        "lon": [106.5, 107.6, -6.5, "106,9", 106.5, 0, None, "y", 106.5],
        "declared_kab": ["3201", "3201", "3201", None, "3201", "3201", "3201", "3201", "kab bogor"],
    })


def test_point_matcher_assigns_and_explains(points, kec_ref):
    m = PointMatcher(POLYS, "iddesa", lat_col="lat", lon_col="lon", code_transform=7, show_progress=False)
    r = m.match(points, None, kec_ref)
    d = r.data
    assert d["match_code"].tolist()[:4] == ["3201010", "3273010", "3201010", "3201010"]
    assert d["match_note"].iloc[2] == "lat/lon swapped"
    assert d["match_status"].iloc[4] == Status.NO_CANDIDATE and d["match_note"].iloc[4] == "point outside all boundaries"
    assert d["match_status"].tolist()[5:8] == [Status.EMPTY, Status.EMPTY, Status.ERROR]
    assert d["match_note"].tolist()[5:8] == ["coordinates are (0, 0)", "no coordinates", "invalid coordinates"]
    assert d["geo_boundary_code"].iloc[0] == "3201010001" and d["geo_overlay"].iloc[0] == "within"
    assert r.extra["n_unique_queries"] == 4  # row 0 and row 8 share a point
    assert r.column == "lat,lon"


def test_point_matcher_snap_and_validate(points, kec_ref):
    m = PointMatcher(POLYS, "iddesa", lat_col="lat", lon_col="lon", code_transform=7, snap_distance=5000,
                     validate={"declared_kab": "kode_kab"}, show_progress=False)
    r = m.match(points, None, kec_ref)
    d = r.data
    assert d["match_status"].iloc[4] == Status.MATCHED and d["match_score"].iloc[4] == 90.0
    assert "snapped" in d["match_note"].iloc[4]
    assert d["geo_check"].tolist() == ["consistent", "inconsistent", "consistent", "no_declared", "consistent",
                                       "not_located", "not_located", "not_located", "inconsistent"]
    assert r.extra["validation"]["geo_check"]["inconsistent"] == 2
    html = r.report.to_html()
    assert "Validation: geo_check" in html and "inconsistent" in r.report.to_markdown()


def test_point_matcher_validate_with_transform_and_coords_col(kec_ref):
    df = pd.DataFrame({"gps": ["-6.5, 106.5", "-6.9, 107.6"], "kode_kec_isian": ["3201010999", "3201010"]})
    m = PointMatcher(POLYS, "iddesa", coords_col="gps", code_transform=7,
                     validate={"kode_kec_isian": "kode_kec"}, validate_transform=7, show_progress=False)
    d = m.match(df, None, kec_ref).data
    assert d["geo_check"].tolist() == ["consistent", "inconsistent"]


def test_point_matcher_in_pipeline_and_block(kec_ref, tmp_path):
    df = pd.DataFrame({"lat": [-6.5, -6.9], "lon": [106.5, 107.6], "kab": ["3201", "3201"]})
    pipe = Pipeline(reference=kec_ref, output={"dir": tmp_path, "formats": ["csv"], "reports": ["html"]})
    pipe.add(PointMatcher(POLYS, "iddesa", lat_col="lat", lon_col="lon", code_transform=7,
                          block_on={"kab": "kode_kab"}, block_normalize=False, show_progress=False))
    res = pipe.run(df)
    assert res.data["match_code"].iloc[0] == "3201010" and pd.isna(res.data["match_code"].iloc[1])
    assert res.data["match_note"].iloc[1] == "polygon code not in reference/block"
    assert (tmp_path / "report.html").exists()


def test_point_matcher_needs_coords():
    with pytest.raises(ValueError):
        PointMatcher(POLYS, "iddesa")


# --------------------------------------------------------------------------- reverse geocoding
ADDRS = {
    "-6.500000,106.500000": ("Cibinong, Kabupaten Bogor, Jawa Barat, Indonesia",
                             {"village": "Pakansari", "city_district": "Cibinong", "county": "Kabupaten Bogor",
                              "state": "Jawa Barat"}),
    "-6.900000,107.600000": ("Sukamaju, Kota Bandung, Jawa Barat, Indonesia",
                             {"city_district": "Sukamaju", "city": "Kota Bandung", "state": "Jawa Barat"}),
    "-2.000000,120.000000": ("Somewhere at sea", {}),
}


def _rev(calls):
    def fn(lat, lon):
        key = f"{lat:.6f},{lon:.6f}"
        calls.append(key)
        if key == "-3.000000,121.000000":
            raise RuntimeError("timeout")
        return [ADDRS[key]] if key in ADDRS else []
    return fn


def test_reverse_geocode_matcher_fields_cache_and_statuses(kec_ref, tmp_path):
    calls = []
    g = CallableGeocoder(reverse_fn=_rev(calls))
    df = pd.DataFrame({"lat": [-6.5, -6.9, -6.5, -2.0, 10.0, -3.0, None],
                       "lon": [106.5, 107.6, 106.5, 120.0, 10.0, 121.0, None]})
    m = ReverseGeocodeMatcher(g, lat_col="lat", lon_col="lon", fields=["city_district", "county"],
                              cache=tmp_path / "rev.sqlite", show_progress=False)
    r = m.match(df, None, kec_ref)
    d = r.data
    assert d["match_code"].iloc[0] == "3201010" and d["match_code"].iloc[2] == "3201010"
    assert d["rev_text"].tolist()[:2] == ["Cibinong", "Sukamaju"]
    # "Sukamaju" is a district in both KAB. BOGOR and KOTA BANDUNG -> not guessed
    assert d["match_status"].iloc[1] == Status.AMBIGUOUS
    assert d["rev_state"].iloc[0] == "Jawa Barat" and d["geo_address"].iloc[0].startswith("Cibinong")
    assert d["match_status"].iloc[3] == Status.NO_CANDIDATE and "none of" in d["match_note"].iloc[3]
    assert d["match_note"].iloc[4] == "nothing found at this point"
    assert d["match_status"].iloc[5] == Status.ERROR
    assert d["match_status"].iloc[6] == Status.EMPTY
    assert d["match_method"].iloc[0] == "reverse:callable+fuzzy:token_set_ratio"
    assert len(calls) == 5 and r.extra["n_unique_points"] == 5
    m.match(df, None, kec_ref)
    assert len(calls) == 6  # only the failed point is retried; the rest come from the cache


def test_reverse_template_and_blocking_on_components(kec_df):
    from bakuwil import Reference

    ref = Reference(kec_df.assign(nama_prov=["JAWA BARAT"] * 5 + ["ACEH"]), name_col="nama_kec",
                    code_col="kode_kec", normalizer="id_admin")
    g = CallableGeocoder(reverse_fn=_rev([]))
    df = pd.DataFrame({"lat": [-6.9], "lon": [107.6]})
    # "Sukamaju" exists in two regencies; the template adds the city so it disambiguates
    m = ReverseGeocodeMatcher(g, lat_col="lat", lon_col="lon", fields="{city_district} {city}",
                              matcher=FuzzyMatcher("token_set_ratio", threshold=90,
                                                   block_on={"rev_state": "nama_prov"}, show_progress=False),
                              show_progress=False)
    d = m.match(df, None, ref).data
    assert d["rev_text"].iloc[0] == "Sukamaju Kota Bandung"
    assert d["match_status"].iloc[0] in (Status.MATCHED, Status.AMBIGUOUS)


def test_reverse_disambiguates_with_parent_block(kec_ref):
    # same point as the ambiguous case above, but the matcher also checks the regency name
    g = CallableGeocoder(reverse_fn=_rev([]))
    df = pd.DataFrame({"lat": [-6.9], "lon": [107.6]})
    m = ReverseGeocodeMatcher(g, lat_col="lat", lon_col="lon", fields=["city_district"],
                              matcher=FuzzyMatcher("token_set_ratio", threshold=90,
                                                   block_on={"rev_city": "nama_kab"}, show_progress=False),
                              show_progress=False)
    d = m.match(df, None, kec_ref).data
    assert d["match_code"].iloc[0] == "3273010" and d["match_status"].iloc[0] == Status.MATCHED


# --------------------------------------------------------------------------- provider parsing
class R:
    def __init__(self, js):
        self._js = js
        self.status_code = 200

    def json(self):
        return self._js

    def raise_for_status(self):
        pass


def test_nominatim_reverse(monkeypatch):
    g = NominatimGeocoder(user_agent="test/1.0", url="http://nom.local/search", min_interval=0)
    assert g.reverse_url == "http://nom.local/reverse"
    seen = {}

    def get(url, params=None, timeout=None):
        seen.update(url=url, **params)
        return R({"lat": "-6.5", "lon": "106.5", "display_name": "Cibinong, Bogor",
                  "address": {"county": "Kabupaten Bogor", "state": "Jawa Barat"}, "type": "village"})

    monkeypatch.setattr(g.session, "get", get)
    h = g.reverse(-6.5, 106.5)
    assert h[0]["components"]["county"] == "Kabupaten Bogor" and seen["url"] == "http://nom.local/reverse"
    assert seen["zoom"] == 18 and seen["format"] == "jsonv2"
    monkeypatch.setattr(g.session, "get", lambda *a, **k: R({"error": "Unable to geocode"}))
    assert g.reverse(0.1, 0.1) == []


def test_photon_reverse(monkeypatch):
    g = PhotonGeocoder(url="http://photon.local/api", min_interval=0)
    assert g.reverse_url == "http://photon.local/reverse"
    feat = {"features": [{"geometry": {"coordinates": [106.5, -6.5]},
                          "properties": {"name": "Pakansari", "county": "Bogor", "state": "Jawa Barat"}}]}
    monkeypatch.setattr(g.session, "get", lambda url, params=None, timeout=None: R(feat))
    h = g.reverse(-6.5, 106.5)
    assert h[0]["components"] == {"name": "Pakansari", "county": "Bogor", "state": "Jawa Barat"}


def test_google_reverse(monkeypatch):
    g = GoogleGeocoder(api_key="k", min_interval=0, result_type="administrative_area_level_2")
    seen = {}
    js = {"status": "OK", "results": [{
        "formatted_address": "Bogor Regency, West Java, Indonesia", "types": ["administrative_area_level_2"],
        "geometry": {"location": {"lat": -6.5, "lng": 106.5}, "location_type": "APPROXIMATE"},
        "address_components": [
            {"long_name": "Bogor Regency", "types": ["administrative_area_level_2", "political"]},
            {"long_name": "West Java", "types": ["administrative_area_level_1", "political"]}]}]}

    def get(url, params=None, timeout=None):
        seen.update(params)
        return R(js)

    monkeypatch.setattr(g.session, "get", get)
    h = g.reverse(-6.5, 106.5)
    assert seen["latlng"] == "-6.5,106.5" and seen["result_type"] == "administrative_area_level_2"
    assert h[0]["components"]["administrative_area_level_2"] == "Bogor Regency"
    assert "political" not in h[0]["components"]


def test_forward_only_callable_reverse_raises():
    with pytest.raises(NotImplementedError):
        CallableGeocoder(lambda q: []).reverse(1, 2)


def test_config_point_and_reverse(tmp_path):
    from bakuwil.config import build_matcher

    POLYS.to_file(tmp_path / "b.gpkg", driver="GPKG")
    cfg = {"_base_dir": str(tmp_path)}
    m, _ = build_matcher({"type": "point", "lat_col": "lat", "lon_col": "lon", "boundaries": "b.gpkg",
                          "boundary_code_col": "iddesa", "code_transform": 7}, cfg)
    assert isinstance(m, PointMatcher) and m.boundaries.shape[0] == 2
    r, _ = build_matcher({"type": "reverse_geocode", "lat_col": "lat", "lon_col": "lon",
                          "geocoder": {"provider": "photon", "url": "http://p/api"}, "fields": ["county"],
                          "matcher": {"type": "fuzzy", "scorer": "wratio", "threshold": 85}}, cfg)
    assert isinstance(r, ReverseGeocodeMatcher) and r.matcher.threshold == 85


def test_providers_send_an_app_user_agent():
    assert PhotonGeocoder().session.headers["User-Agent"].startswith("bakuwil/")
    assert PhotonGeocoder(user_agent="my-app/1.0").session.headers["User-Agent"] == "my-app/1.0"
    assert NominatimGeocoder(user_agent="mine/2.0").session.headers["User-Agent"] == "mine/2.0"
