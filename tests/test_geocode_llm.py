import json

import pandas as pd
import pytest

from bakuwil import ExactMatcher, Pipeline, Reference, Status

gpd = pytest.importorskip("geopandas")
from shapely.geometry import box  # noqa: E402

from bakuwil.geocode import CallableGeocoder, GeocodeCache, GeocodeMatcher, points_in_polygons  # noqa: E402
from bakuwil.llm import CallableLLM, LLMMatcher  # noqa: E402

# two village polygons; codes are 10-digit, reference is district level (7 digits)
POLYS = gpd.GeoDataFrame({"iddesa": ["3201010001", "3273010002"]},
                         geometry=[box(106.0, -6.6, 107.0, -6.4), box(107.5, -7.0, 107.7, -6.8)], crs="EPSG:4326")
COORDS = {"RSUD Cibinong, Bogor": [(-6.5, 106.5, "Cibinong")],
          "Pasar Sukamaju Bandung": [(0.0, 0.0, "far away"), (-6.9, 107.6, "Sukamaju, Bandung")],
          "Atlantis": [(10.0, 10.0, "sea")], "Nowhere": []}


def fake(q):
    return COORDS.get(q, [])


def test_points_in_polygons_and_snap():
    pts = pd.DataFrame({"lat": [-6.5, -6.9, -6.39, None], "lon": [106.5, 107.6, 106.5, None]})
    out = points_in_polygons(pts, POLYS, "iddesa")
    assert out["iddesa"].tolist()[:3] == ["3201010001", "3273010002", None]
    out2 = points_in_polygons(pts, POLYS, "iddesa", snap_distance=5000)
    assert out2["iddesa"].iloc[2] == "3201010001" and out2["overlay"].iloc[2] == "nearest"


def test_geocode_matcher_with_code_transform_and_cache(kec_ref, tmp_path):
    calls = []

    def counting(q):
        calls.append(q)
        return fake(q)

    cache = tmp_path / "geo.sqlite"
    m = GeocodeMatcher(CallableGeocoder(counting), POLYS, "iddesa", code_transform=7, cache=cache, show_progress=False)
    df = pd.DataFrame({"addr": list(COORDS) + ["RSUD Cibinong, Bogor"]})
    r = m.match(df, "addr", kec_ref)
    d = r.data
    assert d["match_code"].tolist()[:2] == ["3201010", "3273010"]
    assert d["match_note"].iloc[1].startswith("hit #2")  # first hit was outside polygons
    assert d["match_note"].iloc[2] == "point outside all boundaries"
    assert d["match_note"].iloc[3] == "not found by geocoder"
    assert d["geo_lat"].iloc[0] == -6.5
    assert len(calls) == 4  # duplicate query geocoded once
    r2 = GeocodeMatcher(CallableGeocoder(counting), POLYS, "iddesa", code_transform=7, cache=cache,
                        show_progress=False).match(df, "addr", kec_ref)
    assert len(calls) == 4  # all served from the SQLite cache
    assert r2.data["match_code"].tolist() == d["match_code"].tolist()


def test_geocode_query_template_and_block(kec_ref):
    df = pd.DataFrame({"a": ["RSUD Cibinong"], "b": ["Bogor"], "kab": ["3273"]})
    m = GeocodeMatcher(CallableGeocoder(fake), POLYS, "iddesa", code_transform=7, query_template="{a}, {b}",
                       block_on={"kab": "kode_kab"}, block_normalize=False, show_progress=False)
    r = m.match(df, None, kec_ref)
    # geocoded into KAB BOGOR but the record says KOTA BANDUNG -> rejected by the block
    assert r.data["match_status"].iloc[0] == Status.NO_CANDIDATE
    assert r.data["match_query"].iloc[0] == "RSUD Cibinong, Bogor"


def test_geocode_cache_roundtrip(tmp_path):
    c = GeocodeCache(tmp_path / "c.sqlite")
    c.set("p", "q", [{"lat": 1}])
    assert GeocodeCache(tmp_path / "c.sqlite").get("p", "q") == [{"lat": 1}] and len(c) == 1


def _fake_llm(log):
    def fn(system, user, schema):
        log.append(user)
        items = json.loads(user.split("\n\n", 1)[1])
        out = []
        for it in items:
            text = it["text"].upper()
            choice = next((c["n"] for c in it["candidates"] if c["name"].split()[-1] in text and c.get("nama_kab", "") .split()[-1] in text), None)
            out.append({"item": it["item"], "choice": choice, "confidence": 0.9 if choice else 0.8, "reason": "test"})
        return {"decisions": out}
    return fn


def test_llm_matcher_uses_shortlist_context_and_cache(kec_ref, tmp_path):
    log = []
    m = LLMMatcher(CallableLLM(_fake_llm(log)), ref_context_cols=["nama_kab"], cache=tmp_path / "llm.sqlite",
                   batch_size=2, max_workers=1, show_progress=False)
    df = pd.DataFrame({"x": ["Sukamaju Bandung", "Sukamaju Bogor", "Planet Mars"]})
    r = m.match(df, "x", kec_ref)
    assert r.data["match_code"].tolist()[:2] == ["3273010", "3201020"]
    assert r.data["match_status"].iloc[2] in (Status.NO_CANDIDATE,)
    assert '"nama_kab": "KOTA BANDUNG"' in log[0]
    n_calls = len(log)
    m.match(df, "x", kec_ref)
    assert len(log) == n_calls  # decisions cached
    assert r.extra["llm_usage"]["requests"] == n_calls


def test_llm_invalid_choice_and_errors(kec_ref):
    bad = CallableLLM(lambda s, u, sch: {"decisions": [{"item": 0, "choice": 99, "confidence": 1, "reason": "x"}]})
    r = LLMMatcher(bad, show_progress=False).match(pd.DataFrame({"x": ["Cibinong"]}), "x", kec_ref)
    assert r.data["match_status"].iloc[0] == Status.ERROR

    def boom(s, u, sch):
        raise RuntimeError("api down")

    r2 = LLMMatcher(CallableLLM(boom), show_progress=False).match(pd.DataFrame({"x": ["Cibinong"]}), "x", kec_ref)
    assert r2.data["match_status"].iloc[0] == Status.ERROR and "api down" in r2.data["match_note"].iloc[0]


def test_pipeline_with_geocode_and_llm(kec_ref):
    log = []
    df = pd.DataFrame({"x": ["Cibinong", "RSUD Cibinong, Bogor", "Sukamaju Bandung"]})
    pipe = (Pipeline(reference=kec_ref, column="x")
            .add(ExactMatcher())
            .add(GeocodeMatcher(CallableGeocoder(fake), POLYS, "iddesa", code_transform=7, show_progress=False))
            .add(LLMMatcher(CallableLLM(_fake_llm(log)), ref_context_cols=["nama_kab"], show_progress=False)))
    res = pipe.run(df)
    assert res.data["match_step"].tolist() == ["exact", "geocode", "llm"]
    assert res.report.match_rate == 1.0


def test_claude_backend_request_shape():
    pytest.importorskip("anthropic")
    from types import SimpleNamespace

    from bakuwil.llm import ClaudeLLM

    seen = {}

    class FakeMessages:
        def parse(self, **kw):
            seen.update(kw)
            Decisions = kw["output_format"]
            parsed = Decisions(decisions=[{"item": 0, "choice": 1, "confidence": 0.9, "reason": "ok"}])
            return SimpleNamespace(stop_reason="end_turn", parsed_output=parsed,
                                   usage=SimpleNamespace(input_tokens=10, output_tokens=5))

    fake = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages()), messages=FakeMessages())
    llm = ClaudeLLM(client=fake)
    out = llm.decide("sys", "user")
    assert out[0]["choice"] == 1
    assert seen["model"] == "claude-opus-5-5"
    assert seen["output_config"] == {"effort": "low"}
    assert seen["fallbacks"] == "default" and seen["betas"] == ["server-side-fallback-2026-07-01"]
    assert llm.usage()["input_tokens"] == 10

    refused = SimpleNamespace(stop_reason="refusal", stop_details=None, parsed_output=None, usage=None)
    fake.beta.messages.parse = lambda **kw: refused
    with pytest.raises(RuntimeError):
        llm.decide("sys", "user")
