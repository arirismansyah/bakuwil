import json
import sys
import types

import pandas as pd
import pytest

from bakuwil import Status
from bakuwil.llm import (
    CallableLLM,
    ClaudeLLM,
    LiteLLM,
    LLMMatcher,
    OpenAICompatibleLLM,
    make_llm,
    parse_json_lenient,
)

OK_JSON = {"decisions": [{"item": 0, "choice": 1, "confidence": 0.9, "reason": "same name"}]}


class Resp:
    def __init__(self, status=200, js=None, text=""):
        self.status_code = status
        self._js = js
        self.text = text or json.dumps(js)

    def json(self):
        return self._js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def chat(content, finish="stop", usage=(12, 7)):
    return Resp(200, {"choices": [{"message": {"content": content}, "finish_reason": finish}],
                      "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}})


# --------------------------------------------------------------------------- parsing
@pytest.mark.parametrize("text", [
    json.dumps(OK_JSON),
    "```json\n" + json.dumps(OK_JSON) + "\n```",
    "Sure! Here you go:\n" + json.dumps(OK_JSON) + "\nHope that helps.",
    "<think>let me see {x}</think>" + json.dumps(OK_JSON),
])
def test_parse_json_lenient(text):
    assert parse_json_lenient(text) == OK_JSON


# --------------------------------------------------------------------------- make_llm
def test_make_llm_provider_strings(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    b = make_llm("openai:some-model")
    assert isinstance(b, OpenAICompatibleLLM) and b.model == "some-model"
    assert b.base_url == "https://api.openai.com/v1" and b.session.headers["Authorization"] == "Bearer sk-test"

    o = make_llm("ollama:qwen2.5:7b")  # model names may contain ':'
    assert o.model == "qwen2.5:7b" and o.base_url == "http://localhost:11434/v1" and "Authorization" not in o.session.headers

    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az")
    a = make_llm("azure:my-deploy", base_url="https://x.openai.azure.com/openai/v1")
    assert a.session.headers["api-key"] == "az"

    g = make_llm("gemini", model="gemini-x")
    assert "generativelanguage.googleapis.com" in g.base_url

    c = make_llm("openai_compatible", model="m", base_url="http://gpu:8000/v1/")
    assert c.base_url == "http://gpu:8000/v1"

    assert isinstance(make_llm(lambda s, u, sch: OK_JSON), CallableLLM)
    with pytest.raises(ValueError):
        make_llm("openai")  # no model
    with pytest.raises(ValueError):
        make_llm("azure:dep")  # no base_url
    with pytest.raises(ValueError):
        make_llm("nope:model")


def test_make_llm_claude_routes_to_claude(monkeypatch):
    pytest.importorskip("anthropic")
    b = make_llm("claude:claude-opus-5-5", client=object())
    assert isinstance(b, ClaudeLLM) and b.model == "claude-opus-5-5"


# --------------------------------------------------------------------------- OpenAI-compatible
def test_openai_compatible_falls_back_on_response_format(monkeypatch):
    b = OpenAICompatibleLLM("m", base_url="http://local/v1", api_key_env=None)
    sent = []

    def post(url, json=None, params=None, timeout=None):
        sent.append(json)
        rf = json.get("response_format", {}).get("type")
        if rf == "json_schema":
            return Resp(400, {"error": "response_format json_schema not supported"})
        return chat("```json\n" + __import__("json").dumps(OK_JSON) + "\n```")

    monkeypatch.setattr(b.session, "post", post)
    out = b.decide("sys", "user")
    assert out[0]["choice"] == 1
    assert [s.get("response_format", {}).get("type") for s in sent] == ["json_schema", "json_object"]
    assert sent[0]["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
    assert sent[0]["temperature"] == 0.0 and "Respond with a single JSON object" in sent[0]["messages"][0]["content"]
    b.decide("sys", "user")  # remembers that json_schema is unsupported
    assert sent[-1]["response_format"]["type"] == "json_object"
    assert b.usage()["requests"] == 2 and b.usage()["input_tokens"] == 24


def test_openai_compatible_retries_bad_json_then_errors(monkeypatch):
    b = OpenAICompatibleLLM("m", base_url="http://local/v1", api_key_env=None, json_mode="none")
    replies = iter([chat("I think it's candidate 1"), chat(json.dumps(OK_JSON))])
    monkeypatch.setattr(b.session, "post", lambda *a, **k: next(replies))
    assert b.decide("s", "u")[0]["choice"] == 1 and b.usage()["parse_retries"] == 1

    monkeypatch.setattr(b.session, "post", lambda *a, **k: chat("no json here"))
    with pytest.raises(RuntimeError, match="could not be parsed"):
        b.decide("s", "u")


def test_openai_compatible_auth_and_truncation(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    b = make_llm("openai:m")
    monkeypatch.setattr(b.session, "post", lambda *a, **k: Resp(401, {"error": "bad key"}))
    with pytest.raises(PermissionError, match="OPENAI_API_KEY"):
        b.decide("s", "u")
    monkeypatch.setattr(b.session, "post", lambda *a, **k: chat('{"decisions": [', finish="length"))
    with pytest.raises(RuntimeError, match="truncated"):
        b.decide("s", "u")


def test_llm_matcher_with_provider_string(monkeypatch, kec_ref):
    b = make_llm("ollama:tiny")

    def post(url, json=None, params=None, timeout=None):
        items = __import__("json").loads(json["messages"][1]["content"].split("\n\n", 1)[1])
        dec = []
        for it in items:
            pick = next((c["n"] for c in it["candidates"] if c["name"] in it["text"].upper()), None)
            dec.append({"item": it["item"], "choice": pick, "confidence": 0.95, "reason": "x"})
        return chat(__import__("json").dumps({"decisions": dec}))

    monkeypatch.setattr(b.session, "post", post)
    r = LLMMatcher(b, show_progress=False).match(pd.DataFrame({"x": ["Kec. Cibinong", "Teupah Selatan"]}), "x", kec_ref)
    assert r.data["match_code"].tolist() == ["3201010", "1101010"]
    assert r.extra["llm_usage"]["provider"] == "ollama"


def test_litellm_backend(monkeypatch):
    calls = {}

    def completion(**kw):
        calls.update(kw)
        msg = types.SimpleNamespace(content=json.dumps(OK_JSON))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)],
                                     usage=types.SimpleNamespace(prompt_tokens=3, completion_tokens=2))

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=completion))
    b = make_llm("litellm:bedrock/some-model")
    assert isinstance(b, LiteLLM)
    assert b.decide("s", "u")[0]["choice"] == 1
    assert calls["model"] == "bedrock/some-model" and calls["response_format"] == {"type": "json_object"}


def test_config_llm_provider(tmp_path, kab_df):
    from bakuwil.config import build_matcher

    m, _ = build_matcher({"type": "llm", "llm": {"backend": "ollama:qwen2.5:7b", "temperature": 0.2}})
    assert m.llm.model == "qwen2.5:7b" and m.llm.temperature == 0.2
    m2, _ = build_matcher({"type": "llm", "llm": {"provider": "openai_compatible", "model": "x",
                                                   "base_url": "http://h/v1"}})
    assert m2.llm.base_url == "http://h/v1"


# --------------------------------------------------------------------------- Google geocoder
gpd = pytest.importorskip("geopandas")


def _google(monkeypatch, responses, **kw):
    from bakuwil.geocode import GoogleGeocoder

    g = GoogleGeocoder(api_key="k", min_interval=0, max_workers=1, **kw)
    seen = []

    def get(url, params=None, timeout=None):
        seen.append(params)
        return responses.pop(0) if isinstance(responses, list) else responses(params)

    monkeypatch.setattr(g.session, "get", get)
    monkeypatch.setattr("bakuwil.geocode.providers.time.sleep", lambda s: None)
    return g, seen


GOOD = Resp(200, {"status": "OK", "results": [{
    "formatted_address": "Cibinong, Bogor, Jawa Barat", "types": ["locality"], "place_id": "p1",
    "geometry": {"location": {"lat": -6.48, "lng": 106.85}, "location_type": "APPROXIMATE"}}]})


def test_google_parses_and_retries_quota(monkeypatch):
    g, seen = _google(monkeypatch, [Resp(200, {"status": "OVER_QUERY_LIMIT"}), GOOD],
                      components="country:ID", region="id")
    hits = g.geocode("Cibinong")
    assert hits[0]["lat"] == -6.48 and hits[0]["confidence"] == 0.4 and hits[0]["location_type"] == "APPROXIMATE"
    assert len(seen) == 2 and seen[0]["components"] == "country:ID" and seen[0]["key"] == "k"
    assert "k" not in g.cache_key


def test_google_request_denied_stops_run(monkeypatch, kec_ref):
    from shapely.geometry import box

    from bakuwil.geocode import GeocodeMatcher, GeocoderAuthError

    g, seen = _google(monkeypatch, lambda p: Resp(200, {"status": "REQUEST_DENIED", "error_message": "API key invalid"}))
    polys = gpd.GeoDataFrame({"code": ["3201010001"]}, geometry=[box(106, -7, 107, -6)], crs="EPSG:4326")
    m = GeocodeMatcher(g, polys, "code", code_transform=7, show_progress=False)
    with pytest.raises(GeocoderAuthError):
        m.match(pd.DataFrame({"x": [f"place {i}" for i in range(20)]}), "x", kec_ref)
    assert len(seen) == 1  # stopped at the first denial instead of trying all 20


def test_google_key_from_env_and_cache_ttl(monkeypatch, tmp_path, kec_ref):
    from shapely.geometry import box

    from bakuwil.geocode import GeocodeCache, GeocodeMatcher, GoogleGeocoder

    monkeypatch.delenv("GOOGLE_MAPS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GOOGLE_MAPS_API_KEY"):
        GoogleGeocoder()
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "envkey")
    assert GoogleGeocoder().api_key == "envkey" and GoogleGeocoder.cache_max_age_days == 30

    g, seen = _google(monkeypatch, lambda p: GOOD)
    polys = gpd.GeoDataFrame({"code": ["3201010001"]}, geometry=[box(106, -7, 107, -6)], crs="EPSG:4326")
    cache = GeocodeCache(tmp_path / "g.sqlite")
    m = GeocodeMatcher(g, polys, "code", code_transform=7, cache=cache, show_progress=False)
    df = pd.DataFrame({"x": ["Cibinong"]})
    assert m.match(df, "x", kec_ref).data["match_code"].iloc[0] == "3201010"
    m.match(df, "x", kec_ref)
    assert len(seen) == 1  # fresh cache hit
    cache._conn.execute("UPDATE geocode SET created_at = datetime('now', '-31 days')")
    m.match(df, "x", kec_ref)
    assert len(seen) == 2  # older than 30 days -> fetched again
    assert cache.purge(g.cache_key, 30) == 0
