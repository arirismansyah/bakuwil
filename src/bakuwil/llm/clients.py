"""LLM backends for :class:`~bakuwil.llm.LLMMatcher` -- any model, any provider.

Every backend implements ``decide(system, user) -> list[dict(item, choice, confidence, reason)]``.

* :class:`ClaudeLLM` -- Anthropic Claude through the official ``anthropic`` SDK.
* :class:`OpenAICompatibleLLM` -- any server speaking the OpenAI Chat Completions API over
  plain HTTP (no SDK needed): OpenAI, Azure OpenAI, Google Gemini, Ollama, LM Studio, vLLM,
  llama.cpp, OpenRouter, Groq, Together, DeepSeek, Mistral, ...
* :class:`LiteLLM` -- anything LiteLLM supports (Bedrock, Vertex AI, Cohere, ...).
* :class:`CallableLLM` -- your own function.

The shortcut ``make_llm("provider:model")`` (also accepted by ``LLMMatcher``) picks the right
backend, endpoint and API-key environment variable, e.g. ``"openai:<model>"``,
``"gemini:<model>"``, ``"ollama:<model>"``, ``"claude:claude-opus-5-5"``.
"""

from __future__ import annotations

import json
import os
import re
import threading
from typing import Any, Callable, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .._utils import optional_import

DEFAULT_MODEL = "claude-opus-5-5"


def _schemas():
    pyd = optional_import("pydantic", "llm")  # core dependency; kept lazy for import speed

    class Decision(pyd.BaseModel):
        item: int
        choice: Optional[int]
        confidence: float
        reason: str

    class Decisions(pyd.BaseModel):
        decisions: list[Decision]

    return Decision, Decisions


def _strict_schema(schema: dict) -> dict:
    """JSON schema with ``additionalProperties: false`` everywhere (needed for strict modes)."""
    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                node.setdefault("additionalProperties", False)
                node["required"] = list(node.get("properties", {}))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        return node
    return walk(json.loads(json.dumps(schema)))


def parse_json_lenient(text: str) -> Any:
    """Parse model output that should be JSON but may be wrapped in prose or ``` fences."""
    if text is None:
        raise ValueError("empty response")
    t = text.strip()
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL).strip()  # reasoning models
    m = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.DOTALL)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
    if not starts:
        raise ValueError(f"no JSON found in response: {text[:200]!r}")
    start = min(starts)
    end = max(t.rfind("}"), t.rfind("]"))
    return json.loads(t[start : end + 1])


class LLMBackend:
    """Interface: ``decide(system, user) -> list[dict(item, choice, confidence, reason)]``."""

    name = "llm"

    def decide(self, system: str, user: str) -> list[dict[str, Any]]:
        raise NotImplementedError

    def usage(self) -> dict[str, Any]:
        return {}

    def params(self) -> dict[str, Any]:
        return {"backend": self.name}


class JSONLLM(LLMBackend):
    """Base for backends that return JSON text: adds format instructions, lenient parsing,
    schema validation and one corrective retry when the output is malformed."""

    name = "json"

    def __init__(self, max_parse_retries: int = 1):
        self._Decision, self._Decisions = _schemas()
        self.schema = self._Decisions.model_json_schema()
        self.max_parse_retries = int(max_parse_retries)
        self._lock = threading.Lock()
        self._usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "parse_retries": 0}

    def _complete(self, messages: list[dict[str, str]]) -> str:
        """Send chat messages, return the assistant text."""
        raise NotImplementedError

    def _add_usage(self, input_tokens: Any = 0, output_tokens: Any = 0) -> None:
        with self._lock:
            self._usage["requests"] += 1
            self._usage["input_tokens"] += int(input_tokens or 0)
            self._usage["output_tokens"] += int(output_tokens or 0)

    def format_instructions(self) -> str:
        return ("Respond with a single JSON object and nothing else, of the form "
                '{"decisions": [{"item": <int>, "choice": <candidate number or null>, '
                '"confidence": <0..1>, "reason": "<short sentence>"}]}, with exactly one entry per item.')

    def validate(self, data: Any) -> list[dict[str, Any]]:
        if isinstance(data, list):
            data = {"decisions": data}
        return [d.model_dump() for d in self._Decisions.model_validate(data).decisions]

    def decide(self, system: str, user: str) -> list[dict[str, Any]]:
        messages = [{"role": "system", "content": f"{system}\n\n{self.format_instructions()}"},
                    {"role": "user", "content": user}]
        last_err: Exception | None = None
        for attempt in range(self.max_parse_retries + 1):
            text = self._complete(messages)
            try:
                return self.validate(parse_json_lenient(text))
            except Exception as exc:  # noqa: BLE001 - malformed output: ask once more
                last_err = exc
                with self._lock:
                    self._usage["parse_retries"] += 1
                messages = messages + [
                    {"role": "assistant", "content": text or ""},
                    {"role": "user", "content": f"That was not valid JSON for the required format ({exc}). "
                                                 "Reply again with only the JSON object."},
                ]
        raise RuntimeError(f"Model output could not be parsed: {last_err}")

    def usage(self) -> dict[str, Any]:
        return dict(self._usage)


class ClaudeLLM(LLMBackend):
    """Claude via the Anthropic SDK with structured (schema-validated) output.

    Credentials are resolved by the SDK (``ANTHROPIC_API_KEY`` or an ``ant auth login``
    profile). Server-side refusal fallbacks are enabled by default (``fallbacks="default"``);
    pass ``fallbacks=None`` to turn them off.

    Parameters
    ----------
    model : Claude model id (default ``claude-opus-5-5``).
    effort : ``low`` | ``medium`` | ``high`` | ``xhigh`` | ``max``. Picking among a short list of
        candidates is a classification-style task, so ``low`` is the default; raise it if
        your data are very ambiguous.
    client : an existing ``anthropic.Anthropic`` client (e.g. Bedrock/Vertex/Foundry clients).
    """

    name = "claude"

    def __init__(self, model: str = DEFAULT_MODEL, effort: str | None = "low", max_tokens: int = 16000,
                 client: Any = None, fallbacks: Any = "default", **client_kwargs: Any):
        anthropic = optional_import("anthropic", "claude")
        self.anthropic = anthropic
        self.client = client or anthropic.Anthropic(**client_kwargs)
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks
        self._Decision, self._Decisions = _schemas()
        self._lock = threading.Lock()
        self._usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "refusals": 0}

    def decide(self, system: str, user: str) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=self._Decisions,
        )
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        if self.fallbacks:
            resp = self.client.beta.messages.parse(betas=["server-side-fallback-2026-07-01"], fallbacks=self.fallbacks, **kwargs)
        else:
            resp = self.client.messages.parse(**kwargs)
        with self._lock:
            self._usage["requests"] += 1
            u = getattr(resp, "usage", None)
            if u is not None:
                self._usage["input_tokens"] += int(getattr(u, "input_tokens", 0) or 0)
                self._usage["output_tokens"] += int(getattr(u, "output_tokens", 0) or 0)
        if resp.stop_reason == "refusal":
            with self._lock:
                self._usage["refusals"] += 1
            raise RuntimeError(f"Model declined the request ({getattr(resp, 'stop_details', None)})")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("Response hit max_tokens; lower batch_size or raise max_tokens.")
        parsed = resp.parsed_output
        if parsed is None:
            raise RuntimeError("No structured output returned.")
        return [d.model_dump() for d in parsed.decisions]

    def usage(self) -> dict[str, Any]:
        return {**self._usage, "model": self.model}

    def params(self) -> dict[str, Any]:
        return {"backend": self.name, "model": self.model, "effort": self.effort}




class OpenAICompatibleLLM(JSONLLM):
    """Any OpenAI-compatible Chat Completions endpoint, via plain HTTP (no SDK needed).

    Parameters
    ----------
    model : model name as the server knows it.
    base_url : API root ending before ``/chat/completions``, e.g. ``https://api.openai.com/v1``,
        ``http://localhost:11434/v1`` (Ollama), ``https://<resource>.openai.azure.com/openai/v1``.
    api_key : key; defaults to the environment variable ``api_key_env``. Leave empty for local
        servers that need none.
    json_mode : how to ask for JSON. ``"auto"`` (default) tries a strict JSON schema, then
        ``{"type": "json_object"}``, then plain prompting -- remembering what the server accepts.
        Or force ``"schema"``, ``"object"`` or ``"none"``.
    temperature : sampling temperature (default 0 for stable decisions; ``None`` to omit for
        models that reject it).
    auth_header / auth_prefix : header carrying the key (``Authorization: Bearer <key>`` by
        default; Azure uses ``api-key`` with no prefix).
    extra_body : extra JSON fields merged into each request (e.g. ``{"reasoning_effort": "low"}``).
    """

    name = "openai_compatible"

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", api_key: str | None = None,
                 api_key_env: str | None = "OPENAI_API_KEY", json_mode: str = "auto",
                 temperature: float | None = 0.0, max_tokens: int | None = 4096, timeout: float = 120.0,
                 headers: dict[str, str] | None = None, auth_header: str = "Authorization",
                 auth_prefix: str = "Bearer ", extra_body: dict[str, Any] | None = None,
                 query_params: dict[str, str] | None = None, retries: int = 4, max_parse_retries: int = 1,
                 provider: str | None = None):
        super().__init__(max_parse_retries=max_parse_retries)
        if json_mode not in ("auto", "schema", "object", "none"):
            raise ValueError("json_mode must be auto, schema, object or none")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or (os.environ.get(api_key_env) if api_key_env else None)
        self.api_key_env = api_key_env
        self.json_mode = json_mode
        self._modes = ["schema", "object", "none"] if json_mode == "auto" else [json_mode]
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.extra_body = dict(extra_body or {})
        self.query_params = dict(query_params or {})
        self.provider = provider or "openai_compatible"
        s = requests.Session()
        retry = Retry(total=retries, backoff_factor=1.5, status_forcelist=(408, 429, 500, 502, 503, 504),
                      allowed_methods=("POST",), respect_retry_after_header=True)
        s.mount("https://", HTTPAdapter(max_retries=retry))
        s.mount("http://", HTTPAdapter(max_retries=retry))
        s.headers.update({"Content-Type": "application/json", **(headers or {})})
        if self.api_key:
            s.headers[auth_header] = f"{auth_prefix}{self.api_key}"
        self.session = s

    def _response_format(self, mode: str) -> dict | None:
        if mode == "schema":
            return {"type": "json_schema",
                    "json_schema": {"name": "decisions", "strict": True, "schema": _strict_schema(self.schema)}}
        if mode == "object":
            return {"type": "json_object"}
        return None

    def _complete(self, messages: list[dict[str, str]]) -> str:
        last: requests.Response | None = None
        for mode in list(self._modes):
            body: dict[str, Any] = {"model": self.model, "messages": messages, **self.extra_body}
            if self.temperature is not None:
                body["temperature"] = self.temperature
            if self.max_tokens:
                body["max_tokens"] = self.max_tokens
            rf = self._response_format(mode)
            if rf:
                body["response_format"] = rf
            r = self.session.post(f"{self.base_url}/chat/completions", json=body, params=self.query_params or None,
                                  timeout=self.timeout)
            if r.status_code in (400, 422) and rf is not None and len(self._modes) > 1:
                # server doesn't support this response_format -> fall back and remember
                last = r
                self._modes = self._modes[self._modes.index(mode) + 1 :]
                continue
            if r.status_code in (401, 403):
                hint = f" (set {self.api_key_env})" if self.api_key_env and not self.api_key else ""
                raise PermissionError(f"{self.provider}: authentication failed{hint}: {r.text[:300]}")
            if r.status_code >= 400:
                raise RuntimeError(f"{self.provider}: HTTP {r.status_code}: {r.text[:500]}")
            js = r.json()
            u = js.get("usage") or {}
            self._add_usage(u.get("prompt_tokens"), u.get("completion_tokens"))
            choice = (js.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            if msg.get("refusal"):
                raise RuntimeError(f"{self.provider}: model refused: {msg['refusal']}")
            if choice.get("finish_reason") == "length":
                raise RuntimeError(f"{self.provider}: output truncated (max_tokens); lower batch_size or raise max_tokens")
            content = msg.get("content")
            if isinstance(content, list):  # some servers return content parts
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            return content or ""
        raise RuntimeError(f"{self.provider}: request rejected: HTTP {last.status_code if last else '?'}: "
                           f"{last.text[:500] if last is not None else ''}")

    def params(self) -> dict[str, Any]:
        return {"backend": self.name, "provider": self.provider, "model": self.model, "base_url": self.base_url}

    def usage(self) -> dict[str, Any]:
        return {**super().usage(), "model": self.model, "provider": self.provider}


class LiteLLM(JSONLLM):
    """Any provider supported by LiteLLM (``pip install litellm``), e.g. ``"bedrock/..."``,
    ``"vertex_ai/..."``, ``"cohere/..."``. Credentials follow LiteLLM's environment variables."""

    name = "litellm"

    def __init__(self, model: str, temperature: float | None = 0.0, max_tokens: int | None = 4096,
                 json_object: bool = True, max_parse_retries: int = 1, **completion_kwargs: Any):
        super().__init__(max_parse_retries=max_parse_retries)
        self.litellm = optional_import("litellm", "litellm")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.json_object = json_object
        self.kwargs = completion_kwargs

    def _complete(self, messages: list[dict[str, str]]) -> str:
        kw: dict[str, Any] = dict(model=self.model, messages=messages, **self.kwargs)
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        if self.max_tokens:
            kw["max_tokens"] = self.max_tokens
        if self.json_object:
            kw["response_format"] = {"type": "json_object"}
        resp = self.litellm.completion(**kw)
        u = getattr(resp, "usage", None)
        self._add_usage(getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0))
        return resp.choices[0].message.content or ""

    def params(self) -> dict[str, Any]:
        return {"backend": self.name, "model": self.model}

    def usage(self) -> dict[str, Any]:
        return {**super().usage(), "model": self.model}


class CallableLLM(JSONLLM):
    """Bring your own model: ``fn(system, user, json_schema) -> dict | list | str``.

    The result must be (or contain, as JSON text) ``{"decisions": [{"item": 0, "choice": 2,
    "confidence": 0.9, "reason": "..."}]}``. Prose or ``` fences around the JSON are tolerated.
    """

    name = "callable"

    def __init__(self, fn: Callable[[str, str, dict], Any], name: str = "callable"):
        super().__init__(max_parse_retries=0)
        self.fn = fn
        self.name = name

    def decide(self, system: str, user: str) -> list[dict[str, Any]]:
        out = self.fn(system, user, self.schema)
        self._add_usage()
        if isinstance(out, str):
            out = parse_json_lenient(out)
        return self.validate(out)

    def usage(self) -> dict[str, Any]:
        return {"requests": self._usage["requests"]}


# --------------------------------------------------------------------------- provider shortcuts
# name -> (base_url, api-key env var, extra constructor kwargs)
PROVIDERS: dict[str, tuple[str | None, str | None, dict[str, Any]]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", {}),
    "azure": (None, "AZURE_OPENAI_API_KEY", {"auth_header": "api-key", "auth_prefix": ""}),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", {}),
    "ollama": ("http://localhost:11434/v1", None, {}),
    "lmstudio": ("http://localhost:1234/v1", None, {}),
    "vllm": ("http://localhost:8000/v1", None, {}),
    "llamacpp": ("http://localhost:8080/v1", None, {}),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", {}),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", {}),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY", {}),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", {}),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY", {}),
}


def available_providers() -> list[str]:
    return sorted([*PROVIDERS, "claude", "anthropic", "litellm", "openai_compatible"])


def make_llm(backend: "LLMBackend | str | Callable | None" = None, **kwargs: Any) -> LLMBackend:
    """Build a backend.

    * ``LLMBackend`` instance -> returned as is; a callable -> :class:`CallableLLM`
    * ``None`` / ``"claude"`` / ``"anthropic"`` -> :class:`ClaudeLLM` (``kwargs`` go to it)
    * ``"provider:model"`` -> e.g. ``"ollama:qwen2.5:7b"``, ``"openai:<model>"``,
      ``"gemini:<model>"``, ``"claude:claude-opus-5-5"``, ``"litellm:bedrock/<model>"``
    * ``"openai_compatible"`` + ``model=`` and ``base_url=`` -> any other endpoint
    * a provider name alone + ``model=`` in ``kwargs`` also works (handy in YAML configs)
    """
    if isinstance(backend, LLMBackend):
        return backend
    if callable(backend):
        return CallableLLM(backend)
    kwargs = dict(kwargs)
    provider, model = None, kwargs.pop("model", None)
    if backend is not None:
        provider, _, rest = str(backend).partition(":")
        provider = provider.lower()
        model = rest or model
    if provider in (None, "claude", "anthropic"):
        return ClaudeLLM(model=model or DEFAULT_MODEL, **kwargs)
    if provider == "litellm":
        if not model:
            raise ValueError("litellm needs a model, e.g. 'litellm:bedrock/<model-id>'")
        return LiteLLM(model, **kwargs)
    if provider == "openai_compatible":
        if not model or "base_url" not in kwargs:
            raise ValueError("openai_compatible needs model= and base_url=")
        return OpenAICompatibleLLM(model, **kwargs)
    if provider in PROVIDERS:
        if not model:
            raise ValueError(f"Give a model, e.g. '{provider}:<model-name>'")
        base_url, key_env, extra = PROVIDERS[provider]
        base_url = kwargs.pop("base_url", None) or base_url
        if base_url is None:
            raise ValueError(f"{provider} needs base_url= (your endpoint)")
        cfg = {"api_key_env": key_env, **extra, **kwargs}
        return OpenAICompatibleLLM(model, base_url=base_url, provider=provider, **cfg)
    raise ValueError(f"Unknown LLM provider {provider!r}. Available: {available_providers()}")
