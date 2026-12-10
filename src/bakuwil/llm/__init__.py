"""LLM-assisted matching with any model: Claude, OpenAI-compatible servers (OpenAI, Azure,
Gemini, Ollama, vLLM, OpenRouter, Groq, ...), LiteLLM, or your own function."""

from .clients import (
    PROVIDERS,
    CallableLLM,
    ClaudeLLM,
    JSONLLM,
    LiteLLM,
    LLMBackend,
    OpenAICompatibleLLM,
    available_providers,
    make_llm,
    parse_json_lenient,
)
from .matcher import SYSTEM_PROMPT, LLMMatcher

__all__ = ["LLMMatcher", "LLMBackend", "JSONLLM", "ClaudeLLM", "OpenAICompatibleLLM", "LiteLLM", "CallableLLM",
           "make_llm", "available_providers", "PROVIDERS", "parse_json_lenient", "SYSTEM_PROMPT"]
