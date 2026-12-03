"""LLM helpers. Default provider: a free local model served by Ollama.

Environment variables (read from .env):
  LLM_PROVIDER     ollama (default) or anthropic
  LLM_MODEL        model name; defaults depend on the provider
  OLLAMA_BASE_URL  default http://localhost:11434/v1
"""
import json
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODELS = {"ollama": "llama3.1", "anthropic": "claude-sonnet-5-5"}


def provider():
    return os.environ.get("LLM_PROVIDER", "ollama").lower()


def model_name():
    return os.environ.get("LLM_MODEL") or DEFAULT_MODELS[provider()]


@lru_cache(maxsize=1)
def get_client():
    p = provider()
    if p == "ollama":
        from openai import OpenAI
        return OpenAI(
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            api_key="ollama",           # required by the client, ignored by Ollama
            timeout=180,                # the first call loads the model and can be slow
        )
    if p == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        from anthropic import Anthropic
        return Anthropic()
    raise RuntimeError(f"Unknown LLM_PROVIDER '{p}'. Use 'ollama' or 'anthropic'.")


def _json_from_text(text):
    """Fallback for models that answer with JSON text instead of a tool call."""
    if not text:
        return {}
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def call_tool(system, user_text, tool):
    """Return the arguments the model passes to `tool`, as a dict ({} if none)."""
    client = get_client()
    if provider() == "anthropic":
        r = client.messages.create(
            model=model_name(), max_tokens=500, system=system, tools=[tool],
            tool_choice={"type": "tool", "name": tool["name"]},
            messages=[{"role": "user", "content": user_text}],
        )
        return next((dict(b.input) for b in r.content if b.type == "tool_use"), {})

    r = client.chat.completions.create(
        model=model_name(), temperature=0,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user_text}],
        tools=[{"type": "function", "function": {
            "name": tool["name"], "description": tool["description"],
            "parameters": tool["input_schema"]}}],
    )
    msg = r.choices[0].message
    if msg.tool_calls:
        try:
            args = json.loads(msg.tool_calls[0].function.arguments or "{}")
            return args if isinstance(args, dict) else {}
        except json.JSONDecodeError:
            return {}
    return _json_from_text(msg.content)


def complete(system, user_text):
    """Plain text completion."""
    client = get_client()
    if provider() == "anthropic":
        r = client.messages.create(
            model=model_name(), max_tokens=400, system=system,
            messages=[{"role": "user", "content": user_text}],
        )
        return "".join(b.text for b in r.content if b.type == "text")

    r = client.chat.completions.create(
        model=model_name(), temperature=0.2,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user_text}],
    )
    return r.choices[0].message.content or ""
