"""LLM helpers. Providers: nebius (default), ollama (local, free), anthropic.

Environment variables (read from .env, never hardcode keys):
  LLM_PROVIDER     nebius | ollama | anthropic
  LLM_MODEL        model name; defaults depend on the provider
  NEBIUS_API_KEY   required for nebius;  NEBIUS_BASE_URL optional
  OLLAMA_BASE_URL  optional, default http://localhost:11434/v1
"""
import json
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODELS = {
    "nebius": "meta-llama/Llama-3.3-70B-Instruct",   # check the exact ID in the Nebius console
    "ollama": "llama3.1",
    "anthropic": "claude-sonnet-5-5",
}


def provider():
    return os.environ.get("LLM_PROVIDER", "nebius").lower()


def model_name():
    p = provider()
    if p not in DEFAULT_MODELS:
        raise RuntimeError(f"Unknown LLM_PROVIDER '{p}'. Use nebius, ollama or anthropic.")
    return os.environ.get("LLM_MODEL") or DEFAULT_MODELS[p]


@lru_cache(maxsize=1)
def get_client():
    p = provider()
    if p == "nebius":
        key = os.environ.get("NEBIUS_API_KEY")
        if not key:
            raise RuntimeError("NEBIUS_API_KEY is not set. Add it to your .env file.")
        from openai import OpenAI
        return OpenAI(
            base_url=os.environ.get("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1/"),
            api_key=key,
            timeout=60,
        )
    if p == "ollama":
        from openai import OpenAI
        return OpenAI(
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            api_key="ollama",           # required by the client, ignored by Ollama
            timeout=180,                # the first call loads the model and can be slow
        )
    if p == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Add it to your .env file.")
        from anthropic import Anthropic
        return Anthropic()
    raise RuntimeError(f"Unknown LLM_PROVIDER '{p}'. Use nebius, ollama or anthropic.")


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

    # nebius and ollama share the OpenAI-compatible chat API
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
