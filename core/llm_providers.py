"""
Multi-LLM provider abstraction.
Supports Groq (free, fast cloud API) and Ollama (free local models).
"""

from typing import Generator

from core.config import GROQ_API_KEY, GROQ_BASE_URL, OLLAMA_BASE_URL


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------

PROVIDERS: dict[str, dict] = {}


def _register_providers():
    """Detect which providers are available based on API keys."""
    global PROVIDERS

    if GROQ_API_KEY and not GROQ_API_KEY.startswith("gsk_your"):
        PROVIDERS["Groq"] = {
            "models": [
                "llama-3.3-70b-versatile",
                "llama-3.1-8b-instant",
                "gemma2-9b-it",
                "mixtral-8x7b-32768",
                "llama3-70b-8192",
                "llama3-8b-8192",
            ],
            "default": "llama-3.3-70b-versatile",
        }

    # Ollama is always available if the server is running
    PROVIDERS["Ollama (Local)"] = {
        "models": ["llama3", "llama3.1", "mistral", "gemma2", "phi3", "qwen2"],
        "default": "llama3",
    }


_register_providers()


# ---------------------------------------------------------------------------
# Chat functions
# ---------------------------------------------------------------------------

def chat_groq(
    messages: list[dict],
    model: str = "llama-3.3-70b-versatile",
    temperature: float = 0.3,
    stream: bool = True,
) -> Generator[str, None, None]:
    """Stream a response from Groq. Uses OpenAI-compatible API."""
    from openai import OpenAI

    client = OpenAI(
        api_key=GROQ_API_KEY,
        base_url=GROQ_BASE_URL,
    )
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        stream=stream,
        max_tokens=4096,
    )

    if stream:
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    else:
        yield response.choices[0].message.content


def chat_ollama(
    messages: list[dict],
    model: str = "llama3",
    temperature: float = 0.3,
    stream: bool = True,
) -> Generator[str, None, None]:
    """Stream a response from a local Ollama model."""
    import requests

    url = f"{OLLAMA_BASE_URL}/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "options": {"temperature": temperature},
    }

    if stream:
        resp = requests.post(url, json=payload, stream=True, timeout=120)
        resp.raise_for_status()
        import json
        for line in resp.iter_lines():
            if line:
                data = json.loads(line)
                content = data.get("message", {}).get("content", "")
                if content:
                    yield content
    else:
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        yield resp.json()["message"]["content"]


# ---------------------------------------------------------------------------
# Unified chat interface
# ---------------------------------------------------------------------------

CHAT_FUNCTIONS = {
    "Groq": chat_groq,
    "Ollama (Local)": chat_ollama,
}


def chat(
    provider: str,
    model: str,
    messages: list[dict],
    temperature: float = 0.3,
    stream: bool = True,
) -> Generator[str, None, None]:
    """Unified chat interface across all providers."""
    chat_fn = CHAT_FUNCTIONS.get(provider)
    if chat_fn is None:
        raise ValueError(f"Unknown provider: {provider}. Available: {list(CHAT_FUNCTIONS.keys())}")
    yield from chat_fn(messages, model=model, temperature=temperature, stream=stream)


def get_available_providers() -> dict:
    """Return available providers and their models."""
    return PROVIDERS
