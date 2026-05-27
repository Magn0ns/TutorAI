"""src/ollama_llm.py

Small utilities to instantiate Ollama-backed LLMs in a consistent way.

Why this file exists:
- Centralizing parameters avoids "mystery defaults" and makes experiments easier.
"""

from __future__ import annotations

from langchain_ollama import ChatOllama


def make_chat_llm(
    model: str = "llama3.2",
    temperature: float = 0.1,
    num_predict: int = 512,
    base_url: str | None = None,
    format: object | str | None = None,
):
    """Create a ChatOllama client with sensible defaults."""

    # `num_predict` maps to Ollama's generation length ("max new tokens"-ish).
    # NOTE: In Ollama, most runtime parameters are part of `options`.
    # LangChain's ChatOllama exposes some of them as top-level kwargs.
    return ChatOllama(
        model=model,
        temperature=temperature,
        num_predict=num_predict,
        base_url=base_url,
        format=format,
    )
