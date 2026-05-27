"""src/llm_chains.py

LLM chains: answering + MCQ generation
-------------------------------------

We use pattern
  prompt_template | llm | output_parser

- Answer chain: Italian tutor, grounded in retrieved context.
- MCQ chain: generates multiple-choice questions *about the same topic*.

We also keep metadata in the context (source/page/slide_id) to make it easier
for the model to cite.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama


def _format_context(docs_and_scores: List[Tuple[Document, float]], max_chars: int = 12000) -> str:
    """Create a single context string with lightweight citations."""
    parts: List[str] = []
    total = 0

    for doc, score in docs_and_scores:
        md = doc.metadata or {}
        source = md.get("source") or "unknown"
        page = md.get("page")
        slide_id = md.get("slide_id")

        header_bits = [f"source={source}"]
        if page is not None:
            header_bits.append(f"page={page}")
        if slide_id:
            header_bits.append(f"slide={slide_id}")
        header_bits.append(f"score={score:.3f}")

        chunk = f"[{', '.join(header_bits)}]\n{doc.page_content.strip()}"

        if total + len(chunk) > max_chars:
            break
        parts.append(chunk)
        total += len(chunk)

    return "\n\n---\n\n".join(parts)


def build_answer_chain(model: str = "llama3.2", temperature: float = 0.1, num_predict: int = 600):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Sei un tutor universitario. Devi rispondere in italiano. "
                "Usa SOLO le informazioni presenti nel CONTENUTO fornito. "
                "Se non trovi la risposta nel contenuto, dì esplicitamente che non lo sai. "
                "Evita supposizioni e dettagli inventati.",
            ),
            (
                "user",
                "CONTENUTO (da cui puoi attingere):\n{context}\n\n"
                "DOMANDA: {question}\n\n"
                "Rispondi in modo chiaro, e se utile fai esempi."
            ),
        ]
    )

    llm = ChatOllama(model=model, temperature=temperature, num_predict=num_predict)
    return prompt | llm | StrOutputParser()


def answer_question(
    chain,
    question: str,
    docs_and_scores: List[Tuple[Document, float]],
) -> str:
    context = _format_context(docs_and_scores)
    if not context.strip():
        return "🤷 Non ho trovato materiale pertinente nel dataset per rispondere con sicurezza."
    return chain.invoke({"context": context, "question": question})


def build_mcq_chain(
    model: str = "llama3.2",
    temperature: float = 0.0,
    num_predict: int = 700,
):
    """Chain that returns *JSON* (as a string) using Ollama structured outputs.

    Ollama's /api/chat supports a `format` field that can be `json` or a JSON schema.
    LangChain's ChatOllama forwards `format` to Ollama.
    """

    schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "mcqs": {
                "type": "array",
                "minItems": 3,
                "maxItems": 5,
                "items": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "options": {
                            "type": "array",
                            "minItems": 4,
                            "maxItems": 4,
                            "items": {"type": "string"},
                        },
                        "correct_index": {"type": "integer", "minimum": 0, "maximum": 3},
                        "explanation": {"type": "string"},
                    },
                    "required": ["question", "options", "correct_index", "explanation"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["mcqs"],
        "additionalProperties": False,
    }

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Sei un tutor universitario che crea quiz a risposta multipla. "
                "Devi basarti SOLO sul contenuto fornito. "
                "Niente domande su cose non presenti nel contenuto.",
            ),
            (
                "user",
                "CONTENUTO:\n{context}\n\n"
                "ARGOMENTO richiesto dallo studente (domanda originale):\n{question}\n\n"
                "Genera 3-5 domande a risposta multipla (4 opzioni plausibili ciascuna, 3 fungono da distrattori e una sola effettivamente corretta che risponde alla domanda). "
                "Inserisci anche una spiegazione di circa 20 parole del perché la risposta corretta è corretta.",
            ),
        ]
    )

    llm = ChatOllama(
        model=model,
        temperature=temperature,
        num_predict=num_predict,
        format=schema,
    )

    return prompt | llm | StrOutputParser()


def generate_mcqs(
    chain,
    question: str,
    docs_and_scores: List[Tuple[Document, float]],
) -> Dict[str, Any]:
    context = _format_context(docs_and_scores)
    raw = chain.invoke({"context": context, "question": question})

    # `raw` should already be JSON text (thanks to schema).
    try:
        return json.loads(raw)
    except Exception:
        # Fallback: return raw for debugging.
        return {"mcqs": [], "_raw": raw}
