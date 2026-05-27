"""src/qa.py

Question answering over retrieved context (RAG)

Here used:
    - ChatPromptTemplate
    - ChatOllama


We add:
- Italian tutoring tone
- Optional decomposition steps (for transparency to the student)
"""

from __future__ import annotations

from typing import List, Tuple

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from ollama_llm import make_chat_llm


_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Sei un tutor universitario. Rispondi SOLO usando il contesto fornito. "
            "Se l'informazione non è nel contesto, dì chiaramente che non lo sai "
            "e suggerisci allo studente cosa cercare nelle slide/appunti. "
            "Rispondi in italiano se lo studente ha scritto in italiano.",
        ),
        (
            "user",
            "CONTESTO (estratti da materiali del corso):\n{context}\n\n"
            "DOMANDA:\n{question}\n\n"
            "STEP (se presenti):\n{steps}\n\n"
            "RISPOSTA:",
        ),
    ]
)


def _format_steps(steps: List[str] | None) -> str:
    if not steps:
        return "(non richiesti)"
    return "\n".join(f"{i+1}. {s}" for i, s in enumerate(steps))


def _format_context(docs_and_scores: List[Tuple[Document, float]]) -> str:
    # Provide the model with strong grounding: each chunk is labeled.
    blocks = []
    for doc, score in docs_and_scores:
        meta = doc.metadata or {}
        source = meta.get("source", meta.get("file_path", "unknown_source"))
        page = meta.get("page", meta.get("page_number", None))
        slide_id = meta.get("slide_id", None)
        start_index = meta.get("start_index", None)

        label_parts = [f"score={score:.3f}"]
        if slide_id:
            label_parts.append(f"slide={slide_id}")
        if page is not None:
            label_parts.append(f"page={page}")
        if start_index is not None:
            label_parts.append(f"idx={start_index}")
        label_parts.append(f"src={source}")

        label = " | ".join(label_parts)
        blocks.append(f"[{label}]\n{doc.page_content}")

    return "\n\n---\n\n".join(blocks)


def answer_question(
    question: str,
    docs_and_scores: List[Tuple[Document, float]],
    steps: List[str] | None = None,
    model: str = "llama3.2",
) -> str:
    if not docs_and_scores:
        return "🤷 Non trovo materiale rilevante nel dataset per rispondere con sicurezza."

    llm = make_chat_llm(model=model, temperature=0.1, num_predict=700)

    context = _format_context(docs_and_scores)
    chain = _PROMPT | llm | StrOutputParser()
    return chain.invoke(
        {
            "context": context,
            "question": question,
            "steps": _format_steps(steps),
        }
    )
