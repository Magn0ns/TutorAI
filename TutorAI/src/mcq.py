"""src/mcq.py

Multiple-choice question generation (MCQ)

Goal
-----
Generate 3–5 multiple-choice questions grounded in the retrieved context.

Pipeline:
    prompt templates + pipes + structured outputs, but with a deterministic guardrail.
"""

from __future__ import annotations

import json
from json import JSONDecodeError
from typing import Any, Dict, List, Tuple

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from ollama_llm import make_chat_llm
from qa import _format_context


# -----------------------------------------------------------------------------
# Explanation control
# -----------------------------------------------------------------------------
# Ask for short explanations (~30 words) and enforce a hard cap as UI guardrail.
MAX_EXPLANATION_WORDS = 40


def _cap_words(text: str, max_words: int = MAX_EXPLANATION_WORDS) -> str:
    """Cap a string to at most `max_words` words (simple guardrail)."""
    if not text:
        return text
    words = " ".join(text.split()).split(" ")
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).rstrip(" ,;:.") + "…"


# -----------------------------------------------------------------------------
# JSON Schemas
# -----------------------------------------------------------------------------

MCQ_ITEM_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "stem": {"type": "string"},
        "options": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 4,
            "maxItems": 4,
        },
        "answer_index": {"type": "integer", "minimum": 0, "maximum": 3},
        "explanation": {"type": "string"},
    },
    "required": ["stem", "options", "answer_index", "explanation"],
    "additionalProperties": False,
}

MCQ_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "minItems": 3,
            "maxItems": 5,
            "items": MCQ_ITEM_SCHEMA,
        }
    },
    "required": ["questions"],
    "additionalProperties": False,
}

# Option-level validation schema.
VALIDATION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "minItems": 4,
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "option_index": {"type": "integer", "minimum": 0, "maximum": 3},
                    "label": {
                        "type": "string",
                        "enum": ["SUPPORTED", "NOT_SUPPORTED", "CONTRADICTED"],
                    },
                    "evidence": {"type": "string"},
                },
                "required": ["option_index", "label", "evidence"],
                "additionalProperties": False,
            },
        },
        "supported_indices": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0, "maximum": 3},
        },
        "notes": {"type": "string"},
    },
    "required": ["verdicts", "supported_indices", "notes"],
    "additionalProperties": False,
}


# -----------------------------------------------------------------------------
# Prompts
# -----------------------------------------------------------------------------

_GEN_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Sei un tutor universitario. Genera domande a risposta multipla basate SOLO sul contesto fornito. "            "Non inventare concetti non presenti. Evita domande banali: preferisci comprensione e applicazione.",
        ),
        (
            "user",
            "CONTESTO:\n{context}\n\n"
            "DOMANDA ORIGINALE DELLO STUDENTE:\n{question}\n\n"
            "Istruzioni IMPORTANTI (da rispettare tutte):\n"
            "- Crea 3-5 domande a risposta multipla (4 opzioni A/B/C/D).\n"
            "- Deve esistere ESATTAMENTE 1 sola opzione corretta per domanda.\n"
            "- La risposta corretta deve essere direttamente supportata dal contesto (non per 'buon senso').\n"
            "- Le opzioni sbagliate devono essere plausibili ma NON corrette solo fuorvianti.\n"
            "- Evita domande troppo banali (es. 'X significa?'). Preferisci: differenze, implicazioni, esempi, scenari.\n"
            "- Fornisci la risposta corretta come `answer_index` (0=A, 1=B, 2=C, 3=D).\n"
            "- Nella `explanation` scrivi 1-2 frasi MIRATE (circa 20-35 parole, non oltre ~40):\n"
            "  (1) dettaglio discriminante, (2) mini-nota sui distrattori,\n"
            "  (3) una breve evidenza tra apici singoli (max 10 parole).\n"
            "  NON usare doppi apici (\") dentro i campi di testo.\n"
            "- Output: JSON conforme allo schema.\n",
        ),
    ]
)

_REPAIR_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Sei un tutor molto scrupoloso. Ti do un JSON di domande MCQ e devi correggerlo per garantire coerenza e collegamenti nel contesto. Non inventare nulla fuori contesto.",
        ),
        (
            "user",
            "CONTESTO:\n{context}\n\n"
            "DOMANDA ORIGINALE DELLO STUDENTE:\n{question}\n\n"
            "DRAFT JSON (potrebbe contenere errori):\n{draft_json}\n\n"
            "Compito:\n"
            "- Per OGNI domanda, assicurati che la risposta indicata da `answer_index` sia corretta e che sia supportata dal contesto.\n"
            "- Assicurati che tra le 4 opzioni ci sia l'opzione corretta e se c'è deve essere l'unica, le altre devono fungere da distrattori (se manca, riscrivi le opzioni).\n"
            "- Assicurati che esista ESATTAMENTE 1 opzione corretta (se più opzioni risultano corrette, riscrivi i distrattori).\n"
            "- Se una domanda non è supportata dal contesto, sostituiscila con una domanda che lo sia.\n"
            "- Mantieni 3-5 domande totali.\n"
            "- `explanation`: 1-2 frasi MIRATE (20-35 parole, non oltre ~40) + evidenza tra apici singoli (max 10 parole).\n"
            "  NON usare doppi apici (\") dentro i campi di testo.\n"
            "- Output: JSON conforme allo schema.\n",
        ),
    ]
)

_VALIDATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Sei un professore universitario severo e rigoroso. Devi giudicare le opzioni di una domanda solo usando il contesto. ",
        ),
        (
            "user",
            "CONTESTO:\n{context}\n\n"
            "MCQ (JSON):\n{mcq_json}\n\n"
            "Compito:\n"
            "- Valuta ciascuna delle 4 opzioni rispetto al contesto:\n"
            "  * SUPPORTED: secondo il contesto l'opzione è supportata quindi corretta.\n"
            "  * NOT_SUPPORTED: il contesto non basta per dedurla.\n"
            "  * CONTRADICTED: il contesto la contraddice.\n"
            "- Riporta `supported_indices` con gli indici delle opzioni SUPPORTED.\n"
            "- Per SUPPORTED o CONTRADICTED, in `evidence` copia una breve frase dal contesto (max 18 parole).\n"
            "- Output: JSON conforme allo schema.\n",
        ),
    ]
)

_FINALIZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Sei un tutor universitario scrupoloso che finalizza un set di MCQ. "            "Devi garantire che ogni domanda abbia ESATTAMENTE una sola risposta giusta supportata dal contesto, tra le 4 a disposizione. Non inventare.",
        ),
        (
            "user",
            "CONTESTO:\n{context}\n\n"
            "DOMANDA ORIGINALE DELLO STUDENTE:\n{question}\n\n"
            "MCQ (dopo repair):\n{repaired_json}\n\n"
            "REPORT DI VALIDAZIONE (potrebbe indicare ambiguità):\n{validation_report}\n\n"
            "Compito:\n"
            "- Produci 3-5 MCQ finali.\n"
            "- Per ogni MCQ: 4 opzioni, ESATTAMENTE solo 1 corretta.\n"
            "- Se una domanda ha 2+ opzioni SUPPORTED (ambigua): riscrivi i distrattori rendendoli NOT_SUPPORTED o CONTRADICTED.\n"
            "- Se una domanda ha 0 opzioni SUPPORTED: sostituiscila con una domanda supportata dal contesto.\n"
            "- Evita opzioni vaghe o equivalenti (sinonimi, 'in generale', 'spesso', ecc.).\n"
            "- `answer_index` deve puntare all'unica opzione corretta.\n"
            "- `explanation`: 1-2 frasi MIRATE (20-35 parole, non oltre circa 40) + evidenza tra apici singoli (max 20 parole).\n"
            "  NON usare doppi apici (\") dentro i campi di testo.\n"
            "- Output: JSON conforme allo schema.\n",
        ),
    ]
)

# Fallback prompt to repair malformed JSON
_FIX_JSON_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Sei un riparatore di JSON. Devi restituire SOLO JSON valido, senza testo extra, senza markdown, senza code fences.",
        ),
        (
            "user",
            "CONTESTO (per ricostruire se serve):\n{context}\n\n"
            "DOMANDA ORIGINALE:\n{question}\n\n"
            "TESTO ROTTO (potrebbe essere JSON incompleto o non valido):\n{broken}\n\n"
            "Istruzioni:\n"
            "- Restituisci SOLO JSON valido conforme allo schema richiesto.\n"
            "- Se il testo è incompleto/troncato, rigenera un JSON completo e coerente con il contesto.\n"
            "- Non inserire doppi apici (\") dentro le stringhe dei campi; se devi citare, usa apici singoli (').\n"
        ),
    ]
)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _invoke_json(
    chain,
    payload: Dict[str, Any],
    *,
    model: str,
    schema: Dict[str, Any],
    context: str,
    question: str,
    stage: str,
    num_predict_fix: int = 2000,
) -> Dict[str, Any]:
    """Invoke a chain and parse JSON. If parsing fails, run a deterministic JSON-repair step."""
    raw = chain.invoke(payload)
    try:
        return json.loads(raw)
    except JSONDecodeError:
        # Fallback: ask the model to output valid JSON only, constrained by schema.
        fix_llm = make_chat_llm(
            model=model,
            temperature=0.0,
            num_predict=num_predict_fix,
            format=schema,
        )
        fix_chain = _FIX_JSON_PROMPT | fix_llm | StrOutputParser()
        fixed_raw = fix_chain.invoke(
            {
                "context": context,
                "question": question,
                "broken": raw,
            }
        )
        return json.loads(fixed_raw)


def _validate_one(
    *,
    context: str,
    mcq_item: Dict[str, Any],
    model: str,
) -> Dict[str, Any]:
    """Run option-level validation for one MCQ item."""
    llm = make_chat_llm(
        model=model,
        temperature=0.0,
        num_predict=600,
        format=VALIDATION_SCHEMA,
    )
    chain = _VALIDATE_PROMPT | llm | StrOutputParser()
    return _invoke_json(
        chain,
        {
            "context": context,
            "mcq_json": json.dumps(mcq_item, ensure_ascii=False),
        },
        model=model,
        schema=VALIDATION_SCHEMA,
        context=context,
        question="(validation)",
        stage="validate",
        num_predict_fix=700,
    )


def _build_validation_report(
    *,
    context: str,
    mcqs: Dict[str, Any],
    model: str,
) -> Dict[str, Any]:
    """Validate each question; return a compact report used by the finalizer."""
    report_items: List[Dict[str, Any]] = []
    questions = mcqs.get("questions", []) if isinstance(mcqs, dict) else []
    for idx, q in enumerate(questions):
        try:
            v = _validate_one(context=context, mcq_item=q, model=model)
            report_items.append(
                {
                    "question_index": idx,
                    "stem": q.get("stem", ""),
                    "supported_indices": v.get("supported_indices", []),
                    "notes": v.get("notes", ""),
                    "verdicts": v.get("verdicts", []),
                }
            )
        except Exception as e:
            report_items.append(
                {
                    "question_index": idx,
                    "stem": q.get("stem", ""),
                    "supported_indices": [],
                    "notes": f"validation_error: {e}",
                    "verdicts": [],
                }
            )
    return {"validations": report_items}


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------

def generate_mcqs(
    question: str,
    docs_and_scores: List[Tuple[Document, float]],
    model: str = "llama3.2",
) -> Dict[str, Any]:
    """Return dict with key `questions` (list of MCQs)."""
    if not docs_and_scores:
        return {"questions": []}

    context = _format_context(docs_and_scores)

    # 1) Draft (creative but constrained)
    gen_llm = make_chat_llm(
        model=model,
        temperature=0.2,
        num_predict=1600,
        format=MCQ_SCHEMA,
    )
    gen_chain = _GEN_PROMPT | gen_llm | StrOutputParser()
    draft = _invoke_json(
        gen_chain,
        {"context": context, "question": question},
        model=model,
        schema=MCQ_SCHEMA,
        context=context,
        question=question,
        stage="gen",
    )

    # 2) Repair (deterministic)
    repair_llm = make_chat_llm(
        model=model,
        temperature=0.0,
        num_predict=1600,
        format=MCQ_SCHEMA,
    )
    repair_chain = _REPAIR_PROMPT | repair_llm | StrOutputParser()
    repaired = _invoke_json(
        repair_chain,
        {
            "context": context,
            "question": question,
            "draft_json": json.dumps(draft, ensure_ascii=False),
        },
        model=model,
        schema=MCQ_SCHEMA,
        context=context,
        question=question,
        stage="repair",
    )

    # 3) Validate (option-level grounding)
    validation_report = _build_validation_report(context=context, mcqs=repaired, model=model)

    # 4) Finalize (rewrite to enforce: exactly one supported option per question)
    finalize_llm = make_chat_llm(
        model=model,
        temperature=0.0,
        num_predict=1600,
        format=MCQ_SCHEMA,
    )
    finalize_chain = _FINALIZE_PROMPT | finalize_llm | StrOutputParser()
    final_mcqs = _invoke_json(
        finalize_chain,
        {
            "context": context,
            "question": question,
            "repaired_json": json.dumps(repaired, ensure_ascii=False),
            "validation_report": json.dumps(validation_report, ensure_ascii=False),
        },
        model=model,
        schema=MCQ_SCHEMA,
        context=context,
        question=question,
        stage="finalize",
    )

    # Final safety-net: cap explanation length for the UI
    if isinstance(final_mcqs, dict):
        for q in final_mcqs.get("questions", []):
            if isinstance(q, dict) and "explanation" in q:
                q["explanation"] = _cap_words(str(q.get("explanation", "")))

    return final_mcqs
