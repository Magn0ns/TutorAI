"""src/planner.py

Optional question decomposition ("planner")
------------------------------------------
"""

from __future__ import annotations

from typing import List

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from ollama_llm import make_chat_llm


_DECOMP_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Sei un tutor universitario che aiuta lo studente a ragionare in modo ordinato.",
        ),
        (
            "user",
            "DOMANDA:\n{question}\n\n"
            "Scomponi la domanda in 3-6 sotto-task logici e ordinati.\n"
            "Regole:\n"
            "- Restituisci SOLO la lista numerata (niente testo extra).\n"
            "- Ogni punto deve essere corto e specifico.\n",
        ),
    ]
)


def decompose_question(question: str, model: str = "llama3.2") -> List[str]:
    llm = make_chat_llm(model=model, temperature=0.0, num_predict=256)
    chain = _DECOMP_PROMPT | llm | StrOutputParser()
    raw = chain.invoke({"question": question})

    steps: List[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        # tolerate formats like "1) ..." or "1. ..." or "- ..."
        line = line.lstrip("-").strip()
        # remove leading "1." / "1)"
        if len(line) >= 2 and line[0].isdigit():
            line = line[1:].lstrip(".)").strip()
        steps.append(line)

    # basic cleanup: remove empty, keep max 8
    steps = [s for s in steps if s]
    return steps[:8]
