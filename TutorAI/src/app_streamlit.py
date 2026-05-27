import os

import streamlit as st

from catalog import discover_courses
from rag_store import (
    build_vector_store,
    load_documents_from_course_dir,
    load_documents_from_raw_index,
    load_documents_from_slides_index,
    retrieve_with_scores,
)
from planner import decompose_question
from qa import answer_question
from mcq import generate_mcqs


# -----------------------------------------------------------------------------
# Streamlit UI
# -----------------------------------------------------------------------------

st.set_page_config(page_title="TutorAI (RAG)", page_icon="📘", layout="wide")
st.title("📘 TutorAI — Tutor Universitario")


# -----------------------------------------------------------------------------
# Dataset discovery (data/raw)
# -----------------------------------------------------------------------------

RAW_DIR = os.path.join("data", "raw")

# Dataset discovery: in this project we assume a single corpus under data/raw.
if not os.path.isdir(RAW_DIR):
    st.error("Nessun dataset trovato. Crea `data/raw/` e inserisci i PDF, poi riprova.")
    st.stop()

# Show only user-facing materials (PDFs) — hide index/json internals.
pdf_files = []
for dirpath, _, filenames in os.walk(RAW_DIR):
    for fn in filenames:
        if fn.lower().endswith(".pdf"):
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, RAW_DIR).replace("\\", "/")
            pdf_files.append(rel)
pdf_files = sorted(set(pdf_files), key=str.lower)

with st.expander("📦 Materiali disponibili", expanded=True):
    if not pdf_files:
        st.info("Nessun PDF trovato in `data/raw/`.")
    else:
        for p in pdf_files:
            st.write(f"- {p}")

# -----------------------------------------------------------------------------
# Build / cache the vector store (heavy step) — done once per course
# -----------------------------------------------------------------------------

@st.cache_resource(show_spinner=True)
def _get_vector_store(course_id: str, course_path: str):
    """Build the in-memory vector store for a course (cached by Streamlit)."""

    # NEW layout: data/raw + data/index/manifest.json
    raw_root = os.path.abspath(os.path.join("data", "raw"))
    manifest_path = os.path.join("data", "index", "manifest.json")
    course_abs = os.path.abspath(course_path)

    if os.path.exists(manifest_path) and os.path.commonpath([course_abs, raw_root]) == raw_root:
        docs = load_documents_from_raw_index(course_path, course_id=course_id)

    # LEGACY fallback: old slides_index.json
    elif os.path.exists(os.path.join("data", "slides_index.json")):
        docs = load_documents_from_slides_index("data/slides_index.json", course_id=course_id)

    # SCALED layout: data/courses/<COURSE_ID>/...
    else:
        docs = load_documents_from_course_dir(course_path)

    return build_vector_store(docs)


store = _get_vector_store(course_id="RAW", course_path=RAW_DIR)


# -----------------------------------------------------------------------------
# Session state init (to avoid losing results on rerun)
# -----------------------------------------------------------------------------

if "last_result" not in st.session_state:
    st.session_state["last_result"] = {
        "question": None,
        "top_k": None,
        "show_decomp": False,
        "steps": None,
        "docs_and_scores": [],
        "answer": None,
        "gen_mcq": False,
        "mcqs": {"questions": []},
    }


def _clear_mcq_state_keys():
    """Clear per-question UI state (choice/checked) when a new query is submitted."""
    for k in list(st.session_state.keys()):
        if k.startswith("mcq_"):
            del st.session_state[k]


# -----------------------------------------------------------------------------
# Question input + options
# -----------------------------------------------------------------------------

col1, col2 = st.columns([2, 1])

with col1:
    question = st.text_input("Inserisci una domanda (in italiano o inglese)")

with col2:
    top_k = st.slider("Top-k contesti", min_value=2, max_value=10, value=4, step=1)
    show_decomp = st.checkbox("Mostra decomposizione", value=False)
    gen_mcq = st.checkbox("Genera domande", value=False)

submit = st.button("Invia")


# -----------------------------------------------------------------------------
# Compute on submit (store results in session_state so 'Verifica' won't reset)
# -----------------------------------------------------------------------------

if submit and question:
    _clear_mcq_state_keys()

    steps = None
    if show_decomp:
        with st.spinner("🧠 Decomposizione domanda..."):
            steps = decompose_question(question, model="llama3.2")

    with st.spinner("📚 Retrieval (RAG)..."):
        docs_and_scores = retrieve_with_scores(store, question, k=top_k)

    with st.spinner("🤖 Generazione risposta..."):
        answer = answer_question(question, docs_and_scores, steps=steps, model="llama3.2")

    mcqs = {"questions": []}
    if gen_mcq:
        with st.spinner("📝 Generazione domande a risposta multipla..."):
            try:
                mcqs = generate_mcqs(question, docs_and_scores, model="llama3.2")
            except Exception as e:
                st.error(f"Errore nella generazione delle domande: {e}")
                mcqs = {"questions": []}

    st.session_state["last_result"] = {
        "question": question,
        "top_k": top_k,
        "show_decomp": show_decomp,
        "steps": steps,
        "docs_and_scores": docs_and_scores,
        "answer": answer,
        "gen_mcq": gen_mcq,
        "mcqs": mcqs,
    }


# -----------------------------------------------------------------------------
# Render last results (persists across reruns)
# -----------------------------------------------------------------------------

res = st.session_state.get("last_result", {})
last_q = res.get("question")

if last_q:
    if res.get("show_decomp") and res.get("steps") is not None:
        st.subheader("🧠 Decomposition")
        st.write(res.get("steps"))

    st.subheader("📄 Contesti trovati")
    docs_and_scores = res.get("docs_and_scores", []) or []
    if not docs_and_scores:
        st.info("Nessun contesto trovato per la domanda corrente.")
    else:
        for doc, score in docs_and_scores:
            meta = doc.metadata or {}
            src = meta.get("source", meta.get("file_path", "unknown_source"))
            slide_id = meta.get("slide_id")
            page = meta.get("page")
            label = f"{src}"
            if slide_id:
                label += f" | {slide_id}"
            if page is not None:
                label += f" | page={page}"
            st.write(f"- **{label}** (score={score:.3f})")

    st.subheader("✅ Risposta")
    st.write(res.get("answer"))

    if res.get("gen_mcq"):
        mcqs = res.get("mcqs") or {"questions": []}
        qs = mcqs.get("questions", []) if isinstance(mcqs, dict) else []
        if not qs:
            st.info("Nessuna domanda generata (contesto insufficiente).")
        else:
            st.subheader("🧪 Quiz (MCQ)")
            for i, q in enumerate(qs, start=1):
                stem = q.get("stem", "(manca testo)")
                with st.expander(f"Domanda {i}: {stem}", expanded=False):
                    options = q.get("options", []) or []
                    try:
                        answer_index = int(q.get("answer_index", 0) or 0)
                    except Exception:
                        answer_index = 0

                    # Show options (A/B/C/D)
                    for j, opt in enumerate(options[:4]):
                        letter = "ABCD"[j]
                        st.write(f"**{letter}.** {opt}")

                    key_base = f"mcq_{i}"

                    # Choice dropdown
                    choice_letter = st.selectbox(
                        "Scegli una risposta",
                        ["A", "B", "C", "D"],
                        key=f"{key_base}_choice",
                    )

                    # Verify button
                    if st.button("Verifica", key=f"{key_base}_check"):
                        st.session_state[f"{key_base}_checked"] = True

                    checked = st.session_state.get(f"{key_base}_checked", False)
                    if checked:
                        chosen_index = "ABCD".find(choice_letter)

                        is_correct = (chosen_index == answer_index)

                        if is_correct:
                            st.success("Corretto ✅")
                            expl = q.get("explanation", "")
                            if expl:
                                st.write(f"💡 Spiegazione: {expl}")
                        else:
                            st.warning("Non è corretto ❌")
                            correct_letter = "ABCD"[answer_index] if 0 <= answer_index < 4 else "?"
                            st.info(f"Risposta corretta: **{correct_letter}**")
                            expl = q.get("explanation", "")
                            if expl:
                                st.write(f"💡 Spiegazione: {expl}")
