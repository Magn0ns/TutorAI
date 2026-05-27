# TutorAI

A local, privacy-preserving **neurosymbolic study assistant** that answers questions and generates multiple-choice quizzes strictly grounded in your course materials.

TutorAI combines **Retrieval-Augmented Generation (RAG)** with a **multi-pass symbolic validation pipeline** that constrains the language model's output to be verifiable against the source documents. It runs entirely on the user's machine via [Ollama](https://ollama.com/) — no API keys, no data ever leaves the device.

---

## Table of contents

- [Motivation](#motivation)
- [Key features](#key-features)
- [Neurosymbolic architecture](#neurosymbolic-architecture)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [How it works](#how-it-works)
- [Limitations and future work](#limitations-and-future-work)
- [License](#license)

---

## Motivation

University students accumulate large volumes of heterogeneous study material (lecture slides, notes, code, papers) and often struggle to quickly locate the passages relevant to a specific question or to self-assess their understanding. TutorAI addresses this by:

1. Indexing the user's local corpus once, offline.
2. Answering questions in natural language, with answers strictly grounded in the retrieved passages.
3. Generating self-assessment multiple-choice questions (MCQs) whose correctness is **symbolically verified** against the same retrieved context.

The system is designed to be a teaching artifact as much as a useful tool: every component is small, transparent, and modular.

---

## Key features

- **Local-first**: all inference runs via Ollama; the corpus never leaves the machine.
- **Grounded answers**: responses are constrained to the retrieved context; the model is instructed to refuse rather than hallucinate.
- **Optional question decomposition**: a lightweight symbolic-style planner breaks complex questions into ordered sub-tasks for transparent reasoning.
- **Verified MCQ generation**: a four-stage pipeline (*Draft → Repair → Validate → Finalize*) that uses option-level grounding verdicts (`SUPPORTED` / `NOT_SUPPORTED` / `CONTRADICTED`) to enforce that exactly one option per question is supported by the source material.
- **Schema-constrained outputs**: structured JSON generation backed by JSON-Schema validation, with a deterministic JSON-repair fallback.
- **Incremental indexing**: SHA-256 manifest avoids re-parsing unchanged PDFs.
- **Multilingual retrieval**: uses a multilingual sentence-transformers embedding model.

---

## Neurosymbolic architecture

TutorAI is *neurosymbolic* in the sense that it composes neural components (LLMs and embeddings) with symbolic components (schemas, verdict labels, and rule-based validation) so that the symbolic layer constrains and verifies the neural output.

```
                ┌─────────────────────────────────────────────────────────┐
                │                       USER QUERY                        │
                └────────────────────────┬────────────────────────────────┘
                                         │
                       ┌─────────────────┴─────────────────┐
                       ▼                                   ▼
        ┌──────────────────────────┐         ┌──────────────────────────┐
        │ Planner (optional)       │         │ Retriever (RAG)          │
        │ Neural decomposition →   │         │ Embeddings + top-k       │
        │ ordered symbolic steps   │         │ cosine similarity        │
        └──────────────┬───────────┘         └──────────────┬───────────┘
                       │                                    │
                       └─────────────────┬──────────────────┘
                                         ▼
                       ┌──────────────────────────────────┐
                       │       Grounded Answer (QA)       │
                       │  context-constrained generation  │
                       └──────────────────────────────────┘

                                         │
                                         ▼  (optional, on demand)
              ┌──────────────────────────────────────────────────────┐
              │             MCQ multi-pass pipeline                  │
              │                                                      │
              │  Draft  ─►  Repair  ─►  Validate  ─►  Finalize       │
              │   (LLM)     (LLM)        (LLM +         (LLM,        │
              │                       symbolic verdicts) enforces    │
              │                                          exactly-one)│
              │                                                      │
              │  All stages emit JSON conforming to a fixed schema.  │
              │  A deterministic JSON-repair stage is used as a      │
              │  fallback when parsing fails.                        │
              └──────────────────────────────────────────────────────┘
```

The symbolic layer never *generates* content directly — it **rejects or rewrites** content produced by the neural layer that fails to satisfy explicit, machine-checkable constraints (schema conformance, single-supported-option, evidence presence).

---

## Project structure

```
TutorAI/
├── data/
│   ├── raw/                       # Source PDFs (user-provided)
│   └── index/
│       ├── manifest.json          # SHA-256 manifest of indexed files
│       └── *.extracted.json       # Per-PDF extracted text (by page)
├── scripts/
│   └── build_slides_index.py      # Offline indexing entry-point
├── src/
│   ├── app_streamlit.py           # Streamlit UI
│   ├── catalog.py                 # Course / material discovery
│   ├── rag_store.py               # Document loading, chunking, vector store
│   ├── ollama_llm.py              # Centralized Ollama client factory
│   ├── planner.py                 # Optional question decomposition
│   ├── qa.py                      # Grounded answer generation
│   ├── mcq.py                     # Multi-pass MCQ pipeline
│   └── llm_chains.py              # Legacy combined chains (kept for reference)
├── requirements.txt
└── README.md
```

---

## Requirements

- **Python** 3.10+ (3.11 or 3.12 recommended)
- **Ollama** installed and running locally — see [ollama.com](https://ollama.com/)
- A pulled Ollama model (default: `llama3.2`)
- ~2 GB free disk space for the embedding model on first run

Python dependencies are pinned in `requirements.txt`:

```
streamlit, langchain-core, langchain-community, langchain-text-splitters,
langchain-ollama, langchain-huggingface, sentence-transformers, pypdf
```

---

## Installation

Clone the repository and create an isolated environment:

```bash
git clone https://github.com/<your-username>/TutorAI.git
cd TutorAI

# Linux / macOS / WSL
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the Python dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Make sure Ollama is available and the default model is pulled:

```bash
ollama --version
ollama pull llama3.2
```

---

## Usage

### 1. Add your study material

Place any PDFs you want to query under:

```
data/raw/
```

Subfolders are allowed and will be displayed as material groups in the UI.

### 2. Build the offline index

This step extracts the text from each PDF and produces one JSON file per document plus a manifest. It is incremental: unchanged files are skipped on subsequent runs.

```bash
python scripts/build_slides_index.py
```

### 3. Start Ollama

In a dedicated terminal (or via the tray icon on Windows / macOS):

```bash
ollama serve
```

### 4. Launch the application

From the project root, with the virtual environment active:

```bash
python -m streamlit run src/app_streamlit.py
```

Open the URL printed in the terminal (typically `http://localhost:8501`).

### Interacting with the UI

- **Top-k contexts**: number of retrieved passages used as grounding (2–10).
- **Show decomposition**: enables the planner; sub-tasks are displayed alongside the answer.
- **Generate questions**: runs the MCQ pipeline and renders an interactive quiz with hidden answers until verification.

---

## Configuration

The most relevant defaults can be changed directly in the source:

| Parameter                | Location              | Default                                                            |
|--------------------------|-----------------------|--------------------------------------------------------------------|
| LLM model                | `src/*.py` (`model=`) | `llama3.2`                                                         |
| Embedding model          | `src/rag_store.py`    | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`      |
| Chunk size / overlap     | `src/rag_store.py`    | `1000` / `200`                                                     |
| Answer temperature       | `src/qa.py`           | `0.1`                                                              |
| MCQ generation temp.     | `src/mcq.py`          | `0.2` (draft), `0.0` (repair / validate / finalize)                |
| Max explanation length   | `src/mcq.py`          | `40` words                                                         |

To use a different LLM (e.g. `mistral`, `qwen2.5`, `phi3`), pull it via `ollama pull <name>` and pass `model="<name>"` to the relevant functions.

---

## How it works

### Offline indexing

`scripts/build_slides_index.py` walks `data/raw/`, computes a SHA-256 hash for each PDF, and produces a per-document `*.extracted.json` containing one record per non-empty page. The hash is stored in `data/index/manifest.json` so that subsequent runs only reprocess files whose content has changed. This eliminates PDF parsing from the runtime hot path.

### Retrieval

At application startup, `rag_store.build_vector_store` chunks the extracted text using a `RecursiveCharacterTextSplitter`, embeds the chunks with a multilingual MiniLM model, and stores them in LangChain's `InMemoryVectorStore`. For each user query, the top-k chunks are retrieved by cosine similarity. The store is cached by Streamlit's `@st.cache_resource` so the heavy startup cost is paid only once per session.

### Grounded answering

`qa.answer_question` formats the retrieved chunks (with source / page / score labels) and feeds them into a tutor-style prompt that instructs the model to answer **only** from the context, refusing otherwise. Temperature is kept low (`0.1`) to discourage drift from the provided material.

### Multi-pass MCQ pipeline

The MCQ stage in `src/mcq.py` is the core neurosymbolic component:

1. **Draft** — generates 3–5 candidate MCQs constrained by a strict JSON schema (`MCQ_SCHEMA`). Slightly creative (`T=0.2`).
2. **Repair** — deterministically rewrites the draft to enforce coherence: exactly four options, exactly one correct, distractors plausible but not supported.
3. **Validate** — for each question, an option-level prompt produces verdicts (`SUPPORTED`, `NOT_SUPPORTED`, `CONTRADICTED`) plus short evidence excerpts, conforming to `VALIDATION_SCHEMA`.
4. **Finalize** — rewrites any item with zero or multiple supported options, guaranteeing the *exactly-one-correct* invariant before emission.

A safety net (`_invoke_json`) catches malformed JSON from any stage and routes it through a dedicated JSON-repair LLM call constrained by the target schema.

### Session state

Streamlit's `session_state` is used to persist the last computed answer, retrieved contexts, and per-question MCQ UI state, so that interacting with one quiz item does not trigger a full recomputation.

---

## Limitations and future work

- **No persistent vector store**: the index is rebuilt in memory on every restart. Migrating to a persistent store (FAISS, Chroma, LanceDB) would speed up cold starts and enable larger corpora.
- **Single-process retrieval**: the in-memory store does not scale to very large datasets. Approximate-nearest-neighbour back-ends would lift this constraint.
- **No automated evaluation harness**: there is currently no scripted benchmark for faithfulness, retrieval precision, or MCQ correctness. Adding a small held-out test set with `ragas`-style metrics is a natural next step.
- **Hard-coded model name**: model selection is not yet exposed in the UI.
- **PDF-only ingestion**: code, markdown, and notebook loaders exist in `rag_store.py` but are not yet wired through the indexing script.

---

## License

This project is released for educational purposes as part of a Neurosymbolic AI graduate course assignment. Choose a license (e.g. MIT, Apache-2.0) before publishing — see [choosealicense.com](https://choosealicense.com/) for guidance.

---

## Acknowledgements

Built on top of [LangChain](https://www.langchain.com/), [Ollama](https://ollama.com/), [sentence-transformers](https://www.sbert.net/), and [Streamlit](https://streamlit.io/).
