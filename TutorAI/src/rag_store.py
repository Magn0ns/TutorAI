"""src/rag_store.py

RAG ingestion + vector store (LangChain style).

Key ideas:
1) Load docs (PDF/text/code)
2) Split into chunks
3) Embed chunks
4) Put them in a vector store
5) Retrieve top-k chunks for a question

no external DB required.
"""

from __future__ import annotations

import json
import os
from typing import Iterable, List, Tuple

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFDirectoryLoader,
    TextLoader,
)


def load_documents_from_raw_index(
    course_dir: str,
    *,
    raw_dir: str = "data/raw",
    manifest_path: str = "data/index/manifest.json",
    course_id: str | None = None,
) -> List[Document]:
    """Load *extracted* docs from the NEW layout (data/raw + data/index).

    The indexing script (scripts/build_slides_index.py) produces:
      - data/index/manifest.json
      - one extracted json per PDF ("*.extracted.json")

    This loader reads the extracted json instead of parsing PDFs at runtime.
    That makes Streamlit startup faster and avoids PDF loader edge-cases.

    Args:
        course_dir: a folder inside raw_dir. If it's raw_dir itself, we load all.
        raw_dir: root folder containing the source PDFs.
        manifest_path: manifest produced by the indexing script.
        course_id: optional explicit course id (defaults to folder name).
    """

    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"Missing manifest: {manifest_path}. Run scripts/build_slides_index.py first."
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    files = manifest.get("files")
    if not isinstance(files, dict):
        return []

    raw_abs = os.path.abspath(raw_dir)
    course_abs = os.path.abspath(course_dir)

    # Compute a prefix relative to raw_dir so we can filter manifest entries.
    rel_prefix = os.path.relpath(course_abs, raw_abs).replace("\\", "/")
    if rel_prefix == ".":
        rel_prefix = ""
    if rel_prefix and not rel_prefix.endswith("/"):
        rel_prefix += "/"

    if course_id is None:
        course_id = os.path.basename(course_abs) if rel_prefix else "RAW"

    docs: List[Document] = []

    for raw_rel, meta in files.items():
        if rel_prefix and not raw_rel.startswith(rel_prefix):
            continue

        idx_path = meta.get("index_json")
        if not idx_path:
            continue

        # idx_path may be stored as relative (e.g., "data/index/foo.extracted.json").
        idx_path_str = str(idx_path)
        if not os.path.isabs(idx_path_str):
            idx_path_str = os.path.normpath(idx_path_str)

        if not os.path.exists(idx_path_str):
            continue

        try:
            with open(idx_path_str, "r", encoding="utf-8") as f:
                extracted = json.load(f)
        except Exception:
            continue

        if not isinstance(extracted, list):
            continue

        for item in extracted:
            if not isinstance(item, dict):
                continue
            content = (item.get("content") or "").strip()
            if not content:
                continue

            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "course_id": course_id,
                        "source": raw_rel,
                        "page": item.get("page"),
                        "index_json": idx_path_str,
                    },
                )
            )

    return docs

DEFAULT_EMBEDDINGS_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def _iter_existing(paths: Iterable[str]) -> List[str]:
    return [p for p in paths if os.path.exists(p)]


def load_documents_from_course_dir(course_dir: str) -> List[Document]:
    """Load PDF + text-like files from a course directory.

    Expected layout (flexible):
      data/courses/<COURSE_ID>/**/*.{pdf,txt,md,py,ipynb,json}

    Notes:
    - PyPDFDirectoryLoader handles PDFs.
    - For code/text files, we use DirectoryLoader + TextLoader.
    """
    if not os.path.isdir(course_dir):
        raise FileNotFoundError(f"Course directory not found: {course_dir}")

    docs: List[Document] = []

    # 1) PDFs
    try:
        pdf_docs = PyPDFDirectoryLoader(course_dir).load()
        docs.extend(pdf_docs)
    except Exception:
        # If there are no PDFs (or optional dep issues), just skip.
        pass

    # 2) Text-ish files (code, notes, configs)
    globs = [
        "**/*.txt",
        "**/*.md",
        "**/*.py",
        "**/*.ipynb",
        "**/*.json",
    ]
    for g in globs:
        try:
            loader = DirectoryLoader(
                course_dir,
                glob=g,
                loader_cls=TextLoader,
                loader_kwargs={"encoding": "utf-8"},
                show_progress=False,
                use_multithreading=True,
            )
            docs.extend(loader.load())
        except Exception:
            pass

    # Add course metadata to every doc
    course_id = os.path.basename(os.path.normpath(course_dir))
    for d in docs:
        d.metadata = dict(d.metadata or {})
        d.metadata["course_id"] = course_id

    return docs


def load_documents_from_slides_index(slides_index_path: str, course_id: str) -> List[Document]:
    """Backward-compatible loader for your current `slides_index.json` format."""
    with open(slides_index_path, "r", encoding="utf-8") as f:
        slides = json.load(f)

    docs: List[Document] = []
    for s in slides:
        slide_id = s.get("slide_id", "unknown_slide")
        content = (s.get("content") or "").strip()
        if not content:
            continue

        docs.append(
            Document(
                page_content=content,
                metadata={
                    "course_id": course_id,
                    "source": slides_index_path,
                    "slide_id": slide_id,
                },
            )
        )
    return docs


def build_vector_store(
    docs: List[Document],
    embeddings_model_name: str = DEFAULT_EMBEDDINGS_MODEL,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> InMemoryVectorStore:
    """Split docs, embed, and return an in-memory vector store."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name=embeddings_model_name)
    store = InMemoryVectorStore(embeddings)
    store.add_documents(chunks)
    return store


def retrieve_with_scores(
    store: InMemoryVectorStore,
    query: str,
    k: int = 4,
) -> List[Tuple[Document, float]]:
    """Return top-k (Document, score) pairs.

    InMemoryVectorStore uses cosine similarity; higher is "closer".
    """
    # LangChain's InMemoryVectorStore supports `similarity_search_with_score`.
    return store.similarity_search_with_score(query, k=k)
