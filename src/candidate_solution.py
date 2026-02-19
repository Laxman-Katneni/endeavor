#!/usr/bin/env python3
"""
Candidate Solution for QA Bot
RAG: sentence-transformers (local) for embeddings, FAISS for vector search,
OpenRouter GPT-4o-mini for answering.
Index is saved to disk on first run so subsequent runs are instant.
"""

import os
import pickle
import threading
import xml.etree.ElementTree as ET

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

_OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY")
_llm_client = OpenAI(
    api_key=_OPENROUTER_KEY,
    base_url="https://openrouter.ai/api/v1",
)

# Local embedding model — downloads once (~90 MB), then cached by transformers
_embedder = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------------------------------------------------------------------
# Global state (built once per process)
# ---------------------------------------------------------------------------
_faiss_index: faiss.Index | None = None
_articles: list[tuple[str, str]] = []   # (title, full_text) parallel to index rows
_built_for_path: str | None = None
_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Index paths — saved next to the XML so we only build once ever
# ---------------------------------------------------------------------------
def _index_paths(xml_path: str):
    base = xml_path + ".rag"
    return base + ".faiss", base + ".pkl"


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _parse_articles(file_path: str) -> list[tuple[str, str]]:
    """Stream-parse MediaWiki XML → list of (title, text)."""
    ns = "http://www.mediawiki.org/xml/export-0.11/"
    articles = []
    for _, elem in ET.iterparse(file_path, events=("end",)):
        if elem.tag == f"{{{ns}}}page":
            t = elem.find(f"{{{ns}}}title")
            x = elem.find(f".//{{{ns}}}text")
            if t is not None and x is not None:
                title = (t.text or "").strip()
                text  = (x.text or "").strip()
                if text:
                    articles.append((title, text))
            elem.clear()
    return articles


# ---------------------------------------------------------------------------
# Build (or load) the FAISS index
# ---------------------------------------------------------------------------
def _build_index(file_path: str):
    global _faiss_index, _articles, _built_for_path

    idx_path, pkl_path = _index_paths(file_path)

    # ---- Load from disk if already built ----
    if os.path.exists(idx_path) and os.path.exists(pkl_path):
        print("Loading FAISS index from disk …")
        _faiss_index = faiss.read_index(idx_path)
        with open(pkl_path, "rb") as f:
            _articles = pickle.load(f)
        _built_for_path = file_path
        print(f"  Loaded {len(_articles)} articles from cache.")
        return

    # ---- Build from scratch ----
    print("Building FAISS index (first run — will be saved to disk) …")
    _articles = _parse_articles(file_path)
    print(f"  Parsed {len(_articles)} articles")

    # Embed: title + first 300 words of each article
    snippets = [
        f"{title}: {' '.join(text.split()[:300])}"
        for title, text in _articles
    ]

    print(f"  Embedding {len(snippets)} articles with sentence-transformers …")
    embeddings = _embedder.encode(
        snippets,
        batch_size=256,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # inner-product = cosine sim (after normalize)
    index.add(embeddings)

    # Save to disk
    faiss.write_index(index, idx_path)
    with open(pkl_path, "wb") as f:
        pickle.dump(_articles, f)
    print(f"  Index saved to {idx_path}")

    _faiss_index = index
    _built_for_path = file_path
    print("FAISS index ready.")


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
def _retrieve(question: str, k: int = 5) -> list[str]:
    q_emb = _embedder.encode(
        [question], normalize_embeddings=True, convert_to_numpy=True
    ).astype("float32")
    _, idxs = _faiss_index.search(q_emb, k)
    results = []
    for i in idxs[0]:
        if 0 <= i < len(_articles):
            title, text = _articles[i]
            results.append(f"Title: {title}\n\n{text}")
    return results


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

def _ask_llm(question: str, contexts: list[str]) -> str:
    """Ask the LLM for a concise answer given retrieved contexts."""
    context = "\n\n---\n\n".join(contexts)
    response = _llm_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        temperature=0,
        max_tokens=50,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a fact extraction assistant. "
                    "Answer using ONLY the provided Wikipedia excerpts. "
                    "Reply with ONLY the specific answer: a name, number, year, or short phrase. "
                    "Never write full sentences. Never explain. "
                    "If the answer is not present, reply exactly: I don't know"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Question: {question}\n\n"
                    "Answer (one name/number/phrase only, no sentences):"
                ),
            },
        ],
    )
    return response.choices[0].message.content.strip()


def _extract_followup_query(question: str, contexts: list[str]) -> str | None:
    """
    For multi-hop questions, ask the LLM what intermediate entity we should
    look up next (e.g. 'What is the symbol of the Gravity Surfing Championship?').
    Returns a short search string, or None if not needed.
    """
    context = "\n\n---\n\n".join(contexts[:3])   # top 3 articles only
    response = _llm_client.chat.completions.create(
        model="openai/gpt-4o-mini",
        temperature=0,
        max_tokens=30,
        messages=[
            {
                "role": "system",
                "content": (
                    "You help with multi-hop question answering. "
                    "If the question requires knowing an intermediate fact first, "
                    "output ONLY a short search query (2-5 words) to find that fact. "
                    "If the question can be answered directly from context, output: NONE"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Question: {question}\n\n"
                    "What intermediate entity should we look up? (2-5 words or NONE):"
                ),
            },
        ],
    )
    result = response.choices[0].message.content.strip()
    return None if result.upper() == "NONE" or not result else result


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def answer(question: str, file_path: str) -> str:
    """
    Answer a question from the Wikipedia XML file using RAG.
    Uses two-hop retrieval for multi-hop questions.

    Args:
        question:  Natural language question.
        file_path: Path to the MediaWiki XML data file.

    Returns:
        Answer string, or "I don't know".
    """
    global _faiss_index, _built_for_path

    # Double-checked locking: index built once, reused by all threads
    if _faiss_index is None or _built_for_path != file_path:
        with _lock:
            if _faiss_index is None or _built_for_path != file_path:
                _build_index(file_path)

    # --- Hop 1: retrieve relevant articles for the question ---
    contexts = _retrieve(question, k=6)

    # --- Hop 2: if the question needs an intermediate lookup, do it ---
    followup = _extract_followup_query(question, contexts)
    if followup:
        extra = _retrieve(followup, k=4)
        # Merge without duplicates, hop-2 articles first (more targeted)
        seen = set()
        merged = []
        for c in extra + contexts:
            key = c[:100]
            if key not in seen:
                seen.add(key)
                merged.append(c)
        contexts = merged[:8]   # cap total context

    return _ask_llm(question, contexts)
