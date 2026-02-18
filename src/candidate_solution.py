#!/usr/bin/env python3
"""
Candidate Solution for QA Bot

Approach: Grep + LLM (Solution 1)
──────────────────────────────────
1. Extract key entity names from the question using a fast LLM.
2. Run `grep` (via subprocess) on the 1 GB XML file to find matching line numbers.
3. Stream through the file once, collecting the full <page>…</page> blocks that
   contain those line numbers.
4. Strip wikitext markup from the extracted articles.
5. Ask a strong LLM to answer the question from the cleaned article text.
6. If the answer is still unknown, perform one multi-hop step: let the LLM identify
   intermediate entity names, grep for them, and ask again with expanded context.
"""

import os
import re
import json
import subprocess
from typing import List


from openai import OpenAI
from dotenv import load_dotenv

# ── API client ────────────────────────────────────────────────────────────────

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# OpenRouter exposes an OpenAI-compatible API; swap base_url to use it.
_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)

FAST_MODEL  = "openai/gpt-4.1-mini"   # keyword extraction  – cheap & fast
SMART_MODEL = "openai/gpt-4.1"        # final answer        – highest accuracy

# ── Step 1: keyword extraction ────────────────────────────────────────────────

def _extract_keywords(question: str) -> List[str]:
    """
    Use a fast LLM to pull every named entity out of the question.

    For multi-hop questions we want ALL relevant entity names up front so a
    single grep pass can retrieve all the necessary articles.  E.g. for
    "What year did the Great Library Merger that inspired the library decorated
    with Gravitational Orchids occur?" the model returns:
        ["Great Library Merger", "Gravitational Orchid", "Levitating Library"]
    """
    response = _client.chat.completions.create(
        model=FAST_MODEL,
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": (
                    "Extract ALL named entities (people, places, organizations, "
                    "objects, events) from this question that would appear verbatim "
                    "in Wikipedia article text about a fictional world.\n"
                    "Return ONLY a JSON array of strings (3–6 terms). No explanation.\n\n"
                    f"Question: {question}"
                ),
            }
        ],
    )
    raw = response.choices[0].message.content.strip()
    # Strip markdown code fences the model sometimes adds
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
    return json.loads(raw)


# ── Step 2: grep for line numbers ─────────────────────────────────────────────

def _grep_line_numbers(term: str, file_path: str) -> List[int]:
    """
    Run `grep -F -i -n -m 100` to get the line numbers where `term` appears.
    -F  fixed string (no regex – safe for special chars, also faster)
    -i  case-insensitive
    -n  print line numbers
    -m 100  stop after 100 matches (fictional terms appear rarely; this is a
            safety cap that keeps the command fast)
    """
    result = subprocess.run(
        ["grep", "-F", "-i", "-n", "-m", "100", term, file_path],
        capture_output=True,
        text=True,
    )
    line_nums: List[int] = []
    for line in result.stdout.splitlines():
        colon = line.find(":")
        if colon > 0:
            try:
                line_nums.append(int(line[:colon]))
            except ValueError:
                pass
    return line_nums


# ── Step 3: extract full <page> blocks ────────────────────────────────────────

def _extract_pages_at_lines(
    target_lines: List[int], file_path: str, max_pages: int = 5
) -> List[str]:
    """
    Stream through the XML file and return the full <page>…</page> text for
    every page that contains at least one of the target line numbers.

    Optimisation: once we have collected `max_pages` pages, or we have read
    past the furthest target line (plus a small buffer for the closing tag),
    we stop reading – avoiding a full 1 GB scan when matches cluster early.
    """
    if not target_lines:
        return []

    target_set = set(target_lines)
    max_target_line = max(target_set)

    pages: List[str] = []
    current_lines: List[str] = []
    in_page = False
    found_in_current = False
    current_line_num = 0

    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            current_line_num += 1

            # Stop once we are well past all matched lines and not mid-page
            if current_line_num > max_target_line + 1000 and not in_page:
                break

            if "<page" in line and "</page>" not in line:
                in_page = True
                current_lines = [line]
                found_in_current = current_line_num in target_set

            elif "</page>" in line and in_page:
                current_lines.append(line)
                if found_in_current:
                    pages.append("".join(current_lines))
                    if len(pages) >= max_pages:
                        break
                in_page = False
                current_lines = []
                found_in_current = False

            elif in_page:
                current_lines.append(line)
                if current_line_num in target_set:
                    found_in_current = True

    return pages


# ── Step 4: wikitext cleanup ──────────────────────────────────────────────────

def _clean_wikitext(xml_text: str) -> str:
    """
    Extract the article title and body from the raw XML page block, then strip
    wikitext markup so the LLM receives plain, readable prose.
    """
    title_match = re.search(r"<title>(.*?)</title>", xml_text, re.DOTALL)
    title = title_match.group(1).strip() if title_match else ""

    text_match = re.search(r"<text[^>]*>(.*?)</text>", xml_text, re.DOTALL)
    if not text_match:
        return title

    text = text_match.group(1)

    # Unescape HTML entities
    text = (
        text.replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&")
            .replace("&quot;", '"')
    )

    # Remove <ref> citations and their content
    text = re.sub(r"<ref[^>]*/?>.*?</ref>", "", text, flags=re.DOTALL)
    text = re.sub(r"<ref[^>]*/>", "", text)

    # Remove remaining XML/HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Remove {{ }} templates (multiple passes to handle nesting)
    for _ in range(6):
        prev = text
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)
        if text == prev:
            break

    # Convert wikilinks: [[Target|Display]] → Display, [[Target]] → Target
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)

    # Strip external links
    text = re.sub(r"\[https?://\S+\s+([^\]]*)\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\]", "", text)

    # Remove bold/italic markers
    text = re.sub(r"'{2,3}", "", text)

    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    return f"=== {title} ===\n{text}" if title else text


# ── Step 5: LLM answer call ───────────────────────────────────────────────────

def _ask_llm(question: str, context: str) -> str:
    """Send the cleaned articles + question to the strong model for a final answer."""
    response = _client.chat.completions.create(
        model=SMART_MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You answer questions about a fictional world using only the "
                    "provided Wikipedia article excerpts. "
                    "Reply with a short answer (a word, name, number, or brief phrase) "
                    "and nothing else. "
                    "If the answer is not present in the articles, reply exactly: "
                    "I don't know"
                ),
            },
            {
                "role": "user",
                "content": f"Articles:\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    return response.choices[0].message.content.strip()


# ── Multi-hop helper ──────────────────────────────────────────────────────────

def _extract_hop_terms(question: str, context: str) -> List[str]:
    """
    When the first pass didn't yield an answer, ask the LLM which additional
    entity names to look up (the "intermediate hop").

    For example: if the question asks about the temperature of the city where
    an academy is located, and the academy article says the city is "Crysthaven
    Islands", the hop term is "Crysthaven Islands".
    """
    response = _client.chat.completions.create(
        model=FAST_MODEL,
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": (
                    "The question below could not be answered from the available "
                    "article excerpts. Identify 1–3 entity names (places, people, "
                    "organizations, or objects) that are MENTIONED in the context "
                    "and whose own Wikipedia articles would contain the missing "
                    "information.\n"
                    "Return ONLY a JSON array of strings.\n\n"
                    f"Question: {question}\n\n"
                    f"Context (first 3000 chars):\n{context[:3000]}"
                ),
            }
        ],
    )
    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
    try:
        return json.loads(raw)
    except Exception:
        return []


# ── Public entry point ────────────────────────────────────────────────────────

def answer(question: str, file_path: str) -> str:
    """
    Given a question and a path to a large Wikipedia XML file,
    find and return the answer.

    Args:
        question: A natural language question to answer.
        file_path: Path to the Wikipedia XML data file.

    Returns:
        A short string answer extracted from the data.
    """

    # ── 1. Extract every named entity from the question ──────────────────────
    keywords = _extract_keywords(question)

    # ── 2. Grep for matching line numbers across all keywords ─────────────────
    all_line_numbers: List[int] = []
    for kw in keywords:
        all_line_numbers.extend(_grep_line_numbers(kw, file_path))

    # ── 3. Extract the enclosing <page> blocks ────────────────────────────────
    pages = _extract_pages_at_lines(
        sorted(set(all_line_numbers)), file_path, max_pages=5
    )

    # ── 4. Clean wikitext and ask the LLM ────────────────────────────────────
    context = "\n\n".join(_clean_wikitext(p) for p in pages)

    if not context.strip():
        return "I don't know"
    
    result = _ask_llm(question, context)

    # ── 5. Multi-hop fallback ─────────────────────────────────────────────────
    # If the first pass returned nothing, identify intermediate entities from
    # what we already have and do one more grep + LLM round.
    if result.lower().strip() == "i don't know":
        hop_terms = _extract_hop_terms(question, context)
        if hop_terms:
            hop_line_numbers: List[int] = []
            for term in hop_terms:
                hop_line_numbers.extend(_grep_line_numbers(term, file_path))

            hop_pages = _extract_pages_at_lines(
                sorted(set(hop_line_numbers)), file_path, max_pages=5
            )
            # Merge, avoiding duplicates
            all_pages = pages + [p for p in hop_pages if p not in set(pages)]
            context = "\n\n".join(_clean_wikitext(p) for p in all_pages)
            result = _ask_llm(question, context)

    return result
