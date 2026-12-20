"""Structured answers with citations, and checking each quote against the stored text."""

import logging
import re
from typing import Any

import asyncpg
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

logger = logging.getLogger("agentic_rag.citations")


class Citation(BaseModel):
    """One contract fact's source: the chunk it came from and a verbatim quote."""

    document_name: str = Field(
        description="Exact contract document_name from a tool result."
    )
    chunk_id: int = Field(description="Chunk number shown in the tool result.")
    quote: str = Field(
        description="Short verbatim quote from that chunk; use … between parts."
    )


class _CitationList(BaseModel):
    citations: list[Citation] = Field(default_factory=list)


CITATION_MODEL = "gpt-4o-mini"


async def extract_citations(
    openai: AsyncOpenAI, question: str, answer: str, passages: str
) -> list[Citation]:
    """Finds, for each contract statement in the answer, the passage that supports it.

    One structured gpt-4o-mini call over the contract text the agent retrieved. Kept
    out of the agent itself: asked to return citations as part of its answer,
    gpt-4o-mini kept reading more chunks instead of answering. Any failure yields no
    citations rather than an error.
    """
    if not passages.strip() or not answer.strip():
        return []
    try:
        completion = await openai.chat.completions.parse(
            model=CITATION_MODEL,
            temperature=0,
            response_format=_CitationList,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You attach sources to an answer about contracts. For each "
                        "statement in the answer about a contract, find the passage "
                        "below that supports it. Return its document_name and chunk_id "
                        "exactly as shown in the passage heading, and a short quote "
                        "copied word for word from that passage (use … to skip text). "
                        "Skip statements no passage supports. Return no citations if "
                        "the answer is not about contracts."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n\nAnswer:\n{answer}\n\n"
                        f"Passages:\n\n{passages}"
                    ),
                },
            ],
        )
        parsed = completion.choices[0].message.parsed
        return parsed.citations if parsed else []
    except Exception as exc:  # noqa: BLE001 - citations are optional; never fail the answer
        logger.warning("Citation extraction failed: %s", exc)
        return []


def normalize_doc_name(name: str) -> str:
    """Lower-cases a document name and keeps only its words.

    "ACME_CORP_01_01_2020-EX-10-LICENSE AGREEMENT.txt" and the eval's short form
    "ACME CORP 01 01 2020 EX 10 LICENSE AGREEMENT" both become
    "acme corp 01 01 2020 ex 10 license agreement".
    """
    stem = re.sub(r"\.(txt|pdf)$", "", name.strip(), flags=re.IGNORECASE)
    return " ".join(re.findall(r"[a-z0-9]+", stem.lower()))


_STRAIGHT_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
# Characters a model adds around or at the end of a quote that the source may not have.
_EDGE_CHARS = " \"'.,;:"


def _normalize_text(text: str) -> str:
    return " ".join(text.translate(_STRAIGHT_QUOTES).casefold().split())


# A quote must carry enough words to be evidence on its own; the first part anchors it.
MIN_QUOTE_WORDS = 4
MIN_FIRST_PART_WORDS = 3


def quote_in_text(quote: str, text: str) -> bool:
    """True if the quote appears in the text, ignoring case, quote style and line breaks.

    A quote shortened with "..." or "…" passes only if its parts appear in that order,
    each as whole words. Quotes under MIN_QUOTE_WORDS words, or whose first part has
    under MIN_FIRST_PART_WORDS, are too slight to prove anything and never pass.
    """
    haystack = _normalize_text(text)
    segments = [
        _normalize_text(part).strip(_EDGE_CHARS)
        for part in re.split(r"\.\.\.|…", quote)
    ]
    segments = [s for s in segments if s]
    if not segments:
        return False
    if len(segments[0].split()) < MIN_FIRST_PART_WORDS:
        return False
    if sum(len(s.split()) for s in segments) < MIN_QUOTE_WORDS:
        return False
    position = 0
    for segment in segments:
        match = re.compile(rf"(?<!\w){re.escape(segment)}(?!\w)").search(
            haystack, position
        )
        if match is None:
            return False
        position = match.end()
    return True


async def verify_citations(
    pool: asyncpg.Pool, citations: list[Citation]
) -> list[dict[str, Any]]:
    """Checks each citation's quote against the contract it names.

    The contract is found by exact name, or else by a name that normalises to the same
    words (e.g. the short form used in questions). The quote must appear verbatim in
    that contract: in the cited chunk, or else in another chunk of it, in which case
    `chunk_id` is corrected (models reading several chunks at once often cite a
    neighbour). A quote not found in the contract is unverified.
    """
    results: list[dict[str, Any]] = []
    all_names: list[str] | None = None
    chunks_by_doc: dict[str, list[asyncpg.Record]] = {}
    for citation in citations:
        name = citation.document_name
        if name not in chunks_by_doc:
            rows = await pool.fetch(
                "SELECT chunk_id, text FROM contracts WHERE document_name = $1 ORDER BY chunk_id",
                name,
            )
            if not rows:
                if all_names is None:
                    all_names = [
                        r["document_name"]
                        for r in await pool.fetch(
                            "SELECT DISTINCT document_name FROM contracts"
                        )
                    ]
                wanted = normalize_doc_name(name)
                match = next(
                    (n for n in all_names if normalize_doc_name(n) == wanted), None
                )
                if match is not None:
                    rows = await pool.fetch(
                        "SELECT chunk_id, text FROM contracts WHERE document_name = $1 "
                        "ORDER BY chunk_id",
                        match,
                    )
            chunks_by_doc[name] = list(rows)

        chunks = chunks_by_doc[name]
        # The cited chunk first, then the rest of the contract in order.
        ordered = sorted(chunks, key=lambda r: r["chunk_id"] != citation.chunk_id)
        found = next(
            (r for r in ordered if quote_in_text(citation.quote, r["text"])), None
        )
        result = citation.model_dump() | {"verified": found is not None}
        if found is not None:
            result["chunk_id"] = found["chunk_id"]
        results.append(result)
    return results


def format_citation(citation: dict[str, Any]) -> str:
    """One Markdown line for the chat page; quotes that failed the check are flagged."""
    mark = "✅" if citation.get("verified") else "⚠️ unverified ·"
    return (
        f"{mark} **{citation['document_name']}**, chunk {citation['chunk_id']}"
        f" — “{citation['quote']}”"
    )
