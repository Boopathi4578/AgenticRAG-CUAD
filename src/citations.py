"""Structured answers with citations, and checking each quote against the stored text."""

import re
from typing import Any

import asyncpg
from pydantic import BaseModel, Field


class Citation(BaseModel):
    """One contract fact's source: the chunk it came from and a verbatim quote."""

    document_name: str = Field(
        description="Exact contract document_name from a tool result."
    )
    chunk_id: int = Field(description="Chunk number shown in the tool result.")
    quote: str = Field(
        description="Short verbatim quote from that chunk; use … between parts."
    )


class Answer(BaseModel):
    """The agent's final reply."""

    answer: str = Field(description="The answer for the user, in Markdown.")
    citations: list[Citation] = Field(
        default_factory=list,
        description="One citation for every contract fact in the answer. Empty for products.",
    )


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


def quote_in_text(quote: str, text: str) -> bool:
    """True if the quote appears in the text, ignoring case, quote style and line breaks.

    A quote shortened with "..." or "…" passes only if every part appears.
    """
    haystack = _normalize_text(text)
    segments = [
        _normalize_text(part).strip(_EDGE_CHARS)
        for part in re.split(r"\.\.\.|…", quote)
    ]
    segments = [s for s in segments if s]
    return bool(segments) and all(s in haystack for s in segments)


async def verify_citations(
    pool: asyncpg.Pool, citations: list[Citation]
) -> list[dict[str, Any]]:
    """Checks each citation's quote against the chunk it names.

    The contract is found by exact name, or else by a name that normalises to the same
    words (e.g. the short form used in questions). A missing chunk is unverified.
    """
    results: list[dict[str, Any]] = []
    all_names: list[str] | None = None
    for citation in citations:
        text = await pool.fetchval(
            "SELECT text FROM contracts WHERE document_name = $1 AND chunk_id = $2",
            citation.document_name,
            citation.chunk_id,
        )
        if text is None:
            if all_names is None:
                all_names = [
                    r["document_name"]
                    for r in await pool.fetch(
                        "SELECT DISTINCT document_name FROM contracts"
                    )
                ]
            wanted = normalize_doc_name(citation.document_name)
            match = next(
                (n for n in all_names if normalize_doc_name(n) == wanted), None
            )
            if match is not None:
                text = await pool.fetchval(
                    "SELECT text FROM contracts WHERE document_name = $1 AND chunk_id = $2",
                    match,
                    citation.chunk_id,
                )
        verified = text is not None and quote_in_text(citation.quote, text)
        results.append(citation.model_dump() | {"verified": verified})
    return results


def format_citation(citation: dict[str, Any]) -> str:
    """One Markdown line for the chat page; quotes that failed the check are flagged."""
    mark = "✅" if citation.get("verified") else "⚠️ unverified ·"
    return (
        f"{mark} **{citation['document_name']}**, chunk {citation['chunk_id']}"
        f" — “{citation['quote']}”"
    )
