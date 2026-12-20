import asyncio
import os

import pytest

from src.citations import Citation, format_citation, quote_in_text, verify_citations
from src.database import database_connect

TEXT = 'This Agreement "Shall be governed by the laws of Illinois" without regard to conflicts.'


def test_exact_quote_verified():
    assert quote_in_text("governed by the laws of Illinois", TEXT) is True


def test_curly_quotes_and_wrapping_verified():
    assert quote_in_text("“shall be governed by\n the laws”", TEXT) is True


def test_ellipsis_segments_all_required():
    assert quote_in_text("governed by the … Illinois", TEXT) is True
    assert quote_in_text("governed by the ... Texas", TEXT) is False


def test_segments_must_appear_in_order():
    assert quote_in_text("the laws of Illinois … shall be governed by", TEXT) is False


def test_trivial_quotes_rejected():
    assert quote_in_text("e", TEXT) is False
    assert quote_in_text("Illinois", TEXT) is False
    # A short first part can't anchor a stitched quote.
    assert quote_in_text("shall be … Illinois", TEXT) is False


def test_partial_words_not_matched():
    assert quote_in_text("overned by the laws", TEXT) is False


def test_paraphrase_not_verified():
    assert quote_in_text("is under Illinois law", TEXT) is False


def test_empty_quote_not_verified():
    assert quote_in_text("  …  ", TEXT) is False


needs_db = pytest.mark.skipif(
    not os.getenv("POSTGRES_SERVER_DSN"), reason="needs Postgres (POSTGRES_SERVER_DSN)"
)
ABILITY = "ABILITYINC_06_15_2020-EX-4.25-SERVICES AGREEMENT.txt"


def _verify(citations):
    async def go():
        async with database_connect(False, min_size=1, max_size=2) as pool:
            return await verify_citations(pool, citations)

    return asyncio.run(go())


@needs_db
def test_unknown_chunk_is_unverified():
    [result] = _verify(
        [
            Citation(
                document_name=ABILITY, chunk_id=999, quote="words found nowhere in it"
            )
        ]
    )
    assert result["verified"] is False
    assert result["chunk_id"] == 999


@needs_db
def test_short_doc_name_resolves():
    [result] = _verify(
        [
            Citation(
                document_name="ABILITYINC 06 15 2020 EX 4.25 SERVICES AGREEMENT",
                chunk_id=3,
                quote="terminate this Agreement in whole or in part",
            )
        ]
    )
    assert result["verified"] is True


def test_format_verified_citation():
    line = format_citation(
        {
            "document_name": "X.txt",
            "chunk_id": 3,
            "quote": "shall terminate",
            "verified": True,
        }
    )
    assert line == "✅ **X.txt**, chunk 3 — “shall terminate”"


def test_format_unverified_citation_is_flagged():
    line = format_citation(
        {"document_name": "X.txt", "chunk_id": 3, "quote": "made up", "verified": False}
    )
    assert line.startswith("⚠️ unverified · **X.txt**, chunk 3")


FASTFOOD = "INTERNATIONALFASTFOODCORP_04_04_1997-EX-99-FRANCHISE AGREEMENT.txt"


@needs_db
def test_quote_from_another_chunk_of_same_contract_is_verified_and_repointed():
    # The model read chunks 7-9 together and cited 8; the sentence is in chunk 7.
    [result] = _verify(
        [
            Citation(
                document_name=FASTFOOD,
                chunk_id=8,
                quote="BKC shall have the unrestricted right to enter the Franchised Restaurant",
            )
        ]
    )
    assert result["verified"] is True
    assert result["chunk_id"] == 7


@needs_db
def test_quote_from_another_contract_is_not_verified():
    [result] = _verify(
        [
            Citation(
                document_name=ABILITY,
                chunk_id=3,
                quote="BKC shall have the unrestricted right to enter the Franchised Restaurant",
            )
        ]
    )
    assert result["verified"] is False
