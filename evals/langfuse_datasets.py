"""Helpers for keeping CUAD eval cases in Langfuse Datasets.

How it fits together
────────────────────
  1. retrieval_cases.py / answer_cases.py build a list of `EvalItem` dicts
     locally from the CUAD annotations (and, for retrieval, the live DB).
  2. `sync_dataset` upserts them into a Langfuse Dataset (Datasets tab in the
     UI). Each item gets a stable id derived from (dataset, document, category,
     clause offset), so re-running an eval never duplicates items; it only
     creates new ones or updates ones whose content changed.
  3. `sync_dataset` returns the Langfuse `DatasetItem` objects for just the
     items selected in this run. Passing those to `Langfuse.run_experiment`
     links every trace to its dataset item, and the run shows up under
     Datasets → <dataset> → Runs, where runs can be compared side by side.
"""
from __future__ import annotations

import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, TypedDict

from langfuse import Langfuse
from langfuse.api import NotFoundError

logger = logging.getLogger("evals.langfuse_datasets")

_PAGE_SIZE = 100
_UPLOAD_WORKERS = 8


class EvalItem(TypedDict):
    """One eval case, in the shape Langfuse datasets and experiments use."""

    id: str
    input: Dict[str, Any]
    expected_output: Dict[str, Any]
    metadata: Dict[str, Any]


def make_item_id(dataset_name: str, document_name: str, category: str, start_char: int) -> str:
    """Stable, globally unique dataset item id.

    Langfuse item ids must be unique across *all* datasets in a project, so the
    dataset name is part of the hash.
    """
    key = f"{dataset_name}|{document_name}|{category}|{start_char}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def sync_dataset(
    lf: Langfuse,
    name: str,
    description: str,
    items: List[EvalItem],
) -> List[Any]:
    """Upsert `items` into the Langfuse dataset `name` and return them as DatasetItems.

    Only items that are missing or whose input/expected_output/metadata changed
    are uploaded. The returned list keeps the order of `items`.
    """
    try:
        existing = {it.id: it for it in lf.get_dataset(name, fetch_items_page_size=_PAGE_SIZE).items}
    except NotFoundError:
        logger.info('Creating Langfuse dataset "%s"', name)
        lf.create_dataset(name=name, description=description)
        existing = {}

    to_upload = [
        it
        for it in items
        if it["id"] not in existing
        or existing[it["id"]].input != it["input"]
        or existing[it["id"]].expected_output != it["expected_output"]
        or existing[it["id"]].metadata != it["metadata"]
    ]

    if to_upload:
        logger.info(
            'Uploading %d of %d items to Langfuse dataset "%s"',
            len(to_upload),
            len(items),
            name,
        )

        def _upload(it: EvalItem) -> None:
            lf.create_dataset_item(
                dataset_name=name,
                id=it["id"],
                input=it["input"],
                expected_output=it["expected_output"],
                metadata=it["metadata"],
            )

        with ThreadPoolExecutor(max_workers=_UPLOAD_WORKERS) as pool:
            list(pool.map(_upload, to_upload))

        existing = {it.id: it for it in lf.get_dataset(name, fetch_items_page_size=_PAGE_SIZE).items}
    else:
        logger.info('Langfuse dataset "%s" already has all %d items', name, len(items))

    missing = [it["id"] for it in items if it["id"] not in existing]
    if missing:
        raise RuntimeError(
            f'{len(missing)} items are missing from Langfuse dataset "{name}" after upload'
        )
    return [existing[it["id"]] for it in items]
