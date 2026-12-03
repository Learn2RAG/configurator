import argparse
import logging
from uuid import uuid4
import hashlib
from typing import Any, cast, Optional, TYPE_CHECKING
import numpy as np
import warnings
from collections.abc import Iterator
from collections import deque
from time import perf_counter

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from .qdrant import Qdrant
from qdrant_client.models import PointStruct, Filter, FieldCondition, MatchValue, SparseVector, VectorParams, MultiVectorConfig, MultiVectorComparator, Distance

from .embeddings import create_embeddings

if TYPE_CHECKING:
    from learn2rag.importer.utils.progress import ImportProgress


def _format_hhmmss(total_seconds: float) -> str:
    seconds = max(0, int(total_seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def get_chunks_metadata(chunks: list[Document], item: str) -> Iterator[str]:
    missing = 0
    for chunk in chunks:
        if item in chunk.metadata:
            yield chunk.metadata[item]
        else:
            missing += 1
            yield ''
    if missing != 0:
        logging.warning('%d out of %d chunks are missing "%s" in metadata; using empty string', missing, len(chunks), item)


def point_exists(qdrant: Qdrant, collection_name: str, loader_id: str, path: str, content_hash: str, chunk_hash: str) -> bool:
    filter = Filter(
        must=[
            FieldCondition(key="loader_id", match=MatchValue(value=loader_id)),
            FieldCondition(key="source", match=MatchValue(value=path)),
            FieldCondition(key="content_hash", match=MatchValue(value=content_hash)),
            FieldCondition(key="chunk_hash", match=MatchValue(value=chunk_hash)),
        ]
    )
    result, _ = qdrant.get_client().scroll(
        collection_name=collection_name, scroll_filter=filter, limit=1
    )
    return len(result) > 0


def insert(qdrant: Qdrant, collection_name: str, sample: dict[str, Any]) -> None:
    point = PointStruct(
        id=uuid4().hex,
        vector={
            "dense": sample["dense_vec"],
        },
        payload=payload(sample),
    )
    qdrant.get_client().upsert(collection_name=collection_name, wait=True, points=[point])


def insert_dense_sparse(qdrant: Qdrant, collection_name: str, sample: dict[str, Any]) -> None:
    point = PointStruct(
        id=uuid4().hex,
        vector={
            "dense": sample["dense_vec"],
            "sparse": SparseVector(
                indices=[int(x) for x in sample["lexical_weights"].keys()],
                values=sample["lexical_weights"].values(),
            ),
        },
        payload=payload(sample),
    )
    qdrant.get_client().upsert(collection_name=collection_name, wait=True, points=[point])

def insert_dense_sparse_colbert(qdrant: Qdrant, collection_name: str, sample: dict[str, Any]) -> None:
    point = PointStruct(
        id=uuid4().hex,
        vector={
            "dense": sample["dense_vec"],
            "sparse": SparseVector(
                indices=[int(x) for x in sample["lexical_weights"].keys()],
                values=sample["lexical_weights"].values(),
            ),
            "colbert": sample["colbert_vecs"],
        },
        payload=payload(sample),
    )
    qdrant.get_client().upsert(collection_name=collection_name, wait=True, points=[point])

def insert_named(qdrant: Qdrant, collection_name: str, sample: dict[str, Any], content_vector: str = "") -> None:
    suffix = f"_{content_vector}" if content_vector else ""
    vector: dict[str, Any] = {
        f"dense{suffix}": sample["dense_vec"],
        f"sparse{suffix}": SparseVector(
            indices=[int(x) for x in sample["lexical_weights"].keys()],
            values=sample["lexical_weights"].values(),
        ),
    }
    for item, (dense, sparse) in sample["named_vecs"].items():
        vector[f"dense_{item}"] = dense
        vector[f"sparse_{item}"] = SparseVector(
            indices=[int(x) for x in sparse.keys()],
            values=sparse.values(),
        )
    # structured records: keep all metadata fields (incl. the named fields) in the payload
    base_payload = payload(sample)
    point = PointStruct(
        id=uuid4().hex,
        vector=vector,
        payload=base_payload | {k: v for k, v in sample["metadata"].items() if k not in base_payload},
    )
    qdrant.get_client().upsert(collection_name=collection_name, wait=True, points=[point])

def insert_multi(qdrant: Qdrant, collection_name: str, sample: dict[str, Any]) -> None:
    point = PointStruct(
        id=uuid4().hex,
        vector={
            "multi": sample["dense_vec"],
        },
        payload=payload(sample),
    )
    qdrant.get_client().upsert(collection_name=collection_name, wait=True, points=[point])

def payload(sample: dict[str, Any]) -> dict[str, Any]:
    meta = sample["metadata"]
    result: dict[str, Any] = {
        "content": sample["page_content"],
        "source": meta["source"],
        "content_hash": meta["content_hash"],
        "chunk_hash": sample["chunk_hash"],
        "title": meta.get("title") or meta.get("summary", ""),
        "uri": meta.get("uri", ""),
        "loader_id": meta["loader_id"],
        "document_id": meta.get("document_id", ""),
    }

    if meta.get("loader") == "JiraLoader":
        result["assignee"] = meta.get("assignee", "")
        result["reporter"] = meta.get("reporter", "")
        result["status"] = meta.get("status", "")
        result["labels"] = meta.get("labels", [])
        result["components"] = meta.get("components", [])
        result["sprint"] = meta.get("sprints", [])
        result["story_points"] = meta.get("story_points")

    return result


def ingest_batch(docs: list[Document], qdrant: Qdrant, user_config: dict[str, Any], opt_config: dict[str, Any], progress: Optional["ImportProgress"] = None) -> None:
    """
    Chunk, embed, and bulk-insert a list of documents into Qdrant.

    Mirrors the behaviour of the original ``index()`` function but accepts an
    already-constructed ``Qdrant`` instance instead of creating one internally.
    Intended for use by ``process_delta_imports`` and other callers that manage
    their own Qdrant connection.

    Points that already exist (identical ``loader_id``, ``path``, ``content_hash``,
    and ``chunk_hash``) are skipped via ``point_exists()``.

    Args:
        docs (list[Document]): Documents to ingest. May be a full initial load or
                               a filtered subset of changed documents.
        qdrant (Qdrant): Authenticated Qdrant wrapper instance.
        user_config (dict[str, Any]): User configuration dict (must contain
                                      ``collection_name``).
        opt_config (dict[str, Any]): Optimisation configuration dict (must contain
                                     ``chunk_size``, ``chunk_overlap``,
                                     ``embedding_model``, and ``search_mode``).
    """
    collection_name = user_config["collection_name"]

    logging.info('Splitting documents into chunks')
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=opt_config["chunk_size"], chunk_overlap=opt_config["chunk_overlap"]
    )
    chunks = text_splitter.split_documents(docs)
    if progress is not None:
        progress.emit("Phase 3/4 Index", f"Chunking finished | chunks {len(chunks)}", processed=0, total=len(chunks))

    ingestion_batch_size = opt_config["ingestion_batch_size"]
    total_batches = (len(chunks) + ingestion_batch_size - 1) // ingestion_batch_size
    eta_window_size = 100
    report_every = 100
    recent_batch_durations: deque[float] = deque(maxlen=eta_window_size)
    ingest_start = perf_counter()

    logging.info('Creating embeddings and ingesting in batches...')
    total_batches = max(1, (len(chunks) + ingestion_batch_size - 1) // ingestion_batch_size)
    for batch_idx, batch_start in enumerate(range(0, len(chunks), ingestion_batch_size), start=1):
        batch_started_at = perf_counter()

        batch_chunks = chunks[batch_start:batch_start + ingestion_batch_size]
        batch_content = [chunk.page_content for chunk in batch_chunks]
        # prevent Surrogate Halves errors through invalid UTF-8 characters in the text through replacing
        batch_chunk_hash = [
            hashlib.md5(chunk.page_content.encode("utf-8", errors="replace")).hexdigest()
            for chunk in batch_chunks
        ]

        embeddings = create_embeddings(
            batch_content,
            opt_config["embedding_model"],
            opt_config["search_mode"],
        )

        if len(opt_config["multi_search"]) > 0 and opt_config["query_mode"] == "multi":
            if not isinstance(embeddings, dict) or "dense_vecs" not in embeddings:
                raise TypeError("Expected dense_vecs in embeddings for multi query mode")

            embeddings_metadata: dict[str, Any] = {}
            for item in opt_config["multi_search"]:
                item_values = list(get_chunks_metadata(batch_chunks, item))
                embeddings_metadata[item] = create_embeddings(
                    item_values,
                    opt_config["embedding_model"],
                    opt_config["search_mode"],
                )
                dense_vecs = embeddings_metadata[item]["dense_vecs"]
                if isinstance(dense_vecs, np.ndarray):
                    assert dense_vecs.ndim == 2, dense_vecs.shape
                else:
                    raise TypeError(f"dense_vecs must be np.ndarray, got {type(dense_vecs)}")

            mmembeddings: list[np.ndarray[Any, Any]] = []
            for i in range(len(embeddings['dense_vecs'])):
                vecs_to_concat: list[np.ndarray[Any, Any]] = [cast(np.ndarray[Any, Any], embeddings['dense_vecs'][i])]
                for item in embeddings_metadata.keys():
                    vecs_to_concat.append(cast(np.ndarray[Any, Any], embeddings_metadata[item]['dense_vecs'][i]))
                mmembeddings.append(np.concatenate(vecs_to_concat, axis=0))
            embeddings['dense_vecs'] = mmembeddings

        if isinstance(embeddings, dict) and "dense_vecs" in embeddings:
            if opt_config["search_mode"] == "dense":
                chunks_with_embeddings = [
                    dict(chunk) | {"dense_vec": dense, "chunk_hash": c_hash}
                    for chunk, dense, c_hash in zip(batch_chunks, embeddings["dense_vecs"], batch_chunk_hash)
                ]
            elif opt_config["search_mode"] == "dense_sparse":
                chunks_with_embeddings = [
                    dict(chunk)
                    | {"dense_vec": dense, "lexical_weights": sparse, "chunk_hash": c_hash}
                    for chunk, dense, sparse, c_hash in zip(
                        batch_chunks,
                        list(embeddings["dense_vecs"]),
                        list(embeddings["lexical_weights"]),
                        batch_chunk_hash
                    )
                ]
            elif opt_config["search_mode"] == "dense_sparse_colbert":
                chunks_with_embeddings = [
                    dict(chunk)
                    | {"dense_vec": dense, "lexical_weights": sparse, "colbert_vecs": colbert, "chunk_hash": c_hash}
                    for chunk, dense, sparse, colbert, c_hash in zip(
                        batch_chunks,
                        list(embeddings["dense_vecs"]),
                        list(embeddings["lexical_weights"]),
                        list(embeddings["colbert_vecs"]),
                        batch_chunk_hash
                    )
                ]
            else:
                chunks_with_embeddings = [
                    dict(chunk) | {"dense_vec": dense, "chunk_hash": c_hash}
                    for chunk, dense, c_hash in zip(batch_chunks, embeddings["dense_vecs"], batch_chunk_hash)
                ]
        else:
            chunks_with_embeddings = [
                dict(chunk) | {"dense_vec": dense, "chunk_hash": c_hash}
                for chunk, dense, c_hash in zip(batch_chunks, embeddings, batch_chunk_hash)
            ]

        if opt_config["query_mode"] == "named":
            if opt_config["search_mode"] != "dense_sparse":
                raise ValueError("query_mode 'named' requires search_mode 'dense_sparse'")
            # sparse matches exact tokens and bge-m3 tokens are case sensitive
            sparse_lowercase = opt_config.get("sparse_lowercase", False)
            if sparse_lowercase:
                lowercase_weights = create_embeddings(
                    [content.lower() for content in batch_content],
                    opt_config["embedding_model"],
                    "sparse",
                )["lexical_weights"]
                for sample, sparse in zip(chunks_with_embeddings, list(lowercase_weights)):
                    sample["lexical_weights"] = sparse
            for sample in chunks_with_embeddings:
                sample["named_vecs"] = {}
            for item in opt_config["multi_search"]:
                item_values = list(get_chunks_metadata(batch_chunks, item))
                item_embeddings = create_embeddings(
                    item_values,
                    opt_config["embedding_model"],
                    opt_config["search_mode"],
                )
                item_sparse = item_embeddings["lexical_weights"]
                if sparse_lowercase:
                    item_sparse = create_embeddings(
                        [value.lower() for value in item_values],
                        opt_config["embedding_model"],
                        "sparse",
                    )["lexical_weights"]
                for sample, dense, sparse in zip(
                    chunks_with_embeddings,
                    list(item_embeddings["dense_vecs"]),
                    list(item_sparse),
                ):
                    sample["named_vecs"][item] = (dense, sparse)

        for sample in chunks_with_embeddings:
            if not point_exists(qdrant, collection_name, sample['metadata']['loader_id'], sample['metadata']['source'], sample['metadata']['content_hash'], sample['chunk_hash']):
                if opt_config["query_mode"] == "named":
                    insert_named(qdrant, collection_name, sample, opt_config.get("named_content_vector", ""))
                elif opt_config["search_mode"] == "dense_sparse":
                    insert_dense_sparse(qdrant, collection_name, sample)
                elif opt_config["search_mode"] == "dense_sparse_colbert":
                    insert_dense_sparse_colbert(qdrant, collection_name, sample)
                elif opt_config["query_mode"] == "multi":
                    insert_multi(qdrant, collection_name, sample)
                else:
                    insert(qdrant, collection_name, sample)
        batch_duration = perf_counter() - batch_started_at
        recent_batch_durations.append(batch_duration)

        if batch_idx % report_every == 0:
            elapsed = perf_counter() - ingest_start
            avg_batch_duration = sum(recent_batch_durations) / len(recent_batch_durations)
            remaining_batches = total_batches - batch_idx
            eta_seconds = avg_batch_duration * remaining_batches
            progress_percent = (batch_idx / total_batches) * 100 if total_batches > 0 else 100.0

            logging.info(
                "Ingestion progress: %d/%d batches (%.2f%%), elapsed=%s, eta in %s",
                batch_idx,
                total_batches,
                progress_percent,
                _format_hhmmss(elapsed),
                _format_hhmmss(eta_seconds),
            )
        if progress is not None:
            processed_chunks = min(batch_start + len(batch_chunks), len(chunks))
            progress.emit(
                "Phase 3/4 Index",
                f"Embedding and ingest batch {batch_idx}/{total_batches}",
                processed=processed_chunks,
                total=len(chunks),
            )

    total_elapsed = perf_counter() - ingest_start
    logging.info(
        "Ingestion finished: %d/%d batches (100.00%%), total_elapsed=%s",
        total_batches,
        total_batches,
        _format_hhmmss(total_elapsed),
    )


def index(documents: list[Document], user_config: dict[str, Any], opt_config: dict[str, Any], progress: Optional["ImportProgress"] = None) -> None:
    """
    Ingest a list of documents — entry point for standalone pipeline operation.

    Creates a ``Qdrant`` instance internally and delegates to ``ingest_batch()``.
    This function also serves as the replacement for the originally planned
    ``ingest_document()`` helper: a single-document delta upsert is expressed as
    ``index([doc], user_config, opt_config)`` without requiring a separate function.

    Called by ``pipeline/main.py`` and the ``/ingest`` HTTP endpoint. For the
    delta-import path (which manages its own Qdrant connection), use
    ``ingest_batch()`` directly.

    Args:
        documents (list[Document]): One or more documents to ingest.
        user_config (dict[str, Any]): User configuration dict (must contain
                                      ``collection_name``).
        opt_config (dict[str, Any]): Optimisation configuration dict.
    """
    collection_name = user_config["collection_name"]
    Qdrant.ensure_collection(collection_name=collection_name, opt_config=opt_config)
    qdrant = Qdrant(collection_name=collection_name, opt_config=opt_config)
    ingest_batch(documents, qdrant, user_config, opt_config, progress=progress)