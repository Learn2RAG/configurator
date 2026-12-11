import json
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
from langchain_core.documents import Document

from ..ingestion import ingest_batch

OPT_CONFIG: dict[str, Any] = {
    "chunk_size": 50,
    "chunk_overlap": 0,
    "ingestion_batch_size": 32,
    "embedding_model": "test-model",
    "search_mode": "dense",
    "query_mode": "single",
    "multi_search": [],
}


class IngestBatchPayloadTestCase(unittest.TestCase):
    """All chunks of a document carry the same document identity (spec `ingestion-payload`)."""

    def _payloads(self, document: Document) -> list[dict[str, Any]]:
        qdrant = MagicMock()
        qdrant.get_client.return_value.scroll.return_value = ([], None)
        with patch("learn2rag.pipeline.ingestion.create_embeddings",
                   side_effect=lambda texts, *args: {"dense_vecs": [np.zeros(3) for _ in texts]}):
            ingest_batch([document], qdrant, {"collection_name": "test_collection"}, OPT_CONFIG)
        return [call.kwargs["points"][0].payload for call in qdrant.get_client.return_value.upsert.call_args_list]

    def test_all_chunks_of_a_document_have_the_same_identity(self) -> None:
        metadata = {"source": "docs/guide.txt", "loader_id": "loader", "content_hash": "hash"}
        cases: list[tuple[dict[str, Any], Any]] = [
            ({**metadata, "document_id": "doc-1"}, "doc-1"),
            (metadata, ""),
        ]
        for metadata, expected_document_id in cases:
            with self.subTest(document_id=metadata.get("document_id", "missing")):
                document = Document(page_content=" ".join(f"Sentence number {i} of the guide." for i in range(10)),
                                    metadata=metadata)

                payloads = self._payloads(document)

                self.assertGreater(len(payloads), 1)
                self.assertEqual(
                    {(p["loader_id"], p["source"], p["document_id"]) for p in payloads},
                    {("loader", "docs/guide.txt", expected_document_id)},
                )


class IngestBatchInvalidUtf8TestCase(unittest.TestCase):
    """Text with lone surrogates (e.g. half an emoji from a .md file) must not fail ingestion."""

    def test_lone_surrogates_are_replaced_before_embedding_and_upsert(self) -> None:
        # "\ud83d" is the first half of an emoji without its second half: not encodable as UTF-8
        document = Document(
            page_content="# Notizen \ud83d\n\nEin Absatz mit kaputtem Zeichen \udc00 am Ende.",
            metadata={"source": "docs/notes\ud83d.md", "loader_id": "loader", "content_hash": "hash",
                      "title": "Notizen \ud83d"},
        )
        embedded_texts: list[str] = []

        def strict_embeddings(texts: list[str], *args: Any) -> dict[str, Any]:
            for text in texts:
                text.encode("utf-8")  # raises like the real tokenizer if a surrogate is left
            embedded_texts.extend(texts)
            return {"dense_vecs": [np.zeros(3) for _ in texts]}

        qdrant = MagicMock()
        qdrant.get_client.return_value.scroll.return_value = ([], None)
        with patch("learn2rag.pipeline.ingestion.create_embeddings", side_effect=strict_embeddings):
            ingest_batch([document], qdrant, {"collection_name": "test_collection"}, OPT_CONFIG)

        payloads = [call.kwargs["points"][0].payload
                    for call in qdrant.get_client.return_value.upsert.call_args_list]
        self.assertTrue(payloads)
        for payload in payloads:
            json.dumps(payload, ensure_ascii=False).encode("utf-8")  # what the Qdrant client must send
        self.assertIn("Notizen ?", "".join(embedded_texts))
        self.assertEqual({p["source"] for p in payloads}, {"docs/notes?.md"})
        self.assertEqual({p["title"] for p in payloads}, {"Notizen ?"})
        # the caller's document is left unchanged
        self.assertIn("\ud83d", document.page_content)


if __name__ == "__main__":
    unittest.main()
