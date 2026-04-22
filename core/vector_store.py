"""
Vector store and hybrid retrieval engine.
Combines ChromaDB (vector similarity) with BM25 (keyword matching)
for robust retrieval across different query types.
"""

import hashlib
from typing import Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import numpy as np

from core.config import CHROMA_DIR, EMBEDDING_MODEL, TOP_K, HYBRID_ALPHA
from core.document_loader import Document


class VectorStore:
    """Manages document embeddings and hybrid retrieval."""

    def __init__(
        self,
        collection_name: str = "smartrag",
        persist_dir: Optional[str] = None,
    ):
        self._persist_dir = persist_dir or str(CHROMA_DIR)
        self._collection_name = collection_name

        # Initialize embedding model (runs locally, free)
        self._embedder = SentenceTransformer(EMBEDDING_MODEL)

        # Initialize ChromaDB with persistence
        self._client = chromadb.PersistentClient(
            path=self._persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # BM25 index (rebuilt from stored docs)
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_docs: list[dict] = []
        self._rebuild_bm25()

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def add_documents(self, documents: list[Document]) -> int:
        """Add documents to both vector store and BM25 index. Returns count added."""
        if not documents:
            return 0

        ids = []
        texts = []
        metadatas = []

        for doc in documents:
            # Deterministic ID based on content + source
            doc_id = hashlib.md5(
                (doc.content + doc.metadata.get("source", "")).encode()
            ).hexdigest()
            ids.append(doc_id)
            texts.append(doc.content)
            metadatas.append(doc.metadata)

        # Generate embeddings
        embeddings = self._embedder.encode(texts, show_progress_bar=False).tolist()

        # Upsert into ChromaDB
        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        # Rebuild BM25
        self._rebuild_bm25()

        return len(ids)

    def _rebuild_bm25(self):
        """Rebuild BM25 index from all stored documents."""
        result = self._collection.get(include=["documents", "metadatas"])
        if not result["documents"]:
            self._bm25 = None
            self._bm25_docs = []
            return

        self._bm25_docs = [
            {"content": doc, "metadata": meta, "id": id_}
            for doc, meta, id_ in zip(
                result["documents"], result["metadatas"], result["ids"]
            )
        ]

        tokenized = [doc["content"].lower().split() for doc in self._bm25_docs]
        self._bm25 = BM25Okapi(tokenized)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def search_vector(self, query: str, top_k: int = TOP_K) -> list[dict]:
        """Pure vector similarity search."""
        if self._collection.count() == 0:
            return []

        query_embedding = self._embedder.encode([query]).tolist()
        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        docs = []
        for i in range(len(results["ids"][0])):
            docs.append({
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i],  # cosine distance -> similarity
                "id": results["ids"][0][i],
            })
        return docs

    def search_bm25(self, query: str, top_k: int = TOP_K) -> list[dict]:
        """BM25 keyword search."""
        if self._bm25 is None or not self._bm25_docs:
            return []

        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        docs = []
        for idx in top_indices:
            if scores[idx] > 0:
                doc = self._bm25_docs[idx]
                docs.append({
                    "content": doc["content"],
                    "metadata": doc["metadata"],
                    "score": float(scores[idx]),
                    "id": doc["id"],
                })
        return docs

    def hybrid_search(
        self,
        query: str,
        top_k: int = TOP_K,
        alpha: float = HYBRID_ALPHA,
    ) -> list[dict]:
        """
        Hybrid search combining vector similarity and BM25.
        alpha=1.0 means pure vector, alpha=0.0 means pure BM25.
        """
        vector_results = self.search_vector(query, top_k=top_k * 2)
        bm25_results = self.search_bm25(query, top_k=top_k * 2)

        if not vector_results and not bm25_results:
            return []

        # Normalize scores
        def normalize(results):
            if not results:
                return {}
            scores = [r["score"] for r in results]
            min_s, max_s = min(scores), max(scores)
            rng = max_s - min_s if max_s != min_s else 1.0
            return {
                r["id"]: {**r, "score": (r["score"] - min_s) / rng}
                for r in results
            }

        vec_map = normalize(vector_results)
        bm25_map = normalize(bm25_results)

        # Merge scores
        all_ids = set(vec_map.keys()) | set(bm25_map.keys())
        merged = []
        for doc_id in all_ids:
            vec_score = vec_map.get(doc_id, {}).get("score", 0.0)
            bm25_score = bm25_map.get(doc_id, {}).get("score", 0.0)
            combined_score = alpha * vec_score + (1 - alpha) * bm25_score

            # Get the doc data from whichever map has it
            doc_data = vec_map.get(doc_id) or bm25_map.get(doc_id)
            merged.append({
                "content": doc_data["content"],
                "metadata": doc_data["metadata"],
                "score": combined_score,
                "id": doc_id,
            })

        merged.sort(key=lambda x: x["score"], reverse=True)
        return merged[:top_k]

    # ------------------------------------------------------------------
    # Multi-query retrieval
    # ------------------------------------------------------------------

    def multi_query_search(
        self,
        queries: list[str],
        top_k: int = TOP_K,
    ) -> list[dict]:
        """
        Search with multiple query variations and merge results.
        Improves recall by capturing different phrasings.
        """
        all_results: dict[str, dict] = {}

        for query in queries:
            results = self.hybrid_search(query, top_k=top_k)
            for r in results:
                existing = all_results.get(r["id"])
                if existing is None or r["score"] > existing["score"]:
                    all_results[r["id"]] = r

        merged = sorted(all_results.values(), key=lambda x: x["score"], reverse=True)
        return merged[:top_k]

    # ------------------------------------------------------------------
    # Management
    # ------------------------------------------------------------------

    def get_all_sources(self) -> list[str]:
        """Get unique source names in the knowledge base."""
        result = self._collection.get(include=["metadatas"])
        if not result["metadatas"]:
            return []
        sources = set()
        for meta in result["metadatas"]:
            sources.add(meta.get("source", "unknown"))
        return sorted(sources)

    def delete_source(self, source_name: str) -> int:
        """Delete all chunks from a given source. Returns count deleted."""
        result = self._collection.get(include=["metadatas"])
        ids_to_delete = [
            id_ for id_, meta in zip(result["ids"], result["metadatas"])
            if meta.get("source") == source_name
        ]
        if ids_to_delete:
            self._collection.delete(ids=ids_to_delete)
            self._rebuild_bm25()
        return len(ids_to_delete)

    def clear_all(self):
        """Delete all documents from the knowledge base."""
        self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._bm25 = None
        self._bm25_docs = []

    def doc_count(self) -> int:
        return self._collection.count()

    def source_count(self) -> int:
        return len(self.get_all_sources())
