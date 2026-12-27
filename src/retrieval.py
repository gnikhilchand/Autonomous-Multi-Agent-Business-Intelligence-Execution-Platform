"""
Modular Hybrid Retrieval & Cross-Encoder Reranking Pipeline.

Combines lexical BM25 search (`rank-bm25`) with dense vector search via
Reciprocal Rank Fusion (RRF), followed by an optional CrossEncoder reranking
stage configurable for low-memory environments.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rank_bm25 import BM25Okapi

from config.settings import settings

logger = logging.getLogger(__name__)


def tokenize_text(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric/underscore terms for BM25."""
    if not text:
        return []
    return re.findall(r"[a-z0-9_]+", text.lower())


def _matches_metadata_filter(
    metadata: Dict[str, Any], filter_metadata: Optional[Dict[str, Any]]
) -> bool:
    """Check whether a document's metadata matches an equality filter dict."""
    if not filter_metadata:
        return True
    for key, expected in filter_metadata.items():
        actual = metadata.get(key)
        if actual != expected and str(actual) != str(expected):
            return False
    return True


@dataclass
class IndexedDocument:
    """Document entry tracked in the lexical BM25 index."""

    doc_id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    tokens: List[str] = field(default_factory=list)


class BM25Index:
    """In-memory BM25 lexical search index synchronized with VectorMemory."""

    def __init__(self):
        self._docs: Dict[str, IndexedDocument] = {}
        self._doc_order: List[str] = []
        self._bm25: Optional[BM25Okapi] = None
        self._dirty: bool = False

    def __len__(self) -> int:
        return len(self._docs)

    def add_document(
        self, doc_id: str, content: str, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Add or update a document in the BM25 index."""
        tokens = tokenize_text(content)
        self._docs[doc_id] = IndexedDocument(
            doc_id=doc_id,
            content=content,
            metadata=dict(metadata or {}),
            tokens=tokens,
        )
        if doc_id not in self._doc_order:
            self._doc_order.append(doc_id)
        self._dirty = True

    def remove_document(self, doc_id: str) -> None:
        """Remove a document from the BM25 index."""
        if doc_id in self._docs:
            del self._docs[doc_id]
            self._doc_order = [d for d in self._doc_order if d != doc_id]
            self._dirty = True

    def clear(self) -> None:
        """Clear all documents from the BM25 index."""
        self._docs.clear()
        self._doc_order.clear()
        self._bm25 = None
        self._dirty = False

    def rebuild(self, docs: Sequence[Tuple[str, str, Dict[str, Any]]]) -> None:
        """Rebuild the index from a sequence of (doc_id, content, metadata)."""
        self.clear()
        for doc_id, content, metadata in docs:
            tokens = tokenize_text(content)
            self._docs[doc_id] = IndexedDocument(
                doc_id=doc_id,
                content=content,
                metadata=dict(metadata or {}),
                tokens=tokens,
            )
            self._doc_order.append(doc_id)
        self._ensure_index()

    def _ensure_index(self) -> None:
        """Rebuild BM25Okapi lazily when documents changed."""
        if not self._dirty and self._bm25 is not None:
            return
        if not self._doc_order:
            self._bm25 = None
            self._dirty = False
            return
        corpus = [self._docs[doc_id].tokens or ["_empty_"] for doc_id in self._doc_order]
        self._bm25 = BM25Okapi(corpus)
        self._dirty = False

    def search(
        self,
        query: str,
        n_results: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Run BM25 lexical search with optional metadata filtering."""
        if not self._doc_order or n_results <= 0:
            return []

        query_tokens = tokenize_text(query)
        if not query_tokens:
            return []

        self._ensure_index()
        if self._bm25 is None:
            return []

        raw_scores = self._bm25.get_scores(query_tokens)
        query_set = set(query_tokens)

        scored: List[Tuple[float, IndexedDocument]] = []
        for idx, doc_id in enumerate(self._doc_order):
            doc = self._docs[doc_id]
            if not _matches_metadata_filter(doc.metadata, filter_metadata):
                continue

            score = float(raw_scores[idx])
            # Small-corpus smoothing: BM25Okapi yields 0 IDF when N<=2 and df==1
            if score <= 0.0:
                overlap = len(query_set.intersection(doc.tokens))
                if overlap > 0:
                    score = overlap / (len(query_set) + 1.0)

            if score > 0.0:
                scored.append((score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        top_docs = scored[:n_results]

        return [
            {
                "id": doc.doc_id,
                "content": doc.content,
                "metadata": doc.metadata,
                "bm25_score": round(score, 6),
                "score": round(score, 6),
                "retrieval_method": "bm25",
            }
            for score, doc in top_docs
        ]


def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    k: int = 60,
    dense_weight: float = 0.5,
    bm25_weight: float = 0.5,
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    """
    Fuse dense and BM25 ranked lists using weighted Reciprocal Rank Fusion (RRF).

    RRF(d) = dense_weight / (k + rank_dense(d)) + bm25_weight / (k + rank_bm25(d))
    """
    fused: Dict[str, Dict[str, Any]] = {}

    for rank, item in enumerate(dense_results, start=1):
        doc_id = item.get("id") or item.get("content", "")[:64]
        entry = fused.setdefault(
            doc_id,
            {
                "id": doc_id,
                "content": item.get("content", ""),
                "metadata": item.get("metadata", {}),
                "similarity_score": item.get("similarity_score", 0.0),
                "distance": item.get("distance", 1.0),
                "bm25_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None,
                "rrf_score": 0.0,
            },
        )
        entry["dense_rank"] = rank
        entry["similarity_score"] = item.get("similarity_score", entry["similarity_score"])
        entry["distance"] = item.get("distance", entry["distance"])
        entry["rrf_score"] += dense_weight / (k + rank)

    for rank, item in enumerate(bm25_results, start=1):
        doc_id = item.get("id") or item.get("content", "")[:64]
        entry = fused.setdefault(
            doc_id,
            {
                "id": doc_id,
                "content": item.get("content", ""),
                "metadata": item.get("metadata", {}),
                "similarity_score": 0.0,
                "distance": 1.0,
                "bm25_score": item.get("bm25_score", 0.0),
                "dense_rank": None,
                "bm25_rank": None,
                "rrf_score": 0.0,
            },
        )
        entry["bm25_rank"] = rank
        entry["bm25_score"] = item.get("bm25_score", 0.0)
        entry["rrf_score"] += bm25_weight / (k + rank)

    ranked = sorted(
        fused.values(),
        key=lambda x: (x["rrf_score"], x["similarity_score"], x["bm25_score"]),
        reverse=True,
    )

    results: List[Dict[str, Any]] = []
    for item in ranked[:top_n]:
        item["rrf_score"] = round(item["rrf_score"], 6)
        item["score"] = item["rrf_score"]
        item["retrieval_method"] = "hybrid_rrf"
        results.append(item)

    return results


class CrossEncoderReranker:
    """
    Optional Cross-Encoder reranking stage behind a config flag.

    Degrades gracefully when disabled, when `sentence-transformers` is not
    installed, or when model weights cannot be downloaded in offline/CI runs.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        enabled: Optional[bool] = None,
        scorer: Optional[Callable[[List[Tuple[str, str]]], List[float]]] = None,
    ):
        retrieval_cfg = getattr(settings, "RETRIEVAL", {})
        self.model_name = model_name or retrieval_cfg.get(
            "reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        self.enabled = (
            enabled if enabled is not None else bool(retrieval_cfg.get("enable_reranker", False))
        )
        self._custom_scorer = scorer
        self._model = None
        self._load_failed = False

    def _load_model(self) -> bool:
        """Lazy-load sentence-transformers CrossEncoder if enabled."""
        if self._custom_scorer is not None:
            return True
        if self._model is not None:
            return True
        if self._load_failed or not self.enabled:
            return False

        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
            logger.info("Loaded CrossEncoder reranker model: %s", self.model_name)
            return True
        except Exception as exc:
            self._load_failed = True
            logger.warning(
                "CrossEncoder reranker unavailable (%s); falling back to RRF order.",
                exc,
            )
            return False

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
        force: Optional[bool] = None,
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Rerank candidate documents for a query.

        Returns:
            Tuple of (reranked_candidates[:top_k], reranker_was_applied)
        """
        if not candidates:
            return [], False

        should_run = self.enabled if force is None else force
        if not should_run:
            return candidates[:top_k], False

        if not self._load_model():
            return candidates[:top_k], False

        pairs = [(query, doc.get("content", "")) for doc in candidates]
        try:
            if self._custom_scorer is not None:
                raw_scores = self._custom_scorer(pairs)
            else:
                raw_scores = self._model.predict(pairs)

            reranked: List[Dict[str, Any]] = []
            for doc, score in zip(candidates, raw_scores):
                updated = dict(doc)
                rerank_val = round(float(score), 6)
                updated["rerank_score"] = rerank_val
                updated["score"] = rerank_val
                updated["retrieval_method"] = "hybrid_rrf+cross_encoder"
                reranked.append(updated)

            reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
            return reranked[:top_k], True
        except Exception as exc:
            logger.warning("CrossEncoder prediction failed (%s); preserving RRF order.", exc)
            return candidates[:top_k], False


class HybridRetriever:
    """
    Coordinates dense search, BM25 lexical search, Reciprocal Rank Fusion,
    optional Cross-Encoder reranking, and latency/score telemetry logging.
    """

    def __init__(
        self,
        dense_search_fn: Callable[[str, int, Optional[Dict[str, Any]]], List[Dict[str, Any]]],
        bm25_index: BM25Index,
        reranker: Optional[CrossEncoderReranker] = None,
    ):
        self.dense_search_fn = dense_search_fn
        self.bm25_index = bm25_index
        self.reranker = reranker or CrossEncoderReranker()
        self.last_metrics: Dict[str, Any] = {}

    def retrieve_with_metrics(
        self,
        query: str,
        n_results: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
        mode: Optional[str] = None,
        use_reranker: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Run retrieval and return results alongside latency and score telemetry."""
        retrieval_cfg = getattr(settings, "RETRIEVAL", {})
        active_mode = (mode or retrieval_cfg.get("mode", "hybrid")).lower()
        rrf_k = int(retrieval_cfg.get("rrf_k", 60))
        dense_weight = float(retrieval_cfg.get("dense_weight", 0.5))
        bm25_weight = float(retrieval_cfg.get("bm25_weight", 0.5))
        multiplier = int(retrieval_cfg.get("candidate_multiplier", 3))
        candidate_k = max(n_results * multiplier, n_results)

        total_start = time.perf_counter()
        dense_latency_ms = 0.0
        bm25_latency_ms = 0.0
        rerank_latency_ms = 0.0

        dense_results: List[Dict[str, Any]] = []
        bm25_results: List[Dict[str, Any]] = []

        if active_mode in ("hybrid", "dense"):
            t0 = time.perf_counter()
            dense_results = self.dense_search_fn(query, candidate_k, filter_metadata)
            dense_latency_ms = round((time.perf_counter() - t0) * 1000, 3)

        if active_mode in ("hybrid", "bm25"):
            t0 = time.perf_counter()
            bm25_results = self.bm25_index.search(
                query, n_results=candidate_k, filter_metadata=filter_metadata
            )
            bm25_latency_ms = round((time.perf_counter() - t0) * 1000, 3)

        if active_mode == "dense":
            candidates = dense_results[:candidate_k]
            for item in candidates:
                item.setdefault("score", item.get("similarity_score", 0.0))
                item.setdefault("retrieval_method", "dense")
        elif active_mode == "bm25":
            candidates = bm25_results[:candidate_k]
        else:
            candidates = reciprocal_rank_fusion(
                dense_results=dense_results,
                bm25_results=bm25_results,
                k=rrf_k,
                dense_weight=dense_weight,
                bm25_weight=bm25_weight,
                top_n=candidate_k,
            )

        t_rerank = time.perf_counter()
        final_results, reranker_applied = self.reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=n_results,
            force=use_reranker,
        )
        rerank_latency_ms = round((time.perf_counter() - t_rerank) * 1000, 3)
        total_latency_ms = round((time.perf_counter() - total_start) * 1000, 3)

        top_k_scores = [
            {
                "id": item.get("id", ""),
                "score": item.get("score", 0.0),
                "rrf_score": item.get("rrf_score"),
                "similarity_score": item.get("similarity_score"),
                "bm25_score": item.get("bm25_score"),
                "rerank_score": item.get("rerank_score"),
            }
            for item in final_results
        ]

        metrics = {
            "query": query[:120],
            "mode": active_mode,
            "reranker_applied": reranker_applied,
            "dense_candidates": len(dense_results),
            "bm25_candidates": len(bm25_results),
            "returned_count": len(final_results),
            "latency_ms": total_latency_ms,
            "dense_latency_ms": dense_latency_ms,
            "bm25_latency_ms": bm25_latency_ms,
            "rerank_latency_ms": rerank_latency_ms,
            "top_k_scores": top_k_scores,
        }
        self.last_metrics = metrics

        logger.info(
            "Retrieval completed | mode=%s reranker=%s latency_ms=%.2f dense=%d bm25=%d top_scores=%s",
            active_mode,
            reranker_applied,
            total_latency_ms,
            len(dense_results),
            len(bm25_results),
            [round(float(s["score"]), 4) for s in top_k_scores],
        )

        return {"results": final_results, "metrics": metrics}

    def retrieve(
        self,
        query: str,
        n_results: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
        mode: Optional[str] = None,
        use_reranker: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Run retrieval and return the ranked list of result dictionaries."""
        return self.retrieve_with_metrics(
            query=query,
            n_results=n_results,
            filter_metadata=filter_metadata,
            mode=mode,
            use_reranker=use_reranker,
        )["results"]
