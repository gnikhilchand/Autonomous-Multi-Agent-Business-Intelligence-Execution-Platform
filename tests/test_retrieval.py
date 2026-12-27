"""
Phase 1 Tests: Hybrid Retrieval (BM25 + Dense ChromaDB via RRF) and Cross-Encoder Reranking.
"""
import logging
import tempfile

from src.memory import VectorMemory
from src.retrieval import (
    BM25Index,
    CrossEncoderReranker,
    reciprocal_rank_fusion,
)


class TestBM25Index:
    def test_bm25_exact_and_lexical_search(self):
        idx = BM25Index()
        idx.add_document("doc1", "Q4 ARR reached 12.4M USD with 118% net dollar retention", {"category": "finance"})
        idx.add_document("doc2", "Marketing CAC payback improved to 7.2 months in EMEA", {"category": "growth"})
        idx.add_document("doc3", "Enterprise churn dropped to 2.1% after onboarding redesign", {"category": "retention"})

        results = idx.search("ARR net dollar retention", n_results=2)
        assert len(results) >= 1
        assert results[0]["id"] == "doc1"
        assert results[0]["bm25_score"] > 0

    def test_bm25_metadata_filtering_and_deletion(self):
        idx = BM25Index()
        idx.add_document("doc1", "SaaS revenue growth metrics", {"workflow_id": "wf-1"})
        idx.add_document("doc2", "SaaS revenue churn metrics", {"workflow_id": "wf-2"})

        filtered = idx.search("SaaS revenue", n_results=5, filter_metadata={"workflow_id": "wf-2"})
        assert len(filtered) == 1
        assert filtered[0]["id"] == "doc2"

        idx.remove_document("doc2")
        assert len(idx) == 1
        assert idx.search("SaaS revenue", n_results=5, filter_metadata={"workflow_id": "wf-2"}) == []


class TestReciprocalRankFusion:
    def test_rrf_combines_dense_and_bm25_ranks(self):
        dense = [
            {"id": "d1", "content": "General growth doc", "similarity_score": 0.91},
            {"id": "d2", "content": "Specific Q4 ARR report", "similarity_score": 0.85},
        ]
        bm25 = [
            {"id": "d2", "content": "Specific Q4 ARR report", "bm25_score": 4.2},
            {"id": "d3", "content": "Q4 ARR notes", "bm25_score": 2.1},
        ]

        fused = reciprocal_rank_fusion(dense, bm25, k=60, dense_weight=0.5, bm25_weight=0.5, top_n=3)
        assert len(fused) == 3
        # d2 appears in both lists so it must rank first
        assert fused[0]["id"] == "d2"
        assert fused[0]["dense_rank"] == 2
        assert fused[0]["bm25_rank"] == 1
        assert fused[0]["retrieval_method"] == "hybrid_rrf"


class TestCrossEncoderReranker:
    def test_reranker_disabled_preserves_order(self):
        reranker = CrossEncoderReranker(enabled=False)
        candidates = [
            {"id": "a", "content": "first", "score": 0.5},
            {"id": "b", "content": "second", "score": 0.4},
        ]
        out, applied = reranker.rerank("query", candidates, top_k=2)
        assert applied is False
        assert [d["id"] for d in out] == ["a", "b"]

    def test_reranker_enabled_with_injected_scorer(self):
        # Give higher score to second doc
        reranker = CrossEncoderReranker(
            enabled=True,
            scorer=lambda pairs: [0.12 if "first" in p[1] else 0.94 for p in pairs],
        )
        candidates = [
            {"id": "a", "content": "first document", "score": 0.5},
            {"id": "b", "content": "second document", "score": 0.4},
        ]
        out, applied = reranker.rerank("query", candidates, top_k=2)
        assert applied is True
        assert [d["id"] for d in out] == ["b", "a"]
        assert out[0]["rerank_score"] == 0.94
        assert out[0]["retrieval_method"] == "hybrid_rrf+cross_encoder"

    def test_reranker_graceful_fallback_on_scorer_error(self):
        def broken_scorer(_pairs):
            raise RuntimeError("Out of memory")

        reranker = CrossEncoderReranker(enabled=True, scorer=broken_scorer)
        candidates = [{"id": "a", "content": "doc a", "score": 0.8}]
        out, applied = reranker.rerank("query", candidates, top_k=1)
        assert applied is False
        assert out[0]["id"] == "a"


class TestVectorMemoryHybridIntegration:
    def test_hybrid_search_and_telemetry_logging(self, caplog):
        with tempfile.TemporaryDirectory() as tmpdir:
            mem = VectorMemory(
                persist_directory=tmpdir,
                collection_name="hybrid_test_col",
                enable_reranker=False,
            )
            mem.store(
                "FinTech SKU-402 net revenue retention reached 124% in APAC.",
                metadata={"category": "kpi", "workflow_id": "wf-hybrid"},
                entry_id="kpi-1",
            )
            mem.store(
                "Cloud infrastructure spend fell 18% after Kubernetes autoscaling.",
                metadata={"category": "ops", "workflow_id": "wf-hybrid"},
                entry_id="ops-1",
            )

            with caplog.at_level(logging.INFO):
                outcome = mem.hybrid_search("SKU-402 net revenue retention", n_results=2)

            results = outcome["results"]
            metrics = outcome["metrics"]

            assert len(results) == 2
            assert results[0]["id"] == "kpi-1"
            assert results[0]["rrf_score"] > 0
            assert metrics["mode"] == "hybrid"
            assert metrics["latency_ms"] >= 0
            assert len(metrics["top_k_scores"]) == 2
            assert "Retrieval completed" in caplog.text

            stats = mem.get_stats()
            assert stats["bm25_entries"] == 2
            assert stats["retrieval_mode"] == "hybrid"
            assert stats["last_retrieval_metrics"]["returned_count"] == 2
            mem.clear()
