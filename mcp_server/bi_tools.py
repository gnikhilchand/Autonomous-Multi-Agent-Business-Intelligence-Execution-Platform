"""
Model Context Protocol (MCP) Server exposing Business Intelligence tools.

Uses the official Python `mcp` SDK (`MCPServer`) to standardize tool boundaries:
1. `query_business_metrics`: Strictly read-only SQL/data query execution with
   Pydantic schema validation, table allowlisting, and bounded row limits.
2. `retrieve_bi_context`: Calls the upgraded hybrid retrieval (BM25 + dense
   ChromaDB RRF) and optional Cross-Encoder reranking pipeline.
"""
from __future__ import annotations

import logging
from typing import Optional

from mcp.server.mcpserver import MCPServer

from src.bi_store import bi_store
from src.memory import vector_memory
from src.models import (
    QueryBusinessMetricsInput,
    QueryBusinessMetricsOutput,
    RetrieveBIContextInput,
    RetrieveBIContextOutput,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)

mcp = MCPServer(
    name="bi-execution-tools",
    version="2.0.0",
    instructions=(
        "Read-only Business Intelligence tools for querying structured KPI SQL tables "
        "and retrieving hybrid RAG strategic/market context."
    ),
)


def execute_query_business_metrics(
    sql: str, max_rows: int = 50
) -> QueryBusinessMetricsOutput:
    """Core implementation for `query_business_metrics` with Pydantic validation."""
    try:
        validated = QueryBusinessMetricsInput(sql=sql, max_rows=max_rows)
    except Exception as exc:
        return QueryBusinessMetricsOutput(success=False, error=f"Invalid tool input: {exc}")

    return bi_store.execute_readonly_sql(validated.sql, max_rows=validated.max_rows)


def execute_retrieve_bi_context(
    query: str,
    top_k: int = 5,
    workflow_id: Optional[str] = None,
    mode: str = "hybrid",
    use_reranker: Optional[bool] = None,
) -> RetrieveBIContextOutput:
    """Core implementation for `retrieve_bi_context` backed by HybridRetriever."""
    try:
        validated = RetrieveBIContextInput(
            query=query,
            top_k=top_k,
            workflow_id=workflow_id,
            mode=mode,  # type: ignore[arg-type]
            use_reranker=use_reranker,
        )
    except Exception as exc:
        return RetrieveBIContextOutput(
            success=False,
            query=query,
            error=f"Invalid tool input: {exc}",
        )

    filter_metadata = {"workflow_id": validated.workflow_id} if validated.workflow_id else None
    try:
        outcome = vector_memory._retriever.retrieve_with_metrics(
            query=validated.query,
            n_results=validated.top_k,
            filter_metadata=filter_metadata,
            mode=validated.mode,
            use_reranker=validated.use_reranker,
        )
        vector_memory.last_retrieval_metrics = outcome["metrics"]
        chunks = [
            RetrievedChunk(
                id=str(item.get("id", "")),
                content=item.get("content", ""),
                score=float(item.get("score", 0.0)),
                similarity_score=item.get("similarity_score"),
                bm25_score=item.get("bm25_score"),
                rrf_score=item.get("rrf_score"),
                rerank_score=item.get("rerank_score"),
                retrieval_method=item.get("retrieval_method", validated.mode),
                metadata=item.get("metadata", {}),
            )
            for item in outcome["results"]
        ]
        metrics = outcome["metrics"]
        return RetrieveBIContextOutput(
            success=True,
            query=validated.query,
            mode=metrics.get("mode", validated.mode),
            reranker_applied=bool(metrics.get("reranker_applied", False)),
            latency_ms=float(metrics.get("latency_ms", 0.0)),
            results=chunks,
        )
    except Exception as exc:
        logger.exception("retrieve_bi_context failed")
        return RetrieveBIContextOutput(
            success=False,
            query=validated.query,
            mode=validated.mode,
            error=str(exc),
        )


@mcp.tool(
    name="query_business_metrics",
    description=(
        "Execute a strictly read-only SQL SELECT/WITH query against BI tables "
        "(revenue_metrics, customer_cohorts, channel_performance, bi_kpis) with bounded row limits."
    ),
    structured_output=True,
)
def query_business_metrics(sql: str, max_rows: int = 50) -> QueryBusinessMetricsOutput:
    """MCP tool: strictly read-only SQL query execution."""
    return execute_query_business_metrics(sql=sql, max_rows=max_rows)


@mcp.tool(
    name="retrieve_bi_context",
    description=(
        "Retrieve relevant BI documents and workflow memory using hybrid BM25 + dense "
        "ChromaDB vector search with Reciprocal Rank Fusion and optional Cross-Encoder reranking."
    ),
    structured_output=True,
)
def retrieve_bi_context(
    query: str,
    top_k: int = 5,
    workflow_id: Optional[str] = None,
    mode: str = "hybrid",
    use_reranker: Optional[bool] = None,
) -> RetrieveBIContextOutput:
    """MCP tool: hybrid retrieval + optional cross-encoder reranking."""
    return execute_retrieve_bi_context(
        query=query,
        top_k=top_k,
        workflow_id=workflow_id,
        mode=mode,
        use_reranker=use_reranker,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
