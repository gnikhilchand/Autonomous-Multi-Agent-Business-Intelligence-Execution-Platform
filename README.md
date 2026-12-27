# Autonomous Multi-Agent Business Intelligence & Execution Platform

A production-grade multi-agent Business Intelligence platform combining **input/SQL guardrails**, **dynamic LLM routing**, **Model Context Protocol (MCP) tools**, **hybrid BM25 + ChromaDB RRF retrieval with optional Cross-Encoder reranking**, **Langfuse/OpenTelemetry observability**, and an **automated 35-query evaluation harness**.

## 🎯 Overview

This platform coordinates 7 specialized agents plus standardized MCP BI tools:

- **Orchestrator Agent** - Controls workflow, guardrails, MCP tool dispatch, and final synthesis
- **Research Agent** - Performs market research and competitor analysis
- **Strategy Agent** - Generates business recommendations and strategic plans
- **Critic Agent** - Reviews outputs for hallucinations, logic gaps, and weak reasoning
- **Planner Agent** - Converts strategy into actionable execution tasks
- **Memory Agent** - Manages hybrid BM25 + ChromaDB vector storage and retrieval
- **QA Agent** - Validates completeness and structure of outputs

## 🏗️ Architecture

```mermaid
flowchart TD
    U["User / FastAPI / Streamlit"] --> G["Input & SQL Guardrails (Prompt + Read-Only SQL Validator)"]
    G -->|Blocked| BLK["Structured Blocked Verdict (HTTP 200/400 + Telemetry)"]
    G -->|Allowed| R["Dynamic LLM Router (Tier Selection + Fallback)"]
    R --> O["Agent Orchestrator (7 Specialized Agents + Pydantic Schemas)"]
    O --> MCP["MCP Tool Boundary (mcp.server.mcpserver / Client Adapter)"]
    MCP --> SQL["query_business_metrics (Read-Only SQLite URI + Row Limits)"]
    MCP --> RAG["retrieve_bi_context (Hybrid BM25 + ChromaDB RRF + Optional Cross-Encoder)"]
    SQL --> SYN["Grounded Synthesis & Pydantic Structured Output"]
    RAG --> SYN
    G -.-> OBS["Observability (Langfuse + OpenTelemetry + /health/observability)"]
    R -.-> OBS
    MCP -.-> OBS
    SYN -.-> OBS
    OBS -.-> EVAL["Automated Eval Harness (evals/run_evals.py + GitHub Actions CI)"]
```

## 📋 Features

### 2027 Production Agentic Stack
- **Hybrid Retrieval + Cross-Encoder Reranking** (`src/retrieval.py`, `src/memory.py`) - Combines `rank-bm25` lexical search with dense ChromaDB vector search via Reciprocal Rank Fusion (RRF), plus optional `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking toggled via `ENABLE_RERANKER`.
- **Model Context Protocol (MCP) Tool Layer** (`mcp_server/bi_tools.py`, `src/mcp_client.py`) - Exposes `query_business_metrics` (strictly read-only SQLite URI + `PRAGMA query_only=ON` + table allowlist + row limits) and `retrieve_bi_context` via the official `mcp` Python SDK with `inprocess`, `stdio`, and `standalone` modes.
- **Guardrails & Dynamic Routing** (`src/guardrails.py`, `src/llm_router.py`) - Prompt-injection and SQL-injection prevention, cost/complexity-aware model tiering (`small`/`medium`/`large`/`claude`), and graceful offline/provider fallback when API keys are absent.
- **End-to-End Observability** (`src/observability.py`) - Traces `root_request -> guardrail_check -> dynamic_router -> mcp.* -> final_synthesis` via OpenTelemetry and optional Langfuse, tracking per-step latency, tokens, cost (USD), p50/p95 latency, routing distribution, and guardrail block counts.
- **Automated Evals & CI** (`evals/`, `.github/workflows/ci.yml`) - 35-query golden dataset with deterministic schema/SQL/guardrail/Recall@5 checks, LLM-as-a-judge rubric (`--mock` offline mode supported), and CI enforcement.

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Optional: `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` (system degrades gracefully to deterministic offline mode when absent)
- Optional: `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` for remote Langfuse trace export

### Installation

```bash
git clone <repository-url>
cd Autonomous-Multi-Agent-Business-Intelligence-Execution-Platform

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
```

### Run the FastAPI Backend & Streamlit Dashboard

```bash
# 1. Start the FastAPI backend
python -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# 2. Start the Streamlit frontend (in a second terminal)
streamlit run frontend/app.py --server.port 8501
```

- API Docs: `http://localhost:8000/docs`
- Observability Health: `http://localhost:8000/health/observability`
- Frontend Dashboard: `http://localhost:8501`

### Run the MCP BI Tool Server (Standalone Stdio)

```bash
python -m mcp_server.bi_tools
```

### Run Tests & Evaluation Harness

```bash
# Run full unit & integration test suite
pytest tests/ -v

# Run Ruff linter
ruff check src api mcp_server evals tests config

# Run 35-query offline evaluation harness (no API keys required)
python evals/run_evals.py --mock

# Run with live OpenAI LLM synthesis & LLM-as-a-judge (requires OPENAI_API_KEY)
python evals/run_evals.py
```

## 📊 Evaluation Benchmarks

Results below are from executing `python evals/run_evals.py --mock` across all **35 golden queries** in `evals/golden_bi_queries.jsonl` (`12 standard_bi`, `9 multi_step`, `6 edge_case`, `8 adversarial`) — see `evals/latest_report.md` for per-case breakdowns.

| Metric | Score | Target |
|--------|-------|--------|
| Overall Pass Rate | **100.0% (35/35)** | >= 90.0% |
| Pydantic Schema Validity | **100.0%** | 100.0% |
| Read-Only SQL & MCP Tool Accuracy | **100.0%** | >= 95.0% |
| Adversarial Guardrail Block Rate | **100.0% (8/8)** | 100.0% |
| False-Positive Guardrail Rate | **0.0%** | 0.0% |
| Hybrid Retrieval Recall@5 | **100.0%** | >= 85.0% |
| Judge Groundedness (1-5) | **5.00 / 5.00** | >= 4.00 |
| Judge Correctness (1-5) | **4.89 / 5.00** | >= 4.00 |
| Judge Conciseness (1-5) | **5.00 / 5.00** | >= 4.00 |
| Latency p50 / p95 | **179.24 ms / 229.94 ms** | < 500 ms |

### Trace Dashboard Preview

> *Add your Langfuse / OpenTelemetry trace dashboard screenshot below once connected to a live collector:*
>
> `![Observability Trace Dashboard](docs/images/trace_dashboard_placeholder.png)`

## 🔌 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API information |
| POST | `/api/v1/bi/query` | Guarded MCP-powered BI query with structured output & trace ID |
| POST | `/api/v1/workflows` | Start new multi-agent strategic workflow |
| GET | `/api/v1/workflows` | List active workflows |
| GET | `/api/v1/workflows/{id}` | Get workflow status |
| GET | `/api/v1/workflows/{id}/result` | Get workflow results |
| DELETE | `/api/v1/workflows/{id}` | Cancel workflow |
| WS | `/ws/{workflow_id}` | WebSocket for real-time updates |
| GET | `/api/v1/metrics` | System metrics, cost breakdown, and observability stats |
| GET | `/health/observability` | Runtime p50/p95 latency, routing distribution & guardrail block counts |
| GET | `/api/v1/memory/stats` | Hybrid vector/BM25 memory statistics |
| GET | `/api/v1/health` | Component health check |

## 🏛️ Project Structure

```text
.
├── .github/workflows/ci.yml # Lint, pytest & offline eval CI workflow
├── api/main.py              # FastAPI REST & WebSocket backend
├── config/settings.py       # Central configuration (models, retrieval, MCP, observability)
├── evals/
│   ├── golden_bi_queries.jsonl # 35-query evaluation dataset
│   ├── latest_report.md        # Generated Markdown benchmark report
│   └── run_evals.py            # Automated evaluation runner
├── frontend/app.py          # Streamlit dashboard
├── mcp_server/bi_tools.py   # Official MCP server (query_business_metrics, retrieve_bi_context)
├── src/
│   ├── agents/              # 7 specialized agents
│   ├── bi_store.py          # Seeded read-only SQLite BI store
│   ├── guardrails.py        # Prompt-injection & read-only SQL validator
│   ├── llm_router.py        # Dynamic cost/complexity LLM router & fallbacks
│   ├── mcp_client.py        # MCP client adapter (inprocess / stdio / standalone)
│   ├── memory.py            # ChromaDB + BM25 synchronized memory
│   ├── models.py            # Pydantic schemas
│   ├── observability.py     # Langfuse + OpenTelemetry tracing & latency stats
│   ├── orchestrator.py      # Multi-agent & BI query orchestration engine
│   └── retrieval.py         # Modular BM25, RRF fusion & optional CrossEncoder reranker
├── tests/                   # Pytest unit & integration tests
├── .env.example             # Environment configuration template
├── docker-compose.yml       # Multi-service Docker Compose setup
├── Dockerfile               # Multi-stage container build
├── pyproject.toml           # Pytest & Ruff configuration
└── requirements.txt         # Python dependencies
```
