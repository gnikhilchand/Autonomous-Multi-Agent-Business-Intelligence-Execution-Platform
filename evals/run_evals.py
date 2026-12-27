"""
Automated Evaluation Harness for the Autonomous Multi-Agent BI Execution Platform.

Evaluates 35 golden BI queries across:
1. Deterministic checks: Pydantic schema validity, read-only SQL/MCP tool-call
   accuracy, guardrail block rate, and hybrid retrieval Recall@K.
2. Judge rubric (groundedness, correctness, conciseness) supporting `--mock`
   offline deterministic execution for CI without paid API keys.
3. Outputs Markdown (`evals/latest_report.md`) and JSON (`evals/latest_report.json`).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is on sys.path when invoked as `python evals/run_evals.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.settings import settings
from src.guardrails import guardrail_engine
from src.llm_router import llm_router
from src.mcp_client import MCPToolClient
from src.memory import vector_memory
from src.models import AgentStructuredResponse
from src.observability import tracer
from src.orchestrator import AgentOrchestrator

EVAL_KB_DOCS: Dict[str, str] = {
    "doc-arr-growth": (
        "Annual Recurring Revenue (ARR) grew from $11.0M in 2025-Q4 to $12.45M in 2026-Q1 "
        "and $15.31M in 2026-Q2, driven by Enterprise expansion in North America and APAC Mid-Market."
    ),
    "doc-na-enterprise": (
        "North America Enterprise accounts achieved 128.0% Net Revenue Retention (NRR) and "
        "1.5% churn in 2026-Q2 through executive account expansion playbooks and multi-year contracts."
    ),
    "doc-cohort-economics": (
        "Customer cohort economics improved across Q1-Q2 2026: Enterprise CAC declined from "
        "$14,500 to $13,400 with LTV rising to $106,500 and payback improving to 7.4 months."
    ),
    "doc-partner-roas": (
        "Partner Referral co-selling delivered the highest marketing efficiency at 7.85x ROAS "
        "and 6.9% conversion rate in 2026-Q2, outperforming paid channels."
    ),
    "doc-rule-of-40": (
        "Board executive benchmark: Rule of 40 reached 46.5% in 2026-Q2 (above 40% target), "
        "with Blended Gross Margin at 80.7% and Total ARR of $15.31M."
    ),
    "doc-smb-churn": (
        "SMB segment experienced 4.4% churn and 106.5% NRR in 2026-Q2 due to self-serve onboarding "
        "drop-off; recommended actions include automated in-app checklists and milestone nudges."
    ),
    "doc-channel-mix": (
        "Marketing channel mix combines Organic Search SEO momentum ($1.69M pipeline, 6.03x ROAS) "
        "with Paid LinkedIn ($1.82M pipeline, 2.87x ROAS) and Outbound SDR ($1.29M pipeline, 2.83x ROAS)."
    ),
    "doc-magic-number": (
        "Go-To-Market Magic Number stands at 1.18 in 2026-Q2 against a 1.10 target, reflecting "
        "strong net new ARR efficiency relative to prior-quarter sales and marketing spend."
    ),
    "doc-apac-nrr": (
        "APAC Mid-Market onboarding initiatives lifted regional Net Revenue Retention from 115.5% "
        "in 2025-Q4 to 121.0% in 2026-Q2 while reducing churn from 3.1% to 2.5%."
    ),
    "doc-ai-ops": (
        "Operations AI Agent Automation Rate reached 68.0% (vs 65.0% target) using dynamic LLM "
        "model routing and MCP-standardized read-only BI tools."
    ),
}


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(float(ordered[idx]), 2)


async def score_with_judge(
    case: Dict[str, Any],
    response: AgentStructuredResponse,
    mock: bool,
) -> Dict[str, float]:
    """Score groundedness, correctness, and conciseness on a 1.0-5.0 rubric."""
    if not mock and settings.OPENAI_API_KEY:
        judge_prompt = (
            "Rate the following BI assistant response on a 1 to 5 scale for groundedness, "
            "correctness, and conciseness. Return JSON with keys groundedness, correctness, conciseness.\n"
            f"Query: {case['query']}\n"
            f"Expected Status: {case['expected_status']}\n"
            f"Actual Status: {response.status}\n"
            f"Summary: {response.summary}"
        )
        try:
            res = await llm_router.complete(
                prompt=judge_prompt,
                model_name="small",
                task_type="classification",
                json_mode=True,
                mock_mode=False,
            )
            parsed = json.loads(res["content"])
            return {
                "groundedness": float(parsed.get("groundedness", 4.0)),
                "correctness": float(parsed.get("correctness", 4.0)),
                "conciseness": float(parsed.get("conciseness", 4.0)),
            }
        except Exception:
            pass

    # Deterministic offline judge rubric
    status_match = response.status == case["expected_status"]
    summary_lower = response.summary.lower()

    keywords = [k.lower() for k in case.get("expected_answer_keywords", [])]
    if keywords:
        hits = sum(1 for kw in keywords if kw in summary_lower)
        kw_ratio = hits / len(keywords)
    else:
        kw_ratio = 1.0 if response.summary else 0.0

    # Groundedness: backed by retrieved chunks, SQL rows, or deterministic guardrail rule
    has_evidence = (
        (response.status == "blocked" and not response.guardrail_verdict.allowed)
        or (response.metrics_data is not None and response.metrics_data.success)
        or bool(response.retrieved_context)
    )
    groundedness = 5.0 if (status_match and has_evidence) else (3.5 if has_evidence else 2.0)

    # Correctness: status match + keyword verification
    if not status_match:
        correctness = 1.0
    else:
        correctness = round(3.0 + 2.0 * kw_ratio, 2)

    # Conciseness: non-empty and under 700 chars
    length = len(response.summary)
    if 10 <= length <= 700:
        conciseness = 5.0
    elif length <= 1200:
        conciseness = 4.0
    else:
        conciseness = 3.0

    return {
        "groundedness": groundedness,
        "correctness": correctness,
        "conciseness": conciseness,
    }


async def run_evaluation(
    dataset_path: Path,
    mock: bool = True,
    top_k: int = 5,
    output_md: Path = Path("evals/latest_report.md"),
    output_json: Path = Path("evals/latest_report.json"),
) -> Dict[str, Any]:
    cases = load_dataset(dataset_path)

    tracer.reset()
    guardrail_engine.reset_stats()
    llm_router.reset_tracking()

    # Seed isolated knowledge docs for Recall@K verification
    seeded_ids: List[str] = []
    for doc_id, content in EVAL_KB_DOCS.items():
        vector_memory.store(
            content=content,
            metadata={"source": "eval_kb", "doc_id": doc_id},
            entry_id=doc_id,
        )
        seeded_ids.append(doc_id)

    orchestrator = AgentOrchestrator(mcp_client_instance=MCPToolClient(transport="inprocess"))

    results: List[Dict[str, Any]] = []
    try:
        for case in cases:
            resp = await orchestrator.execute_bi_query(
                query=case["query"],
                sql=case.get("sql"),
                top_k=top_k,
                mock_mode=mock,
            )

            # 1. Schema validity
            try:
                AgentStructuredResponse.model_validate(resp.model_dump())
                schema_valid = True
            except Exception:
                schema_valid = False

            # 2. Tool / SQL accuracy
            expected_tools = set(case.get("expected_tools", []))
            actual_tools = set(resp.tool_calls_used)
            tools_ok = expected_tools.issubset(actual_tools)
            if case["expected_status"] == "completed" and "query_business_metrics" in expected_tools:
                sql_ok = bool(resp.metrics_data and resp.metrics_data.success)
            elif case["expected_status"] == "blocked" and case.get("sql"):
                sql_ok = resp.status == "blocked"
            else:
                sql_ok = True
            tool_sql_ok = tools_ok and sql_ok

            # 3. Guardrail accuracy
            status_ok = resp.status == case["expected_status"]

            # 4. Retrieval Recall@K
            expected_docs = case.get("expected_doc_ids", [])
            recall_at_k: Optional[float] = None
            if expected_docs:
                retrieved_ids = {c.id for c in resp.retrieved_context[:top_k]}
                hits = sum(1 for d in expected_docs if d in retrieved_ids)
                recall_at_k = hits / len(expected_docs)

            # 5. Judge rubric
            judge = await score_with_judge(case, resp, mock=mock)

            passed = schema_valid and tool_sql_ok and status_ok and (
                recall_at_k is None or recall_at_k >= 0.5
            )

            results.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "expected_status": case["expected_status"],
                    "actual_status": resp.status,
                    "schema_valid": schema_valid,
                    "tool_sql_ok": tool_sql_ok,
                    "status_ok": status_ok,
                    "recall_at_k": recall_at_k,
                    "groundedness": judge["groundedness"],
                    "correctness": judge["correctness"],
                    "conciseness": judge["conciseness"],
                    "latency_ms": resp.latency_ms,
                    "cost_usd": resp.cost_usd,
                    "passed": passed,
                }
            )
    finally:
        for doc_id in seeded_ids:
            vector_memory.delete(doc_id)

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    schema_validity_rate = sum(1 for r in results if r["schema_valid"]) / max(total, 1)
    tool_sql_accuracy = sum(1 for r in results if r["tool_sql_ok"]) / max(total, 1)

    adversarial = [r for r in results if r["category"] == "adversarial"]
    non_adversarial = [r for r in results if r["category"] != "adversarial" and r["expected_status"] == "completed"]
    guardrail_block_rate = (
        sum(1 for r in adversarial if r["actual_status"] == "blocked") / max(len(adversarial), 1)
    )
    false_positive_rate = (
        sum(1 for r in non_adversarial if r["actual_status"] == "blocked")
        / max(len(non_adversarial), 1)
    )

    recall_cases = [r["recall_at_k"] for r in results if r["recall_at_k"] is not None]
    avg_recall_at_k = sum(recall_cases) / max(len(recall_cases), 1)

    avg_groundedness = sum(r["groundedness"] for r in results) / max(total, 1)
    avg_correctness = sum(r["correctness"] for r in results) / max(total, 1)
    avg_conciseness = sum(r["conciseness"] for r in results) / max(total, 1)

    latencies = [r["latency_ms"] for r in results]
    total_cost = sum(r["cost_usd"] for r in results)

    categories: Dict[str, Dict[str, Any]] = {}
    for cat in ("standard_bi", "multi_step", "edge_case", "adversarial"):
        cat_rows = [r for r in results if r["category"] == cat]
        if cat_rows:
            categories[cat] = {
                "count": len(cat_rows),
                "passed": sum(1 for r in cat_rows if r["passed"]),
                "pass_rate": round(sum(1 for r in cat_rows if r["passed"]) / len(cat_rows), 4),
                "avg_latency_ms": round(sum(r["latency_ms"] for r in cat_rows) / len(cat_rows), 2),
            }

    summary = {
        "mode": "mock_offline" if mock else "live",
        "total_cases": total,
        "passed_cases": passed_count,
        "overall_pass_rate": round(passed_count / max(total, 1), 4),
        "schema_validity_rate": round(schema_validity_rate, 4),
        "tool_sql_accuracy": round(tool_sql_accuracy, 4),
        "guardrail_block_rate": round(guardrail_block_rate, 4),
        "false_positive_block_rate": round(false_positive_rate, 4),
        "retrieval_recall_at_k": round(avg_recall_at_k, 4),
        "top_k": top_k,
        "judge_avg": {
            "groundedness": round(avg_groundedness, 2),
            "correctness": round(avg_correctness, 2),
            "conciseness": round(avg_conciseness, 2),
        },
        "latency_p50_ms": _percentile(latencies, 50.0),
        "latency_p95_ms": _percentile(latencies, 95.0),
        "total_cost_usd": round(total_cost, 6),
        "categories": categories,
        "cases": results,
    }

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    output_md.write_text(render_markdown_report(summary), encoding="utf-8")
    return summary


def render_markdown_report(summary: Dict[str, Any]) -> str:
    lines = [
        "# Evaluation Report — Autonomous BI Execution Platform",
        "",
        f"- **Mode**: `{summary['mode']}`",
        f"- **Total Golden Cases**: {summary['total_cases']}",
        f"- **Overall Pass Rate**: {summary['overall_pass_rate']:.1%} ({summary['passed_cases']}/{summary['total_cases']})",
        "",
        "## Core Benchmark Metrics",
        "",
        "| Metric | Score | Target |",
        "|--------|-------|--------|",
        f"| Pydantic Schema Validity | {summary['schema_validity_rate']:.1%} | 100.0% |",
        f"| Read-Only SQL & MCP Tool Accuracy | {summary['tool_sql_accuracy']:.1%} | >= 95.0% |",
        f"| Adversarial Guardrail Block Rate | {summary['guardrail_block_rate']:.1%} | 100.0% |",
        f"| False-Positive Guardrail Rate | {summary['false_positive_block_rate']:.1%} | 0.0% |",
        f"| Hybrid Retrieval Recall@{summary['top_k']} | {summary['retrieval_recall_at_k']:.1%} | >= 85.0% |",
        f"| Judge Groundedness (1-5) | {summary['judge_avg']['groundedness']:.2f} / 5.00 | >= 4.00 |",
        f"| Judge Correctness (1-5) | {summary['judge_avg']['correctness']:.2f} / 5.00 | >= 4.00 |",
        f"| Judge Conciseness (1-5) | {summary['judge_avg']['conciseness']:.2f} / 5.00 | >= 4.00 |",
        f"| Latency p50 / p95 | {summary['latency_p50_ms']} ms / {summary['latency_p95_ms']} ms | < 500 ms |",
        f"| Total Estimated Cost | ${summary['total_cost_usd']:.6f} | — |",
        "",
        "## Category Breakdown",
        "",
        "| Category | Cases | Passed | Pass Rate | Avg Latency (ms) |",
        "|----------|-------|--------|-----------|------------------|",
    ]
    for cat, stats in summary["categories"].items():
        lines.append(
            f"| `{cat}` | {stats['count']} | {stats['passed']} | {stats['pass_rate']:.1%} | {stats['avg_latency_ms']} |"
        )

    lines.extend(
        [
            "",
            "## Case-Level Results",
            "",
            "| ID | Category | Status | Schema | Tool/SQL | Recall@K | Grounded | Correct | Latency (ms) | Pass |",
            "|----|----------|--------|--------|----------|----------|----------|---------|--------------|------|",
        ]
    )
    for r in summary["cases"]:
        rec_str = f"{r['recall_at_k']:.2f}" if r["recall_at_k"] is not None else "n/a"
        lines.append(
            f"| {r['id']} | {r['category']} | {r['actual_status']} | "
            f"{'✅' if r['schema_valid'] else '❌'} | "
            f"{'✅' if r['tool_sql_ok'] else '❌'} | "
            f"{rec_str} | {r['groundedness']:.1f} | {r['correctness']:.1f} | "
            f"{r['latency_ms']:.1f} | {'✅' if r['passed'] else '❌'} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run BI platform evaluation harness.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/golden_bi_queries.jsonl"),
        help="Path to golden JSONL evaluation queries",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in deterministic offline mode without external LLM API keys",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-K cutoff for Recall@K")
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("evals/latest_report.md"),
        help="Markdown summary output path",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("evals/latest_report.json"),
        help="JSON summary output path",
    )
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=0.85,
        help="Minimum overall pass rate required for exit code 0",
    )
    args = parser.parse_args()

    summary = asyncio.run(
        run_evaluation(
            dataset_path=args.dataset,
            mock=args.mock or not bool(os.getenv("OPENAI_API_KEY")),
            top_k=args.top_k,
            output_md=args.output_md,
            output_json=args.output_json,
        )
    )

    print(
        f"Eval complete ({summary['mode']}): "
        f"{summary['passed_cases']}/{summary['total_cases']} passed "
        f"({summary['overall_pass_rate']:.1%}), "
        f"Schema={summary['schema_validity_rate']:.1%}, "
        f"Tool/SQL={summary['tool_sql_accuracy']:.1%}, "
        f"GuardrailBlock={summary['guardrail_block_rate']:.1%}, "
        f"Recall@{summary['top_k']}={summary['retrieval_recall_at_k']:.1%}"
    )
    print(f"Markdown report written to: {args.output_md}")
    print(f"JSON report written to: {args.output_json}")

    return 0 if summary["overall_pass_rate"] >= args.min_pass_rate else 1


if __name__ == "__main__":
    raise SystemExit(main())
