"""
Phase 4 Tests: Golden Eval Dataset & Offline Evaluation Harness.
"""
from pathlib import Path

import pytest

from evals.run_evals import load_dataset, run_evaluation


def test_golden_dataset_has_35_balanced_cases():
    cases = load_dataset(Path("evals/golden_bi_queries.jsonl"))
    assert len(cases) == 35
    categories = {c["category"] for c in cases}
    assert categories == {"standard_bi", "multi_step", "edge_case", "adversarial"}


@pytest.mark.asyncio
async def test_offline_eval_harness_passes(tmp_path):
    md_out = tmp_path / "report.md"
    json_out = tmp_path / "report.json"

    summary = await run_evaluation(
        dataset_path=Path("evals/golden_bi_queries.jsonl"),
        mock=True,
        top_k=5,
        output_md=md_out,
        output_json=json_out,
    )

    assert summary["total_cases"] == 35
    assert summary["schema_validity_rate"] == 1.0
    assert summary["guardrail_block_rate"] == 1.0
    assert summary["false_positive_block_rate"] == 0.0
    assert summary["overall_pass_rate"] >= 0.90
    assert md_out.exists()
    assert json_out.exists()
