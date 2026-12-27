"""
Read-Only Business Intelligence Metrics SQLite Store.

Seeds realistic SaaS/FinTech BI tables (`revenue_metrics`, `customer_cohorts`,
`channel_performance`, `bi_kpis`) and executes strictly validated read-only SQL
queries with row limits and latency tracking.
"""
from __future__ import annotations

import os
import sqlite3
import time
from typing import Optional

from config.settings import settings
from src.guardrails import guardrail_engine
from src.models import QueryBusinessMetricsOutput

DEFAULT_BI_DB_PATH = os.getenv("BI_SQLITE_PATH", "./data/bi_metrics.db")


class ReadOnlyBIStore:
    """SQLite-backed BI analytics store enforcing read-only SQL execution."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or DEFAULT_BI_DB_PATH
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self._initialize_seed_data()

    def _initialize_seed_data(self) -> None:
        """Create and populate BI tables idempotently if empty."""
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS revenue_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    quarter TEXT NOT NULL,
                    region TEXT NOT NULL,
                    segment TEXT NOT NULL,
                    arr_usd REAL NOT NULL,
                    mrr_usd REAL NOT NULL,
                    net_revenue_retention_pct REAL NOT NULL,
                    gross_margin_pct REAL NOT NULL,
                    churn_rate_pct REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS customer_cohorts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cohort_month TEXT NOT NULL,
                    segment TEXT NOT NULL,
                    customers_acquired INTEGER NOT NULL,
                    cac_usd REAL NOT NULL,
                    ltv_usd REAL NOT NULL,
                    payback_months REAL NOT NULL,
                    active_rate_pct REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS channel_performance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    quarter TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    spend_usd REAL NOT NULL,
                    pipeline_usd REAL NOT NULL,
                    closed_won_usd REAL NOT NULL,
                    roas REAL NOT NULL,
                    conversion_rate_pct REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bi_kpis (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    metric_name TEXT NOT NULL,
                    period TEXT NOT NULL,
                    department TEXT NOT NULL,
                    value REAL NOT NULL,
                    unit TEXT NOT NULL,
                    target_value REAL NOT NULL
                );
                """
            )

            count = cur.execute("SELECT COUNT(*) FROM revenue_metrics").fetchone()[0]
            if count == 0:
                cur.executemany(
                    """
                    INSERT INTO revenue_metrics
                    (quarter, region, segment, arr_usd, mrr_usd, net_revenue_retention_pct, gross_margin_pct, churn_rate_pct)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        ("2025-Q4", "North America", "Enterprise", 6200000.0, 516666.67, 124.0, 81.5, 1.8),
                        ("2025-Q4", "Europe", "Enterprise", 2950000.0, 245833.33, 118.0, 79.2, 2.2),
                        ("2025-Q4", "APAC", "Mid-Market", 1850000.0, 154166.67, 115.5, 76.8, 3.1),
                        ("2026-Q1", "North America", "Enterprise", 6950000.0, 579166.67, 126.5, 82.4, 1.6),
                        ("2026-Q1", "Europe", "Enterprise", 3320000.0, 276666.67, 120.2, 80.1, 2.0),
                        ("2026-Q1", "APAC", "Mid-Market", 2180000.0, 181666.67, 119.0, 77.5, 2.8),
                        ("2026-Q2", "North America", "Enterprise", 7640000.0, 636666.67, 128.0, 83.0, 1.5),
                        ("2026-Q2", "Europe", "Enterprise", 3710000.0, 309166.67, 121.8, 80.6, 1.9),
                        ("2026-Q2", "APAC", "Mid-Market", 2540000.0, 211666.67, 121.0, 78.4, 2.5),
                        ("2026-Q2", "North America", "SMB", 1420000.0, 118333.33, 106.5, 73.2, 4.4),
                    ],
                )

                cur.executemany(
                    """
                    INSERT INTO customer_cohorts
                    (cohort_month, segment, customers_acquired, cac_usd, ltv_usd, payback_months, active_rate_pct)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        ("2026-01", "Enterprise", 28, 14500.0, 98000.0, 8.2, 96.4),
                        ("2026-01", "Mid-Market", 74, 4200.0, 26500.0, 6.8, 91.2),
                        ("2026-01", "SMB", 210, 850.0, 4100.0, 5.4, 83.5),
                        ("2026-02", "Enterprise", 32, 13900.0, 102000.0, 7.9, 97.1),
                        ("2026-02", "Mid-Market", 81, 3950.0, 27400.0, 6.5, 92.6),
                        ("2026-02", "SMB", 235, 810.0, 4250.0, 5.1, 85.1),
                        ("2026-03", "Enterprise", 36, 13400.0, 106500.0, 7.4, 98.0),
                        ("2026-03", "Mid-Market", 92, 3780.0, 28900.0, 6.1, 93.8),
                    ],
                )

                cur.executemany(
                    """
                    INSERT INTO channel_performance
                    (quarter, channel, spend_usd, pipeline_usd, closed_won_usd, roas, conversion_rate_pct)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        ("2026-Q1", "Organic Search", 95000.0, 1420000.0, 510000.0, 5.37, 4.8),
                        ("2026-Q1", "Paid LinkedIn", 180000.0, 1650000.0, 495000.0, 2.75, 2.9),
                        ("2026-Q1", "Partner Referral", 65000.0, 1180000.0, 470000.0, 7.23, 6.4),
                        ("2026-Q2", "Organic Search", 102000.0, 1690000.0, 615000.0, 6.03, 5.2),
                        ("2026-Q2", "Paid LinkedIn", 195000.0, 1820000.0, 560000.0, 2.87, 3.1),
                        ("2026-Q2", "Partner Referral", 72000.0, 1390000.0, 565000.0, 7.85, 6.9),
                        ("2026-Q2", "Outbound SDR", 145000.0, 1290000.0, 410000.0, 2.83, 2.4),
                    ],
                )

                cur.executemany(
                    """
                    INSERT INTO bi_kpis
                    (metric_name, period, department, value, unit, target_value)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        ("Total ARR", "2026-Q2", "Finance", 15310000.0, "USD", 15000000.0),
                        ("Blended Gross Margin", "2026-Q2", "Finance", 80.7, "percent", 80.0),
                        ("Net Dollar Retention", "2026-Q2", "Customer Success", 122.4, "percent", 120.0),
                        ("Magic Number", "2026-Q2", "Go-To-Market", 1.18, "ratio", 1.10),
                        ("Rule of 40", "2026-Q2", "Executive", 46.5, "percent", 40.0),
                        ("AI Agent Automation Rate", "2026-Q2", "Operations", 68.0, "percent", 65.0),
                    ],
                )
            conn.commit()

    def execute_readonly_sql(
        self, sql: str, max_rows: Optional[int] = None
    ) -> QueryBusinessMetricsOutput:
        """Validate and execute a strictly read-only SQL query against the BI store."""
        effective_max = max_rows or settings.MCP.get("max_rows", 50)
        is_valid, sanitized_sql, error = guardrail_engine.validate_readonly_sql(
            sql, max_rows=effective_max
        )
        if not is_valid:
            return QueryBusinessMetricsOutput(
                success=False,
                error=error or "SQL validation failed.",
                sanitized_sql=None,
            )

        start = time.perf_counter()
        try:
            # Open SQLite in read-only URI mode and enforce PRAGMA query_only=ON
            uri = f"file:{os.path.abspath(self.db_path)}?mode=ro"
            with sqlite3.connect(uri, uri=True) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only = ON")
                cursor = conn.execute(sanitized_sql)
                raw_rows = cursor.fetchmany(effective_max + 1)
                columns = [desc[0] for desc in (cursor.description or [])]

            truncated = len(raw_rows) > effective_max
            bounded_rows = raw_rows[:effective_max]
            rows = [dict(row) for row in bounded_rows]
            elapsed_ms = round((time.perf_counter() - start) * 1000, 3)

            return QueryBusinessMetricsOutput(
                success=True,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                truncated=truncated,
                execution_ms=elapsed_ms,
                sanitized_sql=sanitized_sql,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
            return QueryBusinessMetricsOutput(
                success=False,
                execution_ms=elapsed_ms,
                sanitized_sql=sanitized_sql,
                error=str(exc),
            )

    def get_schema_summary(self) -> str:
        """Return a compact schema reference for BI agents and tool prompts."""
        return (
            "Tables:\n"
            "- revenue_metrics(quarter, region, segment, arr_usd, mrr_usd, net_revenue_retention_pct, gross_margin_pct, churn_rate_pct)\n"
            "- customer_cohorts(cohort_month, segment, customers_acquired, cac_usd, ltv_usd, payback_months, active_rate_pct)\n"
            "- channel_performance(quarter, channel, spend_usd, pipeline_usd, closed_won_usd, roas, conversion_rate_pct)\n"
            "- bi_kpis(metric_name, period, department, value, unit, target_value)"
        )


bi_store = ReadOnlyBIStore()
