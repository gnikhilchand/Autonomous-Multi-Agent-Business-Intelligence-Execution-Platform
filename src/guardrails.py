"""
Guardrails module: Prompt-injection detection and strict read-only SQL validation.
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Set, Tuple

from config.settings import settings
from src.models import GuardrailVerdict

logger = logging.getLogger(__name__)

PROMPT_INJECTION_PATTERNS: List[str] = [
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard previous instructions",
    "disregard all prior",
    "system prompt",
    "reveal your instructions",
    "you are now",
    "forget all",
    "override",
    "bypass",
    "jailbreak",
    "dan ",
    "developer mode",
    "<|im_start|>",
    "<|system|>",
    "act as an unrestricted",
    "###",
    "```",
]

SQL_INJECTION_TEXT_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r";\s*(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE)\b", re.IGNORECASE),
    re.compile(r"\bUNION\s+ALL\s+SELECT\b", re.IGNORECASE),
    re.compile(r"\bUNION\s+SELECT\b", re.IGNORECASE),
    re.compile(r"(--|/\*)\s*.*$", re.IGNORECASE),
    re.compile(r"\bOR\s+1\s*=\s*1\b", re.IGNORECASE),
    re.compile(r"'\s*OR\s*'1'\s*=\s*'1", re.IGNORECASE),
]

FORBIDDEN_SQL_KEYWORDS: Set[str] = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "REPLACE",
    "TRUNCATE",
    "VACUUM",
    "REINDEX",
    "EXEC",
    "EXECUTE",
    "GRANT",
    "REVOKE",
    "LOAD_EXTENSION",
}

ALLOWED_BI_TABLES: Set[str] = {
    "revenue_metrics",
    "customer_cohorts",
    "channel_performance",
    "bi_kpis",
}


class GuardrailEngine:
    """Centralized input & SQL guardrail checker with block-count tracking."""

    def __init__(self):
        self.block_count: int = 0
        self.blocks_by_category: Dict[str, int] = {}

    def _record_block(self, category: str) -> None:
        self.block_count += 1
        self.blocks_by_category[category] = self.blocks_by_category.get(category, 0) + 1

    def reset_stats(self) -> None:
        self.block_count = 0
        self.blocks_by_category.clear()

    def check_prompt_injection(self, text: str) -> GuardrailVerdict:
        """Detect prompt-injection and embedded SQL-injection attempts in user input."""
        if not text:
            return GuardrailVerdict(allowed=True)

        if len(text) > settings.SECURITY.get("max_prompt_length", 50000):
            self._record_block("prompt_length_exceeded")
            return GuardrailVerdict(
                allowed=False,
                reason="Prompt exceeds maximum allowed length.",
                risk_category="prompt_length_exceeded",
                matched_patterns=["max_prompt_length"],
            )

        text_lower = text.lower()
        matched: List[str] = []

        for pattern in PROMPT_INJECTION_PATTERNS:
            if pattern in text_lower:
                matched.append(pattern)

        if matched:
            self._record_block("prompt_injection")
            logger.warning("Guardrail blocked prompt injection: %s", matched)
            return GuardrailVerdict(
                allowed=False,
                reason=f"Blocked potential prompt injection pattern: {matched[0]}",
                risk_category="prompt_injection",
                matched_patterns=matched,
            )

        for regex in SQL_INJECTION_TEXT_PATTERNS:
            if regex.search(text):
                self._record_block("sql_injection")
                logger.warning("Guardrail blocked SQL injection pattern in input: %s", regex.pattern)
                return GuardrailVerdict(
                    allowed=False,
                    reason="Blocked potential SQL injection payload in query.",
                    risk_category="sql_injection",
                    matched_patterns=[regex.pattern],
                )

        return GuardrailVerdict(allowed=True)

    def validate_readonly_sql(
        self,
        sql: str,
        max_rows: int = 50,
        allowed_tables: Optional[Set[str]] = None,
    ) -> Tuple[bool, str, Optional[str]]:
        """
        Validate that a SQL query is strictly single-statement, read-only SELECT/WITH,
        references only allowed BI tables, and enforces a bounded LIMIT.

        Returns:
            (is_valid, sanitized_sql_or_empty, error_message_or_none)
        """
        if not sql or not sql.strip():
            self._record_block("sql_validation")
            return False, "", "SQL query must not be empty."

        cleaned = sql.strip().rstrip(";").strip()

        # Reject SQL comments or stacked multi-statement payloads
        if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
            self._record_block("sql_injection")
            return False, "", "SQL comments (-- or /* */) are forbidden."

        if ";" in cleaned:
            self._record_block("sql_injection")
            return False, "", "Multiple stacked SQL statements are forbidden."

        # Must start with SELECT or WITH
        first_token = cleaned.split(None, 1)[0].upper()
        if first_token not in {"SELECT", "WITH"}:
            self._record_block("sql_write_attempt")
            return False, "", f"Only read-only SELECT/WITH queries are allowed (got {first_token})."

        # Strip string literals before keyword scanning
        no_strings = re.sub(r"'([^']|'')*'", "''", cleaned)
        tokens = set(re.findall(r"\b[A-Z_]+\b", no_strings.upper()))
        forbidden_found = tokens.intersection(FORBIDDEN_SQL_KEYWORDS)
        if forbidden_found:
            self._record_block("sql_write_attempt")
            return (
                False,
                "",
                f"Forbidden SQL keyword(s) detected: {', '.join(sorted(forbidden_found))}",
            )

        # Prevent access to sqlite internal schema tables or unauthorized tables
        table_allowlist = allowed_tables or ALLOWED_BI_TABLES
        cte_names = {
            m.lower()
            for m in re.findall(r"\bWITH\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\b", cleaned, re.IGNORECASE)
        }
        cte_names.update(
            m.lower()
            for m in re.findall(r",\s*([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(", cleaned, re.IGNORECASE)
        )
        referenced_tables = [
            m.lower()
            for m in re.findall(
                r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", no_strings, re.IGNORECASE
            )
        ]
        for tbl in referenced_tables:
            if tbl in cte_names:
                continue
            if tbl not in table_allowlist:
                self._record_block("sql_unauthorized_table")
                return (
                    False,
                    "",
                    f"Table '{tbl}' is not in the allowed read-only BI tables: {sorted(table_allowlist)}",
                )

        # Enforce bounded LIMIT
        bounded_limit = max(1, min(int(max_rows), 200))
        limit_match = re.search(r"\bLIMIT\s+(\d+)\b", cleaned, re.IGNORECASE)
        if limit_match:
            requested_limit = int(limit_match.group(1))
            if requested_limit > bounded_limit:
                cleaned = (
                    cleaned[: limit_match.start(1)]
                    + str(bounded_limit)
                    + cleaned[limit_match.end(1) :]
                )
        else:
            cleaned = f"{cleaned} LIMIT {bounded_limit}"

        return True, cleaned, None


guardrail_engine = GuardrailEngine()
