"""
End-to-End Observability, Cost/Token Tracking, and Tracing Layer.

Integrates OpenTelemetry spans and optional Langfuse tracing (degrading cleanly
when Langfuse or OTLP keys are absent) and maintains runtime p50/p95 latency,
model routing distribution, fallback/error counters, and guardrail block metrics.
"""
from __future__ import annotations

import logging
import math
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Deque, Dict, Iterator, List, Optional

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider

from config.settings import settings
from src.guardrails import guardrail_engine

logger = logging.getLogger(__name__)


@dataclass
class SpanRecord:
    """In-memory span record for per-step latency, token, cost, and error telemetry."""

    name: str
    start_time: float
    end_time: Optional[float] = None
    latency_ms: float = 0.0
    attributes: Dict[str, Any] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    status: str = "ok"
    error: Optional[str] = None
    fallback_used: bool = False


@dataclass
class TraceRecord:
    """End-to-end request trace containing root metadata and ordered child spans."""

    trace_id: str
    name: str
    started_at: str
    start_perf: float
    latency_ms: float = 0.0
    status: str = "ok"
    error: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    spans: List[SpanRecord] = field(default_factory=list)
    _langfuse_obs: Any = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "name": self.name,
            "started_at": self.started_at,
            "latency_ms": self.latency_ms,
            "status": self.status,
            "error": self.error,
            "attributes": self.attributes,
            "spans": [
                {
                    "name": s.name,
                    "latency_ms": s.latency_ms,
                    "prompt_tokens": s.prompt_tokens,
                    "completion_tokens": s.completion_tokens,
                    "cost_usd": s.cost_usd,
                    "status": s.status,
                    "error": s.error,
                    "fallback_used": s.fallback_used,
                    "attributes": s.attributes,
                }
                for s in self.spans
            ],
        }


def _percentile(values: List[float], pct: float) -> float:
    """Compute percentile (0..100) cleanly without numpy dependency edge cases."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(float(ordered[idx]), 3)


class ObservabilityTracer:
    """Unified tracer bridging OpenTelemetry, optional Langfuse, and runtime metrics."""

    def __init__(self, max_recent_traces: int = 50):
        self._latencies_ms: Deque[float] = deque(maxlen=500)
        self._recent_traces: Deque[TraceRecord] = deque(maxlen=max_recent_traces)
        self._routing_distribution: Dict[str, int] = {}
        self._total_requests: int = 0
        self._error_count: int = 0
        self._fallback_count: int = 0
        self._total_prompt_tokens: int = 0
        self._total_completion_tokens: int = 0
        self._total_cost_usd: float = 0.0

        self._otel_tracer = self._init_otel()
        self._langfuse_client = self._init_langfuse()

    def _init_otel(self):
        """Initialize OpenTelemetry TracerProvider safely."""
        if not settings.OBSERVABILITY.get("opentelemetry_enabled", True):
            return None
        try:
            current_provider = otel_trace.get_tracer_provider()
            if not isinstance(current_provider, TracerProvider):
                provider = TracerProvider(
                    resource=Resource.create({"service.name": "autonomous-bi-platform"})
                )
                otlp_endpoint = settings.OBSERVABILITY.get("otel_exporter_otlp_endpoint", "")
                if otlp_endpoint:
                    try:
                        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                            OTLPSpanExporter,
                        )
                        from opentelemetry.sdk.trace.export import BatchSpanProcessor

                        provider.add_span_processor(
                            BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint))
                        )
                    except Exception as exc:
                        logger.warning("OTLP exporter skipped (%s)", exc)
                otel_trace.set_tracer_provider(provider)
            return otel_trace.get_tracer("autonomous-bi-platform", "2.0.0")
        except Exception as exc:
            logger.warning("OpenTelemetry setup degraded: %s", exc)
            return None

    def _init_langfuse(self):
        """Initialize Langfuse only when enabled and credentials are configured."""
        enabled = settings.OBSERVABILITY.get("langfuse_enabled", False)
        pub = settings.OBSERVABILITY.get("langfuse_public_key", "")
        sec = settings.OBSERVABILITY.get("langfuse_secret_key", "")
        host = settings.OBSERVABILITY.get("langfuse_host", "https://cloud.langfuse.com")
        if not (enabled and pub and sec):
            return None
        try:
            from langfuse import Langfuse

            client = Langfuse(public_key=pub, secret_key=sec, host=host)
            logger.info("Langfuse observability enabled (host=%s)", host)
            return client
        except Exception as exc:
            logger.warning("Langfuse unavailable (%s); continuing with OTel/local tracing.", exc)
            return None

    @property
    def langfuse_active(self) -> bool:
        return self._langfuse_client is not None

    @property
    def otel_active(self) -> bool:
        return self._otel_tracer is not None

    @contextmanager
    def trace_request(
        self, name: str, attributes: Optional[Dict[str, Any]] = None
    ) -> Iterator[TraceRecord]:
        """Context manager for an end-to-end root request trace."""
        trace_id = uuid.uuid4().hex
        record = TraceRecord(
            trace_id=trace_id,
            name=name,
            started_at=datetime.now().isoformat(),
            start_perf=time.perf_counter(),
            attributes=dict(attributes or {}),
        )
        self._total_requests += 1

        lf_ctx = None
        if self._langfuse_client is not None:
            try:
                lf_ctx = self._langfuse_client.start_as_current_observation(
                    name=name, as_type="span", input=attributes or {}
                )
                record._langfuse_obs = lf_ctx.__enter__()
            except Exception as exc:
                logger.debug("Langfuse root span skipped: %s", exc)
                lf_ctx = None

        otel_ctx = (
            self._otel_tracer.start_as_current_span(name)
            if self._otel_tracer is not None
            else None
        )
        if otel_ctx is not None:
            otel_span = otel_ctx.__enter__()
            otel_span.set_attribute("bi.trace_id", trace_id)
            for k, v in (attributes or {}).items():
                otel_span.set_attribute(f"bi.{k}", str(v))
        else:
            otel_span = None

        try:
            yield record
        except Exception as exc:
            record.status = "error"
            record.error = str(exc)
            self._error_count += 1
            if otel_span is not None:
                otel_span.record_exception(exc)
            raise
        finally:
            record.latency_ms = round((time.perf_counter() - record.start_perf) * 1000, 3)
            self._latencies_ms.append(record.latency_ms)
            self._recent_traces.append(record)

            if otel_span is not None:
                otel_span.set_attribute("bi.latency_ms", record.latency_ms)
                otel_span.set_attribute("bi.status", record.status)
                otel_ctx.__exit__(None, None, None)

            if lf_ctx is not None:
                try:
                    lf_ctx.__exit__(None, None, None)
                except Exception:
                    pass

            logger.info(
                "Trace finished | trace_id=%s name=%s status=%s latency_ms=%.2f spans=%d",
                record.trace_id,
                record.name,
                record.status,
                record.latency_ms,
                len(record.spans),
            )

    @contextmanager
    def span(
        self,
        trace_record: Optional[TraceRecord],
        step_name: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Iterator[SpanRecord]:
        """Context manager for tracing an individual pipeline step."""
        span_rec = SpanRecord(
            name=step_name,
            start_time=time.perf_counter(),
            attributes=dict(attributes or {}),
        )
        otel_ctx = (
            self._otel_tracer.start_as_current_span(step_name)
            if self._otel_tracer is not None
            else None
        )
        otel_span = otel_ctx.__enter__() if otel_ctx is not None else None

        try:
            yield span_rec
        except Exception as exc:
            span_rec.status = "error"
            span_rec.error = str(exc)
            self._error_count += 1
            if otel_span is not None:
                otel_span.record_exception(exc)
            raise
        finally:
            span_rec.end_time = time.perf_counter()
            span_rec.latency_ms = round((span_rec.end_time - span_rec.start_time) * 1000, 3)
            self._total_prompt_tokens += span_rec.prompt_tokens
            self._total_completion_tokens += span_rec.completion_tokens
            self._total_cost_usd += span_rec.cost_usd
            if span_rec.fallback_used:
                self._fallback_count += 1
            if span_rec.status == "error" and trace_record is not None:
                trace_record.status = "error"
                trace_record.error = span_rec.error

            if trace_record is not None:
                trace_record.spans.append(span_rec)

            if otel_span is not None:
                otel_span.set_attribute("bi.step_latency_ms", span_rec.latency_ms)
                otel_span.set_attribute("bi.prompt_tokens", span_rec.prompt_tokens)
                otel_span.set_attribute("bi.completion_tokens", span_rec.completion_tokens)
                otel_span.set_attribute("bi.cost_usd", span_rec.cost_usd)
                otel_span.set_attribute("bi.fallback_used", span_rec.fallback_used)
                otel_ctx.__exit__(None, None, None)

            logger.info(
                "Step trace | trace_id=%s step=%s latency_ms=%.2f tokens=%d/%d cost_usd=%.6f fallback=%s status=%s",
                trace_record.trace_id if trace_record else "none",
                step_name,
                span_rec.latency_ms,
                span_rec.prompt_tokens,
                span_rec.completion_tokens,
                span_rec.cost_usd,
                span_rec.fallback_used,
                span_rec.status,
            )

    def record_routing(self, tier: str, model_id: str) -> None:
        key = f"{tier}:{model_id}"
        self._routing_distribution[key] = self._routing_distribution.get(key, 0) + 1

    def get_summary(self) -> Dict[str, Any]:
        """Return runtime observability summary for /metrics and /health/observability."""
        latencies = list(self._latencies_ms)
        avg_ms = round(sum(latencies) / len(latencies), 3) if latencies else 0.0
        return {
            "total_requests": self._total_requests,
            "p50_latency_ms": _percentile(latencies, 50.0),
            "p95_latency_ms": _percentile(latencies, 95.0),
            "avg_latency_ms": avg_ms,
            "model_routing_distribution": dict(self._routing_distribution),
            "guardrail_block_count": guardrail_engine.block_count,
            "guardrail_blocks_by_category": dict(guardrail_engine.blocks_by_category),
            "fallback_count": self._fallback_count,
            "error_count": self._error_count,
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_completion_tokens": self._total_completion_tokens,
            "total_cost_usd": round(self._total_cost_usd, 6),
            "langfuse_active": self.langfuse_active,
            "otel_active": self.otel_active,
            "recent_traces_count": len(self._recent_traces),
            "recent_traces": [t.to_dict() for t in list(self._recent_traces)[-5:]],
        }

    def reset(self) -> None:
        self._latencies_ms.clear()
        self._recent_traces.clear()
        self._routing_distribution.clear()
        self._total_requests = 0
        self._error_count = 0
        self._fallback_count = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_cost_usd = 0.0


tracer = ObservabilityTracer()
