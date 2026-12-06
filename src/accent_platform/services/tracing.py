"""Local privacy-preserving OpenTelemetry tracing + resilient transient-error retry wrapper."""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

try:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
except ImportError:  # pragma: no cover
    TracerProvider = None
    SimpleSpanProcessor = None
    SpanExporter = object
    SpanExportResult = None

TRANSIENT_MARKERS = (
    "504",
    "deadline_exceeded",
    "deadline expired",
    "readtimeout",
    "read operation timed out",
    "timed out",
    "503",
    "unavailable",
    "429",
    "resource_exhausted",
    "connection reset",
)


def is_transient_api_error(exc: Exception) -> bool:
    """Detect transient Gemini server/network timeouts (504, 503, 429, ReadTimeout)."""
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return any(m in name or m in msg for m in TRANSIENT_MARKERS)


class _LightweightSpan:
    def __init__(self, name: str, store: Any, user_id: int, run_id: str, trace_id: str) -> None:
        self.name = name
        self.store = store
        self.user_id = user_id
        self.run_id = run_id
        self.trace_id = trace_id
        self.span_id = uuid.uuid4().hex[:16]
        self.attributes: dict[str, Any] = {"app.outcome": "ok"}
        self.start_ns = time.time_ns()

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def finish(self) -> None:
        end_ns = time.time_ns()
        duration_ms = round((end_ns - self.start_ns) / 1_000_000, 3)
        outcome = str(self.attributes.get("app.outcome", "ok"))
        self.store.insert_span(
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_span_id=None,
            user_id=self.user_id,
            run_id=self.run_id,
            name=self.name,
            start_time_ns=self.start_ns,
            end_time_ns=end_ns,
            duration_ms=duration_ms,
            outcome=outcome,
            attributes=self.attributes,
        )


class SQLiteSpanExporter(SpanExporter):  # type: ignore[misc]
    """Exports OpenTelemetry spans into control.db's trace_spans table."""

    def __init__(self, store: Any, user_id: int, run_id: str) -> None:
        self.store = store
        self.user_id = user_id
        self.run_id = run_id

    def export(self, spans: Any) -> Any:
        for span in spans:
            ctx = span.get_span_context()
            parent = span.parent.span_id if span.parent else None
            attrs = dict(span.attributes or {})
            outcome = str(attrs.get("app.outcome", "ok"))
            duration_ms = round((span.end_time - span.start_time) / 1_000_000, 3)
            self.store.insert_span(
                trace_id=f"{ctx.trace_id:032x}",
                span_id=f"{ctx.span_id:016x}",
                parent_span_id=f"{parent:016x}" if parent else None,
                user_id=self.user_id,
                run_id=self.run_id,
                name=span.name,
                start_time_ns=int(span.start_time),
                end_time_ns=int(span.end_time),
                duration_ms=duration_ms,
                outcome=outcome,
                attributes=attrs,
            )
        return SpanExportResult.SUCCESS if SpanExportResult else None

    def shutdown(self) -> None:
        return None


class LocalTracing:
    """Per-run OpenTelemetry tracer scoped to one user and workflow run."""

    def __init__(self, store: Any, user_id: int, run_id: str) -> None:
        self.store = store
        self.user_id = user_id
        self.run_id = run_id
        self.trace_id = uuid.uuid4().hex
        if TracerProvider is not None and SimpleSpanProcessor is not None:
            self._provider = TracerProvider()
            self._provider.add_span_processor(SimpleSpanProcessor(SQLiteSpanExporter(store, user_id, run_id)))
            self._tracer = self._provider.get_tracer("accent_platform")
        else:
            self._provider = None
            self._tracer = None

    @contextmanager
    def span(self, name: str) -> Iterator[Any]:
        if self._tracer is not None:
            with self._tracer.start_as_current_span(name) as span:
                span.set_attribute("app.outcome", "ok")
                try:
                    yield span
                except Exception as exc:
                    span.set_attribute("app.outcome", "error")
                    span.set_attribute("error.type", type(exc).__name__)
                    raise
        else:
            span = _LightweightSpan(name, self.store, self.user_id, self.run_id, self.trace_id)
            try:
                yield span
            except Exception as exc:
                span.set_attribute("app.outcome", "error")
                span.set_attribute("error.type", type(exc).__name__)
                raise
            finally:
                span.finish()

    def close(self) -> None:
        if self._provider is not None:
            self._provider.shutdown()


class _StructuredModelWrapper:
    def __init__(
        self,
        runner: Any,
        schema_name: str,
        tracing: LocalTracing | None,
        budget: Any | None,
        max_attempts: int = 3,
        backoff_base_seconds: float = 1.5,
    ) -> None:
        self._runner = runner
        self._schema_name = schema_name
        self._tracing = tracing
        self._budget = budget
        self._max_attempts = max(1, max_attempts)
        self._backoff_base = backoff_base_seconds

    def _invoke_with_retry(self, prompt: Any, **kwargs: Any) -> Any:
        last_exc: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                return self._runner.invoke(prompt, **kwargs)
            except Exception as exc:
                last_exc = exc
                if attempt < self._max_attempts and is_transient_api_error(exc):
                    time.sleep(self._backoff_base * attempt)
                    continue
                raise
        raise last_exc  # pragma: no cover

    def invoke(self, prompt: Any, **kwargs: Any) -> Any:
        label = f"llm.{self._schema_name}"
        est_in = max(1, len(str(prompt)) // 4)
        if self._tracing is not None:
            with self._tracing.span(label) as span:
                result = self._invoke_with_retry(prompt, **kwargs)
                est_out = max(1, len(str(result)) // 4)
                span.set_attribute("llm.estimated_input_tokens", est_in)
                span.set_attribute("llm.estimated_output_tokens", est_out)
                if self._budget is not None:
                    self._budget.record_text_call(label, est_in, est_out)
                return result
        result = self._invoke_with_retry(prompt, **kwargs)
        if self._budget is not None:
            self._budget.record_text_call(label, est_in, max(1, len(str(result)) // 4))
        return result


class TracedModel:
    """Thin wrapper around ChatGoogleGenerativeAI adding OTel spans, retries, and RunBudget tracking."""

    def __init__(
        self,
        model: Any,
        tracing: LocalTracing | None = None,
        budget: Any | None = None,
        max_attempts: int = 3,
        backoff_base_seconds: float = 1.5,
    ) -> None:
        self._model = model
        self._tracing = tracing
        self._budget = budget
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base_seconds

    def with_structured_output(self, schema: type, **kwargs: Any) -> _StructuredModelWrapper:
        runner = self._model.with_structured_output(schema, **kwargs)
        return _StructuredModelWrapper(
            runner,
            schema.__name__,
            self._tracing,
            self._budget,
            max_attempts=self._max_attempts,
            backoff_base_seconds=self._backoff_base,
        )

    def invoke(self, prompt: Any, **kwargs: Any) -> Any:
        return _StructuredModelWrapper(
            self._model,
            "text",
            self._tracing,
            self._budget,
            max_attempts=self._max_attempts,
            backoff_base_seconds=self._backoff_base,
        ).invoke(prompt, **kwargs)
