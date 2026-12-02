"""Optional OpenTelemetry tracing for retrieval and generation, exported over OTLP/HTTP.

OFF by default, and off means off: with LIBRARIAN_TRACING unset this module imports no
OpenTelemetry package, `span()` hands back a do-nothing object, and the service
behaves exactly as it does without it.

  LIBRARIAN_TRACING=otlp      turn tracing on (anything else but unset/off/0 is an error)
  LANGFUSE_HOST               e.g. http://langfuse-web:3000 — export to that Langfuse's
  LANGFUSE_PUBLIC_KEY         OTel endpoint ({host}/api/public/otel/v1/traces) with
  LANGFUSE_SECRET_KEY         Basic auth built from the project's key pair
  OTEL_EXPORTER_OTLP_*        used as-is when LANGFUSE_HOST is unset, so any OTLP/HTTP
                              collector works too

Spans carry Langfuse's OTel attribute names (`langfuse.observation.*`,
`langfuse.trace.*`) so Langfuse renders retrievers, the embedding call and the
generation as typed observations, plus the `gen_ai.*` semantic-convention names for the
model and token usage so a generic OTel backend reads them too. No Langfuse SDK: the
wire format is plain OTLP.

What a span records: the query text, retrieved chunk ids/filenames/scores, the full
prompt sent to the model and its answer. That is the point of tracing a RAG service,
and also why it is opt-in and meant for a local, single-user Langfuse.
"""
import base64
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from scripts.logger import get_logger

logger = get_logger("tracing")

ENV_SWITCH = "LIBRARIAN_TRACING"
SERVICE_NAME = "document-librarian"
_OFF = {"", "0", "off", "false", "no", "none"}
_ON = {"otlp", "1", "on", "true", "yes"}

# Langfuse's OTel attribute vocabulary (langfuse.com/integrations/native/opentelemetry).
OBS_TYPE = "langfuse.observation.type"
OBS_INPUT = "langfuse.observation.input"
OBS_OUTPUT = "langfuse.observation.output"
OBS_MODEL = "langfuse.observation.model.name"
OBS_MODEL_PARAMS = "langfuse.observation.model.parameters"
OBS_USAGE = "langfuse.observation.usage_details"
OBS_LEVEL = "langfuse.observation.level"
OBS_STATUS = "langfuse.observation.status_message"
OBS_METADATA = "langfuse.observation.metadata."
TRACE_NAME = "langfuse.trace.name"
TRACE_INPUT = "langfuse.trace.input"
TRACE_OUTPUT = "langfuse.trace.output"
# OpenTelemetry GenAI semantic conventions, for non-Langfuse backends.
GENAI_REQUEST_MODEL = "gen_ai.request.model"
GENAI_RESPONSE_MODEL = "gen_ai.response.model"
GENAI_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GENAI_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"

_tracer = None
_provider = None


class _NoopSpan:
    """Stands in for a span when tracing is off, so call sites never branch."""

    def set_attribute(self, key: str, value: Any) -> None:
        pass


NOOP_SPAN = _NoopSpan()


def enabled() -> bool:
    return _tracer is not None


def _encode(value: Any) -> str:
    """OTel attributes are scalars; Langfuse parses JSON strings for input/output."""
    return value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)


def _otlp_target() -> tuple[str | None, dict[str, str] | None]:
    """Endpoint and auth header for a Langfuse project, or (None, None) to let the
    exporter read the standard OTEL_EXPORTER_OTLP_* variables itself."""
    host = os.environ.get("LANGFUSE_HOST", "").strip()
    if not host:
        return None, None
    public, secret = os.environ.get("LANGFUSE_PUBLIC_KEY"), os.environ.get("LANGFUSE_SECRET_KEY")
    if not (public and secret):
        raise RuntimeError("LANGFUSE_HOST is set but LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are not")
    token = base64.b64encode(f"{public}:{secret}".encode()).decode()
    return f"{host.rstrip('/')}/api/public/otel/v1/traces", {"Authorization": f"Basic {token}"}


def configure(exporter, batch: bool = True) -> None:
    """Route spans to `exporter`. The service uses the OTLP exporter in batch mode;
    tests pass an in-memory exporter with batch=False so spans land synchronously.

    The provider is module-owned rather than installed as the global one, so it can
    be replaced (tests) and never collides with a host application's provider."""
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    global _tracer, _provider
    shutdown()
    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    provider.add_span_processor((BatchSpanProcessor if batch else SimpleSpanProcessor)(exporter))
    _provider, _tracer = provider, provider.get_tracer(SERVICE_NAME)


def init_from_env() -> bool:
    """Turn tracing on if LIBRARIAN_TRACING asks for it. Idempotent. Returns whether
    tracing is on. Imports OpenTelemetry only on the 'on' path."""
    if enabled():
        return True
    mode = os.environ.get(ENV_SWITCH, "").strip().lower()
    if mode in _OFF:
        return False
    if mode not in _ON:
        raise ValueError(f"{ENV_SWITCH}={mode!r}: use 'otlp' to enable tracing, or leave it unset")
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    endpoint, headers = _otlp_target()
    configure(OTLPSpanExporter(endpoint=endpoint, headers=headers))
    where = endpoint or os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or os.environ.get(
        "OTEL_EXPORTER_OTLP_ENDPOINT", "the OTLP default endpoint")
    logger.info(f"Tracing on: exporting spans over OTLP/HTTP to {where}")
    return True


def flush() -> None:
    if _provider is not None:
        _provider.force_flush()


def shutdown() -> None:
    """Flush and drop the provider; tracing is off afterwards."""
    global _tracer, _provider
    if _provider is not None:
        _provider.shutdown()
    _tracer = _provider = None


@contextmanager
def span(
    name: str,
    kind: str = "span",
    input: Any = None,
    model: str | None = None,
    trace_name: str | None = None,
    **metadata: Any,
) -> Iterator[Any]:
    """Open a child of the current span (or a new trace). `kind` is a Langfuse
    observation type: span, retriever, embedding, generation, chain, ...

    `trace_name` marks a request's root span and names the Langfuse trace after it.
    Keyword extras become `langfuse.observation.metadata.<key>`. An exception
    escaping the block is recorded and the observation marked level ERROR."""
    if _tracer is None:
        yield NOOP_SPAN
        return
    with _tracer.start_as_current_span(name) as s:
        s.set_attribute(OBS_TYPE, kind)
        if trace_name:
            s.set_attribute(TRACE_NAME, trace_name)
        if input is not None:
            s.set_attribute(OBS_INPUT, _encode(input))
            if trace_name:
                s.set_attribute(TRACE_INPUT, _encode(input))
        if model:
            s.set_attribute(OBS_MODEL, model)
            s.set_attribute(GENAI_REQUEST_MODEL, model)
        for key, value in metadata.items():
            if value is not None:
                s.set_attribute(OBS_METADATA + key, value if isinstance(value, (str, bool, int, float)) else _encode(value))
        try:
            yield s
        except BaseException as exc:
            s.set_attribute(OBS_LEVEL, "ERROR")
            s.set_attribute(OBS_STATUS, f"{type(exc).__name__}: {exc}"[:500])
            raise


def set_output(s: Any, value: Any, trace: bool = False) -> None:
    """Record a span's output; `trace=True` on a root span also sets the trace output."""
    if s is NOOP_SPAN:
        return
    s.set_attribute(OBS_OUTPUT, _encode(value))
    if trace:
        s.set_attribute(TRACE_OUTPUT, _encode(value))


def hits_summary(rows: list[dict]) -> list[dict]:
    """What a retrieval span records as output: which chunks, in what order, scored how
    — not their full text (the generation span already carries the prompt)."""
    return [
        {"chunk_id": r["chunk_id"], "filename": r.get("filename"), "score": round(float(r["score"]), 6)}
        for r in rows
    ]


def record_llm_response(resp: Any, requested_model: str | None, params: dict | None = None) -> None:
    """Annotate the CURRENT span (the generation span the caller opened) with the model
    that answered and the token usage, when the endpoint reported it."""
    if _tracer is None:
        return
    from opentelemetry import trace

    s = trace.get_current_span()
    meta = getattr(resp, "response_metadata", None) or {}
    served = meta.get("model_name") or meta.get("model") or requested_model
    if served:
        s.set_attribute(OBS_MODEL, served)
        s.set_attribute(GENAI_RESPONSE_MODEL, served)
    if requested_model:
        s.set_attribute(GENAI_REQUEST_MODEL, requested_model)
    if params:
        s.set_attribute(OBS_MODEL_PARAMS, _encode(params))
    usage = getattr(resp, "usage_metadata", None) or {}
    if usage:
        details = {k: usage[src] for k, src in
                   (("input", "input_tokens"), ("output", "output_tokens"), ("total", "total_tokens"))
                   if usage.get(src) is not None}
        s.set_attribute(OBS_USAGE, _encode(details))
        if "input" in details:
            s.set_attribute(GENAI_INPUT_TOKENS, details["input"])
        if "output" in details:
            s.set_attribute(GENAI_OUTPUT_TOKENS, details["output"])
