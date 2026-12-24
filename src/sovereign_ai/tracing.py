# SPDX-License-Identifier: Apache-2.0
"""Optional OpenTelemetry tracing (works with Arize Phoenix and any OTLP collector).

Spans carry sizes and timings only: model name, token counts, time to first token, latency, status. Prompt
and answer text are never attached. Install the ``tracing`` extra and pass an OTLP endpoint to enable it.
"""
from __future__ import annotations

from contextlib import contextmanager


class Tracer:
    def __init__(self, endpoint: str | None = None, service: str = 'sovereign-ai-gateway'):
        self.tracer = None
        if not endpoint:
            return
        try:
            from opentelemetry import trace
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
        except ImportError as e:
            raise RuntimeError('Tracing needs: pip install "sovereign-ai-engine[tracing]"') from e
        provider = TracerProvider(resource=Resource.create({'service.name': service}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint.rstrip('/') + '/v1/traces')))
        trace.set_tracer_provider(provider)
        self.tracer = trace.get_tracer('sovereign_ai')

    @contextmanager
    def span(self, name: str):
        """Yields a dict; whatever is put in it becomes span attributes when the block ends."""
        attributes: dict = {}
        if self.tracer is None:
            yield attributes
            return
        with self.tracer.start_as_current_span(name) as span:
            try:
                yield attributes
            finally:
                for key, value in attributes.items():
                    if isinstance(value, (str, int, float, bool)):
                        span.set_attribute(key, value)
