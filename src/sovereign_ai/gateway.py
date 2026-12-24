# SPDX-License-Identifier: Apache-2.0
"""The serving gateway: one authenticated, metered, OpenAI-compatible front door for a local model server.

    client -> gateway (API keys, limits, metrics, audit log) -> llama.cpp or vLLM on the same host or network

Endpoints
    POST /v1/chat/completions   OpenAI-compatible, streaming or not; forwarded to the upstream server
    POST /v1/summarize          the tuned task: a document in, a summary out, with timing and token counts
    POST /v1/cost               the cost model: hosted API against this deployment at a given volume
    GET  /v1/models             models the upstream serves
    GET  /v1/stats              request counts, token counts, P50 / P95 latency and time to first token
    GET  /metrics               the same in Prometheus text format
    GET  /health                liveness of the gateway and the upstream
    GET  /                      web UI

The audit log records who called what, how large it was and how long it took. It never records prompt or
answer text.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from . import __version__, cost as cost_mod, data as data_mod, egress
from .engines import Completion, EngineError, OpenAIEngine
from .loadgen import percentile
from .tracing import Tracer

BUCKETS = [0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120]


@dataclass
class Settings:
    upstream: str = 'http://127.0.0.1:8080/v1'
    upstream_model: str = 'default'
    upstream_key: str | None = None
    api_keys: list[str] = field(default_factory=list)      # empty = no authentication (bind to localhost only)
    sovereign: bool = True                                  # refuse upstreams and trace collectors outside the local network
    task: str = 'billsum'
    decoding: dict = field(default_factory=lambda: dict(data_mod.DEFAULT_DECODING))   # sampling fields for /v1/summarize
    max_source_tokens: int = 768
    max_tokens_cap: int = 4096
    max_body_bytes: int = 2_000_000
    max_concurrency: int = 32
    audit_log: str | None = None
    otlp_endpoint: str | None = None
    machine_hourly_price: float = 0.0                       # shown as cost per request in the UI when set

    @classmethod
    def from_env(cls, **overrides) -> 'Settings':
        env = os.environ
        values = dict(upstream=env.get('SOVAI_UPSTREAM', cls.upstream), upstream_model=env.get('SOVAI_MODEL', cls.upstream_model),
                      upstream_key=env.get('SOVAI_UPSTREAM_KEY') or None,
                      api_keys=[k.strip() for k in env.get('SOVAI_API_KEYS', '').split(',') if k.strip()],
                      sovereign=env.get('SOVAI_ALLOW_EXTERNAL', '') not in ('1', 'true', 'yes'),
                      task=env.get('SOVAI_TASK', cls.task),
                      decoding=json.loads(env['SOVAI_DECODING']) if env.get('SOVAI_DECODING') else None, audit_log=env.get('SOVAI_AUDIT_LOG') or None,
                      otlp_endpoint=env.get('SOVAI_OTLP_ENDPOINT') or None,
                      max_concurrency=int(env.get('SOVAI_MAX_CONCURRENCY', cls.max_concurrency)),
                      max_tokens_cap=int(env.get('SOVAI_MAX_TOKENS', cls.max_tokens_cap)),
                      machine_hourly_price=float(env.get('SOVAI_MACHINE_HOURLY_PRICE', 0) or 0))
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**{k: v for k, v in values.items() if v is not None})


class Metrics:
    """Counters and a rolling window of recent requests; thread-safe."""

    def __init__(self, window: int = 2000):
        self.lock = threading.Lock()
        self.started = time.time()
        self.requests: dict[tuple[str, int], int] = {}
        self.prompt_tokens = self.completion_tokens = 0
        self.latency = deque(maxlen=window)
        self.ttft = deque(maxlen=window)
        self.speed = deque(maxlen=window)
        self.latency_buckets = [0] * (len(BUCKETS) + 1)
        self.latency_sum = 0.0
        self.in_flight = 0

    def observe(self, route: str, status: int, prompt_tokens: int = 0, completion_tokens: int = 0, latency: float | None = None,
                ttft: float | None = None, speed: float | None = None) -> None:
        with self.lock:
            self.requests[(route, status)] = self.requests.get((route, status), 0) + 1
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            if latency is not None and status < 400:
                self.latency.append(latency)
                self.latency_sum += latency
                self.latency_buckets[next((i for i, b in enumerate(BUCKETS) if latency <= b), len(BUCKETS))] += 1
            if ttft is not None and status < 400:
                self.ttft.append(ttft)
            if speed:
                self.speed.append(speed)

    def snapshot(self) -> dict:
        with self.lock:
            latency, ttft, speed = list(self.latency), list(self.ttft), list(self.speed)
            return {'uptime_s': time.time() - self.started, 'in_flight': self.in_flight,
                    'requests': sum(self.requests.values()), 'errors': sum(n for (_, s), n in self.requests.items() if s >= 400),
                    'by_route': {f'{r} {s}': n for (r, s), n in sorted(self.requests.items())},
                    'prompt_tokens': self.prompt_tokens, 'completion_tokens': self.completion_tokens,
                    'latency_s': {'p50': percentile(latency, 50), 'p95': percentile(latency, 95)},
                    'ttft_s': {'p50': percentile(ttft, 50), 'p95': percentile(ttft, 95)},
                    'tokens_per_second': {'p50': percentile(speed, 50)}, 'window': len(latency)}

    def prometheus(self) -> str:
        with self.lock:
            lines = ['# TYPE sovai_requests_total counter']
            lines += [f'sovai_requests_total{{route="{r}",status="{s}"}} {n}' for (r, s), n in sorted(self.requests.items())]
            lines += ['# TYPE sovai_tokens_total counter', f'sovai_tokens_total{{kind="prompt"}} {self.prompt_tokens}',
                      f'sovai_tokens_total{{kind="completion"}} {self.completion_tokens}',
                      '# TYPE sovai_in_flight gauge', f'sovai_in_flight {self.in_flight}',
                      '# TYPE sovai_request_seconds histogram']
            running = 0
            for bound, count in zip(BUCKETS, self.latency_buckets):
                running += count
                lines.append(f'sovai_request_seconds_bucket{{le="{bound}"}} {running}')
            total = running + self.latency_buckets[-1]
            lines += [f'sovai_request_seconds_bucket{{le="+Inf"}} {total}', f'sovai_request_seconds_sum {self.latency_sum:.6f}',
                      f'sovai_request_seconds_count {total}']
            return '\n'.join(lines) + '\n'


class AuditLog:
    """Append-only JSON lines: time, caller (a hash prefix of the key), route, model, sizes, timing, status."""

    def __init__(self, path: str | None):
        self.path, self.lock = path, threading.Lock()
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)

    def write(self, **entry) -> None:
        if not self.path:
            return
        entry = {'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **entry}
        with self.lock, open(self.path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry) + '\n')


def key_id(key: str | None) -> str:
    return 'anonymous' if not key else 'key-' + hashlib.sha256(key.encode()).hexdigest()[:8]


def create_app(settings: Settings | None = None, engine: OpenAIEngine | None = None):
    settings = settings or Settings.from_env()
    if settings.sovereign and engine is None:
        egress.require_local(settings.upstream, 'The upstream')
        if settings.otlp_endpoint:
            egress.require_local(settings.otlp_endpoint, 'The trace collector')
    engine = engine or OpenAIEngine(settings.upstream, settings.upstream_model, settings.upstream_key)
    metrics, audit, tracer = Metrics(), AuditLog(settings.audit_log), Tracer(settings.otlp_endpoint)
    slots = threading.BoundedSemaphore(settings.max_concurrency)
    task = data_mod.TASKS[settings.task]
    app = FastAPI(title='Sovereign AI Engine', version=__version__, docs_url='/docs', redoc_url=None)
    app.state.settings, app.state.metrics = settings, metrics

    def caller(request: Request) -> str:
        if not settings.api_keys:
            return 'anonymous'
        header = request.headers.get('authorization', '')
        token = header[7:].strip() if header.lower().startswith('bearer ') else ''
        if not token or not any(hmac.compare_digest(token, key) for key in settings.api_keys):
            raise HTTPException(401, 'Missing or invalid API key', headers={'WWW-Authenticate': 'Bearer'})
        return key_id(token)

    async def read_json(request: Request) -> dict:
        raw = await request.body()
        if len(raw) > settings.max_body_bytes:
            raise HTTPException(413, f'Request body larger than {settings.max_body_bytes} bytes')
        try:
            body = json.loads(raw or b'{}')
        except ValueError:
            raise HTTPException(400, 'Body is not valid JSON') from None
        if not isinstance(body, dict):
            raise HTTPException(400, 'Body must be a JSON object')
        return body

    def acquire() -> None:
        if not slots.acquire(blocking=False):
            raise HTTPException(429, 'Too many requests in flight', headers={'Retry-After': '1'})
        with metrics.lock:
            metrics.in_flight += 1

    def release() -> None:
        with metrics.lock:
            metrics.in_flight -= 1
        slots.release()

    def finish(route: str, who: str, model: str, status: int, started: float, result=None) -> None:
        latency = time.perf_counter() - started
        prompt, completion = (result.prompt_tokens, result.completion_tokens) if result else (0, 0)
        metrics.observe(route, status, prompt, completion, latency, result.ttft_s if result else None,
                        result.tokens_per_second if result else None)
        audit.write(caller=who, route=route, model=model, status=status, prompt_tokens=prompt, completion_tokens=completion,
                    latency_s=round(latency, 4), ttft_s=round(result.ttft_s, 4) if result else None)

    def clamp(body: dict) -> int:
        try:
            return max(1, min(int(body.get('max_tokens') or body.get('max_completion_tokens') or task.max_new_tokens), settings.max_tokens_cap))
        except (TypeError, ValueError):
            raise HTTPException(400, 'max_tokens must be an integer') from None

    def generate(route: str, who: str, messages: list, max_tokens: int, stream: bool, extra: dict, shape):
        """Run one upstream chat call; ``shape`` turns the result into the response body."""
        model = extra.pop('model', None) or settings.upstream_model
        acquire()
        started = time.perf_counter()
        if not stream:
            try:
                with tracer.span(route) as span:
                    result = OpenAIEngine(engine.base_url, model, engine.api_key, engine.timeout).chat(messages, max_tokens, **extra) \
                        if model != engine.model else engine.chat(messages, max_tokens, **extra)
                    span.update(model=model, prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
                                ttft_s=result.ttft_s, latency_s=result.total_s)
                finish(route, who, model, 200, started, result)
                return JSONResponse(shape(result, model))
            except EngineError as e:
                finish(route, who, model, e.status, started)
                raise HTTPException(e.status if e.status in (400, 404, 413, 422, 429, 503) else 502, str(e)) from None
            finally:
                release()

        def events():
            result, first, pieces = Completion(''), None, 0
            status = 200
            try:
                body = {'model': model, 'messages': messages, 'max_tokens': max_tokens, 'stream': True,
                        'stream_options': {'include_usage': True}, **extra}
                for event in engine.stream(body):
                    for choice in event.get('choices') or []:
                        if (choice.get('delta') or {}).get('content'):
                            pieces += 1
                            first = first or time.perf_counter()
                    usage = event.get('usage')
                    if usage:
                        result.prompt_tokens, result.completion_tokens = usage.get('prompt_tokens', 0), usage.get('completion_tokens', 0)
                    yield f'data: {json.dumps(event)}\n\n'
                yield 'data: [DONE]\n\n'
            except EngineError as e:
                status = e.status
                yield f'data: {json.dumps({"error": {"message": str(e), "code": e.status}})}\n\n'
            finally:
                end = time.perf_counter()
                result.total_s, result.ttft_s = end - started, (first or end) - started
                result.completion_tokens = result.completion_tokens or pieces
                finish(route, who, model, status, started, result if status == 200 else None)
                release()

        return StreamingResponse(events(), media_type='text/event-stream', headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})

    @app.get('/health')
    def health():
        up = engine.healthy()
        return JSONResponse({'status': 'ok' if up else 'degraded', 'upstream': 'ok' if up else 'unreachable', 'version': __version__,
                             'sovereign': settings.sovereign}, status_code=200 if up else 503)

    @app.get('/v1/models')
    def models(request: Request):
        caller(request)
        try:
            return {'object': 'list', 'data': [{'id': m, 'object': 'model', 'owned_by': 'local'} for m in engine.models()]}
        except EngineError as e:
            raise HTTPException(503, str(e)) from None

    @app.post('/v1/chat/completions')
    async def chat(request: Request):
        who, body = caller(request), await read_json(request)
        messages = body.get('messages')
        if not isinstance(messages, list) or not messages:
            raise HTTPException(400, 'messages must be a non-empty list')
        extra = {k: v for k, v in body.items() if k not in ('messages', 'max_tokens', 'max_completion_tokens', 'stream', 'stream_options')}

        def shape(result, model):
            return {'id': 'chatcmpl-' + hashlib.sha1(f'{time.time()}{id(result)}'.encode()).hexdigest()[:24], 'object': 'chat.completion',
                    'created': int(time.time()), 'model': model,
                    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': result.text}, 'finish_reason': result.finish_reason or 'stop'}],
                    'usage': {'prompt_tokens': result.prompt_tokens, 'completion_tokens': result.completion_tokens,
                              'total_tokens': result.prompt_tokens + result.completion_tokens},
                    'timings': {'ttft_s': result.ttft_s, 'total_s': result.total_s, 'tokens_per_second': result.tokens_per_second}}

        return await run_in_threadpool(generate, '/v1/chat/completions', who, messages, clamp(body), bool(body.get('stream')), extra, shape)

    @app.post('/v1/summarize')
    async def summarize(request: Request):
        who, body = caller(request), await read_json(request)
        text = body.get('text')
        if not isinstance(text, str) or not text.strip():
            raise HTTPException(400, 'text must be a non-empty string')

        def work():
            source = data_mod.clean(text)
            try:
                source_used = engine.truncate(source, settings.max_source_tokens)
            except EngineError as e:
                raise HTTPException(503, str(e)) from None

            def shape(result, model):
                return {'summary': result.text, 'model': model, 'truncated': len(source_used) < len(source),
                        'usage': {'prompt_tokens': result.prompt_tokens, 'completion_tokens': result.completion_tokens},
                        'timings': {'ttft_s': result.ttft_s, 'total_s': result.total_s, 'tokens_per_second': result.tokens_per_second}}

            extra = {**settings.decoding, 'temperature': float(body.get('temperature', 0.0))}
            if body.get('model'):
                extra['model'] = str(body['model'])
            return generate('/v1/summarize', who, task.messages(source_used), clamp(body), bool(body.get('stream')), extra, shape)

        return await run_in_threadpool(work)

    @app.post('/v1/cost')
    async def cost(request: Request):
        caller(request)
        body = await read_json(request)
        try:
            workload = cost_mod.Workload(float(body.get('input_tokens', 900)), float(body.get('output_tokens', 180)))
            if body.get('api_model'):
                api = cost_mod.api_option(str(body['api_model']), bool(body.get('batch')))
            else:
                api = cost_mod.ApiOption('custom', float(body['input_price']), float(body['output_price']))
            hosted = cost_mod.SelfHosted('this deployment', float(body['requests_per_second']), float(body['hourly_price']),
                                         fixed_monthly=float(body.get('fixed_monthly', 0)), utilisation=float(body.get('utilisation', 0.5)))
            top = float(body.get('max_requests_per_month') or 0)
        except (KeyError, TypeError, ValueError) as e:
            raise HTTPException(400, f'Invalid cost request: {e}') from None
        cross = cost_mod.crossover(api, hosted, workload)
        top = top or (cross * 2.5 if cross else hosted.capacity() * 1.2) or 1000
        return cost_mod.compare(api, hosted, workload, [top * i / 60 for i in range(61)])

    @app.get('/v1/stats')
    def stats(request: Request):
        caller(request)
        return {**metrics.snapshot(), 'model': settings.upstream_model, 'task': settings.task, 'sovereign': settings.sovereign,
                'machine_hourly_price': settings.machine_hourly_price, 'api_prices': cost_mod.API_PRICES}

    @app.get('/metrics')
    def prometheus(request: Request):
        caller(request)
        return PlainTextResponse(metrics.prometheus())

    @app.get('/', response_class=HTMLResponse)
    def index():
        return (Path(__file__).parent / 'web' / 'index.html').read_text(encoding='utf-8')

    return app
