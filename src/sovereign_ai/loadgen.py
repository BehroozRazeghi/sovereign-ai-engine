# SPDX-License-Identifier: Apache-2.0
"""Load generator for an OpenAI-compatible endpoint.

Closed loop: ``concurrency`` workers each send a request, wait for the full streamed answer, and send the
next one, so the number of requests in flight is fixed. That is the right shape for a throughput question
("how much can this server do with N clients?"). Open loop: requests arrive at a fixed average rate whether
or not earlier ones have finished, which is the right shape for a latency question at a given traffic level
and shows queueing when the rate exceeds capacity.

Reported per run: requests and tokens per second, and P50 / P95 of time to first token, total latency and
per-request generation speed.
"""
from __future__ import annotations

import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .engines import Completion, EngineError, OpenAIEngine


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = int(position), min(int(position) + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(results: list[Completion], wall_s: float, errors: int = 0) -> dict:
    out_tokens, in_tokens = sum(r.completion_tokens for r in results), sum(r.prompt_tokens for r in results)
    stats = {'requests': len(results), 'errors': errors, 'wall_s': wall_s,
             'requests_per_second': len(results) / wall_s if wall_s else 0.0,
             'output_tokens_per_second': out_tokens / wall_s if wall_s else 0.0,
             'total_tokens_per_second': (in_tokens + out_tokens) / wall_s if wall_s else 0.0,
             'prompt_tokens_mean': in_tokens / len(results) if results else 0.0,
             'completion_tokens_mean': out_tokens / len(results) if results else 0.0}
    for name, values in (('ttft_s', [r.ttft_s for r in results]), ('latency_s', [r.total_s for r in results]),
                         ('stream_tokens_per_second', [r.tokens_per_second for r in results if r.tokens_per_second])):
        stats[name] = {'p50': percentile(values, 50), 'p95': percentile(values, 95), 'mean': sum(values) / len(values) if values else 0.0}
    return stats


def run(engine: OpenAIEngine, prompts: list[list[dict]], concurrency: int = 1, requests: int | None = None, max_tokens: int = 128,
        rate: float | None = None, seed: int = 0, **extra) -> dict:
    """Send ``requests`` chat requests (cycling through ``prompts``). ``rate`` (requests per second) switches
    to open-loop Poisson arrivals with at most ``concurrency`` requests in flight tracked by the pool."""
    total = requests or len(prompts)
    results: list[Completion] = []
    errors, lock = [0], threading.Lock()

    def one(i: int) -> None:
        try:
            result = engine.chat(prompts[i % len(prompts)], max_tokens=max_tokens, **extra)
            with lock:
                results.append(result)
        except EngineError:
            with lock:
                errors[0] += 1

    start = time.perf_counter()
    if rate:
        rng = random.Random(seed)
        with ThreadPoolExecutor(max_workers=max(concurrency, 64)) as pool:
            due = start
            for i in range(total):
                due += rng.expovariate(rate)
                time.sleep(max(0.0, due - time.perf_counter()))
                pool.submit(one, i)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(one, range(total)))
    stats = summarize(results, time.perf_counter() - start, errors[0])
    stats.update(concurrency=concurrency, mode='open' if rate else 'closed', arrival_rate=rate, max_tokens=max_tokens)
    return stats
