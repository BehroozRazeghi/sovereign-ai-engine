# SPDX-License-Identifier: Apache-2.0
"""Quality evaluation: run a task's test documents through an engine and score the answers.

Per-document outputs go to a cache file (JSON lines) so an interrupted run resumes and so different metrics
can be computed later without generating again. The cache holds model outputs for dataset text; keep it out
of version control. The returned summary holds aggregates only.
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import data as data_mod, metrics
from .loadgen import percentile


def generate(engine, task_name: str, examples: list, cache: str | Path | None = None, shots: list | None = None,
             max_source_tokens: int = 768, shot_source_tokens: int = 384, max_tokens: int | None = None, concurrency: int = 1,
             truncate=None, log=None, decoding: dict | None = None) -> list[dict]:
    """One row per example: id, output, token counts and timings. ``truncate(text, n)`` defaults to the engine's;
    ``decoding`` holds extra sampling fields for the server (for example a repetition penalty)."""
    task = data_mod.TASKS[task_name]
    truncate = truncate or getattr(engine, 'truncate', None) or (lambda text, n: text[:4 * n] if n else text)
    done: dict[str, dict] = {}
    cache = Path(cache) if cache else None
    if cache and cache.exists():
        done = {row['id']: row for row in map(json.loads, cache.read_text(encoding='utf-8').splitlines()) if row.get('id')}
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
    shots = [data_mod.Example(s.id, truncate(s.source, shot_source_tokens), s.target, s.meta) for s in shots or []]
    lock = threading.Lock()

    def one(example) -> None:
        if example.id in done:
            return
        result = engine.chat(task.messages(truncate(example.source, max_source_tokens), shots), max_tokens or task.max_new_tokens,
                             **(decoding or {}))
        row = {'id': example.id, 'output': result.text, 'prompt_tokens': result.prompt_tokens, 'completion_tokens': result.completion_tokens,
               'ttft_s': result.ttft_s, 'total_s': result.total_s, 'finish_reason': result.finish_reason}
        with lock:
            done[example.id] = row
            if cache:
                with open(cache, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(row) + '\n')
            if log and len(done) % 20 == 0:
                log(f'  {len(done)}/{len(examples)}')

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(one, examples))
    return [done[e.id] for e in examples]


def repeated_trigrams(text: str) -> float:
    """Share of the text's word trigrams that repeat an earlier one: 0 for normal prose, high when a model loops."""
    words = metrics.tokens(text)
    grams = list(zip(words, words[1:], words[2:]))
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def per_item(task_name: str, examples: list, rows: list[dict]) -> list[dict]:
    """Per-document scores (used for paired comparisons between systems)."""
    out = []
    for example, row in zip(examples, rows):
        if task_name == 'pubmedqa':
            label = metrics.parse_label(row['output'])
            out.append({'id': example.id, 'predicted': label, 'gold': example.meta['label'], 'correct': float(label == example.meta['label'])})
        else:
            scores = metrics.rouge(row['output'], example.target)
            out.append({'id': example.id, **scores, **metrics.summary_stats(row['output'], example.source),
                        'repeated_3grams': repeated_trigrams(row['output']), 'unsupported_numbers': metrics.unsupported_numbers(row['output'], example.source),
                        'reference_unsupported_numbers': metrics.unsupported_numbers(example.target, example.source), 'reference_words': float(len(metrics.tokens(example.target))),
                        'cut_off': float(row.get('finish_reason') == 'length')})
    return out


def score(task_name: str, examples: list, rows: list[dict], seed: int = 0) -> dict:
    """Aggregate scores with 95% bootstrap intervals, plus token counts and latency."""
    items = per_item(task_name, examples, rows)
    summary: dict = {'n': len(items), 'data_fingerprint': data_mod.fingerprint(examples)}
    if task_name == 'pubmedqa':
        summary.update(metrics.classification([i['predicted'] for i in items], [i['gold'] for i in items]))
        summary['accuracy_ci'] = metrics.bootstrap_ci([i['correct'] for i in items], seed=seed)
    else:
        for name in ('rouge1', 'rouge2', 'rougeL'):
            values = [i[name] for i in items]
            summary[name] = sum(values) / len(values)
            summary[name + '_ci'] = list(metrics.bootstrap_ci(values, seed=seed))
        for name in ('words', 'reference_words', 'compression', 'copied_4grams', 'repeated_3grams', 'cut_off', 'unsupported_numbers',
                     'reference_unsupported_numbers'):
            summary[name] = sum(i[name] for i in items) / len(items)
    summary['prompt_tokens_mean'] = sum(r['prompt_tokens'] for r in rows) / len(rows)
    summary['completion_tokens_mean'] = sum(r['completion_tokens'] for r in rows) / len(rows)
    summary['latency_s'] = {'p50': percentile([r['total_s'] for r in rows], 50), 'p95': percentile([r['total_s'] for r in rows], 95)}
    return summary


def paired(task_name: str, examples: list, rows_a: list[dict], rows_b: list[dict], metric: str = 'rougeL', seed: int = 0) -> dict:
    """Difference b - a on the same documents, with a paired bootstrap interval."""
    a, b = per_item(task_name, examples, rows_a), per_item(task_name, examples, rows_b)
    key = 'correct' if task_name == 'pubmedqa' else metric
    return metrics.paired_bootstrap([i[key] for i in a], [i[key] for i in b], seed=seed)
