# SPDX-License-Identifier: Apache-2.0
"""Serving under load: request slots (continuous batching) against client count.

    python benchmarks/serving_bench.py --gguf models/gguf/lora-r16-q4_k_m.gguf --data data/billsum --out results/serving.json

For each number of server slots, a closed-loop load test runs at several client counts. With one slot,
requests queue behind each other; with several, llama.cpp decodes the active requests together in one batch
and admits new ones as slots free up. Reported: requests and tokens per second, and P50 / P95 of time to
first token and of total latency. Prompt caching is off so every request pays for its full prompt.
Run on an otherwise idle machine.
"""
from __future__ import annotations

import argparse

from common import billsum, engine, environment, server, write

from sovereign_ai import data, loadgen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gguf', required=True)
    ap.add_argument('--data', default=None)
    ap.add_argument('--out', default='results/serving.json')
    ap.add_argument('--slots', type=int, nargs='+', default=[1, 2, 4])
    ap.add_argument('--clients', type=int, nargs='+', default=[1, 2, 4, 8])
    ap.add_argument('--requests', type=int, default=16)
    ap.add_argument('--max-tokens', type=int, default=96)
    ap.add_argument('--max-source-tokens', type=int, default=768)
    args = ap.parse_args()
    examples = billsum(args.data, 'test', 8, skip=200)       # bills outside the quality test set
    runs = []
    for slots in args.slots:
        with server(args.gguf, slots=slots) as running:
            client = engine(running)
            prompts = [data.TASKS['billsum'].messages(client.truncate(e.source, args.max_source_tokens)) for e in examples]
            client.chat(prompts[0], 8, cache_prompt=False)                     # warm-up
            for clients in args.clients:
                stats = loadgen.run(client, prompts, clients, args.requests, args.max_tokens, cache_prompt=False, **data.DEFAULT_DECODING)
                stats['slots'] = slots
                runs.append(stats)
                print(f"slots {slots} clients {clients}: {stats['requests_per_second']:.2f} req/s, {stats['output_tokens_per_second']:.0f} out tok/s, "
                      f"TTFT p95 {stats['ttft_s']['p95']:.1f} s, latency p95 {stats['latency_s']['p95']:.1f} s")
    write(args.out, {'model': args.gguf.rsplit('/', 1)[-1], 'engine': 'llama.cpp server', 'environment': environment(),
                     'requests_per_run': args.requests, 'max_tokens': args.max_tokens, 'runs': runs})


if __name__ == '__main__':
    main()
