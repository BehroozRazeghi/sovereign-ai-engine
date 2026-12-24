# SPDX-License-Identifier: Apache-2.0
"""What the KV cache buys, measured two ways.

    python benchmarks/kv_cache_bench.py --model models/merged --gguf models/gguf/lora-r16-q4_k_m.gguf --data data/billsum

1. Within one request (PyTorch, ``use_cache`` on and off): with the cache each new token attends over stored
   keys and values; without it the whole sequence is recomputed for every token, so the time per token grows
   with the length of the text so far.
2. Across requests (llama.cpp prompt cache): requests that share a long prefix (instructions plus a worked
   example) reuse the stored state of that prefix, so only the new part of the prompt is processed before
   the first token.
"""
from __future__ import annotations

import argparse

from common import billsum, engine, environment, server, write

from sovereign_ai import data
from sovereign_ai.loadgen import percentile


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, help='Hugging Face model folder (merged fine-tuned model or the base)')
    ap.add_argument('--gguf', required=True)
    ap.add_argument('--data', default=None)
    ap.add_argument('--out', default='results/kv_cache.json')
    ap.add_argument('--lengths', type=int, nargs='+', default=[16, 32, 64])
    ap.add_argument('--documents', type=int, default=2)
    ap.add_argument('--requests', type=int, default=8)
    args = ap.parse_args()
    task = data.TASKS['billsum']
    examples = billsum(args.data, 'test', max(args.documents, args.requests), skip=200)

    from sovereign_ai.engines import TransformersEngine
    local = TransformersEngine(args.model)
    generation = []
    for length in args.lengths:
        for cached in (True, False):
            seconds, prompt_tokens = [], []
            for example in examples[:args.documents]:
                source = data.truncate(example.source, local.tokenizer, 768)
                result = local.chat(task.messages(source), length, use_cache=cached, min_tokens=length)
                seconds.append(result.total_s)
                prompt_tokens.append(result.prompt_tokens)
            generation.append({'new_tokens': length, 'kv_cache': cached, 'seconds': sum(seconds) / len(seconds),
                               'prompt_tokens': sum(prompt_tokens) / len(prompt_tokens)})
            print(f"{length} new tokens, cache {'on ' if cached else 'off'}: {generation[-1]['seconds']:.1f} s")

    shot = billsum(args.data, 'train', 1, skip=2000)
    prefix = []
    with server(args.gguf) as running:
        client = engine(running)
        shots = [data.Example(s.id, client.truncate(s.source, 384), s.target) for s in shot]
        prompts = [task.messages(client.truncate(e.source, 384), shots) for e in examples[:args.requests]]
        for cached in (False, True):
            client.chat(prompts[-1], 4, cache_prompt=cached)                    # leaves the shared prefix in the slot when caching
            results = [client.chat(p, 16, cache_prompt=cached) for p in prompts[:-1]]
            prefix.append({'prompt_cache': cached, 'ttft_p50_s': percentile([r.ttft_s for r in results], 50),
                           'prompt_tokens': sum(r.prompt_tokens for r in results) / len(results),
                           'cached_tokens': sum(r.cached_tokens for r in results) / len(results)})
            print(f"prompt cache {'on ' if cached else 'off'}: first token after {prefix[-1]['ttft_p50_s']:.2f} s "
                  f"({prefix[-1]['cached_tokens']:.0f} of {prefix[-1]['prompt_tokens']:.0f} prompt tokens from cache)")
    write(args.out, {'environment': environment(), 'within_request': generation, 'across_requests': prefix})


if __name__ == '__main__':
    main()
