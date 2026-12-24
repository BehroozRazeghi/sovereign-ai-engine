# SPDX-License-Identifier: Apache-2.0
"""The same task through a hosted frontier model, for comparison with the self-hosted one.

    python benchmarks/frontier_bench.py --model claude-haiku-5-5 --tokenizer models/smollm2-135m-instruct --data data/billsum

This sends the test bills to the provider. BillSum is public legislation, so that is fine for the benchmark;
it is exactly what you would not do with your own documents. The hosted model gets the same instruction and,
by default, the same truncated bill text as the local model (cut with the local tokenizer), so the
comparison is like for like. --full-text sends whole bills instead, which is the hosted model's real
advantage on long documents.

Claude: sign in with `ant auth login` (or set ANTHROPIC_API_KEY). Other providers: --base-url with an
OpenAI-compatible endpoint and the key in SOVAI_FRONTIER_KEY.

Claude models think before answering, and thinking is billed as output. --effort sets how much (default
low). --thinking off turns it off where the model allows that (Claude Haiku 5.5 does, Claude Sonnet 5.6
does not). Token counts and cost in the result include thinking.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from common import billsum, environment, write

from sovereign_ai import cost, data, evaluate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='claude-haiku-5-5')
    ap.add_argument('--base-url', default=None, help='OpenAI-compatible endpoint; default: the Anthropic API')
    ap.add_argument('--tokenizer', default=None, help='local model folder whose tokenizer cuts the bills to --max-source-tokens')
    ap.add_argument('--full-text', action='store_true')
    ap.add_argument('--effort', default='low', choices=['low', 'medium', 'high', 'xhigh', 'max'])
    ap.add_argument('--thinking', default='default', choices=['default', 'off'])
    ap.add_argument('--answer-tokens', type=int, default=1024, help='room for the summary itself')
    ap.add_argument('--data', default=None)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--max-source-tokens', type=int, default=768)
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--out', default=None)
    ap.add_argument('--cache', default='runs/eval')
    args = ap.parse_args()
    if not args.full_text and not args.tokenizer:
        ap.error('pass --tokenizer <local model folder> (same input as the local model) or --full-text')

    if args.base_url:
        from sovereign_ai.engines import OpenAIEngine
        engine = OpenAIEngine(args.base_url, args.model, os.environ.get('SOVAI_FRONTIER_KEY'))
    else:
        from sovereign_ai.frontier import AnthropicBaseline
        engine = AnthropicBaseline(args.model, args.effort, args.thinking, args.answer_tokens)
    if args.full_text:
        def truncate(text, n):
            return text
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

        def truncate(text, n):
            return data.truncate(text, tokenizer, n)

    examples = billsum(args.data, 'test', args.n)
    tag = f"{args.model.replace('/', '_')}{'-nothinking' if args.thinking == 'off' else ''}{'-full' if args.full_text else ''}"
    rows = evaluate.generate(engine, 'billsum', examples, Path(args.cache) / f'frontier-{tag}-{args.effort}.jsonl', max_source_tokens=args.max_source_tokens,
                             concurrency=args.concurrency, truncate=truncate, log=print)
    summary = evaluate.score('billsum', examples, rows)
    prices = cost.API_PRICES.get(args.model)
    if prices:
        summary['list_price_per_mtok'] = {'input': prices[0], 'output': prices[1]}
        summary['cost_per_request'] = (summary['prompt_tokens_mean'] * prices[0] + summary['completion_tokens_mean'] * prices[1]) / 1e6
    summary['ttft_s'] = {'p50': sorted(r['ttft_s'] for r in rows)[len(rows) // 2]}
    settings = {} if args.base_url else {'effort': args.effort, 'thinking': args.thinking, 'answer_tokens': args.answer_tokens,
                                         'note': 'completion tokens and cost include thinking tokens'}
    write(args.out or f'results/frontier_{tag}.json', {'model': args.model, 'input': 'full text' if args.full_text else f'first {args.max_source_tokens} tokens',
                                                        **settings,
                                                        'environment': environment(), **summary})
    print(f"{args.model}: ROUGE-1 {summary['rouge1']:.3f}  ROUGE-2 {summary['rouge2']:.3f}  ROUGE-L {summary['rougeL']:.3f}  words {summary['words']:.0f}  "
          f"cut off {summary['cut_off']:.0%}  latency p50 {summary['latency_s']['p50']:.1f} s" + (f"  ${summary['cost_per_request']:.5f} per request" if prices else ''))


if __name__ == '__main__':
    main()
