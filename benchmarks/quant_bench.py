# SPDX-License-Identifier: Apache-2.0
"""Quantization trade-off: file size, memory, speed and summary quality at each precision.

    python benchmarks/quant_bench.py --f16 models/gguf/lora-r16-f16.gguf --data data/billsum --out results/quantization.json

The fine-tuned model is quantized with llama-quantize to each level and every level summarizes the same test
bills. Besides ROUGE against the human summary, each level is compared with the 16-bit model's own output
(ROUGE-L between the two), which shows how much the quantized model's behaviour moved even when the score
against the reference did not. Run on an otherwise idle machine: speed is part of the result.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import billsum, engine, environment, server, write

from sovereign_ai import data, evaluate, export, metrics
from sovereign_ai.loadgen import percentile


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--f16', required=True)
    ap.add_argument('--data', default=None)
    ap.add_argument('--out', default='results/quantization.json')
    ap.add_argument('--cache', default='runs/eval')
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--levels', nargs='*', default=export.LEVELS)
    args = ap.parse_args()
    f16 = Path(args.f16)
    examples = billsum(args.data, 'test', args.n)
    levels, reference_rows = {}, None
    for level in args.levels:
        gguf = f16 if level == 'F16' else f16.with_name(f16.stem.rsplit('-', 1)[0] + f'-{level.lower()}.gguf')
        if not gguf.exists():
            export.quantize(f16, level)
        with server(gguf) as running:
            print(level)
            cache = Path(args.cache) / f'quant-{level.lower()}.jsonl'
            fresh = not cache.exists()
            rows = evaluate.generate(engine(running), 'billsum', examples, cache, log=print, decoding=data.DEFAULT_DECODING)
            rss = running.rss_mb()
        reference_rows = reference_rows or rows
        summary = evaluate.score('billsum', examples, rows)
        agreement = [metrics.rouge(r['output'], ref['output'])['rougeL'] for r, ref in zip(rows, reference_rows)]
        generation = [(r['completion_tokens'] - 1) / (r['total_s'] - r['ttft_s']) for r in rows if r['completion_tokens'] > 1 and r['total_s'] > r['ttft_s']]
        prompt = [r['prompt_tokens'] / r['ttft_s'] for r in rows if r['ttft_s'] > 0]
        parameters = 134_515_008
        levels[level] = {'file_mb': gguf.stat().st_size / 1e6, 'bits_per_weight': gguf.stat().st_size * 8 / parameters,
                         'rss_mb': rss if fresh else None, **{k: summary[k] for k in ('rouge1', 'rouge2', 'rougeL', 'rougeL_ci', 'words', 'repeated_3grams')},
                         'agreement_with_f16_rougeL': sum(agreement) / len(agreement),
                         'identical_to_f16': sum(r['output'] == ref['output'] for r, ref in zip(rows, reference_rows)) / len(rows),
                         'generation_tokens_per_second': percentile(generation, 50) if fresh else None,
                         'prompt_tokens_per_second': percentile(prompt, 50) if fresh else None,
                         'latency_p50_s': summary['latency_s']['p50'] if fresh else None,
                         'paired_vs_f16': evaluate.paired('billsum', examples, reference_rows, rows, 'rougeL')}
    write(args.out, {'model': f16.name, 'n': len(examples), 'environment': environment(), 'levels': levels,
                     'note': 'speed and memory are recorded only when a level is generated in this run (not when read from the cache)'})
    for level, s in levels.items():
        speed = f"{s['generation_tokens_per_second']:.0f}" if s['generation_tokens_per_second'] else '-'
        print(f"{level:<7} {s['file_mb']:6.0f} MB  {s['bits_per_weight']:4.1f} bpw  RL {s['rougeL']:.3f}  agree {s['agreement_with_f16_rougeL']:.2f}  {speed} tok/s")


if __name__ == '__main__':
    main()
