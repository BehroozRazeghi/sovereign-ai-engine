# SPDX-License-Identifier: Apache-2.0
"""Choose the decoding settings on development bills, before any test bill is scored.

    python benchmarks/decoding_dev.py --gguf models/gguf/lora-r16-s50-f16.gguf --data data/billsum --out results/decoding.json

Small models repeat themselves under plain greedy decoding. This script tries a few standard remedies on
bills from the training split that were not used for training, and reports ROUGE and the share of repeated
trigrams for each. The rule, fixed before looking at test bills: take the best ROUGE-L; among settings within
0.01 of it, take the one that repeats least. That setting is then used for every system in the test runs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import billsum, engine, environment, server, write

from sovereign_ai import evaluate

SETTINGS = {
    'greedy': {},
    'repeat_penalty_1.1': {'repeat_penalty': 1.1},
    'repeat_penalty_1.2': {'repeat_penalty': 1.2},
    'repeat_penalty_1.3': {'repeat_penalty': 1.3},
    'dry': {'dry_multiplier': 0.8, 'dry_base': 1.75, 'dry_allowed_length': 2},
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gguf', required=True)
    ap.add_argument('--data', default=None)
    ap.add_argument('--out', default='results/decoding.json')
    ap.add_argument('--cache', default='runs/eval')
    ap.add_argument('--n', type=int, default=30)
    args = ap.parse_args()
    examples = billsum(args.data, 'train', args.n, skip=2100)             # training-split bills outside the fine-tuning subset
    results = {}
    with server(args.gguf) as running:
        for name, decoding in SETTINGS.items():
            rows = evaluate.generate(engine(running), 'billsum', examples, Path(args.cache) / f'dev-{name}.jsonl', decoding=decoding)
            s = evaluate.score('billsum', examples, rows)
            results[name] = {'decoding': decoding, **{k: s[k] for k in ('rouge1', 'rouge2', 'rougeL', 'words', 'repeated_3grams', 'cut_off')}}
            print(f"{name:<20} RL {s['rougeL']:.3f}  R1 {s['rouge1']:.3f}  repeats {s['repeated_3grams']:.2f}  cut off {s['cut_off']:.2f}  words {s['words']:.0f}")
    top = max(r['rougeL'] for r in results.values())
    best = min((k for k in results if results[k]['rougeL'] >= top - 0.01), key=lambda k: results[k]['repeated_3grams'])
    write(args.out, {'model': Path(args.gguf).name, 'n': len(examples), 'split': 'development (training-split bills not used for training)',
                     'environment': environment(), 'settings': results,
                     'rule': 'best ROUGE-L; among settings within 0.01 of it, the fewest repeated trigrams', 'chosen': best, 'chosen_decoding': SETTINGS[best]})


if __name__ == '__main__':
    main()
