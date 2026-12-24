# SPDX-License-Identifier: Apache-2.0
"""Fine-tuning against prompting, and the training methods against each other, on BillSum.

    python benchmarks/quality_bench.py --gguf models/gguf --data data/billsum --out results/quality.json

Every system summarizes the same test bills with the same prompt format and greedy decoding, served by
llama.cpp from a 16-bit GGUF so that training is the only thing that differs. Systems whose GGUF file is
missing are skipped, so the script can be re-run as training runs finish. Per-bill outputs are cached under
--cache (keep that folder out of version control); the result file holds aggregates only.

Two test sets: US Congressional bills (the distribution the model was tuned on) and California bills
(BillSum's out-of-distribution test).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import SYSTEMS, billsum, engine, environment, server, write

from sovereign_ai import data, evaluate, metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gguf', required=True, help='folder with <stem>-f16.gguf files')
    ap.add_argument('--data', default=None, help='folder with train.csv, test.csv, ca_test.csv; default: the Hugging Face Hub')
    ap.add_argument('--out', default='results/quality.json')
    ap.add_argument('--cache', default='runs/eval')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--n-ca', type=int, default=50)
    ap.add_argument('--ca-systems', nargs='*', default=['zero_shot', 'lora_r16'])
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--ablation', default='lora_r16', help='system that is also run with plain greedy decoding')
    ap.add_argument('--precision', default='f16')
    args = ap.parse_args()

    sets = {'us': billsum(args.data, 'test', args.n), 'ca': billsum(args.data, 'ca_test', args.n_ca)}
    shot = billsum(args.data, 'train', 1, skip=2000)        # a training bill outside the fine-tuning subset
    rows: dict[tuple[str, str], list] = {}
    for key, (label, stem, shots, seen) in SYSTEMS.items():
        gguf = Path(args.gguf) / f'{stem}-{args.precision}.gguf'
        if (args.only and key not in args.only) or not gguf.exists():
            continue
        with server(gguf) as running:
            for name, examples in sets.items():
                if name == 'ca' and key not in args.ca_systems:
                    continue
                print(f'{key} on {name} ({len(examples)} bills)')
                rows[key, name] = evaluate.generate(engine(running), 'billsum', examples, Path(args.cache) / f'{key}-{name}.jsonl',
                                                    shot if shots else None, log=print,
                                                    decoding=data.DEFAULT_DECODING)

            if key == args.ablation:
                print(f'{key} on us, plain greedy decoding')
                rows[key + '_greedy', 'us'] = evaluate.generate(engine(running), 'billsum', sets['us'], Path(args.cache) / f'{key}-us-greedy.jsonl',
                                                                 log=print)

    result = {'task': 'billsum', 'environment': environment(), 'precision': args.precision,
              'decoding': {'temperature': 0, 'max_new_tokens': 256, **data.DEFAULT_DECODING},
              'max_source_tokens': 768, 'sets': {}, 'paired': {}}
    for name, examples in sets.items():
        systems = {}
        for key, (label, stem, shots, seen) in SYSTEMS.items():
            if (key, name) in rows:
                systems[key] = {'label': label, 'shots': shots, 'training_examples': seen,
                                **evaluate.score('billsum', examples, rows[key, name])}
                if shots:                               # does the model summarize the bill, or repeat the worked example?
                    overlap = [metrics.rouge(r['output'], shot[0].target)['rougeL'] for r in rows[key, name]]
                    systems[key]['overlap_with_example_rougeL'] = sum(overlap) / len(overlap)
                    systems[key]['copies_of_example'] = sum(o > 0.5 for o in overlap) / len(overlap)
        result['sets'][name] = {'n': len(examples), 'systems': systems}
        pairs = {}
        for a, b in (('zero_shot', 'one_shot'), ('zero_shot', 'lora_r16'), ('one_shot', 'lora_r16'), ('lora_r16_s100', 'lora_r4'),
                     ('lora_r16_s100', 'full'), ('lora_r4', 'full'), ('lora_r16_s100', 'lora_r16')):
            if (a, name) in rows and (b, name) in rows:
                pairs[f'{b} - {a}'] = {m: evaluate.paired('billsum', examples, rows[a, name], rows[b, name], m) for m in ('rouge1', 'rouge2', 'rougeL')}
        result['paired'][name] = pairs
    if (args.ablation + '_greedy', 'us') in rows:
        greedy = rows[args.ablation + '_greedy', 'us']
        result['decoding_ablation'] = {'system': args.ablation, 'greedy': evaluate.score('billsum', sets['us'], greedy),
                                       'chosen - greedy': {m: evaluate.paired('billsum', sets['us'], greedy, rows[args.ablation, 'us'], m)
                                                           for m in ('rouge1', 'rouge2', 'rougeL')}}
    write(args.out, result)
    for name, block in result['sets'].items():
        for key, s in block['systems'].items():
            print(f"{name} {key:<14} R1 {s['rouge1']:.3f}  R2 {s['rouge2']:.3f}  RL {s['rougeL']:.3f}  words {s['words']:.0f}  "
                  f"repeats {s['repeated_3grams']:.2f}  copied {s['copied_4grams']:.2f}")


if __name__ == '__main__':
    main()
