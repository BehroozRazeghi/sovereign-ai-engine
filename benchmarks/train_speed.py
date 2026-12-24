# SPDX-License-Identifier: Apache-2.0
"""Training speed and memory per method, measured in isolation.

    python benchmarks/train_speed.py --model models/smollm2-135m-instruct --data data/billsum/train.csv

The long training runs share the machine with whatever else is going on, so their wall-clock times are only
indicative. This script runs a few optimizer steps per method on the same bills in a fresh process each, on
an otherwise idle machine, and records seconds per bill and peak memory.
"""
from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

from common import environment, write

METHODS = {'lora-r4': ('lora', 4), 'lora-r16': ('lora', 16), 'full': ('full', 16)}


def measure(model: str, data: str | None, method: str, rank: int, steps: int) -> dict:
    import torch

    from sovereign_ai import data as data_mod
    from sovereign_ai.train import TrainConfig, collate, encode, load_model
    cfg = TrainConfig(model=model, out='unused', method=method, rank=rank)
    net, tokenizer = load_model(cfg)
    examples = data_mod.load('billsum', 'train', data, n=steps)
    encoded = [encode(tokenizer, data_mod.TASKS['billsum'], e, cfg.max_source_tokens, cfg.max_target_tokens) for e in examples]
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-5)
    net.train()
    seconds = []
    for item in encoded:
        start = time.perf_counter()
        ids, labels, mask = collate([item], tokenizer.pad_token_id or 0)
        net(input_ids=ids, attention_mask=mask, labels=labels).loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        seconds.append(time.perf_counter() - start)
    timed = sorted(seconds[1:])                                 # the first step includes warm-up
    return {'seconds_per_bill': timed[len(timed) // 2], 'tokens_per_bill': sum(len(i[0]) for i in encoded) / len(encoded),
            'peak_memory_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 'threads': torch.get_num_threads(),
            'trainable_parameters': sum(p.numel() for p in net.parameters() if p.requires_grad)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', default=None)
    ap.add_argument('--out', default='results/train_speed.json')
    ap.add_argument('--steps', type=int, default=8)
    ap.add_argument('--one', default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        method, rank = METHODS[args.one]
        print(json.dumps(measure(args.model, args.data, method, rank, args.steps)))
        return
    # The bills go to each child in a small file, so loading the full dataset does not count towards its peak memory.
    import tempfile

    from sovereign_ai import data as data_mod
    examples = data_mod.load('billsum', 'train', args.data, n=args.steps)
    with tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False) as f:
        for e in examples:
            f.write(json.dumps({'text': e.source, 'summary': e.target, 'title': ''}) + '\n')
    results = {}
    for name in METHODS:
        command = [sys.executable, __file__, '--model', args.model, '--steps', str(args.steps), '--one', name, '--data', f.name]
        results[name] = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
        print(f"{name:<9} {results[name]['seconds_per_bill']:.1f} s per bill, peak memory {results[name]['peak_memory_mb']:.0f} MB")
    Path(f.name).unlink()
    write(args.out, {'environment': environment(), 'steps': args.steps, 'batch_size': 1, 'methods': results})


if __name__ == '__main__':
    main()
