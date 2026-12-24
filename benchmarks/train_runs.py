# SPDX-License-Identifier: Apache-2.0
"""The training runs behind the published results: one LoRA run with checkpoints, and two runs for the method comparison.

    python benchmarks/train_runs.py --model models/smollm2-135m-instruct --data data/billsum/train.csv --runs runs

Every run sees the same examples in the same order with the same number of examples per step, and uses a
constant learning rate after warm-up, so the checkpoints of the long run are valid shorter runs. Finished
runs are skipped and interrupted ones resume. Sizes are set for a two-core CPU; raise them on real hardware.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from sovereign_ai.train import TrainConfig, train

RUNS = {
    # name: (method, rank, optimizer steps, checkpoints)
    'lora-r16': ('lora', 16, 150, [50, 100]),
    'lora-r4': ('lora', 4, 100, []),
    'full': ('full', 0, 100, []),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', default=None, help='BillSum training file; default: download from the Hugging Face Hub')
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--only', nargs='*', choices=sorted(RUNS))
    ap.add_argument('--scale', type=float, default=1.0, help='multiply the number of steps (and checkpoints)')
    ap.add_argument('--threads', type=int, default=None)
    args = ap.parse_args()
    for name, (method, rank, steps, saves) in RUNS.items():
        if args.only and name not in args.only:
            continue
        out = Path(args.runs) / name
        if (out / 'run.json').exists():
            print(f'{name}: done, skipping')
            continue
        steps = int(steps * args.scale)
        cfg = TrainConfig(model=args.model, out=str(out), task='billsum', data=args.data, method=method, rank=rank or 16,
                          steps=steps, grad_accum=4, schedule='constant', n_train=1600, n_dev=24, eval_every=25,
                          save_steps=[int(s * args.scale) for s in saves], threads=args.threads, resume=True)
        print(f'== {name}')
        train(cfg)


if __name__ == '__main__':
    main()
