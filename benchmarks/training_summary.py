# SPDX-License-Identifier: Apache-2.0
"""Collect the training runs' manifests into one result file (parameters, adapter size, time, loss curve).

    python benchmarks/training_summary.py --runs runs --out results/training.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import environment, write


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--out', default='results/training.json')
    args = ap.parse_args()
    runs = {}
    for manifest in sorted(Path(args.runs).glob('*/run.json')):
        run = json.loads(manifest.read_text())
        adapter = run['method'] != 'full'
        cfg = run['config']
        runs[manifest.parent.name] = {
            'method': run['method'], 'rank': cfg['rank'] if adapter else None, 'targets': cfg['targets'] if adapter else None,
            'base_parameters': run['total_parameters'] - (run['trainable_parameters'] if adapter else 0),
            'trainable_parameters': run['trainable_parameters'],
            'trainable_share_of_base': run['trainable_parameters'] / (run['total_parameters'] - (run['trainable_parameters'] if adapter else 0)),
            'artifact_mb': run['artifact_mb'], 'learning_rate': run['learning_rate'], 'schedule': cfg['schedule'], 'steps': cfg['steps'],
            'examples_per_step': run['examples_per_step'], 'examples_seen': cfg['steps'] * run['examples_per_step'],
            'max_source_tokens': cfg['max_source_tokens'], 'max_target_tokens': cfg['max_target_tokens'],
            'train_minutes': run['train_seconds'] / 60, 'seconds_per_example': run['train_seconds'] / (cfg['steps'] * run['examples_per_step']),
            'threads': run['threads'], 'device': run['device'], 'data_fingerprint': run['data_fingerprint'], 'seed': cfg['seed'],
            'history': [{k: h.get(k) for k in ('step', 'train_loss', 'dev_loss', 'seconds', 'examples_seen')} for h in run['history']]}
    write(args.out, {'environment': environment(), 'runs': runs})


if __name__ == '__main__':
    main()
