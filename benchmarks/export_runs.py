# SPDX-License-Identifier: Apache-2.0
"""Turn the base model and every finished training run (and its checkpoints) into 16-bit GGUF files.

    LLAMA_CPP_DIR=... python benchmarks/export_runs.py --base models/smollm2-135m-instruct --runs runs --out models/gguf
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from sovereign_ai import export


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', required=True)
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--out', default='models/gguf')
    args = ap.parse_args()
    out = Path(args.out)
    jobs = [('base', args.base, None)]
    for run in sorted(Path(args.runs).iterdir()):
        if not run.is_dir() or run.name == 'eval':
            continue
        folders = [(f'{run.name}-s{p.name.split("-")[1]}', p) for p in sorted(run.glob('step-*'))]
        if (run / 'run.json').exists():
            folders.append((run.name, run))
        for name, folder in folders:
            adapter = (folder / 'adapter_config.json').exists()
            jobs.append((name, args.base if adapter else str(folder), str(folder) if adapter else None))
    for name, base, adapter in jobs:
        if (out / f'{name}-f16.gguf').exists():
            continue
        print(f'== {name}')
        if adapter:
            merged = export.merge(base, adapter, out / f'_merged-{name}')
            export.to_gguf(merged, out, name)
            shutil.rmtree(merged)
        else:
            export.to_gguf(base, out, name)


if __name__ == '__main__':
    main()
