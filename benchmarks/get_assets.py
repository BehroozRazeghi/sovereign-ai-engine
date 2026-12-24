# SPDX-License-Identifier: Apache-2.0
"""Download the base model and BillSum from the Hugging Face Hub and check them.

    python benchmarks/get_assets.py                 # writes models/smollm2-135m-instruct and data/billsum/*.csv

Needs `pip install huggingface_hub datasets`. After the download it compares the record counts with the
BillSum paper and the fingerprint of the test subset with the one stored in results/quality.json, which
tells you whether your data selects the same test bills as the published results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sovereign_ai import data

EXPECTED = {'train': 18949, 'test': 3269, 'ca_test': 1237}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='HuggingFaceTB/SmolLM2-135M-Instruct')
    ap.add_argument('--model-dir', default='models/smollm2-135m-instruct')
    ap.add_argument('--data-dir', default='data/billsum')
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    if not (Path(args.model_dir) / 'config.json').exists():
        snapshot_download(args.model, local_dir=args.model_dir, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja', '*.model'],
                          ignore_patterns=['onnx/*', 'runs/*'])
    weights = sorted(p.name for p in Path(args.model_dir).glob('*.safetensors'))
    print(f'model: {args.model_dir} ({", ".join(weights) or "NO WEIGHTS FOUND"})')

    from datasets import load_dataset
    folder = Path(args.data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for split, expected in EXPECTED.items():
        target = folder / f'{split}.csv'
        if not target.exists():
            try:
                rows = load_dataset('FiscalNote/billsum', split=split)
            except Exception:                       # the dataset's earlier name on the Hub
                rows = load_dataset('billsum', split=split)
            rows.to_csv(str(target), index=False)
        count = len(data.load('billsum', split, target))
        print(f'{split}: {count} records ({"matches" if count == expected else "DIFFERS FROM"} the {expected} in the BillSum paper)')

    published = Path('results/quality.json')
    if published.exists():
        quality = json.loads(published.read_text())
        for name, split in (('us', 'test'), ('ca', 'ca_test')):
            block = quality['sets'][name]
            stored = next(iter(block['systems'].values()))['data_fingerprint']
            mine = data.fingerprint(data.load('billsum', split, folder / f'{split}.csv', n=block['n']))
            print(f'{split}: first {block["n"]} bills {"are the same as" if mine == stored else "DIFFER from"} the published subset ({mine} / {stored})')


if __name__ == '__main__':
    main()
