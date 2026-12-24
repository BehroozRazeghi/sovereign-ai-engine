# SPDX-License-Identifier: Apache-2.0
"""Two ways to deploy a LoRA adapter: merged into the base, or applied to the base when the server starts.

    python benchmarks/adapter_check.py --base models/smollm2-135m-instruct --adapter runs/lora-r16 --data data/billsum

Merging gives one file and no runtime cost. Keeping the adapter apart lets one base model serve several
tasks (each adapter is a few megabytes). This check confirms that the two produce the same summaries, so
the choice is an operational one.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from common import billsum, engine, environment, server, write

from sovereign_ai import data, evaluate, export, metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', required=True)
    ap.add_argument('--adapter', required=True)
    ap.add_argument('--data', default=None)
    ap.add_argument('--out', default='results/adapter_modes.json')
    ap.add_argument('--n', type=int, default=20)
    args = ap.parse_args()
    examples = billsum(args.data, 'test', args.n)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        merged = export.to_gguf(export.merge(args.base, args.adapter, tmp / 'merged'), tmp, 'merged')
        base = export.to_gguf(args.base, tmp, 'base')
        adapter = export.adapter_to_gguf(args.base, args.adapter, tmp)
        outputs = {}
        for name, gguf, options in (('merged', merged, {}), ('adapter_at_load', base, {'lora': [str(adapter)]})):
            with server(gguf, **options) as running:
                outputs[name] = evaluate.generate(engine(running), 'billsum', examples, decoding=data.DEFAULT_DECODING)
        sizes = {'merged_gguf_mb': merged.stat().st_size / 1e6, 'base_gguf_mb': base.stat().st_size / 1e6, 'adapter_gguf_mb': adapter.stat().st_size / 1e6}
    pairs = list(zip(outputs['merged'], outputs['adapter_at_load']))
    agreement = [metrics.rouge(a['output'], b['output'])['rougeL'] for a, b in pairs]
    result = {'n': len(examples), 'environment': environment(), **sizes,
              'identical_outputs': sum(a['output'] == b['output'] for a, b in pairs) / len(pairs),
              'rougeL_between_outputs': sum(agreement) / len(agreement),
              'rougeL_vs_reference': {name: evaluate.score('billsum', examples, rows)['rougeL'] for name, rows in outputs.items()}}
    write(args.out, result)
    print(f"identical summaries: {result['identical_outputs']:.0%}; ROUGE-L between the two: {result['rougeL_between_outputs']:.3f}")


if __name__ == '__main__':
    main()
