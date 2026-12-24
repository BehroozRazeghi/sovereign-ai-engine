# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the benchmark scripts: data locations, the systems under test, a quiet-machine server."""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

from sovereign_ai import data
from sovereign_ai.engines import LlamaCppServer, OpenAIEngine

# Systems compared in the quality benchmark: key -> (label, GGUF stem, worked examples in the prompt, training examples seen)
SYSTEMS = {
    'zero_shot': ('Prompt only', 'base', 0, 0),
    'one_shot': ('Prompt with one example', 'base', 1, 0),
    'lora_r16_s50': ('LoRA r=16, 200 examples', 'lora-r16-s50', 0, 200),
    'lora_r16_s100': ('LoRA r=16, 400 examples', 'lora-r16-s100', 0, 400),
    'lora_r16': ('LoRA r=16, 600 examples', 'lora-r16', 0, 600),
    'lora_r4': ('LoRA r=4, 400 examples', 'lora-r4', 0, 400),
    'full': ('Full fine-tuning, 400 examples', 'full', 0, 400),
}


def billsum(data_dir: str | None, split: str, n: int | None = None, skip: int = 0):
    """A BillSum split from local CSV files (``train.csv``, ``test.csv``, ``ca_test.csv``) or from the Hub."""
    path = Path(data_dir) / f'{split}.csv' if data_dir else None
    return data.load('billsum', split, path, n=n, skip=skip)


def server(gguf: str | Path, slots: int = 1, threads: int | None = None, **options):
    return LlamaCppServer(gguf, parallel=slots, ctx_per_slot=2048, threads=threads or os.cpu_count(), cache_ram_mb=256, **options)


def engine(running) -> OpenAIEngine:
    return OpenAIEngine(running.base_url)


def environment() -> dict:
    cpu = ''
    try:
        cpu = next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name'))
    except (OSError, StopIteration):
        pass
    return {'cpu': cpu, 'cpu_threads': os.cpu_count(), 'platform': platform.platform(), 'python': platform.python_version(),
            'date': time.strftime('%Y-%m-%d')}


def write(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + '\n')
    print(f'wrote {path}')
