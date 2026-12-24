# SPDX-License-Identifier: Apache-2.0
"""From a training run to files a server can load.

    merge      fold a LoRA adapter into the base weights           -> a plain Hugging Face model folder
    to_gguf    convert a model folder to GGUF (llama.cpp script)   -> model-f16.gguf
    quantize   reduce precision with llama-quantize                -> model-q4_k_m.gguf, ...
    adapter_to_gguf   keep the adapter separate                    -> adapter.gguf, loaded with --lora

Each step records what it produced in ``manifest.json`` (file, size, SHA-256, how it was made), so a deployed
file can be traced back to a base model, an adapter and a training run. ``verify`` re-hashes the files.

The llama.cpp tools are found through LLAMA_CPP_DIR (a source checkout with a ``build/`` folder), or through
LLAMA_QUANTIZE / PATH for the binary.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .train import file_sha256

# Quantization levels offered by default, highest precision first. Bits per weight are nominal;
# the manifest records the measured file size.
LEVELS = ['F16', 'Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q3_K_M', 'Q2_K']


def llama_cpp_dir() -> Path:
    folder = os.environ.get('LLAMA_CPP_DIR')
    if not folder or not Path(folder).is_dir():
        raise RuntimeError('Set LLAMA_CPP_DIR to a llama.cpp checkout (it provides convert_hf_to_gguf.py); see docs/deployment.md')
    return Path(folder)


def quantize_binary() -> str:
    path = os.environ.get('LLAMA_QUANTIZE') or shutil.which('llama-quantize')
    if not path and os.environ.get('LLAMA_CPP_DIR'):
        candidate = Path(os.environ['LLAMA_CPP_DIR']) / 'build' / 'bin' / 'llama-quantize'
        path = str(candidate) if candidate.exists() else None
    if not path:
        raise RuntimeError('llama-quantize not found; set LLAMA_QUANTIZE or LLAMA_CPP_DIR')
    return path


def _run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'{Path(command[0]).name} failed:\n{(result.stderr or result.stdout)[-1500:]}')


def record(folder: Path, name: str, entry: dict) -> dict:
    """Add or replace a file's entry in the folder's manifest."""
    path = folder / 'manifest.json'
    manifest = json.loads(path.read_text()) if path.exists() else {'files': {}}
    file = folder / name
    manifest['files'][name] = {'bytes': file.stat().st_size, 'sha256': file_sha256(file),
                               'created': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **entry}
    path.write_text(json.dumps(manifest, indent=1))
    return manifest['files'][name]


def verify(folder: str | Path) -> list[dict]:
    """Re-hash every file in a manifest; each row says whether it still matches."""
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    rows = []
    for name, entry in manifest['files'].items():
        file = folder / name
        rows.append({'file': name, 'present': file.exists(), 'ok': file.exists() and file_sha256(file) == entry['sha256']})
    return rows


def merge(base: str, adapter: str, out: str | Path) -> Path:
    """Fold a LoRA adapter into the base model and save a standalone model folder."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = Path(out)
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32), adapter).merge_and_unload()
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(adapter).save_pretrained(out)
    run = Path(adapter) / 'run.json'
    provenance = {'base': base, 'adapter': adapter}
    if run.exists():
        info = json.loads(run.read_text())
        provenance.update(base_model=info.get('base_model'), data_fingerprint=info.get('data_fingerprint'), method=info.get('method'))
    (out / 'PROVENANCE.json').write_text(json.dumps(provenance, indent=1))
    return out


def to_gguf(model_dir: str | Path, out_dir: str | Path, name: str = 'model', outtype: str = 'f16') -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f'{name}-{outtype}.gguf'
    _run([sys.executable, str(llama_cpp_dir() / 'convert_hf_to_gguf.py'), str(model_dir), '--outfile', str(target), '--outtype', outtype])
    provenance = Path(model_dir) / 'PROVENANCE.json'
    record(out_dir, target.name, {'step': 'convert', 'source': str(model_dir), 'precision': outtype.upper(),
                                  'provenance': json.loads(provenance.read_text()) if provenance.exists() else None})
    return target


def quantize(source: str | Path, level: str, out_dir: str | Path | None = None) -> Path:
    source = Path(source)
    out_dir = Path(out_dir or source.parent)
    stem = source.stem.rsplit('-', 1)[0]
    target = out_dir / f'{stem}-{level.lower()}.gguf'
    _run([quantize_binary(), str(source), str(target), level])
    record(out_dir, target.name, {'step': 'quantize', 'source': source.name, 'precision': level})
    return target


def adapter_to_gguf(base: str, adapter: str | Path, out_dir: str | Path, name: str = 'adapter') -> Path:
    """Convert a PEFT adapter to a GGUF adapter that llama.cpp applies at load time (``--lora``)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f'{name}.gguf'
    _run([sys.executable, str(llama_cpp_dir() / 'convert_lora_to_gguf.py'), str(adapter), '--base', str(base), '--outfile', str(target),
          '--outtype', 'f16'])
    record(out_dir, target.name, {'step': 'adapter', 'source': str(adapter), 'base': str(base)})
    return target


def export(base: str, out_dir: str | Path, adapter: str | None = None, levels: list[str] | None = None, name: str = 'model',
           keep_merged: bool = False, log=print) -> dict:
    """Merge (when an adapter is given), convert to GGUF and quantize to each level. Returns the manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir: Path | str = base
    if adapter:
        log('merging the adapter into the base model')
        model_dir = merge(base, adapter, out_dir / 'merged')
    log('converting to GGUF (16-bit)')
    f16 = to_gguf(model_dir, out_dir, name)
    for level in levels or ['Q4_K_M']:
        if level.upper() != 'F16':
            log(f'quantizing to {level}')
            quantize(f16, level.upper(), out_dir)
    if adapter and not keep_merged:
        shutil.rmtree(out_dir / 'merged', ignore_errors=True)
    return json.loads((out_dir / 'manifest.json').read_text())
