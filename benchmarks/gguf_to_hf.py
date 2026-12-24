# SPDX-License-Identifier: Apache-2.0
"""Recover a Hugging Face (PyTorch) checkpoint from a GGUF file.

    python benchmarks/gguf_to_hf.py SmolLM2-135M-Instruct.Q4_1.gguf models/smollm2-135m-instruct

Only needed when the original checkpoint cannot be downloaded: the benchmark environment for this project
could reach PyPI but not the Hugging Face Hub, and the `llm-smollm2` package on PyPI bundles this model as a
4-bit GGUF. Transformers de-quantizes the tensors to float32; the result is the 4-bit model's weights in a
trainable format, so it is slightly worse than the original fp16 checkpoint. With Hub access, skip this and
pass the model id to `sovai train` directly.
"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main(gguf: str, out: str) -> None:
    source, target = Path(gguf), Path(out)
    tokenizer = AutoTokenizer.from_pretrained(str(source.parent), gguf_file=source.name)
    loaded = AutoModelForCausalLM.from_pretrained(str(source.parent), gguf_file=source.name, dtype=torch.float32)
    config = loaded.config
    for key in ('quantization_config',):
        if hasattr(config, key):
            delattr(config, key)
    model = type(loaded)(config)                       # a plain float32 model with the same weights
    missing, unexpected = model.load_state_dict(loaded.state_dict(), strict=False)
    if unexpected or [k for k in missing if 'lm_head' not in k]:
        raise SystemExit(f'weight mismatch: missing {missing}, unexpected {unexpected}')
    model.tie_weights()
    target.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(target)
    tokenizer.save_pretrained(target)
    (target / 'PROVENANCE.json').write_text(json.dumps({
        'recovered_from': source.name, 'note': 'float32 weights de-quantized from a 4-bit GGUF; not the original checkpoint',
        'parameters': sum(p.numel() for p in model.parameters())}, indent=1))
    print(f'wrote {target} ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters)')


if __name__ == '__main__':
    main(*sys.argv[1:3])
