# SPDX-License-Identifier: Apache-2.0
"""Fine-tuning: LoRA, QLoRA and full fine-tuning of a causal language model on a task.

    lora    The base model stays frozen in its normal precision; small low-rank matrices are trained on top
            of chosen layers. Runs on a CPU for small models.
    qlora   The same, with the frozen base loaded in 4-bit (NF4) to fit a larger model into GPU memory.
            Needs a CUDA GPU and the `qlora` extra (bitsandbytes).
    full    Every weight is trained. The reference point for what the adapters give up.

The loss is computed on the answer only (the prompt tokens are masked), prompts are built by the task so
they match evaluation and serving, and every run writes ``run.json`` with its configuration, parameter
counts, timings, loss curve and fingerprints of the data and the base model.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import data as data_mod

ATTENTION = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
ALL_LINEAR = ATTENTION + ['gate_proj', 'up_proj', 'down_proj']


@dataclass
class TrainConfig:
    model: str                                  # Hugging Face id or local folder
    out: str
    task: str = 'billsum'
    data: str | None = None                     # local training file; default: the task's Hub dataset
    method: str = 'lora'                        # lora | qlora | full
    rank: int = 16
    alpha: int | None = None                    # default 2 x rank
    dropout: float = 0.05
    targets: str = 'all'                        # all (attention + MLP) | attention | comma-separated module names
    lr: float | None = None                     # default 2e-4 for adapters, 5e-5 for full fine-tuning
    steps: int = 600                            # optimizer steps
    batch_size: int = 1
    grad_accum: int = 4
    warmup: float = 0.05
    schedule: str = 'cosine'                    # cosine | constant (after warm-up)
    weight_decay: float = 0.0
    max_source_tokens: int = 768
    max_target_tokens: int = 256
    n_train: int = 2400
    n_dev: int = 50
    eval_every: int = 100
    save_steps: list[int] = field(default_factory=list)
    seed: int = 0
    threads: int | None = None
    backend: str = 'peft'                       # peft | unsloth (GPU only)
    resume: bool = False


def encode(tokenizer, task, example, max_source_tokens: int, max_target_tokens: int) -> tuple[list[int], list[int]]:
    """Token ids and labels for one training example; labels are -100 on the prompt, so only the answer is learned."""
    source = data_mod.truncate(example.source, tokenizer, max_source_tokens)
    prompt = tokenizer.apply_chat_template(task.messages(source), add_generation_prompt=True, tokenize=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
    answer_ids = tokenizer(example.target, add_special_tokens=False)['input_ids'][:max_target_tokens]
    end = tokenizer.convert_tokens_to_ids('<|im_end|>') if '<|im_end|>' in tokenizer.get_vocab() else tokenizer.eos_token_id
    answer_ids = answer_ids + [end]
    return prompt_ids + answer_ids, [-100] * len(prompt_ids) + answer_ids


def collate(batch: list[tuple[list[int], list[int]]], pad_id: int):
    import torch
    width = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)], labels[i, :len(y)], mask[i, :len(x)] = torch.tensor(x), torch.tensor(y), 1
    return ids, labels, mask


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def model_fingerprint(model: str) -> dict:
    """Hash of the weight files when the model is a local folder; the id otherwise."""
    folder = Path(model)
    if not folder.is_dir():
        return {'id': model}
    files = sorted(p for p in folder.iterdir() if p.suffix in ('.safetensors', '.bin', '.gguf'))
    return {'id': folder.name, 'files': {p.name: file_sha256(p) for p in files}}


def load_model(cfg: TrainConfig):
    """Model and tokenizer, with adapters attached according to ``cfg.method``."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cuda = torch.cuda.is_available()
    targets = {'all': ALL_LINEAR, 'attention': ATTENTION}.get(cfg.targets) or [t.strip() for t in cfg.targets.split(',')]
    alpha = cfg.alpha or 2 * cfg.rank
    if cfg.backend == 'unsloth':
        if not cuda:
            raise RuntimeError('The unsloth backend needs a CUDA GPU')
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(cfg.model, max_seq_length=cfg.max_source_tokens + cfg.max_target_tokens + 128,
                                                             load_in_4bit=cfg.method == 'qlora')
        model = FastLanguageModel.get_peft_model(model, r=cfg.rank, lora_alpha=alpha, lora_dropout=cfg.dropout, target_modules=targets,
                                                 random_state=cfg.seed)
        return model, tokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    kwargs: dict = {}
    if cfg.method == 'qlora':
        if not cuda:
            raise RuntimeError('QLoRA loads the base model in 4-bit with bitsandbytes, which needs a CUDA GPU. '
                               'On a CPU use --method lora with a small model.')
        from transformers import BitsAndBytesConfig
        kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                                                             bnb_4bit_compute_dtype=torch.bfloat16), device_map='auto')
    else:
        kwargs.update(dtype=torch.bfloat16 if cuda else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(cfg.model, **kwargs)
    if cuda and cfg.method != 'qlora':
        model.to('cuda')
    if cfg.method in ('lora', 'qlora'):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        if cfg.method == 'qlora':
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(r=cfg.rank, lora_alpha=alpha, lora_dropout=cfg.dropout, target_modules=targets,
                                                 task_type='CAUSAL_LM'))
    elif cfg.method != 'full':
        raise ValueError("method must be 'lora', 'qlora' or 'full'")
    return model, tokenizer


def lr_at(step: int, total: int, base: float, warmup: float, schedule: str = 'cosine') -> float:
    """Linear warm-up, then cosine decay to 10% of the base rate, or a constant rate.

    With the constant schedule a checkpoint saved at step N is exactly what a run of N steps would have
    produced, which is what a learning curve needs.
    """
    ramp = max(1, int(total * warmup))
    if step < ramp:
        return base * (step + 1) / ramp
    if schedule == 'constant':
        return base
    progress = (step - ramp) / max(1, total - ramp)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def train(cfg: TrainConfig, examples: list | None = None, dev: list | None = None, log=print) -> dict:
    import torch
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    task, out = data_mod.TASKS[cfg.task], Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if examples is None:
        pool = data_mod.load(cfg.task, 'train', cfg.data, n=cfg.n_train + cfg.n_dev)
        dev, examples = pool[:cfg.n_dev], pool[cfg.n_dev:]
    dev = dev or []
    model, tokenizer = load_model(cfg)
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f'{cfg.method}: {trainable / 1e6:.2f}M trainable of {total / 1e6:.1f}M parameters ({trainable / total:.2%}); '
        f'{len(examples)} training examples, {len(dev)} for the loss check; device {device}')

    encoded = [encode(tokenizer, task, e, cfg.max_source_tokens, cfg.max_target_tokens) for e in examples]
    dev_encoded = [encode(tokenizer, task, e, cfg.max_source_tokens, cfg.max_target_tokens) for e in dev]
    lr = cfg.lr or (5e-5 if cfg.method == 'full' else 2e-4)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=cfg.weight_decay)
    order = list(range(len(encoded)))
    random.shuffle(order)
    per_step = cfg.batch_size * cfg.grad_accum
    history, start_step, cursor, train_seconds = [], 0, 0, 0.0
    state_path = out / 'state.pt'
    if cfg.resume and state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        model.load_state_dict(state['weights'], strict=False)
        optimizer.load_state_dict(state['optimizer'])
        history, start_step, cursor, order, train_seconds = state['history'], state['step'], state['cursor'], state['order'], state['seconds']
        log(f'resumed at step {start_step}')

    def dev_loss() -> float | None:
        if not dev_encoded:
            return None
        model.eval()
        losses = []
        with torch.no_grad():
            for i in range(0, len(dev_encoded), max(1, cfg.batch_size)):
                ids, labels, mask = collate(dev_encoded[i:i + max(1, cfg.batch_size)], pad_id)
                losses.append(model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss.item())
        model.train()
        return sum(losses) / len(losses)

    def save(folder: Path) -> None:
        model.save_pretrained(folder)
        tokenizer.save_pretrained(folder)

    def checkpoint(step: int) -> None:
        weights = {k: v.detach().cpu() for k, v in model.state_dict().items() if cfg.method == 'full' or 'lora_' in k}
        torch.save({'weights': weights, 'optimizer': optimizer.state_dict(), 'history': history, 'step': step, 'cursor': cursor,
                    'order': order, 'seconds': train_seconds}, state_path)

    if start_step == 0:
        history.append({'step': 0, 'dev_loss': dev_loss()})
    model.train()
    window, tokens, tick = [], 0, time.perf_counter()
    for step in range(start_step, cfg.steps):
        for group in optimizer.param_groups:
            group['lr'] = lr_at(step, cfg.steps, lr, cfg.warmup, cfg.schedule)
        for _ in range(cfg.grad_accum):
            batch = []
            for _ in range(cfg.batch_size):
                if cursor >= len(order):
                    random.shuffle(order)
                    cursor = 0
                batch.append(encoded[order[cursor]])
                cursor += 1
            ids, labels, mask = collate(batch, pad_id)
            loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss
            (loss / cfg.grad_accum).backward()
            window.append(loss.item())
            tokens += int(mask.sum())
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        done = step + 1
        if done % cfg.eval_every == 0 or done == cfg.steps or done in cfg.save_steps:
            elapsed = time.perf_counter() - tick
            train_seconds += elapsed
            entry = {'step': done, 'train_loss': sum(window) / len(window), 'dev_loss': dev_loss(), 'seconds': train_seconds,
                     'tokens_per_second': tokens / elapsed, 'examples_seen': done * per_step}
            history.append(entry)
            log(f"step {done}/{cfg.steps}  train loss {entry['train_loss']:.3f}  dev loss "
                f"{entry['dev_loss'] if entry['dev_loss'] is None else round(entry['dev_loss'], 3)}  "
                f"{entry['tokens_per_second']:.0f} tok/s  {train_seconds / 60:.1f} min")
            window, tokens = [], 0
            if done in cfg.save_steps and done != cfg.steps:
                save(out / f'step-{done}')
            checkpoint(done)
            tick = time.perf_counter()
    save(out)
    weights = [p for p in out.iterdir() if p.suffix in ('.safetensors', '.bin')]
    summary = {'config': asdict(cfg), 'method': cfg.method, 'trainable_parameters': trainable, 'total_parameters': total,
               'trainable_share': trainable / total, 'learning_rate': lr, 'examples_per_step': per_step,
               'train_examples': len(examples), 'data_fingerprint': data_mod.fingerprint(examples),
               'base_model': model_fingerprint(cfg.model), 'device': str(device), 'threads': torch.get_num_threads(),
               'train_seconds': train_seconds, 'artifact_mb': sum(p.stat().st_size for p in weights) / 1e6,
               'history': history, 'final_dev_loss': history[-1].get('dev_loss')}
    (out / 'run.json').write_text(json.dumps(summary, indent=1))
    state_path.unlink(missing_ok=True)
    return summary
