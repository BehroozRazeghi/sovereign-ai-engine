# SPDX-License-Identifier: Apache-2.0
"""Tasks and data: BillSum (summarize US legislation) and PubMedQA (yes / no / maybe with a reason).

A task turns a record into chat messages and a reference answer. Training, evaluation, the hosted-model
baseline and the serving gateway all build prompts through the same function, so a model is always
evaluated on exactly the prompt format it was tuned on.

Data sources, in order of preference:
    a local file          --data path/to/file.csv|.jsonl|.json
    the Hugging Face Hub  (needs `pip install datasets` and network access)
Subsets are chosen by a stable hash of the record text, so "the first 200 test bills" is the same set on
every machine and for every source.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Example:
    id: str
    source: str                         # the document (bill text, or question + abstract)
    target: str                         # the reference output
    meta: dict = field(default_factory=dict)


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode('utf-8', 'replace')).hexdigest()


def clean(text: str) -> str:
    """Collapse the layout whitespace of bill text; keeps paragraph breaks."""
    text = text.replace('\r', '\n').replace('\xa0', ' ')
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r' ?\n ?', '\n', text)
    return re.sub(r'\n{3,}', '\n\n', text).strip()


# ------------------------------------------------------------------------------------------------ tasks

# Extra sampling fields sent with every task request. Small models repeat themselves under plain greedy
# decoding; this setting (llama.cpp's DRY sampler, which penalizes repeating earlier sequences) was chosen on
# development bills (results/decoding.json) and is used for every system in the benchmarks. vLLM has no DRY
# sampler; use {"repetition_penalty": 1.1} there. Set SOVAI_DECODING (JSON) to override it everywhere:
# gateway, CLI and benchmarks.
DEFAULT_DECODING = json.loads(os.environ['SOVAI_DECODING']) if os.environ.get('SOVAI_DECODING') else \
    {'dry_multiplier': 0.8, 'dry_base': 1.75, 'dry_allowed_length': 2}

BILLSUM_SYSTEM = ('You summarize legislation. Write one paragraph that states what the bill does, whom it affects and '
                  'its main provisions. Use only what the text says.')


@dataclass(frozen=True)
class Task:
    name: str
    system: str
    max_new_tokens: int
    hub: tuple                          # (dataset id, config or None, {split name: hub split})

    def user(self, source: str) -> str:
        raise NotImplementedError

    def messages(self, source: str, shots: list[Example] | None = None) -> list[dict]:
        """Chat messages for one input; ``shots`` are worked examples placed before it (few-shot prompting)."""
        out = [{'role': 'system', 'content': self.system}]
        for shot in shots or []:
            out += [{'role': 'user', 'content': self.user(shot.source)}, {'role': 'assistant', 'content': shot.target}]
        return out + [{'role': 'user', 'content': self.user(source)}]


class BillSum(Task):
    def user(self, source: str) -> str:
        return f'Bill text:\n{source}\n\nSummarize this bill.'


class PubMedQA(Task):
    def user(self, source: str) -> str:
        return f'{source}\n\nAnswer with "yes", "no" or "maybe" on the first line, then give the reason in one or two sentences.'


TASKS = {
    'billsum': BillSum('billsum', BILLSUM_SYSTEM, 256, ('FiscalNote/billsum', None, {'train': 'train', 'test': 'test', 'ca_test': 'ca_test'})),
    'pubmedqa': PubMedQA('pubmedqa', 'You answer biomedical research questions from the abstract provided. Use only the abstract.', 96,
                         ('qiaojin/PubMedQA', 'pqa_labeled', {'train': 'train'})),
}


# ------------------------------------------------------------------------------------------------ loading

def _billsum_rows(rows) -> list[Example]:
    out = []
    for r in rows:
        text, summary = clean(r['text']), clean(r['summary'])
        if text and summary:
            out.append(Example(_hash(text)[:16], text, summary, {'title': (r.get('title') or '').strip()}))
    return out


def pubmedqa_example(pmid: str, r: dict) -> Example:
    context = '\n'.join(r.get('CONTEXTS') or r.get('context', {}).get('contexts', []))
    question, label = r.get('QUESTION') or r['question'], (r.get('final_decision') or '').strip().lower()
    reason = clean(r.get('LONG_ANSWER') or r.get('long_answer') or '')
    return Example(str(pmid), f'Abstract:\n{clean(context)}\n\nQuestion: {question}', f'{label}\n{reason}'.strip(),
                   {'label': label, 'question': question})


def load_file(task: str, path: str | Path) -> list[Example]:
    path = Path(path)
    if task == 'pubmedqa':
        data = json.loads(path.read_text(encoding='utf-8'))
        return [pubmedqa_example(k, v) for k, v in data.items()]
    if path.suffix == '.csv':
        csv.field_size_limit(10 ** 9)
        with open(path, newline='', encoding='utf-8') as f:
            return _billsum_rows(csv.DictReader(f))
    with open(path, encoding='utf-8') as f:
        return _billsum_rows(json.loads(line) for line in f if line.strip())


def load_hub(task: str, split: str) -> list[Example]:
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError('Loading from the Hugging Face Hub needs: pip install datasets (or pass --data with a local file)') from e
    dataset_id, config, splits = TASKS[task].hub
    rows = load_dataset(dataset_id, config, split=splits.get(split, split))
    if task == 'pubmedqa':
        return [pubmedqa_example(r['pubid'], r) for r in rows]
    return _billsum_rows(rows)


def load(task: str, split: str = 'test', path: str | Path | None = None, n: int | None = None, skip: int = 0) -> list[Example]:
    """Records of a split in a stable pseudo-random order (sorted by a hash of the id); ``skip`` then ``n`` slice it."""
    if task not in TASKS:
        raise ValueError(f'Unknown task {task!r}; choose from {sorted(TASKS)}')
    examples = load_file(task, path) if path else load_hub(task, split)
    examples.sort(key=lambda e: _hash('order:' + e.id))
    return examples[skip:skip + n] if n else examples[skip:]


def pubmedqa_split(examples: list[Example], test_ids: set[str]) -> tuple[list[Example], list[Example]]:
    """The official PubMedQA split: 500 test questions (``test_ground_truth.json``), the other 500 for training."""
    return [e for e in examples if e.id not in test_ids], [e for e in examples if e.id in test_ids]


def fingerprint(examples: list[Example]) -> str:
    """Identifies a subset without storing it: hash of the sorted record ids."""
    return hashlib.sha256('\n'.join(sorted(e.id for e in examples)).encode()).hexdigest()[:16]


def truncate(text: str, tokenizer, max_tokens: int) -> str:
    """Keep the first ``max_tokens`` tokens of a document (0 = no limit), cut at a token boundary."""
    if not max_tokens:
        return text
    ids = tokenizer(text, add_special_tokens=False)['input_ids']
    return text if len(ids) <= max_tokens else tokenizer.decode(ids[:max_tokens], skip_special_tokens=True).rstrip()
