# SPDX-License-Identifier: Apache-2.0
"""Quality metrics: ROUGE for summaries, accuracy and macro-F1 for PubMedQA labels, bootstrap intervals.

ROUGE tokens are lower-cased runs of letters and digits without stemming (the same as ``rouge-score`` with
``use_stemmer=False``); ROUGE-L uses the longest common subsequence of the whole texts. ROUGE measures word
overlap with one human summary. It is useful for comparing systems on the same documents and blind to factual
errors that reuse the right words, so read it next to the length and copy statistics reported with it.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from typing import Sequence

def tokens(text: str) -> list[str]:
    return re.findall(r'[a-z0-9]+', text.lower())


def _f1(overlap: int, candidate: int, reference: int) -> float:
    if not overlap:
        return 0.0
    p, r = overlap / candidate, overlap / reference
    return 2 * p * r / (p + r)


def _lcs(a: list[str], b: list[str]) -> int:
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], prev + 1 if x == y else max(row[j], row[j - 1])
    return row[-1]


def rouge(candidate: str, reference: str) -> dict[str, float]:
    c, r = tokens(candidate), tokens(reference)
    out = {}
    for n in (1, 2):
        cn, rn = Counter(zip(*[c[i:] for i in range(n)])), Counter(zip(*[r[i:] for i in range(n)]))
        out[f'rouge{n}'] = _f1(sum((cn & rn).values()), sum(cn.values()), sum(rn.values()))
    out['rougeL'] = _f1(_lcs(c, r), len(c), len(r))
    return out


def summary_stats(candidate: str, source: str) -> dict[str, float]:
    """Length, compression, and how much of the summary is copied: share of its 4-grams that occur in the source."""
    c, s = tokens(candidate), tokens(source)
    grams = list(zip(*[c[i:] for i in range(4)]))
    source_grams = set(zip(*[s[i:] for i in range(4)]))
    return {'words': float(len(c)), 'compression': len(c) / len(s) if s else 0.0,
            'copied_4grams': sum(g in source_grams for g in grams) / len(grams) if grams else 0.0}


def numbers(text: str) -> set[str]:
    """The numbers written in digits in a text, without thousands separators."""
    return {match.replace(',', '').rstrip('.') for match in re.findall(r'\d[\d,]*\.?\d*', text)}


def unsupported_numbers(candidate: str, source: str) -> float:
    """1 if the summary states a number (in digits) that does not occur in the source document, else 0.

    A crude factuality signal. It misses wrong statements without numbers, and it flags harmless rewriting such
    as "5 percent" for "five percent", so compare it with the rate for the human summaries."""
    return float(bool(numbers(candidate) - numbers(source)))


LABELS = ('yes', 'no', 'maybe')


def parse_label(text: str) -> str | None:
    """The first yes / no / maybe in a model answer."""
    match = re.search(r'\b(yes|no|maybe)\b', text.lower())
    return match.group(1) if match else None


def classification(predicted: Sequence[str | None], gold: Sequence[str]) -> dict[str, float]:
    """Accuracy and macro-F1 over the three PubMedQA labels; an unparseable answer counts as wrong."""
    correct = sum(p == g for p, g in zip(predicted, gold))
    f1 = []
    for label in LABELS:
        tp = sum(p == label and g == label for p, g in zip(predicted, gold))
        fp = sum(p == label and g != label for p, g in zip(predicted, gold))
        fn = sum(p != label and g == label for p, g in zip(predicted, gold))
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {'accuracy': correct / len(gold) if gold else 0.0, 'macro_f1': sum(f1) / len(f1),
            'unparsed': sum(p is None for p in predicted) / len(gold) if gold else 0.0}


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of per-document scores."""
    if len(values) < 2:
        value = mean(values)
        return value, value
    rng, size = random.Random(seed), len(values)
    means = sorted(mean([values[rng.randrange(size)] for _ in range(size)]) for _ in range(n))
    tail = (1 - level) / 2
    return means[int(tail * n)], means[min(n - 1, int((1 - tail) * n))]


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 2000, seed: int = 0) -> dict:
    """Mean difference b - a over the same documents, resampling documents (pairs stay together)."""
    if len(a) != len(b):
        raise ValueError('paired_bootstrap needs two score lists over the same documents')
    deltas = [y - x for x, y in zip(a, b)]
    low, high = bootstrap_ci(deltas, n, seed)
    return {'difference': mean(deltas), 'ci95': [low, high], 'n': len(deltas)}
