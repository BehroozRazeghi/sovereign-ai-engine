# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from sovereign_ai import data, metrics


def test_clean_collapses_layout_whitespace():
    assert data.clean('A  bill\r\n\r\n\r\n\r\nto   do\tthings ') == 'A bill\n\nto do things'


def test_load_is_stable_and_sliced(billsum_csv):
    everything = data.load('billsum', 'test', billsum_csv)
    assert len(everything) == 12
    assert [e.id for e in data.load('billsum', 'test', billsum_csv, n=5)] == [e.id for e in everything[:5]]
    assert [e.id for e in data.load('billsum', 'test', billsum_csv, n=3, skip=5)] == [e.id for e in everything[5:8]]
    assert data.fingerprint(everything) == data.fingerprint(list(reversed(everything)))
    assert data.fingerprint(everything) != data.fingerprint(everything[:5])


def test_unknown_task():
    with pytest.raises(ValueError):
        data.load('nope')


def test_messages_put_shots_before_the_input():
    task = data.TASKS['billsum']
    shot = data.Example('s', 'SHOT TEXT', 'SHOT SUMMARY')
    messages = task.messages('INPUT TEXT', [shot])
    assert [m['role'] for m in messages] == ['system', 'user', 'assistant', 'user']
    assert 'SHOT TEXT' in messages[1]['content'] and messages[2]['content'] == 'SHOT SUMMARY' and 'INPUT TEXT' in messages[3]['content']
    assert task.messages('X')[-1]['content'].endswith('Summarize this bill.')


def test_pubmedqa_file_and_split(tmp_path):
    records = {str(i): {'QUESTION': f'Does drug {i} work?', 'CONTEXTS': ['It was tested.', 'It worked.'], 'final_decision': 'yes' if i % 2 else 'no',
                        'LONG_ANSWER': 'The trial supports it.'} for i in range(6)}
    path = tmp_path / 'ori_pqal.json'
    path.write_text(json.dumps(records))
    examples = data.load('pubmedqa', 'train', path)
    assert len(examples) == 6 and examples[0].target.split('\n')[0] in ('yes', 'no')
    assert 'Question: Does drug' in examples[0].source and 'Abstract:' in examples[0].source
    train, test = data.pubmedqa_split(examples, {'0', '1'})
    assert len(train) == 4 and {e.id for e in test} == {'0', '1'}


def test_truncate_with_a_tokenizer():
    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {'input_ids': text.split()}

        def decode(self, ids, skip_special_tokens=True):
            return ' '.join(ids)

    assert data.truncate('a b c d e', Tok(), 3) == 'a b c'
    assert data.truncate('a b', Tok(), 3) == 'a b'
    assert data.truncate('a b c d', Tok(), 0) == 'a b c d'


def test_rouge_values():
    scores = metrics.rouge('the cat sat on the mat', 'the cat lay on the mat')
    assert scores['rouge1'] == pytest.approx(5 / 6)
    assert scores['rouge2'] == pytest.approx(3 / 5)
    assert scores['rougeL'] == pytest.approx(5 / 6)
    assert metrics.rouge('', 'anything')['rouge1'] == 0.0
    assert metrics.rouge('Same Text.', 'same text')['rougeL'] == 1.0


def test_summary_stats_copying():
    stats = metrics.summary_stats('alpha beta gamma delta epsilon', 'x alpha beta gamma delta y z')
    assert stats['words'] == 5 and stats['copied_4grams'] == pytest.approx(0.5)


def test_labels_and_classification():
    assert metrics.parse_label('Yes, because it worked.') == 'yes'
    assert metrics.parse_label('Maybe.\nUnclear') == 'maybe'
    assert metrics.parse_label('I cannot tell') is None
    result = metrics.classification(['yes', None, 'no', 'maybe'], ['yes', 'no', 'no', 'yes'])
    assert result['accuracy'] == 0.5 and result['unparsed'] == 0.25


def test_bootstrap():
    low, high = metrics.bootstrap_ci([0.2, 0.4, 0.6, 0.8] * 10)
    assert low < 0.5 < high and high - low < 0.25
    assert metrics.bootstrap_ci([0.3]) == (0.3, 0.3)
    paired = metrics.paired_bootstrap([0.1, 0.2, 0.3, 0.4] * 5, [0.2, 0.3, 0.4, 0.5] * 5)
    assert paired['difference'] == pytest.approx(0.1) and paired['ci95'][0] > 0
    with pytest.raises(ValueError):
        metrics.paired_bootstrap([1], [1, 2])


def test_unsupported_numbers():
    assert metrics.numbers('up to $1,500 or 2.5% in 2009.') == {'1500', '2.5', '2009'}
    assert metrics.unsupported_numbers('A credit of $1,500.', 'a maximum credit of $1500 per person') == 0.0
    assert metrics.unsupported_numbers('Up to $5 million.', 'a maximum credit of $1500 per person') == 1.0
