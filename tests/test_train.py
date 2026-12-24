# SPDX-License-Identifier: Apache-2.0
"""Training tests on a tiny randomly initialised model built in the test: no download, a few seconds on a CPU."""
import json

import pytest

from sovereign_ai import train as train_mod
from sovereign_ai.data import TASKS, Example


def test_learning_rate_schedules():
    assert train_mod.lr_at(0, 100, 1.0, 0.1) == pytest.approx(0.1)
    assert train_mod.lr_at(9, 100, 1.0, 0.1) == pytest.approx(1.0)
    assert train_mod.lr_at(99, 100, 1.0, 0.1) < 0.11
    assert train_mod.lr_at(50, 100, 1.0, 0.1, 'constant') == 1.0


class FakeTokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return ' '.join(m['content'].replace('\n', ' ') for m in messages) + ' <assistant>'

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [hash(w) % 1000 + 10 for w in text.split()]}

    def decode(self, ids, skip_special_tokens=True):
        return ' '.join(map(str, ids))

    def get_vocab(self):
        return {'<|im_end|>': 2}

    def convert_tokens_to_ids(self, token):
        return 2


def test_encode_masks_the_prompt_and_ends_the_answer():
    example = Example('1', 'a bill about libraries', 'it funds libraries')
    ids, labels = train_mod.encode(FakeTokenizer(), TASKS['billsum'], example, 64, 2)
    answer = len(labels) - labels.count(-100)
    assert answer == 3 and labels[-1] == 2 and ids[-1] == 2                 # two answer tokens (cut by the limit) and the end marker
    assert labels[:len(labels) - answer] == [-100] * (len(labels) - answer)
    assert ids[-answer:] == labels[-answer:]


@pytest.fixture(scope='module')
def tiny_model(tmp_path_factory):
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    pytest.importorskip('peft')
    tokenizers = pytest.importorskip('tokenizers')
    words = 'this bill act funds rural libraries grants schools roads the for and with summarize text you legislation one paragraph'.split()
    vocab = {token: i for i, token in enumerate(['<unk>', '<|im_start|>', '<|im_end|>', '<pad>'] + words)}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token='<unk>'))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='<unk>', eos_token='<|im_end|>', pad_token='<pad>')
    tokenizer.chat_template = ("{% for m in messages %}<|im_start|> {{ m['content'] }} <|im_end|> {% endfor %}"
                               "{% if add_generation_prompt %}<|im_start|> {% endif %}")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                      num_key_value_heads=2, max_position_embeddings=256, pad_token_id=3, eos_token_id=2, bos_token_id=1)
    folder = tmp_path_factory.mktemp('tiny')
    transformers.LlamaForCausalLM(config).save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return str(folder)


def examples():
    return [Example(str(i), f'this act funds rural {w} with grants', f'this bill funds {w}') for i, w in enumerate(['libraries', 'schools', 'roads'] * 6)]


@pytest.mark.parametrize('method', ['lora', 'full'])
def test_training_lowers_the_loss_and_writes_a_manifest(tiny_model, tmp_path, method):
    cfg = train_mod.TrainConfig(model=tiny_model, out=str(tmp_path / method), method=method, rank=4, lr=2e-2 if method == 'lora' else 5e-3,
                                steps=24, grad_accum=2, eval_every=8, save_steps=[8], schedule='constant', threads=1)
    summary = train_mod.train(cfg, examples()[:14], examples()[14:], log=lambda *_: None)
    assert summary['history'][-1]['dev_loss'] < summary['history'][0]['dev_loss']
    assert summary['history'][-1]['examples_seen'] == 48
    run = json.loads((tmp_path / method / 'run.json').read_text())
    assert run['method'] == method and run['data_fingerprint'] and 'files' in run['base_model']
    if method == 'lora':
        assert 0 < run['trainable_share'] < 0.5
        assert (tmp_path / method / 'adapter_model.safetensors').exists() and (tmp_path / method / 'step-8' / 'adapter_config.json').exists()
    else:
        assert run['trainable_parameters'] == run['total_parameters'] and (tmp_path / method / 'model.safetensors').exists()
    assert not (tmp_path / method / 'state.pt').exists()


def test_qlora_needs_a_gpu(tiny_model, tmp_path):
    torch = pytest.importorskip('torch')
    if torch.cuda.is_available():
        pytest.skip('a GPU is present')
    with pytest.raises(RuntimeError, match='needs a CUDA GPU'):
        train_mod.train(train_mod.TrainConfig(model=tiny_model, out=str(tmp_path / 'q'), method='qlora', steps=1), examples()[:4], [])


def test_merged_adapter_matches_adapter_on_base(tiny_model, tmp_path):
    torch = pytest.importorskip('torch')
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from sovereign_ai import export
    cfg = train_mod.TrainConfig(model=tiny_model, out=str(tmp_path / 'a'), rank=4, lr=2e-2, steps=6, grad_accum=1, eval_every=6, threads=1)
    train_mod.train(cfg, examples()[:8], [], log=lambda *_: None)
    merged = export.merge(tiny_model, cfg.out, tmp_path / 'merged')
    assert json.loads((merged / 'PROVENANCE.json').read_text())['method'] == 'lora'
    ids = torch.tensor([[1, 5, 6, 7, 8, 9]])
    with torch.no_grad():
        a = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(tiny_model), cfg.out)(ids).logits
        b = AutoModelForCausalLM.from_pretrained(merged)(ids).logits
        base = AutoModelForCausalLM.from_pretrained(tiny_model)(ids).logits
    assert torch.allclose(a, b, atol=1e-4) and not torch.allclose(a, base, atol=1e-3)
