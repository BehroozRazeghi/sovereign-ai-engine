# SPDX-License-Identifier: Apache-2.0
import pytest

from sovereign_ai import evaluate, loadgen
from sovereign_ai.data import Example
from sovereign_ai.engines import Completion, EngineError, OpenAIEngine, llama_cpp_command, vllm_command


def test_streamed_chat_reports_text_usage_and_timing(upstream):
    engine = OpenAIEngine(upstream.url, 'fake-model', api_key='secret')
    result = engine.chat([{'role': 'user', 'content': 'one two three four five'}], max_tokens=3)
    assert result.text == 'one two three' and result.completion_tokens == 3 and result.prompt_tokens == 5
    assert 0 < result.ttft_s <= result.total_s and result.finish_reason == 'stop'
    sent = upstream.handler.seen[-1]
    assert sent['authorization'] == 'Bearer secret' and sent['body']['stream'] is True and sent['body']['temperature'] == 0.0
    assert engine.models() == ['fake-model'] and engine.healthy()


def test_engine_errors(upstream):
    upstream.handler.fail = True
    with pytest.raises(EngineError) as error:
        OpenAIEngine(upstream.url).chat([{'role': 'user', 'content': 'x'}])
    assert error.value.status == 503
    dead = OpenAIEngine('http://127.0.0.1:9/v1', timeout=2)
    assert not dead.healthy()
    with pytest.raises(EngineError):
        dead.chat([{'role': 'user', 'content': 'x'}])


def test_truncate_uses_the_server_tokenizer(upstream):
    engine = OpenAIEngine(upstream.url)
    text = ' '.join(f'w{i}' for i in range(50))
    assert engine.truncate(text, 10) == ' '.join(f'w{i}' for i in range(10))
    assert engine.truncate('short text', 10) == 'short text'
    assert engine.truncate(text, 0) == text
    assert OpenAIEngine('http://127.0.0.1:9/v1', timeout=1).truncate('x' * 100, 5) == 'x' * 20     # no server: four characters per token


def test_tokens_per_second():
    assert Completion('x', completion_tokens=11, ttft_s=1.0, total_s=3.0).tokens_per_second == pytest.approx(5.0)
    assert Completion('x', completion_tokens=1, ttft_s=1.0, total_s=1.0).tokens_per_second == 0.0


def test_server_command_lines():
    command = llama_cpp_command('m.gguf', 8080, parallel=4, ctx_per_slot=2048, threads=2, lora=['a.gguf'], binary='llama-server')
    assert command[:3] == ['llama-server', '-m', 'm.gguf'] and '-cb' in command
    assert command[command.index('-np') + 1] == '4' and command[command.index('-c') + 1] == '8192'       # context is split between slots
    assert command[command.index('--lora') + 1] == 'a.gguf' and command[command.index('--cache-ram') + 1] == '1024'
    assert '-nocb' in llama_cpp_command('m.gguf', 1, continuous_batching=False, binary='x')
    vllm = vllm_command('org/model', 8000, lora={'billsum': '/adapters/billsum'}, quantization='awq')
    assert vllm[1:3] == ['serve', 'org/model'] and 'billsum=/adapters/billsum' in vllm and '--enable-lora' in vllm


def test_percentiles():
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert loadgen.percentile(values, 50) == pytest.approx(5.5)
    assert loadgen.percentile(values, 95) == pytest.approx(9.55)
    assert loadgen.percentile([], 95) == 0.0


def test_closed_and_open_loop_runs(upstream):
    engine = OpenAIEngine(upstream.url)
    prompts = [[{'role': 'user', 'content': f'bill {i} text goes here'}] for i in range(4)]
    closed = loadgen.run(engine, prompts, concurrency=3, requests=9, max_tokens=4)
    assert closed['requests'] == 9 and closed['errors'] == 0 and closed['mode'] == 'closed'
    assert closed['output_tokens_per_second'] > 0 and closed['latency_s']['p95'] >= closed['latency_s']['p50'] > 0
    opened = loadgen.run(engine, prompts, concurrency=2, requests=6, max_tokens=4, rate=200.0)
    assert opened['requests'] == 6 and opened['mode'] == 'open'
    upstream.handler.fail = True
    assert loadgen.run(engine, prompts, concurrency=2, requests=4)['errors'] == 4


def test_evaluate_scores_and_resumes(upstream, tmp_path):
    engine = OpenAIEngine(upstream.url)
    examples = [Example(str(i), f'bill {i} funds rural libraries with grants', f'bill {i} funds libraries') for i in range(5)]
    cache = tmp_path / 'eval' / 'rows.jsonl'
    rows = evaluate.generate(engine, 'billsum', examples, cache)
    calls = len(upstream.handler.seen)
    assert len(rows) == 5 and len(cache.read_text().splitlines()) == 5
    assert evaluate.generate(engine, 'billsum', examples, cache) == rows and len(upstream.handler.seen) == calls   # served from the cache
    summary = evaluate.score('billsum', examples, rows)
    assert summary['n'] == 5 and 0 < summary['rougeL'] <= 1 and summary['rougeL_ci'][0] <= summary['rougeL'] <= summary['rougeL_ci'][1]
    assert 'output' not in str(summary)
    assert evaluate.paired('billsum', examples, rows, rows)['difference'] == 0.0
    shots = [Example('s', 'an example bill', 'an example summary')]
    evaluate.generate(engine, 'billsum', examples[:1], None, shots)
    assert [m['role'] for m in upstream.handler.seen[-1]['body']['messages']] == ['system', 'user', 'assistant', 'user']


def test_repeated_trigrams():
    assert evaluate.repeated_trigrams('the bill funds libraries in rural areas') == 0.0
    assert evaluate.repeated_trigrams('the bill is a bill. ' * 6) > 0.7


def test_hosted_baseline_leaves_room_for_thinking_and_reports_cut_offs(monkeypatch):
    import sys
    import types
    calls = {}

    class Stream:
        text_stream = ['A short ', 'summary.']
        stop_reason = 'end_turn'

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_final_message(self):
            return types.SimpleNamespace(usage=types.SimpleNamespace(input_tokens=40, output_tokens=90), stop_reason=Stream.stop_reason)

    class Client:
        def __init__(self, **options):
            self.messages = types.SimpleNamespace(stream=lambda **kwargs: calls.update(kwargs) or Stream())

    monkeypatch.setitem(sys.modules, 'anthropic', types.SimpleNamespace(Anthropic=Client))
    from sovereign_ai.frontier import AnthropicBaseline
    messages = [{'role': 'system', 'content': 'Summarize.'}, {'role': 'user', 'content': 'Bill text'}]
    result = AnthropicBaseline('claude-sonnet-5-6').chat(messages, 256)
    assert result.text == 'A short summary.' and result.prompt_tokens == 40 and result.completion_tokens == 90 and result.finish_reason == 'stop'
    assert 'temperature' not in calls and calls['system'] == 'Summarize.' and calls['messages'] == [{'role': 'user', 'content': 'Bill text'}]
    assert calls['max_tokens'] == 1024 + 8000 and calls['extra_body'] == {'output_config': {'effort': 'low'}}      # thinking counts toward the limit
    Stream.stop_reason = 'max_tokens'
    off = AnthropicBaseline('claude-haiku-5-5', effort='medium', thinking='off')
    assert off.chat(messages).finish_reason == 'length'
    assert calls['max_tokens'] == 1024 and calls['extra_body'] == {'output_config': {'effort': 'medium'}, 'thinking': {'type': 'disabled'}}
    with pytest.raises(ValueError):
        AnthropicBaseline('claude-haiku-5-5', thinking='sometimes')
