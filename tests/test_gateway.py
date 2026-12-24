# SPDX-License-Identifier: Apache-2.0
import json

import pytest

pytest.importorskip('fastapi')
from fastapi.testclient import TestClient  # noqa: E402

from sovereign_ai import egress  # noqa: E402
from sovereign_ai.gateway import Settings, create_app, key_id  # noqa: E402

SECRET_TEXT = 'CONFIDENTIAL merger terms for the rural library act of this year'


def client(upstream, **overrides):
    return TestClient(create_app(Settings(upstream=upstream.url, upstream_model='fake-model', **overrides)))


def test_health_models_and_ui(upstream):
    c = client(upstream)
    assert c.get('/health').json() == {'status': 'ok', 'upstream': 'ok', 'version': '1.1.0', 'sovereign': True}
    assert c.get('/v1/models').json()['data'][0]['id'] == 'fake-model'
    page = c.get('/').text
    assert 'Sovereign AI Engine' in page
    assert 'https://' not in page and 'http://' not in page                  # the page loads nothing from other origins


def test_health_when_the_model_server_is_down():
    c = TestClient(create_app(Settings(upstream='http://127.0.0.1:9/v1')))
    assert c.get('/health').status_code == 503


def test_chat_completion(upstream):
    c = client(upstream)
    body = c.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'alpha beta gamma delta'}], 'max_tokens': 2}).json()
    assert body['object'] == 'chat.completion' and body['choices'][0]['message']['content'] == 'alpha beta'
    assert body['usage'] == {'prompt_tokens': 4, 'completion_tokens': 2, 'total_tokens': 6} and body['timings']['ttft_s'] > 0
    assert c.post('/v1/chat/completions', json={'messages': []}).status_code == 400
    assert c.post('/v1/chat/completions', content=b'not json').status_code == 400


def test_extra_fields_reach_the_model_server_and_max_tokens_is_capped(upstream):
    c = client(upstream, max_tokens_cap=5)
    schema = {'type': 'json_schema', 'json_schema': {'name': 'x', 'schema': {'type': 'object'}}}
    c.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'a b c'}], 'max_tokens': 9999, 'response_format': schema, 'seed': 7})
    sent = upstream.handler.seen[-1]['body']
    assert sent['max_tokens'] == 5 and sent['response_format'] == schema and sent['seed'] == 7 and sent['model'] == 'fake-model'


def test_streaming_passes_events_through(upstream):
    c = client(upstream)
    with c.stream('POST', '/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'one two three'}], 'stream': True}) as response:
        lines = [line for line in response.iter_lines() if line.startswith('data: ')]
    assert lines[-1] == 'data: [DONE]'
    text = ''.join(json.loads(line[6:])['choices'][0]['delta']['content'] for line in lines[:-2])
    assert text == 'one two three '
    stats = c.get('/v1/stats').json()
    assert stats['requests'] == 1 and stats['completion_tokens'] == 3 and stats['in_flight'] == 0


def test_summarize_builds_the_task_prompt_and_truncates(upstream):
    c = client(upstream, max_source_tokens=6)
    body = c.post('/v1/summarize', json={'text': 'one two three four five six seven eight nine ten eleven twelve thirteen'}).json()
    assert body['truncated'] is True and body['usage']['completion_tokens'] > 0 and body['model'] == 'fake-model'
    messages = upstream.handler.seen[-1]['body']['messages']
    assert messages[0]['role'] == 'system' and messages[1]['content'] == 'Bill text:\none two three four five six\n\nSummarize this bill.'
    assert upstream.handler.seen[-1]['body']['dry_multiplier'] == 0.8 and upstream.handler.seen[-1]['body']['temperature'] == 0.0
    assert c.post('/v1/summarize', json={'text': '  '}).status_code == 400


def test_api_keys(upstream):
    c = client(upstream, api_keys=['key-one', 'key-two'])
    request = {'messages': [{'role': 'user', 'content': 'hello there'}]}
    assert c.post('/v1/chat/completions', json=request).status_code == 401
    assert c.post('/v1/chat/completions', json=request, headers={'Authorization': 'Bearer wrong'}).status_code == 401
    assert c.post('/v1/chat/completions', json=request, headers={'Authorization': 'Bearer key-two'}).status_code == 200
    assert c.get('/metrics').status_code == 401 and c.get('/v1/stats').status_code == 401
    assert c.get('/health').status_code == 200                                # liveness needs no key
    assert upstream.handler.seen[-1]['authorization'] is None                 # gateway keys are not forwarded


def test_audit_log_and_metrics_hold_no_content(upstream, tmp_path):
    log = tmp_path / 'audit' / 'requests.jsonl'
    c = client(upstream, api_keys=['key-one'], audit_log=str(log))
    headers = {'Authorization': 'Bearer key-one'}
    c.post('/v1/summarize', json={'text': SECRET_TEXT}, headers=headers)
    c.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': SECRET_TEXT}]}, headers=headers)
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e['route'] for e in entries] == ['/v1/summarize', '/v1/chat/completions']
    assert entries[0]['caller'] == key_id('key-one') and 'key-one' not in log.read_text()
    assert entries[0]['prompt_tokens'] > 0 and entries[0]['status'] == 200
    assert 'CONFIDENTIAL' not in log.read_text() and 'merger' not in log.read_text()
    exposition = c.get('/metrics', headers=headers).text
    assert 'sovai_requests_total{route="/v1/summarize",status="200"} 1' in exposition and 'sovai_request_seconds_count 2' in exposition
    assert 'CONFIDENTIAL' not in exposition


def test_upstream_errors_and_limits(upstream):
    c = client(upstream, max_body_bytes=200)
    assert c.post('/v1/summarize', json={'text': 'x' * 500}).status_code == 413
    upstream.handler.fail = True
    assert c.post('/v1/summarize', json={'text': 'a short bill'}).status_code == 503
    assert c.get('/v1/stats').json()['errors'] == 1


def test_concurrency_limit_returns_429(upstream):
    import threading
    import time
    app = create_app(Settings(upstream=upstream.url, max_concurrency=1))
    request = {'messages': [{'role': 'user', 'content': 'one two'}]}
    upstream.handler.delay = 0.6
    first = {}
    thread = threading.Thread(target=lambda: first.update(status=TestClient(app).post('/v1/chat/completions', json=request).status_code))
    thread.start()
    time.sleep(0.25)                                                          # the first request now holds the only slot
    busy = TestClient(app).post('/v1/chat/completions', json=request)
    thread.join()
    assert busy.status_code == 429 and busy.headers['retry-after'] == '1' and first['status'] == 200
    upstream.handler.delay = 0.0
    assert TestClient(app).post('/v1/chat/completions', json=request).status_code == 200


def test_cost_endpoint(upstream):
    c = client(upstream)
    body = c.post('/v1/cost', json={'api_model': 'claude-sonnet-5-6', 'hourly_price': 1.0, 'requests_per_second': 5, 'input_tokens': 900,
                                    'output_tokens': 180}).json()
    assert body['crossover_requests_per_month'] == pytest.approx(730 / 0.0036, rel=1e-6) and len(body['curve']) == 61
    assert c.post('/v1/cost', json={'api_model': 'claude-sonnet-5-6'}).status_code == 400


def test_sovereign_mode_refuses_an_external_upstream():
    with pytest.raises(egress.SovereigntyError):
        create_app(Settings(upstream='https://93.184.216.34/v1'))
    with pytest.raises(egress.SovereigntyError):
        create_app(Settings(upstream='http://127.0.0.1:8080/v1', otlp_endpoint='https://93.184.216.34'))
    assert create_app(Settings(upstream='https://93.184.216.34/v1', sovereign=False)) is not None


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv('SOVAI_API_KEYS', 'a, b ,')
    monkeypatch.setenv('SOVAI_UPSTREAM', 'http://llama:8080/v1')
    monkeypatch.setenv('SOVAI_ALLOW_EXTERNAL', '1')
    settings = Settings.from_env(upstream_model='m', task=None)
    assert settings.api_keys == ['a', 'b'] and settings.upstream == 'http://llama:8080/v1' and not settings.sovereign
    assert settings.upstream_model == 'm' and settings.task == 'billsum' and settings.decoding['dry_multiplier'] == 0.8
    monkeypatch.setenv('SOVAI_DECODING', '{"repetition_penalty": 1.2}')
    assert Settings.from_env().decoding == {'repetition_penalty': 1.2}


def test_stopping_up_also_stops_the_model_server(tmp_path):
    """`kill` on `sovai up` must not leave the model server running."""
    import os
    import signal
    import subprocess
    import sys
    import time

    from sovereign_ai.engines import free_port
    fake = tmp_path / 'llama-server'
    fake.write_text(f"""#!{sys.executable}
import os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
open({str(tmp_path / 'pid')!r}, 'w').write(str(os.getpid()))
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{{"data": [{{"id": "default"}}]}}')
HTTPServer(('127.0.0.1', int(sys.argv[sys.argv.index('--port') + 1])), H).serve_forever()
""")
    fake.chmod(0o755)
    port = free_port()
    up = subprocess.Popen([sys.executable, '-m', 'sovereign_ai', 'up', 'model.gguf', '--engine-port', str(free_port()), '--port', str(port)],
                          env={**os.environ, 'LLAMA_SERVER': str(fake)}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    from sovereign_ai.engines import OpenAIEngine
    gateway, deadline = OpenAIEngine(f'http://127.0.0.1:{port}/v1', timeout=2), time.time() + 30
    while not gateway.healthy() and time.time() < deadline:
        time.sleep(0.1)
    model_server = int((tmp_path / 'pid').read_text())
    up.send_signal(signal.SIGTERM)
    up.wait(timeout=20)
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(model_server, 0)
