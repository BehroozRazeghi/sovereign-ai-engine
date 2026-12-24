# SPDX-License-Identifier: Apache-2.0
"""Test fixtures. No test needs a network connection, a model download or an API key."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class Upstream(BaseHTTPRequestHandler):
    """A stand-in for llama.cpp / vLLM: OpenAI-compatible streaming chat, /tokenize and /detokenize.
    It answers with the first eight words of the last user message, one word per event."""
    seen: list = []
    fail = False
    delay = 0.0

    def log_message(self, *args):
        pass

    def _json(self, payload, status=200):
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == '/v1/models':
            return self._json({'data': [{'id': 'fake-model'}]})
        self._json({'error': 'not found'}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path == '/tokenize':
            return self._json({'tokens': body['content'].split(' ')})
        if self.path == '/detokenize':
            return self._json({'content': ' '.join(body['tokens'])})
        if self.path != '/v1/chat/completions':
            return self._json({'error': 'not found'}, 404)
        type(self).seen.append({'body': body, 'authorization': self.headers.get('Authorization')})
        if type(self).fail:
            return self._json({'error': 'overloaded'}, 503)
        time.sleep(type(self).delay)
        words = body['messages'][-1]['content'].split()[:min(8, body.get('max_tokens', 8))]
        prompt_tokens = sum(len(m['content'].split()) for m in body['messages'])
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        for i, word in enumerate(words):
            event = {'choices': [{'index': 0, 'delta': {'content': word + ' '}, 'finish_reason': 'stop' if i == len(words) - 1 else None}]}
            self.wfile.write(f'data: {json.dumps(event)}\n\n'.encode())
            self.wfile.flush()
        usage = {'choices': [], 'usage': {'prompt_tokens': prompt_tokens, 'completion_tokens': len(words)}}
        self.wfile.write(f'data: {json.dumps(usage)}\n\ndata: [DONE]\n\n'.encode())


@pytest.fixture()
def upstream():
    Upstream.seen, Upstream.fail, Upstream.delay = [], False, 0.0
    server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield type('Running', (), {'url': f'http://127.0.0.1:{server.server_port}/v1', 'handler': Upstream})
    server.shutdown()
    server.server_close()


@pytest.fixture()
def billsum_csv(tmp_path):
    import csv
    path = tmp_path / 'test.csv'
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['text', 'summary', 'title'])
        writer.writeheader()
        for i in range(12):
            writer.writerow({'text': f'SECTION 1.   This Act  number {i} funds rural libraries.\n\n\n\nSEC. 2. It authorizes {i} million dollars.',
                             'summary': f'This bill number {i} funds rural libraries.', 'title': f'Bill {i}'})
    return path
