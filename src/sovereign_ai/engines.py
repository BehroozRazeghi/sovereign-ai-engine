# SPDX-License-Identifier: Apache-2.0
"""Inference engines behind one small interface.

    OpenAIEngine        any OpenAI-compatible server: llama.cpp, vLLM, Ollama, or this project's gateway
    LlamaCppServer      starts and stops a llama.cpp server (CPU or GPU; GGUF files; parallel slots)
    VllmServer          starts and stops a vLLM server (GPU; continuous batching; LoRA adapters by name)
    TransformersEngine  in-process PyTorch generation, used for tests and the KV-cache measurement

Requests are streamed so that time to first token is measured where the client sees it. The HTTP client is
the standard library, so the core package needs no third-party dependency.
"""
from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import subprocess
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0                  # prompt tokens served from the KV cache, when the server reports it
    ttft_s: float = 0.0                     # request sent -> first generated token received
    total_s: float = 0.0
    finish_reason: str | None = None

    @property
    def tokens_per_second(self) -> float:
        """Generation speed after the first token."""
        span = self.total_s - self.ttft_s
        return (self.completion_tokens - 1) / span if span > 0 and self.completion_tokens > 1 else 0.0

    def to_dict(self) -> dict:
        return {**asdict(self), 'tokens_per_second': self.tokens_per_second}


class EngineError(RuntimeError):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


class OpenAIEngine:
    """Client for an OpenAI-compatible chat endpoint."""

    def __init__(self, base_url: str = 'http://127.0.0.1:8080/v1', model: str = 'default', api_key: str | None = None,
                 timeout: float = 600.0):
        self.base_url, self.model, self.api_key, self.timeout = base_url.rstrip('/'), model, api_key, timeout
        self._url = urllib.parse.urlsplit(self.base_url)

    # -- transport
    def _connection(self) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self._url.scheme == 'https' else http.client.HTTPConnection
        return cls(self._url.hostname, self._url.port or (443 if self._url.scheme == 'https' else 80), timeout=self.timeout)

    def _headers(self) -> dict:
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        return headers

    def request(self, method: str, path: str, body: dict | None = None, root: bool = False) -> dict:
        """One JSON request. ``root=True`` addresses the server root instead of the /v1 prefix."""
        prefix = '' if root else self._url.path
        conn = self._connection()
        try:
            conn.request(method, prefix + path, json.dumps(body).encode() if body is not None else None, self._headers())
            response = conn.getresponse()
            raw = response.read()
        except (OSError, http.client.HTTPException) as e:
            raise EngineError(f'Cannot reach the inference server at {self.base_url}: {e}', 503) from e
        finally:
            conn.close()
        if response.status >= 400:
            raise EngineError(f'{path} returned HTTP {response.status}: {raw[:300].decode("utf-8", "replace")}', response.status)
        return json.loads(raw) if raw else {}

    def stream(self, body: dict):
        """Yield the parsed server-sent events of a streamed chat completion."""
        conn = self._connection()
        try:
            try:
                conn.request('POST', self._url.path + '/chat/completions', json.dumps(body).encode(), self._headers())
                response = conn.getresponse()
            except (OSError, http.client.HTTPException) as e:
                raise EngineError(f'Cannot reach the inference server at {self.base_url}: {e}', 503) from e
            if response.status >= 400:
                raise EngineError(f'chat/completions returned HTTP {response.status}: {response.read()[:300].decode("utf-8", "replace")}',
                                  response.status)
            for line in response:
                line = line.strip()
                if not line.startswith(b'data:'):
                    continue
                payload = line[5:].strip()
                if payload == b'[DONE]':
                    break
                yield json.loads(payload)
        finally:
            conn.close()

    # -- API
    def chat(self, messages: list[dict], max_tokens: int = 256, temperature: float = 0.0, **extra) -> Completion:
        body = {'model': self.model, 'messages': messages, 'max_tokens': max_tokens, 'temperature': temperature, 'stream': True,
                'stream_options': {'include_usage': True}, **extra}
        start, first, parts, out = time.perf_counter(), None, [], Completion('')
        for event in self.stream(body):
            for choice in event.get('choices') or []:
                piece = (choice.get('delta') or {}).get('content')
                if piece:
                    if first is None:
                        first = time.perf_counter()
                    parts.append(piece)
                out.finish_reason = choice.get('finish_reason') or out.finish_reason
            usage = event.get('usage')
            if usage:
                out.prompt_tokens, out.completion_tokens = usage.get('prompt_tokens', 0), usage.get('completion_tokens', 0)
                out.cached_tokens = (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0) or 0
        end = time.perf_counter()
        out.text, out.total_s, out.ttft_s = ''.join(parts).strip(), end - start, (first or end) - start
        return out

    def models(self) -> list[str]:
        return [m.get('id', '') for m in self.request('GET', '/models').get('data', [])]

    def healthy(self) -> bool:
        try:
            self.models()
            return True
        except EngineError:
            return False

    def truncate(self, text: str, max_tokens: int) -> str:
        """First ``max_tokens`` tokens of ``text`` by the server's tokenizer (llama.cpp and vLLM both expose
        /tokenize and /detokenize); falls back to four characters per token when the server has neither."""
        if not max_tokens:
            return text
        if len(text) < 2 * max_tokens:          # cannot exceed the limit; skip the round trip
            return text
        try:
            try:
                tokens = self.request('POST', '/tokenize', {'content': text}, root=True)['tokens']
                if len(tokens) <= max_tokens:
                    return text
                return self.request('POST', '/detokenize', {'tokens': tokens[:max_tokens]}, root=True)['content'].strip()
            except (EngineError, KeyError):
                tokens = self.request('POST', '/tokenize', {'model': self.model, 'prompt': text, 'add_special_tokens': False}, root=True)['tokens']
                if len(tokens) <= max_tokens:
                    return text
                return self.request('POST', '/detokenize', {'model': self.model, 'tokens': tokens[:max_tokens]}, root=True)['prompt'].strip()
        except (EngineError, KeyError):
            return text[:4 * max_tokens]


# ------------------------------------------------------------------------------------------------ servers

def free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def find_binary(name: str, env: str) -> str:
    path = os.environ.get(env) or shutil.which(name)
    if not path or not Path(path).exists():
        raise EngineError(f'{name} not found. Install it or set {env} to its path (see docs/deployment.md).', 500)
    return path


@dataclass
class ManagedServer:
    """A server process this program started. Use as a context manager."""
    command: list[str]
    port: int
    host: str = '127.0.0.1'
    log_path: str | None = None
    startup_timeout: float = 600.0
    env: dict = field(default_factory=dict)
    process: subprocess.Popen | None = None

    @property
    def base_url(self) -> str:
        return f'http://{self.host}:{self.port}/v1'

    def start(self) -> 'ManagedServer':
        log = open(self.log_path, 'ab') if self.log_path else subprocess.DEVNULL
        self.process = subprocess.Popen(self.command, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **self.env})
        engine, deadline = OpenAIEngine(self.base_url, timeout=5), time.time() + self.startup_timeout
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise EngineError(f'{self.command[0]} exited with code {self.process.returncode}'
                                  + (f'; see {self.log_path}' if self.log_path else ''), 500)
            if engine.healthy():
                return self
            time.sleep(0.25)
        self.stop()
        raise EngineError(f'{self.command[0]} did not become ready in {self.startup_timeout:.0f} s', 500)

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None

    def rss_mb(self) -> float:
        """Resident memory of the server process (Linux)."""
        try:
            for line in Path(f'/proc/{self.process.pid}/status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1024
        except (OSError, AttributeError):
            pass
        return 0.0

    def __enter__(self) -> 'ManagedServer':
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


def llama_cpp_command(model: str | Path, port: int, host: str = '127.0.0.1', parallel: int = 1, ctx_per_slot: int = 2048,
                      threads: int | None = None, gpu_layers: int = 0, lora: list[str] | None = None, alias: str | None = None,
                      continuous_batching: bool = True, prompt_cache: bool = True, cache_ram_mb: int = 1024, api_key: str | None = None,
                      binary: str | None = None, extra: list[str] | None = None) -> list[str]:
    """Command line for ``llama-server``. The context is divided between slots, so it is sized per slot here.

    ``cache_ram_mb`` bounds the server's store of earlier prompts. llama.cpp's own default is 8 GB, which on a
    small machine grows until the operating system starts evicting the model's pages and everything slows down.
    """
    command = [binary or find_binary('llama-server', 'LLAMA_SERVER'), '-m', str(model), '--host', host, '--port', str(port),
               '-np', str(parallel), '-c', str(ctx_per_slot * parallel), '--no-webui', '--metrics',
               '-cb' if continuous_batching else '-nocb', '--cache-prompt' if prompt_cache else '--no-cache-prompt',
               '--cache-ram', str(cache_ram_mb)]
    if threads:
        command += ['-t', str(threads)]
    if gpu_layers:
        command += ['-ngl', str(gpu_layers)]
    for adapter in lora or []:
        command += ['--lora', adapter]
    if alias:
        command += ['-a', alias]
    if api_key:
        command += ['--api-key', api_key]
    return command + (extra or [])


def vllm_command(model: str, port: int, host: str = '127.0.0.1', max_model_len: int = 4096, lora: dict[str, str] | None = None,
                 gpu_memory_utilization: float = 0.9, served_name: str | None = None, quantization: str | None = None,
                 api_key: str | None = None, extra: list[str] | None = None) -> list[str]:
    """Command line for ``vllm serve``: continuous batching and the KV cache are on by default in vLLM;
    LoRA adapters are served next to the base model under their own model names."""
    command = [os.environ.get('VLLM') or 'vllm', 'serve', model, '--host', host, '--port', str(port), '--max-model-len', str(max_model_len),
               '--gpu-memory-utilization', str(gpu_memory_utilization)]
    if served_name:
        command += ['--served-model-name', served_name]
    if quantization:
        command += ['--quantization', quantization]
    if lora:
        command += ['--enable-lora', '--lora-modules', *[f'{name}={path}' for name, path in lora.items()]]
    if api_key:
        command += ['--api-key', api_key]
    return command + (extra or [])


def LlamaCppServer(model: str | Path, port: int | None = None, log_path: str | None = None, **options) -> ManagedServer:
    port = port or free_port()
    return ManagedServer(llama_cpp_command(model, port, **options), port, options.get('host', '127.0.0.1'), log_path)


def VllmServer(model: str, port: int | None = None, log_path: str | None = None, **options) -> ManagedServer:
    port = port or free_port()
    return ManagedServer(vllm_command(model, port, **options), port, options.get('host', '127.0.0.1'), log_path, startup_timeout=1800)


# ------------------------------------------------------------------------------------------------ in-process

class TransformersEngine:
    """In-process generation with PyTorch. ``use_cache=False`` recomputes every past token at every step,
    which is what generation costs without a KV cache."""

    def __init__(self, model: str, adapter: str | None = None, threads: int | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(adapter or model)
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def chat(self, messages: list[dict], max_tokens: int = 256, temperature: float = 0.0, use_cache: bool = True,
             min_tokens: int = 0) -> Completion:
        from transformers import TextStreamer
        torch = self.torch
        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors='pt')['input_ids']
        marks: list[float] = []

        class Clock(TextStreamer):
            def put(self, value):               # called once with the prompt, then once per generated token
                marks.append(time.perf_counter())

            def end(self):
                pass

        stop = [self.tokenizer.eos_token_id]
        if '<|im_end|>' in self.tokenizer.get_vocab():
            stop.append(self.tokenizer.convert_tokens_to_ids('<|im_end|>'))
        start = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_tokens, min_new_tokens=min_tokens, do_sample=temperature > 0,
                                      temperature=temperature if temperature > 0 else None, use_cache=use_cache, streamer=Clock(self.tokenizer),
                                      eos_token_id=stop, pad_token_id=self.tokenizer.eos_token_id)
        end = time.perf_counter()
        new = out[0, ids.shape[1]:]
        first = marks[1] if len(marks) > 1 else end
        return Completion(self.tokenizer.decode(new, skip_special_tokens=True).strip(), int(ids.shape[1]), int(new.shape[0]), 0,
                          first - start, end - start, 'stop' if int(new[-1]) in stop else 'length')
