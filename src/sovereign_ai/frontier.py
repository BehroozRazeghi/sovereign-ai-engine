# SPDX-License-Identifier: Apache-2.0
"""The hosted-model baseline: run the same task through a frontier API.

Used only by the comparison benchmark, and only when you ask for it: it sends the evaluation documents to
the provider. The serving gateway never imports this module.

    AnthropicBaseline   Claude through the `anthropic` SDK (signs in with `ant auth login` or ANTHROPIC_API_KEY)
    OpenAIEngine        any OpenAI-compatible hosted API (see engines.py)
"""
from __future__ import annotations

import time

from .engines import Completion


class AnthropicBaseline:
    def __init__(self, model: str = 'claude-haiku-5-5', timeout: float = 120.0):
        try:
            import anthropic
        except ImportError as e:
            raise RuntimeError('The hosted baseline needs: pip install "sovereign-ai-engine[frontier]"') from e
        self.model, self.client = model, anthropic.Anthropic(timeout=timeout, max_retries=4)

    def chat(self, messages: list[dict], max_tokens: int = 256, temperature: float = 0.0, **_) -> Completion:
        system = '\n'.join(m['content'] for m in messages if m['role'] == 'system')
        turns = [m for m in messages if m['role'] != 'system']
        start, first, parts = time.perf_counter(), None, []
        with self.client.messages.stream(model=self.model, max_tokens=max_tokens, temperature=temperature, system=system,
                                         messages=turns) as stream:
            for text in stream.text_stream:
                if first is None:
                    first = time.perf_counter()
                parts.append(text)
            usage = stream.get_final_message().usage
        end = time.perf_counter()
        return Completion(''.join(parts).strip(), usage.input_tokens, usage.output_tokens, 0, (first or end) - start, end - start, 'stop')
