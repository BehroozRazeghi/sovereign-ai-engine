# SPDX-License-Identifier: Apache-2.0
"""The hosted-model baseline: run the same task through a frontier API.

Used only by the comparison benchmark, and only when you ask for it: it sends the evaluation documents to
the provider. The serving gateway never imports this module.

    AnthropicBaseline   Claude through the `anthropic` SDK (signs in with `ant auth login` or ANTHROPIC_API_KEY)
    OpenAIEngine        any OpenAI-compatible hosted API (see engines.py)

Current Claude models think before they answer, and thinking counts toward ``max_tokens`` and is billed as
output. A limit sized for the answer alone (the 256 tokens the local model gets) cuts the reply off before
any text appears. So the request limit here is the answer budget plus room for thinking, the effort level is
set explicitly, and the stop reason is recorded so a cut-off answer shows up in the results.
"""
from __future__ import annotations

import time

from .engines import Completion


class AnthropicBaseline:
    def __init__(self, model: str = 'claude-haiku-5-5', effort: str = 'low', thinking: str = 'default', answer_tokens: int = 1024,
                 thinking_room: int = 8000, timeout: float = 300.0):
        """``thinking='off'`` sends ``thinking: {"type": "disabled"}``, which Claude Haiku 5.5 accepts and
        Claude Sonnet 5.6 rejects; ``'default'`` leaves the model's adaptive thinking on."""
        try:
            import anthropic
        except ImportError as e:
            raise RuntimeError('The hosted baseline needs: pip install "sovereign-ai-engine[frontier]"') from e
        if thinking not in ('default', 'off'):
            raise ValueError("thinking must be 'default' or 'off'")
        self.model, self.effort, self.thinking = model, effort, thinking
        self.max_tokens = answer_tokens + (0 if thinking == 'off' else thinking_room)
        self.client = anthropic.Anthropic(timeout=timeout, max_retries=4)

    def chat(self, messages: list[dict], max_tokens: int = 256, temperature: float = 0.0, **_) -> Completion:
        """``max_tokens`` and ``temperature`` are accepted for interface compatibility and not sent: the limit
        is set in the constructor (see the module note) and current Claude models do not take a temperature."""
        system = '\n'.join(m['content'] for m in messages if m['role'] == 'system')
        turns = [m for m in messages if m['role'] != 'system']
        body: dict = {'output_config': {'effort': self.effort}}
        if self.thinking == 'off':
            body['thinking'] = {'type': 'disabled'}
        start, first, parts = time.perf_counter(), None, []
        with self.client.messages.stream(model=self.model, max_tokens=self.max_tokens, system=system, messages=turns, extra_body=body) as stream:
            for text in stream.text_stream:                 # answer text only; thinking is not part of this stream
                if first is None:
                    first = time.perf_counter()
                parts.append(text)
            final = stream.get_final_message()
        end = time.perf_counter()
        # output_tokens is what is billed: the answer plus any thinking
        return Completion(''.join(parts).strip(), final.usage.input_tokens, final.usage.output_tokens, 0, (first or end) - start, end - start,
                          'length' if getattr(final, 'stop_reason', None) == 'max_tokens' else 'stop')
