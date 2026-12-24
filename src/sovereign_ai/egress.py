# SPDX-License-Identifier: Apache-2.0
"""Checks that keep inference inside your own network.

"Sovereign" here means something that can be tested: every address the gateway sends prompts to resolves to
a loopback, private or link-local address, and the libraries involved are told not to call home. These
checks run when the gateway starts (it refuses to start if they fail) and on demand with ``sovai doctor``.

They are a configuration check, not a firewall. A network policy that denies outbound traffic from the
inference hosts is still the control that enforces it; see docs/privacy.md.
"""
from __future__ import annotations

import ipaddress
import os
import socket
import urllib.parse

# Environment variables that stop the common libraries from contacting their vendors.
OFFLINE_ENV = {
    'HF_HUB_OFFLINE': '1',                  # Hugging Face Hub: never download or check for updates
    'TRANSFORMERS_OFFLINE': '1',
    'HF_HUB_DISABLE_TELEMETRY': '1',
    'VLLM_NO_USAGE_STATS': '1',             # vLLM reports anonymous usage statistics unless told not to
    'DO_NOT_TRACK': '1',
}


class SovereigntyError(RuntimeError):
    pass


def scope(address: str) -> str:
    ip = ipaddress.ip_address(address)
    if ip.is_loopback:
        return 'loopback'
    if ip.is_link_local:
        return 'link-local'
    if ip.is_private:
        return 'private'
    return 'public'


def classify(url: str, resolver=socket.getaddrinfo) -> dict:
    """Where a URL points: its host, the addresses it resolves to, and whether all of them are local."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ''
    try:
        addresses = sorted({info[4][0] for info in resolver(host, parts.port or (443 if parts.scheme == 'https' else 80))})
    except (OSError, UnicodeError):
        return {'url': url, 'host': host, 'addresses': [], 'scopes': ['unresolved'], 'local': False}
    scopes = sorted({scope(a.split('%')[0]) for a in addresses})
    return {'url': url, 'host': host, 'addresses': addresses, 'scopes': scopes, 'local': bool(addresses) and 'public' not in scopes}


def require_local(url: str, what: str = 'upstream', resolver=socket.getaddrinfo) -> dict:
    info = classify(url, resolver)
    if not info['local']:
        where = ', '.join(info['addresses']) or 'an address that does not resolve'
        raise SovereigntyError(f'{what} {url} points to {where}, which is outside this machine and its private network. '
                               'Sovereign mode only talks to local addresses; start the gateway with --allow-external to override.')
    return info


def offline_env(env: dict | None = None) -> dict:
    """Which offline switches are set in the environment."""
    env = os.environ if env is None else env
    return {name: env.get(name) == value for name, value in OFFLINE_ENV.items()}
