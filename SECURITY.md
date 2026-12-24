# Security

## Reporting a problem

Please report security problems privately through GitHub's "Report a vulnerability" button on the
repository's Security tab, not in a public issue. Include the version, what you did, and what happened.
You should get a first answer within a week.

## What the project protects, and what it leaves to you

The gateway is meant to sit inside a network you control, in front of a model server that is not reachable
from anywhere else.

| Concern | What the project does | What you still need to do |
|---|---|---|
| Who may call the model | Bearer API keys, compared in constant time; `/health` and the web page are the only routes without a key | Set `SOVAI_API_KEYS` before listening beyond localhost; rotate keys; terminate TLS in a reverse proxy |
| Prompts leaving the network | Sovereign mode refuses to start when the model server or trace collector resolves to a public address; `sovai doctor` reports it | Enforce it at the network: no outbound route from the inference hosts (the compose file uses an internal network) |
| Libraries calling out | The container and the vLLM launcher set the offline switches (`HF_HUB_OFFLINE`, `VLLM_NO_USAGE_STATS`, `DO_NOT_TRACK`, ...) | Set the same variables wherever you train or serve outside the container |
| Logs | The audit log and metrics hold caller, route, sizes and timings, never prompt or answer text | Protect and rotate the log; the model server's own log is configured separately |
| Model files | `manifest.json` records size and SHA-256 of every exported file; `sovai verify` re-hashes them | Download base models from the publisher, check their hashes, and keep the manifest with the files |
| Overload | Request size cap, `max_tokens` cap, concurrency limit with HTTP 429 | Rate limits per key and quotas, if you need them, belong in the reverse proxy |
| Secrets | Keys are read from the environment; `.env` is git-ignored; nothing is written to the repository | Use a secret store in production |

## Not in scope

The model itself can be wrong, and a fine-tuned small model will state errors fluently. Prompt injection
through document text is possible like with any language model; the gateway does not filter content. Treat
model output as a draft that a person checks.
