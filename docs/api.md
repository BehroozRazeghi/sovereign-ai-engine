# API reference

The gateway listens on `http://127.0.0.1:8000` by default. Interactive documentation is at `/docs`.
When `SOVAI_API_KEYS` is set, every route except `/health` and `/` needs
`Authorization: Bearer <key>`.

## POST /v1/chat/completions

OpenAI-compatible. The body is forwarded to the model server with two changes: `max_tokens` is capped, and
`model` defaults to the configured model. Other fields (`temperature`, `stop`, `seed`,
`response_format` with a JSON schema, ...) pass through unchanged, so existing OpenAI clients work by
changing the base URL.

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Say hello in five words."}], "max_tokens": 32}'
```

The non-streaming response adds a `timings` object (`ttft_s`, `total_s`, `tokens_per_second`) to the usual
`choices` and `usage`. With `"stream": true` the response is the model server's event stream, ending with
`data: [DONE]`.

## POST /v1/summarize

The tuned task. Builds the same prompt the model was trained on, cuts the document to the configured number
of tokens with the model server's tokenizer, and returns the summary.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `text` | string | required | The document |
| `max_tokens` | integer | 256 | Upper limit on the summary length |
| `temperature` | number | 0 | 0 is deterministic |
| `stream` | boolean | false | Stream tokens as server-sent events |
| `model` | string | configured model | A model or adapter name the model server knows |

```json
{"summary": "...", "model": "default", "truncated": true,
 "usage": {"prompt_tokens": 823, "completion_tokens": 141},
 "timings": {"ttft_s": 1.9, "total_s": 4.2, "tokens_per_second": 61.0}}
```

## POST /v1/cost

The cost model as a service. Give either `api_model` (a model with a recorded list price) or
`input_price` and `output_price` in USD per million tokens.

| Field | Default | Meaning |
|---|---|---|
| `requests_per_second` | required | Sustained throughput of one machine |
| `hourly_price` | required | Machine cost, USD per hour |
| `utilisation` | 0.5 | Share of the month the machine has work |
| `fixed_monthly` | 0 | Overhead that does not grow with machines |
| `input_tokens`, `output_tokens` | 900, 180 | Tokens per request |
| `batch` | false | Use batch prices for the hosted API |

Returns the cost per request on both sides, the capacity of one machine, `crossover_requests_per_month`
(null when the API is cheaper at every volume) and a `curve` of monthly costs.

## GET /v1/models, /v1/stats, /metrics, /health

- `/v1/models` lists what the model server serves.
- `/v1/stats` returns request and token counts and P50 / P95 of latency and time to first token over the
  most recent 2,000 requests.
- `/metrics` is the Prometheus text format: `sovai_requests_total{route,status}`,
  `sovai_tokens_total{kind}`, `sovai_in_flight`, `sovai_request_seconds` (histogram).
- `/health` returns 200 when the model server answers and 503 when it does not.

## Errors

| Status | When |
|---|---|
| 400 | Body is not valid JSON, or a required field is missing |
| 401 | Missing or wrong API key |
| 413 | Body larger than the limit (2 MB by default) |
| 429 | More requests in flight than `SOVAI_MAX_CONCURRENCY`; retry after the `Retry-After` seconds |
| 502 / 503 | The model server returned an error or cannot be reached |

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `SOVAI_UPSTREAM` | `http://127.0.0.1:8080/v1` | Model server (OpenAI-compatible) |
| `SOVAI_MODEL` | `default` | Model name sent upstream |
| `SOVAI_UPSTREAM_KEY` | empty | Key for the model server, if it has one |
| `SOVAI_API_KEYS` | empty | Comma-separated gateway keys |
| `SOVAI_ALLOW_EXTERNAL` | off | `1` turns sovereign mode off |
| `SOVAI_AUDIT_LOG` | empty | Path of the request log |
| `SOVAI_MAX_CONCURRENCY` | 32 | Requests in flight before 429 |
| `SOVAI_MAX_TOKENS` | 4096 | Upper limit applied to `max_tokens` |
| `SOVAI_OTLP_ENDPOINT` | empty | OTLP collector for traces (needs the `tracing` extra) |
| `SOVAI_TASK` | `billsum` | Task behind `/v1/summarize` |
| `SOVAI_DECODING` | DRY sampler: `{"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2}` | Extra sampling fields for `/v1/summarize`, as JSON. For vLLM: `{"repetition_penalty": 1.1}` |
| `SOVAI_MACHINE_HOURLY_PRICE` | empty | Prefills the cost panel in the web UI |
| `SOVAI_URL`, `SOVAI_KEY` | | Endpoint and key used by the `sovai` client commands |
