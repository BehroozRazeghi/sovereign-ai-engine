# Architecture

![Pipeline](figures/pipeline.png)

The project has two halves. The build path turns an open-weight base model and task data into a file a
server can load. The serving path puts that file behind an API on your own network and measures it.
Everything is driven by one command line, `sovai`, and each step leaves a small JSON record so a deployed
model can be traced back to how it was made.

## Modules

| Module | Role |
|---|---|
| `data.py` | Tasks (BillSum, PubMedQA): loading, cleaning, stable subsets, and the one function that builds the chat prompt for training, evaluation and serving |
| `train.py` | LoRA, QLoRA and full fine-tuning with one loop; loss on the answer tokens only; checkpoints, resume, `run.json` |
| `export.py` | Merge an adapter, convert to GGUF, quantize, write `manifest.json` with sizes and SHA-256; `verify` |
| `engines.py` | Client for any OpenAI-compatible server (streaming, time to first token), launchers for llama.cpp and vLLM, an in-process PyTorch engine |
| `gateway.py` | FastAPI service: API keys, limits, metrics, audit log, `/v1/chat/completions`, `/v1/summarize`, `/v1/cost`, web UI |
| `egress.py` | Sovereign-mode checks: is every address the gateway talks to local; are the offline switches set |
| `evaluate.py`, `metrics.py` | Run a test split through an engine with a resumable cache; ROUGE, accuracy, bootstrap intervals, paired comparisons |
| `loadgen.py` | Closed-loop and open-loop load tests: throughput, P50 / P95 of time to first token and latency |
| `cost.py` | Self-hosted against hosted-API cost and the volume where they cross |
| `frontier.py` | The hosted baseline for the comparison benchmark; never imported by the serving path |
| `tracing.py` | Optional OpenTelemetry spans without text |
| `cli.py` | The `sovai` commands |

The core package imports only the standard library. PyTorch, FastAPI and the provider SDKs are optional
extras, loaded when a command needs them.

## Design decisions

**One prompt function.** `Task.messages()` builds the chat messages for training, evaluation, the hosted
baseline and the gateway's `/v1/summarize`. A model is never evaluated or served on a prompt format other
than the one it was tuned on, which is the most common silent failure of fine-tuned small models.

**Loss on the answer only.** The prompt tokens are masked out of the loss. The model is taught to write
the summary, not to reproduce bill text, and the reported loss is per summary token.

**The same loop for LoRA, QLoRA and full fine-tuning.** The method changes how the model is loaded (frozen
full-precision base plus adapters, frozen 4-bit base plus adapters, or everything trainable); data order, batch
construction, schedule and logging are shared, so a comparison between methods compares the methods.

**Constant learning rate for comparisons.** With a constant rate after warm-up, a checkpoint at step N is
what a run of N steps would have produced. The learning curve in the results is made from checkpoints of
one run on that basis. The default for normal use is cosine decay.

**Serving engines are external processes.** llama.cpp and vLLM do the hard part of inference (batching,
KV cache, quantized kernels). This project starts them with sensible flags, talks to them over the
OpenAI-compatible API, and adds what they leave out: keys, limits, an audit trail, a cost model and a
check that nothing points outside the network. Swapping engines is a URL change.

**Time to first token is measured at the client.** All requests are streamed, including the ones the
gateway returns as a single JSON body, so the timing includes queueing and prompt processing as a caller
experiences them.

**Records, not logs of content.** `run.json` (training), `manifest.json` (export) and the audit log
(serving) hold configuration, counts, hashes and timings. None holds document or answer text.

## What a request does

![Deployment](figures/deployment.png)

1. The gateway checks the bearer key, the body size and the number of requests in flight.
2. For `/v1/summarize` it cleans the text, cuts it to the configured token budget using the model server's
   own tokenizer, and builds the task prompt. `/v1/chat/completions` passes the caller's messages through.
3. The request goes to the model server as a streamed chat completion. llama.cpp assigns it a slot and
   decodes it in the same batch as the other active slots.
4. Tokens stream back. The gateway forwards them (or collects them), records token counts, time to first
   token and total time in the metrics, and writes one audit line.

## Traceability

```
run.json        base model hashes, data fingerprint, method, rank, steps, loss curve
   |
manifest.json   for each exported file: size, SHA-256, precision, source file, the run it came from
   |
sovai verify    re-hashes the files on the serving host
sovai doctor    verify + upstream is local + offline switches + keys configured
```

## Extending

- **Another task:** add a `Task` subclass in `data.py` with its instruction and a loader that returns
  `Example(id, source, target)`. Training, evaluation, load tests and the gateway pick it up by name.
- **Another engine:** anything OpenAI-compatible works with `OpenAIEngine` as is. To have `sovai serve`
  start it, add a command builder next to `llama_cpp_command`.
- **Another hosted baseline:** `benchmarks/frontier_bench.py --base-url` takes any OpenAI-compatible API.
