# Privacy and data handling

The reason to self-host is control over where text goes. This page says where it goes in this project.

## Serving

| Data | Where it goes | Stored? |
|---|---|---|
| Request text (documents, prompts) | From the client to the gateway to the model server | No. Held in memory for the duration of the request |
| Model output | Back the same way | No |
| Audit log | A local file, if `SOVAI_AUDIT_LOG` is set | Caller (a hash prefix of the API key), route, model, token counts, timing, status. No text |
| Metrics | In memory, exposed at `/metrics` | Counts and timings only |
| Traces | An OTLP collector you run, if configured | Span attributes are sizes and timings only |
| Model server log | Wherever you point it | llama.cpp and vLLM can log prompts at verbose levels; keep the default level |

Sovereign mode is on by default. The gateway resolves the model server's address at start-up and refuses
to run if any resolved address is public. The same check applies to the trace collector. `sovai doctor`
prints the result of each check, including whether the offline switches for Hugging Face and vLLM are set.
vLLM reports anonymous usage statistics unless `VLLM_NO_USAGE_STATS=1` or `DO_NOT_TRACK=1` is set; the
launcher and the compose file set both.

These are configuration checks. They catch mistakes; they do not stop a compromised process. The control
that enforces the boundary is the network: give the inference hosts no outbound route. The compose file
does this with a Docker network marked `internal`.

## Training

Training reads the dataset and the base model from local disk (or downloads them once from the Hugging
Face Hub if you let it) and writes adapters, checkpoints and `run.json` under the output folder. Nothing is
uploaded. `run.json` contains configuration, counts, timings, loss values and a fingerprint (hash of
record ids) of the training subset, not the records.

A fine-tuned model can reproduce passages of its training data. If the training documents are
confidential, treat the adapter and every model merged from it as confidential too, and control who can
query it.

## Benchmarks

`benchmarks/` writes per-document model outputs to `runs/eval/`, which is git-ignored, and aggregates to
`results/`. The one script that sends text to a third party is `benchmarks/frontier_bench.py`, the hosted
comparison. It says so when it starts, and nothing else imports the module it uses.

## Datasets and models used for the published results

BillSum is public legislation with reference summaries; PubMedQA is built from public PubMed abstracts.
Neither is redistributed here. See [dependency-licenses.md](dependency-licenses.md) for licences.
