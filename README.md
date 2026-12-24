# Sovereign AI Engine

Fine-tune a small open-weight language model on your task, quantize it, serve it on your own hardware behind
an OpenAI-compatible API, and measure what you got: quality against prompting, latency under load, and the
request volume at which running it yourself costs less than a hosted API.

"Sovereign" has a concrete meaning here: prompts and documents go to a model server on a machine or network
you control, and nowhere else. The gateway checks that at start-up and refuses to run otherwise.

![Pipeline](docs/figures/pipeline.png)

## Features

- **Fine-tuning** with LoRA, QLoRA (4-bit base, GPU) or full fine-tuning through one training loop
  (Transformers + PEFT, optional Unsloth backend). Loss on the answer only, checkpoints, resume, and a
  `run.json` that records configuration, parameter counts, loss curve and fingerprints of data and base model.
- **Packaging**: merge the adapter or keep it separate, convert to GGUF, quantize to any llama.cpp level.
  `manifest.json` records size, SHA-256 and lineage of every file; `sovai verify` re-hashes them.
- **Serving** with llama.cpp (CPU or GPU, request slots with continuous batching, prompt cache) or vLLM
  (GPU), started with one command.
- **Gateway** (FastAPI): OpenAI-compatible `/v1/chat/completions`, a task endpoint `/v1/summarize`, API
  keys, request and concurrency limits, Prometheus metrics, an audit log that never contains text, optional
  OpenTelemetry traces, and a web UI.
- **Sovereign mode**: the gateway will not start if the model server or trace collector resolves to a
  public address. `sovai doctor` checks that, the offline switches of the libraries, and the model hashes.
- **Measurement**: ROUGE and accuracy with bootstrap intervals and paired comparisons; a load generator that
  reports throughput and P50 / P95 of time to first token and latency; a cost model that finds the volume
  crossover against hosted-API prices.
- **Two tasks built in**: BillSum (summarize legislation) and PubMedQA (yes / no / maybe with a reason).
  Adding a task is one small class.
- The core package has no third-party dependency. 51 tests run without a network, a model download
  or an API key.

## Results

Everything below was measured with **SmolLM2-135M-Instruct** on a **two-core CPU without a GPU**, so the
whole study, training included, can be repeated on a laptop. A 135M-parameter model is far smaller than what
you would deploy (2 to 4 billion parameters is the usual range for this kind of task); the absolute quality
is low and the summaries contain factual errors. What transfers is the method and the shape of each
trade-off. The numbers for a larger model on a GPU are yours to produce with the same commands
(see [Reproducing the results](#reproducing-the-results)).

### 1. Why fine-tune?

![Fine-tuning against prompting](docs/figures/finetune_vs_prompt.png)

| System (same model, same 100 test bills) | ROUGE-1 | ROUGE-2 | ROUGE-L | Words | Repeated trigrams |
|---|---|---|---|---|---|
| Prompt only | 0.309 | 0.106 | 0.197 (0.186 to 0.208) | 142 | 29% |
| Prompt with one worked example | 0.282 | 0.084 | 0.177 (0.167 to 0.187) | 154 | 30% |
| LoRA, 200 training bills | 0.343 | 0.175 | 0.251 (0.233 to 0.271) | 88 | 12% |
| LoRA, 400 training bills | 0.396 | 0.190 | 0.273 (0.257 to 0.289) | 149 | 27% |
| **LoRA, 600 training bills** | 0.329 | 0.187 | 0.259 (0.235 to 0.283) | 53 | 4% |

ROUGE-L is shown with its 95% bootstrap interval; the reference summaries average 175 words.

Fine-tuning on 600 bills raises ROUGE-L from 0.197 to 0.259 (paired difference
+0.062, 95% interval +0.036 to +0.087) and ROUGE-2 from 0.106 to 0.187. The prompted model
runs into the token limit on 69% of the bills and repeats itself; the tuned one writes a
short summary in the style of the references and stops, so each request needs a third of the generation
work (72 generated tokens instead of 212).
Putting a worked example in the prompt made this model worse, not better
(-0.020, 95% interval -0.033 to -0.007 on ROUGE-L): at 135M parameters a longer prompt is a distraction.

Three results cut the other way, and they matter more for a real decision:

- **It did not carry over.** On California bills, which the model never saw and whose summaries are
  written differently, the tuned model scores below the prompted one on ROUGE-L (0.142
  against 0.167; -0.025, 95% interval -0.040 to -0.008). Fine-tuning bought performance on one
  distribution, not general summarization skill.
- **More data did not keep helping on this metric.** After 400 bills ROUGE-L was 0.273, after 600
  it was 0.259, while the loss on development bills was still falling. ROUGE-2 is flat at about 0.19.
  What changed between the checkpoints is length (149 words against 53), and ROUGE
  rewards length up to the reference's.
- **The decoding setting chosen on development bills did not hold up.** A repetition penalty of 1.1 won
  on 30 development bills and is used throughout; on the test bills, plain greedy decoding scored higher
  for the final model (ROUGE-L 0.284; chosen minus greedy -0.025, 95% interval -0.041 to -0.010).
  Thirty bills were too few to choose it.

The summaries also contain invented details. One test bill offers first-time buyers a credit of up to
$1,500; the tuned model's summary says "up to $5 million in refunds". ROUGE does not see that kind of
error, and nothing in this evaluation counts them.

![Learning curve](docs/figures/learning_curve.png)

### 2. Training method

![Three ways to adapt a model](docs/figures/methods.png)

![Training method](docs/figures/training_method.png)

| Method (400 training bills each) | Weights trained | You ship | Training time per bill | Peak memory | ROUGE-2 | ROUGE-L (95% interval) | Words |
|---|---|---|---|---|---|---|---|
| LoRA rank 4 | 1.2M (0.9%) | 5 MB | 7.4 s | 4.3 GB | 0.180 | 0.262 (0.242 to 0.285) | 98 |
| LoRA rank 16 | 4.9M (3.6%) | 20 MB | 6.2 s | 4.4 GB | 0.190 | 0.273 (0.257 to 0.289) | 149 |
| Full fine-tuning | 134.5M (100.0%) | 538 MB | 5.8 s | 4.5 GB | 0.194 | 0.280 (0.262 to 0.297) | 169 |

With the same 400 bills, the ordering is what the parameter counts suggest (full fine-tuning, then rank
16, then rank 4), on the test bills and on the development loss alike, but the differences are small and
mostly inside the noise: full fine-tuning minus rank 16 is +0.007 ROUGE-L (95% interval -0.007 to +0.022).
For that, full fine-tuning trains about 27 times as many weights and ships a 538 MB model where LoRA ships a
20 MB adapter.

One expectation did not hold at this size. LoRA is not faster and saves almost no memory here: a training
step takes 6 to 7 seconds per bill for every method, and peak memory is 4.3 to 4.5 GB for all three. With
a 135M model and 1,000-token inputs, time and memory go into the forward and backward pass through the
frozen layers, which LoRA still needs. Its savings are the optimizer state and the artefact, and those
scale with model size: at 3B parameters the gradients and optimizer state of full fine-tuning alone are
tens of gigabytes.

QLoRA loads the frozen base in 4-bit so that a larger model fits in GPU memory; it needs a CUDA GPU and was
not run here. Merging the adapter into the base or applying it when the server starts gives the same
output (95% of 20 summaries identical, ROUGE-L between the two
0.99). As 16-bit GGUF files the adapter is 10 MB next to a
271 MB base, so one base model can serve many tasks.

### 3. Quantization trade-off

![Quantization](docs/figures/quantization.png)

| Precision | File | Bits per weight | ROUGE-L (95% interval) | Same output as 16-bit | Tokens/s |
|---|---|---|---|---|---|
| F16 | 271 MB | 16.1 | 0.265 (0.235 to 0.296) | 100% | 29 |
| Q8_0 | 145 MB | 8.6 | 0.267 (0.234 to 0.300) | 23% | 33 |
| Q6_K | 138 MB | 8.2 | 0.270 (0.239 to 0.304) | 12% | 41 |
| Q5_K_M | 112 MB | 6.7 | 0.277 (0.244 to 0.311) | 0% | 52 |
| Q4_K_M | 105 MB | 6.3 | 0.246 (0.217 to 0.276) | 2% | 63 |
| Q3_K_M | 94 MB | 5.6 | 0.236 (0.209 to 0.265) | 0% | 62 |
| Q2_K | 88 MB | 5.2 | 0.205 (0.185 to 0.226) | 0% | 56 |

Down to 5-bit the score is indistinguishable from 16-bit on 60 bills. At 4-bit it is
0.246 (paired difference to 16-bit -0.019, 95% interval -0.043 to +0.003) and at 2-bit
0.205 (-0.060, 95% interval -0.087 to -0.034). Going from 16-bit to 4-bit makes the file
2.6 times smaller and generation
2.2 times faster on this CPU.

Two things are specific to a model this small. The file shrinks less than the names suggest ("Q4" is
6.3 bits per weight here) because the embedding table is a fifth of the
weights and is kept at higher precision. And the output is fragile: even at 8-bit only
23% of the summaries are word-for-word the same as at 16-bit. The average
score hides that individual answers change, so a quantized model has to be evaluated on the task, not
assumed equivalent. Larger models tolerate 4-bit better than this one does; measure yours.

### 4. Inference: batching and caching

![Serving under load](docs/figures/serving.png)

One request alone takes about 4 seconds here, most of it reading the
823-token prompt (2.8 s to the first token). Two CPU cores have
no spare capacity for batching to use, so throughput barely moves: with eight clients,
14 generated tokens per second with one slot,
18 with two and 16 with four. What the slots
change is who waits and for how long. With one slot the eighth client waits behind seven others (P95 time
to first token 34 s); with two slots it is 24 s. Four slots on two cores
split the same compute more ways and the P95 of total latency gets worse (40 s against
28 s). On a CPU, set the slots to about the number of cores. Continuous batching
multiplies throughput on a GPU, where one forward pass serves many requests at nearly the cost of one;
that measurement needs your GPU (`sovai loadtest` against vLLM).

![KV cache](docs/figures/kv_cache.png)

Without the KV cache every new token recomputes the whole sequence: 64 tokens after an 823-token
prompt take 108 seconds instead of 5.1
(21 times slower), and the gap widens with every token. Every serving engine
has it on; the measurement shows why. The same store pays off across requests: when prompts share a prefix
(here instructions plus a worked example, 743 of 1,120
tokens), the first token arrives after 1.67 s instead of
3.61 s. Put what is fixed at the start of the prompt and the document at the end.

### 5. Volume crossover

![Cost crossover](docs/figures/cost_crossover.png)

A request in this workload is 823 prompt tokens and 72
generated tokens. At list prices that is $0.00012 on Claude Haiku 5.5, $0.00236 on Sonnet 5.6 and
$0.00472 on Opus 5.6.

- **The CPU machine that was load-tested** (0.25 requests per second measured; price
  assumed at $0.08 per hour, 50% utilisation) costs
  $0.00017 per request when it is full. That is more than Haiku 5.5, so
  against the cheapest hosted tier it never pays for itself. Against Sonnet 5.6 it crosses at
  24,734 requests a month (814 a day).
- **A rented GPU serving a 2 to 4B model** (assumed: $1.00 per hour, 8
  requests per second; replace both with your own numbers) crosses Sonnet 5.6 at 309,181 requests a
  month and Haiku 5.5 only at 6.2 million.

The crossover moves by a factor of 40 depending on which hosted model you compare
with, so the first question is which hosted model the task would need. The comparison is also only fair
if the self-hosted model is good enough for the task, and a 135M model is not a substitute for a frontier
model. At low volume, cost is not the reason to self-host. Control over where the documents go is.

![Crossover by hosted model](docs/figures/crossover_by_model.png)

Details, intervals and the things that did not work are in [docs/evaluation.md](docs/evaluation.md). The
reasoning behind each decision is in [docs/case-study.md](docs/case-study.md).

## Quick start

You need Python 3.10 or newer and llama.cpp (two build commands, see
[docs/deployment.md](docs/deployment.md)).

```bash
git clone https://github.com/BehroozRazeghi/sovereign-ai-engine && cd sovereign-ai-engine
pip install -e ".[train,export,data,api]"
export LLAMA_CPP_DIR=$PWD/llama.cpp LLAMA_SERVER=$PWD/llama.cpp/build/bin/llama-server

# 1. fine-tune (downloads BillSum on first use; about 87 minutes on two CPU cores for these settings)
sovai train --model models/smollm2-135m-instruct --out runs/billsum-lora --steps 150 --schedule constant

# 2. merge, convert, quantize
sovai export --base models/smollm2-135m-instruct --adapter runs/billsum-lora --out models/billsum

# 3. serve: llama.cpp on :8080, gateway and web UI on http://127.0.0.1:8000
sovai up models/billsum/model-q4_k_m.gguf --parallel 4
```

In another terminal:

```bash
sovai summarize examples/bill.txt
```

```text
Rural Library Broadband Access Act - Directs the Director of the Institute of Museum and Library Services to establish a program to award grants to eligible libraries for upgrading broadband connections, purchasing related equipment, training library staff, and providing services such as telehealth and coursework.

[483 prompt tokens, 54 generated, first token after 1.25 s, 62.5 tokens/s, 2.10 s in total]
```

That is the real output of the fine-tuned 135M model at 4-bit on the example bill. Then check the
deployment, measure it and price it:

```bash
sovai doctor --models models/billsum
sovai loadtest --concurrency 1 2 4
sovai cost --rps 0.35 --hourly 0.08 --input-tokens 823 --output-tokens 72
```

```text
$ sovai doctor --models models/billsum
[ok] upstream http://127.0.0.1:8080/v1 resolves to 127.0.0.1 (loopback)
[ok] upstream answers (default)
[ok] HF_HUB_OFFLINE=1 is set
[note] TRANSFORMERS_OFFLINE=1 is not set
[note] HF_HUB_DISABLE_TELEMETRY=1 is not set
[note] VLLM_NO_USAGE_STATS=1 is not set
[note] DO_NOT_TRACK=1 is not set
[note] 0 gateway API key(s) configured in SOVAI_API_KEYS
[ok] model file model-f16.gguf matches its manifest hash
[ok] model file model-q8_0.gguf matches its manifest hash
[ok] model file model-q4_k_m.gguf matches its manifest hash
[ok] model file adapter.gguf matches its manifest hash

$ sovai loadtest --concurrency 1 2 4
clients   req/s  out tok/s  TTFT p50  TTFT p95  latency p50  latency p95
      1    0.34       17.7      2.05      2.85         2.84         3.69
      2    0.37       22.4      1.90      4.57         5.44         6.80
      4    0.38       24.0      6.82      8.59         9.42        12.56

$ sovai cost --rps 0.35 --hourly 0.08 --input-tokens 823 --output-tokens 72
self-hosted: $58 per machine-month, capacity 459,900 requests/month at 50% utilisation, $0.00013 per request when full
claude-haiku-5-5             $0.00012 per request   crossover: never (the API is cheaper per request than a full machine)
claude-sonnet-5-6            $0.00237 per request   crossover: 24,683 requests/month (812 per day)
claude-opus-5-6              $0.00473 per request   crossover: 12,342 requests/month (406 per day)
```

The notes from `doctor` are the offline switches that were not set in that shell; `.env.example` lists
them. The load test here ran at about 0.35 requests per second; the benchmark behind the results section
used other bills and longer answers and measured 0.25. Use your own number in `sovai cost`.

To try the serving side without training anything, start `sovai up` with any chat model in GGUF format.

### Web UI

![Web UI](docs/figures/web-ui.png)

Paste a document, watch the summary stream in, and see what the same tokens would cost on a hosted API. The
lower panel is the cost model: enter what your machine costs and what your load test measured. The page
loads nothing from other origins.

## Optional components

| Extra | Adds | Needed for |
|---|---|---|
| `train` | PyTorch, Transformers, PEFT | `sovai train`, merging adapters |
| `qlora` | bitsandbytes, accelerate | `--method qlora` (CUDA GPU) |
| `export` | gguf | converting to GGUF (with a llama.cpp checkout) |
| `data` | datasets | loading BillSum / PubMedQA from the Hugging Face Hub |
| `api` | FastAPI, uvicorn | the gateway and web UI |
| `frontier` | anthropic, openai | the hosted-model comparison benchmark |
| `tracing` | OpenTelemetry | traces to Phoenix / Arize or any OTLP collector |
| `figures` | matplotlib | regenerating the charts |

External tools: llama.cpp (conversion, quantization, CPU / GPU serving), vLLM (GPU serving), Unsloth
(optional faster training on a GPU). Licences are listed in
[docs/dependency-licenses.md](docs/dependency-licenses.md).

## Choosing a configuration

| Question | Start with | Why |
|---|---|---|
| Prompt or fine-tune? | Fine-tune when the task is narrow, the output format is fixed and you have a few hundred examples | +0.06 ROUGE-L here from 600 examples, shorter and cheaper outputs; but no gain outside the training distribution |
| LoRA, QLoRA or full? | LoRA; QLoRA when the base does not fit in GPU memory at 16-bit | The adapter is 3.6% of the weights and 20 MB; see the method table above |
| How much data? | A few hundred examples, then check a learning curve on held-out data | Most of the gain came from the first 200 bills |
| Which precision? | 8-bit or 5-bit; test 4-bit on your task before using it | 4-bit and below lost ROUGE-L on this small model |
| How many slots? | About one per CPU core; on a GPU let vLLM batch and load-test for the knee | More slots than cores made P95 latency worse |
| Self-host or API? | Run `sovai cost` with your measured throughput and the hosted model you would need | Against the cheapest hosted tier the crossover can be millions of requests a month, or never |
| Decoding | Greedy, with a mild repetition penalty if the model loops; choose on enough held-out examples | 30 development bills were too few here |

## How it works

Training, evaluation and serving all build the prompt with the same function, so a model is never served
on a format it was not tuned on. The training loop is shared by LoRA, QLoRA and full fine-tuning; only the
way the model is loaded differs. Serving engines are separate processes that speak the OpenAI API, and the
gateway adds keys, limits, metering and the locality check in front of them. Each step leaves a JSON record
(`run.json`, `manifest.json`, audit log) with configuration, hashes, counts and timings, never text.
[docs/architecture.md](docs/architecture.md) has the details and
[docs/privacy.md](docs/privacy.md) says where data goes.

![Where the data goes](docs/figures/deployment.png)

The gateway is OpenAI-compatible, so the earlier projects in this series
([document-intelligence](https://github.com/BehroozRazeghi/document-intelligence),
[enterprise-search](https://github.com/BehroozRazeghi/enterprise-search),
[conversation-intelligence](https://github.com/BehroozRazeghi/conversation-intelligence)) can use a model
served here by pointing their base-URL option at it; see [docs/deployment.md](docs/deployment.md).

## Reproducing the results

![What is measured](docs/figures/evaluation.png)

[benchmarks/README.md](benchmarks/README.md) lists the commands in order. Result files in `results/` hold
aggregates only; per-document outputs stay in `runs/`, which is git-ignored.

Three parts of the study need hardware or accounts this repository's results were produced without:

```bash
# a) Original weights and the official dataset (the published runs used a recovered checkpoint, see Limitations)
python -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolLM2-135M-Instruct', local_dir='models/smollm2-135m-instruct')"
python benchmarks/train_runs.py --model models/smollm2-135m-instruct --runs runs        # BillSum comes from the Hub

# b) The same bills through a hosted frontier model (sends the test bills to the provider)
pip install -e ".[frontier]" && ant auth login
python benchmarks/frontier_bench.py --model claude-haiku-5-5 --tokenizer models/smollm2-135m-instruct

# c) A 2 to 4B model with QLoRA and vLLM on a GPU
sovai train --model Qwen/Qwen3-1.7B --method qlora --steps 1500 --batch-size 4 --n-train 8000 --out runs/qwen3-qlora
```

## Project layout

```
src/sovereign_ai/     data, train, export, engines, gateway, egress, evaluate, metrics, loadgen, cost, cli, web UI
benchmarks/           scripts that produce results/*.json (training runs, quality, quantization, serving, KV cache, cost)
results/              aggregate result files behind every number and chart
docs/                 architecture, evaluation, case study, API, deployment, privacy, licences, figures
scripts/              chart and diagram generators
tests/                51 tests: no network, no model download, no API key
examples/             an example bill
Dockerfile, docker-compose.yml   gateway image; llama.cpp (CPU) and vLLM (GPU) profiles
```

## Limitations

- **The model is tiny.** SmolLM2-135M was chosen so that everything runs on two CPU cores. Its summaries
  are short, miss most of a long bill and contain invented facts. Do not read the absolute scores as what
  a 2 to 4B model would do.
- **The weights and data came through side doors.** The machine these results were produced on could not
  reach the Hugging Face Hub. The base model was rebuilt from a 4-bit GGUF file that ships inside the PyPI
  package `llm-smollm2` (`benchmarks/gguf_to_hf.py`), so it is slightly worse than the original 16-bit
  weights and already carries quantization error. BillSum was read from a GitHub mirror whose record counts
  (18,949 / 3,269 / 1,237) match the paper. Re-running with the official weights and dataset is the first
  item under "Reproducing the results".
- **Small evaluation.** 100 US test bills, 50 California bills, 60 for quantization, one training seed,
  bills cut to their first 768 tokens (a median bill is about 1,170 words). The intervals are wide and are
  reported everywhere.
- **ROUGE only.** There is no factuality metric and no human rating. ROUGE is blind to exactly the errors a
  small model makes.
- **Untuned settings.** Learning rates are common defaults. The decoding setting was chosen on 30
  development bills and turned out not to be the best on the test set.
- **Not run here:** QLoRA and the Unsloth backend (no GPU), vLLM (no GPU), the hosted-model comparison (no
  credentials on the build machine), the Docker images (no Docker daemon), tracing to Phoenix, and the
  PubMedQA task. The code paths exist and their command construction and error handling are unit-tested;
  the GPU cost scenario uses an assumed throughput and says so wherever it appears.
- **Machine prices are assumptions** in the cost results. Put in your own.
- **The gateway is deliberately small.** It has API keys, size and concurrency limits and an audit log. It
  has no per-key quotas and no TLS; put a reverse proxy in front for those.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Models and datasets have their own licences
([docs/dependency-licenses.md](docs/dependency-licenses.md)).
