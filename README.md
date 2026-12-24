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
- **Serving** with llama.cpp (CPU or GPU, request slots with continuous batching, prompt cache) or vLLM (GPU),
  started with one command.
- **Gateway** (FastAPI): OpenAI-compatible `/v1/chat/completions`, a task endpoint `/v1/summarize`, API keys,
  request and concurrency limits, Prometheus metrics, an audit log that never contains text, optional
  OpenTelemetry traces, and a web UI.
- **Sovereign mode**: the gateway will not start if the model server or trace collector resolves to a public
  address. `sovai doctor` checks that, the offline switches of the libraries, and the model hashes.
- **Measurement**: ROUGE and accuracy with bootstrap intervals and paired comparisons; a load generator that
  reports throughput and P50 / P95 of time to first token and latency; a cost model that finds the volume
  crossover against hosted-API prices.
- **Two tasks built in**: BillSum (summarize legislation) and PubMedQA (yes / no / maybe with a reason).
  Adding a task is one small class.
- The core package has no third-party dependency. 54 tests run without a network, a model download or an API
  key.

## Results

Everything below was measured with **SmolLM2-135M-Instruct** on a **desktop CPU without a GPU** (Intel Core
i7-7700K, about three hours for the whole study, training included), with the official weights and dataset. A
135M-parameter model is far smaller than what you would deploy (2 to 4 billion parameters is the usual range
for this kind of task); the absolute quality is low and the summaries can contain factual errors. What
transfers is the method and the shape of each trade-off. The numbers for a larger model on a GPU are yours to
produce with the same commands (see [Reproducing the results](#reproducing-the-results)).

### 1. Why fine-tune?

![Fine-tuning against prompting](docs/figures/finetune_vs_prompt.png)

| System (same model, same 100 test bills) | ROUGE-1 | ROUGE-2 | ROUGE-L | Words | Repeated trigrams |
|---|---|---|---|---|---|
| Prompt only | 0.343 | 0.149 | 0.221 (0.207 to 0.237) | 145 | 17% |
| Prompt with one worked example | 0.283 | 0.067 | 0.174 (0.165 to 0.182) | 171 | 9% |
| LoRA, 200 training bills | 0.332 | 0.185 | 0.264 (0.243 to 0.287) | 89 | 18% |
| LoRA, 400 training bills | 0.382 | 0.193 | 0.286 (0.267 to 0.305) | 182 | 43% |
| **LoRA, 600 training bills** | 0.343 | 0.214 | 0.284 (0.254 to 0.315) | 59 | 8% |

ROUGE-L is shown with its 95% bootstrap interval; the reference summaries average 175 words.

Fine-tuning on 600 bills raises ROUGE-L from 0.221 to 0.284 (paired difference +0.062, 95% interval +0.031 to
+0.095) and ROUGE-2 from 0.149 to 0.214. ROUGE-1 does not change. The clearer effect is on behaviour. The
prompted model runs into the token limit on 70% of the bills; the tuned one writes a short summary in the
style of the references and stops, so a request needs a third of the generation work (78 tokens instead of
225). It also invents fewer figures: 4% of its summaries contain a number that is not in the bill, against 20%
for the prompted model.

Three results qualify this, and they matter for a real decision:

- **The worked example backfired.** With one example in the prompt, the model mostly repeats the example's
  summary instead of summarizing the bill: 79% of the outputs are largely a copy of it. ROUGE-L falls to
  0.174. The score alone looks like a mild loss; reading the outputs shows a complete failure. Under the
  settings of version 1.0.0 (other weights, a repetition penalty) the same prompt also scored worse but rarely
  copied, so test few-shot prompting with your own model and decoding.
- **The gain did not carry over.** On California bills, which are written and summarized by a different
  office, the tuned model is no better than the prompted one (ROUGE-L 0.160 against 0.184; -0.024, 95%
  interval -0.053 to +0.007) and worse on ROUGE-1. Fine-tuning bought performance on one kind of document, not
  general summarization skill.
- **ROUGE cannot tell a good summary from a rambling one.** The 400-bill and 600-bill checkpoints score the
  same ROUGE-L (0.286 and 0.284). The first is cut off at the token limit on 90% of the bills and repeats 43%
  of its word trigrams; the second stops by itself on 89% of them and repeats 8%. Track length, repetition and
  cut-offs next to the score.

![Learning curve](docs/figures/learning_curve.png)

### 2. Training method

![Three ways to adapt a model](docs/figures/methods.png)

![Training method](docs/figures/training_method.png)

| Method (400 training bills each) | Weights trained | You ship | Training time per bill | Peak memory | ROUGE-2 | ROUGE-L (95% interval) | Words |
|---|---|---|---|---|---|---|---|
| LoRA rank 4 | 1.2M (0.9%) | 5 MB | 4.0 s | 4.7 GB | 0.179 | 0.262 (0.242 to 0.282) | 127 |
| LoRA rank 16 | 4.9M (3.6%) | 20 MB | 3.9 s | 4.9 GB | 0.193 | 0.286 (0.267 to 0.305) | 182 |
| Full fine-tuning | 134.5M (100.0%) | 538 MB | 3.5 s | 4.3 GB | 0.199 | 0.285 (0.267 to 0.302) | 193 |

With the same 400 bills, LoRA at rank 16 scores the same as full fine-tuning (full minus rank 16: -0.002
ROUGE-L, 95% interval -0.017 to +0.012). It trains 3.6% of the weights and ships a 20 MB adapter instead of a
538 MB model. Rank 4 is measurably worse than rank 16 (-0.025, 95% interval -0.042 to -0.006).

One common expectation did not hold at this size: LoRA is not faster to train and does not save memory. A
training step takes 3.5 to 4 seconds per bill for every method, and peak memory is 4.3 to 4.9 GB with no
advantage for LoRA. With a 135M model and 1,000-token inputs, the cost is in the activations and the backward
pass through the frozen layers, which LoRA still needs. What it saves is the gradients and optimizer state of
the base model, and those grow with model size: at 3B parameters they are tens of gigabytes.

QLoRA loads the frozen base in 4-bit so that a larger model fits in GPU memory; it needs a CUDA GPU and was
not run here. Merging the adapter into the base or applying it when the server starts gives the same output
(100% of 20 summaries identical, ROUGE-L between the two 1.00). As 16-bit GGUF files the adapter is 10 MB next
to a 271 MB base, so one base model can serve many tasks.

### 3. Quantization trade-off

![Quantization](docs/figures/quantization.png)

| Precision | File | Bits per weight | ROUGE-L (95% interval) | Same output as 16-bit | Tokens/s |
|---|---|---|---|---|---|
| F16 | 271 MB | 16.1 | 0.290 (0.252 to 0.331) | 100% | 76 |
| Q8_0 | 145 MB | 8.6 | 0.302 (0.263 to 0.341) | 43% | 111 |
| Q6_K | 138 MB | 8.2 | 0.285 (0.249 to 0.324) | 37% | 114 |
| Q5_K_M | 112 MB | 6.7 | 0.271 (0.235 to 0.309) | 15% | 127 |
| Q4_K_M | 105 MB | 6.3 | 0.281 (0.242 to 0.325) | 12% | 130 |
| Q3_K_M | 94 MB | 5.6 | 0.261 (0.228 to 0.296) | 2% | 137 |
| Q2_K | 88 MB | 5.2 | 0.231 (0.209 to 0.253) | 0% | 140 |

From 16-bit down to 4-bit the score stays within noise on 60 bills (4-bit minus 16-bit: -0.008, 95% interval
-0.028 to +0.011). It drops at 3-bit (-0.029, 95% interval -0.051 to -0.010) and further at 2-bit (-0.058, 95%
interval -0.100 to -0.021). Going from 16-bit to 4-bit makes the file 2.6 times smaller and generation 1.7
times faster on this CPU, so 4-bit is the setting used for serving here.

An unchanged average does not mean unchanged answers. At 8-bit, 43% of the summaries are word for word the
same as at 16-bit; at 4-bit, 12%. Where single answers matter, compare the quantized model with the original
on your own cases, not only on a mean score. The files also shrink less than the names suggest ("Q4" is 6.3
bits per weight here), because the embedding table is a fifth of this small model and is kept at higher
precision.

### 4. Inference: batching and caching

![Serving under load](docs/figures/serving.png)

One request alone takes 1.4 seconds, of which 0.9 s is reading the 823-token prompt. On a CPU, batching adds
little throughput: with eight clients the server handles 0.71 requests per second with one slot, 0.81 with two
and 0.88 with four. What the slots change is how the waiting is distributed. With four slots the P95 time to
first token falls from 11 s to 8 s, because more requests start early, and the P95 of total latency rises from
11.5 s to 12.7 s, because the active ones share the same cores. More slots suit an interactive page that
streams; fewer suit a batch job. On a GPU, continuous batching multiplies throughput, because one forward pass
serves many requests at nearly the cost of one. That measurement needs a GPU (`sovai loadtest` against vLLM).

![KV cache](docs/figures/kv_cache.png)

Without the KV cache every new token recomputes the whole sequence: 64 tokens after an 823-token prompt take
43 seconds instead of 2.8 (15 times slower), and the gap widens with every token. Every serving engine has it
on; the measurement shows why. The same store pays off across requests: when prompts share a prefix (here
instructions plus a worked example, 743 of 1,120 tokens), the first token arrives after 0.47 s instead of 1.29
s. Put what is fixed at the start of the prompt and the document at the end.

### 5. Volume crossover

![Cost crossover](docs/figures/cost_crossover.png)

A request in this workload is 823 prompt tokens and 78 generated tokens. At list prices that is $0.00012 on
Claude Haiku 5.5, $0.00242 on Sonnet 5.6 and $0.00485 on Opus 5.6.

- **The CPU machine that was load-tested** handles 0.62 requests per second (measured). At an assumed $0.08
  per hour and 50% utilisation it costs less than Sonnet 5.6 above 24,090 requests a month (792 a day) and
  less than Haiku 5.5 above 481,793. The Haiku figure depends on the machine being cheap: above $0.14 per hour
  it never pays off, and rented 8-thread machines often cost more than that.
- **A rented GPU serving a 2 to 4B model** (assumed: $1.00 per hour, 8 requests per second; replace both with
  your own numbers) costs less than Sonnet 5.6 above 301,120 requests a month and less than Haiku 5.5 only
  above 6.0 million.

The crossover moves by a factor of 40 depending on which hosted model you compare with, so the first question
is which hosted model the task would need. The comparison is also only fair if the self-hosted model is good
enough for the task, and a 135M model is not a substitute for a frontier model. At low volume, cost is not the
reason to self-host. Control over where the documents go is.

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

# 0. download the base model and BillSum
python benchmarks/get_assets.py

# 1. fine-tune (about 41 minutes on a 4-core desktop CPU for these settings)
sovai train --model models/smollm2-135m-instruct --data data/billsum/train.csv --out runs/billsum-lora --steps 150 --schedule constant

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
Rural Library Broadband Access Act - Directs the Director of the Institute of Museum and Library Services to establish a program to award grants to eligible libraries for upgrading broadband connections and purchasing related equipment.

[483 prompt tokens, 40 generated, first token after 0.64 s, 107.8 tokens/s, 1.00 s in total]
```

That is the real output of the fine-tuned 135M model at 4-bit on the example bill. Then check the deployment,
measure it and price it:

```bash
sovai doctor --models models/billsum
sovai loadtest --concurrency 1 2 4 --max-tokens 96
sovai cost --rps 0.79 --hourly 0.08 --input-tokens 823 --output-tokens 78
```

```text
$ sovai doctor --models models/billsum
[ok] upstream http://127.0.0.1:8080/v1 resolves to 127.0.0.1 (loopback)
[ok] upstream answers (default)
[note] HF_HUB_OFFLINE=1 is not set
[note] TRANSFORMERS_OFFLINE=1 is not set
[note] HF_HUB_DISABLE_TELEMETRY=1 is not set
[note] VLLM_NO_USAGE_STATS=1 is not set
[note] DO_NOT_TRACK=1 is not set
[note] 0 gateway API key(s) configured in SOVAI_API_KEYS
[ok] model file model-f16.gguf matches its manifest hash
[ok] model file model-q8_0.gguf matches its manifest hash
[ok] model file model-q4_k_m.gguf matches its manifest hash
[ok] model file adapter.gguf matches its manifest hash

$ sovai loadtest --concurrency 1 2 4 --max-tokens 96
clients   req/s  out tok/s  TTFT p50  TTFT p95  latency p50  latency p95
      1    0.59       36.4      1.11      1.59         1.72         2.10
      2    0.73       40.7      1.54      2.43         2.66         3.69
      4    0.79       40.7      3.27      4.30         4.64         6.12

$ sovai cost --rps 0.79 --hourly 0.08 --input-tokens 823 --output-tokens 78
self-hosted: $58 per machine-month, capacity 1,038,060 requests/month at 50% utilisation, $0.00006 per request when full
claude-haiku-5-5             $0.00012 per request   crossover: 481,451 requests/month (15,837 per day)
claude-sonnet-5-6            $0.00243 per request   crossover: 24,073 requests/month (792 per day)
claude-opus-5-6              $0.00485 per request   crossover: 12,036 requests/month (396 per day)
```

The notes from `doctor` are the offline switches that were not set in that shell; `.env.example` lists them.
The load test reached 0.79 requests per second, which is the number passed to `sovai cost`; the results
section uses a more conservative 0.62, scaled to the full length of the answers.

To try the serving side without training anything, start `sovai up` with any chat model in GGUF format.

### Web UI

![Web UI](docs/figures/web-ui.png)

Paste a document, watch the summary stream in, and see what the same tokens would cost on a hosted API. The
lower panel is the cost model: enter what your machine costs and what your load test measured. The page loads
nothing from other origins. (The screenshot is from a development run, so its numbers differ from the tables
above.)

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

External tools: llama.cpp (conversion, quantization, CPU / GPU serving), vLLM (GPU serving), Unsloth (optional
faster training on a GPU). Licences are listed in [docs/dependency-licenses.md](docs/dependency-licenses.md).

## Choosing a configuration

| Question | Start with | Why |
|---|---|---|
| Prompt or fine-tune? | Fine-tune when the task is narrow, the output format is fixed and you have a few hundred examples | +0.06 ROUGE-L here from 600 examples, and outputs that stop by themselves; no gain outside the training distribution |
| Few-shot? | Test it, and read the outputs | This small model copied the example instead of using it |
| LoRA, QLoRA or full? | LoRA at rank 16; QLoRA when the base does not fit in GPU memory at full precision | Same score as full fine-tuning with 3.6% of the weights and a 20 MB adapter |
| How much data? | A few hundred examples, then a learning curve on held-out data | 69% of the ROUGE-L gain came from the first 200 bills |
| Which precision? | 4-bit (Q4_K_M), checked on your own task | No measurable loss here; 3-bit and 2-bit lose quality |
| How many slots? | More for interactive use, fewer for batch jobs; on a GPU let vLLM batch and load-test for the knee | On a CPU, slots trade time to first token against total latency |
| Self-host or API? | `sovai cost` with your measured throughput, your machine price and the hosted model you would need | The crossover here ranges from 12,045 requests a month to 6 million |

## How it works

Training, evaluation and serving all build the prompt with the same function, so a model is never served on a
format it was not tuned on. The training loop is shared by LoRA, QLoRA and full fine-tuning; only the way the
model is loaded differs. Serving engines are separate processes that speak the OpenAI API, and the gateway
adds keys, limits, metering and the locality check in front of them. Each step leaves a JSON record
(`run.json`, `manifest.json`, audit log) with configuration, hashes, counts and timings, never text.
[docs/architecture.md](docs/architecture.md) has the details and [docs/privacy.md](docs/privacy.md) says where
data goes.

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

Two parts of the study need an account or hardware that these results were produced without:

```bash
# a) The same bills through a hosted frontier model (sends the test bills to the provider)
pip install -e ".[frontier]" && ant auth login
python benchmarks/frontier_bench.py --model claude-haiku-5-5 --thinking off --tokenizer models/smollm2-135m-instruct --data data/billsum

# b) A 2 to 4B model with QLoRA and vLLM on a GPU
sovai train --model HuggingFaceTB/SmolLM2-1.7B-Instruct --method qlora --steps 1500 --batch-size 4 --n-train 8000 --out runs/smollm2-1.7b-qlora
```

## Project layout

```
src/sovereign_ai/     data, train, export, engines, gateway, egress, evaluate, metrics, loadgen, cost, cli, web UI
benchmarks/           scripts that produce results/*.json (training runs, quality, quantization, serving, KV cache, cost)
results/              aggregate result files behind every number and chart
docs/                 architecture, evaluation, case study, API, deployment, privacy, licences, figures
scripts/              chart and diagram generators
tests/                54 tests: no network, no model download, no API key
examples/             an example bill
Dockerfile, docker-compose.yml   gateway image; llama.cpp (CPU) and vLLM (GPU) profiles
```

## Limitations

- **The model is tiny.** SmolLM2-135M was chosen so that everything, training included, runs on a desktop CPU.
  Its summaries are short, miss most of a long bill and can contain invented facts. Do not read the absolute
  scores as what a 2 to 4B model would do.
- **Small evaluation.** 100 US test bills, 50 California bills, 60 for quantization, one training seed, bills
  cut to their first 768 tokens (a median bill is about 1,170 words). The intervals are wide and are reported
  everywhere.
- **Overlap metrics.** ROUGE rewards shared words, not correct statements. The check for numbers that are not
  in the bill is crude: it sees only digits, and it flags 16% of the human summaries too. There is no human
  rating.
- **Untuned settings.** Learning rates are common defaults. The decoding setting was chosen on 30 development
  bills, and on the test bills it makes no measurable difference to plain greedy decoding.
- **Timings come from one pass on a desktop computer,** not a controlled benchmark machine.
- **Not run:** QLoRA and the Unsloth backend (no GPU), vLLM (no GPU), the hosted-model comparison, the Docker
  images, tracing to Phoenix, and the PubMedQA task. The code paths exist and their command construction and
  error handling are unit-tested; the GPU cost scenario uses an assumed throughput and says so wherever it
  appears.
- **Machine prices are assumptions** in the cost results. Put in your own.
- **The gateway is deliberately small.** It has API keys, size and concurrency limits and an audit log. It has
  no per-key quotas and no TLS; put a reverse proxy in front for those.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Models and datasets have their own licences
([docs/dependency-licenses.md](docs/dependency-licenses.md)).
