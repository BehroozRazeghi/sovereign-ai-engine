# Evaluation

This page gives the protocol and every number behind the README, including the results that went against
expectations. All figures come from the JSON files in `results/`; the scripts that write them are in
`benchmarks/`.

![What is measured](figures/evaluation.png)

## Setup

| | |
|---|---|
| Model | SmolLM2-135M-Instruct (134.5M parameters, 30 layers, ChatML prompt format) |
| Hardware | Intel(R) Core(TM) i7-7700K CPU @ 4.20GHz, 4 cores / 8 threads, no GPU; training on 4 threads, inference on 8 |
| Task | BillSum: summarize a US Congressional bill in one paragraph |
| Input | Instruction plus the first 768 tokens of the bill (823 prompt tokens on average) |
| Output | At most 256 new tokens, temperature 0, llama.cpp's DRY sampler against repetition (chosen on development bills, see below) |
| Training data | The first 1,600 bills of a fixed pseudo-random order of the training split; 24 more for the loss check |
| Test data | 100 US test bills and 50 California test bills in a fixed pseudo-random order; other subsets for the load tests |
| Serving for evaluation | llama.cpp server (commit `d5805a3`), 16-bit GGUF, one slot |
| Metrics | ROUGE-1 / 2 / L F1 without stemming (same tokenization as `rouge-score`); 95% percentile-bootstrap intervals over test bills; paired bootstrap for differences |
| Other statistics | Words per summary; share of repeated word trigrams; share of the summary's 4-grams copied from the bill; share of outputs cut off at the token limit; share of summaries that state a number (in digits) that does not occur in the bill |

Subsets are selected by a hash of each record, so "the first 100 test bills" is the same set on any machine
and from any copy of the data. The result files carry a fingerprint of the subset they used.

The weights are the publisher's (`HuggingFaceTB/SmolLM2-135M-Instruct`) and the data is the official dataset
(`FiscalNote/billsum`), both downloaded with `benchmarks/get_assets.py`. Version 1.0.0 of this page used a
recovered checkpoint and a data mirror; `UPDATE_REPORT.md` lists what changed.

## Decoding, chosen before the test

Small models loop under plain greedy decoding. Five settings were tried with the final adapter on 30 bills
from the training split that were not used for training. The rule was fixed in advance: best ROUGE-L, and
among settings within 0.01 of it the one with the fewest repeated trigrams.

| Setting | ROUGE-1 | ROUGE-L | Repeated trigrams | Cut off | Words |
|---|---|---|---|---|---|
| greedy | 0.317 | 0.258 | 18% | 20% | 69 |
| repeat penalty 1.1 | 0.327 | 0.253 | 2% | 0% | 50 |
| repeat penalty 1.2 | 0.319 | 0.215 | 3% | 3% | 69 |
| repeat penalty 1.3 | 0.286 | 0.201 | 7% | 13% | 77 |
| DRY sampler (multiplier 0.8, base 1.75, allowed length 2) | 0.330 | 0.267 | 11% | 20% | 72 |

The DRY sampler, which penalizes repeating an earlier sequence of tokens, won and is used for every system
below. On the test bills it makes no measurable difference for the final model: chosen minus greedy is -0.001,
95% interval -0.003 to +0.002 on ROUGE-L, and repeated trigrams are 8% against 11%. The well-trained adapter
hardly loops, so there is little to fix. Strong repetition penalties (1.2 and above) hurt on the development
bills. With 30 bills, differences of 0.01 to 0.02 between settings are noise.

## 1. Fine-tuning against prompting

![Fine-tuning against prompting](figures/finetune_vs_prompt.png)

US test bills (n = 100):

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Words | Repeats | Copied | Cut off | Numbers not in the bill |
|---|---|---|---|---|---|---|---|---|
| Prompt only | 0.343 (0.320 to 0.366) | 0.149 (0.132 to 0.167) | 0.221 (0.207 to 0.237) | 145 | 17% | 54% | 70% | 20% |
| Prompt with one example | 0.283 (0.265 to 0.300) | 0.067 (0.058 to 0.077) | 0.174 (0.165 to 0.182) | 171 | 9% | 10% | 46% | 43% |
| LoRA rank 16, 200 bills | 0.332 (0.306 to 0.360) | 0.185 (0.162 to 0.208) | 0.264 (0.243 to 0.287) | 89 | 18% | 44% | 22% | 8% |
| LoRA rank 16, 400 bills | 0.382 (0.355 to 0.407) | 0.193 (0.172 to 0.214) | 0.286 (0.267 to 0.305) | 182 | 43% | 41% | 90% | 15% |
| LoRA rank 16, 600 bills | 0.343 (0.311 to 0.376) | 0.214 (0.187 to 0.245) | 0.284 (0.254 to 0.315) | 59 | 8% | 46% | 11% | 4% |

Reference summaries average 175 words. "Copied" is the share of the summary's 4-grams that occur in the bill
text. The last column has a baseline of 16% for the human summaries, which write "5 percent" where the bill
says "five percent", so only large differences mean something.

Paired differences on the same bills:

| Comparison | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| LoRA (600) minus prompt only | -0.000, 95% interval -0.040 to +0.042 | +0.066, 95% interval +0.034 to +0.097 | +0.062, 95% interval +0.031 to +0.095 |
| LoRA (600) minus one example | +0.060, 95% interval +0.020 to +0.102 | +0.147, 95% interval +0.120 to +0.177 | +0.110, 95% interval +0.077 to +0.144 |
| One example minus prompt only | -0.060, 95% interval -0.082 to -0.039 | -0.081, 95% interval -0.098 to -0.066 | -0.048, 95% interval -0.063 to -0.033 |
| LoRA 600 minus LoRA 400 | -0.039, 95% interval -0.079 to +0.005 | +0.021, 95% interval -0.006 to +0.051 | -0.003, 95% interval -0.033 to +0.031 |

What the numbers say:

- Fine-tuning helps on ROUGE-2 and ROUGE-L, clearly. On ROUGE-1 there is no difference: the prompted model
  writes more than twice as many words and collects unigram overlap by volume.
- The one-example prompt fails in a specific way. In 79% of the outputs, most of the text is the example's own
  summary (ROUGE-L above 0.5 against it), whatever the bill is about. That also explains its 43% rate of
  numbers that are not in the bill and its low copy rate from the bill (10%). The copying depends on the
  setup: in version 1.0.0, with recovered weights and a repetition penalty of 1.1, only 4% of the outputs
  copied the example, and the prompt still scored worse than no example. Weights and decoding both changed
  since, so the cause is not isolated. A score of 0.174 on formulaic text can hide a model that ignored its
  input.
- The tuned model rarely states a number that is not in the bill (4%, against 20% for the prompted model).
  Part of the reason is that it writes less.
- It learned the reference style, which opens with the bill's short title and restates its main provision.

### Learning curve

![Learning curve](figures/learning_curve.png)

Loss per summary token on 24 development bills, after this many training bills:

| Bills seen | 0 | 100 | 200 | 300 | 400 | 500 | 600 |
|---|---|---|---|---|---|---|---|
| Dev loss | 2.260 | 1.976 | 1.882 | 1.846 | 1.834 | 1.795 | 1.776 |

The loss falls throughout. 69% of the final ROUGE-L gain is there after 200 bills, and ROUGE-L stops moving
after 400: 0.221, 0.264, 0.286, 0.284. ROUGE-2 goes 0.149, 0.185, 0.193, 0.214.

The last two checkpoints score the same and behave very differently. The 400-bill one writes 182-word
summaries with 43% repeated trigrams and is cut off 90% of the time. The 600-bill one writes 59 words, repeats
8% and is cut off 11% of the time. ROUGE rewards length up to the 175-word reference, so rambling and stopping
come out even. The 600-bill model is the one to deploy, and only the statistics next to ROUGE say so. This is
one training seed.

### Out of distribution: California bills

| System (n = 50) | ROUGE-1 | ROUGE-2 | ROUGE-L | Words |
|---|---|---|---|---|
| Prompt only | 0.305 | 0.117 | 0.184 (0.161 to 0.206) | 157 |
| LoRA rank 16, 600 US bills | 0.220 | 0.104 | 0.160 (0.135 to 0.186) | 68 |

LoRA minus prompt only: ROUGE-1 -0.086, 95% interval -0.134 to -0.035; ROUGE-2 -0.013, 95% interval -0.041 to
+0.017; ROUGE-L -0.024, 95% interval -0.053 to +0.007.

California summaries are written by a different office in a different style and average 332 words. On ROUGE-L
and ROUGE-2 the interval includes zero, so the tuned model is not measurably worse there; on ROUGE-1 it is. In
either case the gain seen on Congressional bills is gone. The tuned model applies the Congressional style and
length to documents that call for something else.

### The hosted comparison

Not run for these results. `benchmarks/frontier_bench.py` runs the same bills and prompt through a hosted
model and writes ROUGE, latency, token counts (thinking included) and cost per request to
`results/frontier_<model>.json`; the first chart picks the file up when it exists.

## 2. Training method

![Three ways to adapt a model](figures/methods.png)

| Method | Weights trained | Share of base | Artefact (MB) | Learning rate | Seconds per bill | Dev loss | ROUGE-1 | ROUGE-2 | ROUGE-L (95% interval) | Words | Repeats |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LoRA rank 4 | 1,221,120 | 0.91% | 4.9 | 0.0002 | 3.9 | 1.887 | 0.341 | 0.179 | 0.262 (0.242 to 0.282) | 127 | 28% |
| LoRA rank 16 | 4,884,480 | 3.63% | 19.6 | 0.0002 | 4.1 | 1.834 | 0.382 | 0.193 | 0.286 (0.267 to 0.305) | 182 | 43% |
| Full fine-tuning | 134,515,008 | 100.00% | 538.1 | 5e-05 | 3.2 | 1.756 | 0.385 | 0.199 | 0.285 (0.267 to 0.302) | 193 | 42% |

Paired differences on the same test bills (ROUGE-L): rank 4 minus rank 16 -0.025, 95% interval -0.042 to
-0.006; full minus rank 16 -0.002, 95% interval -0.017 to +0.012; full minus rank 4 +0.023, 95% interval
+0.001 to +0.045.

"Seconds per bill" and "Dev loss" in the table are from the long runs (dev loss after 400 bills). Speed and
memory were also measured separately, eight steps per method in a fresh process, one bill of about 1,000
tokens per step:

| Method | Seconds per bill | Peak memory (MB) |
|---|---|---|
| LoRA rank 4 | 4.0 | 4,797 |
| LoRA rank 16 | 3.9 | 4,978 |
| Full fine-tuning | 3.5 | 4,365 |

Reading it:

- Rank 16 matches full fine-tuning on every ROUGE variant. Rank 4 is behind both on ROUGE-L, with intervals
  that exclude zero.
- Full fine-tuning has the lowest development loss (1.756 against 1.834 for rank 16), but that does not show
  up in the summaries.
- After 400 bills, rank 16 and full fine-tuning rarely stop by themselves: they are cut off at the token limit
  on 90% and 98% of the bills. The comparison is fair, since all three saw the same bills, but it compares
  models that are not yet well behaved. The 600-bill adapter in the previous section is.
- LoRA does not save time or memory here. This is one measurement per method, so differences of 10% to 15%
  mean little; the point is that the expected large saving is absent. Activations dominate memory at this
  model size, and the backward pass through frozen layers dominates time. What LoRA saves is the optimizer
  state and the size of the artefact (5 or 20 MB against 538 MB), and one base model can serve many adapters.
- The learning rates are common defaults, not tuned, and there is one seed.

### Merged adapter against adapter applied at load time

| | |
|---|---|
| Summaries identical | 100% of 20 |
| ROUGE-L between the two outputs | 1.000 |
| ROUGE-L against the reference | merged 0.267, at load 0.267 |
| Files | merged model 271 MB; or base 271 MB + adapter 9.8 MB |

The two give the same output. Merging is simpler to deploy and can be quantized as one file. Keeping the
adapter apart lets one base serve several tasks.

## 3. Quantization

![Quantization](figures/quantization.png)

The 600-bill model, 60 US test bills per level, llama.cpp on 8 threads:

| Level | File (MB) | Bits per weight | ROUGE-1 | ROUGE-2 | ROUGE-L (95% interval) | ROUGE-L minus 16-bit (95% interval) | Overlap with 16-bit output | Identical to 16-bit | Generation (tokens/s) | Prompt (tokens/s) | Server memory (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F16 | 271 | 16.1 | 0.349 | 0.218 | 0.290 (0.252 to 0.331) | +0.000 (+0.000 to +0.000) | 1.00 | 100% | 76 | 927 | 641 |
| Q8_0 | 145 | 8.6 | 0.362 | 0.226 | 0.302 (0.263 to 0.341) | +0.012 (-0.001 to +0.027) | 0.85 | 43% | 111 | 1124 | 539 |
| Q6_K | 138 | 8.2 | 0.344 | 0.211 | 0.285 (0.249 to 0.324) | -0.005 (-0.020 to +0.010) | 0.80 | 37% | 114 | 1141 | 516 |
| Q5_K_M | 112 | 6.7 | 0.324 | 0.199 | 0.271 (0.235 to 0.309) | -0.019 (-0.039 to +0.000) | 0.66 | 15% | 127 | 645 | 503 |
| Q4_K_M | 105 | 6.3 | 0.334 | 0.210 | 0.281 (0.242 to 0.325) | -0.008 (-0.028 to +0.011) | 0.69 | 12% | 130 | 962 | 485 |
| Q3_K_M | 94 | 5.6 | 0.310 | 0.184 | 0.261 (0.228 to 0.296) | -0.029 (-0.051 to -0.010) | 0.54 | 2% | 137 | 1287 | 536 |
| Q2_K | 88 | 5.2 | 0.300 | 0.136 | 0.231 (0.209 to 0.253) | -0.058 (-0.100 to -0.021) | 0.29 | 0% | 140 | 1351 | 554 |

- Bits per weight is file size divided by parameter count. The K-quant formats keep the token embedding and a
  few other tensors at higher precision, and in a 135M model the embedding table (49,152 x 576) is 21% of all
  weights, so the files shrink much less than the level names suggest.
- ROUGE-L stays within noise of 16-bit down to Q4_K_M. For Q3_K_M and Q2_K the interval excludes zero. The
  order of the levels above that is noise: 5-bit scores a little below 4-bit, 8-bit a little above 16-bit.
- "Overlap with 16-bit output" is ROUGE-L between a level's summary and the 16-bit model's summary of the same
  bill. It drops much faster than quality does: with deterministic decoding, one changed token changes
  everything after it. Quantization changes individual answers long before it changes the average score.
- Generation is 1.7 times faster at 4-bit than at 16-bit. The prompt speeds vary without a clear order (5-bit
  is out of line with its neighbours), which is what one pass on a desktop computer looks like; do not read
  much into them. Server memory is dominated by the context buffers at this model size.

## 4. Inference

### Request slots and continuous batching

![Serving under load](figures/serving.png)

Closed-loop load test, 16 requests per cell, up to 96 new tokens each, the 4-bit model, prompt cache off,
every request a different bill:

| Slots | Clients | Requests/s | Output tokens/s | TTFT P50 (s) | TTFT P95 (s) | Latency P50 (s) | Latency P95 (s) |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.72 | 42.1 | 0.9 | 1.0 | 1.4 | 1.7 |
| 1 | 2 | 0.73 | 42.7 | 2.2 | 2.7 | 2.7 | 3.2 |
| 1 | 4 | 0.74 | 43.0 | 4.8 | 5.3 | 5.4 | 5.7 |
| 1 | 8 | 0.71 | 41.3 | 10.5 | 11.2 | 11.1 | 11.5 |
| 2 | 1 | 0.74 | 43.2 | 0.9 | 1.0 | 1.3 | 1.6 |
| 2 | 2 | 0.82 | 44.3 | 0.9 | 2.2 | 2.3 | 3.6 |
| 2 | 4 | 0.80 | 45.3 | 3.5 | 3.8 | 4.8 | 6.4 |
| 2 | 8 | 0.81 | 48.6 | 8.0 | 8.6 | 8.6 | 10.8 |
| 4 | 1 | 0.74 | 43.0 | 0.9 | 1.0 | 1.3 | 1.7 |
| 4 | 2 | 0.77 | 39.7 | 0.9 | 1.8 | 2.4 | 4.5 |
| 4 | 4 | 0.88 | 46.0 | 0.9 | 3.6 | 3.7 | 8.7 |
| 4 | 8 | 0.88 | 48.3 | 5.3 | 7.8 | 7.8 | 12.7 |

With 16 requests per cell the P95 is close to the slowest request; treat single cells as rough. The pattern
across cells is consistent. Throughput is set by the CPU and rises by at most 24% from the worst cell to the
best. Slots trade queueing before the first token against slower generation once started: at eight clients,
four slots have the lowest time to first token and the highest P95 total latency.

### KV cache

![KV cache](figures/kv_cache.png)

| New tokens | With KV cache (s) | Without (s) | Ratio |
|---|---|---|---|
| 16 | 1.2 | 10.6 | 9x |
| 32 | 1.8 | 21.5 | 12x |
| 64 | 2.8 | 43.4 | 15x |

PyTorch, the merged model, an 823-token prompt, mean of two bills. Without the cache each step is a full
forward pass over the prompt and everything generated so far.

Across requests (llama.cpp, prompts that share instructions and one worked example): median time to first
token 1.29 s with the prompt cache off and 0.47 s with it on, when 743 of 1120 prompt tokens are reused.

One operational finding: llama.cpp's store of earlier prompts defaults to 8 GB. On a machine with 8 GB of
memory it grew until the operating system was evicting the model's own pages, and requests that had taken 10
seconds took 80. `sovai serve` sets the limit to 1 GB (`--cache-ram`).

## 5. Cost and volume crossover

![Cost crossover](figures/cost_crossover.png)

Workload: 823 prompt and 78 generated tokens per request (the tuned model on the US test bills). Hosted list
prices per million tokens (input / output), checked on 2026-12-24: Haiku 5.5 $0.10 / $0.50, Sonnet 5.6 $2 /
$10, Opus 5.6 $4 / $20; batch processing is half of that.

| | CPU machine (measured throughput) | Rented GPU (assumed throughput) |
|---|---|---|
| Model | SmolLM2-135M, 4-bit | 2 to 4B model on vLLM |
| Requests per second | 0.62 | 8 |
| Price per hour | $0.08 (assumed) | $1.00 (assumed, in the range quoted for an L40S) |
| Cost per month | $58 | $730 |
| Requests a month at 50% utilisation | 816,068 | 10,512,000 |
| Cost per request when full | $0.00007 | $0.00007 |

Requests a month above which self-hosting costs less:

| Hosted model | Cost per request | CPU machine | Rented GPU |
|---|---|---|---|
| claude-haiku-5-5 | $0.00012 | 481,793 | 6,022,407 |
| claude-haiku-5-5 (batch) | $0.00006 | never | never |
| claude-sonnet-5-6 | $0.00242 | 24,090 | 301,120 |
| claude-sonnet-5-6 (batch) | $0.00121 | 48,179 | 602,241 |
| claude-opus-5-6 | $0.00485 | 12,045 | 150,560 |
| claude-opus-5-6 (batch) | $0.00242 | 24,090 | 301,120 |

![Crossover by hosted model](figures/crossover_by_model.png)

How the crossover against Sonnet 5.6 moves with utilisation (rented GPU):

| Utilisation | 10% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Crossover (requests a month) | 301,120 | 301,120 | 301,120 | 301,120 | 301,120 |
| Crossover against Haiku 5.5 | never | never | 6,022,407 | 6,022,407 | 6,022,407 |

Reading these tables:

- While one machine is enough, the crossover is its monthly cost divided by the API's cost per request.
  Utilisation does not move it; utilisation decides whether the machine can carry the crossover volume at all.
  Against Haiku 5.5 the rented GPU has to be busy at least 29% of the month for a crossover to exist.
- The CPU machine's price is an assumption too, and the comparison with Haiku 5.5 hangs on it. At 50%
  utilisation the machine breaks even with Haiku 5.5 at $0.136 per hour, with Sonnet 5.6 at $2.71 and with
  Opus 5.6 at $5.42. An owned desktop is below the first figure; a rented cloud machine with 8 threads often
  is not.
- The throughput of the GPU column is an assumption. Halving it halves the capacity; it only changes the
  crossover when the machine cannot reach it.
- Not in the model: engineering time to run the service, storage, a second machine for redundancy, and on the
  other side negotiated API discounts. `SelfHosted.fixed_monthly` takes a monthly overhead; at $2,000 a month
  the GPU's crossover against Sonnet 5.6 moves from 301,120 to 1,126,108 requests a month.
- The quality side of the comparison is missing until the hosted run is done. A cost crossover between a 135M
  model and a frontier model compares two different products.

## What was measured here and what was not

| Measured | Supported by the code, not run here |
|---|---|
| Prompting against LoRA, learning curve, California bills; LoRA ranks and full fine-tuning | QLoRA (4-bit base), Unsloth backend, models of 2 to 4B parameters |
| Seven quantization levels | Quantization of a larger model, GPU formats (AWQ, GPTQ) |
| llama.cpp slots, KV cache, prompt cache on a CPU | vLLM continuous batching on a GPU |
| Cost model with measured CPU throughput | GPU throughput, the hosted-model quality and latency |
| Gateway, limits, audit log, sovereign-mode check (unit tests and a live run) | Docker images, OTLP tracing to Phoenix |
| BillSum | PubMedQA |
