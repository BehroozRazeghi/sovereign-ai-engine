# Evaluation

This page gives the protocol and every number behind the README, including the results that went against
expectations. All figures come from the JSON files in `results/`; the scripts that write them are in
`benchmarks/`.

![What is measured](figures/evaluation.png)

## Setup

| | |
|---|---|
| Model | SmolLM2-135M-Instruct (134.5M parameters, 30 layers, ChatML prompt format) |
| Hardware | Intel(R) Xeon(R) Processor @ 2.60GHz, 2 threads, 8 GB RAM, no GPU |
| Task | BillSum: summarize a US Congressional bill in one paragraph |
| Input | Instruction plus the first 768 tokens of the bill (823 prompt tokens on average) |
| Output | At most 256 new tokens, temperature 0, repetition penalty 1.1 (chosen on development bills, see below) |
| Training data | The first 1,600 bills of a fixed pseudo-random order of the training split; 24 more for the loss check |
| Test data | 100 US test bills and 50 California test bills in a fixed pseudo-random order; other subsets for the load tests |
| Serving for evaluation | llama.cpp server (commit `d5805a3`), 16-bit GGUF, one slot, two threads |
| Metrics | ROUGE-1 / 2 / L F1 without stemming (same tokenization as `rouge-score`); 95% percentile-bootstrap intervals over test bills; paired bootstrap for differences |
| Other statistics | Words per summary; share of repeated word trigrams; share of the summary's 4-grams copied from the bill; share of outputs cut off at the token limit |

Subsets are selected by a hash of each record, so "the first 100 test bills" is the same set on any machine
and from any copy of the data. The result files carry a fingerprint of the subset they used.

Two things about provenance, repeated from the README because they bear on every number: the base weights
were rebuilt from a 4-bit GGUF file (the build machine could not reach the Hugging Face Hub), and BillSum
came from a mirror whose record counts match the paper. A run with the official weights and data may
differ by a few thousandths to a few hundredths.

## Decoding, chosen before the test

Small models loop under plain greedy decoding. Five settings were tried with the final adapter on
30 bills from the training split that were not used for training. The rule was fixed in advance: best
ROUGE-L, and among settings within 0.01 of it the one with the fewest repeated trigrams.

| Setting | ROUGE-1 | ROUGE-L | Repeated trigrams | Cut off | Words |
|---|---|---|---|---|---|
| greedy | 0.286 | 0.235 | 17% | 17% | 63 |
| repeat penalty 1.1 | 0.319 | 0.253 | 4% | 0% | 50 |
| repeat penalty 1.2 | 0.302 | 0.217 | 2% | 3% | 64 |
| repeat penalty 1.3 | 0.282 | 0.194 | 7% | 10% | 74 |
| dry | 0.292 | 0.236 | 6% | 7% | 46 |

A repetition penalty of 1.1 won and is used for every system below. On the test bills this choice turned
out wrong for the final model: plain greedy decoding scores ROUGE-L 0.284 against
0.259 (chosen minus greedy -0.025, 95% interval -0.041 to -0.010; ROUGE-2 -0.019, 95% interval -0.035 to -0.005).
Greedy repeats more (12% of trigrams against 4%) and
is cut off more often (13% against 2%), but its longer summaries
(62 words against 53) recover more of the reference. The headline numbers
keep the setting chosen on development bills, because changing it after seeing the test set would be
tuning on the test set. The lesson is that 30 bills cannot separate decoding settings whose difference is
0.02, and that the best penalty depends on the checkpoint.

## 1. Fine-tuning against prompting

![Fine-tuning against prompting](figures/finetune_vs_prompt.png)

US test bills (n = 100):

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Words | Repeats | Copied | Cut off |
|---|---|---|---|---|---|---|---|
| Prompt only | 0.309 (0.291 to 0.326) | 0.106 (0.094 to 0.118) | 0.197 (0.186 to 0.208) | 142 | 29% | 21% | 69% |
| Prompt with one example | 0.282 (0.263 to 0.301) | 0.084 (0.074 to 0.094) | 0.177 (0.167 to 0.187) | 154 | 30% | 16% | 75% |
| LoRA rank 16, 200 bills | 0.343 (0.319 to 0.368) | 0.175 (0.157 to 0.194) | 0.251 (0.233 to 0.271) | 88 | 12% | 38% | 16% |
| LoRA rank 16, 400 bills | 0.396 (0.375 to 0.417) | 0.190 (0.172 to 0.207) | 0.273 (0.257 to 0.289) | 149 | 27% | 33% | 52% |
| LoRA rank 16, 600 bills | 0.329 (0.302 to 0.357) | 0.187 (0.164 to 0.209) | 0.259 (0.235 to 0.283) | 53 | 4% | 33% | 2% |

Reference summaries average 175 words. "Copied" is the share of the summary's 4-grams
that occur in the bill text.

Paired differences on the same bills:

| Comparison | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| LoRA (600) minus prompt only | +0.020, 95% interval -0.014 to +0.055 | +0.081, 95% interval +0.058 to +0.104 | +0.062, 95% interval +0.036 to +0.087 |
| LoRA (600) minus one example | +0.047, 95% interval +0.013 to +0.082 | +0.103, 95% interval +0.080 to +0.126 | +0.082, 95% interval +0.057 to +0.108 |
| One example minus prompt only | -0.027, 95% interval -0.048 to -0.004 | -0.022, 95% interval -0.036 to -0.009 | -0.020, 95% interval -0.033 to -0.007 |
| LoRA 600 minus LoRA 400 | -0.067, 95% interval -0.097 to -0.037 | -0.003, 95% interval -0.021 to +0.015 | -0.014, 95% interval -0.033 to +0.006 |

What the numbers say:

- Fine-tuning helps on ROUGE-2 and ROUGE-L, clearly. On ROUGE-1 the interval includes zero: the prompted
  model writes three times as many words and collects unigram overlap by volume.
- The one-shot prompt is worse than the plain prompt on all three metrics. The example bill and its summary
  take 681 extra prompt tokens, which a 135M model does not use well.
  It also costs time: the prompt is 1.8 times as long.
- The tuned model copies more from the bill (33% of its 4-grams against 21%).
  It learned the reference style, which opens with the bill's short title and restates its main provision.

### Learning curve

![Learning curve](figures/learning_curve.png)

Loss per summary token on 24 development bills, after this many training bills:

| Bills seen | 0 | 100 | 200 | 300 | 400 | 500 | 600 |
|---|---|---|---|---|---|---|---|
| Dev loss | 2.408 | 2.074 | 1.951 | 1.908 | 1.885 | 1.846 | 1.824 |

The loss falls throughout. ROUGE does not follow it past 400 bills: ROUGE-L goes 0.197,
0.251, 0.273, 0.259 and ROUGE-2 0.106, 0.175,
0.190, 0.187. The 400-bill checkpoint writes 149-word summaries with
27% repeated trigrams and is cut off 52% of the time; the 600-bill one
writes 53 words and almost never repeats. Under a fixed decoding setting, small changes in the
model move it between "stops early" and "keeps going", and ROUGE, a recall-heavy overlap score against a
175-word reference, prefers the second. The 600-bill model is the better-behaved one and
the lower-scoring one. This is one training seed; the order of these two checkpoints is not established.

### Out of distribution: California bills

| System (n = 50) | ROUGE-1 | ROUGE-2 | ROUGE-L | Words |
|---|---|---|---|---|
| Prompt only | 0.297 | 0.089 | 0.167 (0.149 to 0.184) | 145 |
| LoRA rank 16, 600 US bills | 0.209 | 0.087 | 0.142 (0.124 to 0.161) | 64 |

LoRA minus prompt only: ROUGE-1 -0.087, 95% interval -0.117 to -0.058; ROUGE-2
-0.003, 95% interval -0.019 to +0.015; ROUGE-L -0.025, 95% interval -0.040 to -0.008.

California summaries are written by a different office in a different style and average
332 words. The tuned model applies the Congressional style and length to them
and loses. The gain from fine-tuning was specific to the distribution it was trained on.

### The hosted comparison

Not run for these results: the build machine had no provider credentials. `benchmarks/frontier_bench.py`
runs the same bills and prompt through a hosted model and writes ROUGE, latency, token counts and cost per
request to `results/frontier_<model>.json`; the first chart picks the file up when it exists.

## 2. Training method

![Three ways to adapt a model](figures/methods.png)

| Method | Weights trained | Share of base | Artefact (MB) | Learning rate | Seconds per bill | Dev loss | ROUGE-1 | ROUGE-2 | ROUGE-L (95% interval) | Words | Repeats |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LoRA rank 4 | 1,221,120 | 0.91% | 4.9 | 0.0002 | 7.7 | 1.945 | 0.356 | 0.180 | 0.262 (0.242 to 0.285) | 98 | 15% |
| LoRA rank 16 | 4,884,480 | 3.63% | 19.6 | 0.0002 | 8.7 | 1.885 | 0.396 | 0.190 | 0.273 (0.257 to 0.289) | 149 | 27% |
| Full fine-tuning | 134,515,008 | 100.00% | 538.1 | 5e-05 | 6.5 | 1.799 | 0.406 | 0.194 | 0.280 (0.262 to 0.297) | 169 | 30% |

Paired differences on the same test bills (ROUGE-L): rank 4 minus rank 16 -0.010, 95% interval -0.026 to +0.005;
full minus rank 16 +0.007, 95% interval -0.007 to +0.022; full minus rank 4 +0.017, 95% interval +0.000 to +0.035.

"Seconds per bill" and "Dev loss" in the table are from the long runs (dev loss after 400 bills). The long
runs shared the machine with other work at times, so their timings are only indicative. Measured
separately on an idle machine, eight steps per method in a fresh process, one bill of about 1,000 tokens
per step:

| Method | Seconds per bill | Peak memory (MB) |
|---|---|---|
| LoRA rank 4 | 7.4 | 4,423 |
| LoRA rank 16 | 6.2 | 4,491 |
| Full fine-tuning | 5.8 | 4,631 |

Reading it:

- Quality follows the number of trained weights, on test ROUGE and on development loss, but even the
  largest gap, full fine-tuning over rank 4, has an interval whose lower end sits at zero. Rank 16 and full
  fine-tuning are not distinguishable on 100 bills.
- The summaries get longer in the same order (98, 149 and 169 words), and so do repetition and the share
  cut off at the token limit. Part of the ROUGE difference is length.
- LoRA does not save time here, and it saves 3 to 5% of peak memory. Repeated timings vary by about 15%,
  so the three methods are not distinguishable on speed. At this model size, activations dominate memory
  and the backward pass through frozen layers dominates time. What LoRA saves is the optimizer state and
  the size of the artefact (5 or 20 MB against 538 MB), and one base model can serve many adapters.
- The learning rates are common defaults, not tuned, and there is one seed. A tuned full fine-tune or a
  tuned adapter could move by more than the differences shown.

### Merged adapter against adapter applied at load time

| | |
|---|---|
| Summaries identical | 95% of 20 |
| ROUGE-L between the two outputs | 0.990 |
| ROUGE-L against the reference | merged 0.244, at load 0.245 |
| Files | merged model 271 MB; or base 271 MB + adapter 9.8 MB |

The two are the same model up to rounding in 16-bit arithmetic. Merging is simpler to deploy and can be
quantized as one file. Keeping the adapter apart lets one base serve several tasks.

## 3. Quantization

![Quantization](figures/quantization.png)

The 600-bill model, 60 US test bills per level, llama.cpp on two threads:

| Level | File (MB) | Bits per weight | ROUGE-1 | ROUGE-2 | ROUGE-L (95% interval) | ROUGE-L minus 16-bit (95% interval) | Overlap with 16-bit output | Identical to 16-bit | Generation (tokens/s) | Prompt (tokens/s) | Server memory (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F16 | 271 | 16.1 | 0.338 | 0.191 | 0.265 (0.235 to 0.296) | +0.000 (+0.000 to +0.000) | 1.00 | 100% | 29 | 301 | 632 |
| Q8_0 | 145 | 8.6 | 0.332 | 0.188 | 0.267 (0.234 to 0.300) | +0.002 (-0.012 to +0.017) | 0.72 | 23% | 33 | 259 | 512 |
| Q6_K | 138 | 8.2 | 0.336 | 0.192 | 0.270 (0.239 to 0.304) | +0.005 (-0.011 to +0.023) | 0.68 | 12% | 41 | 295 | 543 |
| Q5_K_M | 112 | 6.7 | 0.346 | 0.192 | 0.277 (0.244 to 0.311) | +0.012 (-0.009 to +0.032) | 0.46 | 0% | 52 | 234 | 480 |
| Q4_K_M | 105 | 6.3 | 0.305 | 0.169 | 0.246 (0.217 to 0.276) | -0.019 (-0.043 to +0.003) | 0.51 | 2% | 63 | 435 | 498 |
| Q3_K_M | 94 | 5.6 | 0.326 | 0.143 | 0.236 (0.209 to 0.265) | -0.029 (-0.049 to -0.010) | 0.39 | 0% | 62 | 498 | 504 |
| Q2_K | 88 | 5.2 | 0.301 | 0.116 | 0.205 (0.185 to 0.226) | -0.060 (-0.087 to -0.034) | 0.26 | 0% | 56 | 500 | 513 |

- Bits per weight is file size divided by parameter count. The K-quant formats keep the token embedding
  and a few other tensors at higher precision, and in a 135M model the embedding table (49,152 x 576) is
  21% of all weights, so the files shrink much less than the level names suggest.
- ROUGE-L is flat within noise down to Q5_K_M and falls from Q4_K_M on. The interval for Q4 against 16-bit
  touches zero; for Q3 and Q2 it does not.
- "Overlap with 16-bit output" is ROUGE-L between a level's summary and the 16-bit model's summary of the
  same bill. It drops much faster than quality does: under greedy decoding one changed token changes
  everything after it. Quantization changes individual answers long before it changes the average score.
- Generation speed roughly doubles from 16-bit to 4-bit. Server memory is dominated by the context buffers
  at this model size, so it barely moves.

## 4. Inference

### Request slots and continuous batching

![Serving under load](figures/serving.png)

Closed-loop load test, 16 requests per cell, up to 96 new tokens each, the
4-bit model, prompt cache off, every request a different bill:

| Slots | Clients | Requests/s | Output tokens/s | TTFT P50 (s) | TTFT P95 (s) | Latency P50 (s) | Latency P95 (s) |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.24 | 14.8 | 2.8 | 3.5 | 4.2 | 5.0 |
| 1 | 2 | 0.21 | 13.3 | 7.5 | 9.3 | 8.7 | 11.2 |
| 1 | 4 | 0.22 | 13.8 | 17.0 | 18.5 | 18.2 | 20.0 |
| 1 | 8 | 0.23 | 14.4 | 31.2 | 34.1 | 32.5 | 35.7 |
| 2 | 1 | 0.24 | 14.7 | 2.9 | 3.4 | 4.2 | 5.1 |
| 2 | 2 | 0.27 | 17.1 | 2.7 | 5.3 | 7.8 | 10.6 |
| 2 | 4 | 0.28 | 17.4 | 9.7 | 13.0 | 13.8 | 18.6 |
| 2 | 8 | 0.30 | 18.2 | 20.8 | 24.0 | 24.4 | 28.3 |
| 4 | 1 | 0.25 | 15.4 | 2.8 | 3.4 | 4.1 | 5.0 |
| 4 | 2 | 0.26 | 16.1 | 2.6 | 6.9 | 7.0 | 11.9 |
| 4 | 4 | 0.27 | 16.6 | 3.2 | 11.8 | 14.9 | 20.8 |
| 4 | 8 | 0.24 | 15.6 | 19.1 | 28.2 | 30.1 | 40.4 |

With 16 requests per cell the P95 is the second-slowest request; treat single cells as rough.
The pattern across cells is consistent: throughput is set by the two cores, and slots trade queueing time
before the first token against slower generation once started.

### KV cache

![KV cache](figures/kv_cache.png)

| New tokens | With KV cache (s) | Without (s) | Ratio |
|---|---|---|---|
| 16 | 2.3 | 28.9 | 12x |
| 32 | 3.9 | 59.7 | 15x |
| 64 | 5.1 | 107.7 | 21x |

PyTorch, the merged model, an 823-token prompt, mean of two bills. Without the cache each step is a full
forward pass over the prompt and everything generated so far.

Across requests (llama.cpp, prompts that share instructions and one worked example): median time to first
token 3.61 s with the prompt cache off and 1.67 s with it on, when
743 of 1120 prompt tokens are reused.

One operational finding from running these benchmarks: llama.cpp's store of earlier prompts defaults to
8 GB. On the 8 GB build machine it grew until the operating system was evicting the model's own pages, and
requests that had taken 10 seconds took 80. `sovai serve` sets the limit to 1 GB (`--cache-ram`).

## 5. Cost and volume crossover

![Cost crossover](figures/cost_crossover.png)

Workload: 823 prompt and 72 generated tokens per request (the tuned
model on the US test bills). Hosted list prices per million tokens (input / output), checked on
2026-12-24: Haiku 5.5 $0.10 / $0.50, Sonnet 5.6 $2 / $10, Opus 5.6 $4 / $20; batch
processing is half of that.

| | CPU machine (measured throughput) | Rented GPU (assumed throughput) |
|---|---|---|
| Model | SmolLM2-135M, 4-bit | 2 to 4B model on vLLM |
| Requests per second | 0.25 | 8 |
| Price per hour | $0.08 (assumed) | $1.00 (assumed, in the range quoted for an L40S) |
| Cost per month | $58 | $730 |
| Requests a month at 50% utilisation | 334,262 | 10,512,000 |
| Cost per request when full | $0.00017 | $0.00007 |

Requests a month above which self-hosting costs less:

| Hosted model | Cost per request | CPU machine | Rented GPU |
|---|---|---|---|
| claude-haiku-5-5 | $0.00012 | never | 6,183,611 |
| claude-haiku-5-5 (batch) | $0.00006 | never | never |
| claude-sonnet-5-6 | $0.00236 | 24,734 | 309,181 |
| claude-sonnet-5-6 (batch) | $0.00118 | 49,469 | 618,361 |
| claude-opus-5-6 | $0.00472 | 12,367 | 154,590 |
| claude-opus-5-6 (batch) | $0.00236 | 24,734 | 309,181 |

![Crossover by hosted model](figures/crossover_by_model.png)

How the crossover against Sonnet 5.6 moves with utilisation (rented GPU):

| Utilisation | 10% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Crossover (requests a month) | 309,181 | 309,181 | 309,181 | 309,181 | 309,181 |
| Crossover against Haiku 5.5 | never | never | 6,183,611 | 6,183,611 | 6,183,611 |

Reading these tables:

- While one machine is enough, the crossover is its monthly cost divided by the API's cost per request.
  Utilisation does not move it; utilisation decides whether the machine can carry the crossover volume at
  all. Against Haiku 5.5 the rented GPU has to be busy at least
  29% of the month for a crossover to exist.
- The throughput of the GPU column is an assumption. Halving it halves the capacity; it only changes the
  crossover when the machine cannot reach it.
- Not in the model: engineering time to run the service, storage, a second machine for redundancy, and on
  the other side negotiated API discounts. `SelfHosted.fixed_monthly` takes a monthly overhead; at $2,000 a
  month the GPU's crossover against Sonnet 5.6 moves from 309,181 to
  1,156,251 requests a month.
- The quality side of the comparison is missing until the hosted run is done. A cost crossover between a
  135M model and a frontier model compares two different products.

## What was measured here and what was not

| Measured on the build machine | Supported by the code, not run here |
|---|---|
| Prompting against LoRA, learning curve, California bills | The same with official weights and data |
| LoRA ranks and full fine-tuning | QLoRA (4-bit base), Unsloth backend, models of 2 to 4B parameters |
| Seven quantization levels | Quantization of a larger model, GPU formats (AWQ, GPTQ) |
| llama.cpp slots, KV cache, prompt cache on a CPU | vLLM continuous batching on a GPU |
| Cost model with measured CPU throughput | GPU throughput, the hosted-model quality and latency |
| Gateway, limits, audit log, sovereign-mode check (unit tests and a live run) | Docker images, OTLP tracing to Phoenix |
| BillSum | PubMedQA |
