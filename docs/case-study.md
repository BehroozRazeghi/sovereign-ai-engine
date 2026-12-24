# Case study: four decisions when you bring a model in-house

A company has documents it will not send to an outside vendor and a narrow task to run on them. This
project works through the four decisions that follow, with measurements for each. The stand-in task is
summarizing legislation (BillSum); the stand-in model is deliberately small, SmolLM2-135M, so that the
whole study runs on a two-core CPU. Read the directions and the method, not the absolute scores.

Each section has the decision, what was measured, what the measurement does not show, and the short
version for a conversation.

## 1. Why fine-tune?

**The decision.** A small open-weight model can be used as it is, with a prompt, or adapted to the task
with a few hundred examples. Adapting costs training time and an evaluation set, and it ties the model to
one task.

**What was measured.** The same model, the same 100 test bills, the same prompt and
decoding, three ways:

| | ROUGE-2 | ROUGE-L | Words | Cut off at the limit |
|---|---|---|---|---|
| Prompt only | 0.106 | 0.197 | 142 | 69% |
| Prompt with one worked example | 0.084 | 0.177 | 154 | 75% |
| Fine-tuned on 600 bills (LoRA) | 0.187 | 0.259 | 53 | 2% |

Fine-tuning adds 0.062 ROUGE-L (95% interval +0.036
to +0.087) and nearly doubles ROUGE-2. Just as visible is the change
in behaviour. The prompted model does not know when a summary is finished; it runs to the token limit on
69% of the bills. The tuned model opens with the bill's short title, states the main provision
and stops after 53 words. Shorter output is also less compute per request.

Few-shot prompting, the usual alternative, went the wrong way: one worked example in the prompt lowered
every metric. A 135M model has little capacity to use a long context, and the example doubles the prompt.
With a larger model this result would likely differ, which is a reason to measure it and not assume it.

Most of the gain arrived with the first 200 training bills (0.251). That took
29 minutes on two CPU cores.

**What it does not show.**

- It did not transfer. On California bills the tuned model is worse than the prompted one
  (ROUGE-L 0.142 against 0.167). The adapter learned how the
  Congressional Research Service writes summaries, not how to summarize. If your inputs drift, a tuned
  model degrades where a prompted one would not, and you need monitoring to notice.
- ROUGE went down between 400 and 600 training bills while the development loss kept falling. The 400-bill
  checkpoint writes long, repetitive summaries that collect overlap; the 600-bill one writes short clean
  ones. Which is "better" depends on what you want, and the metric does not decide it.
- The summaries contain invented numbers. Nothing here measures that.

**Short version.** Fine-tune when the task is narrow and stable and the format matters: a few hundred
examples bought a clear gain on in-distribution data and a model that knows when to stop. It bought
nothing outside that distribution, so the evaluation set has to look like production, and a second set
that does not is worth keeping.

## 2. Training method

**The decision.** Full fine-tuning updates every weight. LoRA freezes the base and trains small low-rank
matrices next to chosen layers. QLoRA does the same with the frozen base held in 4-bit, so a larger model
fits into the same GPU.

![Three ways to adapt a model](figures/methods.png)

**What was measured.** Three runs on the same 400 bills in the same order:

| | Weights trained | You ship | ROUGE-L | Dev loss | Time per bill | Peak memory |
|---|---|---|---|---|---|---|
| LoRA rank 4 | 1.2M (0.9%) | 5 MB | 0.262 | 1.945 | 7.4 s | 4.3 GB |
| LoRA rank 16 | 4.9M (3.6%) | 20 MB | 0.273 | 1.885 | 6.2 s | 4.4 GB |
| Full fine-tuning | 134.5M (100.0%) | 538 MB | 0.280 | 1.799 | 5.8 s | 4.5 GB |

Quality follows the number of trained weights, but narrowly: full fine-tuning is ahead of rank 16 by
0.007 ROUGE-L with an interval that spans zero. Rank 16 gets there with 3.6% of the weights and an
artefact one twenty-seventh the size.

The surprise is on the cost side. LoRA is usually described as cheaper to train. Here it is not faster,
and it uses nearly the same memory, because with a 135M model and 1,000-token inputs the cost is in the
activations and the backward pass through the frozen layers, which LoRA still pays. Its savings (no
gradients or optimizer state for the base, a small artefact, many adapters on one base) grow with model
size. At 135M they are a convenience; at 3B they decide whether the job fits on the GPU at all.

**What it does not show.** QLoRA was not run: it needs a CUDA GPU. Its trade is known in outline (the 4-bit
base saves memory during training, the forward pass is slower, quality is usually close to LoRA) but the
numbers for your model have to come from your GPU. One seed and untuned learning rates mean small
differences between methods here are not evidence.

**Short version.** LoRA is the default: it trains 3.6% of the weights, the
artefact is 20 MB instead of a full copy of the model, and one base model can carry many
adapters. QLoRA is for when the base does not fit in memory at full precision. Full fine-tuning is the reference
you compare against once, not the way you operate.

## 3. Quantization trade-off

**The decision.** Weights can be stored at 16, 8, 6, 5, 4, 3 or 2 bits. Fewer bits mean a smaller file,
less memory and, on a CPU, more tokens per second. At some point quality goes.

**What was measured.** The tuned model at seven precisions on 60 test bills:

| | 16-bit | 8-bit | 5-bit | 4-bit | 2-bit |
|---|---|---|---|---|---|
| File (MB) | 271 | 145 | 112 | 105 | 88 |
| ROUGE-L | 0.265 | 0.267 | 0.277 | 0.246 | 0.205 |
| Summaries identical to 16-bit | 100% | 23% | 0% | 2% | 0% |
| Tokens per second | 29 | 33 | 52 | 63 | 56 |

The score holds to 5-bit and falls from 4-bit down. Speed roughly doubles on the way.

Two findings were less expected. First, the average hides churn: at 8-bit, which is usually called
lossless, three quarters of the summaries differ from the 16-bit ones in some word. The averages agree
because the changes go in both directions. For a task where single answers matter
(a yes or no, an extracted amount) the right check is agreement on your own cases, not a benchmark mean.
Second, the 4-bit default that works for 7B models costs this model about 0.02 ROUGE-L (with an interval
that touches zero; at 3-bit and below the loss is clear). Small models have less redundancy to give up.

**What it does not show.** These are llama.cpp K-quant formats on a CPU. GPU serving uses other schemes
(AWQ, GPTQ, bitsandbytes) with their own behaviour. And one small model says little about where the knee
is for a 3B model, other than that it has to be measured.

**Short version.** Quantize to the lowest precision that passes your own evaluation, and measure it on the
task: here that is 5-bit, not the customary 4-bit. Check agreement on individual outputs, not only the
average.

## 4. Volume crossover

**The decision.** A hosted API costs per token. A machine costs per hour whether it is busy or not.
Somewhere there is a monthly volume above which the machine is cheaper.

**What was measured.** Tokens per request (823 in, 72 out) from the
evaluation and requests per second from the load test, combined with list prices:

| Compared with | Cost per request | CPU machine, measured (0.25 req/s, $0.08/h assumed) | Rented GPU (8 req/s and $1.00/h assumed) |
|---|---|---|---|
| Claude Haiku 5.5 | $0.00012 | never | 6,183,611 a month |
| Claude Sonnet 5.6 | $0.00236 | 24,734 a month | 309,181 a month |
| Claude Opus 5.6 | $0.00472 | 12,367 a month | 154,590 a month |

![Cost crossover](figures/cost_crossover.png)

The spread is the finding. Against a frontier-tier price the machine pays for itself at a few hundred
requests a day (the CPU machine) to about ten thousand (the GPU). Against the cheapest hosted tier it takes millions of requests a month on a
GPU, and the CPU machine never gets there: a full machine costs $0.00017 per
request and the API $0.00012. Hosted prices for small models have fallen far enough that raw cost is a
weak argument for self-hosting a small model at low volume.

The serving measurements explain the CPU number. Two cores deliver about 18
generated tokens per second in total, while reading an 820-token prompt for each request, however many
clients there are; request slots only decide how the
waiting is distributed. Throughput per dollar comes from batching on a GPU, which is why the GPU column
exists, and why its throughput has to be measured before the table means anything for you.

**What it does not show.** The quality side. A cost comparison between a 135M model and a frontier model
compares two different products; the honest version puts the hosted model's score on the same bills next
to the price, and that run needs credentials the build machine did not have. Also missing: the people who
run the service, redundancy, and negotiated API prices.

**Short version.** Work out which hosted model the task would need, then compare against that price with
your measured throughput. If the answer is the cheapest tier, cost will not justify self-hosting until the
volume is very large. What justifies it earlier is that the documents never leave your network, and that
is a requirement, not an optimization.

## What "sovereign" means in this project

It is tempting to treat on-premise as a property a system has because of where it was installed. Here it
is something the software checks. The gateway resolves the address of the model server when it starts and
refuses to run if it is public. The same goes for the trace collector. `sovai doctor` reports whether the
libraries' offline switches are set (vLLM, for one, reports usage statistics unless told not to) and
whether the model files still match the hashes recorded when they were exported. The audit log records who
called what and how large it was, and never the text. The compose file puts the model server on a network
with no route out.

None of that replaces a firewall. It catches the common way these deployments leak, which is a
configuration change that points something at an outside service without anyone deciding to.

## What I would do next

1. Repeat the study with a 2 to 4B model on a GPU: QLoRA against LoRA, vLLM under real concurrency, and
   the crossover with measured throughput.
2. Run the hosted comparison on the same bills so the cost table has a quality column.
3. Add a factuality check (numbers and named entities in the summary that do not occur in the bill) next
   to ROUGE, since that is where the small model fails.
4. Choose decoding on a few hundred development bills, not thirty.
5. Three training seeds, to know which differences between checkpoints are real.
