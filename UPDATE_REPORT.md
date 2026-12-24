# Update report: from the 0.8.0 prototype to 1.1.0

## Where the prototype stood

About 340 lines. It adapted a character-bigram model with a low-rank update on synthetic text, applied dynamic
int8 quantization to it, and had stubs for PEFT and a vLLM launcher. Its own hand-over note listed "pretrained
open-weight fine-tuning and GPU serving" as outstanding and reported that domain adaptation showed no
consistent gain. Nothing in it trained, served or measured a pretrained language model.

## What 1.0.0 is

A working path from an open-weight model to a measured deployment:

| Area | 0.8.0 | 1.0.0 |
|---|---|---|
| Model | Character bigram | Any causal LM with a chat template; results with SmolLM2-135M |
| Fine-tuning | Low-rank update of a bigram table | LoRA, QLoRA, full fine-tuning; checkpoints, resume, run manifest |
| Data | Synthetic strings | BillSum and PubMedQA loaders, stable subsets, fingerprints |
| Quantization | Dynamic int8 of a toy | GGUF export and seven llama.cpp levels, hashes and lineage |
| Serving | Launcher stub | llama.cpp and vLLM launchers, OpenAI-compatible gateway, keys, limits, metrics, audit log, web UI |
| Sovereignty | A word in the title | Start-up check on every upstream address, `sovai doctor`, internal Docker network |
| Evaluation | Perplexity on synthetic data | ROUGE with bootstrap intervals and paired tests, load generator, cost model |
| Tests | 30, on the toy components | 54, with no network, model download or key; they include LoRA and full fine-tuning of a tiny model built in the test |

## Decisions made on the way

- **Rebuild, not extend.** None of the prototype's code operated on a pretrained model, so nothing was carried
  over except the package name.
- **A model small enough to study on a CPU.** Every experiment, training included, runs on an ordinary CPU.
  The cost is low absolute quality, stated wherever a number appears.
- **External engines.** llama.cpp and vLLM are started and measured, not re-implemented.
- **Settings chosen on development data, then frozen.** The decoding setting is chosen on development bills
  and kept for the test, whatever the test then shows.
- **Differential privacy dropped.** The prototype's private-training toy did not survive contact with a real
  model in the time available. It is not claimed.

## 1.1.0: what changed when the study was repeated properly

Version 1.0.0 was measured on a machine that could not reach the Hugging Face Hub, with a checkpoint recovered
from a 4-bit file and a data mirror. Version 1.1.0 repeats every measurement with the official weights and
dataset on a desktop CPU. The bills are the same, so the two can be compared.

| Finding | 1.0.0 | 1.1.0 |
|---|---|---|
| Prompt only, ROUGE-L | 0.197 | 0.221 |
| LoRA on 600 bills, ROUGE-L | 0.259 | 0.284 |
| One worked example | Worse; 4% of the outputs copied the example | Worse; 79% of the outputs copy the example. Weights and decoding both changed, so the cause is not isolated |
| California bills | Tuned model worse than prompting on ROUGE-L | No gain; the ROUGE-L difference is within noise |
| 400 against 600 training bills | 400 scored higher | Same score, very different behaviour |
| Full fine-tuning against LoRA rank 16 | Slightly ahead, within noise | Same |
| Lowest precision without loss | 5-bit | 4-bit |
| Chosen decoding setting | Repetition penalty; lost to greedy on the test bills | DRY sampler; no difference to greedy on the test bills |
| CPU machine against Haiku 5.5 prices | Never cheaper | Cheaper above about 482,000 requests a month, if the machine costs under $0.14 per hour |

The recovered checkpoint already carried 4-bit rounding error, which is a likely reason why it was more
sensitive to further quantization.

## Not done

Listed under "Limitations" in the README: a 2 to 4B model with QLoRA and vLLM on a GPU, the hosted-model
comparison, Docker images, tracing to Phoenix, PubMedQA results.
