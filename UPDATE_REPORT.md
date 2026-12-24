# Update report: 0.8.0 prototype to 1.0.0

## Where the prototype stood

About 340 lines. It adapted a character-bigram model with a low-rank update on synthetic text, applied
dynamic int8 quantization to it, and had stubs for PEFT and a vLLM launcher. Its own hand-over note listed
"pretrained open-weight fine-tuning and GPU serving" as outstanding and reported that domain adaptation
showed no consistent gain. Nothing in it trained, served or measured a pretrained language model.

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
| Tests | 30, on the toy components | 51, with no network, model download or key; they include LoRA and full fine-tuning of a tiny model built in the test |

## Decisions made on the way

- **Rebuild, not extend.** None of the prototype's code operated on a pretrained model, so nothing was
  carried over except the package name.
- **A model small enough to study on a CPU.** Every experiment, training included, runs on two cores. The
  cost is low absolute quality, stated wherever a number appears.
- **External engines.** llama.cpp and vLLM are started and measured, not re-implemented.
- **Settings chosen on development data, then frozen.** The decoding setting was chosen on development
  bills. It turned out not to be the best on the test set, and the report says so instead of changing it.
- **Differential privacy dropped.** The prototype's private-training toy did not survive contact with a
  real model in the time available. It is not claimed.

## What the results show

See the README for the tables. In one paragraph: fine-tuning a 135M model on 600 bills beats prompting it
on in-distribution bills and loses to prompting on out-of-distribution ones; a one-shot prompt hurts;
quality holds down to 5-bit quantization and falls from 4-bit; on two CPU cores request slots change
waiting time, not throughput; the KV cache is worth a factor of twenty at 64 tokens; and the volume at
which self-hosting beats a hosted API ranges from a few hundred requests a day to never, depending on the
hosted tier compared with.

## Not done

Listed under "Limitations" in the README: official weights and data, a 2 to 4B model with QLoRA and vLLM
on a GPU, the hosted-model comparison, Docker builds, tracing to Phoenix, PubMedQA results.
