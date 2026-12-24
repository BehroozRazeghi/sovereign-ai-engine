# Changelog

## 1.0.0 (2026-12-24)

First public release. A rebuild of the 0.8.0 prototype, which adapted a character-bigram model and had no
pretrained fine-tuning or serving path.

### Added

- `sovai train`: LoRA, QLoRA and full fine-tuning of causal language models with one loop (Transformers and
  PEFT, optional Unsloth backend); loss on the answer only; checkpoints, resume, `run.json`.
- `sovai export` and `sovai verify`: merge adapters, convert to GGUF, quantize with llama.cpp, write and
  check `manifest.json` (size, SHA-256, lineage); adapters as separate GGUF files.
- `sovai serve`, `sovai gateway`, `sovai up`: llama.cpp and vLLM launchers and a FastAPI gateway with an
  OpenAI-compatible API, a summarize endpoint, API keys, limits, Prometheus metrics, an audit log without
  text, optional OpenTelemetry traces and a web UI.
- Sovereign mode and `sovai doctor`: refuse model servers and trace collectors outside the local network;
  report offline switches and model hashes.
- `sovai eval`, `sovai loadtest`, `sovai cost`: quality with bootstrap intervals, throughput and P50 / P95
  latency under load, and the volume crossover against hosted-API prices.
- Tasks: BillSum and PubMedQA.
- Benchmarks and results on a two-core CPU with SmolLM2-135M: prompting against fine-tuning, learning
  curve, out-of-distribution test, training methods, seven quantization levels, request slots, KV cache,
  cost crossover.
- Dockerfile for the gateway; Compose profiles for llama.cpp (CPU) and vLLM (GPU) with the model server on
  an internal network.
- Documentation: architecture, evaluation, case study, API, deployment, privacy, licences.

### Removed

- The character-bigram adaptation, the dynamic int8 demo and the integer-gradient private-training toy of
  the prototype. Differentially private training is out of scope for this release.
