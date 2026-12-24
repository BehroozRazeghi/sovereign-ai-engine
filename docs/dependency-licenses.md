# Licences of dependencies, tools, models and data

This project is Apache-2.0. The core package has no third-party dependency. Everything below is optional
and installed or downloaded by you; check the licence of the exact version you use.

## Python packages (optional extras)

| Extra | Package | Licence |
|---|---|---|
| `train` | PyTorch | BSD-3-Clause |
| `train` | Transformers, PEFT, safetensors | Apache-2.0 |
| `train` | sentencepiece | Apache-2.0 |
| `train` | protobuf | BSD-3-Clause |
| `qlora` | bitsandbytes | MIT |
| `qlora` | accelerate | Apache-2.0 |
| `export` | gguf | MIT |
| `data` | datasets | Apache-2.0 |
| `api` | FastAPI, pydantic | MIT |
| `api` | uvicorn | BSD-3-Clause |
| `frontier` | anthropic | MIT |
| `frontier` | openai | Apache-2.0 |
| `tracing` | OpenTelemetry SDK and OTLP exporter | Apache-2.0 |
| `figures` | matplotlib | Matplotlib licence (BSD-compatible) |

## Tools

| Tool | Use | Licence |
|---|---|---|
| llama.cpp | GGUF conversion, quantization, CPU / GPU server | MIT |
| vLLM | GPU server | Apache-2.0 |
| Unsloth | Optional training backend on GPU | Apache-2.0 |
| Arize Phoenix | Optional trace viewer | Elastic License 2.0 (source-available; runs as a separate service) |
| Graphviz | Diagrams | EPL-1.0 (build-time tool only) |

## Models

| Model | Licence | Note |
|---|---|---|
| SmolLM2 (135M, 360M, 1.7B) | Apache-2.0 | Used for the published CPU results |
| Qwen3 (0.6B to 4B) | Apache-2.0 | |
| Gemma | Gemma Terms of Use | Not an open-source licence; read the terms before commercial use |

A fine-tuned or merged model is a derivative of its base model and carries the base model's licence terms.

## Data

| Dataset | Licence | Note |
|---|---|---|
| BillSum | CC0-1.0 | US Congressional and California bills with reference summaries (Kornilova and Eidelman, 2019) |
| PubMedQA | MIT | 1,000 expert-labelled questions over PubMed abstracts (Jin et al., 2019) |

Neither dataset is included in this repository.
