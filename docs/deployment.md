# Deployment

Three sizes, same commands: a laptop CPU for trying it, one machine with Docker, and a GPU host with vLLM.

## 1. Tools

**llama.cpp** converts, quantizes and serves GGUF models on CPUs and GPUs. Build it once:

```bash
git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build llama.cpp/build -j --target llama-server llama-quantize
export LLAMA_CPP_DIR=$PWD/llama.cpp                       # export and quantize find their tools here
export LLAMA_SERVER=$PWD/llama.cpp/build/bin/llama-server
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt   # only if `sovai export` reports a missing module
```

Add `-DGGML_CUDA=ON` to the first `cmake` line for an NVIDIA GPU. Package managers also ship it
(`brew install llama.cpp`), and there is a container image (`ghcr.io/ggml-org/llama.cpp:server`).
The published results used commit `d5805a3`.

**A base model** in a local folder:

```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolLM2-135M-Instruct', local_dir='models/smollm2-135m-instruct')"
```

Any causal language model with a chat template works: `HuggingFaceTB/SmolLM2-360M-Instruct` and
`Qwen/Qwen3-0.6B` are still trainable on a CPU overnight; 2 to 4 billion parameter models need a GPU.

**Data.** With the `data` extra installed, `--task billsum` downloads BillSum from the Hugging Face Hub on
first use. To work from files, pass `--data path/to/train.csv` (columns `text`, `summary`, `title`).

## 2. One machine, no container

```bash
sovai train --model models/smollm2-135m-instruct --out runs/billsum-lora --steps 600
sovai export --base models/smollm2-135m-instruct --adapter runs/billsum-lora --out models/billsum --levels Q8_0 Q4_K_M
sovai up models/billsum/model-q4_k_m.gguf --parallel 4      # model server on :8080, gateway and web UI on :8000
```

`sovai up` starts llama.cpp and the gateway together and stops both on Ctrl-C. To run them separately, use
`sovai serve` and `sovai gateway`. Before listening on anything but localhost:

```bash
read -rsp "Gateway key: " SOVAI_API_KEYS; echo; export SOVAI_API_KEYS
sovai up models/billsum/model-q4_k_m.gguf --host 0.0.0.0 --audit-log audit/requests.jsonl
```

Put a reverse proxy with TLS in front (Caddy, nginx, Traefik). The gateway speaks plain HTTP.

## 3. Docker Compose

```bash
mkdir -p models && cp models/billsum/model-q4_k_m.gguf models/      # the compose file mounts ./models read-only
docker compose --profile cpu up                                     # llama.cpp + gateway
```

The model server sits on a Docker network marked `internal`: it cannot reach the internet and is not
published on the host. Only the gateway is, on `127.0.0.1:8000`. Settings come from the environment or a
`.env` file (see `.env.example`): `SOVAI_API_KEYS`, `SOVAI_GGUF` (file name under `./models`),
`SOVAI_SLOTS`.

## 4. GPU: QLoRA, Unsloth and vLLM

Training a 2 to 4 billion parameter model needs a GPU with about 8 GB for QLoRA (the base is held in
4-bit) or about 16 to 24 GB for LoRA on a 16-bit base.

```bash
pip install -e ".[train,qlora,data]"
sovai train --model Qwen/Qwen3-1.7B --method qlora --rank 16 --steps 1500 --batch-size 4 --grad-accum 4 \
            --n-train 8000 --out runs/qwen3-qlora
# optional: the Unsloth backend (pip install unsloth) is faster on a single GPU
sovai train --model unsloth/Qwen3-1.7B --method qlora --backend unsloth --out runs/qwen3-unsloth
```

Serve with vLLM, either the merged model or the base with adapters by name:

```bash
pip install vllm
sovai serve Qwen/Qwen3-1.7B --engine vllm --lora billsum=runs/qwen3-qlora --engine-port 8080 &
sovai gateway --upstream http://127.0.0.1:8080/v1 --model billsum
# or with containers; put the merged model under ./models/merged
docker compose --profile gpu up
```

vLLM batches requests continuously and keeps a KV cache by default; there is nothing to switch on. The
launcher sets `VLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1` and the Hugging Face offline switches. Then
measure, because the cost model needs your numbers:

```bash
sovai loadtest --url http://127.0.0.1:8000/v1 --concurrency 1 4 16 64 --requests 256 --out results/serving_gpu.json
sovai cost --rps <requests per second from the row you would run at> --hourly <what the GPU costs you>
```

No GPU at hand: a free Colab or Kaggle GPU session runs the training commands above; copy the adapter
folder back and export it on your own machine.

## 5. Using it from other services

The gateway is OpenAI-compatible, so anything that takes a base URL can use it. The earlier projects in
this series do:

```bash
docintel extract contract.pdf --backend openai --base-url http://127.0.0.1:8000/v1 --model default
esearch ask "How many unused leave days can I carry over?" --llm openai --base-url http://127.0.0.1:8000/v1 --model default
convo process meeting.txt --extract openai --llm-base-url http://127.0.0.1:8000/v1 --llm-model default
```

Structured output works through `response_format` with a JSON schema, which llama.cpp and vLLM enforce
during decoding. A small model will fill the schema with poor content; serve a model that is up to the
task.

## 6. Observability

- Prometheus: scrape `/metrics` (with a key if keys are set).
- Traces: `pip install -e ".[tracing]"`, run a collector on your network (Arize Phoenix:
  `python -m phoenix.server.main serve`, OTLP on port 6006), and start the gateway with
  `--otlp-endpoint http://127.0.0.1:6006`. Spans carry model, token counts and timings, never text.
- The audit log is JSON lines; rotate it with logrotate.

## 7. Checklist before real documents

- [ ] `sovai doctor --models <folder>` passes: upstream is local, model files match the manifest, offline switches set
- [ ] API keys set, TLS in front, gateway not reachable from outside the intended network
- [ ] No outbound route from the inference hosts
- [ ] Model server log level does not include prompts
- [ ] Quality checked on your own documents, not only on the benchmark
- [ ] Load test at the concurrency you expect; P95 inside your latency budget
