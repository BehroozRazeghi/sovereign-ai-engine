# Benchmarks

Each script writes one aggregate file into `results/` and keeps per-document outputs in `runs/`
(git-ignored). All are resumable: finished training runs are skipped and generated summaries are cached.

Set up once (see [docs/deployment.md](../docs/deployment.md) for llama.cpp and the base model):

```bash
pip install -e ".[train,export,data,api,figures]"
export LLAMA_CPP_DIR=$PWD/llama.cpp LLAMA_SERVER=$PWD/llama.cpp/build/bin/llama-server
BASE=models/smollm2-135m-instruct
DATA=data/billsum            # folder with train.csv, test.csv, ca_test.csv; omit --data to use the Hugging Face Hub
```

The order matters only where a later step reads an earlier result.

```bash
# 1. Train: one LoRA run with checkpoints, plus LoRA rank 4 and full fine-tuning at an equal budget
python benchmarks/train_runs.py --model $BASE --data $DATA/train.csv --runs runs
python benchmarks/training_summary.py --runs runs --out results/training.json
python benchmarks/train_speed.py --model $BASE --data $DATA/train.csv          # idle machine

# 2. Export every run and checkpoint to 16-bit GGUF
python benchmarks/export_runs.py --base $BASE --runs runs --out models/gguf

# 3. Choose the decoding setting on development bills (before any test bill is scored)
python benchmarks/decoding_dev.py --gguf models/gguf/lora-r16-f16.gguf --data $DATA

# 4. Quality: prompting against fine-tuning, training methods, out-of-distribution bills
python benchmarks/quality_bench.py --gguf models/gguf --data $DATA

# 5. Quantization trade-off (idle machine: speed is measured)
python benchmarks/quant_bench.py --f16 models/gguf/lora-r16-f16.gguf --data $DATA

# 6. Serving under load and the KV cache (idle machine)
python benchmarks/serving_bench.py --gguf models/gguf/lora-r16-q4_k_m.gguf --data $DATA
sovai export --base $BASE --adapter runs/lora-r16 --out models/billsum --keep-merged
python benchmarks/kv_cache_bench.py --model models/billsum/merged --gguf models/gguf/lora-r16-q4_k_m.gguf --data $DATA
python benchmarks/adapter_check.py --base $BASE --adapter runs/lora-r16 --data $DATA

# 7. Cost model from the measured tokens and throughput
python benchmarks/cost_bench.py

# 8. Optional: the same bills through a hosted model (sends the test bills to the provider)
pip install -e ".[frontier]"
python benchmarks/frontier_bench.py --model claude-haiku-5-5 --tokenizer $BASE --data $DATA

# 9. Figures
bash scripts/render_diagrams.sh
```

On a two-core CPU the whole sequence takes about seven hours, most of it training. `train_runs.py --scale`
multiplies the number of steps; on a GPU, raise it and use a larger base model.

`gguf_to_hf.py` is not part of the normal sequence. It rebuilds a trainable checkpoint from a GGUF file and
exists because the published results were produced on a machine that could not reach the Hugging Face Hub
(see "Limitations" in the README).
