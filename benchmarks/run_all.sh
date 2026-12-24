#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run every benchmark behind the published results, in order. Safe to re-run: finished training runs are
# skipped and generated summaries are cached under runs/.
#
#   export LLAMA_CPP_DIR=$PWD/llama.cpp LLAMA_SERVER=$PWD/llama.cpp/build/bin/llama-server
#   nohup bash benchmarks/run_all.sh > logs/run_all.log 2>&1 &
#
# Settings (environment variables):
#   BASE     base model folder          default models/smollm2-135m-instruct
#   DATA     folder with the BillSum CSVs  default data/billsum
#   RESULTS  where the result files go  default results
#   FROM     first step to run (1-9)    default 1
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${BASE:-models/smollm2-135m-instruct}; DATA=${DATA:-data/billsum}; RESULTS=${RESULTS:-results}; FROM=${FROM:-1}
: "${LLAMA_CPP_DIR:?set LLAMA_CPP_DIR to your llama.cpp checkout}"
: "${LLAMA_SERVER:?set LLAMA_SERVER to the llama-server binary}"
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export PYTHONUNBUFFERED=1                    # progress lines reach the log as they are printed
mkdir -p "$RESULTS" logs
step() { echo; echo "=== [$(date '+%H:%M')] step $1: $2"; }
run() { [ "$FROM" -le "$1" ]; }

if run 1; then step 1 "training: LoRA rank 16 with checkpoints, LoRA rank 4, full fine-tuning"
  python benchmarks/train_runs.py --model "$BASE" --data "$DATA/train.csv" --runs runs
  python benchmarks/training_summary.py --runs runs --out "$RESULTS/training.json"; fi
if run 2; then step 2 "export every run and checkpoint to 16-bit GGUF"
  python benchmarks/export_runs.py --base "$BASE" --runs runs --out models/gguf; fi
if run 3; then step 3 "choose the decoding setting on development bills"
  python benchmarks/decoding_dev.py --gguf models/gguf/lora-r16-f16.gguf --data "$DATA" --out "$RESULTS/decoding.json"; fi
# The setting chosen in step 3 is used by every later step.
SOVAI_DECODING=$(python -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1]))['chosen_decoding']))" "$RESULTS/decoding.json")
export SOVAI_DECODING; echo "decoding for all test runs: $SOVAI_DECODING"
if run 4; then step 4 "quality: prompting, fine-tuning, training methods, California bills"
  python benchmarks/quality_bench.py --gguf models/gguf --data "$DATA" --out "$RESULTS/quality.json"; fi
if run 5; then step 5 "quantization trade-off"
  python benchmarks/quant_bench.py --f16 models/gguf/lora-r16-f16.gguf --data "$DATA" --out "$RESULTS/quantization.json"; fi
if run 6; then step 6 "serving under load"
  python benchmarks/serving_bench.py --gguf models/gguf/lora-r16-q4_k_m.gguf --data "$DATA" --out "$RESULTS/serving.json"; fi
if run 7; then step 7 "KV cache, adapter modes"
  sovai export --base "$BASE" --adapter runs/lora-r16 --out models/billsum --levels Q8_0 Q4_K_M --keep-merged --adapter-gguf
  python benchmarks/kv_cache_bench.py --model models/billsum/merged --gguf models/gguf/lora-r16-q4_k_m.gguf --data "$DATA" --out "$RESULTS/kv_cache.json"
  python benchmarks/adapter_check.py --base "$BASE" --adapter runs/lora-r16 --data "$DATA" --out "$RESULTS/adapter_modes.json"; fi
if run 8; then step 8 "training speed and memory per method"
  python benchmarks/train_speed.py --model "$BASE" --data "$DATA/train.csv" --out "$RESULTS/train_speed.json"; fi
if run 9; then step 9 "cost model"
  python benchmarks/cost_bench.py --serving "$RESULTS/serving.json" --quality "$RESULTS/quality.json" --out "$RESULTS/cost.json"; fi
echo; echo "=== [$(date '+%H:%M')] ALL DONE. Result files are in $RESULTS/"
