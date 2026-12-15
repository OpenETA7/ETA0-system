#!/usr/bin/env bash
set -euo pipefail
umask 077

BASE_DIR="${1:?base dir required}"
cd "$BASE_DIR"

mkdir -m700 -p /tmp/eta0-s0/sessions /tmp/eta0-s0/cache
SESSIONS=/tmp/eta0-s0/sessions
export PATH=/usr/local/nvidia/bin:/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/root/.local/eta0-runtime/lib:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false

if [ ! -e /opt/eta0-dflash2 ]; then
  ln -s /root/tests/inference/ray-rollout-20261118/runtime/dflash2 /opt/eta0-dflash2
fi

rm -rf source
mkdir -p source
tar -xzf source.tgz -C source
cd source

NGPUS=$(nvidia-smi --list-gpus | wc -l | tr -d ' ')
echo "SYSTEM0_NODE_GPUS=$NGPUS CPUS=$(nproc)"

export SERVE_PATH="/opt/eta0-dflash2/serve/bin:$PATH"
export SERVE_LD="/opt/eta0-dflash2/serve/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT=/tmp/eta0-s0/cache/vllm
export TRITON_CACHE_DIR=/tmp/eta0-s0/cache/triton
export TORCHINDUCTOR_CACHE_DIR=/tmp/eta0-s0/cache/inductor
export FLASHINFER_WORKSPACE_BASE=/tmp/eta0-s0/cache/flashinfer

SERVER_PIDS=()
cleanup() {
  echo "SYSTEM0_SHUTTING_DOWN_SERVERS"
  for pid in "${SERVER_PIDS[@]:-}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT

for ((g=0; g<NGPUS; g++)); do
  PORT=$((18800 + g))
  SDIR="$SESSIONS/gpu${g}"
  mkdir -p "$SDIR"
  (
    export CUDA_VISIBLE_DEVICES="$g"
    export PATH="$SERVE_PATH"
    export LD_LIBRARY_PATH="$SERVE_LD"
    export PYTHONPATH="/root/tests/inference/pear-dflash2-eval-20261128/kernel-overlay"
    exec python -u deploy/serve_vllm.py \
      --model /mnt/share/yfzhang/training-runs/qwen38-libero40-success-20261203/rollout/hf-step-0001575 \
      --draft /root/tests/inference/eta0-1204-dflash2-training-20261207/full/finetuned-dflash2 \
      --served-model-name eta0-1204-sys0 \
      --tensor-parallel-size 1 \
      --max-model-len 262144 \
      --max-num-seqs 4 \
      --block-size 128 \
      --port "$PORT" \
      --session-dir "$SDIR" \
      --ready-timeout 600 \
      --extra-vllm-arg=--enable-prefix-caching
  ) > "$BASE_DIR/vllm-gpu${g}.log" 2>&1 &
  SERVER_PIDS+=("$!")
done

echo "SYSTEM0_WAITING_FOR_${NGPUS}_REPLICAS"
READY=0
for i in $(seq 1 140); do
  READY=0
  for ((g=0; g<NGPUS; g++)); do
    if [ -f "$SESSIONS/gpu${g}/client.json" ]; then
      READY=$((READY + 1))
    fi
  done
  if [ "$READY" -eq "$NGPUS" ]; then
    echo "SYSTEM0_ALL_${NGPUS}_REPLICAS_READY"
    break
  fi
  sleep 5
done

if [ "$READY" -eq 0 ]; then
  echo "SYSTEM0_NO_REPLICAS_READY"
  exit 1
fi

# Source the pinned LIBERO + MuJoCo Python environment.
. /root/tests/inference/acl7-20261212/pilot-a/sim-env.sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

"$simpy" -u scripts/system0_ablation/run_paired_node.py \
  --suite-json scripts/system0_ablation/suite_24.json \
  --sessions-dir "$SESSIONS" \
  --output-dir "$BASE_DIR/results" \
  --workers-per-gpu 2

echo "SYSTEM0_NODE_FINISHED_OK"
