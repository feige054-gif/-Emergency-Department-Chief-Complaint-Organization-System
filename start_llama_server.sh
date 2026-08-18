#!/usr/bin/env bash
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-/home/ct/碩論/er_cc_system/llama.cpp-cuda-build/bin}"
MODEL_PATH="${MODEL_PATH:-/home/ct/碩論/Pt2/gemma4_e2b_trained_stage2_gguf_notebook/gemma4-stage2-notebook-q4_k_m.gguf}"
HOST="${LLAMA_HOST:-127.0.0.1}"
PORT="${LLAMA_PORT:-8081}"
CTX_SIZE="${CTX_SIZE:-2048}"
GPU_LAYERS="${GPU_LAYERS:-999}"
REQUIRE_GPU="${REQUIRE_GPU:-1}"
LLAMA_SERVER_BIN="${LLAMA_CPP_DIR}/llama-server"

if [ "${REQUIRE_GPU}" = "1" ]; then
  DEVICE_LIST="$("${LLAMA_SERVER_BIN}" --list-devices 2>&1 || true)"
  if ! printf '%s\n' "${DEVICE_LIST}" | grep -Eq 'CUDA[0-9]+|Vulkan[0-9]+|SYCL[0-9]+|Metal[0-9]+'; then
    printf '%s\n' "${DEVICE_LIST}"
    echo "No usable GPU detected. Fix NVIDIA driver/CUDA visibility before starting llama-server."
    echo "Try: nvidia-smi"
    exit 1
  fi
fi

exec "${LLAMA_SERVER_BIN}" \
  --model "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --ctx-size "${CTX_SIZE}" \
  --n-gpu-layers "${GPU_LAYERS}"
