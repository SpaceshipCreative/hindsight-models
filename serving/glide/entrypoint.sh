#!/usr/bin/env bash
set -euo pipefail

# Default quantization checkpoint paths inside the container (BF16, FP8, NVFP4 QAD)
AMMIE_BF16_PATH="${AMMIE_BF16_PATH:-/models/AMMiE-2B}"
AMMIE_FP8_PATH="${AMMIE_FP8_PATH:-/models/AMMiE-2B-FP8}"
AMMIE_NVFP4_QAD_PATH="${AMMIE_NVFP4_QAD_PATH:-/models/AMMiE-2B-NVFP4-QAD}"

QUANT="$(echo "${AMMIE_QUANT:-}" | tr '[:upper:]' '[:lower:]')"
case "${QUANT}" in
  bf16)
    TARGET="${AMMIE_BF16_PATH}"
    if [ ! -d "${TARGET}" ] && [ -d "/models/AMMIE-2B" ]; then
      TARGET="/models/AMMIE-2B"
    fi
    ;;
  fp8)
    TARGET="${AMMIE_FP8_PATH}"
    ;;
  nvfp4-qad|nvfp4_qad|nvfp4qad)
    TARGET="${AMMIE_NVFP4_QAD_PATH}"
    ;;
  "")
    if [ -n "${GLIDE_MODEL:-}" ] && [ -d "${GLIDE_MODEL}" ]; then
      TARGET="${GLIDE_MODEL}"
    elif [ -d "/model" ]; then
      TARGET="/model"
    else
      TARGET="${AMMIE_BF16_PATH}"
      if [ ! -d "${TARGET}" ] && [ -d "/models/AMMIE-2B" ]; then
        TARGET="/models/AMMIE-2B"
      fi
    fi
    ;;
  *)
    echo "ERROR: Unknown AMMIE_QUANT='${AMMIE_QUANT}'. Supported values: bf16, fp8, nvfp4-qad." >&2
    exit 1
    ;;
esac

# Support passing a Hugging Face repo ID (e.g., SpaceshipCreative/AMMiE-2B-FP8) as a quant path
if [ ! -d "${TARGET}" ] && [[ "${TARGET}" == */* ]] && [[ "${TARGET}" != /* ]]; then
  echo "[ammie-2b-inference-engine] Resolving Hugging Face checkpoint: ${TARGET}"
  TARGET="$(python3 -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "${TARGET}")"
fi

if [ ! -d "${TARGET}" ]; then
  echo "ERROR: AMMiE-2B checkpoint directory not found at '${TARGET}'." >&2
  echo "Mount checkpoints under /models (or /model), or configure AMMIE_BF16_PATH / AMMIE_FP8_PATH / AMMIE_NVFP4_QAD_PATH." >&2
  exit 1
fi

export GLIDE_MODEL="${TARGET}"
export PYTHONPATH="${TARGET}:/opt:${PYTHONPATH:-}"

echo "[ammie-2b-inference-engine] Starting AMMiE-2B Inference Engine (quant=${QUANT:-custom}, model=${GLIDE_MODEL}, name=${GLIDE_MODEL_NAME:-ammie-2b}, fast_kernels=${GLIDE_FAST_KERNELS:-1}, arch=${GLIDE_FAST_ARCH:-auto})"
exec uvicorn glide.server:app --host 0.0.0.0 --port "${PORT:-8001}" "$@"
