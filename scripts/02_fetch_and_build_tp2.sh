#!/usr/bin/env bash
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Step 2 (v1.1.0): Fetch Apache-2.0 calibration JSONs from HF + build EAQ/P18.3, FP8 shadow, and HeadK4 overlays for Rank 0, Rank 1, or both.
# Usage: ./scripts/02_fetch_and_build_tp2.sh [--rank 0|1|both]
set -euo pipefail

RANK_TARGET="both"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --rank) RANK_TARGET="${2:?missing rank}"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--rank 0|1|both]"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ROOT_DIR}/.env"
if [ ! -f "${ENV_FILE}" ]; then
  echo "ERROR: ${ENV_FILE} not found. Run: cp .env.example .env && nano .env" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "${ENV_FILE}"

WORK_DIR="${ROOT_DIR}/.work"
CORE_DIR="${WORK_DIR}/spark-1000gbs-moe"
HF_ART_DIR="${WORK_DIR}/hf-artifacts"
mkdir -p "${WORK_DIR}" "${EAQ_RANK_CACHE_ROOT}/rank0" "${EAQ_RANK_CACHE_ROOT}/rank1" "${OVERLAY_ROOT}/p16"

if [ ! -d "${CORE_DIR}/.git" ]; then
  git clone --depth 1 "${CORE_REPO_URL}" "${CORE_DIR}"
else
  git -C "${CORE_DIR}" pull --ff-only || true
fi

echo "=== Downloading lightweight Apache-2.0 calibration artifacts from ${HF_ARTIFACT_REPO} ==="
python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(repo_id="${HF_ARTIFACT_REPO}", local_dir="${HF_ART_DIR}")
print("Downloaded calibration artifacts to ${HF_ART_DIR}")
PY

echo "=== Building race-free GPU Viterbi transcoder (libk2_transcode_eaq216.so, merge_tie.cuh) ==="
make -C "${CORE_DIR}/kernels/smoke_tests" ARCH=sm_121a libk2 test

build_rank() {
  local rank="$1"
  local in_bin="${BASE_RANK_CACHE_ROOT}/rank${rank}/rank${rank}of2.bin"
  local out_bin="${EAQ_RANK_CACHE_ROOT}/rank${rank}/rank${rank}of2-p18-adaptive-hot64.bin"
  local fp8_out="${EAQ_RANK_CACHE_ROOT}/rank${rank}/p13_fp8_attn_rank${rank}.bin"
  local head_out="${OVERLAY_ROOT}/p16/head_k4_rank${rank}.bin"
  local hot_json="${HF_ART_DIR}/artifacts/p18_expert_ranking_384.json"
  [[ -f "${hot_json}" ]] || hot_json="${HF_ART_DIR}/artifacts/expert_energy_ranking_25841tok.json"

  echo "=== Building Rank ${rank} overlays -> ${out_bin} ==="
  python3 "${CORE_DIR}/tools/transcode_eaq216.py" \
    --in-cache "${in_bin}" \
    --out-cache "${out_bin}" \
    --hot64-json "${hot_json}" \
    --lib-k2 "${CORE_DIR}/kernels/smoke_tests/libk2_transcode_eaq216.so" \
    --beam 64 --build-hot-shadow --transcode-mtp-k2

  python3 "${CORE_DIR}/tools/build_fp8_prefill_shadow.py" \
    --rank "${rank}" \
    --in-cache "${out_bin}" \
    --out-file "${fp8_out}"

  python3 "${CORE_DIR}/tools/calibrate_head_k4_margin.py" \
    --rank "${rank}" \
    --in-cache "${out_bin}" \
    --out-file "${head_out}"
}

case "${RANK_TARGET}" in
  0)
    build_rank 0
    ;;
  1)
    build_rank 1
    ;;
  both)
    echo "=== Building Rank 0 locally on ${SPARK1_HOST} ==="
    build_rank 0
    echo "=== Syncing recipe + artifacts and running --rank 1 on ${SPARK2_HOST} ==="
    ssh -n -o BatchMode=yes "${SPARK2_HOST}" "mkdir -p '${ROOT_DIR}' '${EAQ_RANK_CACHE_ROOT}/rank1' '${OVERLAY_ROOT}/p16'"
    rsync -az --exclude '.git' "${ROOT_DIR}/" "${SPARK2_HOST}:${ROOT_DIR}/"
    ssh -n -o BatchMode=yes "${SPARK2_HOST}" "bash '${ROOT_DIR}/scripts/02_fetch_and_build_tp2.sh' --rank 1"
    ;;
  *)
    echo "ERROR: --rank must be 0, 1, or both" >&2
    exit 1
    ;;
esac

echo "Step 2 overlay assembly complete (rank=${RANK_TARGET})."
