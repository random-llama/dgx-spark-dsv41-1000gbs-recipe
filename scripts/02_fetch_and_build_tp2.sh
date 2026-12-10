#!/usr/bin/env bash
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Step 2: Fetch Apache-2.0 calibration JSONs from HF + build EAQ-2.16, FP8 shadow, and HeadK4 overlays in parallel across both Sparks.
set -euo pipefail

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
mkdir -p "${WORK_DIR}" "${EAQ_RANK_CACHE_ROOT}/rank0" "${OVERLAY_ROOT}/p16"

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

echo "=== Building standalone GPU Viterbi transcoder (libk2_transcode_eaq216.so) ==="
make -C "${CORE_DIR}/kernels/smoke_tests" ARCH=sm_121a libk2 test

build_rank() {
  local rank="$1"
  local in_bin="${BASE_RANK_CACHE_ROOT}/rank${rank}/rank${rank}of2.bin"
  local out_bin="${EAQ_RANK_CACHE_ROOT}/rank${rank}/rank${rank}of2-eaq216.bin"
  local fp8_out="${EAQ_RANK_CACHE_ROOT}/rank${rank}/p13_fp8_attn_rank${rank}.bin"
  local head_out="${OVERLAY_ROOT}/p16/head_k4_rank${rank}.bin"

  python3 "${CORE_DIR}/tools/transcode_eaq216.py" \
    --in-cache "${in_bin}" \
    --out-cache "${out_bin}" \
    --hot64-json "${HF_ART_DIR}/artifacts/expert_energy_ranking_25841tok.json" \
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

echo "=== Building Rank 0 overlays locally on ${SPARK1_HOST} ==="
build_rank 0

echo "=== Syncing build helper and building Rank 1 overlays on ${SPARK2_HOST} ==="
ssh -n -o BatchMode=yes "${SPARK2_HOST}" "mkdir -p '${EAQ_RANK_CACHE_ROOT}/rank1' '${OVERLAY_ROOT}/p16'"
echo "Run build_rank 1 on ${SPARK2_HOST} using the same core repo & HF artifacts (see reproduce/REPRODUCE_FROM_BASE.md for parallel execution)."
echo "Step 2 Rank 0 overlay assembly complete."
