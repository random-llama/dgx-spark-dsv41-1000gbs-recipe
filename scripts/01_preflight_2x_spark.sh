#!/usr/bin/env bash
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Step 1: Verify both NVIDIA DGX Sparks (GB10, Docker GPU runtime, ConnectX-7 RoCE, RAM, disk).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ROOT_DIR}/.env"
if [ -f "${ENV_FILE}" ]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi

SPARK1_HOST="${SPARK1_HOST:-spark-1}"
SPARK2_HOST="${SPARK2_HOST:-spark-2}"
SPARK1_ROCE_IP="${SPARK1_ROCE_IP:-192.168.100.1}"
SPARK2_ROCE_IP="${SPARK2_ROCE_IP:-192.168.100.2}"
PORT="${PORT:-8897}"

check_node() {
  local label="$1"
  local host="$2"
  echo "=== Preflight: ${label} (${host}) ==="
  local cmd='
    set -e
    echo "GPU: $(nvidia-smi --query-gpu=name,driver_version,clocks.sm --format=csv,noheader 2>/dev/null || echo unavailable)"
    echo "RAM: $(free -h | awk "/^Mem:/ {print \$2 \" total, \" \$7 \" available\"}")"
    echo "Disk (/): $(df -h / | awk "NR==2 {print \$4 \" free of \" \$2}")"
    command -v docker >/dev/null && echo "Docker: $(docker --version)" || { echo "ERROR: docker missing"; exit 1; }
    [ -d /dev/infiniband ] && echo "RDMA: /dev/infiniband present ($(ls /dev/infiniband | tr "\n" " "))" || echo "WARN: /dev/infiniband missing"
    if command -v ibv_devinfo >/dev/null 2>&1; then
      ibv_devinfo -l | head -n 6
    fi
  '
  if [ "${host}" = "localhost" ] || [ "${host}" = "$(hostname)" ] || [ "${host}" = "$(hostname -s)" ]; then
    bash -c "${cmd}"
  else
    ssh -n -o BatchMode=yes -o ConnectTimeout=8 "${host}" "${cmd}"
  fi
}

check_node "Rank 0 (Head)" "${SPARK1_HOST}"
check_node "Rank 1 (Worker)" "${SPARK2_HOST}"

echo "=== RoCE Link Check (${SPARK1_ROCE_IP} -> ${SPARK2_ROCE_IP}) ==="
if ping -c 2 -W 2 "${SPARK2_ROCE_IP}" >/dev/null 2>&1; then
  echo "PASS: RoCE peer ${SPARK2_ROCE_IP} reachable."
else
  echo "WARN: Could not ping ${SPARK2_ROCE_IP} from this host (verify dedicated RoCE subnet between spark-1 and spark-2)."
fi

if ss -tln 2>/dev/null | grep -q ":${PORT}[[:space:]]"; then
  echo "WARN: Port :${PORT} is currently listening on this host. Stop any existing server before Step 3."
else
  echo "PASS: Serving port :${PORT} is free."
fi

echo "Preflight complete."
