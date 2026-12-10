#!/usr/bin/env bash
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Step 3: Deploy Rank 1 (spark-2) and Rank 0 (spark-1) with the selected profile.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ROOT_DIR}/.env"
if [ ! -f "${ENV_FILE}" ]; then
  echo "ERROR: ${ENV_FILE} not found. Run: cp .env.example .env && nano .env" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "${ENV_FILE}"

PROFILE_ARG="${PROFILE:-mia1017-agentic-code}"
ACTION="up"
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE_ARG="$2"; shift 2 ;;
    --stop) ACTION="down"; shift ;;
    *) echo "Usage: $0 [--profile mia1017-agentic-code|pre1017-max-throughput|pre1017-max-concurrency] [--stop]" >&2; exit 1 ;;
  esac
done

PROFILE_FILE="${ROOT_DIR}/profiles/${PROFILE_ARG}.env"
if [ ! -f "${PROFILE_FILE}" ]; then
  echo "ERROR: Unknown profile '${PROFILE_ARG}' (expected file: ${PROFILE_FILE})" >&2
  exit 1
fi

if [ "${ACTION}" = "down" ]; then
  echo "=== Stopping TP=2 cluster (Rank 0 + Rank 1) ==="
  docker compose --env-file "${ENV_FILE}" --env-file "${PROFILE_FILE}" -f "${ROOT_DIR}/compose/docker-compose.spark1.yml" down || true
  ssh -n -o BatchMode=yes "${SPARK2_HOST}" "docker rm -f dsv41-tp2-worker >/dev/null 2>&1 || true"
  echo "Stopped."
  exit 0
fi

echo "=== Syncing compose & profile (${PROFILE_ARG}) to ${SPARK2_HOST} ==="
REMOTE_DIR="~/dsv41-tp2-deploy"
ssh -n -o BatchMode=yes "${SPARK2_HOST}" "mkdir -p ${REMOTE_DIR}/compose ${REMOTE_DIR}/profiles"
scp -q "${ENV_FILE}" "${SPARK2_HOST}:${REMOTE_DIR}/.env"
scp -q "${PROFILE_FILE}" "${SPARK2_HOST}:${REMOTE_DIR}/profiles/${PROFILE_ARG}.env"
scp -q "${ROOT_DIR}/compose/docker-compose.spark2.yml" "${SPARK2_HOST}:${REMOTE_DIR}/compose/docker-compose.spark2.yml"

echo "=== Launching Rank 1 worker on ${SPARK2_HOST} ==="
ssh -n -o BatchMode=yes "${SPARK2_HOST}" "docker compose --env-file ${REMOTE_DIR}/.env --env-file ${REMOTE_DIR}/profiles/${PROFILE_ARG}.env -f ${REMOTE_DIR}/compose/docker-compose.spark2.yml up -d"

echo "=== Launching Rank 0 coordinator on ${SPARK1_HOST} (port :${PORT:-8897}) ==="
docker compose --env-file "${ENV_FILE}" --env-file "${PROFILE_FILE}" -f "${ROOT_DIR}/compose/docker-compose.spark1.yml" up -d

echo "=== Waiting for http://127.0.0.1:${PORT:-8897}/v1/models ==="
for i in $(seq 1 180); do
  if curl -fsS "http://127.0.0.1:${PORT:-8897}/v1/models" >/dev/null 2>&1; then
    echo "READY in ${i}s (profile: ${PROFILE_ARG})!"
    curl -fsS "http://127.0.0.1:${PORT:-8897}/v1/models"
    echo
    exit 0
  fi
  sleep 1
done

echo "ERROR: Timed out waiting for :${PORT:-8897}." >&2
exit 1
