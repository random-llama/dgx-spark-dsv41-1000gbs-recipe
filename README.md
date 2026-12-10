# Turnkey Dual DGX Spark Playbook: `DeepSeek-V4.1-Flash` at `1,000+ GB/s` Effective Iron (`dgx-spark-dsv41-1000gbs-recipe`)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Core Kernels & Whitepaper](https://img.shields.io/badge/Core_Paper-spark--1000gbs--moe-1B365D.svg)](https://github.com/random-llama/spark-1000gbs-moe)
[![HF Calibration Artifacts](https://img.shields.io/badge/HF_Artifacts-DeepSeek--V4.1--Flash--EAQ216-008080.svg)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-EAQ216-HotBP-TP2)
[![ReceiptBench Verified](https://img.shields.io/badge/ReceiptBench-Verify_Live-D97706.svg)](https://receiptbench.dev)

3-command deployment playbook modeled on [`NVIDIA/dgx-spark-playbooks`](https://github.com/NVIDIA/dgx-spark-playbooks) for deploying **DeepSeek-V4.1-Flash (552B Sparse MoE, 1M context pool)** across **2x NVIDIA DGX Spark (`2x GB10`, `256 GiB` unified LPDDR5x, `200 Gb/s` ConnectX-7 RoCE, `TP=2`)** with our Phase 17.1 `EAQ-2.16 + HotBP=3 + Coal4(2..36) + Attn3b + HeadK4 + FP8 Prefill Shadow` stack.

> **Clean-Room Policy:** This playbook ships Apache-2.0 deployment scripts, Docker Compose templates, and profile presets only. Base model weights (`Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-3.0bpw`, commit `c5534b90`) and any compatible runtime image are fetched directly by the operator under their respective upstream licenses. See [`CREDITS.md`](CREDITS.md).

---

## Hardware & Software Prerequisites

| Requirement | Specification |
|---|---|
| **Nodes** | 2x NVIDIA DGX Spark (`GB10`, `sm_121a`, `128 GiB` unified RAM each) |
| **Interconnect** | Direct-attached or switched `200 Gb/s` ConnectX-7 RoCEv2 (`MTU 4096`, `GID index 3`) |
| **Disk / Cache** | `>= 220 GiB` free per node for base `3.0-bpw` cache + `~95 GiB` `EAQ-2.16` RankCache + `3.7 GiB` overlays |
| **Software** | Docker + NVIDIA Container Toolkit, passwordless SSH `spark-1 -> spark-2`, `python3`, `git`, `huggingface_hub` |

---

## 3-Command Quickstart

```bash
# 0. Clone and configure your two RoCE IPs + local shard paths
git clone https://github.com/random-llama/dgx-spark-dsv41-1000gbs-recipe.git
cd dgx-spark-dsv41-1000gbs-recipe
cp .env.example .env && nano .env

# 1. Verify both DGX Sparks (GB10 sm_121, RoCE link/MTU, Docker GPU runtime, RAM/disk)
bash scripts/01_preflight_2x_spark.sh

# 2. Fetch Apache-2.0 calibration JSONs from Hugging Face & transcode overlays in parallel (~15 min)
bash scripts/02_fetch_and_build_tp2.sh

# 3. Deploy Rank 0 (spark-1) + Rank 1 (spark-2) and verify live OpenAI endpoint + 0 Xids
bash scripts/03_deploy_cluster.sh
python3 scripts/04_verify_endpoint.py --base-url "http://127.0.0.1:${PORT:-8897}/v1"
```

---

## Profile Comparison (`TP=2`, `1M` Context Pool, `0` Xids)

Select your profile in `.env` (`PROFILE=...`) or pass `--profile <name>` to `scripts/03_deploy_cluster.sh`:

| Profile (`profiles/*.env`) | Checkpoint | Maritime `prose512` | Raft `prose200` | `code200` (`temp=0`) | Peak JSON `384` | Steady `C4` / `C8` | Best For |
|---|---|---:|---:|---:|---:|---:|---|
| **`t7-default-balanced`** *(Default)* | `c5534b90` (`pre-1017`) | **`83.42 tok/s`** | **`95.85 tok/s`** | `142.94 tok/s` | **`156.13 tok/s`** | `223.9` / `280.3` | Canonical paper baseline & all-around daily driver |
| **`t5-max-concurrency`** | `c5534b90` (`pre-1017`) | `79.90 tok/s` | `92.60 tok/s` | `148.50 tok/s` | `153.94 tok/s` | **`233.5`** / **`282.2`** | Heavy multi-agent `C4`/`C8` concurrency (`284.3` C4 pk) |
| **`mia1017-optional-transfer`** | `45ee5d0f` (`Mia-1017`) | `77.74 tok/s` | `89.73 tok/s` | **`164.07 tok/s`** | `142.58 tok/s` | `184.3` / `247.6` | Secondary transfer on abliterated `Mia-EAQ-v1.1-1017` (`15/15` parity) |

---

## OpenAI-Compatible API Check

```bash
curl -s http://127.0.0.1:8897/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash-TP2",
    "messages": [{"role": "user", "content": "Explain Raft Section 5.4.2 in 2 sentences."}],
    "max_tokens": 128,
    "temperature": 0.0
  }' | jq -r '.choices[0].message.content'
```

## Verify Independently With ReceiptBench

```bash
uvx --from "receiptbench[hub]" receiptbench run \
  --base-url http://127.0.0.1:8897/v1 \
  --model-repo Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-3.0bpw \
  --hardware-class spark-2x --nodes 2 --parallelism TP2 \
  --spec-decoding mtp --quant EAQ-2.16bpw \
  --cooling "stock air" --cable "Dual 100GbE ConnectX-7 RoCE DAC"
```

---

## Troubleshooting & Credits

- RoCE GID selection, 972K context pagecache drop, and Xid checks: [`docs/TROUBLESHOOTING_ROCE_AND_OOM.md`](docs/TROUBLESHOOTING_ROCE_AND_OOM.md)
- Full theory, CUDA kernels, and whitepaper: [`random-llama/spark-1000gbs-moe`](https://github.com/random-llama/spark-1000gbs-moe)
- Full upstream attributions (`DeepSeek-AI`, `Mia-AiLab`, TensorFold/DSpark, `ExLlamaV3`, `QTIP`, `EAGLE-3`, `FR-Spec`, NVIDIA): [`CREDITS.md`](CREDITS.md)
