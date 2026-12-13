# Clean-Room Dual DGX Spark Playbook: `DeepSeek-V4.1-Flash` at `1,000+ GB/s` Effective Bandwidth (`dgx-spark-dsv41-1000gbs-recipe`)

**BeastLlama v2 (Phase 17.1) · Built by Robert Hattala ([@Beast_Llama_](https://x.com/Beast_Llama_) / [Random Llama Software, LLC](https://randomllama.dev))**

> **Which repo is this?** This is the **clean-room setup playbook** (scripts, Docker Compose templates, and profile presets for 2x DGX Sparks, supporting both `Mia-1017` default and `pre-1017` profiles). Want the 15-page whitepaper, proofs, and standalone CUDA kernels? See **[`spark-1000gbs-moe`](https://github.com/random-llama/spark-1000gbs-moe)**.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Core Kernels & Whitepaper](https://img.shields.io/badge/Core_Paper-spark--1000gbs--moe-1B365D.svg)](https://github.com/random-llama/spark-1000gbs-moe)
[![HF Calibration Artifacts](https://img.shields.io/badge/HF_Artifacts-DeepSeek--V4.1--Flash--EAQ216-008080.svg)](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-EAQ216-HotBP-TP2)
[![ReceiptBench Verified](https://img.shields.io/badge/ReceiptBench-2x_Harness--valid-D97706.svg)](https://receiptbench.dev/compare?a=c849587b-a8e8-435c-9eb6-d2122078442e&b=bcaa79a4-d745-4582-9a17-88d3e8607397)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25069232-1B365D.svg)](https://doi.org/10.5281/zenodo.25069232)

Clean-room deployment playbook modeled on [`NVIDIA/dgx-spark-playbooks`](https://github.com/NVIDIA/dgx-spark-playbooks) for deploying **DeepSeek-V4.1-Flash (552B Sparse MoE, 1M context pool)** across **2x NVIDIA DGX Spark (`2x GB10`, `256 GiB` unified LPDDR5x, `200 Gb/s` ConnectX-7 RoCE, `TP=2`)** with our Phase 17.1 `EAQ-2.16 + HotBP=3 + Coal4(2..36) + Attn3b + HeadK4 + FP8 Prefill Shadow` stack. ("Effective bandwidth" = `7.752 GB/token x tok/s` from avoided DRAM reads; physical LPDDR5x wire bandwidth remains `546 GB/s`.)

> **Clean-Room & Prerequisites Policy:** This repo is **not** a one-click container drop-in. It ships Apache-2.0 deployment scripts, Docker Compose templates, and profile presets only. Operators provide passwordless SSH between `spark-1` and `spark-2`, upstream MIT base weights (`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1.1-2.9-bpw` `aee640e2` or `Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-3.0bpw` `c5534b90`), and a compatible [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`Apache-2.0`) build with our clean-room 26-file Zig+CUDA source patch ([`patches/beastllama_v2_phase17_1_tensorfold_dsv41.patch`](https://github.com/random-llama/spark-1000gbs-moe/tree/main/patches)) applied (pre-built binary images are not redistributed here). See [`CREDITS.md`](CREDITS.md).

---

## v1.1.0 Update — Phase 18.3 (`P18.3` Adaptive + 64 Hot Shadows + `Coal5` + 2-Stage Thinking Closer)

`v1.1.0` adds three new profiles (`profiles/p18-speed-fidelity.env`, `profiles/p18-strict-exact.env`, `profiles/p18-128-32.env`), full **43-key `TF_*` passthrough** in `compose/docker-compose.spark{1,2}.yml`, and a parameterized `--rank 0|1|both` `scripts/02_fetch_and_build_tp2.sh` builder.

| Phase 18.3 Verified Metric (`2x DGX Spark`, `1M` Context, `0` Xids, `0` Skipped SSE) | Frozen `P17.1 T7` | **`P18.3` Promoted (`p18-speed-fidelity.env`)** | Delta |
|---|---:|---:|---:|
| **Teacher-Forced NLL (`short` ABBA)** | `0.90267` | **`0.84411`** (`5.0-bpw Attn` + adaptive 3b) | **`-0.05856` nats** |
| **SparkModelBench Overall NLL (`54,957` tok / `32K` long)** | — | **`0.90014`** (`0.58023` 32K, `0` non-finite) | **Full `32K` `/v1/completions`** |
| **RigMark Decode Gates (`PROSE` / `CODE` / `STRUCTURED`)** | `11/15` | **`15/15 PASS`** (`56.9` / `84.6` / `112.1`) | **`+4` gates (2-stage think closer)** |
| **2-Hop Needles (`16K`–`128K`)** | `23/24` | **`24/24` (`100%`)** | **`+1` needle** |
| **Staggered C4 Wall Time (`4x16K`)** | `51.47 s` | **`42.08 s`** | **`-18.2%` faster** |
| **200-Req `C8` p95 Cold TTFT (Packed Short Prefill)** | `1,316 ms` | **`684–819 ms`** | **`-38%` to `-48%` faster** |
| **Prefix Replay (`32K` / `262K`)** | `0.90–2.37 s` | **`0.35 s` (`93,716 tok/s`) / `0.46 s` (`564,555 tok/s`)** | **`36x–232x` speedup** |
| **Local ReceiptBench v0.3.0 (`36/36 PASS`, `calibrated`)** | `C4 121.3` (pre-P18.3) | **`C1 65.3` / `C4 150.7 tok/s`** · `Tool-Eval 84.0` | **`+24.2%` `C4` tok/s** |
| **ABBA Steady / Peak `C4` & `C8` (`Coal5` + 64 Hot Shadows)** | `103.0` / `139.1` | **`128.9` (`135.5` pk) / `153.8` (`165.6` pk)** | **`+25.1%` C4 / `+10.6%` C8** |

---

## Hardware & Software Prerequisites

| Requirement | Specification |
|---|---|
| **Nodes** | 2x NVIDIA DGX Spark (`GB10`, `sm_121a`, `128 GiB` unified RAM each) |
| **Interconnect** | Direct-attached or switched `200 Gb/s` ConnectX-7 RoCEv2 (`MTU 4096`, `GID index 3`) |
| **Disk / Cache** | `>= 220 GiB` free per node for base `3.0-bpw` cache + `~95 GiB` `EAQ-2.16` RankCache + `3.7 GiB` overlays |
| **Software** | Docker + NVIDIA Container Toolkit, passwordless SSH `spark-1 -> spark-2`, `python3`, `git`, `huggingface_hub` |

---

## Setup Steps (After Building Compatible Patched Runtime)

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

| Profile (`profiles/*.env`) | Checkpoint (MIT) | Maritime `prose512` | Raft `prose200` | `code200` (`temp=0`) | Peak JSON `384` | Steady `C4` / `C8` | Best For |
|---|---|---:|---:|---:|---:|---:|---|
| **`mia1017-agentic-code`** *(Default)* | `DeepSeek-V4.1-Flash-1017` (`Mia-EAQ-v1.1-1017`) | `77.74 tok/s` | `89.73 tok/s` | **`164.07 tok/s`** | `142.58 tok/s` | `184.3` / `247.6` | Flagship coding & agentic daily driver (`15/15` parity, `127.7` Vision, `76.3` stoch) |
| **`pre1017-max-throughput`** | `DeepSeek-V4.1-Flash` (`c5534b90`) | **`83.42 tok/s`** | **`95.85 tok/s`** | `142.94 tok/s` | **`156.13 tok/s`** | `223.9` / `280.3` | Raw prose/JSON throughput & canonical Phase 11–17 baseline (`972K` Needle PASS) |
| **`pre1017-max-concurrency`** | `DeepSeek-V4.1-Flash` (`c5534b90`) | `79.90 tok/s` | `92.60 tok/s` | `148.50 tok/s` | `153.94 tok/s` | **`233.5`** / **`282.2`** | Heavy multi-agent `C4`/`C8` concurrency (`284.3` C4 pk, `300.1` M3c C8) |

> **Why the two checkpoints split wins:** `Mia-EAQ-v1.1-1017` keeps the sparse-attention indexer path at source precision (`BF16`) across the 8 indexer layers (`2, 8, 14, 20, 24, 28, 32, 36`), trading a small amount of multi-stream `C4`/`C8` DRAM bandwidth for stronger single-stream coding draft acceptance (`164.07 tok/s`, `1,272 GB/s` effective iron) and `15/15` deep parity.

### Self-Submitted Ed25519-Signed Receipts (`receiptbench.dev`, `spark-2x` `TP2`, 28 Bot Checks / 14 Site Rules, `Harness-valid`)

Compare both self-submitted profiles live on **[receiptbench.dev/compare](https://receiptbench.dev/compare?a=c849587b-a8e8-435c-9eb6-d2122078442e&b=bcaa79a4-d745-4582-9a17-88d3e8607397)** (`sparklab` `temp=1.0` anti-cache nonces + `tool-eval-bench` Hard Mode, 0 errors, 0 Xids; awaiting independent second-rig re-runs for `Verified`):

| Profile | Live Receipt | C1 Draftable | C1 Adv. | C4 Agg | C8 Agg | TTFT p50 | Tool-Eval Hard (`no_think` / `think`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`mia1017-agentic-code`** *(Default, `aee640e2`)* | [`bcaa79a4`](https://receiptbench.dev/run/bcaa79a4-d745-4582-9a17-88d3e8607397) | `84.4 tok/s` | `70.0 tok/s` | **`158.0 tok/s`** | **`193.3 tok/s`** | `328 ms` | `82.0%` (`82.0` / `81.0`) |
| **`pre1017-max-throughput`** (`c5534b90`) | [`c849587b`](https://receiptbench.dev/run/c849587b-a8e8-435c-9eb6-d2122078442e) | **`88.4 tok/s`** | **`72.6 tok/s`** | `156.9 tok/s` | `193.2 tok/s` | **`323 ms`** | **`87.0%`** (`87.0` / `81.0`) |

### SparkModelBench Submission (`Enntity/sparkmodelbench`)

- **Pull Request:** https://github.com/Enntity/sparkmodelbench/pull/79 (slug: `deepseek-v41-flash-beastllama-p17-tp2`, first `DeepSeek-V4.1-Flash` entry on SparkModelBench, all 7 lanes, `0` errors, `0` Xids)
- **Decode:** Code **`142.1 tok/s`** · Prose **`96.0 tok/s`** · Structured **`168.3 tok/s`** (`11/15` gates; `code` hit 8K thinking cap on 4/5)
- **Prefill & Prefix Replay:** Cold `2,021–2,354 tok/s` (`8K` → `256K`), warm replay **`0.90–2.37s`** (**`31–60×`** prefix-cache speedup at 64K–256K)
- **2-Hop Needles (16K–128K):** **`23/24` (`95.8%`)**
- **Staggered C4:** **`51.47s`** median wall · **`3.58s`** max gap (`3/3` full streams)
- **Concurrency:** C1 **`97.4`** · C2 **`103.3`** · C4 **`121.5`** · C8 **`161.9 tok/s`** agg
- **RigMark Quality:** **`9/12`** (`go-worker-pool` passed all 4 code checks before hitting the 8,192-token cap on wrap-up)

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
