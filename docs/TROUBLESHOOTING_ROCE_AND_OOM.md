# Troubleshooting Dual DGX Spark RoCE, Unified Memory & MTP Stability

Battle-tested fixes from Phases 1–17.1 across dual NVIDIA DGX Sparks (`2x GB10`, `256 GiB` unified LPDDR5x, `200 Gb/s` ConnectX-7 RoCE):

## 1. ConnectX-7 RoCE GID Index & MTU Mismatch
- **Symptom:** Rank 1 fails handshake or stalls on first collective (`TF_TP_PORT=29620`).
- **Fix:**
  1. Confirm both Sparks use matching `MTU 4096` (`ip link show`) and the exact RoCEv2 IPv4 GID index (`show_gids`, typically `TF_RDMA_GID_INDEX=3` on DGX OS).
  2. Bind only active ConnectX-7 devices in `TF_RDMA_DEVICES` (e.g., `rocep1s0f1,roceP2p1s0f1`) and verify `ulimit -l unlimited` inside both containers (`memlock: -1`).

## 2. Unified RAM Pagecache Pressure Before 972K Context Runs
- **Symptom:** `free -h` shows low `available` RAM after copying 95 GB shards, risking OOM during `1M`-token KV allocation (`972K` Needle).
- **Fix:** Drop Linux pagecache cleanly on both Sparks before launching long-context tests:
  ```bash
  sync && echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
  ```
  With `EAQ-2.16` + `Attn3b`, each Spark retains **14–18 GiB free unified RAM** even after a full `972K`-token prefill.

## 3. Protecting MTP Tap Layers (`L37..39`)
- **Symptom:** Setting `TF_DS_COAL4_HI=38` degrades open prose (`Maritime` drops `-3.5 tok/s`) because DeepSeek-V4.1-Flash's 3-layer MTP drafter taps late hidden states (`L37..39`).
- **Fix:** Keep `TF_DS_COAL4_LO=2` and `TF_DS_COAL4_HI=36` (default in `profiles/t7-default-balanced.env`) so `L0, L1, L37, L38, L39` stay at `Coal3`.

## 4. Target HeadFast Break-Even (`TF_DS_TARGET_HEAD_FAST`)
- When drafting with full-vocab `HeadK4` (`TF_DS_DRAFT_HEAD_MODE=3`), dual-precision target head fast-path only breaks even when fallback rate $p_{\mathrm{fb}} < 33.3\%$. Default `t7-default-balanced.env` sets `TF_DS_TARGET_HEAD_FAST=0` (exact `6.0-bpw` target verification) for peak prose/JSON quality and speed.

## 5. `TFDSRK01` / `int16` Footer When Building `Attn3b` on `Mia-EAQ-v1.1-1017`
- **Symptom:** `Attn3b` overlay fails to load or drops Raft/code speed on `1017` shards because `Mia-EAQ-v1.1-1017` stores sparse-attention indexer layers (`2, 8, 14, 20, 24, 28, 32, 36`) at source `BF16` precision with a `TFDSRK01` `int16` footer layout.
- **Fix:** Ensure `TF_DS_P16_DIR` points to the `1017`-matched overlay directory (`/hostcal/p16_1017`) and `TF_DS_MARKOV_L2_DIR` points to `/hostcal/compass_1017` (already configured in `profiles/mia1017-agentic-code.env`).

## 6. Verifying Zero Kernel Xids After Long Runs
```bash
journalctl -k --since="-30min" --no-pager | grep -iE "NVRM: Xid|Out of memory" || echo "0 Xids / 0 OOMs"
```
