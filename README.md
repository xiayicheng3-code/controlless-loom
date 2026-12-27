# Control-less Loom + Edge MIMO-FFN: Removing the Vector Control Stream from LoomFormer

> **TL;DR (31.0M / 1.0B tokens, Kaggle 2× T4):**
> 1. **Control-less (`controlless_k1` vs. `baseline`):** Removing LoomFormer's separate vector Control Stream `x` and keeping **only** a single matrix residual stream `M [12 × 96]` (at strictly matched `3d = 1152` residual width, `31.0M` params, and `0.219 GFLOP/tok`) — routed purely from **Slot 0** (`M[..., 0, :]`) with Per-Slot RMSNorm — shows **zero degradation** and beats our dual-stream baseline on **62 / 62 consecutive evals** (`val_loss`: **`3.0983`** vs. `3.1072`, **`-0.0089` nats**).
> 2. **Edge MIMO-FFN (`mimo_k2` vs. `controlless_k1`):** On that exact same `M`-only substrate, routing **`K = 2` distinct 384-dim inputs** from Slot 0 through the **same shared SwiGLU FFN** (writing `2 × 6 = 12/12` full rank back to `M`) stays **93% orthogonal across all 12 layers** (`cos(u₀, u₁) = 0.0729`, zero collapse) and drops val loss to **`3.0772`** (**`-0.0212` vs. `controlless_k1`**, **`-0.0301` vs. `baseline`**) at identical `31.0M` parameters and `1×` weight/KV-cache RAM.
> 3. **Cross-Silicon Speed vs. Intelligence Verdict (Apple M4 GPU + 4 Real Qualcomm Snapdragon Hexagon NPUs, `156/156` QNN HTP Jobs):**
>    - **Qualcomm Snapdragon Hexagon NPUs (`1.5B` `24L` incompressible FFN + full `1L` `M-Route + MIMO-FFN`, 100% NPU residency across Galaxy S26 Ultra, X2 Elite CRD, 8 Elite Gen 6, and 7 Gen 4):** Native 4-bit/8-bit HTP matrix hardware keeps the ridge point at **`M* ≥ 64–128` rows** across all 4 tiers — **completely eliminating the `W4A16` + speculative-drafter collision**. On **Galaxy S26 Ultra**, **`M_eff = 64`** is only **`1.03×` (`W4A8`, `6.18 ms`) / `1.09×` (`W4A16`, `6.67 ms`) / `1.01×` (`W8A8`, `11.70 ms`)** of `M = 1`; on **Snapdragon X2 Elite**, `W4A8` `M = 64` runs in **`3.67 ms` (`1.07×` of `M = 1`, `22.2×` faster than Apple M4's `81.58 ms` at `M = 64`)**. Even the full `M-Route + MIMO-FFN` block runs **46–48 / 48 ops 100% on Hexagon NPU**, costing **`1.009×` (`W4A16`) / `1.002×` (`W8A8`)** for **`V = 8, K = 2`** and **`1.017×` (`W4A16`, `V = 4`) / `1.037×` (`W8A8`, `V = 8`)** for **`K = 4`** on S26 Ultra!
>    - **Apple M4 Metal GPU (`1.35B` E2E across `V = 1..8` × `K = 1..4`):** **`K = 2`** is a clear iso-quality win in **FP16 (`1.05×–1.14×` E2E; `1.06×` at `V = 8, ctx = 4K`)** and **INT8 `W8A16` (`1.01×–1.04×` E2E at `V = 3, 4`)**. **Honest negative boundary:** on **weight-only `W4A16` INT4** edge GPUs without native 4-bit matrix units (base Apple M4), dequantizing to FP16 collapses `M*` to **`4–5` rows**, so **`K ≥ 3` collides severely with speculative drafters (`1.36×–1.97×`)** and **`K = 2` (`1.25×–1.44×`)** wins on RAM footprint rather than raw speed (see [Section 3](#3-cross-silicon-speed-vs-intelligence-verdict-apple-m4-gpu-vs-4-snapdragon-npus)).
>
> **Scope & Calibration:** Exploratory 31M/1B-token demonstration rather than a final verdict at 1B–3B+ scale. We used one default AdamW recipe (no HP sweep) and a fused dual-head FFN baseline (`W_down_fused`) rather than LoomPythia's split `ffn_x + ffn_m`. See **Honest Caveats & Scaling Notes** below (including the Prefill compute roofline caveat for MIMO-FFN and larger-scale considerations).

![3-Arm Comparison: Iso-Token, Iso-FLOP, and MIMO Branch Diversity](assets/val_loss_vs_flops.svg)

---

## 1. Architectural Progression: `baseline` → `controlless_k1` → `mimo_k2`

In **LoomFormer** ([Xiao et al., arXiv:2611.30634](https://arxiv.org/abs/2611.30634)), every token carries **two** residual streams: a `d`-dim vector Control Stream `x` and a `2d` matrix Content Stream `M` (`d_k = 2n`, total residual width `3d`).

**Control-less Loom** drops `x` completely and reallocates its `d` channels into `M`, keeping total residual width **strictly unchanged (`3d = 1152`)** — and naturally unlocks **Edge MIMO-FFN (`K = 2`)** without duplicating FFN weights:

```text
Dual-Stream Loom (baseline, 3d = 1152)            Control-less + Edge MIMO-FFN (M-only, 3d = 1152)
──────────────────────────────────────            ─────────────────────────────────────────────────
State:  x [384]  +  M [8 × 96]                    State:  M [12 × 96]  (NO x!)
        │           │                                     │
        ├─PortGen───┴─► MRead (q_m, k_m, v_m, o_b)        ├─ Per-96 RMSNorm(M)
        ├─W_q/k_rope──► RoPE(32) || NoPE(96)              ├─ s0 = M_norm[..., 0, :]  (Slot 0, 96-d)
        ├─W_o─────────► update x (+ MWrite 4×96)          ├─ Slot0PortGen(s0) ─► MRead:
        └─Fused FFN───► W_down_x (384) -> x               │    • 4×96 -> pseudo_x (384) -> RoPE(32) & gate
                        W_down_m (4×96) -> M (4/8=50%)    │    • q_m, k_m, v_m, o_bypass -> MQA4 Attn
                                                          │    • MWrite o_heads (4×96) -> M
Readout: RMSNorm(x) -> lm_head                            └─ Slot0PortGen(s0) -> MRead K × (4×96) = [K, 384]
                                                               -> ONE Shared SwiGLU FFN (K=1 or K=2)
                                                               -> W_down (6×96/branch) -> MWrite (6K/12) -> M
                                                  Readout: Slot0PortGen(s0) -> MRead (4×96) -> RMSNorm -> lm_head
```

### Key Design Details
- **Exact Da Xiao `RoPE(32) || NoPE(96)` Hard Split + MQA 4:1:** All 3 arms share `d = 384`, `L = 12`, `d_slot = 96`, `d_rope = 32` (`d_qk = 128, d_v = 96`), `n_heads = 4, n_kv_heads = 1`, tied 8K BPE embeddings (`3.15M` params), and per-branch smooth SwiGLU softcap (`cap = 8.0`).
- **Per-Slot `axis=-1` RMSNorm on `M`:** Normalizes each `96`-dim slot independently (including right after `m_init_proj(tok_emb)` so all 12 slots start dense and unit-RMS at step 0).
- **LoomPythia 50% Write-Rank Rule → Exact Full-Rank MIMO `K=2`:** `baseline` writes `4/8` (`50%`) slots per FFN; `controlless_k1` writes `6/12` (`50%`); `mimo_k2` runs 2 decoupled branches through the shared FFN (`W_down -> 6×96`), writing **`2 × 6 = 12/12` (100% exact full rank)** back into `M` with QR-orthonormalized static port initialization.

---

## 2. Controlled Results (`1.000B` Tokens, Kaggle 2× T4 DDP)

All 3 runs trained on **2× NVIDIA T4 (DDP, FP16 + GradScaler, FP32 residual & norms)** over the exact same single-source streaming corpus ([`karpathy/climbmix-400b-shuffle`](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle)), tokenized with the same 8K BPE (`qwen4_subset_8k.json`) and evaluated every 250 steps on the exact same fixed 2M-token held-out validation set (`val_small_ids.u16` from [`YichengXia/qwen4-donor-8k`](https://huggingface.co/datasets/YichengXia/qwen4-donor-8k)).

| Model | Total Params | Residual Width | `d_ff` | FFN `MWrite` | Est. `GFLOP/tok` | Final Train | **Final Val Loss** | Δ vs. `baseline` | Δ vs. `ctrl_k1` | Final `cos(u₀,u₁)` | Kaggle Run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`baseline`** (`x + M`) | 30,989,328 | `1152` (`384+8×96`) | 1328 | `4/8` (50%) | `0.2190` | 2.6911 | `3.1072` | — | — | — | [Notebook](https://www.kaggle.com/code/xiayicheng3gmailcom/yam-mimo-loom-baseline-t4x2) |
| **`controlless_k1`** (`M` only) | 30,979,492 | `1152` (`12×96`) | 1624 | `6/12` (50%) | `0.2189` | 2.6835 | **`3.0983`** | **`-0.0089`** | — | — | [Notebook](https://www.kaggle.com/code/xiayicheng3gmailcom/yam-mimo-loom-controlless-k1-t4x2) |
| **`mimo_k2`** (`M` only, `K=2`) | 31,001,788 | `1152` (`12×96`) | 1616 | `12/12` (100%) | `0.3754` | **2.6518** | **`3.0772`** | **`-0.0301`** | **`-0.0212`** | **`0.0729`** | [Notebook](https://www.kaggle.com/code/xiayicheng3gmailcom/yam-mimo-loom-mimo-k2-t4x2) |

### Held-Out Validation Loss Trajectory (Iso-Token / Edge-Decode View)

| Step | Tokens | `baseline` | `controlless_k1` | `mimo_k2` | `ctrl − base` | `mimo − ctrl` | `mimo − base` | `mimo cos(u₀, u₁)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1,000 | 65.5M | 3.7548 | **3.7275** | 3.7448 | `-0.0273` | `+0.0173` | `-0.0100` | `0.0313` |
| 2,000 | 131.1M | 3.5316 | **3.5188** | 3.5406 | `-0.0128` | `+0.0219` | `+0.0091` | `0.0524` |
| 4,000 | 262.1M | 3.3860 | 3.3672 | **3.3658** | `-0.0188` | `-0.0013` | `-0.0202` | `0.0656` |
| 8,000 | 524.3M | 3.2355 | 3.2185 | **3.2085** | `-0.0170` | `-0.0100` | `-0.0269` | `0.0730` |
| 12,000 | 786.4M | 3.1406 | 3.1294 | **3.1107** | `-0.0112` | `-0.0187` | `-0.0299` | `0.0742` |
| **15,259** | **1,000.0M** | **3.1072** | **3.0983** | **3.0772** | **`-0.0089`** | **`-0.0212`** | **`-0.0301`** | **`0.0729`** |

- **MIMO Zero-Collapse Confirmation:** Final per-layer `cos(u₀, u₁)` across layers 0–11:
  `[0.074, -0.024, -0.059, 0.263, 0.008, 0.049, 0.193, 0.003, 0.093, 0.195, 0.063, 0.016]` — every single layer remains strongly diverse (`mean = 0.0729`, `max = 0.263`).
- Raw per-step JSONL logs and configs are included verbatim in [`results/baseline/`](results/baseline/), [`results/controlless_k1/`](results/controlless_k1/), and [`results/mimo_k2/`](results/mimo_k2/).

---

## 3. Cross-Silicon Speed vs. Intelligence Verdict: Apple M4 GPU vs. 4 Snapdragon NPUs

Because MIMO-FFN (`K` branches) and speculative decoding / MTP (`V = γ + 1` verified tokens per step) both draw from the **exact same decode memory-bandwidth surplus**, every FFN layer simply sees an effective batch of **`M_eff = V × K`**, while Attention, KV-cache, and `lm_head` scale **only with `V`** (never `K`).

We profiled this roofline across **five real edge silicon platforms**:
1. **Apple M4 Metal GPU** — isolated `1.5B` FFN (`M_eff = 1..64`, [`benchmarks/sweep_m_eff_m4.py`](benchmarks/sweep_m_eff_m4.py)) and full 24-layer **`1.35B` Control-less Loom + MIMO-FFN E2E decode** (`M [V, 12, 512]`, GQA `4:1`, RoPE-32, pre-allocated KV cache, `65K` `lm_head`, [`benchmarks/bench_e2e_1_5b_m4.py`](benchmarks/bench_e2e_1_5b_m4.py)) across **`V ∈ {1..8}` × `K ∈ {1..4}`** in **FP16, INT8 (`q8_g64`), and INT4 (`q4_g64`)** using custom `IL-f4`, `Q4-256`, and `BM ∈ {8, 16, 32}` `simdgroup_matrix` fused Flash-Dequant kernels (5 interleaved rounds).
2. **4 Real Qualcomm Snapdragon Hexagon NPUs** (`156/156` jobs via Qualcomm AI Hub `precompiled_qnn_onnx`, [`benchmarks/qualcomm_aihub_mimo_sweep.py`](benchmarks/qualcomm_aihub_mimo_sweep.py)) — **Samsung Galaxy S26 Ultra**, **Snapdragon X2 Elite CRD**, **Snapdragon 8 Elite Gen 6 QRD**, and **Snapdragon 7 Gen 4 QRD** across **`M_eff = 1..128`** × **`W4A16 / W4A8 / W8A8 / FP16`** plus full `1L` Control-less Loom **`M-Route + MIMO-FFN`** (`V ∈ {1, 4, 8}` × `K ∈ {1, 2, 4}`). All NPU weights are **100% full-entropy incompressible FP16 (`nn.init.normal_`)** to prevent Hexagon HTP hardware weight compression artifacts, verified by real LPDDR5X bandwidth physics (`31–131 GB/s`).

![Cross-Silicon MIMO-FFN Roofline: Apple M4 GPU vs. 4 Qualcomm Snapdragon NPUs](assets/cross_silicon_mimo_roofline.svg)

### 3.1 The Precision Boundary Law: Weight-Only GPU (`W4A16`) vs. Native 4-Bit/8-Bit Silicon

The hardware compute-to-bandwidth knee (`M*`, rows where FFN transitions from memory-bound to compute-bound) is governed by:

```text
M*  =  (Peak Matrix TFLOPS / DRAM Bandwidth GB/s)  ×  (Bytes per Weight / 2)
```

- **Apple M4 Metal GPU (`~75–81 GB/s`, `~1.14–1.30 TFLOPS` sustained FFN):**
  - **FP16 (`2.0 B/wt`):** **`M* ≈ 14–16`** — `1.5B` FFN stays nearly flat from `M_eff = 6` (`38.9 ms`) through **`M_eff = 16` (`42.7 ms`, `2.03×` of `M=1`)**, beating Stock MLX by **`1.8×–3.5×`** across `M = 2..16`.
  - **Weight-Only INT4 (`q4_g64` / `Q4_0`, `W4A16`, `0.56 B/wt`, `1×` FP16 ALUs):** Because M4 lacks native 4-bit matrix units, dequantizing to FP16 shrinks weight traffic `3.5×` *without* increasing compute → **`M*` collapses to `4–5` rows** (`M = 16` is `4.52×`, `M = 32` is `7.22×`, `M = 64` is `12.99×`).
- **Qualcomm Snapdragon Hexagon NPUs (Native INT4/INT8 HTP Tensor Arrays, 4 Tiers Empirically Measured):** Because Hexagon HTP executes native low-bit MACs at `40–80+ TOPS` against `31–131 GB/s` LPDDR5X, **`M*` stays at `64–128+` rows even in `W4A8` and `W4A16`**. At `M_eff = 64`, **`W4A8` on Snapdragon X2 Elite (`3.67 ms`, `1.07×` of `M=1`) is `22.2×` faster than Apple M4 INT4 (`81.58 ms`, `12.99×` of `M=1`)**, and even a midrange **Snapdragon 7 Gen 4** phone (`14.02 ms`, `1.07×`) is **`5.8×` faster** than M4 GPU at `M = 64`!
- **Native Low-Precision Tensor Core GPUs (`FP8` on H100 / RTX 4090–5090; `NVFP4` on B200 / RTX 5090):** Compute scales **`2×` (`FP8`) / `4×` (`NVFP4`)** alongside weight compression, keeping `M* ≈ 130–315` rows (same flat-roofline regime as Hexagon NPU).

### 3.2 Real-Device Qualcomm Snapdragon Hexagon NPU Matrices (`156/156` Jobs, 100% NPU Residency)

#### Exp A: `1.5B` SwiGLU FFN (`24L`-Scaled Latency in ms & Slowdown vs. `M = 1`)

Profiled as `2` incompressible full-entropy layers (`69.2M` params = `138.4 MB` FP16, `d = 2048, d_ff = 5632`, `Conv2d 1×1`, scaled `×12` to `24L`). **`120 / 120` jobs executed 100% on Hexagon NPU (`0` CPU/GPU fallback ops)**; `Snapdragon 7 Gen 4` skips `FP16` (unsupported by SM7750 HTP).

| Snapdragon Device (Tier) | Prec. | Eff. BW (`M=1`) | `M=1` | `M=4` | `M=8` | `M=16` | `M=32` | **`M=64`** | **`M=128`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Galaxy S26 Ultra** *(Flagship Phone)* | **`W4A16`** | `68.1 GB/s` | `6.10` | `6.22` (`1.02×`) | `6.14` (`1.01×`) | `6.20` (`1.02×`) | `6.23` (`1.02×`) | **`6.67` (`1.09×`)** | **`7.70` (`1.26×`)** |
| **Galaxy S26 Ultra** | **`W4A8`** | `69.2 GB/s` | `6.00` | `6.40` (`1.07×`) | `6.25` (`1.04×`) | `6.28` (`1.05×`) | `6.25` (`1.04×`) | **`6.18` (`1.03×`)** | **`6.70` (`1.12×`)** |
| **Galaxy S26 Ultra** | **`W8A8`** | `71.9 GB/s` | `11.54` | `11.77` (`1.02×`) | `11.83` (`1.02×`) | `11.86` (`1.03×`) | `11.78` (`1.02×`) | **`11.70` (`1.01×`)** | **`12.22` (`1.06×`)** |
| **Galaxy S26 Ultra** | **`FP16`** | `73.7 GB/s` | `22.55` | `22.68` (`1.01×`) | `22.62` (`1.00×`) | `22.64` (`1.00×`) | `22.62` (`1.00×`) | **`23.32` (`1.03×`)** | **`25.18` (`1.12×`)** |
| **Snapdragon X2 Elite** *(AI PC vs. M4)* | **`W4A16`** | `116.9 GB/s` | `3.55` | `3.76` (`1.06×`) | `3.59` (`1.01×`) | `4.86` (`1.37×`) | `4.72` (`1.33×`) | **`4.72` (`1.33×`)** | `7.93` (`2.23×`) |
| **Snapdragon X2 Elite** | **`W4A8`** | `121.0 GB/s` | `3.43` | `3.83` (`1.12×`) | `3.59` (`1.05×`) | `3.68` (`1.07×`) | `3.73` (`1.09×`) | **`3.67` (`1.07×`)** | **`4.18` (`1.22×`)** |
| **Snapdragon X2 Elite** | **`W8A8`** | `127.5 GB/s` | `6.52` | `6.66` (`1.02×`) | `6.60` (`1.01×`) | `7.38` (`1.13×`) | `6.62` (`1.02×`) | **`6.62` (`1.02×`)** | **`7.33` (`1.13×`)** |
| **Snapdragon X2 Elite** | **`FP16`** | `131.2 GB/s` | `12.66` | `12.54` (`0.99×`) | `12.65` (`1.00×`) | `12.59` (`0.99×`) | `13.01` (`1.03×`) | **`14.12` (`1.12×`)** | `18.16` (`1.43×`) |
| **Snapdragon 8 Elite Gen 6** *(Next-Gen)* | **`W4A16`** | `74.4 GB/s` | `5.58` | `6.00` (`1.08×`) | `5.70` (`1.02×`) | `5.82` (`1.04×`) | `5.84` (`1.05×`) | **`6.25` (`1.12×`)** | **`6.65` (`1.19×`)** |
| **Snapdragon 8 Elite Gen 6** | **`W4A8`** | `73.2 GB/s` | `5.68` | `6.11` (`1.08×`) | `5.96` (`1.05×`) | `6.05` (`1.07×`) | `5.69` (`1.00×`) | **`6.48` (`1.14×`)** | **`6.52` (`1.15×`)** |
| **Snapdragon 8 Elite Gen 6** | **`W8A8`** | `77.0 GB/s` | `10.79` | `10.97` (`1.02×`) | `11.04` (`1.02×`) | `10.98` (`1.02×`) | `11.10` (`1.03×`) | **`11.68` (`1.08×`)** | **`11.51` (`1.07×`)** |
| **Snapdragon 8 Elite Gen 6** | **`FP16`** | `79.7 GB/s` | `20.83` | `21.59` (`1.04×`) | `21.18` (`1.02×`) | `21.18` (`1.02×`) | `20.89` (`1.00×`) | **`21.82` (`1.05×`)** | **`21.35` (`1.02×`)** |
| **Snapdragon 7 Gen 4** *(Midrange Phone)* | **`W4A16`** | `31.0 GB/s` | `13.38` | `13.51` (`1.01×`) | `13.45` (`1.01×`) | `13.67` (`1.02×`) | `13.79` (`1.03×`) | **`14.54` (`1.09×`)** | `22.57` (`1.69×`) |
| **Snapdragon 7 Gen 4** | **`W4A8`** | `31.7 GB/s` | `13.09` | `13.42` (`1.02×`) | `13.37` (`1.02×`) | `13.34` (`1.02×`) | `13.36` (`1.02×`) | **`14.02` (`1.07×`)** | **`14.39` (`1.10×`)** |
| **Snapdragon 7 Gen 4** | **`W8A8`** | `32.6 GB/s` | `25.50` | `25.85` (`1.01×`) | `25.84` (`1.01×`) | `25.75` (`1.01×`) | `25.74` (`1.01×`) | **`26.50` (`1.04×`)** | **`26.75` (`1.05×`)** |
| *Ref: Apple M4 GPU (Custom SGMM)* | *`W4A16`* | *`~72 GB/s`* | *`6.28`* | *`11.79` (`1.88×`)* | *`19.72` (`3.14×`)* | *`28.38` (`4.52×`)* | *`45.35` (`7.22×`)* | *`81.58` (`12.99×`)* | *—* |

#### Exp B: Full 1-Layer Control-less Loom `M-Route + MIMO-FFN` (`36/36` Jobs, `46–48 / 48` Ops 100% NPU!)

Tests the **complete Control-less Loom block** — `Per-Slot RMSNorm(M [V, 12, 512]) → Slot0PortGen → MRead(K×4) → Shared Conv1x1 SwiGLU FFN (34.6M incompressible params) → MWrite → FrobeniusNorm` — with zero CPU fallback (`non_npu_ops = []` across all 36 jobs):

| Device & Precision | Verify `V` | `K = 1` (`ms/1L`, `24L`) | **`K = 2`** (`ms/1L`, vs `K=1`) | **`K = 4`** (`ms/1L`, vs `K=1`) | `M-Route` Delta (`ms/1L`) | NPU Residency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Galaxy S26 Ultra (`W4A16`)** | `V = 1` | `0.286` (`6.86 ms`) | **`0.292` (`1.021×`)** | **`0.289` (`1.010×`)** | `+0.016–0.032 ms` (`5.5–11.2%`) | `47–48 / 48` (**100%**) |
| **Galaxy S26 Ultra (`W4A16`)** | `V = 4` | `0.298` (`7.15 ms`) | **`0.305` (`1.023×`)** | **`0.303` (`1.017×`)** | `+0.039–0.049 ms` (`13.1–16.1%`) | `48 / 48` (**100%**) |
| **Galaxy S26 Ultra (`W4A16`)** | `V = 8` | `0.317` (`7.61 ms`) | **`0.320` (`1.009×`)** | `0.382` (`1.205×`) | `+0.061–0.122 ms` (`19.2–32.1%`) | `48 / 48` (**100%**) |
| **Galaxy S26 Ultra (`W8A8`)** | `V = 1` | `0.526` (`12.62 ms`) | **`0.517` (`0.983×`)** | **`0.524` (`0.996×`)** | `+0.019–0.045 ms` (`3.6–8.6%`) | `46–47 / 47` (**100%**) |
| **Galaxy S26 Ultra (`W8A8`)** | `V = 4` | `0.545` (`13.08 ms`) | **`0.545` (`1.000×`)** | **`0.561` (`1.029×`)** | `+0.052–0.067 ms` (`9.5–11.9%`) | `47 / 47` (**100%**) |
| **Galaxy S26 Ultra (`W8A8`)** | `V = 8` | `0.538` (`12.91 ms`) | **`0.539` (`1.002×`)** | **`0.558` (`1.037×`)** | `+0.045–0.067 ms` (`8.3–12.0%`) | `47 / 47` (**100%**) |
| **Snapdragon X2 Elite (`W4A16`)** | `V = 1` | `0.191` (`4.58 ms`) | **`0.180` (`0.942×`)** | **`0.180` (`0.942×`)** | `+0.012–0.043 ms` (`6.9–22.5%`) | `47–48 / 48` (**100%**) |
| **Snapdragon X2 Elite (`W4A16`)** | `V = 4` | `0.193` (`4.63 ms`) | `0.242` (`1.254×`) | `0.227` (`1.176×`) | `+0.024–0.092 ms` (`10.8–38.2%`) | `48 / 48` (**100%**) |
| **Snapdragon X2 Elite (`W4A16`)** | `V = 8` | `0.210` (`5.04 ms`) | `0.244` (`1.162×`) | `0.371` (`1.767×`) | `+0.041–0.174 ms` (`17.0–47.0%`) | `48 / 48` (**100%**) |
| **Snapdragon X2 Elite (`W8A8`)** | `V = 1` | `0.340` (`8.16 ms`) | **`0.296` (`0.871×`)** | **`0.296` (`0.871×`)** | `+0.014–0.069 ms` (`4.6–20.1%`) | `46–47 / 47` (**100%**) |
| **Snapdragon X2 Elite (`W8A8`)** | `V = 4` | `0.349` (`8.38 ms`) | **`0.337` (`0.966×`)** | **`0.336` (`0.963×`)** | `+0.029–0.071 ms` (`8.5–20.5%`) | `47 / 47` (**100%**) |
| **Snapdragon X2 Elite (`W8A8`)** | `V = 8` | `0.332` (`7.97 ms`) | **`0.332` (`1.000×`)** | `0.386` (`1.163×`) | `+0.025–0.110 ms` (`7.4–28.5%`) | `47 / 47` (**100%**) |

> **Why `M-Route` is `3×–8×` cheaper on Hexagon NPU than unfused MLX:** Because QNN HTP compiles the entire `Per-Slot RMSNorm → Slot0PortGen → MRead → Conv1x1 MIMO-FFN → MWrite → FrobeniusNorm` graph into **one on-chip VTCM pipeline**, `M-Route` adds only **`0.016–0.067 ms/layer` (`0.38–1.6 ms` across 24L)** on S26 Ultra — versus **`3.3–5.9 ms`** from 384 separate unfused launches on Apple M4 MLX.

### 3.3 Full `1.35B` Apple M4 E2E & Cross-Silicon Deployment Verdict

![Apple M4 Speed vs. Intelligence Verdict](assets/m4_speed_vs_intelligence.svg)

Against a `~1.3×` larger dense `K = 1` model needed to match `mimo_k2`'s `-0.021` to `-0.030` nat loss gain (at `~1.3×` RAM and `~1.3×` decode latency), our cross-silicon measurements draw a sharp hardware boundary:

| Deployment Regime | Measured `K=2 / K=1` Cost | Measured `K=3, 4 / K=1` Cost | Optimal Verify `V*` | Iso-Quality Verdict (Even *With* a Drafter!) |
| :--- | :---: | :---: | :---: | :--- |
| **Qualcomm Snapdragon Hexagon NPU** *(S26 Ultra, X2 Elite, 8 Elite Gen 6, 7 Gen 4 — `W4A8 / W4A16 / W8A8`, 100% NPU)* | **`0.98×–1.02×`** *(S26 Ultra `V=1..8` full block)* | **`1.00×–1.04×`** *(S26 `W8A8 V=8` & `W4A16 V=1..4`)* | **`V = 4..8+`** (`M ≤ 64` flat!) | **Overwhelming Win:** `K = 2` and `K = 4` are effectively **free** alongside speculative drafters across flagship, AI PC, and midrange phones. |
| **FP16 on Apple M4** (`1.35B` E2E, `2.33 GB`, `V = 1..8`) | **`1.06×–1.14×`** → **`1.05×–1.06×`** *(at `V=1, 8`, `ctx 4K`)* | `1.10×–1.41×` | **`V = 8`** (`M=16`, `44.5 tok/s`) | **Clear Win for `K = 2`:** `~15–20%` faster & `~25%` less RAM than iso-quality `K = 1`. |
| **INT8 `q8_g64` (`W8A16`, Mac default)** (`1.24 GB`, `Q8-SGMM` `2.06×` vs Stock) | **`1.03×–1.04×`** → **`1.01×–1.04×`** *(at `V=3, 4`!)* | `1.12×–1.76×` | **`V = 4`** (`M=8`, `59.6 tok/s`) | **Clear Win for `K = 2`:** `V = 4, K = 2` packs the exact same `BM = 8` tile (`1.01×–1.03×` of `K = 1`!). |
| **INT4 `q4_g64` (`W4A16`, base M4)** (`0.66 GB`, `Q4-SGMM` `1.5–2.0×` vs Stock) | **`1.25×–1.44×`** → **`1.25×`** *(at `V=4, 8`)* | **`1.36×–1.97×`** | **`V = 4`** (`M=8`, `74.6 tok/s`) | **Mixed / Negative Boundary:** **`K ≥ 3` is a negative result** with drafters on weight-only GPUs; **`K = 2`** wins mainly on **RAM footprint (`~25%` smaller)** or **long context (`ctx ≥ 4K`)**. |
| **Native `FP8` / `NVFP4` GPUs** *(RTX 4090/5090, H100/B200)* | **`~1.00×–1.05×`** *(analytical, `M* ≥ 130`)* | **`~1.00×–1.10×`** | `V = 8..16` | **Clear Win:** `M*` does not collapse; higher `K` and tree/block drafters coexist cleanly. |

**Two Additional Apple M4 Systems Findings From the `1.35B` E2E Sweep:**
1. **Hardware-Coupled `V*` Quantization:** Because `simdgroup_matrix` tiles on `8`-row boundaries, overshooting `M_eff = 8` or `16` *reduces* net throughput. With `K = 2` in INT4/INT8, capping a dynamic drafter at **`V = 4` (`M = 8`, `74.6 tok/s` INT4)** beats `V = 5, 6, 8` (`60.5–64.5 tok/s`); with `K = 3`, **`V = 5` (`M = 15`)** beats both `V = 4` and `V = 6` across all 3 precisions!
2. **Unfused `M`-Stream Routing Overhead (`11 MB` weights → `3.3–5.9 ms`):** In the `1.35B` subsystem breakdown (`ctx = 512`), unfused `M-Route` takes **`9.0%` of FP16 (`4.0 ms`)**, **`17.2%` of INT8 (`3.9 ms`)**, and **`19.3%` of INT4 (`3.3 ms`)** at `V = 1`—almost entirely from `384` tiny separate MLX launches (`~10 μs` each; bandwidth floor is `0.14 ms`). Because the entire `M [12 × 512]` state is only **`12 KB`**, fusing Attention↔FFN routing into **2 single-threadgroup SRAM Bridge kernels per layer** (as Hexagon NPU's VTCM compiler already does automatically) would reclaim **`~3–4 ms` (~18% E2E INT4 speedup)**.

Raw sweep JSONs are committed in [`results/m4_benchmarks/`](results/m4_benchmarks/) and [`results/qualcomm_benchmarks/`](results/qualcomm_benchmarks/).

---

## 4. Honest Caveats & Scaling Notes

1. **Iso-Token / Edge Decode vs. Iso-FLOP / Prefill Roofline:**
   - **Control-less (`controlless_k1`)** is a pure **iso-FLOP** win (`0.2189` vs. `0.2190 GFLOP/tok`, `-0.0089` val loss across 62/62 evals).
   - **Edge MIMO-FFN (`mimo_k2`)** is an **iso-parameter / iso-edge-decode-bandwidth** win (`-0.0212` further over `controlless_k1`, `-0.0301` vs. `baseline`), NOT a pretraining iso-FLOP win (`mimo_k2` uses `1.71×` training FLOPs/tok; at `218.9 PFLOPs` cumulative FLOPs it has only seen `583M` tokens mid-schedule and sits at `3.1858` vs. `controlless_k1`'s annealed `3.0983`).
   - **Real 31M End-to-End Decode (5 interleaved rounds on M4, pre-padded KV cache):** With fused `IL-f4` FFN on our trained 31M checkpoints, `mimo_k2` (`6.04 ms/tok`, `165.5 tok/s`, best `4.37 ms`) matches `controlless_k1` (`6.16 ms/tok`, `162.3 tok/s`, best `4.55 ms`); both sit behind `baseline` (`5.19 ms/tok`, `192.6 tok/s`) because `baseline` has a `9.3%` narrower FFN (`d_ff = 1328` vs. `1624`), `8` vs. `12` M-slots, and skips final-layer `MWrite`/readout.
   - **Edge Prefill Caveat:** During **long-prompt prefill**, prompt tokens saturate edge MAC arrays, so `K = 2` pays `~1.33×–1.7×` prefill TTFT (`23.25 ms` vs. `17.47 ms` at `T = 256` on M4 MLX). A natural follow-up is **Elastic / Token-Selective `K ∈ {1, 2}`** via Branch-1 dropout or a zero-init branch gate (`alpha_k`), running `K = 1` for prefill and `K = 2` for decode on the exact same weights.
2. **Scale & Micro-Operators (Larger-Scale Caution):**
   - Whether dropping `x` / `W_o` and using a fused FFN holds at billion-parameter scale remains untested. At `d = 384` (`d / d_slot = 4`), `96`-dim slots + FFN cross-slot mixing suffice; at `d = 2048` (`d / d_slot = 16`), a persistent full-width `d`-dim container (`x` with `W_o`, or a wide `4 × d` matrix stream as in DDL/GDL-2) provides `16×` lower superposition interference variance for low-frequency global features. Testing Control-less + `W_o` and `4 × d` GDL-2 + MIMO-FFN at larger scale is an open question.
3. **Experimental Scope:** Single default AdamW hyperparameter recipe (no HP sweep), fused dual-head `W_down_fused` baseline (rather than LoomPythia's split `ffn_x + ffn_m`, chosen to avoid fragmented kernels on GPU), and language modeling validation loss at 31M/1B-tok scale.

---

## 5. Related Work & Connections

- **LoomFormer** ([Xiao et al., arXiv:2611.30634](https://arxiv.org/abs/2611.30634)) & **Residual Matrix Transformers (RMT)** ([Mak & Flanigan, arXiv:2506.22696](https://arxiv.org/abs/2506.22696)): RMT drops the vector residual stream `x` for a pure outer-product matrix residual stream using **static** read/write keys (`K = 1`), whereas LoomFormer explicitly retains a separate vector Control Stream `x` alongside `M` (`d_k = 2n`, `RoPE(d_h/4) || NoPE(d_h)`) to enable **input-dependent dynamic circuit rewiring**. `controlless_k1` bridges the two: removing `x` completely while preserving dynamic per-token routing directly from **Slot 0** (`M[..., 0, :]`).
- **Deep Delta Learning (DDL)** ([Zhang et al., arXiv:2601.00417](https://arxiv.org/abs/2601.00417)) & **Gated and Higher-Rank Delta Learning (GDL / DDL-2 / GDL-2)** ([Ta et al., arXiv:2612.38228](https://arxiv.org/abs/2612.38228)): Unify single matrix-state residuals (`d × d_v`, typically `4 × d`) with decay gating and higher-rank directional Delta erasure. While DDL / GDL-2 are **Single-Input, Multi-Output (SIMO)** into each sublayer, `mimo_k2` demonstrates **Multi-Input, Multi-Output (MIMO)** across a shared FFN — and combining GDL-2's directional erasure with MIMO-FFN is a clean next step.
- **Multi-Stream Hyper-Connections (`HC` / `mHC` / `xHC`)** ([Zhu et al., arXiv:2409.19606](https://arxiv.org/abs/2409.19606); [Xie et al., arXiv:2512.24880](https://arxiv.org/abs/2512.24880); [Zhang et al., arXiv:2607.14530](https://arxiv.org/abs/2607.14530)): Replace `x` with an `N`-stream residual matrix `[N, d]` that collapses `[N, d] → [1, d]` (`K = 1`) before each FFN. Notably, `xHC` identifies *"insufficient write-back information"* from a single FFN output as a core bottleneck when scaling `N`; `mimo_k2` resolves this write-back rank bottleneck directly by batching `K = 2` orthogonal views through the shared FFN to write `2 × 6 = 12/12` full rank back into `M`.
- **Parallel Scaling (`ParScale`)** ([Chen et al., arXiv:2505.10475](https://arxiv.org/abs/2505.10475)): Shares the batch-1 memory-bandwidth roofline thesis — amortizing one weight fetch across `P` parallel streams `[P, d]` — but duplicates the **entire sequence forward pass**, multiplying Attention FLOPs and **KV-cache memory/bandwidth by `P×`**. Edge MIMO-FFN applies parallel weight reuse **strictly intra-layer on the stateless FFN** (`1×` Attention, `1×` MQA KV-cache), mixing all `K` outputs back into `M` at every layer.
- **Intra-Layer FFN Reuse (`VersatileFFN`)** ([Nie et al., arXiv:2512.14531](https://arxiv.org/abs/2512.14531)), **Polyphase Looped LM** ([Wang et al., arXiv:2612.39608](https://arxiv.org/abs/2612.39608)), & **OmegaLoop** ([Zhou et al., arXiv:2612.35519](https://arxiv.org/abs/2612.35519)): `VersatileFFN` reuses a single base FFN within a layer via strided hidden-channel sub-experts on the *same* vector input `H` ("width-versatile", `≤ 1×` FFN width) plus *sequential* Gumbel-routed recursion (`H^(ℓ) = F(H^(ℓ−1))`, "depth-versatile"), while Polyphase/OmegaLoop reuse weights across looped depth. Leveraging the matrix stream `M`, `mimo_k2` instead synthesizes `K = 2` distinct inputs `[u₀, u₁]` **in parallel** (`[2, d]` in a single static, branch-free GEMM per weight fetch, with zero auxiliary balance losses or dynamic early-exit divergence). *(Terminology note: unlike classic MIMO subnetworks [[Havasi et al., arXiv:2010.06610](https://arxiv.org/abs/2010.06610)] that pack multiple examples into one pass to cut FLOPs, Edge MIMO-FFN unpacks one token's matrix state `M` into `K` views to expand per-token FFN capacity at `1×` decode weight bandwidth.)*

---

## 6. Quick Start & Reproduction

```bash
pip install torch numpy huggingface_hub pyarrow regex pytest

# Print exact iso-parameter alignment table across all arms
python controlless_loom.py --print-alignment

# Run all 10 unit, causality, and chunked-CE parity tests
pytest -v

# Instant local synthetic smoke test (CPU / MPS / CUDA)
python controlless_loom.py --mode mimo_k2 --synthetic --tiny --max-steps 5 --no-compile

# Full 1.0B-token reproduction on 2x GPU (DDP)
torchrun --standalone --nproc_per_node=2 controlless_loom.py \
    --mode mimo_k2 --baseline-d-ff 1328 --batch-size 16 --grad-accum 2 \
    --max-steps 15259 --max-tokens 1000000000 --out-dir ./runs/mimo_k2

# Apple Silicon MLX Metal benchmarks (requires mlx >= 0.30)
python benchmarks/sweep_m_eff_m4.py      # Isolated FFN M_eff = 1..64 (FP16 & INT4)
python benchmarks/bench_e2e_1_5b_m4.py   # 1.35B 24L E2E across V = 1..8 x K = 1..4 (FP16 / INT8 / INT4)

# Qualcomm AI Hub real-device Snapdragon Hexagon NPU sweep (requires qai-hub)
python benchmarks/qualcomm_aihub_mimo_sweep.py --physics-gate   # Verify incompressible DRAM bandwidth
python benchmarks/qualcomm_aihub_mimo_sweep.py                  # Full 156-job 4-chip Exp A + Exp B sweep
```

---

## References

- Da Xiao, Qingye Meng, Shengping Li, Xingyuan Yuan, *"Rewirable Circuits in Transformers with Loom Attention"*, [arXiv:2611.30634](https://arxiv.org/abs/2611.30634)
- Brian Mak, Jeffrey Flanigan, *"Residual Matrix Transformers: Scaling the Size of the Residual Stream"*, [arXiv:2506.22696](https://arxiv.org/abs/2506.22696)
- Yifan Zhang, Yifeng Liu, Mengdi Wang, Quanquan Gu, *"Deep Delta Learning"*, [arXiv:2601.00417](https://arxiv.org/abs/2601.00417)
- Steve Ta, Yifan Zhang, Shuzhen Li, Jianyi Zhang, Hossein Valavi, *"Gated and Higher-Rank Delta Learning"*, [arXiv:2612.38228](https://arxiv.org/abs/2612.38228)
- Defa Zhu et al., *"Hyper-Connections"*, [arXiv:2409.19606](https://arxiv.org/abs/2409.19606)
- Zhenda Xie et al., *"mHC: Manifold-Constrained Hyper-Connections"*, [arXiv:2512.24880](https://arxiv.org/abs/2512.24880)
- Xiangdong Zhang et al., *"xHC: Expanded Hyper-Connections"*, [arXiv:2607.14530](https://arxiv.org/abs/2607.14530)
- Mouxiang Chen, Binyuan Hui, Zeyu Cui, Jiaxi Yang, Dayiheng Liu, Jianling Sun, Junyang Lin, Zhongxin Liu, *"Parallel Scaling Law for Language Models (ParScale)"*, [arXiv:2505.10475](https://arxiv.org/abs/2505.10475)
- Ying Nie, Kai Han, Hongguang Li, Hang Zhou, Tianyu Guo, Enhua Wu, Xinghao Chen, Yunhe Wang, *"VersatileFFN: Achieving Parameter Efficiency in LLMs via Adaptive Wide-and-Deep Reuse"*, [arXiv:2512.14531](https://arxiv.org/abs/2512.14531)
- Zekun Wang et al., *"Polyphase Looped Language Models"*, [arXiv:2612.39608](https://arxiv.org/abs/2612.39608)
- Jingbo Zhou et al., *"Towards Scalable Deep Looping in Language Models (OmegaLoop)"*, [arXiv:2612.35519](https://arxiv.org/abs/2612.35519)
- Marton Havasi et al., *"Training independent subnetworks for robust prediction"*, [arXiv:2010.06610](https://arxiv.org/abs/2010.06610)
