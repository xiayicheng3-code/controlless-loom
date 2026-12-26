# Control-less Loom + Edge MIMO-FFN: Removing the Vector Control Stream from LoomFormer

> **TL;DR (31.0M / 1.0B tokens, Kaggle 2× T4):**
> 1. **Control-less (`controlless_k1` vs. `baseline`):** Removing LoomFormer's separate vector Control Stream `x` and keeping **only** a single matrix residual stream `M [12 × 96]` (at strictly matched `3d = 1152` residual width, `31.0M` params, and `0.219 GFLOP/tok`) — routed purely from **Slot 0** (`M[..., 0, :]`) with Per-Slot RMSNorm — shows **zero degradation** and beats our dual-stream baseline on **62 / 62 consecutive evals** (`val_loss`: **`3.0983`** vs. `3.1072`, **`-0.0089` nats**).
> 2. **Edge MIMO-FFN (`mimo_k2` vs. `controlless_k1`):** On that exact same `M`-only substrate, routing **`K = 2` distinct 384-dim inputs** from Slot 0 through the **same shared SwiGLU FFN** (writing `2 × 6 = 12/12` full rank back to `M`) stays **93% orthogonal across all 12 layers** (`cos(u₀, u₁) = 0.0729`, zero collapse) and drops val loss to **`3.0772`** (**`-0.0212` vs. `controlless_k1`**, **`-0.0301` vs. `baseline`**) at identical `31.0M` parameters and `1×` weight/KV-cache RAM (measured **`1.015×–1.098×`** best-of-column FP16 FFN decode latency across 31M–1.5B on Apple M4 Metal with fused `M = K` kernels, and **`~1.10×`** under INT4 `q4_g64`; see Caveats).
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

## 3. Honest Caveats, Roofline Tradeoffs & Scaling Notes

1. **Iso-Token / Edge Decode vs. Iso-FLOP / Prefill Roofline:**
   - **Control-less (`controlless_k1`)** is a pure **iso-FLOP** win (`0.2189` vs. `0.2190 GFLOP/tok`, `-0.0089` val loss across 62/62 evals).
   - **Edge MIMO-FFN (`mimo_k2`)** is an **iso-parameter / iso-edge-decode-bandwidth** win (`-0.0212` further over `controlless_k1`, `-0.0301` vs. `baseline`), NOT a pretraining iso-FLOP win (`mimo_k2` uses `1.71×` training FLOPs/tok; at `218.9 PFLOPs` cumulative FLOPs it has only seen `583M` tokens mid-schedule and sits at `3.1858` vs. `controlless_k1`'s annealed `3.0983`).
   - **Edge Decode & Prefill Reality Check (DVFS-Controlled Interleaved Benchmarks on Apple M4 Metal / MLX `0.31.1`):**
     - **Fused `M = K` Metal FFN Roofline (strict best-of-column across 5 interleaved rounds):** Stock inference runtimes (MLX Metal, PyTorch CPU) split `M = 1` (`GEMV`) from `M ≥ 2` (`BM = 32` `GEMM`), creating a `1.87×–3.3×` dispatch cliff at `K = 2`. Fusing `W_gate + W_up + SiLU (+ softcap)` into a single page-interleaved `[d_ff, 2, d]` multi-vector Metal kernel speeds up **both** `K = 1` (`+9.5%–25%` faster than stock MLX) and `K = 2` (`1.5×–3.1×` faster), bringing strict best-of-column FFN decode overhead down to **`1.015×` at 31M FP16** (`1.27` vs. `1.29 ms`), **`1.040×` at 350M FP16** (`9.38` vs. `9.75 ms`), **`1.098×` at 1.5B FP16** (`29.05` vs. `31.88 ms`), and **`1.100×` at 1.5B INT4 `q4_g64`** (`6.96` vs. `7.66 ms`).
     - **Real 31M End-to-End Decode (5 interleaved rounds, pre-padded in-place KV cache):** Plugging the fused FFN into our trained 31M checkpoints brings `mimo_k2` (`6.04 ms/tok`, `165.5 tok/s`, best `4.37 ms`) to parity with `controlless_k1` (`6.16 ms/tok`, `162.3 tok/s`, best `4.55 ms`). Both sit behind `baseline` (`5.19 ms/tok`, `192.6 tok/s`, best `4.23 ms`) in raw 31M decode latency because `baseline` has a `9.3%` narrower FFN (`d_ff = 1328` vs. `1624`), `8` vs. `12` M-slots, and skips final-layer `MWrite`/readout.
     - **Edge Prefill Caveat:** During **long-prompt prefill**, prompt tokens saturate edge MAC arrays, so `K = 2` pays `~1.33×–1.7×` prefill TTFT (`23.25 ms` vs. `17.47 ms` at `T = 256` on M4 MLX). A natural follow-up is **Elastic / Token-Selective `K ∈ {1, 2}`** via Branch-1 dropout or a lightweight Slot-0 difficulty gate during training (cf. `VersatileFFN`), running `K = 1` (or top-25% hard prompt tokens) for prefill and unconditional `K = 2` for decode on the exact same weights.
2. **Scale & Micro-Operators (Larger-Scale Caution):**
   - Whether dropping `x` / `W_o` and using a fused FFN holds at billion-parameter scale remains untested. At `d = 384` (`d / d_slot = 4`), `96`-dim slots + FFN cross-slot mixing suffice; at `d = 2048` (`d / d_slot = 16`), a persistent full-width `d`-dim container (`x` with `W_o`, or a wide `4 × d` matrix stream as in DDL/GDL-2) provides `16×` lower superposition interference variance for low-frequency global features. Testing Control-less + `W_o` and `4 × d` GDL-2 + MIMO-FFN at larger scale is an open question.
3. **Experimental Scope:** Single default AdamW hyperparameter recipe (no HP sweep), fused dual-head `W_down_fused` baseline (rather than LoomPythia's split `ffn_x + ffn_m`, chosen to avoid fragmented kernels on GPU), and language modeling validation loss at 31M/1B-tok scale.

---

## 4. Related Work & Connections

- **LoomFormer** ([Xiao et al., arXiv:2611.30634](https://arxiv.org/abs/2611.30634)) & **Residual Matrix Transformers (RMT)** ([Mak & Flanigan, arXiv:2506.22696](https://arxiv.org/abs/2506.22696)): RMT drops the vector residual stream `x` for a pure outer-product matrix residual stream using **static** read/write keys (`K = 1`), whereas LoomFormer explicitly retains a separate vector Control Stream `x` alongside `M` (`d_k = 2n`, `RoPE(d_h/4) || NoPE(d_h)`) to enable **input-dependent dynamic circuit rewiring**. `controlless_k1` bridges the two: removing `x` completely while preserving dynamic per-token routing directly from **Slot 0** (`M[..., 0, :]`).
- **Deep Delta Learning (DDL)** ([Zhang et al., arXiv:2601.00417](https://arxiv.org/abs/2601.00417)) & **Gated and Higher-Rank Delta Learning (GDL / DDL-2 / GDL-2)** ([Ta et al., arXiv:2612.38228](https://arxiv.org/abs/2612.38228)): Unify single matrix-state residuals (`d × d_v`, typically `4 × d`) with decay gating and higher-rank directional Delta erasure. While DDL / GDL-2 are **Single-Input, Multi-Output (SIMO)** into each sublayer, `mimo_k2` demonstrates **Multi-Input, Multi-Output (MIMO)** across a shared FFN — and combining GDL-2's directional erasure with MIMO-FFN is a clean next step.
- **Multi-Stream Hyper-Connections (`HC` / `mHC` / `xHC`)** ([Zhu et al., arXiv:2409.19606](https://arxiv.org/abs/2409.19606); [Xie et al., arXiv:2512.24880](https://arxiv.org/abs/2512.24880); [Zhang et al., arXiv:2607.14530](https://arxiv.org/abs/2607.14530)): Replace `x` with an `N`-stream residual matrix `[N, d]` that collapses `[N, d] → [1, d]` (`K = 1`) before each FFN. Notably, `xHC` identifies *"insufficient write-back information"* from a single FFN output as a core bottleneck when scaling `N`; `mimo_k2` resolves this write-back rank bottleneck directly by batching `K = 2` orthogonal views through the shared FFN to write `2 × 6 = 12/12` full rank back into `M`.
- **Parallel Scaling (`ParScale`)** ([Chen et al., arXiv:2505.10475](https://arxiv.org/abs/2505.10475)): Shares the batch-1 memory-bandwidth roofline thesis — amortizing one weight fetch across `P` parallel streams `[P, d]` — but duplicates the **entire sequence forward pass**, multiplying Attention FLOPs and **KV-cache memory/bandwidth by `P×`**. Edge MIMO-FFN applies parallel weight reuse **strictly intra-layer on the stateless FFN** (`1×` Attention, `1×` MQA KV-cache), mixing all `K` outputs back into `M` at every layer.
- **Intra-Layer FFN Reuse (`VersatileFFN`)** ([Nie et al., arXiv:2512.14531](https://arxiv.org/abs/2512.14531)), **Polyphase Looped LM** ([Wang et al., arXiv:2612.39608](https://arxiv.org/abs/2612.39608)), & **OmegaLoop** ([Zhou et al., arXiv:2612.35519](https://arxiv.org/abs/2612.35519)): `VersatileFFN` reuses a single base FFN within a layer via strided hidden-channel sub-experts on the *same* vector input `H` ("width-versatile", `≤ 1×` FFN width) plus *sequential* Gumbel-routed recursion (`H^(ℓ) = F(H^(ℓ−1))`, "depth-versatile"), while Polyphase/OmegaLoop reuse weights across looped depth. Leveraging the matrix stream `M`, `mimo_k2` instead synthesizes `K = 2` distinct inputs `[u₀, u₁]` **in parallel** (`[2, d]` in a single static, branch-free GEMM per weight fetch, with zero auxiliary balance losses or dynamic early-exit divergence). *(Terminology note: unlike classic MIMO subnetworks [[Havasi et al., arXiv:2010.06610](https://arxiv.org/abs/2010.06610)] that pack multiple examples into one pass to cut FLOPs, Edge MIMO-FFN unpacks one token's matrix state `M` into `K` views to expand per-token FFN capacity at `1×` decode weight bandwidth.)*

---

## 5. Quick Start & Reproduction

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
