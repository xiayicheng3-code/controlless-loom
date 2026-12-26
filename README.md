# Control-less Loom: Removing the Vector Control Stream from LoomFormer

> **TL;DR (31M / 1.0B tokens, Kaggle T4×2):** Removing LoomFormer's separate vector Control Stream `x` and keeping **only** a single matrix residual stream `M` (at matched total residual width `3d = 1152`, matched parameters `31.0M`, and matched training FLOPs `0.219 GFLOP/tok`) — routed purely from **Slot 0** (`M[..., 0, :]`) with Per-Slot RMSNorm — shows **zero degradation** and beats our dual-stream baseline on **62 / 62 consecutive held-out evaluations** (`val_loss`: **`3.0983`** vs. `3.1072`, **`-0.0089` nats**).
>
> **Scope & Calibration:** This is an exploratory demonstration rather than a final verdict at 3B+ scale. We ran a single default hyperparameter recipe (no HP sweep) and used a fused dual-head FFN baseline (`W_down_fused`) rather than LoomPythia's split `ffn_x + ffn_m`. We treat these results as **strong preliminary evidence (high odds of a win / negligible downside)** that a standalone vector control stream is not strictly necessary in Loom-style matrix-residual Transformers.

![Validation Loss vs. Cumulative Training FLOPs](assets/val_loss_vs_flops.svg)

---

## 1. Architectural Change: Dual-Stream (`x + M`) → Single-Stream Matrix (`M` + Slot-0)

In **LoomFormer** ([Xiao et al., arXiv:2611.30634](https://arxiv.org/abs/2611.30634)), every token carries **two** residual streams:
1. A standard `d`-dim vector **Control Stream** `x` (generating routing ports, RoPE queries/keys, attention gates, and feeding the FFN);
2. A matrix **Content Stream** `M [S, d_slot]` (`2d` wide in LoomPythia-2.8B: `d_k = 2n`, so total residual width is `x + M = 3d`).

**Control-less Loom** eliminates `x` completely and reallocates its `d` channels directly into `M`, keeping total residual width **strictly unchanged (`3d`)**:

```text
Dual-Stream Loom (baseline, 3d = 1152)            Control-less Loom (controlless_k1, 3d = 1152)
──────────────────────────────────────            ─────────────────────────────────────────────
State:  x [384]  +  M [8 × 96]                    State:  M [12 × 96]  (NO x!)
        │           │                                     │
        ├─PortGen───┴─► MRead (q_m, k_m, v_m, o_b)        ├─ Per-96 RMSNorm(M)
        ├─W_q/k_rope──► RoPE(32) || NoPE(96)              ├─ s0 = M_norm[..., 0, :]  (Slot 0, 96-d)
        ├─W_o─────────► update x  (+ MWrite 4×96)         ├─ Slot0PortGen(s0) ─► MRead:
        └─Fused FFN───► W_down_x (384) -> x               │    • 4×96 -> pseudo_x (384) -> RoPE(32) & gate
                        W_down_m (4×96) -> M (4/8 = 50%)  │    • q_m, k_m, v_m, o_bypass -> MQA4 Attn
                                                          │    • MWrite o_heads (4×96) -> M
Readout: RMSNorm(x) -> lm_head                            └─ Slot0PortGen(s0) -> MRead (4×96 = 384) -> FFN
                                                               -> W_down (6×96) -> MWrite (6/12 = 50%) -> M
                                                  Readout: Slot0PortGen(s0) -> MRead (4×96) -> RMSNorm -> lm_head
```

### Key Design Details
- **Exact Da Xiao `RoPE(32) || NoPE(96)` Hard Split + MQA 4:1:** Both arms use `d = 384`, `L = 12`, `d_slot = 96`, `d_rope = 32` (`d_qk = 128, d_v = 96`), `n_heads = 4, n_kv_heads = 1`, and per-branch smooth SwiGLU softcap (`cap = 8.0`). In `controlless_k1`, `q_rope`, `k_rope`, and attention output gates are produced from a 384-dim `pseudo_x` synthesized on the fly via Slot-0 `MRead` (`4 × 96`).
- **Per-Slot `axis=-1` RMSNorm on `M`:** Normalizes each `96`-dim slot independently (including right after `m_init_proj(tok_emb)` so all 12 slots start dense and unit-RMS at step 0, giving Slot 0 clean token semantics at Layer 0).
- **LoomPythia 50% FFN Write-Rank Parity:** In `LoomPythia-2.8B`, `ffn_m` writes `n = 32` vectors into `d_k = 64` slots (`50%` write rank). Here, `baseline` writes `4/8` (`50%`) and `controlless_k1` writes `6/12` (`50%`), while dropping `x` eliminates `W_o` and `W_down_x`, letting `controlless_k1` reinvest those parameters into a wider FFN (`d_ff`: `1328 → 1624`) at **identical total parameters and identical FLOPs/token**.

---

## 2. Controlled Results (`1.0B` Tokens, Public Kaggle T4×2 Runs)

Both runs trained on **2× NVIDIA T4 (DDP, FP16 + GradScaler, FP32 residual & norms)** over the exact same single-source streaming corpus ([`karpathy/climbmix-400b-shuffle`](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle)), tokenized with the same 8K BPE (`vocab_size = 8192`, tied embeddings) and evaluated every 250 steps on the exact same fixed 2M-token held-out validation set (`val_small_ids.u16` from [`YichengXia/qwen4-donor-8k`](https://huggingface.co/datasets/YichengXia/qwen4-donor-8k)).

| Model | Total Params | Residual Width | `d_ff` | FFN `MWrite` Rank | Est. `GFLOP/tok` | Final Train Loss | **Final Val Loss** | Δ vs. Baseline | Public Kaggle Run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`baseline`** (`x + M`) | 30,989,328 | `1152` (`384 + 8×96`) | 1328 | `4 / 8` (50%) | `0.2190` | 2.6911 | `3.1072` | — | [Kaggle Notebook](https://www.kaggle.com/code/xiayicheng3gmailcom/yam-mimo-loom-baseline-t4x2) |
| **`controlless_k1`** (`M` only) | 30,979,492 | `1152` (`12×96`) | 1624 | `6 / 12` (50%) | `0.2189` | **2.6836** | **`3.0983`** | **`-0.0089`** | [Kaggle Notebook](https://www.kaggle.com/code/xiayicheng3gmailcom/yam-mimo-loom-controlless-k1-t4x2) |

### Held-Out Validation Loss Trajectory (Matched FLOPs & Tokens)

| Step | Tokens | Cumulative FLOPs | `baseline` | `controlless_k1` | Δ (`controlless − baseline`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1,000 | 65.5M | 14.3 PFLOPs | 3.7548 | **3.7275** | `-0.0273` |
| 2,000 | 131.1M | 28.7 PFLOPs | 3.5316 | **3.5188** | `-0.0128` |
| 4,000 | 262.1M | 57.4 PFLOPs | 3.3860 | **3.3672** | `-0.0188` |
| 8,000 | 524.3M | 114.8 PFLOPs | 3.2355 | **3.2185** | `-0.0170` |
| 12,000 | 786.4M | 172.2 PFLOPs | 3.1406 | **3.1294** | `-0.0112` |
| **15,259** | **1,000.0M** | **218.9 PFLOPs** | **3.1072** | **3.0983** | **`-0.0089`** |

Raw per-step JSONL logs and configs are included verbatim in [`results/baseline/`](results/baseline/) and [`results/controlless_k1/`](results/controlless_k1/).

---

## 3. Honest Caveats & Limitations

1. **No hyperparameter search:** Both models used one shared default AdamW recipe (`lr = 1e-3`, cosine decay to `1e-4`, `warmup = 300`, `wd = 0.1`, `batch = 65,536 tok/step`). Per-arm LR tuning could narrow or widen the gap.
2. **FFN baseline difference vs. original LoomPythia:** Original `LoomPythia-2.8B` uses two separate MLPs (`ffn_x` ~72.6% + `ffn_m` ~27.4% of FFN width), whereas our `baseline` uses a fused single-core SwiGLU with a dual output head (`W_down_fused -> d + 4×96`, following Loom-YAM v4 to avoid fragmented kernels on GPU). That dual head costs `4·d·d_ff` vs. `controlless_k1`'s `3.5·d·d_ff`, which contributes part of `controlless_k1`'s wider `d_ff` (`1624` vs. `1328`) at iso-param/iso-FLOP.
3. **Scale & downstream evals:** Results are at `31M` parameters / `1.0B` tokens on language modeling validation loss (no downstream reasoning/retrieval suite at this scale).
4. **Wall-clock speed:** In this prototype, `controlless_k1` had a slightly larger `M` tensor (`12×96` vs. `8×96`) without a custom fused `PerSlotRMSNorm + MRead/MWrite` kernel, so its raw T4 step time was ~8% slower (`5.27h` vs. `4.88h`). Comparisons here are strictly on **iso-parameter / iso-FLOP** efficiency.

---

## 4. Connection to Higher-Rank Delta Learning & What's Next

Removing `x` brings LoomFormer closer to single matrix-state residual architectures such as **Deep Delta Learning (DDL)** ([Zhang et al., arXiv:2601.00417](https://arxiv.org/abs/2601.00417)) and **Gated and Higher-Rank Delta Learning (GDL / DDL-2 / GDL-2)** ([Ta et al., arXiv:2612.38228](https://arxiv.org/abs/2612.38228)):
- Like **DDL / GDL-2**, all state lives inside a single expanded matrix residual updated with multi-rank writes (`6/12` slots here) without maintaining a separate vector control stream;
- Unlike **GDL-2** (which applies weighted ridge-regression decay + directional key erasure), this minimal ablation keeps plain Depth-Scaled additive `MWrite` + Per-Slot RMSNorm and routes solely from **Slot 0** (`M[..., 0, :]`), leaving directional Delta erasure as a clean orthogonal extension;
- **What's next (Edge MIMO-FFN):** Both `controlless_k1` and GDL-2 are still **Single-Input, Multi-Output (SIMO)** into the FFN (`K = 1`). Because Slot-0 can just as easily mix **`K = 2` orthogonal 384-dim inputs** from `M` and batch them through the **same shared FFN** (writing `2 × 6 = 12/12` full rank back to `M` — nearly free during memory-bandwidth-bound edge decode!), `mimo_k2` is already implemented in [`controlless_loom.py`](controlless_loom.py) and running next.

---

## 5. Quick Start & Reproduction

```bash
# Install minimal PyTorch-only dependencies
pip install torch numpy huggingface_hub pyarrow regex pytest

# Verify exact iso-parameter alignment table
python controlless_loom.py --print-alignment

# Run all 10 unit & causality tests
pytest -v

# Instant local synthetic smoke test (CPU / MPS / CUDA)
python controlless_loom.py --mode controlless_k1 --synthetic --tiny --max-steps 5 --no-compile

# Full 1.0B-token reproduction on 2x GPU (DDP)
torchrun --standalone --nproc_per_node=2 controlless_loom.py \
    --mode controlless_k1 --baseline-d-ff 1328 --batch-size 16 --grad-accum 2 \
    --max-steps 15259 --max-tokens 1000000000 --out-dir ./runs/controlless_k1
```

---

## References

- **LoomFormer:** Da Xiao et al., *"Rewirable Circuits in Transformers with Loom Attention"*, [arXiv:2611.30634](https://arxiv.org/abs/2611.30634)
- **Deep Delta Learning (DDL):** Yifan Zhang, Yifeng Liu, Mengdi Wang, Quanquan Gu, *"Deep Delta Learning"*, [arXiv:2601.00417](https://arxiv.org/abs/2601.00417)
- **Gated and Higher-Rank Delta Learning (GDL / DDL-2 / GDL-2):** Steve Ta, Yifan Zhang, Shuzhen Li, Jianyi Zhang, Hossein Valavi, *"Gated and Higher-Rank Delta Learning"*, [arXiv:2612.38228](https://arxiv.org/abs/2612.38228)
- **Parent Research Repo:** [Yet_Another_Model (Loom-YAM)](https://github.com/xiayicheng3-code/Yet_Another_Model)
