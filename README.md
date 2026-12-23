### LLM Post-Training

Working on long-context post-training, online reinforcement learning with verifiable rewards (RLVR), and numerical reliability in LLM training pipelines.

---

### Featured Project: [`qwen4-flash-qsa`](https://github.com/laniakeaoverflow/qwen4-flash-qsa)

Long-context FP32-LoRA post-training engine and exact sparse-attention (`Flash-QSA`) implementation for **`Qwen4-35B-A3B`** — enabling unclipped fine-tuning up to **`842,635` tokens** (verified on official weights and deterministic `WikiText-103` sequences, `49/49` parity and correctness tests passing).

- **Extreme-context fine-tuning**: sustains **`4,276 tok/s`** steady-state at **`842,635` densely supervised tokens** without context truncation
- **Exact sparse attention (`Flash-QSA`)**: **`12.5×–35.3×`** faster than Union-SDPA (`EFFICIENT`) and **`13.4×–22.5×`** faster than `CUDNN` across realistic sparse-routing regimes
- **Post-training numerical reliability**: eliminates silent `12.66%` run-to-run MoE forward combine drift (`0.00%` drift, `2.2×` lower error vs FP64), verifies exact `64K` PLE chunk boundaries across EOS tokens, and validates 24-layer LoRA gradient parity

[![Extreme-Context Scaling](https://raw.githubusercontent.com/laniakeaoverflow/qwen4-flash-qsa/main/docs/figures/fig1_extreme_context_scaling.svg)](https://github.com/laniakeaoverflow/qwen4-flash-qsa)

→ [Repository](https://github.com/laniakeaoverflow/qwen4-flash-qsa) · [Technical Report](https://github.com/laniakeaoverflow/qwen4-flash-qsa/blob/main/docs/engineering-report.md) · [Reproducible Benchmarks](https://github.com/laniakeaoverflow/qwen4-flash-qsa/tree/main/results/h200)

---

### Research & Engineering Focus

- **Long-Context Post-Training**: full-trajectory SFT and FP32-LoRA adaptation on `128K–842K` sequences without truncation
- **Numerical Reliability in Post-Training**: auditing silent forward/gradient drift, MoE routing stability, and train–inference consistency
- **Up Next**: online multi-turn RLVR, branching credit assignment, and cross-engine train–inference alignment

`PyTorch` · `Transformers / PEFT` · `vLLM / verl` · `Long-Context SFT & RLVR`

<sub>Issues, reproductions, and discussions are always welcome — if [`qwen4-flash-qsa`](https://github.com/laniakeaoverflow/qwen4-flash-qsa) helps your post-training work, feel free to leave a ⭐.</sub>
