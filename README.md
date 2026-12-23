### LLM Post-Training & GPU Systems

Working on Triton sparse attention kernels, single-GPU extreme-context training, and numerical forensics for post-training and RLVR pipelines.

---

### Featured Project: [`qwen4-flash-qsa`](https://github.com/laniakeaoverflow/qwen4-flash-qsa)

Standalone **Direct-Gather Triton Flash-QSA** forward/backward kernel and single-H200 extreme-context (`16K–842K`) FP32-LoRA training engine for **`Qwen4-35B-A3B`** — verified on `1× NVIDIA H200` with `100%` public weights and `WikiText-103` inputs (`49/49` tests passing).

- **Extreme-context scaling**: **`4,276 tok/s`** steady-state at **`842,635` densely supervised tokens** (`130.95 GiB` peak allocated VRAM, zero OOM)
- **Kernel speedup**: **`12.5×–35.3×`** faster than Union-SDPA (`EFFICIENT`) and **`13.4×–22.5×`** faster than `CUDNN` across tile union expansion $\rho_{64} \in [1, 32]$; **`3.22×–3.34×`** faster backward via Hopper `relaxed` FP32 atomics
- **Systems forensics**: `IndexBackward0` sink-row contention (`5.80×`), atomic-free MoE forward combine (`12.66% → 0.00%` run-to-run drift), `64K` overlapping chunked PLE (`0.000000` boundary error), and true CUDA-event PCIe Gen5 transfer telemetry

[![Single-H200 Extreme-Context Scaling](https://raw.githubusercontent.com/laniakeaoverflow/qwen4-flash-qsa/main/docs/figures/fig1_extreme_context_scaling.svg)](https://github.com/laniakeaoverflow/qwen4-flash-qsa)

→ [Triton Kernel](https://github.com/laniakeaoverflow/qwen4-flash-qsa/blob/main/flash_qsa/triton_flash_qsa.py) · [5-Part Engineering Report](https://github.com/laniakeaoverflow/qwen4-flash-qsa/blob/main/docs/engineering-report.md) · [H200 Benchmarks](https://github.com/laniakeaoverflow/qwen4-flash-qsa/tree/main/results/h200)

---

### Focus & Up Next

- **Sparse & Hybrid Attention Kernels**: Triton / CUDA kernels for QSA, Gated DeltaNet (`FLA`), and long-context memory scheduling
- **Numerical Systems Forensics**: atomic memory ordering, MoE determinism, cross-stream lifetimes, and train–inference numerical drift
- **Up Next**: Online multi-turn RLVR, branching credit assignment, and cross-engine (`vLLM ↔ FSDP2`) train–inference consistency

`PyTorch` · `Triton` · `CUDA` · `Transformers / PEFT / FLA` · `vLLM / verl`

<sub>Issues, reproductions, and technical discussions are always welcome — if [`qwen4-flash-qsa`](https://github.com/laniakeaoverflow/qwen4-flash-qsa) helps your work, feel free to leave a ⭐.</sub>
