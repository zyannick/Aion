# Features

Tracking what is built and what is left for Aion.

## Build and core

- [ ] CMake + NVCC setup (C++20, selectable `CMAKE_CUDA_ARCHITECTURES`)
- [ ] CUDA error macros and event timers
- [ ] Minimal N-D `Tensor` (host/device views, FP32 first, FP16/BF16 later)
- [ ] Arena allocator for transient activations to avoid `cudaMalloc` in the training loop
- [ ] Deterministic PRNG (PCG32 / Philox) for initialization and synthetic data
- [ ] Finite-difference gradient checker and CPU reference ops for tests
- [ ] Binary checkpoint save/load and CSV/JSONL metric logging

## CUDA kernels (forward and backward)

- [ ] Tiled shared-memory SGEMM (`NN`, `NT`, `TN`, `TT`) and batched strided GEMM
- [ ] Vectorized `float4` SGEMM and WMMA/Tensor Core path (SM 7.5+)
- [ ] Token embedding lookup and scatter-add backward
- [ ] RoPE, 2D sinusoidal position/timestep embeddings, and learnable iteration embeddings $\tau_t$
- [ ] Fused RMSNorm and LayerNorm
- [ ] Multi-head causal/bidirectional attention and tiled online-softmax attention
- [ ] KV cache for autoregressive generation
- [ ] SwiGLU and GELU MLP blocks
- [ ] Fused cross-entropy loss and MSE loss
- [ ] AdamW, global grad-norm clipping, and warmup/cosine LR schedule

## Looped model variants

- [ ] Untied $(kL \otimes 1)$ and shallow $(k \otimes 1)$ baselines
- [ ] Full-stack looped $(k \otimes L)$:
  - [ ] $h^{(t)} = f_\theta(h^{(t-1)})$
  - [ ] Iteration-conditioned: $h^{(t)} = f_\theta(h^{(t-1)} + \tau_t)$
  - [ ] Input-injected: $h^{(t)} = f_\theta(h^{(t-1)} + x)$ with $h^{(0)} = 0$
- [ ] Middle-cycle sharing (untied prelude and coda around a looped core)
- [ ] Adaptive Computation Time (per-token halting and ponder cost)
- [ ] Deep Equilibrium (DEQ) fixed-point forward solver (Anderson/Broyden) and implicit differentiation backward
- [ ] Configurable test-time loop count ($L_{\text{test}} \neq L_{\text{train}}$) and residual convergence tracking

## Training

- [ ] Full BPTT across loop steps with shared weight gradient accumulation
- [ ] Loop-boundary activation checkpointing (save only $h^{(t)}$ at loop boundaries, recompute block internals during backward)
- [ ] Truncated BPTT
- [ ] Multi-step intermediate loop loss over $t \in [b_0, b]$
- [ ] Layer-similarity regularization for untied baselines

## Tasks and analysis

- [ ] Directed permutation traversal (DEPO) with per-iteration residual probes and activation patching
- [ ] In-context linear regression (compared against OLS and GD over loop iterations)
- [ ] $p$-hop induction and $n$-ary addition
- [ ] Programmable looped transformer punchcard test
- [ ] Small-scale causal LM (byte/BPE tokenizer + sampling)

## GPU optimizations

- [ ] L2 cache persistence (`cudaAccessPolicyWindow`) for shared block weights across loop iterations
- [ ] CUDA Graphs capture for fixed-$L$ forward/backward loops
- [ ] Fused residual + iteration embedding + input injection + norm kernels
- [ ] Kernel microbenchmarks and Nsight (`nsys`/`ncu`) profiling scripts
