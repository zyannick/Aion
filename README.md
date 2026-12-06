# Aion

Looped Transformers built from scratch in C++20 and CUDA, without PyTorch or other ML frameworks.

Instead of stacking $kL$ distinct layers, a looped transformer reuses a shared $k$-layer block $f_\theta$ for $L$ iterations:

$$h^{(t)} = f_\theta(h^{(t-1)} + \tau_t) \quad \text{or} \quad h^{(t)} = f_\theta(h^{(t-1)} + x)$$

This separates effective depth from parameter count and makes it straightforward to compare $(k \otimes L)$ looped models against iso-parameter $(k \otimes 1)$ and iso-FLOP $(kL \otimes 1)$ untied baselines. Writing the engine directly in C++ and CUDA lets us control memory layout, activation checkpointing across iterations, custom backward passes, and weight reuse on the GPU.

## Scope

Early work in progress. See [FEATURE.md](FEATURE.md) for the implementation checklist and [CHANGELOG.md](CHANGELOG.md) for updates.

Planned pieces:
- Minimal C++20/CUDA tensor and arena allocator
- Hand-written CUDA forward/backward kernels (GEMM, RMSNorm/LayerNorm, RoPE, attention, SwiGLU, cross-entropy, AdamW)
- Looped $(k \otimes L)$, untied $(kL \otimes 1)$, prelude-loop-coda, ACT halting, and DEQ fixed-point modes
- BPTT with loop-boundary checkpointing, truncated BPTT, and multi-step loop loss
- Synthetic reasoning tasks (DEPO permutation traversal, in-context linear regression, $p$-hop induction, $n$-ary addition) plus basic causal language modeling

## Requirements

- C++20 compiler (GCC 11+ or Clang 15+)
- CUDA Toolkit 12+ and an NVIDIA GPU (SM 7.5+)
- CMake 3.24+

## References

- Dehghani et al., *Universal Transformers* (ICLR 2019) - https://arxiv.org/abs/1807.03819
- Bai et al., *Deep Equilibrium Models* (NeurIPS 2019) - https://arxiv.org/abs/1909.01377
- Giannou et al., *Looped Transformers as Programmable Computers* (2023) - https://arxiv.org/abs/2301.13196
- Yang et al., *Looped Transformers are Better at Learning Learning Algorithms* (ICLR 2024) - https://arxiv.org/abs/2311.12424
- Saunshi et al., *Reasoning with Latent Thoughts: On the Power of Looped Transformers* (ICLR 2025) - https://arxiv.org/abs/2502.17416
- Sock et al., *Inside the Loop: A Mechanistic Study of Weight-Tied Transformers on Depth-Bound Algorithmic Tasks* (2026) - https://arxiv.org/abs/2610.24135

## License

MIT. See [LICENSE](LICENSE).
