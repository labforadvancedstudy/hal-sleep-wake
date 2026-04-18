# hal-sleep-wake

Reference implementation anchor for:

**"Hierarchical Abstraction is All You Need: A Mathematical Framework for Continuous AI Consciousness Through Sleep-Wake Cycles"**
Jihyuk Im, Claude Opus 4. June 2025.

This repository will host:

- Minimal sleep–wake cycle reference (L1 context / L2 LoRA / L3 small model / L4 large model hierarchy)
- Reproducibility scripts for the continual-learning benchmark reported in §3 of the paper
- Entropy-aware context compression reference (from the pseudocode in §2.4)

## Status

**Stub.** Code and benchmarks will land in phases:

1. Notebook-scale sleep–wake prototype on a single LLM + LoRA
2. Continual-learning benchmark suite (CIFAR-10/100 → permuted MNIST → Fashion-MNIST → SVHN → CelebA → TinyImageNet)
3. Ablations (no-REM, no-NREM, no-entropy-compression, fixed vs adaptive schedule)

## Paper

See `paper/HAL/L1_Hierarchical_Abstraction_All_You_Need_v2.md` in the companion paper repository:

<https://github.com/labforadvancedstudy/paper>

## License

TBD (will track the companion paper repo's license once that is finalized).
