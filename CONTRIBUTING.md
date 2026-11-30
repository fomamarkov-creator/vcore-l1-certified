# Contributing to V-CORE (ℓ₁)-Certified

Thank you for your interest in contributing to **V-CORE (ℓ₁)-Certified**! We welcome bug reports, performance optimizations (CUDA / AVX2), new quantization benchmarks, and formal verification improvements.

## Core Principles

1. **Zero `sorry` Policy in Lean 4:** Any contribution touching formal proofs (`CertifierMain.lean` or `l1-projection-complexity-lean4`) must compile cleanly with **0 `sorry`s** and **0 custom axioms**.
2. **Numerical Determinism & Reproducibility:** Quantization kernels and C++17 integer-only (`Q14`/`Q20`) implementations must preserve exact bit-level or certified rational ($\mathbb{Q}$) error bounds.
3. **Cold-Cache Benchmarking:** Performance PRs for CUDA (`sm_70–sm_90`) or AVX2 kernels should include paired alternating A/B benchmark results via `vcore-bench --ab-compare`.

## Development Setup

```bash
git clone https://github.com/fomamarkov-creator/vcore-l1-certified
cd vcore-l1-certified
bash setup.sh
```

### Running Verification & Tests

Before submitting a Pull Request, please verify both the Lean 4 certifier and the Python/C++ test suite:

```bash
# 1. Verify Lean 4 formal certificates
lake build

# 2. Run Python quantization & lattice tests
pytest test_quantizer.py

# 3. Verify C++17 / AVX2 standalone runtime
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

## Pull Request Process

1. Fork the repository and create a feature branch (`git checkout -b feat/your-feature`).
2. Keep commits focused and descriptive.
3. Update `README.md` or docstrings if you introduce new CLI flags (e.g., for `vcore-pack`, `vcore-serve`, or `vcore-ui`).
4. Open a Pull Request describing the motivation, mathematical/algorithmic details, and benchmark impact.

## Licensing Agreement

By contributing to this repository, you agree that your contributions will be licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**, matching the project's `LICENSE` file.
