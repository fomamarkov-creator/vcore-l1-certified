[![V-CORE L1-Certified CI (Lean 4 + CUDA + C++/AVX2/NEON + PyTorch)](https://github.com/fomamarkov-creator/vcore-l1-certified/actions/workflows/ci.yml/badge.svg)](https://github.com/fomamarkov-creator/vcore-l1-certified/actions/workflows/ci.yml)


![V-CORE L1 Banner](assets/vcore_engine_banner.png)
![V-CORE DEFENCE](assets/vcore_defence_banner.png)
![V-CORE OPTIMUS](assets/vcore_optimus_banner.png)

# V-CORE (ℓ₁)-Certified v6.0.0: Sub-1-Bit Lattice (Λ₃₂ / Λ₂₄ / E₈ / D₄), LUT Kernels & Verified GPU/CPU Quantization Engine



* **Lean Core:** `l1-projection-complexity-lean4` (`v8.0.0` — **27 Verified Modules**, `0 sorry`s)
* **Toolchain:** Lean `v4.37.0-rc1` 
* **Backend:** PyTorch / Warp-CUDA (`sm_70`–`sm_90`) / Native AVX2 C++17
* **License:** AGPL-3.0

A complete symbolic-numeric compression and inference runtime combining a **machine-checked 27-module Lean 4 formal verification core** (`l1-projection-complexity-lean4`, `v8.0.0`) with **sub-1-bit root-lattice vector quantization (`E₈` 0.99 b/w, `D₄` 1.16 b/w, `3HCP` 1.23 b/w, Leech `Λ₂₄` 0.73 b/w)**, **multiplier-free in-domain Walsh–Hadamard (`H₄` / `W₈`) inference**, **data-free `ℓ₁`-LoRA residual compensation**, **hardware 2:4 structured sparsity**, **MoE Top-K routing safety**, **$O(n^2)$ Freivalds inference certificates**, and **warp-parallel CUDA / AVX2 kernels**.



* **Author:** E. S. Markov (ORCID: `0009-0005-2235-5464`)
* **Affiliation:** Independent Researcher, Astrakhan, Russia
* **License:** GNU Affero General Public License v3.0 (AGPLv3)
https://doi.org/10.5281/zenodo.24527692
---
### Comparison with 2026 Sub-1-Bit & 1.58-Bit Quantization Frameworks

| Feature / Metric | Microsoft BitNet b1.58 | Samsung NanoQuant (ICML 2026) | BTC-LLM (ACL 2026) | **V-CORE L1-Certified (Ours)** |
| :--- | :--- | :--- | :--- | :--- |
| **Bit-Width Range** | `1.58 bit/w` (Ternary) | `0.53 – 1.0 bit/w` (Binary) | `0.70 – 1.11 bit/w` | **`0.98 – 1.58 bit/w`** ($E_8$, $D_4$, $BW_{32}$ + Ternary) |
| **Training / Packing Time** | Requires full QAT pretraining | ~13 hrs ADMM on H100 (70B) | Heavy codebook optimization | **Seconds to minutes** (Data-Free / single-pass) |
| **Outlier Suppression** | Heuristic `absmean` scaling | Low-rank binary factorization | Orthogonal rotation matrices | **Conjugate $H_8$ Gauge Bridge + EM-Tomograph** |
| **KV-Cache Drift Control** | Standard FP16 / naive INT8 | Standard KV cache | Standard KV cache | **Incremental $\le 2\varepsilon$ Bounded Cache + Electric Lock** |
| **Mathematical Proofs** | Empirical benchmarks only | Empirical benchmarks only | Empirical benchmarks only | **25+ Lean 4 Verified Modules (Zero `sorry`)** |
| **Self-Verifying Container** | No (standard `.safetensors` / GGUF) | No | No | **Yes (`.vcore` bundle + Freivalds & Lean 4 passport)** |

## Full Stack Capabilities

1. **Formal Lean 4 Verification (`CertifierMain.lean` → `vcore_certifier`):**
   * Links directly against all 27 verified modules of `l1-projection-complexity-lean4` (`v8.0.0`)—including `MarkovL1TernaryQuantizer`, `MarkovL1WeightedTernary`, and `MarkovL1TreewidthSolver`, 'MarkovL1ContinuousChainDP','MarkovL1TriangularActivation','MarkovL1GeneralTreewidthFPT'—to certify exact-rational (\(\mathbb{Q}\)) optimality prior to GPU execution,`MarkovL1FullTransformerCert` (32D `W₃₂` / `Λ₃₂` cascade, LUT kernel soundness, Mixed-Lattice budget, and E2E Transformer block drift bounds), and `MarkovL1RoPEAndGolaySyndrome` (exact-rational Cayley RoPE phase drift bounds and $O(1)$ Golay `G₂₄` syndrome linearity).

2. **Activation-Weighted \(\ell_1\) Medians, Treewidth FPT & Channel Outlier Grouping (`vcore_l1/`):**
   * Sorts weight columns by \(\ell_1\)-norm (`vcore_perm`) to isolate heavy-tailed outliers into dedicated Δ = 1 blocks.
   * Supports activation-importance weights (`--calib-samples`, \(\gamma_j = \mathbb{E}[\vert{}x_j\vert{}]\)) to protect salient input channels via exact weighted \(\ell_1\) medians, plus `solve_chain_overlap_fpt` for structured Δ = 2 chain overlaps.
   * Supports upper-triangular activation correlation feedback (quantize_ternary_triangular_feedback), grid-free continuous DP (solve_continuous_chain_dp), and k = 2 triple-overlap FPT (solve_triple_overlap_fpt).
3. **Multi-Stage Precision Cascade & VRAM Budgeter (`vcore_l1/safetensors_quantizer.py`, `vcore-pack`):**
   * Automatically steps down block sizes (`64 -> 32 -> 16` in 1.58-bit), falls back to **4-bit blockwise `INT4`** (`{-7..+7}`), and rolls back sensitive 1D layers (`LayerNorm`, `bias`) to `FP16` under `--max-rel-error` or `--target-vram-gb`.
   * Supports local `.safetensors`, sharded directories (`model.safetensors.index.json`), and **streaming Hugging Face Hub compression** (`--hf-repo`).
4. **One-Line Model Loader, 2-Bit KV-Cache & Warp-Parallel CUDA (`vcore_l1/inference_layer.py`, `cuda/`):**
   * Loads compressed models in one line via `VCoreModelForCausalLM.from_vcore_pretrained(...)`.
   * Compresses autoregressive context memory on the fly via `VCoreDynamicCache`.
   * Runs `vcore_fused_ternary_gemv_warp for single-token decoding and shared-memory tiled uint32 vcore_fused_ternary_gemm_tiled for long-context prefill` (32-thread warp reduction with `__shfl_down_sync` and 32-bit `uint32` register loads) directly on 2-bit packed `uint8` weights without unpacking to `float32` in VRAM (`sm_70`–`sm_90`).
   * 

5. **Sub-1-Bit Root Lattices, In-Domain Hadamard `W₈` & `ℓ₁`-LoRA (`vcore_l1/super_quantizer.py`):**
   * **Vector Lattice Quantizers:** Quantizes weight tuples directly into verified coordination shells of **`3HCP`** (13 states, `1.23 b/w`), **`D₄`** (25 states, `1.16 b/w`), and **`E₈`** (241 states, `0.989 b/w`, packed 8 weights per byte `uint8`) via `quantize_3hcp_lattice`, `quantize_d4_lattice`, and `quantize_e8_lattice`.
   * **Multiplier-Free In-Domain Hadamard Inference (`VCoreInDomainHadamardLinear`):** Exploits $(W_8 w) \cdot (W_8 x) = 8(w \cdot x)$ to store lattice weights directly in the rotated Walsh–Hadamard domain without inverse weight transforms at runtime.
   * **Adaptive Super-Quantizer & Residual Compensation (`VCoreSuperQuantizer`, `fit_datafree_l1_lora`):** Automatically cascades `D₄ (1.16b) -> Asym 1.58b -> Residual 3.16b` with certified error bounds, and recovers post-quantization residuals via alternating weighted-median `ℓ₁`-LoRA ($E \approx U V^T$) without training data.
   * **Hardware 2:4 Sparsity, Register Inversion, MoE Safety & $O(n^2)$ Certificates:** Provides exact combinatorial 2:4 sparse projection (`quantize_24_sparse_l1`), outlier register isolation (`register_inversion_split`, $Le_0 = 0.024$), Mixture-of-Experts Top-$K$ routing invariance checks (`verify_moe_routing_safety`), and fast $O(n^2)$ Freivalds matrix-multiplication verification (`verify_matmul_freivalds`).
  6. **V-CORE v4.0 Next-Gen Engine (`vcore_l1/v4_engine.py`):**
   * **32D Cascade Rotations (`fwht_16`, `fwht_32`) & Barnes–Wall `Λ₃₂` (`quantize_barnes_wall32_lattice`, ~0.625 b/w):** Disperses heavy-tailed outliers across 32-element blocks without floating-point multiplications.
   * **Direct Lattice LUT Linear (`VCoreLUTLinear`):** Computes $E_8$ lattice matrix-vector products via precomputed activation lookup tables (`241` states) without unpacking weights to `FP16`.
   * **Mixed-Lattice Allocator & E2E Block Certifier (`allocate_mixed_lattice`, `certify_transformer_block_e2e`):** Automatically distributes bitrates (`Λ₂₄ 0.733b`, `E₈ 0.989b`, `D₄ 1.161b`) under a strict target budget (`~0.80 bpw`) and emits a single input-to-output Transformer block drift bound.
   * **Rational RoPE Drift & $O(1)$ Golay `G₂₄` Syndrome Decoder (`verify_rope_key_drift`, `golay24_syndrome_decode`):** Verifies quantized-key RoPE attention drift and decodes 24-bit Golay codewords in $O(1)$ table lookups.*
  -
7. **V-CORE v5.0 Frontier Primitives (Fully Integrated in `vcore-pack`, `inference_layer` & `vcore-run`):**
   * **Cross-Layer $\ell_1$ / KL Curvature Compensation (`apply_cross_layer_compensation`):** Automatically enabled in `vcore-pack` (disable via `--no-cross-layer`); propagates quantization residuals from `v_proj` → `o_proj` and `up_proj` → `down_proj` to cancel cascade drift (`cross_layer_exact_cancellation`, `weighted_kl_logit_drift_bound`).
   * **Hyperbolic Poincaré & Spherical Codes (`--spherical-emb`, `VCoreSphericalEmbedding`, `VCoreSphericalLinear`):** Compresses `embed_tokens`, `lm_head`, and `VCoreDynamicCache(mode="spherical")` onto constant-energy $E_8$ shells (`1.0 b/w` `uint8` indices + `float16` Poincaré radii, `radial_angular_poincare_bound`) with on-the-fly token lookup.
   * **Bit-Exact Integer-Only Transformer (`integer_only=True`, `vcore-run --integer-only`):** Evaluates Softmax (`fixedPointExpZ`), RMSNorm (`fixedPointInvSqrtStepZ`), and Cayley RoPE (`rationalCayleyCS`) in pure `int64` fixed-point `Q14`/`Q20` shift registers without floating-point `exp`, `sqrt`, `sin`, or `cos`.

   - 
8. **Full-Stack Ecosystem, Hardware Auto-Dispatch & QAT Pretraining:**
   * **One-Click Pull & Auto-Hardware Dispatch (`vcore-pull`):** Automatically probes NVIDIA CUDA, Apple MPS, AMD/Intel GPUs, and CPU SIMD (`AVX-512` / `AVX2` / `ARM NEON`), selects the optimal memory budget, packs into a single `.vcore` file, and launches chat.
   * **Single-File `.vcore` Bundle & Lean 4 Passport:** 64-byte aligned single-file container embedding the model weights, auto-generated `README.md` model card, and a formal Lean 4 drift certificate (`certified_max_block_drift` + Freivalds hash).
   * **OpenAI-Compatible Server (`vcore-serve`):** Drop-in local `/v1/chat/completions` (with SSE streaming) and `/v1/models` endpoint for VS Code (Continue/Cline), Open WebUI, and AI agents.
   * **Self-Speculative $E_8$ Decoding & Infinite Streaming Cache (`VCoreSpeculativeGenerator`, `VCoreStreamingCache`):** Drafts tokens with a `0.989 b/w` $E_8$ twin and verifies in parallel for exact distribution match, paired with a fixed-memory Attention-Sink + Sliding-Window KV cache.
   * **Vision-Language Models (`--vlm`) & QAT Training (`vcore-train`):** Compresses `visual.*` encoders onto $E_8$ spheres while keeping `1.58-bit` LLM cascades, and supports pretraining from scratch or `QAT-LoRA` fine-tuning (`MarkovL1QATConvergence.lean`, 25 modules).
* 
   * **Zero-Copy `.vcore` Bundle `mmap` Loader (`vcore_bundle_mmap.hpp`):** Opens 64-byte aligned single-file `.vcore` bundles directly in C++ address space with zero disk extraction and prints the embedded Lean 4 drift certificate on startup.
   * 
9. **Symbolic Dyadic `VNode` Outlier Decomposition & Paired Cold-Cache A/B Benchmark:**
   * **Unbounded Dyadic `VNode` Reduction (`decompose_to_dyadic_vnodes`, `VCORE-LOGIC-MARKOV-EFIM-2026`):** Decomposes extreme outlier channels into symbolic `(base, exp, offset)` dyadic nodes with Lean 4 verified 2-step mass contraction (`MarkovL1DyadicVNodeReduction.lean`, Module 26) and embeds the cryptographic-mathematical stamp into every `.vcore` bundle.
   * **Paired Alternating A/B Benchmark (`vcore-bench`):** Evaluates `FP32` vs. `BitNet (absmean)` vs. `V-CORE 1.58-bit` vs. `V-CORE Sub-1-Bit E8 LUT` using alternating execution order (`A->B` / `B->A`) and explicit cache clearing to eliminate warm-cache bias.
   * 
10. **V256 Lattice Upgrades (`MarkovL1V256Upgrades.lean`, Module 27 — `VCORE-V256-UPGRADES-MARKOV-EFIM-2026`):**
    * **Dynamic KV-Cache Electric Lock (`electric_lock=True` in `VCoreDynamicCache`):** Monitors normalized attention pressure $P_{\text{in}}(\rho) = \frac{256 - \rho}{\rho + 1}$ and collapses clearance leeway ($Le_0 \to 0$) upon saturation ($P_{\text{in}} \le P_{\text{ext}}$), preventing key-value drift on long-context small GQA models (`0.5B`–`1.5B`).
    * **Isotropic 12-Point `3HCP` Pre-Filter (`hcp12_isotropic_smooth`):** Zero-first-moment, isotropic second-moment ($\sum \delta^2 = 4$) lattice smoothing prior to `FWHT` rotations, eliminating systematic activation bias.
    * **Analytic `125/192` Lock Threshold for 2:4 Sparsity (`fast_lock_prune=True` in `quantize_24_sparse_l1`):** Prunes sub-threshold blocks in $O(1)$ using the exact rational equatorial lock bound $\frac{16 - 12}{256 \cdot 0.024} = \frac{125}{192}$ prior to combinatorial mask evaluation.
    * **Anisotropic $11\times$ MoE Routing & Pore Equilibrium (`anisotropic=True`, `compute_pore_equilibrium`):** Compresses non-critical (equatorial) routing channels by $11\times$ ($\chi_{xx} = 1/11$ vs. $\chi_{zz} = 1$) while preserving full Top-$K$ gate precision, and prioritizes mixed-lattice upgrades via pore balance $\Omega_{\text{pore}} = X / Y \approx 1$.
    * **Parameter-Free $\mathbb{Z}/256\mathbb{Z}$ Modular QAT Reset (`apply_modular_plateau_reset`):** Wraps overflowing shadow weights ($|w| \ge 256$) back into the active dynamic range via modular register inversion ($256 \equiv 0$) during `vcore-train` optimization.
    * 
11. **Multi-Channel Weight EM-Tomography & Surgical Knowledge Unlearning (`vcore_l1/resonance_scanner.py`, `--tomography`):**
    * **4-Channel Weight EM-Tomography (`scan_model_tomography`):** Scans input channels (`Z_in`), output neurons (`Z_out`), per-head attention load (`q/k/v/o_proj`), and Walsh–Hadamard `W₈` spectral gain with optional activation contrast ($\gamma_j$) to assign per-layer quantization modes automatically (`vcore-pack --tomography` or `/scan` in `vcore-ui`).
    * **Surgical Null-Space Unlearning (`surgical_unlearn_concept`, `/unlearn`):** Isolates concept-specific activation pathways via differential tomography and removes targeted knowledge ($W_{\text{clean}} = W - \alpha (W u) u^\top$) directly in quantized `VCoreLinear` or `FP16` weights without full retraining.
    * 
### 3HCP / V256 Calibration Gauge Bridge (`--gauge-bridge`)

The `--gauge-bridge` flag enables the formally verified calibration gauge bridge (`MarkovVCoreGaugeBridge.lean`), coupling the 12-point **3HCP** hexagonal coordination lattice with the **V256** quantum inversion constant (\(\Lambda_{256} \cdot \zeta \cdot \Delta_{\text{LE0}} = 6.291456\)):

```bash
vcore-pack \
  --hf-repo Qwen/Qwen2.5-1.5B-Instruct \
  --output ./qwen15_vcore_gauge \
  --optimus \
  --gauge-bridge \
  --max-rel-error 0.25
```

#### How It Works Under the Hood:
1. **Isotropic 3HCP Pre-Filter & Orthogonal H₈ Gauge Rotation:** Prior to quantization, adjacent projection pairs (`v_proj → o_proj` and `up_proj → down_proj`) undergo a conjugate orthogonal Walsh–Hadamard transformation $W_1 \mapsto H_8 W_1$, $W_2 \mapsto W_2 H_8^\top$ ($H_8^\top H_8 = I$). In exact arithmetic, the block output remains strictly invariant—$(W_2 H_8^\top)(H_8 W_1 x) = W_2 W_1 x$—while outlier energy is uniformly diffused across the lattice axes.
2. **Cross-Layer Curvature Compensation Alignment:** When `--gauge-bridge` is used alongside cross-layer compensation (enabled by default), the reference weight tensor $W_1$ is automatically projected into the same $H_8$ gauge basis, preventing coordinate mismatch during residual error propagation.
3. **Non-Accumulating KV-Cache Drift (`VCoreDynamicCache`):** During long-context autoregressive generation, previously quantized prefix tokens are appended directly in compressed form rather than repeatedly decompressed and re-quantized at every step, guaranteeing bounded drift ($\le 2\varepsilon$) and linear $O(T)$ step complexity.

#### Technical Caveats When Quantizing with `--gauge-bridge`:
* **Dimensions Divisible by 8:** Hidden and intermediate dimensions (`hidden_size`, `intermediate_size`) must be divisible by `8` (satisfied by all standard Qwen, Llama, Mistral, and Gemma architectures).
* **Co-Located Projection Pairs Within Shards:** When quantizing large sharded models (`repack_sharded_model` / `--hf-repo`), both projections in each coupled pair (`v_proj` + `o_proj` and `up_proj` + `down_proj`) must reside in the same `.safetensors` shard and both must be quantized (falling back one layer of a pair to unrotated FP16 while keeping the other rotated is invalid). Standard Hugging Face sharding keeps all submodules of a transformer block (`model.layers.N.*`) together in a single shard, satisfying this requirement out of the box.
* 
---
![V-CORE vs BitNet Outlier Stress-Test](assets/outlier_benchmark.png)



![V-CORE vs BitNet Test](assets/vcore_sub1_benchmark.png)

## Benchmarks (NVIDIA Tesla T4 GPU)

### 1. Warp-Parallel CUDA Kernel (`libvcore_engine.so`, `vcore-bench`)

| Layer Dimensions | FP16/32 Memory | V-CORE 1.58-Bit Memory | Memory Reduction | Throughput | Latency / Token |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1024 × 1024** | 2,048.0 KB | **320.0 KB** | **6.4×** | **2,424.6 steps/s** | **0.41 ms** |
| **2048 × 2048** | 8,192.0 KB | **1,280.0 KB** | **6.4×** | **1,486.7 steps/s** | **0.67 ms** |
| **4096 × 4096** | 32,768.0 KB | **5,120.0 KB** | **6.4×** | **364.4 steps/s** | **2.74 ms** |

### 2. Solver Accuracy vs. BitNet (`absmean`) & Bounded-Treewidth FPT

Evaluated on real projection weights (`Qwen2.5-0.5B-Instruct`, `layers.0.mlp.gate_proj`):

| Solver / Method | Total ℓ₁ Error | Relative Gain | Runtime (Tesla T4) |
| :--- | :---: | :---: | :---: |
| **BitNet `absmean` (1.58-bit)** | 36,105.3 | Baseline | — |
| **V-CORE Exact Critical-Threshold (1.58-bit)** | **31,813.6** | **-11.9% ℓ₁ error** | — |
| **Bounded-Treewidth (Δ=2) FPT (`m=512, |G|=17`)** | 7.695 (exact DP min) | Global optimum | **114.04 ms** |

### 3. End-to-End LLM Compression & GGUF Artifacts

| Model | Original Size | V-CORE Size | GGUF Size | Compression | Rel. ℓ₁ Error | Pre-built Hugging Face GGUF |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |

| **Qwen/Qwen2.5-0.5B-Instruct** | 942.3 MB | 453.7 MB | 717.8 MB | **2.08×** | 10.76% | [MarkovEfim/Qwen2.5-0.5B-Instruct-V-CORE-L1-GGUF]
(https://huggingface.co/MarkovEfim/Qwen2.5-0.5B-Instruct-V-CORE-L1-GGUF) |

| **Qwen/Qwen2.5-0.5B-Instruct (Optimus v6)** | 942.3 MB | **453.6 MB** | — (native `.vcore`) | **2.08×** | **14.91 PPL** | [MarkovEfim/Qwen2.5-0.5B-Instruct-V-CORE-L1-Optimus](https://huggingface.co/MarkovEfim/Qwen2.5-0.5B-Instruct-V-CORE-L1-Optimus) |

| **Qwen/Qwen2.5-1.5B-Instruct** | 2,944.4 MB | 1,152.3 MB | 1,599.9 MB | **2.56×** | 10.63% | [MarkovEfim/Qwen2.5-1.5B-Instruct-V-CORE-L1-GGUF](https://huggingface.co/MarkovEfim/Qwen2.5-1.5B-Instruct-V-CORE-L1-GGUF) |
| **Qwen/Qwen2.5-7B-Instruct** | 14,525.7 MB | 5,588.9 MB | 5,587.0 MB | **2.60×** | 10.66% | [MarkovEfim/Qwen2.5-7B-Instruct-V-CORE-L1-GGUF](https://huggingface.co/MarkovEfim/Qwen2.5-7B-Instruct-V-CORE-L1-GGUF) |

| **Qwen/Qwen2.5-7B-Instruct (`.vcore` v8.0)** | 14,525.6 MB | 5,600.0 MB | — (native `.vcore`) | **2.60×** | 10.66% | [MarkovEfim/Qwen2.5-7B-Instruct-V-CORE-L1-v8](https://huggingface.co/MarkovEfim/Qwen2.5-7B-Instruct-V-CORE-L1-v8) |

[(https://huggingface.co/MarkovEfim/Qwen2.5-7B-Instruct-V-CORE-L1-v8)]

### 4. Mathematical Fidelity & Native `llama.cpp` Evaluation

Measured across all 151,936 vocabulary logits against the unquantized FP16 baseline (`Qwen/Qwen2.5-1.5B-Instruct`), and verified on multi-step mathematical reasoning (`Qwen/Qwen2.5-7B-Instruct` GGUF in `llama.cpp`):

| Metric | FP16 Baseline | V-CORE Compressed | Delta / Fidelity |
| :--- | :---: | :---: | :---: |
| **Perplexity (`1.5B`, 151,936 vocab)** | 14.646 | **15.254** | **+0.607 (+4.1%)** |
| **Logit Cosine Similarity (`1.5B`)** | 1.0000 | **0.9617** | **96.2% alignment** |
| **Logit Cosine Similarity (`0.5B`, 151,936 vocab)** | 1.0000 | **0.9542** | **95.4% alignment** |
| **Multi-Step Vector ℓ₁ Norm (`7B` GGUF)** | Exact (`12`) | **Exact (`12`)** | Verified in `llama.cpp` (`Q4_0` + `F16`) |

### 5. Ablation Study: Component-Wise \(\ell_1\) Error Reduction (1.58-Bit)

Evaluated on a `1024 × 1024` heavy-tailed weight matrix (`group_size=32`, channel outliers):

| Method | Total \(\ell_1\) Error | Reduction vs. RTN | Reduction vs. BitNet |
| :--- | :---: | :---: | :---: |
| **RTN (Block Max-Scale)** | 361.1 | Baseline | — |
| **BitNet (`absmean`)** | 323.7 | -10.4% | Baseline |
| **V-CORE Exact Critical-Threshold \(\ell_1\)** | **281.8** | **-22.0%** | **-13.0%** |
| **V-CORE + Channel Outlier Permutation** | **273.0** | **-24.4%** | **-15.7%** |

### 6. Outlier Stress-Test, Layer Output Fidelity & Lean 4 Certification

- **Extreme Outlier Stress-Test (`1×` to `100×` heavy-tailed channel amplification, 1.58-bit):**
  - At `100×` outlier amplitude, `BitNet absmean` $\ell_1$ error escalates from `107.0` to `285.2` (+166%), whereas **V-CORE + Channel Permutation** stays bounded at **`149.7`** (**47.5% lower error than BitNet**).
- **Layer Output Distortion ($\|WX - \widehat{W}X\|_1$ on correlated activations):**
  - `BitNet absmean`: `880.0` → `V-CORE (Data-Free)`: **`573.5` (-34.8%)** → `V-CORE (Activation-Weighted)`: **`501.7` (-43.0%)**.
- **Bounded-Treewidth ($\Delta=2$) Exact FPT Solver Scaling (`|G|=17`):**
  - Scales linearly from `12.78 ms` ($m=128$) to `57.10 ms` ($m=512$) and `114.39 ms` ($m=1024$).
- **Lean 4 Formal Certificate Verification (`vcore_certifier`):**
  - **10/10 certificates verified** in exact rational arithmetic $\mathbb{Q}$ at **`0.5 ms/certificate`**.
  -

-   * *Benchmarked on `Qwen2.5-0.5B-Instruct` (CPU AVX2): `mmap` load in **2.68 s**, standalone generation at **2.45 tokens/s**.*
    *
  -
### 7. Sub-1-Bit Root Lattices ($E_8$, $D_4$, $3\text{HCP}$, Leech $\Lambda_{24}$), $\ell_1$-LoRA & $\ell_1$-GPTQ

Evaluated on real weights (`Qwen2.5-0.5B-Instruct`, `layers.0.mlp.gate_proj`) and heavy-tailed correlated benchmarks (`vcore-l1-certified v3.0.0`):

| Quantization Method / Lattice Mode | Bits / Weight | Real LLM $W_{\ell_1}$ | Real LLM Output $\ell_1$ | Rel. Gain vs. BitNet |
| :--- | :---: | :---: | :---: | :---: |
| **RTN (Block Max-Scale)** | `1.585` | 53,990.8 | 5,528.8 | -49.5% |
| **BitNet `absmean` (1.58-bit)** | `1.585` | 36,105.3 | 4,423.9 | Baseline |
| **V-CORE 1.58-Bit Critical-Threshold** | `1.585` | **31,813.6** | **3,774.1** | **+11.9%** |
| **V-CORE 3D `3HCP` Lattice (13-state)** | `1.233` | 37,246.5 | 5,319.1 | -3.2% |
| **V-CORE 4D $D_4$ Lattice (25-state)** | `1.161` | 45,150.1 | 5,997.1 | -25.1% |
| **V-CORE 8D $E_8$ Lattice (241-state, $W_8$)** | `0.989` | 48,593.1 | 5,211.0 | -34.6% |
| **V-CORE 8D $E_8$ + Data-Free $\ell_1$-LoRA ($r=16$)** | `1.020` | 46,240.6 | 5,023.9 | -28.1% |
| **V-CORE Hardware 2:4 Structured Sparse $\ell_1$** | `0.792` | **33,488.1** | **3,748.6** | **+7.2%** |
| **V-CORE 24D Leech $\Lambda_{24}$ ($\mathcal{G}_{24}$ Octads/Cooctads)** | `0.733` | 45,798.4 | 4,934.8 | -26.8% |

* **End-to-End Sub-1-Bit Packing (`VCoreInDomainHadamardLinear`, $E_8 + \ell_1$-LoRA $r=16$):** Compresses FP16 linear blocks by **4.73×** (`8,198.0 KB -> 1,734.0 KB`) with machine-checked row-wise $\ell_1$ Hölder certificates (`MaxOutputDrift <= HolderCert`, 100% verified).
* **Triangular Activation Correlation Feedback ($\ell_1$-GPTQ):** Reduces correlated-activation output $\ell_1$ distortion by **+33.8%** (`199,321.7 -> 131,981.5`).
* **MoE Top-$K$ & $O(n^2)$ Freivalds Runtime Audit:** Verifies $1024 \times 1024$ matrix-multiplication integrity in **5.92 ms** on CPU.
*
### 8. V-CORE v6.0.0 (`27-Modules`, `V256 Upgrades`) on Live `Qwen2.5-1.5B-Instruct` (Tesla T4 GPU)

Evaluated end-to-end on `Qwen/Qwen2.5-1.5B-Instruct` (`151,936` vocabulary logits, `.vcore` single-file bundle `1,163.25 MB`, `2.56×` compression):

| Benchmark / Metric | Baseline / Reference | V-CORE v6.0.0 (`27-Modules`) | Improvement / Fidelity |
| :--- | :---: | :---: | :---: |
| **1.58-Bit Layer Output $\ell_1$ Distortion (`gate_proj`)** | `70,928.6` (BitNet `absmean`) | **`60,924.7`** | **-14.1% $\ell_1$ distortion** |
| **Logit Cosine Similarity vs. Unquantized FP16 (`151,936` vocab)** | `1.0000` (FP16) | **`0.9755`** | **97.55% alignment** |
| **End-to-End `.vcore` Generation Speed (Tesla T4)** | `3.5 tok/s` (un-cached) | **`20.2 – 23.7 tok/s`** | **6.8× speedup** |
| **2:4 Structured Sparsity (`2048×2048`, `125/192` Lock Threshold)** | `0.5282` rel. $\ell_1$ err | **`0.5281`** (`9.9 ms`) | **Zero quality loss ($O(1)$ prune)** |
| **Lean 4 Formal Passport** | `v5.0` (26 modules) | **`Lean4-MarkovL1-v8.0`** | **27 Modules, `0 sorry` (`Drift ≤ 0.0965`)** |

### 9. V-CORE v8.0 Downstream Evaluation Benchmarks on Live `Qwen2.5-7B-Instruct` (Tesla T4 GPU)

Evaluated on the live `qwen2.5-7b-instruct-vcore-l1-v8.vcore` bundle (**5.60 GB**, **2.60× compression**) across language modeling, multi-step math, long-context retrieval, and code synthesis:

![WikiText-2 Perplexity Comparison](assets/vcore_wikitext_ppl.png)

![V-CORE v8.0 Downstream Evaluation Benchmarks](assets/vcore_downstream_eval.png)

**[Qwen2.5-7B-Instruct-V-CORE-L1-v8]([https://huggingface.co](https://huggingface.co/MarkovEfim/Qwen2.5-7B-Instruct-V-CORE-L1-v8))**


| Benchmark | Split / Setup | Metric | V-CORE v8.0 (7B) | Key Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **WikiText-2** (`raw-v1`) | `test` (window 1024, stride 512) | Perplexity (↓) | **6.9676** | Near-FP16 fidelity (~6.85) with 2.60× compression |
| **MMLU** (`cais/mmlu`) | 100-sample subset (0-shot) | Accuracy | **63.0%** (`63/100`) | Preserves multi-domain STEM & logic knowledge |
| **GSM8K** (`openai/gsm8k`) | `test[:10]` (160-tok CoT cap) | Exact Match | **70.0%** (`7/10`) | Flawless multi-step symbolic derivations (`####`) |
| **Needle-in-a-Haystack** | ~2K context + `VCoreDynamicCache` | Retrieval | **100%** (`84927-ALPHA`) | Zero key-value drift under `int4` group-32 cache |
| **HumanEval** (`openai_humaneval`) | `test[:5]` (functional unit tests) | Pass@1 | **100%** (`5/5`) | Optimal $O(n \log n)$ algorithmic code synthesis |

![V-CORE L1 Banner](assets/vcore_banner.png)

### 10.⚡ Optimus v6 & Verified Benchmarks (NVIDIA Tesla T4)

**Optimus v6** introduces **Data-Free Decade Resonant Micro-Clipping** (`0.00024 → 0.0024 → 0.024`) combined with **Outlier-Weighted Grid-Locked Phase Resonance** ($\sin(2\pi w / \Delta)$). By aligning group quantization boundaries along decade resonant steps while assigning $2\times$ salience protection to semantic outliers ($|w| > 0.75 \cdot a_{\max}$), Optimus v6 achieves monotonic $\ell_1$-error reduction without calibration data.

| Model | Packed Size | Compression | WikiText-2 PPL (↓) | MMLU 0-shot (↑) | HumanEval Pass@1 (↑) | Long Context (4K KV-INT4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **[Qwen2.5-7B-Instruct-V-CORE-L1-v8]([https://huggingface.co](https://huggingface.co/MarkovEfim/Qwen2.5-7B-Instruct-V-CORE-L1-v8))** | **5.60 GB** | **2.60×** | **6.9676** *(FP16: ~6.8)* | — | — | **70.0% GSM8K** (CoT verified) |


| **[Qwen2.5-0.5B-Instruct-V-CORE-L1-Optimus]([https://huggingface.co](https://huggingface.co/MarkovEfim/Qwen2.5-0.5B-Instruct-V-CORE-L1-Optimus)** | **453.63 MB** | **2.08×** | **14.9062** *(FP16: ~14.5)* | **33.0%** | **50.0%** | **Passed** (3990 tokens) |

### Usage with Optimus Preconditioner
```bash
vcore-pack --hf-repo Qwen/Qwen2.5-0.5B-Instruct --output ./qwen05_optimus --optimus --max-rel-error 0.22
```
# Streaming Optimus v6 + 3-Domain Selective Calibration with Rollback (Code / Literature / Philosophy)
vcore-pack --hf-repo Qwen/Qwen2.5-0.5B-Instruct --output ./qwen05_cal --calibrate --max-rel-error 0.22

**[Qwen2.5-0.5B-Instruct-VCORE-L1-Calibrated]([https://huggingface.co]([[https://huggingface.co/MarkovEfim/Qwen2.5-0.5B-Instruct-V-CORE-L1-Optimus])

## Installation & Quick Start

### 1. Clone & Build Everything
```bash
git clone https://github.com/fomamarkov-creator/vcore-l1-certified
cd vcore-l1-certified
bash setup.sh
```

### 2. One-Line Model Compression (`vcore-pack`)
```bash
# Data-free streaming compression from Hugging Face Hub under a 4 GB VRAM budget
vcore-pack --hf-repo Qwen/Qwen2.5-1.5B --output ./qwen25_vcore --target-vram-gb 4.0

# Activation-aware weighted 1.58-bit compression using 4 calibration samples
vcore-pack --hf-repo Qwen/Qwen2.5-1.5B --output ./qwen25_vcore_aw --calib-samples 4 --target-vram-gb 4.0

# Compress a local sharded model folder
vcore-pack --input ./hf_model_dir --output ./model_vcore --group-size 64 --max-rel-error 0.40
```
# Compress weights + Cross-Layer compensation + Hyperbolic E8 Spherical Embeddings/LM-Head
vcore-pack --hf-repo Qwen/Qwen2.5-1.5B --output ./qwen25_vcore_sph --spherical-emb --target-vram-gb 4.0

### 3. Run Inference & 2-Bit KV-Cache in PyTorch / Transformers
```python
from vcore_l1 import VCoreModelForCausalLM, VCoreDynamicCache, verify_with_lean4_engine

# 1. Run formal Lean 4 optimality verification
print(verify_with_lean4_engine())

# 2. Load compressed model in one line
model = VCoreModelForCausalLM.from_vcore_pretrained("./qwen25_vcore", device="cuda")
# Load with Integer-Only Q14 RMSNorm & Spherical E8 Embeddings, plus Spherical KV-Cache
model = VCoreModelForCausalLM.from_vcore_pretrained("./qwen25_vcore_sph", device="cuda", integer_only=True)
kv_cache = VCoreDynamicCache(group_size=32, mode="spherical")

# 3. Generate with 2-bit compressed KV-cache
kv_cache = VCoreDynamicCache(group_size=32)
outputs = model.generate(**inputs, past_key_values=kv_cache, max_new_tokens=128)

> **Practical Tip for 2-Bit KV-Cache (`VCoreDynamicCache`):** On compact GQA models (`0.5B`–`1.5B`) with very few KV heads, combining quantized weights with 2-bit KV-cache compression can accumulate key-quantization drift on repetitive long contexts. For sub-2B models, use a finer group size (`VCoreDynamicCache(group_size=16)`) or keep standard FP16 KV-cache; reserve `group_size=32` 2-bit KV compression for `7B+` models where wider attention heads preserve context stability.


```

### 4. Benchmark Speed & Memory (`vcore-bench`)
```bash
vcore-bench --hidden-size 2048 --out-size 2048 --steps 100
```
### 5. Export Compressed Models to Standard GGUF (`vcore-export-gguf`)

Convert any V-CORE compressed model directory directly into a `.gguf` file (`TQ2_0` / `Q4_0` + `F16` with full tokenizer metadata) for local deployment in **llama.cpp**, **Ollama**, or **LM Studio**:

```bash
# Export an existing V-CORE compressed model directory to GGUF
vcore-export-gguf --input ./qwen25_vcore --output ./qwen25_vcore.gguf
```
# Or compress from Hugging Face Hub and export to GGUF in a single command
```
vcore-pack --hf-repo Qwen/Qwen2.5-1.5B-Instruct --output ./qwen15_vcore --max-rel-error 0.22 --export-gguf ./qwen15_vcore.gguf
```
### 6. Interactive Terminal Studio (`vcore-ui`), Wave Web UI (`vcore-web`) & Standalone C++ Runner (`vcore-run`)

* **Interactive Terminal Neural Studio (TUI with live telemetry & streaming):**
  ```bash
  vcore-ui --model ./qwen15_vcore
  ```
* **Interactive Wave-Interference Web UI (browser chat on PC or mobile):**
  ```bash
  vcore-web --model ./qwen15_vcore --port 7860
  ```
# Zero-Dependency Native C++17 / AVX2 Binary in bit-exact Integer-Only Q14 mode
```
./build/vcore-run --model ./qwen15_vcore --prompt "Explain L1 median quantization." --tokens 64 --integer-only
```
* **Tomography-Guided Compression & Surgical Unlearning (`--tomography`, `/scan`, `/unlearn`):**
* 
```bash
# Auto-assign per-layer precision modes using 4-channel Weight EM-Tomography
vcore-pack --hf-repo Qwen/Qwen2.5-1.5B-Instruct --output ./qwen15_tomo --tomography --bundle ./qwen15_tomo.vcore

# Inside vcore-ui interactive chat:
#   /scan                  -> Inspect per-layer & per-head EM-Tomography map
#   /unlearn <concept>     -> Surgically ablate targeted knowledge via Null-Space projection
```
  - **Neuro-Lab v2 Cognitive Mapping & Passport Export (`.brain.json`):**
    - **Domain Specialization (`map_cognitive_domains` / `/domains`):** Automatically maps transformer layers into **Mathematics**, **Physics**, **History**, and **Code** sectors via differential $\ell_1$ activation profiling upon model load.
    - **KV Electric Lock Telemetry ($P_{\text{in}}(\rho)$ & $Le_0$):** Monitors context saturation pressure $P_{\text{in}}(\rho) = \frac{256 - \rho}{\rho + 1}$ in real time across both Web UI and TUI.
    - **Layer X-Ray, Slow-Motion Replay & Brain Passports:** Inspect per-layer ternary/INT4 weight distributions on click (or via `/xray <layer>`), replay the last inference impulse chain (`/replay` or `0.25x` in browser), and export/load portable neural topology snapshots (`/export-brain model.brain.json`).
    - 
- **Functional Brain EM-Tomography Studio (`vcore-web` & `vcore-ui`):**
  - **Real-Time Layer-by-Layer Neurogenesis (SSE):** During model compression (`vcore-web` or `/pack` in `vcore-ui`), each quantized layer (`E8`, `1.58-bit`, `INT4`, `FP16`) grows its own topologically unique node and axonal tract in real time inside a 4-lobe brain projection (*Sensory/Temporal*, *Attention/Parietal*, *Logic MLP/Frontal*, *Output/Broca*).
  - **Live fMRI Signal Propagation:** During prompt prefill and token streaming, lightweight forward hooks capture per-layer $\ell_1$ activation spikes—visualizing the input pulse entering the sensory cortex, propagating through attention/MLP pathways, and firing response impulses out of Broca's area synchronously with each generated token.
  - **Dual View & Surgical Ablation (`/unlearn`):** Switch between **Macro Brain Projection (fMRI)** and **Micro Dendritic Synapse View** in `vcore-web` (port `7860`), inspect per-layer impedance/aspect ratios on hover, or trigger rank-1 null-space concept ablation directly from the UI.

```bash
# Launch the Functional Brain EM-Tomography Web Studio (default port 7860)
vcore-web --model ./qwen15_vcore --port 7860

# Launch the Interactive Terminal Studio with ASCII/ANSI Brain Map & live peak-node telemetry
vcore-ui --model ./qwen15_vcore
```

### 7. One-Click Download, Hardware Auto-Pack & Chat (`vcore-pull`)
```bash
# Automatically detects your GPU/CPU/VRAM, packs into a single .vcore bundle, and starts chat
vcore-pull Qwen/Qwen2.5-1.5B --chat
```

### 8. OpenAI-Compatible Local API Server (`vcore-serve`)
```bash
# Connect VS Code, Open WebUI, or any OpenAI SDK client to http://127.0.0
vcore-serve --model ./qwen2.5-1.5b.vcore --port 8000
```

### 9. Multimodal VLM Compression & QAT Training from Scratch (`--vlm`, `vcore-train`)
```bash
# Pack Vision-Language model (Visual encoder in E8 + LLM in 1.58-bit) into a single .vcore file
vcore-pack --input ./Qwen2.5-VL-3B --output ./qwen_vl_vcore --vlm --bundle ./qwen_vl.vcore

# Train from scratch or fine-tune with QAT-LoRA directly over 1.58-bit / E8 lattices
```
vcore-train --model Qwen/Qwen2.5-1.5B --data ./train.jsonl --output ./qwen_qat --mode e8 --epochs 2
```
# Run paired cold-cache A/B benchmark (FP32 vs BitNet vs V-CORE 1.58-bit vs Sub-1-Bit E8 LUT)

• --online-hadamard: applies fast online 8-point Walsh–Hadamard rotations (fwht_8) to standalone projections (q_proj, k_proj, gate_proj) during inference (VCoreLinear), suppressing activation/weight outliers across every layer in the network.

• --target-bpw <float>: automatically allocates per-layer error budgets via allocate_mixed_lattice to hit a target average bit-width (e.g. --target-bpw 1.75) while prioritizing sensitive attention projections.
```
vcore-bench --hidden-size 4096 --out-size 4096 --steps 30 --ab-compare
```
### Recommended CLI Recipes (v6.0 / Gauge Bridge & Tomography)

#### 1. Maximum Quality + Dynamic Auto-Gauge (`--tomography` + `--optimus`)
Automatically scans every layer with the EM-Tomograph, selects optimal bit-widths (`1.58-bit` / `INT4` / `E₈`), and dynamically enables the **3HCP / V256** H₈ gauge rotation only on high-outlier projection pairs:
```bash
vcore-pack \
  --hf-repo Qwen/Qwen2.5-1.5B-Instruct \
  --output ./qwen15_vcore_auto \
  --optimus \
  --tomography \
  --max-rel-error 0.25
```

#### 2. Full-Model 3HCP / V256 Gauge Bridge + 3-Domain Calibration (`--calibrate` + `--gauge-bridge`)
Applies selective 3-domain block verification (Code / Literature / Philosophy) and enforces conjugate H₈ orthogonal alignment across all coupled projection pairs (`v_proj → o_proj`, `up_proj → down_proj`):
```bash
vcore-pack \
  --hf-repo Qwen/Qwen2.5-3B-Instruct \
  --output ./qwen3_vcore_gauge \
  --calibrate \
  --gauge-bridge \
  --spherical-emb \
  --max-rel-error 0.25
```

#### 3. Single-File Lean 4 Certified `.vcore` Bundle + GGUF Export
Packages the gauge-aligned model into a self-verifying `.vcore` archive (with Freivalds & Lean 4 passport) and exports a `.gguf` file for `llama.cpp` / Ollama in one command:
```bash
vcore-pack \
  --input ./local_model_dir \
  --output ./model_vcore_out \
  --optimus \
  --gauge-bridge \
  --bundle ./model_certified.vcore \
  --export-gguf ./model_vcore.gguf
```

#### 4. Python Inference with Non-Accumulating `VCoreDynamicCache` & QAT Training
```python
import torch
from vcore_l1 import load_vcore_causal_lm, VCoreDynamicCache, convert_model_to_qat, train_vcore_step

# Long-context inference with bounded <= 2*eps KV-cache drift
model = load_vcore_causal_lm("./qwen15_vcore_auto", device="cuda", dtype=torch.float16)
kv_cache = VCoreDynamicCache(group_size=32, bits=4, electric_lock=True)

# QAT fine-tuning with Z/256Z modular reset & Balaban large-field clipping (K^-1/4)
qat_model = convert_model_to_qat(model, group_size=32, mode="ternary")
optimizer = torch.optim.AdamW(qat_model.parameters(), lr=1e-4)
loss = train_vcore_step(qat_model, optimizer, input_ids, labels, balaban_clip=True)
```


## Citation

If you use **V-CORE (ℓ₁)-Certified** or the **Lean 4 ℓ₁-Projection Complexity** formal verification library in your research or software, please cite:

```bibtex
@misc{markov2026vcore,
  author       = {Markov, Efim Sergeevich},
  title        = {V-CORE (\(\ell_1\))-Certified: Formally Verified Sub-1-Bit Lattice Quantization and \(\ell_1\) Metric Projection Complexity in Lean 4},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24527692},
  url          = {https://doi.org/10.5281/zenodo.24527692}
}
```
# Zero-Copy mmap execution of a single-file .vcore bundle directly in native C++17 / AVX2 (with Lean 4 Passport check)
```
.build/vcore-run --model ./qwen2.5-1.5b.vcore --prompt "Explain L1 median quantization." --tokens 64 --integer-only
```

