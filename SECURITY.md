# Security Policy

## Supported Versions

Security updates and formal verification patches are provided for the latest release series of **V-CORE (ℓ₁)-Certified**:

| Version | Lean Core | Supported |
| :--- | :--- | :--- |
| **v6.0.x / v8.0** | `Lean4-MarkovL1-v8.0` (27 modules) | :white_check_mark: Yes |
| **v5.0.x** | `v5.0` (24–26 modules) | :x: No (Please upgrade) |
| **< v5.0** | Legacy | :x: No |

## Scope & Threat Model

Because **V-CORE** executes native C++17 (`mmap` `.vcore` bundles), CUDA kernels, and local API servers (`vcore-serve`, `vcore-web`), we pay special attention to:

* **Bundle Integrity & Memory Safety:** Out-of-bounds reads or malformed headers when memory-mapping untrusted `.vcore` or `.safetensors` files (`vcore_bundle_mmap.hpp`).
* **Formal Certificate Bypass:** Any discrepancy between a model's embedded Lean 4 passport (`certified_max_block_drift` / Freivalds SHA-256 audit) and runtime execution.
* **Web UI & API Exposure:** Input validation and local network binding in `vcore-serve` (OpenAI-compatible endpoint) and `vcore-web` (Neuro-Lab studio).

> **Note on Network Exposure:** `vcore-serve` and `vcore-web` are designed for local or trusted LAN inference. If exposing endpoints externally, always place them behind an authenticated reverse proxy with TLS.

## Reporting a Vulnerability

If you discover a security vulnerability, memory corruption bug, or formal soundness issue:

1. **Please do not open a public GitHub Issue** with exploit details.
2. Report the issue privately via **GitHub Security Advisories** (*Security → Advisories → Report a vulnerability*) or contact the maintainer directly via the profile contact details listed on [GitHub (@fomamarkov-creator)](https://github.com) / ORCID (`0009-0005-2235-5464`).
3. Include steps to reproduce, affected version/commit hash, and any relevant logs or `.vcore` header dumps.

We aim to acknowledge vulnerability reports within **48 hours** and provide a verified patch or advisory promptly.
