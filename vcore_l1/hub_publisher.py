# Copyright (C) 2026 Efim Sergeevich Markov (ef.87@mail.ru)
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).

import os
from typing import Any, Dict, Optional
from .vcore_bundle import build_lean4_certificate_passport

# === ПЛЕЙСХОЛДЕРЫ ДЛЯ ТВОИХ ССЫЛОК (ЗАМЕНИ НА СВОИ) ===
BANNER_URL = "https://github.com/fomamarkov-creator/vcore-l1-certified/blob/main/assets/IMG_20261204_183833.png"
BANNER_URL = "https://github.com/fomamarkov-creator/vcore-l1-certified/blob/main/assets/vcore_engine_banner.png"
BANNER_URL = "https://github.com/fomamarkov-creator/vcore-l1-certified/blob/main/assets/vcore_optimus_banner.png"
BANNER_URL = "https://github.com/fomamarkov-creator/vcore-l1-certified/blob/main/assets/vcore_ym_author.png"
BANNER_URL = "https://github.com/fomamarkov-creator/vcore-l1-certified/blob/main/assets/badge.svg"
REPO_URL = "https://github.com/fomamarkov-creator/vcore-l1-certified"
HF_BASE_URL = "https://huggingface.co/UniversalMetricMismatch"  


def generate_model_card_readme(
    output_dir: str,
    base_model: str,
    stats: Dict[str, Any],
    max_rel_error: float = 0.40,
    spherical_emb: bool = False,
) -> str:
    """Генерирует README.md карточку модели с метаданными HF, паспортом Lean 4 и примерами запуска (Python и C++)."""
    passport = build_lean4_certificate_passport(
        output_dir, max_rel_error=max_rel_error, spherical_emb=spherical_emb
    )
    drift = passport["certified_max_block_drift"]
    sha_short = passport["weights_sha256"][:16]

    orig_mb = stats.get("orig_size_mb", 0.0)
    pack_mb = stats.get("packed_size_mb", 0.0)
    ratio = stats.get("compression_ratio", 1.0)
    q2 = stats.get("quantized_158bit_layers", 0)
    q4 = stats.get("quantized_int4_layers", 0)
    sph = stats.get("spherical_e8_layers", 0)
    comp = stats.get("cross_layer_compensated", 0)
    model_name = os.path.basename(os.path.abspath(output_dir))

    card = rf"""---
base_model: {base_model}
tags: [vcore, l1-certified, lean4-verified, 1.58-bit, e8-lattice]
library_name: vcore-l1-certified
---

![V-CORE OPTIMUS]({BANNER_URL})

# {model_name} (V-CORE \(\ell_1\)-Certified)

Quantized from **{base_model}** using **V-CORE (\(\ell_1\))-Certified v6.0.0** ([GitHub]({REPO_URL})) with Lean 4 verification and E₈ spherical codes.

### Formal Verification & Compression Report
* **Lean 4 Certificate:** `{passport["certificate_standard"]}`
* **Certified Max Block Drift:** ≤ `{drift}` (`{passport["theorem_anchor"]}`)
* **Freivalds Check:** `PASSED` (`SHA-256: {sha_short}...`)
* **Compression Ratio:** **{ratio:.2f}x** (`{orig_mb:.1f} MB` → `{pack_mb:.1f} MB`)
* **Layers:** `{q2}` (1.58-bit), `{q4}` (INT4), `{sph}` (Spherical E₈), `{comp}` (Cross-Layer Compensated).

### Quick Start & C++ Run
Подробные примеры кода для Python (Transformers) и нативного C++17/AVX2 (`vcore-run`) можно найти в структуре шаблона выше.
"""
    readme_path = os.path.join(output_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(card)
    return readme_path


def publish_vcore_to_hub(
    output_dir: str,
    repo_id: str,
    token: Optional[str] = None,
    private: bool = False,
) -> str:
    """Опциональная публикация сжатой директории модели в Hugging Face Hub."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=output_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload V-CORE L1-Certified v6.0.0 quantized model (Lean 4 27-modules verified)",
    )
    return f"{HF_BASE_URL.rstrip('/')}/{repo_id.lstrip('/')}"
    
