# Copyright (C) 2026 Efim Sergeevich Markov (ef.87@mail.ru)
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).

import gc
import re
from typing import List, Optional, Set, Tuple
import torch
import torch.nn as nn


DEFAULT_3DOMAIN_CALIBRATION_TEXTS = [
    "Python code optimization requires understanding CUDA layout and memory blocks.",
    "The old library was quiet, filled with the scent of ancient books and forgotten stories.",
    "Human consciousness stems from complex neurological patterns and structural resonance.",
]


class OptimusLinearSelector(nn.Module):
    """
    Линейный селектор жёсткого усечения (Теорема 3.2, Optimus V-Core):
    обнуляет компоненты с амплитудой |w| <= theta перед шагом резонанса и квантования.
    """

    def __init__(self, theta: float = 1e-4):
        super().__init__()
        self.theta = float(theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.theta <= 0.0:
            return x
        return torch.where(torch.abs(x) > self.theta, x, torch.zeros_like(x))


@torch.no_grad()
def synthesize_optimus_projector_q(
    dim_n: int,
    dim_m: Optional[int] = None,
    zeta: float = 1.024,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Синтезирует ортогональный проектор Q = (I - q @ q.T) * zeta (Optimus v146)
    на чистом PyTorch без зависимости от CuPy.
    """
    if dim_m is None or dim_m >= dim_n:
        dim_m = max(1, dim_n // 2)

    dev = device or torch.device("cpu")
    t = torch.linspace(0.0, 2.0 * torch.pi, dim_n, device=dev, dtype=torch.float32)
    harmonics = torch.arange(1, dim_m + 1, device=dev, dtype=torch.float32).unsqueeze(0)
    basis = torch.sin(t.unsqueeze(1) * harmonics * float(zeta))

    q, _ = torch.linalg.qr(basis, mode="reduced")
    proj = torch.eye(dim_n, device=dev, dtype=torch.float32) - (q @ q.T)
    return proj * float(zeta)


@torch.no_grad()
def _weighted_group_l1_error(g_orig: torch.Tensor, g_deq: torch.Tensor, raw_amax: torch.Tensor) -> torch.Tensor:
    """
    Считает L1-ошибку группы с повышенной защитой семантических выбросов (|w| > 0.75 * amax -> вес 2.0),
    чтобы микро-клиппинг применялся только тогда, когда выгода на сетке перекрывает сдвиг пика.
    """
    salience = torch.where(torch.abs(g_orig) > 0.75 * raw_amax, 2.0, 1.0)
    return torch.sum(torch.abs(g_orig - g_deq) * salience, dim=-1)


@torch.no_grad()
def _optimus_v6_resonant_microclip(
    w: torch.Tensor,
    base_alpha: float = 0.024,
    group_size: int = 32,
) -> Tuple[torch.Tensor, bool]:
    """
    Optimus v6 — Resonant Micro-Clipping (0.024 -> 0.0024 -> 0.00024) + Grid-Locked Wave:
    1. Подбирает резонансную подстройку амплитуды gamma = 1.0 - step для каждой группы из 32 весов
       по декадной резонансной шкале step in {0.00024, 0.0024, 0.024} (gamma in {0.99976, 0.9976, 0.976}),
       совмещая сетку INT4 с распределением весов без разрушения выбросов.
    2. Накладывает фазовый синус-резонанс на частоте сетки sin(2*pi*w / delta) на внутренние веса группы.
    3. Гарантирует строгое монотонное снижение взвешенной L1-ошибки для каждой группы.
    """
    rows, cols = w.shape
    pad = (group_size - (cols % group_size)) % group_size
    w_p = torch.nn.functional.pad(w, (0, pad)) if pad > 0 else w

    g_orig = w_p.view(rows, -1, group_size)
    raw_amax = torch.amax(torch.abs(g_orig), dim=-1, keepdim=True).clamp(min=1e-8)

    raw_delta = raw_amax / 7.0
    raw_deq = torch.clamp(torch.round(g_orig / raw_delta), -8.0, 7.0) * raw_delta
    best_err = _weighted_group_l1_error(g_orig, raw_deq, raw_amax)
    best_g = g_orig.clone()
    changed = False

    a0 = abs(float(base_alpha)) if base_alpha != 0.0 else 0.024
    for step in (a0 * 0.01, a0 * 0.1, a0):
        if step >= 0.05:
            continue
        gamma = 1.0 - step
        bound = raw_amax * gamma
        g_clip = torch.clamp(g_orig, -bound, bound)
        delta = bound / 7.0
        deq = torch.clamp(torch.round(g_clip / delta), -8.0, 7.0) * delta
        err = _weighted_group_l1_error(g_orig, deq, raw_amax)
        improved = err < best_err
        if torch.any(improved):
            best_err = torch.where(improved, err, best_err)
            best_g = torch.where(improved.unsqueeze(-1), g_clip, best_g)
            changed = True

    if base_alpha != 0.0:
        cur_amax = torch.amax(torch.abs(best_g), dim=-1, keepdim=True).clamp(min=1e-8)
        delta = cur_amax / 7.0
        inner_mask = (torch.abs(best_g) > 1e-5) & (torch.abs(best_g) < 0.90 * cur_amax)
        grid_wave = torch.sin((2.0 * 3.141592653589793 * best_g) / delta)
        alpha_norm = min(0.25, abs(float(base_alpha)) * 5.0)

        for mult in (0.1, 0.25, 0.5, 1.0):
            shift = grid_wave * (delta * alpha_norm * mult)
            g_cand = torch.where(inner_mask, best_g + shift, best_g)
            deq = torch.clamp(torch.round(g_cand / delta), -8.0, 7.0) * delta
            err = _weighted_group_l1_error(g_orig, deq, raw_amax)
            improved = err < best_err
            if torch.any(improved):
                best_err = torch.where(improved, err, best_err)
                best_g = torch.where(improved.unsqueeze(-1), g_cand, best_g)
                changed = True

    return best_g.view(rows, -1)[:, :cols], changed
def _extract_block_index(layer_name: str) -> Optional[int]:
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name)
    if match:
        return int(match.group(1))
    return None


@torch.no_grad()
def apply_optimus_resonance_filter(
    w_f32: torch.Tensor,
    layer_name: str = "",
    alpha: float = 0.024,
    theta: float = 1e-4,
    use_qr_projector: bool = False,
    zeta: float = 1.024,
    allowed_blocks: Optional[Set[int]] = None,
) -> Tuple[torch.Tensor, bool]:
    """
    Потоковый препроцессор Optimus v6 (Resonant Micro-Clipping 0.024/0.0024 + Grid-Locked Resonance):
    1. Изолирует norm, bias, embed_tokens и lm_head, а также блоки, отклонённые 3-доменной калибровкой.
    2. Применяет линейный селектор усечения |w| > theta.
    3. Выполняет декадный микро-клиппинг (0.00024 / 0.0024 / 0.024) с двойной защитой выбросов
       и фазовый резонанс на сетке INT4.
    4. Опционально применяет ортогональный проектор Q (для матриц <= 2048).
    """
    lname = layer_name.lower()
    if w_f32.ndim != 2 or any(tag in lname for tag in ("norm", "embed", "bias", "lm_head")):
        return w_f32, False

    if allowed_blocks is not None:
        b_idx = _extract_block_index(layer_name)
        if b_idx is not None and b_idx not in allowed_blocks:
            return w_f32, False

    w_work = w_f32
    if theta > 0.0:
        w_work = torch.where(torch.abs(w_work) > theta, w_work, torch.zeros_like(w_work))

    w_work, opt_applied = _optimus_v6_resonant_microclip(w_work, base_alpha=alpha, group_size=32)

    if use_qr_projector and w_work.size(1) <= 2048:
        q_mat = synthesize_optimus_projector_q(w_work.size(1), zeta=zeta, device=w_work.device)
        w_work = w_work @ q_mat

    return w_work, (opt_applied or theta > 0.0)


@torch.no_grad()
def select_optimus_blocks_3domain(
    model_path_or_repo: str,
    alpha: float = 0.024,
    theta: float = 1e-4,
    use_qr_projector: bool = False,
    zeta: float = 1.024,
    token: Optional[str] = None,
    texts: Optional[List[str]] = None,
) -> Set[int]:
    """
    Трёхдоменная селективная калибровка с откатом (Код / Литература / Философия):
    прогоняет каждый блок layers[i] с фильтром Optimus v6, фиксирует блок ТОЛЬКО если
    средний Loss по 3 доменам строго снизился (new_loss < best_loss), иначе откатывает.
    Возвращает множество индексов принятых блоков.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    print(f"[CALIBRATE] Загрузка модели для 3-доменной проверки блоков ({device.type.upper()})...")
    tokenizer = AutoTokenizer.from_pretrained(model_path_or_repo, token=token, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path_or_repo,
        torch_dtype=dtype,
        device_map="auto" if device.type == "cuda" else None,
        token=token,
        trust_remote_code=True,
    )
    if device.type != "cuda":
        model.to(device)
    model.eval()

    cal_texts = texts or DEFAULT_3DOMAIN_CALIBRATION_TEXTS
    inputs_list = []
    for t in cal_texts:
        enc = tokenizer(t, return_tensors="pt").to(device)
        enc["labels"] = enc["input_ids"].clone()
        inputs_list.append(enc)

    def _eval_avg_loss() -> float:
        total = 0.0
        for ins in inputs_list:
            total += float(model(**ins).loss.item())
        return total / len(inputs_list)

    start_loss = _eval_avg_loss()
    best_loss = start_loss
    accepted_blocks: Set[int] = set()
    print(f"[CALIBRATE] Базовый 3-доменный Loss: {start_loss:.4f}")

    layers = getattr(getattr(model, "model", model), "layers", None)
    if layers is not None:
        for idx, block in enumerate(layers):
            linear_mods = {
                name: mod
                for name, mod in block.named_modules()
                if isinstance(mod, nn.Linear)
                and not any(tag in name.lower() for tag in ("norm", "embed", "bias", "lm_head"))
            }
            if not linear_mods:
                continue

            backups = {name: mod.weight.data.clone() for name, mod in linear_mods.items()}

            for name, mod in linear_mods.items():
                w_orig = mod.weight.data
                w_f32 = w_orig.detach().to(torch.float32)
                w_filt, changed = apply_optimus_resonance_filter(
                    w_f32,
                    layer_name=f"layers.{idx}.{name}",
                    alpha=alpha,
                    theta=theta,
                    use_qr_projector=use_qr_projector,
                    zeta=zeta,
                )
                if changed:
                    w_orig.copy_(w_filt.to(w_orig.dtype))

            new_loss = _eval_avg_loss()
            if new_loss < best_loss:
                best_loss = new_loss
                accepted_blocks.add(idx)
                print(f"[CALIBRATE] Блок {idx:02d}: [УСПЕХ] Loss -> {best_loss:.4f}")
            else:
                for name, orig_w in backups.items():
                    linear_mods[name].weight.data.copy_(orig_w)
                print(f"[CALIBRATE] Блок {idx:02d}: [ОТКАТ] (Loss {new_loss:.4f} >= {best_loss:.4f})")

            del backups

    print(
        f"[CALIBRATE] Итог: принято блоков = {len(accepted_blocks)}/{len(layers) if layers is not None else 0} "
        f"| Loss: {start_loss:.4f} -> {best_loss:.4f} | Принятые: {sorted(accepted_blocks)}"
    )

    del model, tokenizer, inputs_list
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return accepted_blocks
        
