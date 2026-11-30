# Copyright (C) 2026 Efim Sergeevich Markov (ef.87@mail.ru)
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).

from typing import Optional, Tuple
import torch
import torch.nn as nn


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
def _simulate_int4_l1_error_per_row(w_orig: torch.Tensor, w_cand: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """
    Быстрая поканальная (per-row) симуляция группового INT4 квантования:
    возвращает вектор L1-ошибки [out_features] между исходным w_orig и деквантованным w_cand.
    """
    rows, cols = w_cand.shape
    pad = (group_size - (cols % group_size)) % group_size
    if pad > 0:
        w_p = torch.nn.functional.pad(w_cand, (0, pad))
    else:
        w_p = w_cand

    g = w_p.view(rows, -1, group_size)
    amax = torch.amax(torch.abs(g), dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 7.0
    q = torch.clamp(torch.round(g / scale), -8.0, 7.0)
    deq = (q * scale).view(rows, -1)[:, :cols]
    return torch.sum(torch.abs(w_orig - deq), dim=1)


@torch.no_grad()
def _select_per_row_resonant_alpha(w: torch.Tensor, base_alpha: float, group_size: int = 32) -> torch.Tensor:
    """
    Поканальный (per-row) замкнутый подбор резонансного смещения Optimus:
    для каждой строки матрицы независимо выбирает коэффициент из сетки
    {0.0, 0.25, 0.5, 1.0, 1.5} * alpha_row, который реально снижает L1-ошибку
    после группового INT4 квантования.
    """
    rows = w.size(0)
    if base_alpha == 0.0:
        return torch.zeros((rows, 1), device=w.device, dtype=w.dtype)

    row_std = torch.std(w, dim=1, keepdim=True)
    alpha_row = float(base_alpha) * torch.clamp(row_std / 0.24, max=1.0)
    alpha_row = torch.where(row_std > 1e-8, alpha_row, torch.zeros_like(alpha_row))

    active = torch.abs(w) > 1e-5
    sin_term = torch.sin(w * 3.141592653589793)

    best_alpha = torch.zeros_like(alpha_row)
    best_err = _simulate_int4_l1_error_per_row(w, w, group_size=group_size)

    for mult in (0.25, 0.5, 1.0, 1.5):
        cand_a = alpha_row * mult
        w_cand = torch.where(active, w + sin_term * cand_a, w)
        cand_err = _simulate_int4_l1_error_per_row(w, w_cand, group_size=group_size)
        improved = cand_err < best_err
        best_err = torch.where(improved, cand_err, best_err)
        best_alpha = torch.where(improved.unsqueeze(1), cand_a, best_alpha)

    return best_alpha


@torch.no_grad()
def apply_optimus_resonance_filter(
    w_f32: torch.Tensor,
    layer_name: str = "",
    alpha: float = 0.024,
    theta: float = 1e-4,
    use_qr_projector: bool = False,
    zeta: float = 1.024,
) -> Tuple[torch.Tensor, bool]:
    """
    Поканальный INT4-замкнутый препроцессор Optimus v3:
    1. Изолирует norm, bias, embed_tokens и lm_head.
    2. Применяет мягкое подавление экстремальных выбросов (> 4.5 * row_std) для стабилизации INT4 scale.
    3. Применяет линейный селектор усечения |w| > theta.
    4. Подбирает оптимальное резонансное смещение для КАЖДОЙ строки матрицы по минимуму реальной ошибки INT4.
    """
    lname = layer_name.lower()
    if w_f32.ndim != 2 or any(tag in lname for tag in ("norm", "embed", "bias", "lm_head")):
        return w_f32, False

    w_work = w_f32

    # 1. Мягкая защита от одиночных выбросов, растягивающих шаг квантования группы
    row_std = torch.std(w_work, dim=1, keepdim=True).clamp(min=1e-8)
    clip_bound = 4.5 * row_std
    w_work = torch.clamp(w_work, -clip_bound, clip_bound)

    # 2. Жесткое усечение подпорогового шума
    if theta > 0.0:
        w_work = torch.where(torch.abs(w_work) > theta, w_work, torch.zeros_like(w_work))

    # 3. Поканальный подбор резонанса, гарантированно снижающий ошибку INT4
    best_alpha_vec = _select_per_row_resonant_alpha(w_work, alpha, group_size=32)
    applied = bool(torch.any(best_alpha_vec != 0.0).item())
    if applied:
        active = torch.abs(w_work) > 1e-5
        res_shift = torch.sin(w_work * 3.141592653589793) * best_alpha_vec
        w_work = torch.where(active, w_work + res_shift, w_work)

    if use_qr_projector and w_work.size(1) <= 2048:
        q_mat = synthesize_optimus_projector_q(w_work.size(1), zeta=zeta, device=w_work.device)
        w_work = w_work @ q_mat

    return w_work, (applied or theta > 0.0)
                                   
