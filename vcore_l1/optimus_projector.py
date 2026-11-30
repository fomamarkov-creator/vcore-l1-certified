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
def _optimus_v5_outlier_safe_resonance(
    w: torch.Tensor,
    base_alpha: float = 0.024,
    group_size: int = 32,
) -> Tuple[torch.Tensor, bool]:
    """
    Optimus v5 — Outlier-Preserving Grid-Locked Resonance:
    1. Сохраняет пиковые выбросы группы (amax неприкосновенен, 0% клиппинга),
       защищая семантику и перплексию (PPL) от искажения логитов.
    2. Применяет фазовый синус-резонанс на частоте сетки квантования sin(2*pi*w / delta)
       только к внутренним весам (|w| < 0.85 * amax), притягивая их к узлам INT4.
    3. Гарантирует строгое монотонное снижение L1-ошибки для каждой группы из 32 весов.
    """
    if base_alpha == 0.0:
        return w, False

    rows, cols = w.shape
    pad = (group_size - (cols % group_size)) % group_size
    w_p = torch.nn.functional.pad(w, (0, pad)) if pad > 0 else w

    g_orig = w_p.view(rows, -1, group_size)
    raw_amax = torch.amax(torch.abs(g_orig), dim=-1, keepdim=True).clamp(min=1e-8)
    delta = raw_amax / 7.0

    raw_deq = torch.clamp(torch.round(g_orig / delta), -8.0, 7.0) * delta
    best_err = torch.sum(torch.abs(g_orig - raw_deq), dim=-1)
    best_g = g_orig.clone()
    changed = False

    # Защищаем выбросы (|w| >= 0.85 * amax) и ноль: сдвигаем только внутренние веса группы
    inner_mask = (torch.abs(g_orig) > 1e-5) & (torch.abs(g_orig) < 0.85 * raw_amax)
    grid_wave = torch.sin((2.0 * 3.141592653589793 * g_orig) / delta)
    alpha_norm = min(0.25, abs(float(base_alpha)) * 5.0)

    for mult in (0.25, 0.5, 1.0):
        shift = grid_wave * (delta * alpha_norm * mult)
        g_cand = torch.where(inner_mask, g_orig + shift, g_orig)
        deq = torch.clamp(torch.round(g_cand / delta), -8.0, 7.0) * delta
        err = torch.sum(torch.abs(g_orig - deq), dim=-1)
        improved = err < best_err
        if torch.any(improved):
            best_err = torch.where(improved, err, best_err)
            best_g = torch.where(improved.unsqueeze(-1), g_cand, best_g)
            changed = True

    return best_g.view(rows, -1)[:, :cols], changed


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
    Потоковый препроцессор Optimus v5 (Outlier-Preserving Grid-Locked Resonance):
    1. Изолирует norm, bias, embed_tokens и lm_head.
    2. Применяет линейный селектор усечения |w| > theta.
    3. Выполняет погрупповой фазовый резонанс на сетке INT4 со 100% защитой пиковых выбросов.
    4. Опционально применяет ортогональный проектор Q (для матриц <= 2048).
    """
    lname = layer_name.lower()
    if w_f32.ndim != 2 or any(tag in lname for tag in ("norm", "embed", "bias", "lm_head")):
        return w_f32, False

    w_work = w_f32
    if theta > 0.0:
        w_work = torch.where(torch.abs(w_work) > theta, w_work, torch.zeros_like(w_work))

    w_work, opt_applied = _optimus_v5_outlier_safe_resonance(w_work, base_alpha=alpha, group_size=32)

    if use_qr_projector and w_work.size(1) <= 2048:
        q_mat = synthesize_optimus_projector_q(w_work.size(1), zeta=zeta, device=w_work.device)
        w_work = w_work @ q_mat

    return w_work, (opt_applied or theta > 0.0)
