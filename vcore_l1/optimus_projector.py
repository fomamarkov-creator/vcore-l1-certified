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
    на чистом PyTorch (CUDA / MPS / CPU) без зависимости от CuPy.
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
def _select_best_layer_alpha(w: torch.Tensor, base_alpha: float) -> float:
    """
    Послойный поиск оптимального резонансного смещения (по аналогии с find_optimal_resonant_scale):
    масштабирует base_alpha по std(W) (0.024 -> 0.0024 при std ~ 0.024) и выбирает
    кандидата с минимальным относительным искажением дисперсии и пикового импеданса.
    """
    w_std = float(torch.std(w).item())
    if w_std <= 1e-8 or base_alpha == 0.0:
        return 0.0

    # Авто-масштабирование: при std ~ 0.024 превращает 0.024 в 0.0024
    alpha_0 = float(base_alpha) * min(1.0, w_std / 0.24)
    active = torch.abs(w) > 1e-5
    sin_term = torch.sin(w * 3.141592653589793)

    orig_l1 = float(torch.sum(torch.abs(w)).item()) + 1e-8
    orig_peak = float(torch.max(torch.abs(w)).item()) + 1e-8

    best_alpha = 0.0
    best_score = float("inf")

    for mult in (0.5, 1.0, 1.5):
        cand_a = alpha_0 * mult
        w_cand = torch.where(active, w + sin_term * cand_a, w)
        rel_l1_drift = float(torch.sum(torch.abs(w_cand - w)).item()) / orig_l1
        new_peak = float(torch.max(torch.abs(w_cand)).item()) + 1e-8
        peak_drift = abs(new_peak - orig_peak) / orig_peak

        # Штрафуем слой, если относительный сдвиг превышает 4.5% (защита от порчи слоя)
        if rel_l1_drift > 0.045 or peak_drift > 0.045:
            continue

        # Выбираем максимальный полезный резонанс в пределах безопасного коридора дрейфа
        score = abs(rel_l1_drift - 0.024) + 0.5 * peak_drift
        if score < best_score:
            best_score = score
            best_alpha = cand_a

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
    Потоковый самоадаптирующийся препроцессор Optimus:
    1. Изолирует norm, bias, embed_tokens и lm_head.
    2. Применяет линейный селектор усечения |w| > theta.
    3. Подбирает безопасное смещение alpha для каждого слоя индивидуально (с авто-обходом при риске порчи).
    4. Опционально (для матриц <= 2048) применяет ортогональный проектор Q.
    """
    lname = layer_name.lower()
    if w_f32.ndim != 2 or any(tag in lname for tag in ("norm", "embed", "bias", "lm_head")):
        return w_f32, False

    w_work = w_f32
    if theta > 0.0:
        w_work = torch.where(torch.abs(w_work) > theta, w_work, torch.zeros_like(w_work))

    best_alpha = _select_best_layer_alpha(w_work, alpha)
    if best_alpha != 0.0:
        active = torch.abs(w_work) > 1e-5
        res_shift = torch.sin(w_work * 3.141592653589793) * best_alpha
        w_work = torch.where(active, w_work + res_shift, w_work)

    if use_qr_projector and w_work.size(1) <= 2048:
        q_mat = synthesize_optimus_projector_q(w_work.size(1), zeta=zeta, device=w_work.device)
        w_work = w_work @ q_mat

    return w_work, (best_alpha != 0.0 or theta > 0.0)
    
