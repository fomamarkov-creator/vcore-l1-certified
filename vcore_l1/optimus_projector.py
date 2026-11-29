# Copyright (C) 2026 Efim Sergeevich Markov (ef.87@mail.ru)
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).

from typing import Optional,Tuple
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
def apply_optimus_resonance_filter(
    w_f32: torch.Tensor,
    layer_name: str = "",
    alpha: float = 0.024,
    theta: float = 1e-4,
    use_qr_projector: bool = False,
    zeta: float = 1.024,
) -> Tuple[torch.Tensor, bool]:
    """
    Потоковый препроцессор Optimus (Теорема 7.1, золотое сечение alpha = 0.024):
    1. Топологически изолирует norm, bias, embed_tokens и lm_head.
    2. Применяет линейный селектор усечения |w| > theta.
    3. Применяет некоммутативный резонансный сдвиг w + alpha * sin(pi * w) при |w| > 1e-5.
    4. Опционально (для компактных матриц <= 2048) применяет ортогональный проектор Q.
    """
    lname = layer_name.lower()
    if w_f32.ndim != 2 or any(tag in lname for tag in ("norm", "embed", "bias", "lm_head")):
        return w_f32, False

    w_work = w_f32
    if theta > 0.0:
        w_work = torch.where(torch.abs(w_work) > theta, w_work, torch.zeros_like(w_work))

    if alpha != 0.0:
        w_std = float(torch.std(w_work).item())
        scale_factor = min(1.0, w_std / 0.24) if w_std > 0.0 else 1.0
        eff_alpha = float(alpha) * scale_factor
        active = torch.abs(w_work) > 1e-5
        res_shift = torch.sin(w_work * 3.141592653589793) * eff_alpha
        w_work = torch.where(active, w_work + res_shift, w_work)

    if use_qr_projector and w_work.size(1) <= 2048:
        q_mat = synthesize_optimus_projector_q(w_work.size(1), zeta=zeta, device=w_work.device)
        w_work = w_work @ q_mat

    return w_work, True
  
