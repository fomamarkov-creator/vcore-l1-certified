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
def _optimus_v4_group_preconditioner(
    w: torch.Tensor,
    base_alpha: float = 0.024,
    group_size: int = 32,
) -> Tuple[torch.Tensor, bool]:
    """
    Optimus v4 — погрупповое (per-group) предыскажение на сетке INT4:
    1. Для каждой группы из 32 весов подбирает оптимальный клиппинг пиков gamma in {1.0, 0.95, 0.90, 0.85},
       минимизирующий суммарную L1-ошибку деквантизации группы (включая штраф за обрезку выброса).
    2. Применяет фазово-согласованный синус-резонанс на частоте сетки квантования sin(2*pi*w / delta),
       который притягивает пограничные значения с полуцелых порогов к центрам узлов INT4.
    3. Гарантирует строгое монотонное улучшение: каждая группа обновляется только если
       итоговая L1-ошибка строго меньше, чем у чистого INT4 без фильтра.
    """
    rows, cols = w.shape
    pad = (group_size - (cols % group_size)) % group_size
    w_p = torch.nn.functional.pad(w, (0, pad)) if pad > 0 else w

    # g_orig: [rows, num_groups, group_size]
    g_orig = w_p.view(rows, -1, group_size)
    raw_amax = torch.amax(torch.abs(g_orig), dim=-1, keepdim=True).clamp(min=1e-8)

    # Эталонная L1-ошибка чистого INT4 без фильтра (для монотонной гарантии)
    raw_scale = raw_amax / 7.0
    raw_deq = torch.clamp(torch.round(g_orig / raw_scale), -8.0, 7.0) * raw_scale
    best_err = torch.sum(torch.abs(g_orig - raw_deq), dim=-1)  # [rows, num_groups]
    best_g = g_orig.clone()
    changed = False

    # Шаг 1: Погрупповой поиск оптимального порога клиппинга gamma (AWQ/GPTQ-style без калибровки)
    for gamma in (0.95, 0.90, 0.85):
        bound = raw_amax * gamma
        g_clip = torch.clamp(g_orig, -bound, bound)
        scale = bound / 7.0
        deq = torch.clamp(torch.round(g_clip / scale), -8.0, 7.0) * scale
        err = torch.sum(torch.abs(g_orig - deq), dim=-1)
        improved = err < best_err
        if torch.any(improved):
            best_err = torch.where(improved, err, best_err)
            best_g = torch.where(improved.unsqueeze(-1), g_clip, best_g)
            changed = True

    # Шаг 2: Фазовый резонанс на частоте сетки квантования sin(2 * pi * w / delta)
    if base_alpha != 0.0:
        cur_amax = torch.amax(torch.abs(best_g), dim=-1, keepdim=True).clamp(min=1e-8)
        delta = cur_amax / 7.0
        active = torch.abs(best_g) > 1e-5
        # Волна имеет нули в центрах уровней k*delta и максимумы на полуцелых порогах (k + 0.5)*delta
        grid_wave = torch.sin((2.0 * 3.141592653589793 * best_g) / delta)
        # Масштабируем амплитуду волны относительно шага сетки delta
        alpha_norm = min(0.35, abs(float(base_alpha)) * 6.0)

        for mult in (0.25, 0.5, 1.0, 1.5):
            shift = grid_wave * (delta * alpha_norm * mult)
            g_cand = torch.where(active, best_g + shift, best_g)
            scale = torch.amax(torch.abs(g_cand), dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
            deq = torch.clamp(torch.round(g_cand / scale), -8.0, 7.0) * scale
            err = torch.sum(torch.abs(g_orig - deq), dim=-1)
            improved = err < best_err
            if torch.any(improved):
                best_err = torch.where(improved, err, best_err)
                best_g = torch.where(improved.unsqueeze(-1), g_cand, best_g)
                changed = True

    w_out = best_g.view(rows, -1)[:, :cols]
    return w_out, changed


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
    Потоковый погрупповой препроцессор Optimus v4 (Data-Free Grid-Locked Resonance):
    1. Изолирует norm, bias, embed_tokens и lm_head.
    2. Применяет линейный селектор усечения |w| > theta.
    3. Выполняет погрупповую оптимизацию клиппинга и фазовый резонанс на сетке INT4.
    4. Опционально применяет ортогональный проектор Q (для матриц <= 2048).
    """
    lname = layer_name.lower()
    if w_f32.ndim != 2 or any(tag in lname for tag in ("norm", "embed", "bias", "lm_head")):
        return w_f32, False

    w_work = w_f32
    if theta > 0.0:
        w_work = torch.where(torch.abs(w_work) > theta, w_work, torch.zeros_like(w_work))

    w_work, opt_applied = _optimus_v4_group_preconditioner(w_work, base_alpha=alpha, group_size=32)

    if use_qr_projector and w_work.size(1) <= 2048:
        q_mat = synthesize_optimus_projector_q(w_work.size(1), zeta=zeta, device=w_work.device)
        w_work = w_work @ q_mat

    return w_work, (opt_applied or theta > 0.0)
    
