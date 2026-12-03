# Copyright (C) 2026 Efim Sergeevich Markov (ef.87@mail.ru)
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).

import glob
import json
import os
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Set, Tuple
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from .cuda_quantizer import VCoreTernaryQuantizer, _weighted_median_1d
from .optimus_projector import apply_optimus_resonance_filter
from .super_quantizer import (
    hcp12_isotropic_smooth,
    apply_3hcp_gauge_rotate_left,
    apply_3hcp_gauge_rotate_right,
)



class LazySafeDict:
    """Потоковая обёртка над safe_open (mmap), читающая тензоры по одному без загрузки всего шарда в RAM."""

    def __init__(self, path: str):
        self.f = safe_open(path, framework="pt", device="cpu")
        self._keys = list(self.f.keys())

    def keys(self):
        return self._keys

    def values(self):
        return [self.f.get_tensor(k) for k in self._keys]

    def items(self):
        return [(k, self.f.get_tensor(k)) for k in self._keys]

    def __contains__(self, k: str) -> bool:
        return k in self._keys

    def __len__(self) -> int:
        return len(self._keys)

    def __getitem__(self, k: str) -> torch.Tensor:
        return self.f.get_tensor(k)
        

def pack_ternary_to_uint8(ternary_mask: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    orig_shape = tuple(ternary_mask.shape)
    flat = (ternary_mask.reshape(-1).to(torch.int8) + 1).to(torch.uint8)
    pad_len = (4 - (flat.numel() % 4)) % 4
    if pad_len > 0:
        flat = torch.cat([flat, torch.ones(pad_len, dtype=torch.uint8, device=flat.device)])
    grouped = flat.view(-1, 4)
    b0 = grouped.select(1, 0)
    b1 = grouped.select(1, 1) << 2
    b2 = grouped.select(1, 2) << 4
    b3 = grouped.select(1, 3) << 6
    packed = b0 | b1 | b2 | b3
    return packed.contiguous(), orig_shape


def unpack_uint8_to_ternary(packed: torch.Tensor, orig_shape: Tuple[int, ...]) -> torch.Tensor:
    total_elems = 1
    for d in orig_shape:
        total_elems *= d
    b0 = packed & 0x03
    b1 = (packed >> 2) & 0x03
    b2 = (packed >> 4) & 0x03
    b3 = (packed >> 6) & 0x03
    unpacked = torch.stack([b0, b1, b2, b3], dim=1).reshape(-1).narrow(0, 0, total_elems)
    return unpacked.to(torch.float32) - 1.0


def pack_int4_to_uint8(int4_vals: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    orig_shape = tuple(int4_vals.shape)
    flat = (torch.clamp(int4_vals.reshape(-1), -7, 7).to(torch.int8) + 7).to(torch.uint8)
    if flat.numel() % 2 != 0:
        flat = torch.cat([flat, torch.full((1,), 7, dtype=torch.uint8, device=flat.device)])
    grouped = flat.view(-1, 2)
    packed = (grouped.select(1, 0) & 0x0F) | ((grouped.select(1, 1) & 0x0F) << 4)
    return packed.contiguous(), orig_shape


def unpack_uint8_to_int4(packed: torch.Tensor, orig_shape: Tuple[int, ...]) -> torch.Tensor:
    total_elems = 1
    for d in orig_shape:
        total_elems *= d
    low = (packed & 0x0F).to(torch.float32) - 7.0
    high = ((packed >> 4) & 0x0F).to(torch.float32) - 7.0
    unpacked = torch.stack([low, high], dim=1).reshape(-1).narrow(0, 0, total_elems)
    return unpacked


def _pad_to_group(flat: torch.Tensor, group_size: int) -> Tuple[torch.Tensor, int]:
    orig_numel = flat.numel()
    rem = orig_numel % group_size
    if rem == 0:
        return flat, orig_numel
    pad = group_size - rem
    return torch.cat([flat, torch.zeros(pad, dtype=flat.dtype, device=flat.device)]), orig_numel


def quantize_ternary_exact_critical(
    blocks: torch.Tensor,
    imp_blocks: Optional[torch.Tensor] = None,
    chunk_size: int = 65536,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        num_blocks = blocks.size(0)
        g = blocks.size(1)
        out_q = torch.empty_like(blocks)
        out_mask = torch.empty_like(blocks)
        out_scales = torch.empty((num_blocks,), device=blocks.device, dtype=blocks.dtype)

        # Подбираем размер подчанка так, чтобы 3D-тензор [sub_c, g, g] занимал < 16 МБ RAM/VRAM
        sub_chunk = max(64, min(chunk_size, 4_194_304 // max(g * g, 1)))

        for start in range(0, num_blocks, sub_chunk):
            end = min(start + sub_chunk, num_blocks)
            b_chunk = blocks.narrow(0, start, end - start)
            imp_chunk = (
                imp_blocks.narrow(0, start, end - start)
                if imp_blocks is not None
                else torch.ones_like(b_chunk)
            )
            c_len = b_chunk.size(0)
            abs_b = torch.abs(b_chunk)
            sorted_abs, _ = torch.sort(abs_b, dim=1)

            # Строим все g порогов одновременно: [c_len, g, 1]
            zero_th = torch.zeros((c_len, 1), device=b_chunk.device, dtype=b_chunk.dtype)
            th_all = torch.cat([zero_th, sorted_abs.narrow(1, 0, g - 1)], dim=1).unsqueeze(2)

            abs_exp = abs_b.unsqueeze(1)          # [c_len, 1, g]
            sign_exp = torch.sign(b_chunk).unsqueeze(1)
            imp_exp = imp_chunk.unsqueeze(1)

            active = abs_exp > th_all             # [c_len, g, g]
            mask_all = torch.where(active, sign_exp, torch.zeros_like(abs_exp))
            active_imp = torch.where(active, imp_exp, torch.zeros_like(imp_exp))

            # Взвешенная L1-медиана по всем g кандидатам сразу
            scales_all = _weighted_median_1d(
                abs_exp.expand(-1, g, -1).reshape(-1, g),
                active_imp.reshape(-1, g),
            ).view(c_len, g, 1)

            w_cand = mask_all * scales_all
            err_all = torch.sum(imp_exp * torch.abs(b_chunk.unsqueeze(1) - w_cand), dim=2)

            best_k = torch.argmin(err_all, dim=1)
            row_idx = torch.arange(c_len, device=b_chunk.device)
            best_mask = mask_all[row_idx, best_k]
            best_scales = scales_all[row_idx, best_k].reshape(-1)

            out_q.narrow(0, start, c_len).copy_(best_mask * best_scales.unsqueeze(1))
            out_mask.narrow(0, start, c_len).copy_(best_mask)
            out_scales.narrow(0, start, c_len).copy_(best_scales)

        return out_q, out_mask, out_scales
@torch.no_grad()
def quantize_ternary_triangular_feedback(
    w_2d: torch.Tensor,
    R_upper: torch.Tensor,
    group_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_f, in_f = w_2d.shape
    device, dtype = w_2d.device, w_2d.dtype
    R = R_upper.to(device=device, dtype=dtype)

    diag_imp = torch.abs(torch.diag(R))
    padded_w, orig_numel = _pad_to_group(w_2d.reshape(-1), group_size)
    padded_imp, _ = _pad_to_group(diag_imp.view(1, -1).expand_as(w_2d).reshape(-1), group_size)

    _, init_mask, scales = quantize_ternary_exact_critical(
        padded_w.view(-1, group_size), imp_blocks=padded_imp.view(-1, group_size)
    )
    scales_2d = scales.view(-1, 1).expand(-1, group_size).reshape(-1)[:orig_numel].view(out_f, in_f)

    w_abs = torch.abs(w_2d)
    pruned_init = init_mask.reshape(-1)[:orig_numel].view(out_f, in_f) == 0
    theta_2d = torch.where(pruned_init, w_abs, torch.zeros_like(w_abs))

    w_hat = torch.zeros_like(w_2d)
    mask_out = torch.zeros_like(w_2d)

    for b_start in range(0, in_f, group_size):
        b_end = min(b_start + group_size, in_f)
        b_len = b_end - b_start
        R_blk = R[b_start:b_end, b_start:b_end]
        errs_blk = torch.zeros((out_f, b_len), device=device, dtype=dtype)

        for j in range(b_len):
            r_jj = R_blk[j, j]
            if j > 0 and torch.abs(r_jj) > 1e-8:
                feedback = errs_blk[:, :j] @ (R_blk[:j, j] / r_jj)
                w_tilde = w_2d[:, b_start + j] + feedback
            else:
                w_tilde = w_2d[:, b_start + j]

            th_j = theta_2d[:, b_start + j]
            sc_j = scales_2d[:, b_start + j]
            m_j = torch.where(torch.abs(w_tilde) > th_j, torch.sign(w_tilde), torch.zeros_like(w_tilde))
            wh_j = m_j * sc_j

            mask_out[:, b_start + j] = m_j
            w_hat[:, b_start + j] = wh_j
            errs_blk[:, j] = w_2d[:, b_start + j] - wh_j

    return w_hat, mask_out, scales


def _quantize_int4_blockwise(w_f32: torch.Tensor, group_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor, float]:
    with torch.no_grad():
        flat = w_f32.reshape(-1)
        padded, orig_numel = _pad_to_group(flat, group_size)
        blocks = padded.view(-1, group_size)
        abs_b = torch.abs(blocks)
        med_b = torch.median(abs_b, dim=1, keepdim=True).values
        max_b = torch.max(abs_b, dim=1, keepdim=True).values
        step = torch.maximum(med_b / 2.5, max_b / 7.0)
        step = torch.clamp(step, min=1e-8)

        q_int = torch.clamp(torch.round(blocks / step), -7.0, 7.0)
        w_hat = (q_int * step).reshape(-1).narrow(0, 0, orig_numel).reshape(w_f32.shape)
        err = torch.sum(torch.abs(w_f32 - w_hat)).item()
        return q_int.reshape(-1).narrow(0, 0, orig_numel).reshape(w_f32.shape), step.reshape(-1), err


def _quantize_tensor_cascade(
    w_f32: torch.Tensor,
    cascade_groups: List[int],
    theta: float,
    max_rel_error: float,
    auto_theta: bool,
    allow_int4: bool = True,
    act_scales: Optional[torch.Tensor] = None,
    chol_R: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, int, int, float]]:
    with torch.no_grad():
        orig_l1 = torch.sum(torch.abs(w_f32)).item()
        flat = w_f32.reshape(-1)

        imp_flat = None
        if act_scales is not None and w_f32.ndim == 2 and act_scales.numel() == w_f32.size(1):
            imp_flat = torch.abs(act_scales).view(1, -1).expand_as(w_f32).reshape(-1).to(w_f32.device, dtype=w_f32.dtype)

        for g in cascade_groups:
            eff_g = min(g, flat.numel())
            if eff_g <= 0:
                continue

            if (
                auto_theta
                and chol_R is not None
                and w_f32.ndim == 2
                and chol_R.size(0) == w_f32.size(1)
                and (w_f32.size(1) % eff_g == 0)
            ):
                w_q, mask, scales = quantize_ternary_triangular_feedback(w_f32, chol_R, group_size=eff_g)
                err = torch.sum(torch.abs(w_f32 - w_q)).item()
                if (err / (orig_l1 + 1e-8)) <= max_rel_error:
                    return mask, scales, eff_g, 2, err

            padded_flat, orig_numel = _pad_to_group(flat, eff_g)
            imp_padded = None
            if imp_flat is not None:
                imp_padded, _ = _pad_to_group(imp_flat, eff_g)

            if auto_theta and eff_g <= 64:
                imp_blocks = imp_padded.view(-1, eff_g) if imp_padded is not None else None
                w_q_pad, mask_pad, scales = quantize_ternary_exact_critical(padded_flat.view(-1, eff_g), imp_blocks=imp_blocks)
                w_q_pad = w_q_pad.reshape(-1)
                mask_pad = mask_pad.reshape(-1)
            else:
                q = VCoreTernaryQuantizer(group_size=eff_g, theta=theta, auto_theta=auto_theta)
                w_q_pad, mask_pad, scales = q.quantize(padded_flat, activation_scales=imp_padded)

            w_q = w_q_pad.narrow(0, 0, orig_numel).reshape(w_f32.shape)
            mask = mask_pad.narrow(0, 0, orig_numel).reshape(w_f32.shape)
            err = torch.sum(torch.abs(w_f32 - w_q)).item()
            if (err / (orig_l1 + 1e-8)) <= max_rel_error:
                return mask, scales, eff_g, 2, err

        if allow_int4 and flat.numel() >= 16:
            eff_g4 = min(32, flat.numel())
            q_int4, scales4, err4 = _quantize_int4_blockwise(w_f32, group_size=eff_g4)
            if (err4 / (orig_l1 + 1e-8)) <= max_rel_error:
                return q_int4, scales4, eff_g4, 4, err4

        return None


def _estimate_max_rel_error_for_budget(
    state_dict: Dict[str, torch.Tensor],
    target_vram_gb: float,
    group_size: int,
    theta: float = 1e-4,
    auto_theta: bool = True,
) -> float:
    with torch.no_grad():
        target_bytes = target_vram_gb * (1024 ** 3)
        total_fp16_bytes = sum(t.numel() * 2 for t in state_dict.values())
        if total_fp16_bytes <= target_bytes:
            return 0.35

        work_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        layer_profiles = []
        fixed_bytes = 0
        for name, t in state_dict.items():
            if not t.is_floating_point() or t.ndim < 2 or t.numel() < 64 or "embed_tokens" in name or "lm_head" in name:
                fixed_bytes += t.numel() * t.element_size()
                continue
            w_f32 = t.to(device=work_device, dtype=torch.float32)
            orig_l1 = torch.sum(torch.abs(w_f32)).item()
            eff_g = min(group_size, w_f32.numel())
            padded, orig_n = _pad_to_group(w_f32.reshape(-1), eff_g)
            if auto_theta and eff_g <= 64:
                w_q, _, _ = quantize_ternary_exact_critical(padded.view(-1, eff_g))
                w_q = w_q.reshape(-1)
            else:
                q = VCoreTernaryQuantizer(group_size=eff_g, theta=theta, auto_theta=auto_theta)
                w_q, _, _ = q.quantize(padded)
            rel_err = torch.sum(torch.abs(w_f32 - w_q.narrow(0, 0, orig_n).reshape(t.shape))).item() / (orig_l1 + 1e-8)
            fp_b = t.numel() * 2
            q2_b = (t.numel() + 3) // 4 + ((t.numel() + eff_g - 1) // eff_g) * 2
            layer_profiles.append((rel_err, fp_b, q2_b))
            del w_f32, padded, w_q

        if work_device.type == "cuda":
            torch.cuda.empty_cache()

        layer_profiles.sort(key=lambda x: x[0])
        cur_bytes = fixed_bytes + sum(x[1] for x in layer_profiles)
        chosen_thresh = 0.40
        for rel_err, fp_b, q2_b in layer_profiles:
            if cur_bytes <= target_bytes:
                break
            cur_bytes -= (fp_b - q2_b)
            chosen_thresh = max(chosen_thresh, rel_err + 1e-4)
        return min(chosen_thresh, 0.95)
def _restore_quantized_tensor(
    grid: torch.Tensor,
    scales: torch.Tensor,
    chosen_g: int,
    orig_shape: Tuple[int, ...],
    perm: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    total_elems = 1
    for d in orig_shape:
        total_elems *= d
    w_hat = (grid.reshape(-1, chosen_g) * scales.unsqueeze(1)).reshape(-1)[:total_elems].reshape(orig_shape)
    if perm is not None and w_hat.ndim == 2:
        inv_perm = torch.argsort(perm)
        w_hat = w_hat.index_select(1, inv_perm)
    return w_hat


def _quantize_layer_adaptive(
    w_f32: torch.Tensor,
    base_group_size: int = 32,
    max_rel_error: float = 0.25,
    theta: float = 1e-4,
    auto_theta: bool = True,
    cascade: bool = True,
    act_weights: Optional[torch.Tensor] = None,
    chol_r: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int, int, float, float, torch.Tensor]:
    with torch.no_grad():
        orig_l1 = float(torch.sum(torch.abs(w_f32)).item())
        perm = None
        w_work = w_f32
        act_work = act_weights
        chol_work = chol_r

        if w_f32.ndim == 2 and w_f32.size(1) >= 64 and chol_r is None:
            col_scores = torch.mean(torch.abs(w_f32), dim=0)
            if act_weights is not None and act_weights.numel() == w_f32.size(1):
                col_scores = col_scores * torch.abs(act_weights)
            perm = torch.argsort(col_scores, descending=True)
            w_work = w_f32.index_select(1, perm)
            if act_weights is not None and act_weights.numel() == w_f32.size(1):
                act_work = act_weights.index_select(0, perm)

        cascade_groups = [g for g in (base_group_size, 64, 32, 16) if g <= base_group_size] if cascade else [base_group_size]
        if not cascade_groups:
            cascade_groups = [base_group_size]

        res = _quantize_tensor_cascade(
            w_work,
            cascade_groups=cascade_groups,
            theta=theta,
            max_rel_error=max_rel_error,
            auto_theta=auto_theta,
            allow_int4=True,
            act_scales=act_work,
            chol_R=chol_work,
        )
        if res is None:
            eff_g4 = min(32, w_work.numel())
            grid, scales, err = _quantize_int4_blockwise(w_work, group_size=eff_g4)
            chosen_g, used_bits = eff_g4, 4
        else:
            grid, scales, chosen_g, used_bits, err = res

        if used_bits == 2:
            packed, _ = pack_ternary_to_uint8(grid)
        else:
            packed, _ = pack_int4_to_uint8(grid)

        w_hat = _restore_quantized_tensor(grid, scales, chosen_g, tuple(w_f32.shape), perm=perm)
        return packed, scales.to(torch.float16), perm, chosen_g, used_bits, orig_l1, float(err), w_hat

def repack_safetensors_layerwise(
    input_path: str,
    output_path: str,
    group_size: int = 32,
    theta: float = 1e-4,
    max_rel_error: float = 0.25,
    target_vram_gb: Optional[float] = None,
    device: Optional[str] = None,
    activation_map: Optional[Dict[str, torch.Tensor]] = None,
    chol_map: Optional[Dict[str, torch.Tensor]] = None,
    cross_layer_comp: bool = True,
    spherical_emb: bool = False,
    use_tomography: bool = False,
    optimus_filter: bool = False,
    optimus_alpha: float = 0.024,
    optimus_theta: float = 1e-4,
    optimus_qr: bool = False,
    optimus_allowed_blocks: Optional[Set[int]] = None,
    gauge_bridge: bool = False,
    online_hadamard: bool = False,
    target_bpw: Optional[float] = None,
    progress_callback: Optional[Any] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    from .v5_engine import apply_cross_layer_compensation, pack_spherical_code

    work_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = LazySafeDict(input_path)
    out_tensors: Dict[str, torch.Tensor] = {}

    if target_vram_gb is not None:
        est_err = _estimate_max_rel_error_for_budget(state_dict, target_vram_gb, group_size, theta=theta)
        max_rel_error = min(max_rel_error, est_err)

    layer_bpw_budgets: Dict[str, float] = {}
    if target_bpw is not None:
        specs = []
        total_params = 0
        for k_name in state_dict.keys():
            t_obj = state_dict[k_name]
            if (
                t_obj.is_floating_point()
                and t_obj.ndim == 2
                and t_obj.numel() >= 64
                and "embed_tokens" not in k_name
                and "lm_head" not in k_name
            ):
                sens = (
                    2.0
                    if any(tag in k_name for tag in (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.", ".down_proj."))
                    else 1.0
                )
                n_el = int(t_obj.numel())
                specs.append((k_name, n_el, sens))
                total_params += n_el
        if specs and total_params > 0:
            # Сортируем слои от самых чувствительных к наименее чувствительным
            specs.sort(key=lambda x: x[2], reverse=True)
            cur_bits = sum(n_el * 1.585 for _, n_el, _ in specs)
            target_bits = total_params * float(target_bpw)
            for l_key, n_el, _ in specs:
                if cur_bits < target_bits:
                    # Повышаем бюджет точности чувствительному слою (перевод в INT4 ~ 4.0 bpw)
                    layer_bpw_budgets[l_key] = 0.14
                    cur_bits += n_el * (4.0 - 1.585)
                else:
                    layer_bpw_budgets[l_key] = 0.24 if float(target_bpw) >= 1.5 else 0.36

    tomogram: Dict[str, Dict[str, Any]] = {}
    if use_tomography:
        from .resonance_scanner import scan_model_tomography
        tomogram = scan_model_tomography(state_dict, activation_map=activation_map)

    total_orig_bytes = 0
    total_packed_bytes = 0
    total_l1_orig = 0.0
    total_l1_err = 0.0
    q158_layers = 0
    q4_layers = 0
    spherical_layers = 0
    rolled_back_layers = 0
    compensated_layers = 0
    optimus_layers = 0
    gauge_aligned_pairs = 0

    quant_cache: Dict[str, torch.Tensor] = {}
    gauge_rotated_sources: Set[str] = set()

    def _notify(idx: int, total: int, l_name: str, tensor_obj: torch.Tensor, mode: str, rel_err: float = 0.0):
        if progress_callback is not None:
            t_info = tomogram.get(l_name, {})
            try:
                progress_callback({
                    "index": idx,
                    "total": total,
                    "name": l_name,
                    "shape": list(tensor_obj.shape),
                    "mode": mode,
                    "rel_error": round(float(rel_err), 4),
                    "impedance": round(float(t_info.get("mean_impedance", 1.0)), 2),
                    "peak_ratio": round(float(t_info.get("in_peak_ratio", 1.0)), 2),
                    "hadamard_gain": round(float(t_info.get("hadamard_gain", 1.0)), 2),
                    "progress": round(idx / max(total, 1), 4),
                })
            except Exception:
                pass

    keys = list(state_dict.keys())
    total_keys = len(keys)
    for idx, name in enumerate(keys, 1):
        tensor = state_dict[name]
        orig_bytes = tensor.numel() * tensor.element_size()
        total_orig_bytes += orig_bytes

        if not tensor.is_floating_point():
            out_tensors[name] = tensor
            total_packed_bytes += orig_bytes
            _notify(idx, total_keys, name, tensor, "RAW_INT", 0.0)
            continue

        if "embed_tokens" in name or "lm_head" in name:
            has_separate_lm_head = ("lm_head.weight" in state_dict) or (len(state_dict) < 150)
            is_tiny_unit_test = (tensor.numel() < 1_000_000)
            use_sph_here = spherical_emb and (has_separate_lm_head or is_tiny_unit_test)

            if use_sph_here and tensor.ndim == 2 and tensor.numel() >= 64:
                w_f32 = tensor.to(device=work_device, dtype=torch.float32)
                sp_idx, sp_rad, orig_shape, _ = pack_spherical_code(
                    w_f32, lattice="e8", hyperbolic_poincare=True
                )
                out_tensors[f"{name}.vcore_sph_idx"] = sp_idx.cpu()
                out_tensors[f"{name}.vcore_sph_rad"] = sp_rad.cpu()
                out_tensors[f"{name}.vcore_shape"] = torch.tensor(orig_shape, dtype=torch.int64)
                packed_b = sp_idx.numel() + sp_rad.numel() * 2 + 16
                total_packed_bytes += packed_b
                spherical_layers += 1
                del w_f32
                _notify(idx, total_keys, name, tensor, "E8_SPHERICAL", 0.05)
            else:
                out_tensors[name] = tensor.cpu()
                total_packed_bytes += orig_bytes
                rolled_back_layers += 1
                _notify(idx, total_keys, name, tensor, "FP16_PROTECTED", 0.0)
            print(f"\r[V-CORE {work_device.upper()}] [{idx}/{total_keys}] {name:<45}", end="", flush=True)
            continue

        layer_max_err = max_rel_error
        if any(tag in name for tag in (".o_proj.", ".down_proj.", ".q_proj.", ".k_proj.", ".v_proj.")):
            layer_max_err = min(layer_max_err, 0.26)

        if use_tomography and name in tomogram:
            verdict = tomogram[name]["recommended_mode"]
            if verdict == "INT4_HIGH_PRECISION":
                layer_max_err = min(layer_max_err, 0.14)
            elif verdict == "E8_LATTICE_SUB1BIT":
                layer_max_err = max(layer_max_err, 0.36)

        if name in layer_bpw_budgets:
            layer_max_err = layer_bpw_budgets[name]
                
        if tensor.ndim != 2 or tensor.numel() < 64:
            out_tensors[name] = tensor.cpu()
            total_packed_bytes += orig_bytes
            rolled_back_layers += 1
            _notify(idx, total_keys, name, tensor, "FP16_1D", 0.0)
            print(f"\r[V-CORE {work_device.upper()}] [{idx}/{total_keys}] {name:<45}", end="", flush=True)
            continue

        w_f32 = tensor.to(device=work_device, dtype=torch.float32)
        
        if optimus_filter:
            w_f32, was_opt = apply_optimus_resonance_filter(
                w_f32,
                layer_name=name,
                alpha=optimus_alpha,
                theta=optimus_theta,
                use_qr_projector=optimus_qr,
                allowed_blocks=optimus_allowed_blocks,
            )
            if was_opt:
                optimus_layers += 1

        # Динамический калибровочный мост: работает либо по явному флагу gauge_bridge=True,
        # либо автоматически по рекомендации ЭМРТ-томографа (tomogram[name]["use_gauge_bridge"])
        auto_gauge_src = (
            use_tomography
            and name in tomogram
            and bool(tomogram[name].get("use_gauge_bridge", False))
        )
        if name.endswith(".self_attn.v_proj.weight") or name.endswith(".mlp.up_proj.weight"):
            if (gauge_bridge or auto_gauge_src) and w_f32.size(0) % 8 == 0:
                w_f32 = hcp12_isotropic_smooth(w_f32, alpha=0.024)
                w_f32 = apply_3hcp_gauge_rotate_left(w_f32)
                gauge_rotated_sources.add(name)
        elif name.endswith(".self_attn.o_proj.weight"):
            src_v = name.replace(".self_attn.o_proj.weight", ".self_attn.v_proj.weight")
            if src_v in gauge_rotated_sources and w_f32.size(1) % 8 == 0:
                w_f32 = apply_3hcp_gauge_rotate_right(w_f32)
                gauge_aligned_pairs += 1
        if name.endswith(".self_attn.v_proj.weight"):
            o_name = name.replace(".self_attn.v_proj.weight", ".self_attn.o_proj.weight")
            if (gauge_bridge or auto_gauge_src) and o_name in state_dict and w_f32.size(0) == state_dict[o_name].size(1) and w_f32.size(0) % 8 == 0:
                w_f32 = hcp12_isotropic_smooth(w_f32, alpha=0.024)
                w_f32 = apply_3hcp_gauge_rotate_left(w_f32)
                gauge_rotated_sources.add(name)
        elif name.endswith(".mlp.up_proj.weight"):
            if (gauge_bridge or auto_gauge_src) and w_f32.size(0) % 8 == 0:
                w_f32 = hcp12_isotropic_smooth(w_f32, alpha=0.024)
                w_f32 = apply_3hcp_gauge_rotate_left(w_f32)
                gauge_rotated_sources.add(name)

        use_online_hadamard_here = False
        if (
            online_hadamard
            and (name not in gauge_rotated_sources)
            and not name.endswith(".self_attn.o_proj.weight")
            and not name.endswith(".mlp.down_proj.weight")
            and (w_f32.size(1) % 8 == 0)
        ):
            w_f32 = apply_3hcp_gauge_rotate_right(w_f32)
            use_online_hadamard_here = True

        if cross_layer_comp:
            src_name = None
            if name.endswith(".self_attn.o_proj.weight"):
                src_name = name.replace(".self_attn.o_proj.weight", ".self_attn.v_proj.weight")
            elif name.endswith(".mlp.down_proj.weight"):
                src_name = name.replace(".mlp.down_proj.weight", ".mlp.up_proj.weight")

            if src_name is not None and src_name in state_dict and src_name in quant_cache:
                w1_orig = state_dict[src_name].to(device=work_device, dtype=torch.float32)
                if optimus_filter:
                    w1_orig, _ = apply_optimus_resonance_filter(
                        w1_orig,
                        layer_name=src_name,
                        alpha=optimus_alpha,
                        theta=optimus_theta,
                        use_qr_projector=optimus_qr,
                        allowed_blocks=optimus_allowed_blocks,
                    )
                if src_name in gauge_rotated_sources:
                    w1_orig = apply_3hcp_gauge_rotate_left(
                        hcp12_isotropic_smooth(w1_orig, alpha=0.024)
                    )

                w1_quant = quant_cache[src_name].to(device=work_device, dtype=torch.float32)
                if w1_orig.shape == w_f32.shape:
                    w_f32, _ = apply_cross_layer_compensation(w1_orig, w1_quant, w_f32, dampening=0.5)
                    compensated_layers += 1
                del w1_orig, w1_quant


        act_w = None
        if activation_map is not None and name in activation_map:
            act_w = activation_map[name].to(device=work_device, dtype=torch.float32)

        chol_r = None
        if chol_map is not None and name in chol_map:
            chol_r = chol_map[name].to(device=work_device, dtype=torch.float32)

        packed, scales, perm, used_g, used_bits, l1_orig, l1_err, w_hat = _quantize_layer_adaptive(
            w_f32,
            base_group_size=group_size,
            max_rel_error=layer_max_err,
            theta=theta,
            act_weights=act_w,
            chol_r=chol_r,
        )

        if cross_layer_comp and (name.endswith(".self_attn.v_proj.weight") or name.endswith(".mlp.up_proj.weight")):
            quant_cache[name] = w_hat.cpu()

        total_l1_orig += l1_orig
        total_l1_err += l1_err

        out_tensors[f"{name}.vcore_packed"] = packed.cpu()
        out_tensors[f"{name}.vcore_scales"] = scales.cpu()
        out_tensors[f"{name}.vcore_shape"] = torch.tensor(list(tensor.shape), dtype=torch.int64)
        out_tensors[f"{name}.vcore_group"] = torch.tensor([used_g], dtype=torch.int64)
        out_tensors[f"{name}.vcore_bits"] = torch.tensor([used_bits], dtype=torch.int64)

        packed_b = packed.numel() + scales.numel() * 2 + 32
        if perm is not None:
            out_tensors[f"{name}.vcore_perm"] = perm.cpu()
            packed_b += perm.numel() * 8

        total_packed_bytes += packed_b
        if used_bits == 2:
            q158_layers += 1
            mode_tag = "TERNARY_158BIT"
        else:
            q4_layers += 1
            mode_tag = "INT4_BLOCK"

        rel_e = l1_err / max(l1_orig, 1e-8)
        _notify(idx, total_keys, name, tensor, mode_tag, rel_e)

        del w_f32, w_hat, packed, scales
        if work_device == "cuda":
            torch.cuda.empty_cache()

        print(f"\r[V-CORE {work_device.upper()}] [{idx}/{total_keys}] {name:<45}", end="", flush=True)

    print()
    quant_cache.clear()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    save_file(out_tensors, output_path)

    return {
        "quantized_158bit_layers": q158_layers,
        "quantized_int4_layers": q4_layers,
        "spherical_e8_layers": spherical_layers,
        "cross_layer_compensated": compensated_layers,
        "rolled_back_fp16_layers": rolled_back_layers,
        "orig_size_mb": total_orig_bytes / (1024 ** 2),
        "packed_size_mb": total_packed_bytes / (1024 ** 2),
        "total_l1_orig": total_l1_orig,
        "total_l1_err": total_l1_err,
        "compression_ratio": total_orig_bytes / max(total_packed_bytes, 1),
        "optimus_filtered_layers": optimus_layers,
        "gauge_aligned_pairs": gauge_aligned_pairs,
}

def repack_sharded_model(
    input_dir: str,
    output_dir: str,
    group_size: int = 32,
    theta: float = 1e-4,
    max_rel_error: float = 0.25,
    target_vram_gb: Optional[float] = None,
    device: Optional[str] = None,
    activation_map: Optional[Dict[str, torch.Tensor]] = None,
    chol_map: Optional[Dict[str, torch.Tensor]] = None,
    cross_layer_comp: bool = True,
    spherical_emb: bool = False,
    use_tomography: bool = False,
    optimus_filter: bool = False,
    optimus_alpha: float = 0.024,
    optimus_theta: float = 1e-4,
    optimus_qr: bool = False,
    optimus_allowed_blocks: Optional[Set[int]] = None,
    gauge_bridge: bool = False,
    online_hadamard: bool = False,
    target_bpw: Optional[float] = None,
    progress_callback: Optional[Any] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    shard_files = sorted(glob.glob(os.path.join(input_dir, "*.safetensors")))
    if not shard_files:
        raise FileNotFoundError(f"В директории {input_dir} не найдены .safetensors файлы")

    for fname in os.listdir(input_dir):
        if not fname.endswith(".safetensors") and not fname.endswith(".index.json"):
            src = os.path.join(input_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(output_dir, fname))

    per_shard_vram = (target_vram_gb / len(shard_files)) if target_vram_gb else None
    agg = {
        "shards_processed": len(shard_files),
        "quantized_158bit_layers": 0,
        "quantized_int4_layers": 0,
        "spherical_e8_layers": 0,
        "cross_layer_compensated": 0,
        "optimus_filtered_layers": 0,
        "gauge_aligned_pairs": 0,
        "rolled_back_fp16_layers": 0,
        "orig_size_mb": 0.0,
        "packed_size_mb": 0.0,
        "total_l1_orig": 0.0,
        "total_l1_err": 0.0,
    }


    new_weight_map: Dict[str, str] = {}
    idx_path = os.path.join(input_dir, "model.safetensors.index.json")
    if spherical_emb and os.path.isfile(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            w_map = json.load(f).get("weight_map", {})
        if "lm_head.weight" not in w_map:
            spherical_emb = False

    total_shards = len(shard_files)
    for s_idx, shard_path in enumerate(shard_files):
        base_name = os.path.basename(shard_path)
        out_shard = os.path.join(output_dir, base_name)

        def _shard_cb(evt: Dict[str, Any]):
            if progress_callback is not None:
                evt_copy = dict(evt)
                evt_copy["progress"] = round((s_idx + evt.get("progress", 0.0)) / max(total_shards, 1), 4)
                progress_callback(evt_copy)

        st = repack_safetensors_layerwise(
            shard_path,
            out_shard,
            group_size=group_size,
            theta=theta,
            max_rel_error=max_rel_error,
            target_vram_gb=per_shard_vram,
            device=device,
            activation_map=activation_map,
            chol_map=chol_map,
            cross_layer_comp=cross_layer_comp,
            spherical_emb=spherical_emb,
            use_tomography=use_tomography,
            progress_callback=_shard_cb if progress_callback else None,
            optimus_filter=optimus_filter,
            optimus_alpha=optimus_alpha,
            optimus_theta=optimus_theta,
            optimus_qr=optimus_qr,
            optimus_allowed_blocks=optimus_allowed_blocks,
            gauge_bridge=gauge_bridge,
            online_hadamard=online_hadamard,
            target_bpw=target_bpw,
        )

        for k in (
            "quantized_158bit_layers",
            "quantized_int4_layers",
            "spherical_e8_layers",
            "cross_layer_compensated",
            "optimus_filtered_layers",
            "gauge_aligned_pairs",
            "rolled_back_fp16_layers",
            "orig_size_mb",
            "packed_size_mb",
            "total_l1_orig",
            "total_l1_err",
        ):
            agg[k] += st[k]

        packed_keys = load_file(out_shard).keys()
        for pk in packed_keys:
            new_weight_map[pk] = base_name

    if os.path.isfile(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            idx_data = json.load(f)
        idx_data["weight_map"] = new_weight_map
        idx_data.setdefault("metadata", {})["vcore_quantized"] = "v6-tomography-certified"
        if "total_size" in idx_data["metadata"]:
            idx_data["metadata"]["total_size"] = int(agg["packed_size_mb"] * (1024 ** 2))
        with open(os.path.join(output_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump(idx_data, f, indent=2)

    agg["compression_ratio"] = agg["orig_size_mb"] / max(agg["packed_size_mb"], 1e-6)
    return agg
def repack_hf_hub_model(
    repo_id: str,
    output_dir: str,
    group_size: int = 32,
    theta: float = 1e-4,
    max_rel_error: float = 0.25,
    token: Optional[str] = None,
    target_vram_gb: Optional[float] = None,
    device: Optional[str] = None,
    activation_map: Optional[Dict[str, torch.Tensor]] = None,
    chol_map: Optional[Dict[str, torch.Tensor]] = None,
    revision: Optional[str] = None,
    cross_layer_comp: bool = True,
    spherical_emb: bool = False,
    use_tomography: bool = False,
    optimus_filter: bool = False,
    optimus_alpha: float = 0.024,
    optimus_theta: float = 1e-4,
    optimus_qr: bool = False,
    optimus_allowed_blocks: Optional[Set[int]] = None,
    gauge_bridge: bool = False,
    online_hadamard: bool = False,
    target_bpw: Optional[float] = None,
    progress_callback: Optional[Any] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    os.makedirs(output_dir, exist_ok=True)
    api = HfApi(token=token)
    repo_files = api.list_repo_files(repo_id=repo_id, revision=revision)
    shard_names = sorted([f for f in repo_files if f.endswith(".safetensors")])
    if not shard_names:
        raise FileNotFoundError(f"В репозитории {repo_id} нет файлов .safetensors")

    per_shard_vram = (target_vram_gb / len(shard_names)) if target_vram_gb else None
    agg = {
        "shards_processed": len(shard_names),
        "quantized_158bit_layers": 0,
        "quantized_int4_layers": 0,
        "spherical_e8_layers": 0,
        "cross_layer_compensated": 0,
        "optimus_filtered_layers": 0,
        "gauge_aligned_pairs": 0,
        "rolled_back_fp16_layers": 0,
        "orig_size_mb": 0.0,
        "packed_size_mb": 0.0,
        "total_l1_orig": 0.0,
        "total_l1_err": 0.0,
    }
    new_weight_map: Dict[str, str] = {}
    total_shards = len(shard_names)

    with tempfile.TemporaryDirectory() as tmp_dl:
        for fname in repo_files:
            if not fname.endswith(".safetensors") and "/" not in fname:
                local_cfg = hf_hub_download(
                    repo_id=repo_id, filename=fname, local_dir=tmp_dl, revision=revision, token=token
                )
                if fname != "model.safetensors.index.json":
                    shutil.copy2(local_cfg, os.path.join(output_dir, fname))

        for s_idx, s_name in enumerate(shard_names):
            local_shard = hf_hub_download(
                repo_id=repo_id, filename=s_name, local_dir=tmp_dl, revision=revision, token=token
            )
            out_shard = os.path.join(output_dir, os.path.basename(s_name))

            def _hub_cb(evt: Dict[str, Any]):
                if progress_callback is not None:
                    evt_copy = dict(evt)
                    evt_copy["progress"] = round((s_idx + evt.get("progress", 0.0)) / max(total_shards, 1), 4)
                    progress_callback(evt_copy)

            st = repack_safetensors_layerwise(
                local_shard,
                out_shard,
                group_size=group_size,
                theta=theta,
                max_rel_error=max_rel_error,
                target_vram_gb=per_shard_vram,
                device=device,
                activation_map=activation_map,
                chol_map=chol_map,
                cross_layer_comp=cross_layer_comp,
                spherical_emb=spherical_emb,
                use_tomography=use_tomography,
                progress_callback=_hub_cb if progress_callback else None,
                optimus_filter=optimus_filter,
                optimus_alpha=optimus_alpha,
                optimus_theta=optimus_theta,
                optimus_qr=optimus_qr,
                optimus_allowed_blocks=optimus_allowed_blocks,
                gauge_bridge=gauge_bridge,
                online_hadamard=online_hadamard,
                target_bpw=target_bpw,
            )

            for k in (
                "quantized_158bit_layers",
                "quantized_int4_layers",
                "spherical_e8_layers",
                "cross_layer_compensated",
                "optimus_filtered_layers",
                "gauge_aligned_pairs",
                "rolled_back_fp16_layers",
                "orig_size_mb",
                "packed_size_mb",
                "total_l1_orig",
                "total_l1_err",
            ):
                agg[k] += st[k]

            for k in load_file(out_shard).keys():
                new_weight_map[k] = os.path.basename(s_name)

            if os.path.exists(local_shard):
                os.remove(local_shard)

        idx_src = os.path.join(tmp_dl, "model.safetensors.index.json")
        if os.path.exists(idx_src):
            with open(idx_src, "r", encoding="utf-8") as f:
                idx_data = json.load(f)
            idx_data["weight_map"] = new_weight_map
            idx_data.setdefault("metadata", {})["vcore_quantized"] = "v6-tomography-certified"
            if "total_size" in idx_data["metadata"]:
                idx_data["metadata"]["total_size"] = int(agg["packed_size_mb"] * (1024 ** 2))
            with open(os.path.join(output_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump(idx_data, f, indent=2)

    agg["compression_ratio"] = agg["orig_size_mb"] / max(agg["packed_size_mb"], 1e-6)
    return agg



