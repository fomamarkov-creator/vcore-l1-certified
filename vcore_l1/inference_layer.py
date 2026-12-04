# Copyright (C) 2026 Efim Sergeevich Markov (ef.87@mail.ru)
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).

import ctypes
import glob
import os
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from .cuda_quantizer import VCoreTernaryQuantizer
from .safetensors_quantizer import (
    pack_ternary_to_uint8,
    unpack_uint8_to_ternary,
    pack_int4_to_uint8,
    unpack_uint8_to_int4,
)
from .super_quantizer import MARKOV_LAMBDA_LIMIT, MARKOV_LE0_GAP, fwht_8, hcp12_isotropic_smooth
from .v5_engine import (
    integer_only_rmsnorm,
    pack_spherical_code,
    unpack_spherical_code,
)


def _load_cuda_lib() -> Optional[ctypes.CDLL]:
    candidates = [
        os.path.join(os.getcwd(), "build", "libvcore_engine.so"),
        os.path.join(os.path.dirname(__file__), "..", "build", "libvcore_engine.so"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                lib = ctypes.CDLL(path)
                gemm_args = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                lib.run_vcore_fused_gemm.argtypes = gemm_args
                if hasattr(lib, "run_vcore_fused_int4_gemm"):
                    lib.run_vcore_fused_int4_gemm.argtypes = gemm_args
                return lib
            except OSError:
                pass
    return None



def _load_cpu_lib() -> Optional[ctypes.CDLL]:
    candidates = [
        os.path.join(os.getcwd(), "build", "libvcore_cpu.so"),
        os.path.join(os.path.dirname(__file__), "..", "build", "libvcore_cpu.so"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                lib = ctypes.CDLL(path)
                gemm_args = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                lib.vcore_cpu_fused_gemm.argtypes = gemm_args
                if hasattr(lib, "vcore_cpu_fused_gemm_int4"):
                    lib.vcore_cpu_fused_gemm_int4.argtypes = gemm_args
                return lib
            except OSError:
                pass
    return None



_CUDA_LIB = _load_cuda_lib()
_CPU_LIB = _load_cpu_lib()


class VCoreKVCacheQuantizer:
    """
    Сжатие KV-кэша на лету: 4-bit (INT4), 2-bit (Ternary) или сферические коды E₈ ('spherical')
    с динамическим Электрическим Замком (Module 27: `kv_cache_electric_lock_sound`).
    """

    def __init__(
        self,
        group_size: int = 32,
        theta: float = 1e-4,
        bits: int = 4,
        mode: str = "auto",
        electric_lock: bool = True,
    ):
        self.group_size = group_size
        self.bits = bits
        self.mode = mode
        self.electric_lock = electric_lock
        self.quantizer = VCoreTernaryQuantizer(group_size=group_size, theta=theta, auto_theta=True)

    @staticmethod
    def _apply_electric_lock_stabilizer(kv_tensor: torch.Tensor) -> torch.Tensor:
        """
        Применяет прерыватель давления P_in(ρ) = (256 - ρ)/(ρ + 1):
        когда P_in <= P_ext (насыщение плотности активаций), зазор клиренса обнуляется,
        мягко демпфируя флуктуации на длинном контексте без потери ортогональности ключей GQA.
        """
        xf = kv_tensor.to(torch.float32)
        max_val = torch.clamp(torch.max(torch.abs(xf)), min=1e-6)
        rho = (torch.abs(xf) / max_val) * MARKOV_LAMBDA_LIMIT
        p_in = (MARKOV_LAMBDA_LIMIT - rho) / (rho + 1.0)
        p_ext = 1.0
        locked = p_in <= p_ext
        damped = xf * (1.0 - MARKOV_LE0_GAP)
        stabilized = torch.where(locked, damped, xf)
        return stabilized.to(kv_tensor.dtype)

    @torch.no_grad()
    def compress_kv(self, kv_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...]]:
        orig_shape = tuple(kv_tensor.shape)
        work_kv = self._apply_electric_lock_stabilizer(kv_tensor) if self.electric_lock else kv_tensor
        if self.electric_lock and work_kv.size(-1) >= 12:
            work_kv = hcp12_isotropic_smooth(work_kv, alpha=0.024)

        if self.mode == "spherical":
            sp_idx, sp_rad, shape, _ = pack_spherical_code(
                work_kv, lattice="e8", hyperbolic_poincare=False
            )
            return sp_idx, sp_rad, shape

        flat = work_kv.reshape(-1).to(torch.float32)
        rem = flat.numel() % self.group_size
        if rem != 0:
            flat = torch.cat([flat, torch.zeros(self.group_size - rem, dtype=flat.dtype, device=flat.device)])

        if self.bits == 2:
            _, mask, scales = self.quantizer.quantize(flat)
            packed, _ = pack_ternary_to_uint8(mask)
            return packed, scales.to(torch.float16), orig_shape

        blocks = flat.view(-1, self.group_size)
        abs_b = torch.abs(blocks)
        med_b = torch.median(abs_b, dim=1, keepdim=True).values
        max_b = torch.max(abs_b, dim=1, keepdim=True).values
        step = torch.clamp(torch.maximum(med_b / 2.5, max_b / 7.0), min=1e-8)
        q_int = torch.clamp(torch.round(blocks / step), -7.0, 7.0)
        packed, _ = pack_int4_to_uint8(q_int.reshape(-1))
        return packed, step.reshape(-1).to(torch.float16), orig_shape

    @torch.no_grad()
    def decompress_kv(
        self,
        packed: torch.Tensor,
        scales: torch.Tensor,
        orig_shape: Tuple[int, ...],
        dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        if self.mode == "spherical":
            return unpack_spherical_code(packed, scales, orig_shape, lattice="e8", dtype=dtype)

        total_elems = 1
        for d in orig_shape:
            total_elems *= d
        padded_len = ((total_elems + self.group_size - 1) // self.group_size) * self.group_size
        if self.bits == 2:
            grid = unpack_uint8_to_ternary(packed, (padded_len,)).to(packed.device)
        else:
            grid = unpack_uint8_to_int4(packed, (padded_len,)).to(packed.device)
        restored = (grid.reshape(-1, self.group_size) * scales.to(torch.float32).unsqueeze(1)).reshape(-1)
        return restored[:total_elems].reshape(orig_shape).to(dtype)


class VCoreDynamicCache:
    """
    Совместимый с Hugging Face transformers (v4 и v5+) кэш генерации,
    поддерживающий INT4, 2-bit L1, сферические коды E₈ (`mode='spherical'`)
    и динамический Электрический Замок (`electric_lock=True`).
    """
    is_compileable = False

    @property
    def is_linear(self) -> List[bool]:
        return [False] * len(self.key_cache)

    @property
    def is_sliding(self) -> List[bool]:
        return [False] * len(self.key_cache)

    @property
    def max_cache_len(self) -> Optional[int]:
        return None


    def __init__(self, group_size: int = 32, bits: int = 4, mode: str = "auto", electric_lock: bool = True):
        self.kv_q = VCoreKVCacheQuantizer(group_size=group_size, bits=bits, mode=mode, electric_lock=electric_lock)
        self.key_cache: List[Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...], torch.dtype]] = []
        self.value_cache: List[Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...], torch.dtype]] = []
        self.layers: List[Any] = []
        self._seen_tokens = 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if layer_idx == 0:
            self._seen_tokens += key_states.size(-2)

        if len(self.key_cache) <= layer_idx:
            self.key_cache.append((*self.kv_q.compress_kv(key_states), key_states.dtype))
            self.value_cache.append((*self.kv_q.compress_kv(value_states), value_states.dtype))
            return key_states, value_states

        k_prev = self.kv_q.decompress_kv(*self.key_cache[layer_idx])
        v_prev = self.kv_q.decompress_kv(*self.value_cache[layer_idx])
        k_full = torch.cat([k_prev, key_states], dim=-2)
        v_full = torch.cat([v_prev, value_states], dim=-2)

        # По Теореме 3.1 (kv_cache_3hcp_drift_lt_twice_step) не пересжимаем уже квантованный префикс,
        # если размерность батча/голов совпадает: квантуем только новый токен-шаг и склеиваем буферы.
        old_k_pk, old_k_sc, old_k_sh, old_k_dt = self.key_cache[layer_idx]
        old_v_pk, old_v_sc, old_v_sh, old_v_dt = self.value_cache[layer_idx]
        step_tokens = key_states.size(-2)
        per_tok_elems = 1
        for d in key_states.shape[:-2]:
            per_tok_elems *= d
        per_tok_elems *= key_states.shape[-1]

        can_append_exact = (
            self.kv_q.mode != "spherical"
            and (per_tok_elems % self.kv_q.group_size == 0)
            and ((per_tok_elems * step_tokens) % 4 == 0)
        )
        if can_append_exact:
            new_k_pk, new_k_sc, _ = self.kv_q.compress_kv(key_states)
            new_v_pk, new_v_sc, _ = self.kv_q.compress_kv(value_states)
            merged_k_sh = (*old_k_sh[:-2], old_k_sh[-2] + step_tokens, old_k_sh[-1])
            merged_v_sh = (*old_v_sh[:-2], old_v_sh[-2] + step_tokens, old_v_sh[-1])
            self.key_cache[layer_idx] = (
                torch.cat([old_k_pk, new_k_pk], dim=0),
                torch.cat([old_k_sc, new_k_sc], dim=0),
                merged_k_sh,
                old_k_dt,
            )
            self.value_cache[layer_idx] = (
                torch.cat([old_v_pk, new_v_pk], dim=0),
                torch.cat([old_v_sc, new_v_sc], dim=0),
                merged_v_sh,
                old_v_dt,
            )
        else:
            self.key_cache[layer_idx] = (*self.kv_q.compress_kv(k_full), key_states.dtype)
            self.value_cache[layer_idx] = (*self.kv_q.compress_kv(v_full), value_states.dtype)

        return k_full, v_full


    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._seen_tokens

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_mask_sizes(self, cache_position: Any, layer_idx: int) -> Tuple[int, int]:
        query_length = cache_position if isinstance(cache_position, int) else int(cache_position.shape)
        kv_length = self.get_seq_length(layer_idx) + query_length
        return kv_length, 0

    @torch.no_grad()
    def chunked_kv_attention_scores(
        self,
        query_states: torch.Tensor,
        layer_idx: int,
        scale: float,
        chunk_tokens: int = 512,
    ) -> torch.Tensor:
        """
        Вычисляет матрицу внимания `Q @ K^T * scale` по сжатому KV-кэшу порциями по `chunk_tokens`,
        исключая пиковую аллокацию всего разжатого кэша в VRAM на длинном контексте.
        """
        if len(self.key_cache) <= layer_idx:
            return torch.empty(0, device=query_states.device, dtype=query_states.dtype)
        k_full = self.kv_q.decompress_kv(*self.key_cache[layer_idx]).to(query_states.dtype)
        seq_len = k_full.size(-2)
        if seq_len <= chunk_tokens:
            return torch.matmul(query_states, k_full.transpose(-1, -2)) * scale
        parts = []
        for s in range(0, seq_len, chunk_tokens):
            e = min(s + chunk_tokens, seq_len)
            parts.append(torch.matmul(query_states, k_full[..., s:e, :].transpose(-1, -2)) * scale)
        return torch.cat(parts, dim=-1)

        
class VCoreSphericalEmbedding(nn.Module):
    """
    Сжатый слой nn.Embedding на гиперболических сферических кодах E₈:
    хранит словарь в формате (uint8 idx, fp16 radius) (~1.0 b/w) и распаковывает
    на лету только запрошенные токены `input_ids` без аллокации всей FP16 таблицы.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        if embedding_dim % 8 != 0:
            raise ValueError(f"embedding_dim ({embedding_dim}) должно делиться на 8 для E₈")
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.groups_per_row = embedding_dim // 8

        self.register_buffer("vcore_sph_idx", torch.zeros((num_embeddings, self.groups_per_row), dtype=torch.uint8))
        self.register_buffer("vcore_sph_rad", torch.zeros((num_embeddings, self.groups_per_row), dtype=torch.float16))

    @classmethod
    def from_packed(cls, idx: torch.Tensor, rad: torch.Tensor, shape: Tuple[int, int]) -> "VCoreSphericalEmbedding":
        num_emb, emb_dim = shape
        layer = cls(num_emb, emb_dim)
        layer.vcore_sph_idx.copy_(idx.view(num_emb, emb_dim // 8))
        layer.vcore_sph_rad.copy_(rad.view(num_emb, emb_dim // 8).to(torch.float16))
        return layer

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        sel_idx = self.vcore_sph_idx[input_ids]
        sel_rad = self.vcore_sph_rad[input_ids]
        out_shape = (*input_ids.shape, self.embedding_dim)
        return unpack_spherical_code(sel_idx, sel_rad, out_shape, lattice="e8", dtype=torch.float16)


class VCoreSphericalLinear(nn.Module):
    """Сжатый выходной слой lm_head на гиперболических сферических кодах E₈."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        num_blocks = (out_features * in_features + 7) // 8
        self.register_buffer("vcore_sph_idx", torch.zeros(num_blocks, dtype=torch.uint8))
        self.register_buffer("vcore_sph_rad", torch.zeros(num_blocks, dtype=torch.float16))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    def from_packed(
        cls, idx: torch.Tensor, rad: torch.Tensor, shape: Tuple[int, int], bias: Optional[torch.Tensor] = None
    ) -> "VCoreSphericalLinear":
        out_f, in_f = shape
        layer = cls(in_f, out_f, bias=(bias is not None))
        layer.vcore_sph_idx.copy_(idx)
        layer.vcore_sph_rad.copy_(rad.to(torch.float16))
        if bias is not None:
            layer.bias.copy_(bias.to(torch.float16))
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chunk_rows = 16384
        if self.out_features <= chunk_rows:
            w = unpack_spherical_code(
                self.vcore_sph_idx, self.vcore_sph_rad, (self.out_features, self.in_features), lattice="e8", dtype=x.dtype
            )
            bias = self.bias.to(x.dtype) if self.bias is not None else None
            return F.linear(x, w, bias)

        blocks_per_row = (self.in_features + 7) // 8
        out_chunks = []
        for r in range(0, self.out_features, chunk_rows):
            r_end = min(self.out_features, r + chunk_rows)
            w_chunk = unpack_spherical_code(
                self.vcore_sph_idx[r * blocks_per_row : r_end * blocks_per_row],
                self.vcore_sph_rad[r * blocks_per_row : r_end * blocks_per_row],
                (r_end - r, self.in_features),
                lattice="e8",
                dtype=x.dtype,
            )
            b_chunk = self.bias[r:r_end].to(x.dtype) if self.bias is not None else None
            out_chunks.append(F.linear(x, w_chunk, b_chunk))
        return torch.cat(out_chunks, dim=-1)


class VCoreIntegerRMSNorm(nn.Module):
    """Бесплюючая (Integer-Only) замена RMSNorm на базе `fixedPointInvSqrtStepZ` (Q14)."""

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("weight", weight.detach().clone())
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return integer_only_rmsnorm(x, self.weight, eps=self.eps, newton_iters=4, frac_bits=14)


class VCoreLinear(nn.Module):
    """
    Drop-in замена для nn.Linear (2-bit / 4-bit + Δ=1 перестановка каналов с выбросами).
    Использует CUDA-ядра на GPU и нативный AVX2 C++ движок (libvcore_cpu.so) на CPU.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 32,
        bits: int = 2,
        bias: bool = False,
        has_perm: bool = False,
        has_hadamard: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.bits = bits
        self.has_hadamard = has_hadamard

        num_elems = out_features * in_features
        packed_len = (num_elems + 3) // 4 if bits == 2 else (num_elems + 1) // 2
        num_blocks = (num_elems + group_size - 1) // group_size

        self.register_buffer("vcore_packed", torch.zeros(packed_len, dtype=torch.uint8))
        self.register_buffer("vcore_scales", torch.zeros(num_blocks, dtype=torch.float16))
        if has_perm:
            self.register_buffer("vcore_perm", torch.arange(in_features, dtype=torch.int64))
        else:
            self.vcore_perm = None

        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    def from_packed_tensors(
        cls,
        packed: torch.Tensor,
        scales: torch.Tensor,
        shape: Tuple[int, int],
        group_size: int,
        bits: int = 2,
        bias: Optional[torch.Tensor] = None,
        perm: Optional[torch.Tensor] = None,
        has_hadamard: bool = False,
    ) -> "VCoreLinear":
        out_features, in_features = shape
        layer = cls(
            in_features,
            out_features,
            group_size=group_size,
            bits=bits,
            bias=(bias is not None),
            has_perm=(perm is not None),
            has_hadamard=has_hadamard,
        )

        layer.vcore_packed.copy_(packed)
        layer.vcore_scales.copy_(scales.to(torch.float16))
        if perm is not None:
            layer.vcore_perm.copy_(perm.to(torch.int64))
        if bias is not None:
            layer.bias.copy_(bias.to(torch.float16))
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        batch_tokens = x_2d.size(0)
        if self.has_hadamard and (self.in_features % 8 == 0):
            orig_dt = x_2d.dtype
            x_2d = (fwht_8(x_2d.to(torch.float32).view(-1, 8)) * 0.3535533905932738).view_as(x_2d).to(orig_dt)
        if self.vcore_perm is not None:
            x_2d = x_2d[:, self.vcore_perm]

        if (
            self.bits == 2
            and _CUDA_LIB is not None
            and x_2d.is_cuda
            and (self.in_features % self.group_size == 0)
            and (self.in_features % 4 == 0)
        ):
            x_f32 = x_2d.contiguous().to(torch.float32)
            scales_f32 = self.vcore_scales.contiguous().to(torch.float32)
            y_f32 = torch.empty((batch_tokens, self.out_features), dtype=torch.float32, device=x.device)

            _CPU_LIB.vcore_cpu_fused_gemm(
                ctypes.c_void_p(self.vcore_packed.data_ptr()),
                ctypes.c_void_p(scales_f32.data_ptr()),
                ctypes.c_void_p(x_f32.data_ptr()),
                ctypes.c_void_p(y_f32.data_ptr()),
                batch_tokens,
                self.out_features,
                self.in_features,
                self.group_size,
            )
            out = y_f32.to(x.dtype)
            if self.bias is not None:
                out = out + self.bias.to(x.dtype)
            return out.reshape(*orig_shape[:-1], self.out_features)

        if (
            self.bits == 4
            and _CUDA_LIB is not None
            and hasattr(_CUDA_LIB, "run_vcore_fused_int4_gemm")
            and x_2d.is_cuda
            and (self.in_features % self.group_size == 0)
            and (self.in_features % 8 == 0)
        ):
            x_f32 = x_2d.contiguous().to(torch.float32)
            scales_f32 = self.vcore_scales.contiguous().to(torch.float32)
            y_f32 = torch.empty((batch_tokens, self.out_features), dtype=torch.float32, device=x.device)

            _CUDA_LIB.run_vcore_fused_int4_gemm(
                ctypes.c_void_p(self.vcore_packed.data_ptr()),
                ctypes.c_void_p(scales_f32.data_ptr()),
                ctypes.c_void_p(x_f32.data_ptr()),
                ctypes.c_void_p(y_f32.data_ptr()),
                batch_tokens,
                self.out_features,
                self.in_features,
                self.group_size,
            )
            out = y_f32.to(x.dtype)
            if self.bias is not None:
                out = out + self.bias.to(x.dtype)
            return out.reshape(*orig_shape[:-1], self.out_features)

        if (
            self.bits == 4
            and _CPU_LIB is not None
            and hasattr(_CPU_LIB, "vcore_cpu_fused_gemm_int4")
            and (not x_2d.is_cuda)
            and (self.in_features % self.group_size == 0)
            and (self.in_features % 8 == 0)
        ):
            x_f32 = x_2d.contiguous().to(torch.float32)
            scales_f32 = self.vcore_scales.contiguous().to(torch.float32)
            y_f32 = torch.empty((batch_tokens, self.out_features), dtype=torch.float32, device=x.device)

            _CPU_LIB.vcore_cpu_fused_gemm_int4(
                ctypes.c_void_p(self.vcore_packed.data_ptr()),
                ctypes.c_void_p(scales_f32.data_ptr()),
                ctypes.c_void_p(x_f32.data_ptr()),
                ctypes.c_void_p(y_f32.data_ptr()),
                batch_tokens,
                self.out_features,
                self.in_features,
                self.group_size,
            )
            out = y_f32.to(x.dtype)
            if self.bias is not None:
                out = out + self.bias.to(x.dtype)
            return out.reshape(*orig_shape[:-1], self.out_features)

        num_elems = self.out_features * self.in_features
        padded_elems = ((num_elems + self.group_size - 1) // self.group_size) * self.group_size
        if self.bits == 2:
            grid = unpack_uint8_to_ternary(self.vcore_packed, (padded_elems,)).to(x.device)
        else:
            grid = unpack_uint8_to_int4(self.vcore_packed, (padded_elems,)).to(x.device)

        scales = self.vcore_scales.to(torch.float32)
        w_restored = (
            (grid.reshape(-1, self.group_size) * scales.unsqueeze(1))
            .reshape(-1)[:num_elems]
            .reshape(self.out_features, self.in_features)
            .to(x.dtype)
        )
        del grid, scales

        bias_cast = self.bias.to(x.dtype) if self.bias is not None else None
        out = F.linear(x_2d, w_restored, bias_cast)
        return out.reshape(*orig_shape[:-1], self.out_features)
        if self.bits == 4 and (not self.has_hadamard) and getattr(self, "_cached_w_int4", None) is not None:
            return F.linear(
                x,
                self._cached_w_int4,
                self.bias.to(x.dtype) if self.bias is not None else None,
            )

        num_elems = self.out_features * self.in_features
        padded_elems = ((num_elems + self.group_size - 1) // self.group_size) * self.group_size
        if self.bits == 2:
            grid = unpack_uint8_to_ternary(self.vcore_packed, (padded_elems,)).to(x.device)
        else:
            grid = unpack_uint8_to_int4(self.vcore_packed, (padded_elems,)).to(x.device)

        scales = self.vcore_scales.to(torch.float32)
        w_restored = (
            (grid.reshape(-1, self.group_size) * scales.unsqueeze(1))
            .reshape(-1)[:num_elems]
            .reshape(self.out_features, self.in_features)
            .to(x.dtype)
        )
        if self.bits == 4 and (not self.has_hadamard) and x.is_cuda and torch.cuda.mem_get_info(x.device)[0] > 2 * (1024 ** 3):
            w_cache = w_restored
            if self.vcore_perm is not None:
                w_cache = w_cache[:, torch.argsort(self.vcore_perm.to(x.device))]
            self._cached_w_int4 = w_cache

        del grid, scales

        bias_cast = self.bias.to(x.dtype) if self.bias is not None else None
        out = F.linear(x_2d, w_restored, bias_cast)
        return out.reshape(*orig_shape[:-1], self.out_features)

def inject_vcore_layers(
    model: nn.Module,
    state_dict: Dict[str, torch.Tensor],
    integer_only: bool = False,
) -> nn.Module:
    for full_name, module in list(model.named_modules()):
        # 1. Подмена сжатых линейных слоёв (1.58-bit / INT4 или Spherical E₈ lm_head)
        if isinstance(module, nn.Linear):
            w_key = f"{full_name}.weight"
            packed_key = f"{w_key}.vcore_packed"
            sph_key = f"{w_key}.vcore_sph_idx"

            if packed_key in state_dict:
                packed = state_dict[packed_key]
                scales = state_dict[f"{w_key}.vcore_scales"]
                out_f, in_f = map(int, state_dict[f"{w_key}.vcore_shape"].tolist())
                g_size = int(state_dict[f"{w_key}.vcore_group"].item())
                bits = int(state_dict[f"{w_key}.vcore_bits"].item()) if f"{w_key}.vcore_bits" in state_dict else 2
                perm = state_dict.get(f"{w_key}.vcore_perm", None)
                bias_tensor = state_dict.get(f"{full_name}.bias", None)
                has_hadamard = bool(f"{w_key}.vcore_hadamard" in state_dict)

                vcore_layer = VCoreLinear.from_packed_tensors(
                    packed=packed,
                    scales=scales,
                    shape=(out_f, in_f),
                    group_size=g_size,
                    bits=bits,
                    bias=bias_tensor,
                    perm=perm,
                    has_hadamard=has_hadamard,
                )
                parts = full_name.split(".")
                parent = model
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], vcore_layer)

            elif sph_key in state_dict:
                sp_idx = state_dict[sph_key]
                sp_rad = state_dict[f"{w_key}.vcore_sph_rad"]
                out_f, in_f = map(int, state_dict[f"{w_key}.vcore_shape"].tolist())
                bias_tensor = state_dict.get(f"{full_name}.bias", None)

                sph_lin = VCoreSphericalLinear.from_packed(
                    idx=sp_idx, rad=sp_rad, shape=(out_f, in_f), bias=bias_tensor
                )
                parts = full_name.split(".")
                parent = model
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], sph_lin)

        # 2. Подмена сжатого словаря эмбеддингов (embed_tokens) на VCoreSphericalEmbedding
        elif isinstance(module, nn.Embedding):
            w_key = f"{full_name}.weight"
            sph_key = f"{w_key}.vcore_sph_idx"
            if sph_key in state_dict:
                sp_idx = state_dict[sph_key]
                sp_rad = state_dict[f"{w_key}.vcore_sph_rad"]
                num_emb, emb_dim = map(int, state_dict[f"{w_key}.vcore_shape"].tolist())

                sph_emb = VCoreSphericalEmbedding.from_packed(
                    idx=sp_idx, rad=sp_rad, shape=(num_emb, emb_dim)
                )
                parts = full_name.split(".")
                parent = model
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], sph_emb)
            elif f"{w_key}.vcore_packed" in state_dict:
                packed = state_dict[f"{w_key}.vcore_packed"]
                scales = state_dict[f"{w_key}.vcore_scales"].to(torch.float32)
                num_emb, emb_dim = map(int, state_dict[f"{w_key}.vcore_shape"].tolist())
                g_size = int(state_dict[f"{w_key}.vcore_group"].item())
                bits = int(state_dict[f"{w_key}.vcore_bits"].item()) if f"{w_key}.vcore_bits" in state_dict else 2
                tot = num_emb * emb_dim
                pad = ((tot + g_size - 1) // g_size) * g_size
                grid = unpack_uint8_to_ternary(packed, (pad,)) if bits == 2 else unpack_uint8_to_int4(packed, (pad,))
                w_restored = (grid.reshape(-1, g_size) * scales.unsqueeze(1)).reshape(-1)[:tot].reshape(num_emb, emb_dim)
                perm = state_dict.get(f"{w_key}.vcore_perm", None)
                if perm is not None:
                    w_restored = w_restored.index_select(1, torch.argsort(perm))
                module.weight = nn.Parameter(w_restored.to(module.weight.dtype), requires_grad=False)


        
        # 3. В режиме integer_only подменяем RMSNorm на целочисленный VCoreIntegerRMSNorm
        elif integer_only and hasattr(module, "weight") and "RMSNorm" in type(module).__name__:
            eps = float(getattr(module, "variance_epsilon", getattr(module, "eps", 1e-6)))
            int_norm = VCoreIntegerRMSNorm(module.weight, eps=eps)
            parts = full_name.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], int_norm)

    non_packed = {k: v for k, v in state_dict.items() if ".vcore_" not in k}
    model.load_state_dict(non_packed, strict=False, assign=True)
    if hasattr(model, "tie_weights") and not any(
        isinstance(m, (VCoreSphericalEmbedding, VCoreSphericalLinear)) for m in model.modules()
    ):
        model.tie_weights()
    return model


def load_vcore_causal_lm(
    model_dir: str,
    device: str = "cpu",
    dtype: torch.dtype = torch.float16,
    integer_only: bool = False,
    trust_remote_code: bool = False,
):
    import json
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        from accelerate import init_empty_weights
        ctx = init_empty_weights()
    except ImportError:
        ctx = nullcontext()

    vcore_cert = None
    if os.path.isfile(model_dir) and str(model_dir).endswith(".vcore"):
        from .vcore_bundle import load_vcore_bundle_zero_copy

        merged_sd, text_files, vcore_cert = load_vcore_bundle_zero_copy(model_dir)
        if "config.json" not in text_files:
            raise FileNotFoundError(f"В бандле {model_dir} отсутствует config.json")
        cfg_dict = json.loads(text_files["config.json"])
        model_type = cfg_dict.pop("model_type", "qwen2")
        config = AutoConfig.for_model(model_type, **cfg_dict)
    else:
        config = AutoConfig.from_pretrained(model_dir, trust_remote_code=trust_remote_code)
        shard_files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        if not shard_files:
            raise FileNotFoundError(f"В папке {model_dir} не найдены .safetensors файлы")
        merged_sd: Dict[str, torch.Tensor] = {}
        for sf in shard_files:
            merged_sd.update(load_file(sf))

    with ctx:
        model = AutoModelForCausalLM.from_config(config, dtype=dtype, trust_remote_code=trust_remote_code)

    model = inject_vcore_layers(model, merged_sd, integer_only=integer_only)
    if any(p.is_meta for p in model.parameters()):
        model = model.to_empty(device=device)
        for mod in model.modules():
            if hasattr(mod, "rotary_emb") and hasattr(mod.rotary_emb, "inv_freq"):
                if mod.rotary_emb.inv_freq.is_meta:
                    mod.rotary_emb.__init__(config=config)
                    mod.rotary_emb.to(device)
    else:
        model = model.to(device=device)

    model = model.to(dtype=dtype).eval()
    if vcore_cert is not None:
        model.vcore_certificate = vcore_cert
    return model



class VCoreModelForCausalLM:
    @staticmethod
    def from_vcore_pretrained(
        model_dir: str,
        device: str = "cpu",
        dtype: torch.dtype = torch.float16,
        integer_only: bool = False,
        trust_remote_code: bool = False,
    ):
        return load_vcore_causal_lm(
            model_dir=model_dir,
            device=device,
            dtype=dtype,
            integer_only=integer_only,
            trust_remote_code=trust_remote_code,
        )
