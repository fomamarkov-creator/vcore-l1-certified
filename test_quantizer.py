import os
import subprocess
import tempfile
import traceback
import torch
import torch.nn as nn
from safetensors.torch import save_file, load_file
from vcore_l1 import (
    VCoreTernaryQuantizer,
    VCoreLinear,
    VCoreSphericalEmbedding,
    VCoreSphericalLinear,
    VCoreDynamicCache,
    inject_vcore_layers,
    verify_with_lean4_engine,
    solve_chain_overlap_fpt,
    solve_continuous_chain_dp,
    solve_triple_overlap_fpt,
    quantize_ternary_triangular_feedback,
    MARKOV_LE0_GAP,
    MARKOV_ZERO_INVERSION,
    MARKOV_LOCK_THRESHOLD,
    hcp12_isotropic_smooth,
    compute_pore_equilibrium,
    VCoreQATLinear,
    fwht_4,
    fwht_8,
    fwht_16,
    fwht_32,
    quantize_3hcp_lattice,
    quantize_d4_lattice,
    quantize_e8_lattice,
    quantize_barnes_wall32_lattice,
    VCoreSuperQuantizer,
    VCoreInDomainHadamardLinear,
    VCoreLUTLinear,
    allocate_mixed_lattice,
    certify_transformer_block_e2e,
    verify_rope_key_drift,
    golay24_syndrome_decode,
    register_inversion_split,
    quantize_24_sparse_l1,
    fit_datafree_l1_lora,
    verify_moe_routing_safety,
    verify_matmul_freivalds,
    apply_cross_layer_compensation,
    quantize_spherical_code,
    integer_only_softmax,
    integer_only_rmsnorm,
    integer_only_cayley_rope,
    probe_hardware,
    get_dispatcher,
    export_vcore_bundle,
    unpack_vcore_bundle_to_temp,
    repack_vlm_model,
    decompose_to_dyadic_vnodes,
    MarkovMatrixAnalyzer,
    get_markov_impedance,
    find_optimal_resonant_scale,
    scan_model_tomography,
    surgical_unlearn_concept,
    MARKOV_QUANTUM_V256,
    v256_dual_register_split,
    apply_3hcp_gauge_rotate_left,
    apply_3hcp_gauge_rotate_right,
    qat_balaban_outlier_clip,

)



def absmean_bitnet_quantize(weights: torch.Tensor) -> torch.Tensor:
    gamma = torch.mean(torch.abs(weights))
    if gamma == 0:
        return torch.zeros_like(weights)
    return torch.clamp(torch.round(weights / gamma), -1.0, 1.0) * gamma


def main():
    print("=== 1. Проверка математического ядра Lean 4 (24 модуля) ===")
    print(verify_with_lean4_engine().strip())

    print("\n=== 2. Сравнение с BitNet (absmean), Activation-Weighted L1 и Triangular Feedback ===")
    torch.manual_seed(42)
    weights = torch.randn(128, 256) * 0.05
    weights[torch.rand_like(weights) < 0.005] *= 40.0

    err_bitnet = torch.sum(torch.abs(weights - absmean_bitnet_quantize(weights))).item()
    q = VCoreTernaryQuantizer(group_size=32, theta=1e-4, auto_theta=True)
    w_vcore, _, _ = q.quantize(weights)
    err_vcore = torch.sum(torch.abs(weights - w_vcore)).item()
    assert err_vcore < err_bitnet

    act_imp = torch.ones(256)
    act_imp[:16] = 25.0
    w_weighted, _, _ = q.quantize(weights, activation_scales=act_imp)
    weighted_err_unweighted = torch.sum(act_imp.view(1, -1) * torch.abs(weights - w_vcore)).item()
    weighted_err_aware = torch.sum(act_imp.view(1, -1) * torch.abs(weights - w_weighted)).item()
    assert weighted_err_aware <= weighted_err_unweighted

    X_calib = torch.randn(64, 256)
    X_calib[:, 1] = 0.85 * X_calib[:, 0] + 0.15 * X_calib[:, 1]
    cov = (X_calib.T @ X_calib) / 64.0 + 1e-3 * torch.eye(256)
    R_upper = torch.linalg.cholesky(cov).T
    w_tri, _, _ = quantize_ternary_triangular_feedback(weights, R_upper, group_size=32)
    assert w_tri.shape == weights.shape

    print("\n=== 3. Тест каскада, Cross-Layer компенсации и Spherical Embeddings (--spherical-emb) ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        in_dir = os.path.join(tmpdir, "model_in")
        out_dir = os.path.join(tmpdir, "model_out")
        os.makedirs(in_dir, exist_ok=True)

        class TinyTransformerNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(64, 64)
                self.up_proj = nn.Linear(64, 128, bias=False)
                self.down_proj = nn.Linear(128, 64, bias=False)
                self.lm_head = nn.Linear(64, 64, bias=False)

            def forward(self, ids):
                h = self.embed_tokens(ids)
                h = self.down_proj(self.up_proj(h))
                return self.lm_head(h)

        net = TinyTransformerNet().to(torch.float16)
        with torch.no_grad():
            net.down_proj.weight.copy_(torch.linspace(-7.0, 7.0, 128 * 64, dtype=torch.float16).view(64, 128))

        sd = {
            "model.embed_tokens.weight": net.embed_tokens.weight,
            "model.layers.0.mlp.up_proj.weight": net.up_proj.weight,
            "model.layers.0.mlp.down_proj.weight": net.down_proj.weight,
            "lm_head.weight": net.lm_head.weight,
        }
        save_file(sd, os.path.join(in_dir, "model.safetensors"))

        subprocess.run(
            [
                "vcore-pack",
                "--input", in_dir,
                "--output", out_dir,
                "--group-size", "64",
                "--max-rel-error", "0.35",
                "--spherical-emb",
            ],
            check=True,
        )

        packed_sd = load_file(os.path.join(out_dir, "model.safetensors"))
        assert "model.embed_tokens.weight.vcore_sph_idx" in packed_sd
        assert "lm_head.weight.vcore_sph_idx" in packed_sd

        mapped_sd = {
            "embed_tokens.weight.vcore_sph_idx": packed_sd["model.embed_tokens.weight.vcore_sph_idx"],
            "embed_tokens.weight.vcore_sph_rad": packed_sd["model.embed_tokens.weight.vcore_sph_rad"],
            "embed_tokens.weight.vcore_shape": packed_sd["model.embed_tokens.weight.vcore_shape"],
            "lm_head.weight.vcore_sph_idx": packed_sd["lm_head.weight.vcore_sph_idx"],
            "lm_head.weight.vcore_sph_rad": packed_sd["lm_head.weight.vcore_sph_rad"],
            "lm_head.weight.vcore_shape": packed_sd["lm_head.weight.vcore_shape"],
        }
        inject_vcore_layers(net, mapped_sd, integer_only=True)
        assert isinstance(net.embed_tokens, VCoreSphericalEmbedding)
        assert isinstance(net.lm_head, VCoreSphericalLinear)
        logits_out = net(torch.tensor([[1, 5, 10]], dtype=torch.long))
        assert logits_out.shape == (1, 3, 64)
        cache = VCoreDynamicCache(group_size=32, mode="spherical")
    k1, v1 = torch.randn(1, 4, 8, 64), torch.randn(1, 4, 8, 64)
    k2, v2 = torch.randn(1, 4, 1, 64), torch.randn(1, 4, 1, 64)
    cache.update(k1, v1, layer_idx=0)
    k_cat, _ = cache.update(k2, v2, layer_idx=0)
    assert k_cat.shape == (1, 4, 9, 64) and cache.get_seq_length() == 9

    w_chain = torch.tensor([4.0, 0.0, -4.0, 0.0])
    c_opt, fpt_cost = solve_chain_overlap_fpt(w_chain, num_grid=9)
    assert c_opt.shape == (4,) and abs(fpt_cost - 8.0) < 1e-6

    w_cont = torch.tensor([4.0, 8.0, 4.0])
    c_cont, cont_cost = solve_continuous_chain_dp(w_cont)
    assert c_cont.shape == (3,) and abs(cont_cost - 8.0) < 1e-5

    w_triple = torch.tensor([2.0, 0.0, 6.0, 4.0])
    grid_tw2 = torch.tensor([-2.0, 0.0, 2.0, 4.0])
    c_tw2, tw2_cost = solve_triple_overlap_fpt(w_triple, grid=grid_tw2)
    assert c_tw2.shape == (4,) and abs(tw2_cost - 6.0) < 1e-5

    print("\n=== 4. Тест модулей 13–24, Hardware Probe, .vcore Bundle и VLM ===")
    v4 = torch.randn(16, 4)
    assert torch.allclose(fwht_4(fwht_4(v4)), v4, atol=1e-5)
    v8 = torch.randn(16, 8)
    assert torch.allclose(fwht_8(fwht_8(v8)), 8.0 * v8, atol=1e-4)
    v16 = torch.randn(8, 16)
    assert torch.allclose(fwht_16(fwht_16(v16)), 16.0 * v16, atol=1e-4)
    v32 = torch.randn(8, 32)
    assert torch.allclose(fwht_32(fwht_32(v32)), 32.0 * v32, atol=1e-3)

    w_test = torch.randn(64, 128)
    w_3hcp, _, _ = quantize_3hcp_lattice(w_test)
    w_d4, _, _ = quantize_d4_lattice(w_test)
    w_e8, idx_e8, _ = quantize_e8_lattice(w_test, use_hadamard=True)
    w_bw32, _, _ = quantize_barnes_wall32_lattice(w_test, use_hadamard32=True)
    assert w_3hcp.shape == w_test.shape and w_d4.shape == w_test.shape and w_e8.shape == w_test.shape
    assert w_bw32.shape == w_test.shape
    assert idx_e8.dtype == torch.uint8 and idx_e8.numel() == (64 * 128) // 8

    sq = VCoreSuperQuantizer(rel_error_budget=0.30)
    _, sq_stats = sq.quantize(w_test)
    assert sq_stats["actual_l1_err"] <= sq_stats["certified_max_l1_err"] + 1e-4

    lin_fp = nn.Linear(128, 64, bias=True)
    lin_w8 = VCoreInDomainHadamardLinear.from_linear(lin_fp)
    lin_lut = VCoreLUTLinear.from_linear(lin_fp, lora_rank=16, lora_iters=6)
    x_in = torch.randn(8, 128)
    assert torch.allclose(lin_w8(x_in), lin_lut(x_in), atol=1e-3)

    _, mix_sum = allocate_mixed_lattice(
        [("attn.v_proj", 10_000_000, 0.02), ("mlp.gate_proj", 50_000_000, 0.015), ("mlp.up_proj", 50_000_000, 0.015)],
        target_avg_bpw=0.82,
    )
    assert mix_sum["certified_budget_ok"] == 1.0
    assert certify_transformer_block_e2e(0.01, 0.005, 0.005, 0.01, 0.01, 0.01, 2.0) > 0.0

    ok_rope, _ = verify_rope_key_drift(torch.ones(4, 2), torch.zeros(4, 2), torch.full((4, 2), 0.05), max_drift_bound=0.25)
    assert ok_rope
    cw_clean, syn_after = golay24_syndrome_decode((1 << 5) ^ (1 << 11))
    assert syn_after != 0 and cw_clean == 0

    assert abs(MARKOV_LE0_GAP - 0.024) < 1e-7
    w_out = torch.tensor([10.0, 300.0, -5.0, -400.0])
    main_ch, reg_out = register_inversion_split(w_out, limit=256.0)
    assert torch.allclose(main_ch + reg_out, w_out) and torch.max(torch.abs(main_ch)).item() < 256.0

    w_sp = quantize_24_sparse_l1(torch.randn(32, 64))
    assert int(torch.max(torch.count_nonzero(w_sp.view(-1, 4), dim=1)).item()) <= 2

    residual = w_test - w_e8
    err_before = torch.sum(torch.abs(residual)).item()
    U_lora, V_lora = fit_datafree_l1_lora(residual, rank=8, iters=4)
    err_after = torch.sum(torch.abs(residual - U_lora @ V_lora)).item()
    assert err_after < err_before

    assert verify_moe_routing_safety(torch.tensor([3.0, 2.5, 1.0, 0.2]), torch.tensor([0.1, 0.1, 0.1, 0.1]), top_k=2)
    A_m, B_m = torch.randn(32, 64), torch.randn(64, 32)
    assert verify_matmul_freivalds(A_m, B_m, A_m @ B_m)

    w1_f = torch.randn(32, 64)
    w1_q, _, _ = q.quantize(w1_f)
    w2_f = torch.randn(16, 32)
    w2_c, drift_ratio = apply_cross_layer_compensation(w1_f, w1_q, w2_f, dampening=0.8)
    assert w2_c.shape == w2_f.shape and drift_ratio <= 1.0

    emb_q, max_chord = quantize_spherical_code(torch.randn(16, 64), lattice="e8", hyperbolic_poincare=True)
    assert emb_q.shape == (16, 64) and max_chord < 2.0

    sm_int = integer_only_softmax(torch.randn(4, 16), k_squarings=5, frac_bits=20)
    assert torch.allclose(sm_int.sum(dim=-1), torch.ones(4), atol=1e-3)

    rms_int = integer_only_rmsnorm(torch.randn(4, 64), torch.ones(64), newton_iters=4, frac_bits=14)
    assert rms_int.shape == (4, 64)

    q_rope, k_rope = integer_only_cayley_rope(torch.randn(1, 2, 4, 16), torch.randn(1, 2, 4, 16), torch.arange(4))
    assert q_rope.shape == (1, 2, 4, 16) and k_rope.shape == (1, 2, 4, 16)

    hw = probe_hardware()
    disp = get_dispatcher()
    assert hw.cpu_cores >= 1 and disp.active_backend_name() != ""

    with tempfile.TemporaryDirectory() as vlm_tmp:
        vlm_in = os.path.join(vlm_tmp, "vlm_in")
        vlm_out = os.path.join(vlm_tmp, "vlm_out")
        os.makedirs(vlm_in, exist_ok=True)
        save_file(
            {
                "visual.blocks.0.attn.qkv.weight": torch.randn(64, 64, dtype=torch.float16),
                "model.layers.0.mlp.up_proj.weight": torch.randn(128, 64, dtype=torch.float16),
                "model.layers.0.mlp.down_proj.weight": torch.randn(64, 128, dtype=torch.float16),
            },
            os.path.join(vlm_in, "model.safetensors"),
        )
        vlm_st = repack_vlm_model(vlm_in, vlm_out, group_size=64, max_rel_error=0.45)
        assert vlm_st["vision_spherical_e8_layers"] == 1

        bundle_file = os.path.join(vlm_tmp, "test_model.vcore")
        b_info = export_vcore_bundle(vlm_out, bundle_file, max_rel_error=0.35, spherical_emb=True)
        assert os.path.isfile(bundle_file) and b_info["certified_max_block_drift"] > 0.0
        unpacked_dir, cert_back = unpack_vcore_bundle_to_temp(bundle_file)
        assert os.path.isfile(os.path.join(unpacked_dir.name, "model.safetensors"))
        assert cert_back["freivalds_verified"] is True
        
        vnode_blk, vnode_err = decompose_to_dyadic_vnodes(torch.tensor([16.0, -32.5, 0.0, 128.25]))
        assert vnode_blk.certified_contraction is True and vnode_err < 1e-3

        # Проверка Модуля 27 (MarkovL1V256Upgrades: 7 апгрейдов V256)
        assert abs(MARKOV_ZERO_INVERSION - 262.144) < 1e-6
        assert abs(MARKOV_LOCK_THRESHOLD - (125.0 / 192.0)) < 1e-6
        assert cert_back.get("v256_upgrades_stamp") == "VCORE-V256-UPGRADES-MARKOV-EFIM-2026"

        # Апгрейд 2: Динамический Электрический Замок KV-кэша
        cache_lock = VCoreDynamicCache(group_size=32, mode="spherical", electric_lock=True)
        kl_out, _ = cache_lock.update(torch.randn(1, 2, 4, 32), torch.randn(1, 2, 4, 32), layer_idx=0)
        assert kl_out.shape == (1, 2, 4, 32)

        # Апгрейд 3: Критерий равновесия поры Ω_pore = 1
        omega_eq, mismatch_eq = compute_pore_equilibrium(24.0, 24.0)
        assert abs(omega_eq - 1.0) < 1e-8 and abs(mismatch_eq) < 1e-8

        # Апгрейд 4: 12-точечный изотропный фильтр сглаживания 3HCP
        x_hcp = torch.randn(4, 32)
        x_sm = hcp12_isotropic_smooth(x_hcp, alpha=0.05)
        assert x_sm.shape == x_hcp.shape and abs(float(x_sm.mean().item()) - float(x_hcp.mean().item())) < 1e-5

        # Апгрейды 5 и 6: Быстрый 2:4 прунинг по порогу 125/192 и анизотропный MoE (11x)
        w_sp_fast = quantize_24_sparse_l1(torch.randn(16, 32), fast_lock_prune=True)
        assert int(torch.max(torch.count_nonzero(w_sp_fast.view(-1, 4), dim=1)).item()) <= 2
        assert verify_moe_routing_safety(
            torch.tensor([2.5, 2.0, 1.85, 0.5]),
            torch.tensor([0.1, 0.1, 0.5, 0.5]),
            top_k=2,
            anisotropic=True,
        )

        # Апгрейд 7: Модулярный сброс QAT в кольце Z/256Z и клиппинг Балабана (K⁻¹/⁴)
        qat_test = VCoreQATLinear(16, 8)
        with torch.no_grad():
            qat_test.weight[0, 0] = 300.0
        reset_cnt = qat_test.apply_modular_plateau_reset()
        assert reset_cnt == 1 and float(torch.abs(qat_test.weight[0, 0]).item()) < 256.0

        with torch.no_grad():
            qat_test.weight.normal_(0.0, 0.1)
            qat_test.weight[0, 1] = 40.0
        qat_test.apply_balaban_field_clip(stiffness_k=MARKOV_QUANTUM_V256)
        assert float(torch.abs(qat_test.weight[0, 1]).item()) < 40.0

        from vcore_l1 import train_vcore_step
        class _TinyQATLM(nn.Module):
            def __init__(self, layer):
                super().__init__()
                self.layer = layer
            def forward(self, input_ids, labels=None):
                return self.layer(input_ids)

        tiny_qat_lm = _TinyQATLM(qat_test)
        opt_qat = torch.optim.SGD(tiny_qat_lm.parameters(), lr=1e-3)
        loss_val = train_vcore_step(
            tiny_qat_lm,
            opt_qat,
            torch.randn(2, 16),
            torch.randint(0, 8, (2,)),
            balaban_clip=True,
        )
        assert loss_val >= 0.0


        # Проверка резонансного сканера и многоканального ЭМРТ-томографа весов
        analyzer = MarkovMatrixAnalyzer()
        assert analyzer.find_resonance(77) in (7, 11)
        assert get_markov_impedance(77, 7) < 1e-12
        opt_sc, opt_imp = find_optimal_resonant_scale(torch.randn(8, 32))
        assert opt_sc.shape == (8,) and opt_imp.shape == (8,)
        tomo = scan_model_tomography(
            {"layers.0.self_attn.q_proj.weight": torch.randn(128, 128)},
            activation_map={"layers.0.self_attn.q_proj.weight": torch.ones(128)},
            head_dim=64,
        )
        info_q = tomo["layers.0.self_attn.q_proj.weight"]
        assert info_q["contrast_enabled"] is True and info_q["hot_heads"] == "0/2" and "recommended_mode" in info_q

        # Проверка хирургического вырезания знаний (surgical_unlearn_concept)
        class _TinyToyLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding(32, 16)
                self.down_proj = torch.nn.Linear(16, 16, bias=False)
            def forward(self, input_ids, **kwargs):
                return self.down_proj(self.emb(input_ids))

        class _TinyTok:
            def __call__(self, text, return_tensors="pt", truncation=True, max_length=128):
                ids = torch.tensor([[min(ord(c) % 31 + 1, 31) for c in text[:8]] or [1]], dtype=torch.long)
                return {"input_ids": ids}

        toy_lm = _TinyToyLM()
        unlearn_res = surgical_unlearn_concept(toy_lm, _TinyTok(), target_prompts=["secret password 42"])
        assert unlearn_res["edited_layers"] == 1 and unlearn_res["total_l1_energy_ablated"] > 0.0
        
        from vcore_l1.optimus_projector import apply_optimus_resonance_filter, _extract_block_index
        w_opt_in = torch.randn(32, 64) * 0.05
        w_opt_out, opt_ok = apply_optimus_resonance_filter(w_opt_in, layer_name="model.layers.0.mlp.up_proj.weight", allowed_blocks={0})
        w_opt_skip, opt_skipped = apply_optimus_resonance_filter(w_opt_in, layer_name="model.layers.1.mlp.up_proj.weight", allowed_blocks={0})
        assert opt_ok is True and w_opt_out.shape == w_opt_in.shape
        assert opt_skipped is False and torch.equal(w_opt_skip, w_opt_in) and _extract_block_index("layers.12.self_attn") == 12
        
        # Проверка Модуля 25 (MarkovVCoreGaugeBridge: Калибровочный мост 3HCP / V256)
        assert abs(MARKOV_QUANTUM_V256 - 6.291456) < 1e-6
        w_gauge = torch.randn(32, 64) * 0.1
        w_gauge[0, 0] = 15.0  # Выброс выше порога выворота 6.291456 * median
        g_main, g_dual = v256_dual_register_split(w_gauge)
        assert torch.allclose(g_main + g_dual, w_gauge) and g_dual[0, 0].item() == 15.0

        # Ортогональная калибровочная инвариантность: (W₂ H₈ᵀ)(H₈ W₁ x) == W₂ W₁ x
        w1_g = torch.randn(64, 32)
        w2_g = torch.randn(32, 64)
        x_g = torch.randn(8, 32)
        y_orig = (x_g @ w1_g.T) @ w2_g.T
        w1_rot = apply_3hcp_gauge_rotate_left(w1_g)
        w2_rot = apply_3hcp_gauge_rotate_right(w2_g)
        y_rot = (x_g @ w1_rot.T) @ w2_rot.T
        assert torch.allclose(y_orig, y_rot, atol=1e-4)

        # Порог больших полей Балабана K⁻¹/⁴ для QAT
        w_bal = torch.randn(16, 32) * 0.1
        w_bal[0, 0] = 50.0
        w_bal_clipped = qat_balaban_outlier_clip(w_bal, stiffness_k=MARKOV_QUANTUM_V256)
        assert float(torch.abs(w_bal_clipped[0, 0]).item()) < 50.0

        # Инкрементальное обновление VCoreDynamicCache (bits=4) без повторного пересжатия префикса
        cache_inc = VCoreDynamicCache(group_size=32, bits=4, mode="auto", electric_lock=True)
        ki1, vi1 = torch.randn(1, 2, 4, 64), torch.randn(1, 2, 4, 64)
        ki2, vi2 = torch.randn(1, 2, 1, 64), torch.randn(1, 2, 1, 64)
        cache_inc.update(ki1, vi1, layer_idx=0)
        ki_full, _ = cache_inc.update(ki2, vi2, layer_idx=0)
        assert ki_full.shape == (1, 2, 5, 64) and cache_inc.get_seq_length() == 5
        
        # Проверка динамического авто-включения gauge_bridge в ЭМРТ-томографе
        w_spike = torch.randn(64, 64) * 0.02
        w_spike[0, 0] = 10.0  # Выброс с высоким пик-фактором (> 18.0)
        tomo_g = scan_model_tomography({"model.layers.0.mlp.up_proj.weight": w_spike})
        assert "use_gauge_bridge" in tomo_g["model.layers.0.mlp.up_proj.weight"]

        # Проверка сквозного CLI-запуска vcore-pack с флагом --gauge-bridge
        gauge_in = os.path.join(vlm_tmp, "gauge_in")
        gauge_out = os.path.join(vlm_tmp, "gauge_out")
        os.makedirs(gauge_in, exist_ok=True)
        save_file(
            {
                "model.layers.0.mlp.up_proj.weight": torch.randn(64, 32, dtype=torch.float16),
                "model.layers.0.mlp.down_proj.weight": torch.randn(32, 64, dtype=torch.float16),
            },
            os.path.join(gauge_in, "model.safetensors"),
        )
        subprocess.run(
            ["vcore-pack", "--input", gauge_in, "--output", gauge_out, "--gauge-bridge", "--max-rel-error", "0.45"],
            check=True,
        )
        assert os.path.isfile(os.path.join(gauge_out, "model.safetensors"))

            # Проверка --online-hadamard, --target-bpw и chunked_kv_attention_scores
        had_in = os.path.join(vlm_tmp, "had_in")
        had_out = os.path.join(vlm_tmp, "had_out")
        os.makedirs(had_in, exist_ok=True)
        save_file(
            {
                "model.layers.0.self_attn.q_proj.weight": torch.randn(32, 64, dtype=torch.float16),
                "model.layers.0.mlp.gate_proj.weight": torch.randn(64, 32, dtype=torch.float16),
            },
            os.path.join(had_in, "model.safetensors"),
        )
        subprocess.run(
            [
                "vcore-pack",
                "--input", had_in,
                "--output", had_out,
                "--online-hadamard",
                "--target-bpw", "1.75",
            ],
            check=True,
        )
        had_sd = load_file(os.path.join(had_out, "model.safetensors"))
        assert "model.layers.0.self_attn.q_proj.weight.vcore_hadamard" in had_sd

        class _TinyHadNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(64, 32, bias=False)
            def forward(self, x):
                return self.q_proj(x)

        had_net = _TinyHadNet().to(torch.float16)
        inject_vcore_layers(
            had_net,
            {
                k.replace("model.layers.0.self_attn.", ""): v
                for k, v in had_sd.items()
                if "q_proj" in k
            },
        )
        assert had_net.q_proj.has_hadamard is True
        assert had_net(torch.randn(2, 64, dtype=torch.float16)).shape == (2, 32)

        # Чанковый расчёт скоров внимания по сжатому KV-кэшу
        cache_chk = VCoreDynamicCache(group_size=32, bits=4, electric_lock=True)
        cache_chk.update(torch.randn(1, 2, 16, 64), torch.randn(1, 2, 16, 64), layer_idx=0)
        q_chk = torch.randn(1, 2, 2, 64)
        attn_scores = cache_chk.chunked_kv_attention_scores(q_chk, layer_idx=0, scale=0.125, chunk_tokens=8)
        assert attn_scores.shape == (1, 2, 2, 16)
        

    
    print(
        f"[OK] Все компоненты v6.0 (Lean 4 24-Module Core, Cross-Layer, Spherical E8, Integer-Only Q14/Q20, "
        f"Hardware Probe [{hw.simd_backend}], .vcore Bundle, VLM, ℓ₁-LoRA [{err_before:.1f} -> {err_after:.1f}]) работают!"
    )

    subprocess.run(["vcore-bench", "--hidden-size", "256", "--out-size", "256", "--steps", "10"], check=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print("\n================ [CI ERROR TRACEBACK] ================", flush=True)
        traceback.print_exc(file=os.sys.stdout)
        print(f"================ [FAILED: {type(err).__name__}: {err}] ================", flush=True)
        os.sys.exit(1)
