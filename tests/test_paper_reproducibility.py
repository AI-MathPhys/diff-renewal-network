"""End-to-end reproducibility test checking SHA-256 archives and figure assets."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_reproduce_all_script():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "reproduce_all.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["status"] == "PASSED"
    assert summary["verified_archive_files"] == 61
    assert summary["erlang16_replay"]["nominal_max_error"] < 1e-12
    assert summary["stem_cell_replay"]["abs_drift"] < 1e-8
    assert summary["headline_claims"]["mooc_v98_real_sparse_drn"]["sparse_hyper_drn_0shot_aged_kl"] < 0.35
    r8 = summary["headline_claims"]["r8_laplace_talbot_frailty_and_defi_mh"]
    assert r8["mooc_talbot_0shot_aged_kl"] < 0.21
    assert r8["mooc_talbot_n12_expm_kl_diff"] < 1e-5
    assert r8["mooc_talbot_joint_aged_kl"] < r8["mooc_deep_2layer_mamba_joint_aged_kl"]
    assert r8["mooc_talbot_warm_grad_ms"] < 300.0
    assert r8["mooc_univ_hyper_pos_0shot_aged_kl"] < 0.28
    assert r8["stackoverflow_pure_frailty_0shot_aged_kl"] < 0.14
    assert r8["stackoverflow_pure_me_g1_0shot_aged_kl"] < 0.09
    assert r8["defi_m4_dt10_logloss"] < r8["defi_mlp_dt10_logloss"]
    assert r8["real_hemato_bt13_min_prob"] < 0.0
    assert r8["real_helpdesk_bt13_min_prob"] < 0.0
    assert (
        summary["headline_claims"]["defi_multipool_183k_neural_clock"]["regime_b_drift_neural_clock"]
        < summary["headline_claims"]["defi_multipool_183k_neural_clock"]["regime_b_drift_mlp_age"]
    )
    r10 = summary["headline_claims"]["r10_prop3_cor1_warmstart_boot_and_hybrid"]
    assert r10["talbot_stiff_1e5_nq24_fwd_err"] < 1e-9
    assert r10["talbot_v64_stiff_speedup_vs_tsit5"] > 20000.0
    assert r10["k4_shape_frozen_bt_rms"] > 0.09
    assert r10["s4d_pruning_ratio_1e-5"] > 60000.0
    assert r10["s4d_pruned_adam_final_mse"] > 0.02 and r10["s4d_unpruned_adam_final_mse"] < 1e-12
    assert r10["helpdesk_warmstart_best_neural_kl"] > 0.05
    assert r10["mooc_warmstart_best_neural_kl"] > 1.1
    assert r10["mooc_boot_2lmamba_minus_talbot_0shot_p"] == 0.0
    assert r10["so_boot_fresh_talbot_minus_frailty_p"] == 0.0
    assert r10["defi_mamba_m4_bsc2base_gt60_logloss"] < r10["defi_mamba_sig_bsc2base_gt60_logloss"]
    assert r10["defi_mamba_m4_base2bsc_gt60_logloss"] < r10["defi_mamba_sig_base2bsc_gt60_logloss"]
    ext = summary["headline_claims"]["extended_validation_and_baselines"]
    assert ext["ecoli_25c_frailty_ks"] < 0.05
    assert ext["ecoli_27c_frailty_ks"] < 0.06 and 25.0 < ext["ecoli_27c_frailty_shape"] < 30.0
    assert ext["ecoli_37c_frailty_ks"] < 0.07
    assert ext["neural_smm_volterra_ph_bal_kl"] > 0.003
    assert ext["talbot_vs_volterra_v128_speedup"] > 20.0
    assert ext["multiscale_possens_27_neg"] == 0 and ext["multiscale_bt_27_neg"] == 18
    assert ext["multiscale_plain_me_trunc_hits"] == 0
    assert ext["ssm_24mode_r12_omp_postB_mse"] < ext["ssm_24mode_r12_hankel_postB_mse"]
    assert 0.70 < ext["hema_growth_mpp_to_mlp"] < 0.85
    assert 11.5 < ext["influenza_k_i_point"] < 12.0
    aud = summary["headline_claims"]["protocol_and_uq_audit"]
    assert aud["ecoli_zero_cluster_overlap"] is True
    assert 27.0 < aud["ecoli_inst_obs_27c_shape"] < 29.5
    assert aud["ecoli_inst_obs_37c_ks"] < 0.05
    assert aud["ecoli_sparse_drn_ks_wins_of_9"] == 9
    assert aud["ecoli_sparse_drn_haz_wins_of_9"] == 9
    assert aud["volterra_dt00125_oracle_fresh_kl"] < 1e-5
    assert aud["volterra_dt00125_fit_bal_kl"] > 0.003
    assert aud["volterra_dt00125_pulse_pp"] > 3.0
    assert aud["volterra_ln_dt0025_bal_kl"] > 0.0055
    assert aud["influenza_all_mles_in_profile_ci"] is True
    assert aud["influenza_k_i_quasi_low"] > 4.0
    assert aud["influenza_gillespie_waves"] == 100
    ctl = summary["headline_claims"]["info_matched_and_effective_age_controls"]
    assert ctl["ecoli_bin_vs_np_ks_wins_of_9"] == 5
    assert ctl["ecoli_bin_vs_np_haz_wins_of_9"] == 6
    assert ctl["ecoli_bin_vs_np_nll_wins_of_9"] == 8
    assert ctl["ecoli_full_vs_bin_ks_wins_of_9"] == 8
    assert ctl["ecoli_full_vs_np_ks_wins_of_9"] == 9
    assert ctl["ecoli_strict_37c_pdf_l1"] < 0.11
    assert ctl["eff_age_oracle_entry_ctx_ph_dt0025_kl"] < 1e-4
    assert ctl["eff_age_smm_ph_dt005_bal_kl"] < 0.0018
    assert ctl["eff_age_smm_ph_dt005_pulse_pp"] < 1.4
    assert ctl["eff_age_smm_ln_dt005_bal_kl"] < 0.0040
    assert ctl["ecoli_sparse_runs_per_cell"] == 15
    assert ctl["ecoli_strict_fold_curves_count"] == 5
    assert ctl["eff_age_smm_ph_dt005_traj_seeds"] == 10
    assert ctl["fisher_fitted_clocks_n_datasets"] == 60
    nlc = summary["headline_claims"]["nonlinear_contextual_clocks"]
    assert nlc["oracle_jacobian_min_rank_of_9"] == 9
    assert nlc["me_neural_mix_occ_kl"] < 0.0010 and nlc["me_neural_mix_e_dist"] < 0.060
    assert nlc["me_neural_mix_duv_logm_signs"] == 10 and nlc["me_spline_duv_logm_signs"] == 0
    assert nlc["me_wins_vs_smm_edist_of_10"] == 10
    assert nlc["ln_neural_mix_occ_kl"] < 0.0013 and nlc["ln_neural_mix_e_dist"] < 0.070
    assert nlc["ln_neural_mix_duv_logm_signs"] == 10 and nlc["ln_wins_vs_smm_edist_of_10"] == 10
    ma = summary["headline_claims"]["methodological_audit_reruns"]
    assert ma["hema_leakfree_comp_hsc_d7_kl"] < ma["hema_leakfree_comp_day1_d7_kl"] < ma["hema_leakfree_growth_d15_5start_d7_kl"]
    assert abs(ma["hema_leakfree_growth_d15_5start_d7_kl"] - ma["hema_leakfree_growth_cold_5start_d7_kl"]) < 0.001
    assert ma["multiscale_aldous_shepp_satisfied"] is True and ma["multiscale_full_k_eff_max"] <= 8.0
    assert ma["multiscale_plain_trunc_mom_ok15"] == 0 and ma["multiscale_possens_total_shape_pct"] < 5.0
    assert ma["influenza_drn_d9to14_kl"] < ma["influenza_best_neural_causal_d9to14_kl"]
    assert ma["influenza_drn_d9to14_kl"] < ma["influenza_best_neural_fixed_d9to14_kl"]
    flu_hl = summary["headline_claims"]["mean_field_influenza_day9to14_kl"]
    assert flu_hl["mean_field_drn"] == 0.0168
    assert flu_hl["best_neural_causal_cv"] == 0.0440
    assert flu_hl["drn_improvement_vs_best_neural_causal"] >= 2.6
    # Verify manifest n_files matches actual archive count and build_submission_figures has no proxy scaling
    manifest = json.loads((ROOT / "results" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_files"] == len(manifest["files"]) == 61
    fig_src = (ROOT / "experiments" / "build_submission_figures.py").read_text(encoding="utf-8")
    assert "* 0.72" not in fig_src, "Proxy sensitivity curve detected in figure builder!"


def test_submission_figures_and_tables_inventory(tmp_path):
    """Verify exact 14 manuscript PDFs, exact 27 LaTeX tables, and byte-for-byte table regeneration."""
    expected_figs = {
        "Figure_1_DRN_vector.pdf",
        "Figure_2_DRN_sensitivity_compression.pdf",
        "Figure_3_DRN_inference_transfer.pdf",
        "Figure_4_DRN_real_world_mechanisms.pdf",
        "FigS1_computational_scalability.pdf",
        "FigS2_clock_calibration_recovery.pdf",
        "FigS3_sensitivity_gap_robustness.pdf",
        "FigS4_ssm_adaptation.pdf",
        "FigS5_neural_clock_robustness.pdf",
        "FigS6_bacterial_validation.pdf",
        "FigS7_hematopoiesis.pdf",
        "FigS8_epidemic_identifiability.pdf",
        "FigS9_temporal_generalization.pdf",
        "FigS10_nonlinear_contextual_clocks.pdf",
    }
    actual_pdfs = {p.name for p in (ROOT / "figures").glob("*.pdf")}
    assert actual_pdfs == expected_figs
    assert (ROOT / "figures" / "Figure_1_DRN_vector.png").is_file()

    # Regenerate all 10 NMI/supplementary tables into tmp_path and verify byte-for-byte match
    tab_out = tmp_path / "tables"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "experiments" / "build_submission_figures.py"),
            "--tables-only",
            "--tab-dir",
            str(tab_out),
        ],
        check=True,
    )
    ref_tabs = sorted((ROOT / "output" / "tables").glob("*.tex"))
    assert len(ref_tabs) == 27
    gen_tabs = sorted(tab_out.glob("*.tex"))
    assert len(gen_tabs) == 10
    for gen_p in gen_tabs:
        ref_p = ROOT / "output" / "tables" / gen_p.name
        assert ref_p.is_file()
        assert gen_p.read_text(encoding="utf-8") == ref_p.read_text(encoding="utf-8"), f"Mismatch in {gen_p.name}"

    # Verify multiscale tables use the canonical moment-audit archive (not the superseded timing run)
    t16 = (ROOT / "output" / "tables" / "tab_a16_possens_multiscale_ssm.tex").read_text(encoding="utf-8")
    assert "1307.5" in t16 and "174.8" in t16 and "14.1" in t16 and "17/30" in t16
    assert "1494.9" not in t16 and "200.3" not in t16
    t_fwd = (ROOT / "output" / "tables" / "tab_supp_multiscale_forward.tex").read_text(encoding="utf-8")
    assert "Slow/fast mean ratio" in t_fwd and "0.0218" in t_fwd and "0.0273" not in t_fwd

    # Verify committed publication Figures 2 and 4 match canonical archive & terminology
    try:
        import pymupdf

        f2_txt = pymupdf.open(ROOT / "figures" / "Figure_2_DRN_sensitivity_compression.pdf")[0].get_text()
        assert "23–25% lower" in f2_txt and ("7.48×" in f2_txt or "7.5×" in f2_txt)
        assert "7.46" not in f2_txt and "≈2× lower" not in f2_txt
        f4_txt = pymupdf.open(ROOT / "figures" / "Figure_4_DRN_real_world_mechanisms.pdf")[0].get_text()
        assert "Convalescent" in f4_txt and "Confined" not in f4_txt
    except ImportError:
        pass

    # Live smoke-test of figure regeneration (Figure 2 with exact 48-vs-33 Fréchet sensitivities)
    from experiments.build_submission_figures import build_fig2_sensitivity

    fig_out = tmp_path / "figures"
    build_fig2_sensitivity(fig_out)
    gen_fig2 = fig_out / "Figure_2_DRN_sensitivity_compression.pdf"
    assert gen_fig2.is_file() and gen_fig2.stat().st_size > 20_000


def test_experiments_self_contained_no_external_repo():
    """Ensure zero source, test, or experiment scripts rely on external repository paths."""
    forbidden = ("NM_ROOT", "DRN_DATA_ROOT", "non-markovian-diffrax")
    for folder in ("src", "experiments", "tests"):
        for p in (ROOT / folder).rglob("*.py"):
            if p.name == "test_paper_reproducibility.py":
                continue
            txt = p.read_text(encoding="utf-8")
            for tok in forbidden:
                assert tok not in txt, f"External dependency token {tok!r} found in {p.relative_to(ROOT)}"
