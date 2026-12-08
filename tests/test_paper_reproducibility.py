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
    assert summary["verified_archive_files"] == 57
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
    r10 = summary["headline_claims"]["r10_prop5_cor1_warmstart_boot_and_hybrid"]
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
