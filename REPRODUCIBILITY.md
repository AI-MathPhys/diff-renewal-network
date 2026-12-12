# Reproducibility Guide & Artifact-to-Paper Map

This document maps every theoretical claim (**Theorems 1–7, Propositions 1–5, Corollary 1**), publication figure, and LaTeX benchmark table (**27 `.tex` tables**) to its executable script under `experiments/` and its SHA-256-verified archive under `results/archived/`.

All 61 archived JSON checksums are recorded in [`results/manifest.json`](results/manifest.json) and verified automatically by:

```bash
python -m experiments.run_suite --group reproduce   # <3 s
```

> **Important distinction:** `run_suite --group reproduce` verifies the SHA-256 integrity of all 61 archived JSON files, replays core deterministic trajectories (exact 48-vs-33 Erlang-16 sensitivity separation and stem-cell differentiation), and regenerates `results/claim_ledger.json`. It does **not** re-run every empirical benchmark from raw observations; full re-execution from raw data requires fetching upstream datasets below and running the domain groups (`theory`, `compression`, `scaling`, `neural`, `biology`, `systems`, `defi`, `audits`). Exact pinned package versions used for verification are provided in [`requirements-lock.txt`](requirements-lock.txt).

To download and checksum-verify raw public datasets before re-running individual benchmarks (with explicit license review covering PhysioNet ODC-By 1.0, CC BY-NC-ND 4.0, 4TU Terms of Use, etc.), see [`DATA_LICENSES.md`](DATA_LICENSES.md) and run:

```bash
python -m experiments.fetch_data --list
python -m experiments.fetch_data --all-auto --accept-licenses
eval "$(python -m experiments.fetch_data --env)"
```

---

## 1. Theoretical Checks (`experiments/verify_theory.py`)

Run independent symbolic (`SymPy`) and finite-precision numerical (`JAX` / `SciPy`, float64) instance checks aligned with the finalized manuscript numbering (**Propositions 1–5, Theorems 1–7, Corollary 1**). Symbolic checks verify algebraic identities exactly; numerical checks verify consistency on tested problem instances rather than constituting formal computer-checked general proofs.

```bash
python -m experiments.run_suite --group verify
```

| Result | Statement | Verification Module / Script | Output Archive |
| :--- | :--- | :--- | :--- |
| **Prop. 1** | Exact mixed-Erlang marked-race compilation (`K^d → 1 + d(K−1)`) | `experiments/verify_theory.py` (`diff_renewal.race`) | `results/theory_verification.json` |
| **Prop. 2** | Exact multi-rate Hyper-Erlang marked-race compilation | `experiments/verify_theory.py` (`diff_renewal.race`) | `results/theory_verification.json` |
| **Prop. 3** | Exact Laplace–Schur reduction & sector-dependent `Talbot-DRN` convergence (including Erlang-cycle spectral identity) | `experiments/verify_theory.py`, `experiments/theory/run_talbot_and_ssm_pruning.py` | `results/theory_verification.json`, `r10_theory_talbot_and_ssm_pruning.json` |
| **Prop. 4** | Single-visit indistinguishability & lag-*l* cross-visit covariance | `experiments/verify_theory.py` (`diff_renewal.memory`) | `results/theory_verification.json` |
| **Prop. 5** | Nonlinear `MeanFieldDRN` simplex invariance & hydrodynamic convergence | `experiments/verify_theory.py` (`diff_renewal.mean_field`) | `results/theory_verification.json` |
| **Thms. 1–2** | Occupation dimension via balanced invisible fluxes & survival-zero GCD | `experiments/verify_theory.py` | `results/theory_verification.json` |
| **Thm. 3** | Multiplicity-sharp sensitivity dimension (33-vs-48 separation & heterogeneous cycles) | `experiments/verify_theory.py` | `results/theory_verification.json` |
| **Thm. 4** | Quantitative δ-near-cancellation & balanced-truncation *O*(δ) forward vs. Ω(1) sensitivity obstruction | `experiments/verify_theory.py`, `experiments/theory/run_bt_separation.py`, `experiments/theory/run_real_bt_failure.py` | `results/theory_verification.json`, `r7_theory_bt_separation.json`, `r8_real_bt_failure.json` |
| **Cor. 1** | Differentiable diagonal S4D SSM modal pruning obstruction & live Adam stalling | `experiments/verify_theory.py`, `experiments/theory/run_talbot_and_ssm_pruning.py` | `results/theory_verification.json`, `r10_theory_talbot_and_ssm_pruning.json` |
| **Thm. 5** | `Pos-Sens` global simplex invariance & Fisher-metric misspecification bias bound | `experiments/verify_theory.py` (`diff_renewal.reduction`) | `results/theory_verification.json` |
| **Thm. 6** | Aldous–Shepp Markov-positivity impossibility lower bound (*W*<sub>2</sub> & weighted survival) | `experiments/verify_theory.py` (`diff_renewal.reduction`) | `results/theory_verification.json` |
| **Thm. 7** | Constructive two-preparation exponential-snapshot Laplace inversion | `experiments/verify_theory.py` | `two_preparation_inverse.json` |

---

## 2. Publication Figures (`figures/`) & LaTeX Tables (`output/tables/`)

`figures/` contains the exact **14 final publication vector PDFs** included in the compiled manuscript (4 main figures + 10 supplementary figures, plus `Figure_1_DRN_vector.png` for the README). Running:

```bash
python -m experiments.run_suite --group figures
```

reproduces **all 27 LaTeX tables** byte-for-byte in `output/tables/` and regenerates **all 14 multi-panel scientific figures** in `output/figures/` directly from `diff_renewal` and the 61 SHA-256-verified archives in `results/archived/`. Note the distinction between **scientific plot regeneration** (`output/figures/*.pdf`, which programmatically reproduces every plotted curve, heatmap, scatter, confidence interval, and summary metric from the archived results and live `diff_renewal` computations) and **final publication artwork** (`figures/*.pdf`, which plots the exact same underlying data alongside custom vector schematics and typography prepared for journal submission).

| Manuscript Figure | File (`figures/...`) | Primary Source Archives (`results/archived/`) |
| :--- | :--- | :--- |
| **Figure 1** | `Figure_1_DRN_vector.pdf` | Analytical & live `diff_renewal` clock, age-conditioning, and intervention curves |
| **Figure 2** | `Figure_2_DRN_sensitivity_compression.pdf` | `r7_theory_bt_separation.json`, `r10_theory_talbot_and_ssm_pruning.json`, `sensitivity_evidence.json`, `positive_sensitivity_summary.json`, `nmi_possens_multiscale_compression.json`, `nmi_possens_multiscale_moment_audit.json`, `nmi_ssm_trained_adaptation.json` |
| **Figure 3** | `Figure_3_DRN_inference_transfer.pdf` | `stem_cells_pilot.json`, `trainable_ph_stem_cells.json`, `fisher_full_cohort_analysis.json`, `fisher_fitted_clocks_60datasets.json`, `neural_memory_summary.json`, `modern_neural_baselines.json`, `r7_mamba_thp_baselines.json`, `nmi_neural_semi_markov_baselines.json`, `nmi_effective_age_smm.json`, `nmi_nonlinear_contextual_clocks.json` |
| **Figure 4** | `Figure_4_DRN_real_world_mechanisms.pdf` | `nmi_ecoli_info_matched_audit.json`, `nmi_ecoli_protocol_audit.json`, `nmi_ecoli_mechanism_validation.json`, `nmi_bio_uncertainty_and_proliferation.json`, `nmi_influenza_uq_audit.json`, `real_visit_memory.json`, `r8_temporal_networks_upgraded.json`, `helpdesk_systems_summary.json`, `helpdesk_r5_complete.json` |
| **Supplementary Fig. S1** | `FigS1_computational_scalability.pdf` | `graph_scaling_summary.json`, `sparse_large_graph_scaling.json`, `sparse_e2e_and_memory.json`, `sparse_r5_converged.json`, `r10_theory_talbot_and_ssm_pruning.json` |
| **Supplementary Fig. S2** | `FigS2_clock_calibration_recovery.pdf` | `positive_sensitivity_summary.json`, `sensitivity_evidence.json`, `evidence.json` |
| **Supplementary Fig. S3** | `FigS3_sensitivity_gap_robustness.pdf` | `r7_theory_bt_separation.json`, `r8_real_bt_failure.json`, `nmi_possens_multiscale_compression.json` |
| **Supplementary Fig. S4** | `FigS4_ssm_adaptation.pdf` | `nmi_ssm_trained_adaptation.json`, `r10_theory_talbot_and_ssm_pruning.json` |
| **Supplementary Fig. S5** | `FigS10_nonlinear_contextual_clocks.pdf` | `nmi_nonlinear_contextual_clocks.json` |
| **Supplementary Fig. S6** | `FigS5_neural_clock_robustness.pdf` | `nmi_effective_age_smm.json`, `nmi_volterra_convergence.json`, `nmi_neural_semi_markov_baselines.json`, `neural_memory_pulse.json`, `renewal_transfer_summary.json` |
| **Supplementary Fig. S7** | `FigS6_bacterial_validation.pdf` | `nmi_ecoli_info_matched_audit.json`, `nmi_ecoli_protocol_audit.json`, `nmi_ecoli_mechanism_validation.json` |
| **Supplementary Fig. S8** | `FigS7_hematopoiesis.pdf` | `hematopoiesis_branching_summary.json`, `hematopoiesis_donor_extrap.json`, `nmi_bio_uncertainty_and_proliferation.json`, `nmi_hematopoiesis_leakfree_audit.json` |
| **Supplementary Fig. S9** | `FigS8_epidemic_identifiability.pdf` | `mean_field_epidemic_summary.json`, `nmi_influenza_uq_audit.json`, `nmi_influenza_nonretro_control.json`, `bio_influenza_r5_complete.json` |
| **Supplementary Fig. S10** | `FigS9_temporal_generalization.pdf` | `r8_temporal_networks_upgraded.json`, `r10_zeroshot_warmstart_and_bootstraps.json`, `r8_defi_upgraded.json`, `r10_defi_mamba_clock.json`, `helpdesk_r5_complete.json` |

---

## 3. Benchmark Scripts → Archived JSONs

| Group | Script (`experiments/...`) | Primary Output Archive (`results/archived/...`) |
| :--- | :--- | :--- |
| `theory` | `theory/run_bt_separation.py` | `r7_theory_bt_separation.json` |
| `theory` | `theory/run_real_bt_failure.py` | `r8_real_bt_failure.json` |
| `theory` | `theory/run_talbot_and_ssm_pruning.py` | `r10_theory_talbot_and_ssm_pruning.json` |
| `theory` | `theory/run_ssm_adaptation_benchmark.py` | `nmi_ssm_trained_adaptation.json` |
| `compression` | `compression/run_positive_sensitivity.py` | `positive_sensitivity_summary.json` |
| `compression` | `compression/run_possens_multiscale_benchmark.py` | `nmi_possens_multiscale_compression.json`, `nmi_possens_multiscale_moment_audit.json` |
| `scaling` | `scaling/run_graph_scaling.py` | `graph_scaling_summary.json` |
| `scaling` | `scaling/run_sparse_large_graph.py` | `sparse_large_graph_scaling.json` |
| `scaling` | `scaling/run_sparse_e2e_memory.py` | `sparse_e2e_and_memory.json` |
| `scaling` | `scaling/run_sparse_converged.py` | `sparse_r5_converged.json` |
| `neural` | `neural_clocks/run_modern_baselines.py` | `modern_neural_baselines.json` |
| `neural` | `neural_clocks/run_neural_cme.py` | `modern_neural_baselines.json` |
| `neural` | `neural_clocks/run_mamba_and_thp.py` | `r7_mamba_thp_baselines.json` |
| `neural` | `neural_clocks/run_neural_semi_markov_baselines.py` | `nmi_neural_semi_markov_baselines.json` |
| `neural` | `neural_clocks/run_volterra_convergence.py` | `nmi_volterra_convergence.json` |
| `neural` | `neural_clocks/run_effective_age_smm.py` | `nmi_effective_age_smm.json` |
| `neural` | `neural_clocks/run_nonlinear_contextual_clocks.py` | `nmi_nonlinear_contextual_clocks.json` |
| `biology` | `biology/run_ecoli_mechanism_validation.py` | `nmi_ecoli_mechanism_validation.json` |
| `biology` | `biology/run_ecoli_protocol_audit.py` | `nmi_ecoli_protocol_audit.json` |
| `biology` | `biology/run_ecoli_info_matched_audit.py` | `nmi_ecoli_info_matched_audit.json` |
| `biology` | `biology/run_bio_uncertainty_and_proliferation.py` | `nmi_bio_uncertainty_and_proliferation.json`, `nmi_hematopoiesis_leakfree_audit.json` |
| `biology` | `biology/run_influenza_uq_audit.py` | `nmi_influenza_uq_audit.json` |
| `biology` | `biology/run_hematopoiesis.py` | `hematopoiesis_branching_summary.json` |
| `biology` | `biology/run_hematopoiesis_donor_extrap.py` | `hematopoiesis_donor_extrap.json` |
| `biology` | `biology/run_sleep_continuous.py` | `real_continuous_benchmarks.json` |
| `biology` | `biology/run_sleep_edge_memory.py` | `edge_memory_sleep_summary.json` |
| `biology` | `biology/run_sleep_extended.py` | `sleep_extended_baselines.json` |
| `biology` | `biology/run_influenza_mean_field.py` | `mean_field_epidemic_summary.json` |
| `biology` | `biology/run_influenza_nonretro_control.py` | `nmi_influenza_nonretro_control.json` |
| `biology` | `biology/run_bio_influenza_suite.py` | `bio_influenza_r5_complete.json` |
| `systems` | `systems/run_helpdesk.py` | `helpdesk_systems_summary.json` |
| `systems` | `systems/run_helpdesk_extended.py` | `helpdesk_extended_baselines.json` |
| `systems` | `systems/run_helpdesk_suite.py` | `helpdesk_r5_complete.json` |
| `systems` | `systems/run_temporal_networks.py` | `r7_temporal_networks.json` |
| `systems` | `systems/run_temporal_networks_talbot.py` | `r8_temporal_networks_upgraded.json` |
| `systems` | `systems/run_warmstart_and_bootstraps.py` | `r10_zeroshot_warmstart_and_bootstraps.json` |
| `defi` | `defi/run_defi_neural_clock.py` | `r7_defi_neural_clock.json` |
| `defi` | `defi/run_defi_multihorizon.py` | `r8_defi_upgraded.json` |
| `defi` | `defi/run_defi_mamba_hybrid.py` | `r10_defi_mamba_clock.json` |
| `audits` | `audits/run_integrity_fixes.py` | `r6_integrity_fixes.json` |
| `audits` | `audits/run_uniformity_closure.py` | `r6_uniformity_closure.json` |

---

## 4. Automated Test & Audit Suite (`tests/`)

```bash
pytest -q
```

| Test Module | Coverage |
| :--- | :--- |
| `tests/test_high_level_api.py` | `RenewalNetwork`, `TalbotRenewalNetwork`, `calibrate_clock_compressor`, `sensitivity_separation_demo`, arbitrary-stage `moment_matched_logits`, `drn-info --check` CLI |
| `tests/test_forward_backward_audit.py` | Float64 forward/backward finite-difference gradient audits across core compilers, baselines, `EdgeMemoryHyperDRN`, and `2L-Mamba + M4` hybrid |
| `tests/test_laplace_solver.py` | `Talbot-DRN`, `Frailty-DRN`, `Coxian` Talbot, overflow-free aged phases, and `SDIRK2` parity |
| `tests/test_mean_field_and_sparse.py` | `MeanFieldDRN` simplex conservation & `SparseDRN` vs. dense generator gradient parity |
| `tests/test_phase_type_and_race.py` | Mixed- & Hyper-Erlang moments and marked-race compilation exactness |
| `tests/test_positive_reduction_and_baselines.py` | `Pos-Sens 33`, universal positive clock, and continuous-time neural baselines |
| `tests/test_reduction_and_theory.py` | Symmetry reduction, two-sided Laplace interpolation, and resolvent diagnostics |
| `tests/test_traits_and_design.py` | Custom-JVP shape matching, trait regressions, and convex A-optimal Fisher allocation |
| `tests/test_fetch_data.py` | Offline license-gate, registry completeness, 16-panel DeFi manifest, and CLI tests for `experiments/fetch_data.py` |
| `tests/test_paper_reproducibility.py` | End-to-end execution of `experiments/reproduce_all.py` (61 SHA-256 archives), exact 27-table regeneration parity, 14-figure inventory, and self-contained script audit |

---

## 5. LaTeX Tables (`output/tables/`) & Canonical Archive Notes

All 27 generated `.tex` tables (`tab1`–`tab4`, `tab_a1`–`tab_a19`, and `tab_supp_cfse_divisions.tex`, `tab_supp_financial_head_metrics.tex`, `tab_supp_multiscale_forward.tex`, `tab_supp_persistence.tex`) are snapshotted in `output/tables/` (23 are `\input{}` directly in the finalized manuscript, while the finalized multiscale-moment, leak-free hematopoiesis forecast, chronological-CV influenza, and cross-domain summary tables are typeset inline in `main.tex` from the 61 SHA-256-verified archives).

- **Multiscale compression canonical archive:** `results/archived/nmi_possens_multiscale_moment_audit.json` is the single canonical execution used throughout the finalized manuscript, Figure 2d–f, `output/tables/tab_a16_possens_multiscale_ssm.tex`, `output/tables/tab_supp_multiscale_forward.tex`, and `results/claim_ledger.json` (median fit times `1,307.5 ms` full vs. `174.8 ms` Hyper-Pos-Sens, `7.5×` speedup, `23–25%` network Jacobian reduction, `14.1%` coordinate error with `17/30` joint hits, `2.2%` total mean / `4.5%` total shape error, `0/30` negativity vs. `18/30` for balanced truncation). The earlier timing archive (`nmi_possens_multiscale_compression.json`) is retained only as an archival predecessor.
- **1978 Influenza canonical protocol:** `results/archived/nmi_influenza_nonretro_control.json` (strictly chronological internal validation: DRN `0.0168` vs. best neural `Neural-CME` `0.0440`, `2.6×` improvement) is the canonical headline in `README.md`, Figure S8a–b, and `results/claim_ledger.json`; the earlier retrospective best-L2 control (`0.0393`) is retained only as an explicitly labeled upper-bound reference.
- **Nonlinear contextual regularization grid:** `results/archived/nmi_nonlinear_contextual_clocks.json` records both the full 7-value pilot validation search grid (`reg_grid_pilot_7`: `1e-6..1e-1`) and the 5-value range spanning all validation-selected penalties (`reg_grid_val_selected`: `1e-6..1e-2`), noting that `neural_mean_shape_drn` under lognormal-mixture truth selects the lower endpoint `1e-6`.
- **Preprint & Zenodo archival DOIs:** Preprint available at [`arXiv:2612.16195`](https://arxiv.org/abs/2612.16195). Concept DOI `10.5281/zenodo.24872995` resolves to the latest Zenodo deposit; `10.5281/zenodo.25109272` is the versioned `v1.2.3` archive containing the synchronized codebase, processed data, canonical result archives, updated publication figures, and finalized 73-page manuscript PDF.
