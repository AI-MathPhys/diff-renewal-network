# Reproducibility Guide & Artifact-to-Paper Map

This document maps every theoretical claim (**Theorems 1–7, Propositions 1–5, Corollary 1**), main & supplementary publication figure (**Figures 1–4, Supplementary Figures S1–S14**), and LaTeX benchmark table (**22 `.tex` tables: Tables 1–4, A1–A18**) to its executable script under `experiments/` and its SHA-256-verified archive under `results/archived/`.

All 54 archived JSON checksums are recorded in [`results/manifest.json`](results/manifest.json) and verified automatically by:

```bash
python -m experiments.run_suite --group reproduce   # <3 s
```

To download and checksum-verify raw public datasets before re-running individual benchmarks (with explicit license review covering PhysioNet ODC-By 1.0, CC BY-NC-ND 4.0, 4TU Terms of Use, etc.), see [`DATA_LICENSES.md`](DATA_LICENSES.md) and run:

```bash
python -m experiments.fetch_data --list
python -m experiments.fetch_data --all-auto --accept-licenses
eval "$(python -m experiments.fetch_data --env)"
```

---

## 1. Theoretical Verification (`experiments/verify_theory.py`)

Run independent symbolic (`SymPy`) and float64 numerical (`JAX` / `SciPy`) verification:

```bash
python -m experiments.run_suite --group verify
```

| Result | Statement | Verification Module / Script | Output Archive |
| :--- | :--- | :--- | :--- |
| **Prop. 1** | Exact mixed-Erlang marked-race compilation (`K^d → 1 + d(K−1)`) | `experiments/verify_theory.py` (`diff_renewal.race`) | `results/theory_verification.json` |
| **Prop. 2** | Exact multi-rate Hyper-Erlang marked-race compilation | `experiments/verify_theory.py` (`diff_renewal.race`) | `results/theory_verification.json` |
| **Prop. 3** | Single-visit indistinguishability & lag-*l* cross-visit covariance | `experiments/verify_theory.py` (`diff_renewal.memory`) | `results/theory_verification.json` |
| **Prop. 4** | Nonlinear `MeanFieldDRN` simplex invariance & mass conservation | `experiments/verify_theory.py` (`diff_renewal.mean_field`) | `results/theory_verification.json` |
| **Prop. 5** | `Talbot-DRN` stiffness-independent convergence & sector half-angle | `experiments/theory/run_talbot_and_ssm_pruning.py` | `r10_theory_talbot_and_ssm_pruning.json` |
| **Thms. 1–2** | Occupation dimension via balanced invisible fluxes & survival-zero GCD | `experiments/verify_theory.py` | `results/theory_verification.json` |
| **Thm. 3** | Multiplicity-sharp sensitivity dimension (33-vs-48 separation & heterogeneous cycles) | `experiments/verify_theory.py` | `results/theory_verification.json` |
| **Thms. 4–5** | `Pos-Sens` Fisher bias bound & Aldous–Shepp Markov-positivity *W*<sub>2</sub> lower bound | `experiments/verify_theory.py` (`diff_renewal.reduction`) | `results/theory_verification.json` |
| **Thm. 6** | Near-cancellation balanced-truncation *O*(δ) forward vs. Ω(1) sensitivity obstruction | `experiments/theory/run_bt_separation.py`, `experiments/theory/run_real_bt_failure.py` | `r7_theory_bt_separation.json`, `r8_real_bt_failure.json` |
| **Cor. 1** | Differentiable diagonal S4D SSM modal pruning obstruction & live Adam stalling | `experiments/theory/run_talbot_and_ssm_pruning.py` | `r10_theory_talbot_and_ssm_pruning.json` |
| **Thm. 7** | Constructive two-preparation exponential-snapshot Laplace inversion | `experiments/verify_theory.py` | `two_preparation_inverse.json` |

---

## 2. Publication Figures (`figures/`) & LaTeX Tables (`experiments/build_paper_assets.py`)

`figures/` contains the 4 main manuscript figures (`Fig1_nmi_architecture.{pdf,png}`, `Fig2_nmi_obstruction_compression.{pdf,png}`, `Fig3_nmi_inference_transfer.{pdf,png}`, `Fig4_nmi_real_world_mechanisms.{pdf,png}`) and 14 supplementary vector figures (`FigS1`–`FigS14`), alongside earlier figure snapshots. To rebuild all 22 LaTeX tables (`output/tables/`) and figures:

```bash
python -m experiments.run_suite --group figures
```

| Main Figure | File (`figures/...`) | Primary Source Archives (`results/archived/`) |
| :--- | :--- | :--- |
| **Figure 1** | `Fig1_nmi_architecture.{pdf,png}` | Exact analytical renewal-clock & pipeline schematic (`build_nmi_figures.py`) |
| **Figure 2** | `Fig2_nmi_obstruction_compression.{pdf,png}` | `r7_theory_bt_separation.json`, `r10_theory_talbot_and_ssm_pruning.json`, `sensitivity_evidence.json`, `positive_sensitivity_summary.json`, `nmi_possens_multiscale_compression.json`, `nmi_ssm_trained_adaptation.json` |
| **Figure 3** | `Fig3_nmi_inference_transfer.{pdf,png}` | `evidence.json`, `fisher_full_cohort_analysis.json`, `neural_memory_summary.json`, `modern_neural_baselines.json`, `r7_mamba_thp_baselines.json`, `nmi_neural_semi_markov_baselines.json` |
| **Figure 4** | `Fig4_nmi_real_world_mechanisms.{pdf,png}` | `nmi_ecoli_mechanism_validation.json`, `nmi_ecoli_protocol_audit.json`, `nmi_bio_uncertainty_and_proliferation.json`, `nmi_influenza_uq_audit.json`, `real_visit_memory.json`, `r8_temporal_networks_upgraded.json`, `r10_zeroshot_warmstart_and_bootstraps.json`, `helpdesk_systems_summary.json` |

Supplementary vector PDFs in `figures/`: `FigS1_clock_calibration.pdf`, `FigS2_exact_race_compilation.pdf`, `FigS3_compression_controls.pdf`, `FigS4_near_cancellation_robustness.pdf`, `FigS5_scalability_and_stiffness.pdf`, `FigS6_fisher_experimental_design.pdf`, `FigS7_neural_clock_ablations.pdf`, `FigS8_biological_dynamics.pdf`, `FigS9_temporal_transfer_controls.pdf`, `FigS10_financial_transfer.pdf`, `FigS11_ecoli_mechanistic_validation.pdf`, `FigS12_possens_multiscale_and_ssm.pdf`, `FigS13_neural_semimarkov_and_bio_uq.pdf`, and `FigS14_protocol_convergence_and_flu_uq.pdf`.

---

## 3. Benchmark Scripts → Archived JSONs

| Group | Script (`experiments/...`) | Primary Output Archive (`results/archived/...`) |
| :--- | :--- | :--- |
| `theory` | `theory/run_bt_separation.py` | `r7_theory_bt_separation.json` |
| `theory` | `theory/run_real_bt_failure.py` | `r8_real_bt_failure.json` |
| `theory` | `theory/run_talbot_and_ssm_pruning.py` | `r10_theory_talbot_and_ssm_pruning.json` |
| `theory` | `theory/run_ssm_adaptation_benchmark.py` | `nmi_ssm_trained_adaptation.json` |
| `compression` | `compression/run_positive_sensitivity.py` | `positive_sensitivity_summary.json` |
| `compression` | `compression/run_possens_multiscale_benchmark.py` | `nmi_possens_multiscale_compression.json` |
| `scaling` | `scaling/run_graph_scaling.py` | `graph_scaling_summary.json` |
| `scaling` | `scaling/run_sparse_large_graph.py` | `sparse_large_graph_scaling.json` |
| `scaling` | `scaling/run_sparse_e2e_memory.py` | `sparse_e2e_and_memory.json` |
| `scaling` | `scaling/run_sparse_converged.py` | `sparse_r5_converged.json` |
| `neural` | `neural_clocks/run_modern_baselines.py` | `modern_neural_baselines.json` |
| `neural` | `neural_clocks/run_neural_cme.py` | `modern_neural_baselines.json` |
| `neural` | `neural_clocks/run_mamba_and_thp.py` | `r7_mamba_thp_baselines.json` |
| `neural` | `neural_clocks/run_neural_semi_markov_baselines.py` | `nmi_neural_semi_markov_baselines.json` |
| `neural` | `neural_clocks/run_volterra_convergence.py` | `nmi_volterra_convergence.json` |
| `biology` | `biology/run_ecoli_mechanism_validation.py` | `nmi_ecoli_mechanism_validation.json` |
| `biology` | `biology/run_ecoli_protocol_audit.py` | `nmi_ecoli_protocol_audit.json` |
| `biology` | `biology/run_bio_uncertainty_and_proliferation.py` | `nmi_bio_uncertainty_and_proliferation.json` |
| `biology` | `biology/run_influenza_uq_audit.py` | `nmi_influenza_uq_audit.json` |
| `biology` | `biology/run_hematopoiesis.py` | `hematopoiesis_branching_summary.json` |
| `biology` | `biology/run_hematopoiesis_donor_extrap.py` | `hematopoiesis_donor_extrap.json` |
| `biology` | `biology/run_sleep_continuous.py` | `real_continuous_benchmarks.json` |
| `biology` | `biology/run_sleep_edge_memory.py` | `edge_memory_sleep_summary.json` |
| `biology` | `biology/run_sleep_extended.py` | `sleep_extended_baselines.json` |
| `biology` | `biology/run_influenza_mean_field.py` | `mean_field_epidemic_summary.json` |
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
| `tests/test_paper_reproducibility.py` | End-to-end execution of `experiments/reproduce_all.py` verifying all 54 SHA-256 archives & headline bounds |

---

## 5. LaTeX Tables (`output/tables/`)

All 22 `.tex` tables generated by `experiments/build_paper_assets.py` (17 base tables) and `experiments/build_nmi_figures.py` (`tab_a14_ecoli_mechanism.tex`–`tab_a18_protocol_audit_and_convergence.tex`) are snapshotted in `output/tables/`:
`tab1_compression_summary.tex`, `tab2_fisher_and_traits.tex`, `tab3_neural_and_transfer.tex`, `tab4_real_world_summary.tex`, and `tab_a1_proof_audit.tex` through `tab_a18_protocol_audit_and_convergence.tex`.
