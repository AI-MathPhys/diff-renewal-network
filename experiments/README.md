# Paper Experiments (`experiments/`)

Every experiment script in this directory builds directly on the `diff_renewal` package (`src/diff_renewal/`) and reads/writes SHA-256-tracked JSON summaries under `results/archived/`.

## Quick Commands (run from repository root)

```bash
# List every group and script
python -m experiments.run_suite --list

# Fast (<3 s): verify all 58 SHA-256 archived JSONs + deterministic replays -> results/claim_ledger.json
python -m experiments.run_suite --group reproduce

# Full independent symbolic (SymPy) + float64 proof suite (Theorems 1–7, Propositions 1–5, Corollary 1)
python -m experiments.run_suite --group verify

# Reproduce all 14 manuscript figures (output/figures/) and 27 LaTeX tables (output/tables/*.tex)
python -m experiments.run_suite --group figures

# Run a single topic group or single script
python -m experiments.run_suite --group theory
python -m experiments.run_suite --script biology/run_influenza_mean_field.py
```

> **Note on output isolation:** `experiments/build_submission_figures.py` writes reproduced figures to `output/figures/` (leaving the publication PDFs in `figures/` untouched) and LaTeX tables to `output/tables/`. All synthetic benchmark scripts (including `neural_clocks/synthetic_benchmarks.py` and `compression/run_positive_sensitivity.py`) are 100% self-contained on `diff_renewal` with zero external repository dependencies.

## Directory Layout

| Folder / Script | Paper Scope |
| :--- | :--- |
| `reproduce_all.py` | SHA-256 audit of all 58 archived JSONs + Erlang-16 & stem-cell deterministic replays |
| `build_submission_figures.py` | Reproduce all 14 manuscript figures (`output/figures/Figure_1..4, FigS1..S10`) and 10 NMI/supplementary tables (`tab_a14..a19`, `tab_supp_*`) |
| `neural_clocks/synthetic_benchmarks.py` | Self-contained `diff_renewal` synthetic generator for the 10-seed PH and lognormal cyclic neural-clock benchmarks |
| `biology/run_ecoli_mechanism_validation.py` | *E. coli* & Sleep-EDF longitudinal PDF/survival/hazard validation, sparsity sweep, and LOTO transfer |
| `biology/run_ecoli_protocol_audit.py` | *E. coli* 5-fold strictly causal / snapshot-only observation-protocol audit vs. nonparametric `PAVA+PCHIP` |
| `biology/run_ecoli_info_matched_audit.py` | Information-matched 3-way sparse *E. coli* validation (`PAVA+PCHIP` vs. `Binary-DRN` vs. `Full-DRN`) & strict-snapshot curves |
| `biology/run_bio_uncertainty_and_proliferation.py` | Donor/multinomial/participant bootstrap 95% CIs & growth-aware birth–transition hematopoiesis DRN |
| `biology/run_influenza_uq_audit.py` | 1978 influenza exact 1D profile & quasi-profile likelihood CIs, widened-ceiling check (`K=20`), and 100-wave Gillespie bootstrap |
| `neural_clocks/run_neural_semi_markov_baselines.py` | Matched neural/Weibull/lognormal Volterra semi-Markov baselines (10 seeds) & Talbot scaling |
| `neural_clocks/run_volterra_convergence.py` | Discrete-age Volterra grid-resolution convergence (`Δt ∈ {0.125, 0.05, 0.025, 0.0125}`) & exact-hazard oracle checks |
| `neural_clocks/run_effective_age_smm.py` | Intervention-aware accumulated effective-age & entry-context neural semi-Markov Volterra controls (10 seeds, PH & LN) |
| `neural_clocks/run_nonlinear_contextual_clocks.py` | Multivariate nonlinear contextual timing-law discovery (2×2 DRN, spline, `Neural-SMM`, Latent ODE; 10 seeds, ME & LN) |
| `compression/run_possens_multiscale_benchmark.py` | Multiscale two-rate Hyper-Erlang compression (`D = 63 → 27`, 30 paired datasets, stiffness sweep) |
| `theory/run_ssm_adaptation_benchmark.py` | Trained 24-mode (48-real-state, 4-ch) S4D pruning & Regime-B adaptation (10 seeds + PEFT adapter) |
| `fetch_data.py` | License-aware, checksum-verified downloader for all public empirical datasets (see [`../DATA_LICENSES.md`](../DATA_LICENSES.md)) |
| `verify_theory.py` | Symbolic & numerical verification of Theorems 1–7, Propositions 1–5, and Corollary 1 |
| `build_paper_assets.py` | Deterministic generator for diagnostic figure panels (`PDF`/`PNG`/`SVG`) and Tables 1–4, A1–A13 (`.tex`) |
| `run_suite.py` | Unified CLI dispatcher across all experiment groups |
| `theory/` | Theorem 6 balanced-truncation near-cancellation, real-network BT failure, Prop. 5 Talbot scaling & Cor. 1 S4D pruning |
| `compression/` | 400-dataset cyclic `Pos-Sens 33` calibration & parameter-recovery suite |
| `scaling/` | Marked-race state compression, matrix-free `SparseDRN` up to `V = 1,024`, peak RSS & E2E `V = 64/256` |
| `neural_clocks/` | Conditional Neural Clocks vs. 3-start `Latent ODE`, `LTC`, `S4D`, `Neural-CME`, `Mamba`, and `THP` |
| `biology/` | Human hematopoiesis FACS (Bast et al., 2021), Sleep-EDF (75 subjects), *E. coli* mother-machine cycles, 1978 Influenza |
| `systems/` | IT Helpdesk (4,576 tickets), MOOC (`V = 98`), StackOverflow (`V = 22`), panel coarsening, warm-start controls & user bootstraps |
| `defi/` | 183,881-window multi-pool DeFi Conditional Neural Clock, multi-horizon transfer (`dt = 10..120m`) & `2L-Mamba + M4` hybrid |
| `audits/` | Cross-domain uniformity closure & integrity-fix ablations (`Plain-ME 33`, Sleep CTMC fresh-only, Influenza `Neural-CME`) |

For the full table mapping every main/supplementary figure panel and LaTeX table to its script and SHA-256 archive, see [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md).
