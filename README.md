# Differentiable Renewal Networks
[![arXiv](https://img.shields.io/badge/arXiv-2612.16195-b31b1b.svg)](https://arxiv.org/abs/2612.16195)
[![PyPI](https://img.shields.io/pypi/v/diff-renewal-network.svg)](https://pypi.org/project/diff-renewal-network/)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25109272.svg)](https://doi.org/10.5281/zenodo.25109272)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/pyproject.toml)
[![JAX + Diffrax](https://img.shields.io/badge/backend-JAX%20%2F%20Diffrax-orange.svg)](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/pyproject.toml)
[![Lean 4](https://img.shields.io/badge/Lean%204-4.30.0%20%7C%200%20sorry-6f42c1.svg)](https://github.com/AI-MathPhys/diff-renewal-network/tree/main/lean)
[![Manuscript](https://img.shields.io/badge/Manuscript-PDF-red.svg)](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/manuscript/Diff_Renewal_Network_manuscript.pdf)

Many biological, physical, and socio-technical systems are fundamentally **non-Markovian**: how long a cell, patient, or agent has already spent in a state governs both *when* and *where* it transitions next. Standard continuous-time Markov chains (CTMCs) assume memoryless exponential dwell times and erase these timing mechanisms, while black-box neural ODEs and sequence models struggle to recover interpretable waiting-time laws or generalize zero-shot to unseen elapsed ages and mid-visit interventions—especially when observations consist only of aggregate **population snapshots** without single-particle tracking. Moreover, compressing latent dynamical representations purely to match observable trajectories can silently destroy the parameter sensitivities needed for learning (*the sensitivity–compression gap*).

**Differentiable Renewal Networks (`diff-renewal-network`)** is a **JAX** and **Diffrax** library for modeling, differentiating, compressing, and inferring interpretable non-Markovian renewal and semi-Markov dynamics from population snapshots. By learning distribution-valued neural renewal clocks *g*<sub>ψ</sub>: (*i*, *c*) ↦ *f*<sub>ψ</sub>(τ | *i*, *c*) embedded in a strictly mass-conserving, end-to-end differentiable master equation, DRNs recover underlying waiting-time distributions (densities, survival curves, and hazards) and their nonlinear contextual interactions, enable exact analytical age conditioning and mid-visit interventions without retraining, scale to large stiff networks via exact marked-race compilation and Laplace–Talbot solvers, and provide sensitivity-preserving positive model compression and Fisher-guided experimental design.

<p align="center">
  <img src="https://raw.githubusercontent.com/AI-MathPhys/diff-renewal-network/main/figures/Figure_1_DRN_vector.png" width="94%" alt="Figure 1: Differentiable renewal networks learn interpretable non-Markovian dynamics"/>
</p>

*Figure 1 — Differentiable renewal networks represent history-dependent transition timing (**a**) via a shared neural renewal clock g<sub>ψ</sub>: (i, c) ↦ f<sub>ψ</sub>(τ | i, c) learning nonlinear contextual effects on timescale and shape (**b**), embedded in a probability-conserving master equation fitted end-to-end from population snapshots (**c**). Learned clocks recover interpretable waiting-time laws, analytical age conditioning, and mid-visit interventions (**d**) across scientific domains (**e**). All 4 main figures (`Figure_1_DRN_vector.pdf`–`Figure_4_DRN_real_world_mechanisms.pdf`) and 10 supplementary figures (`FigS1`–`FigS10`) are available in [`figures/`](https://github.com/AI-MathPhys/diff-renewal-network/tree/main/figures).*

> **Accompanying Paper &amp; Reproducibility Package**  
> **Differentiable renewal networks for learning interpretable non-Markovian dynamics** — Aurélien Pélissier  
> [arXiv:2612.16195](https://arxiv.org/abs/2612.16195) · [Zenodo Archive (`10.5281/zenodo.25109272`)](https://doi.org/10.5281/zenodo.25109272) · [Lean 4 Formal Proofs (`lean/`)](https://github.com/AI-MathPhys/diff-renewal-network/tree/main/lean) · [Dataset Licenses](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/DATA_LICENSES.md)  

---

## What `diff_renewal` Provides

**Differentiable Renewal Networks (DRNs)** represent non-exponential state residence times using phase-type (mixed-Erlang, Hyper-Erlang, and Coxian) stage expansions, turning semi-Markov network dynamics into end-to-end differentiable, strictly mass-conserving forward operators compatible with `jax.grad`, `jax.jacrev`, and `jax.jit`:

- **Exact marked-race compilation (`race.py`):** Compiles *d* independent competing *K*-stage mixed-Erlang clocks without Cartesian blow-up (*K*<sup><i>d</i></sup> → 1 + *d*(*K* − 1), up to **1,074×** local state reduction) while preserving exact waiting-time laws and gradients, plus multi-rate Hyper-Erlang extensions for bursty dynamics.
- **Scalable &amp; stiffness-robust solvers (`sparse_network.py`, `laplace_solver.py`, `mean_field.py`):**
  - Matrix-free `SparseDRN` scaling exact reverse-mode Diffrax gradients to *V* = 1,024 states (4,096 learnable parameters, `~0.45 s/grad` CPU, `<1 MB` operator storage).
  - `Talbot-DRN` and `Frailty-DRN` inverting the observable-space Laplace resolvent along a Weideman–Trefethen contour—avoiding explicit resolution of fast latent stages and exhibiting stiffness-robust numerical performance in the tested networks, subject to spectral geometry, contour selection, and numerical conditioning (`38.4 ms/grad` median benchmark on *V* = 98 MOOC vs. `789.5 ms` dense `expm`).
  - Nonlinear occupancy-dependent `MeanFieldDRN` and incoming-edge lifted `EdgeMemoryHyperDRN` (`semi_markov.py`).
- **Sensitivity-aware positive compression (`reduction.py`):** Minimal predictive realizations (including balanced truncation near pole–zero cancellation and modal pruning in diagonal S4D blocks) can preserve forward trajectories (`O(δ)`) while distorting gradients (`Ω(1)`), and signed reductions can yield negative early-time probabilities. **Pos-Sens** and **Hyper-Pos-Sens** calibrate compact, strictly Metzler positive Coxian clocks against forward laws and parameter derivatives—either at the network level on the three-state cycle (`Cyclic Pos-Sens 33`) or locally and topology-independently on isolated survival curves (`Universal Pos-Sens` and `Hyper-Pos-Sens`)—preserving zero negativity violations (`0/400` cyclic; `0/30` multiscale) and recovering multiscale waiting-time moments (`2.2%` mean, `4.5%` shape).
- **Conditional neural clocks &amp; age conditioning (`neural_clock.py`, `traits.py`):** Learn distribution-valued maps *g*<sub>ψ</sub>: (*i*, *c*) ↦ *f*<sub>ψ</sub>(τ | *i*, *c*) capturing nonlinear multivariate contextual interactions from snapshots alone (`35%` / `29%` lower normalized *W*<sub>1</sub> waiting-time error than a parameter-matched neural semi-Markov model on withheld contexts across mixed-Erlang and out-of-family lognormal-mixture truth; `10/10` seeds recovering all off-grid interaction signs), with exact analytical survivor conditioning `Pr(τ > a + t | τ > a) = S(a + t) / S(a)` for zero-shot aged-cohort forecasts and mid-visit interventions.
- **Snapshot inference &amp; Fisher experimental design (`api.py`, `design.py`, `observations.py`):** L-BFGS-B multinomial maximum-likelihood fitting from aggregate population counts and convex scenario-robust A-optimal Fisher observation allocation across preparations and sampling times.

---

## Installation

Requires **Python 3.10+**. Core dependencies are `jax>=0.4.38`, `diffrax>=0.7.0`, `numpy>=1.26`, and `scipy>=1.12`. The installed wheel contains **only** `src/diff_renewal/` (~66 KB; experiment scripts, result archives, figures, and manuscript PDF remain outside the wheel).

```bash
# Install the library from PyPI
pip install diff-renewal-network

# Or install the latest commit from GitHub
pip install "git+https://github.com/AI-MathPhys/diff-renewal-network.git"
```

Optional extras:

```bash
pip install "diff-renewal-network[theory]"       # SymPy for symbolic proof verification
pip install "diff-renewal-network[experiments]"  # matplotlib, pandas, requests, PyMuPDF
pip install "diff-renewal-network[dev]"          # pytest, build, twine
pip install "diff-renewal-network[all]"          # all optional dependencies
```

### Local Clone for Development &amp; Paper Reproduction

```bash
git clone https://github.com/AI-MathPhys/diff-renewal-network.git
cd diff-renewal-network
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[all]"

# Optional: pin the exact verified experimental environment used for paper reproduction
python -m pip install -r requirements-lock.txt

# Check installed versions and run the fast (<2 s) numerical self-test
drn-info --check
```

> **Precision tip:** Enable 64-bit JAX floats (`jax.config.update("jax_enable_x64", True)`) for high-accuracy ODE solves, Laplace–Talbot contour inversions, and sensitivity calculations.

---

## Quickstart

### 1. Build, Simulate, Differentiate, Fit &amp; Design Experiments (`RenewalNetwork`)

```python
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from diff_renewal import RenewalNetwork

# 4-node branching diamond: 0 -> {1, 2} -> 3 (sink)
net = RenewalNetwork(
    n_nodes=4,
    edges=[(0, 1), (0, 2), (1, 3), (2, 3)],
    stages=12,
    node_names=("Stem", "LineageA", "LineageB", "Mature"),
)
print(f"States: {net.tensor_state_size} (tensor) -> {net.compact_state_size} (marked race, {net.compression_ratio:.2f}x smaller)")

# Forward prediction across two initial preparations
true_means = np.array([1.8, 2.4, 1.5, 2.1])
true_shapes = np.array([4.5, 6.0, 4.0, 5.5])
preps = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.5, 0.0]])
ts = np.linspace(0.5, 5.0, 10)

probs = np.asarray(net.predict(true_means, true_shapes, preps, ts))
probs_0, jac = net.jacobian(true_means, true_shapes, preps[0], ts)  # exact (T, V, 2E) Jacobian

# Fit (means, shapes) from noisy multinomial snapshot counts via L-BFGS-B
rng = np.random.default_rng(42)
counts = np.stack([[rng.multinomial(2000, p / p.sum()) for p in row] for row in probs])
fit = net.fit(preps, ts, counts, maxiter=120)
print("Recovered means :", np.round(fit.means, 3))
print("Recovered shapes:", np.round(fit.shapes, 3))

# Scenario-robust A-optimal Fisher allocation targeting clock shapes
design = net.optimal_design(fit.means, fit.shapes, preps, ts, budget=4000, interest="shapes")
print(f"A-optimal trace: {design['initial_criterion']:.4f} -> {design['criterion']:.4f}")
```

### 2. Prediction-vs-Learning Separation &amp; Positive Compression

```python
from diff_renewal import calibrate_clock_compressor, sensitivity_separation_demo

rep = sensitivity_separation_demo(n_nodes=3, stages=16, mean=2.0)
print(f"{rep.full_states} -> {rep.reduced_states} states ({rep.canceled_modes} canceled poles)")
print(f"Max occupation error       : {rep.max_occupation_error:.2e}")       # 1.43e-14
print(f"Max rate sensitivity defect: {rep.max_rate_sensitivity_defect:.4f}") # 0.2620

comp = calibrate_clock_compressor(stages_red=8, stages_full=16, k_min=1.4, k_max=7.8)
stage_rates, entry = comp.clock(mean=2.0, shape=6.0)  # strictly positive Metzler Coxian chain
```

### 3. Stiffness-Robust Fresh &amp; Zero-Shot Aged Rollout (`TalbotRenewalNetwork`)

```python
import jax.numpy as jnp
from diff_renewal import TalbotRenewalNetwork

routing = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
])
solver = TalbotRenewalNetwork(routing, n_talbot=16)

# Simultaneous fresh (age = 0) and aged (age = 2.0) forecasts at 10,000x stiffness
p_fresh, p_aged = solver.predict(
    fast_rates=jnp.array([1000.0, 1200.0, 900.0]),
    slow_rates=jnp.array([0.12, 0.10, 0.15]),
    fast_weights=jnp.array([0.35, 0.25, 0.40]),
    slow_entry=jnp.tile(jnp.array([0.7, 0.2, 0.1, 0.0]), (3, 1)),
    horizons=[0.5, 2.0, 5.0],
    age=2.0,
    return_both_fresh_and_aged=True,
)
```

Runnable scripts in [`examples/`](https://github.com/AI-MathPhys/diff-renewal-network/tree/main/examples):
- [`quickstart_drn.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/examples/quickstart_drn.py) — End-to-end simulation, Jacobian, L-BFGS-B fitting, and A-optimal Fisher design.
- [`sensitivity_separation_demo.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/examples/sensitivity_separation_demo.py) — Exact 48-vs-33 Erlang-16 separation + universal `Pos-Sens` calibration.
- [`talbot_stiff_network_demo.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/examples/talbot_stiff_network_demo.py) — Stiff (10,000×) Hyper-Erlang network with fresh &amp; aged forecasts and autodiff.
- [`minimal_renewal_network.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/examples/minimal_renewal_network.py) — Low-level comparison of `solve_renewal_network` vs. `solve_compact_renewal_network`.

---

## Library Modules (`src/diff_renewal/`)

| Module | Scope | Key Public Exports |
| :--- | :--- | :--- |
| [`api.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/api.py) | High-level ergonomic API | `RenewalNetwork`, `TalbotRenewalNetwork`, `FitResult`, `ClockCompressor`, `SensitivitySeparationReport`, `calibrate_clock_compressor`, `sensitivity_separation_demo` |
| [`phase_type.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/phase_type.py) | Mixed-Erlang &amp; Coxian clocks | `erlang_generator`, `coxian_generator`, `smooth_erlang_logits`, `mixed_erlang_components`, `mixed_erlang_moments`, `phase_type_dynamics` |
| [`renewal.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/renewal.py) | Sequential chain solver | `solve_erlang_chain` |
| [`race.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/race.py) | Exact marked-race compilation | `mixed_erlang_race`, `hyper_erlang_race`, `compact_network_state_size`, `hyper_race_state_size`, `solve_compact_renewal_network` |
| [`network.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/network.py) | Reference *K*<sup><i>d</i></sup> tensor solver | `network_layout`, `network_state_size`, `solve_renewal_network` |
| [`sparse_network.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/sparse_network.py) | Matrix-free *O*(*V* + *KE*) `SparseDRN` | `compile_sparse_regular_network`, `apply_sparse_generator`, `solve_sparse_renewal_network` |
| [`laplace_solver.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/laplace_solver.py) | `Talbot-DRN` &amp; `Frailty-DRN` | `weideman_talbot_contour`, `hyper_erlang_aged_phases_and_log_surv`, `solve_renewal_talbot`, `solve_frailty_renewal_talbot`, `solve_coxian_hyper_talbot`, `laplace_schur_implicit_solve` |
| [`mean_field.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/mean_field.py) | Nonlinear `MeanFieldDRN` | `solve_mean_field_renewal`, `seicr_mean_field_predict`, `simulate_interacting_seicr_gillespie` |
| [`semi_markov.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/semi_markov.py) | Incoming-edge lifted DRN | `build_edge_memory_hyper_generator`, `edge_memory_param_size`, `init_edge_memory_params` |
| [`reduction.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/reduction.py) | `Pos-Sens` / `Hyper-Pos-Sens` | `cycle_symmetry_matrices`, `make_cycle_engine`, `build_interpolatory_basis`, `make_interpolatory_engine`, `calibrate_positive_33_surrogate`, `make_positive_33_engine`, `calibrate_universal_pos_clock`, `universal_pos_clock`, `build_universal_pos_network_generator`, `build_universal_hyper_pos_network_generator`, `resolvent_sensitivity_diagnostic` |
| [`neural_clock.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/neural_clock.py) | Conditional Neural Clocks | `ClockNetwork`, `init_clock_network`, `neural_clock`, `survivor_phases` |
| [`traits.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/traits.py) | Trait regressions &amp; shape JVP | `trait_mean_shape`, `endpoint_coefficients`, `moment_matched_logits`, `trait_network_probabilities` |
| [`design.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/design.py) | Fisher experimental design | `a_optimal_value_gradient`, `optimize_fisher_allocation`, `largest_remainder` |
| [`diagnostics.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/diagnostics.py) | Fisher &amp; adjoint accounting | `multinomial_score_design`, `coarsened_fisher`, `efficient_fisher`, `adjoint_residual_estimate`, `adjoint_sensitivity_residual` |
| [`memory.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/memory.py) | Sum-of-exponentials memory | `MemoryCutoff`, `fit_positive_soe`, `fixed_partition_cutoff`, `static_preserving_cutoff`, `solve_memory` |
| [`capping.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/capping.py) | Phase-capping bounds | `cap_mixed_erlang`, `capped_network_tv_bound`, `capped_clock_bank_gradient_bound` |
| [`observations.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/observations.py) | Snapshot likelihood | `multinomial_nll` |
| [`baselines.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/baselines.py) | Neural ODE / SSM baselines | `init_population_baseline`, `predict_population_baseline`, `make_baseline_engine` (`latent_ode`, `ltc_ode`, `s4d_ode`, `neural_cme`, `mamba_ode`) |
| [`cli.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/src/diff_renewal/cli.py) | Diagnostic CLI | `drn-info [--check]` / `python -m diff_renewal [--check]` |

---

## Reproducing Paper Results

All 48 scripts in [`experiments/`](https://github.com/AI-MathPhys/diff-renewal-network/tree/main/experiments) build directly on `diff_renewal` (with zero external repository dependencies) and are coordinated by `experiments/run_suite.py`. See [`REPRODUCIBILITY.md`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/REPRODUCIBILITY.md) for the full mapping from every theorem, figure (14 PDFs), and table (27 `.tex` tables) to its script and SHA-256 archive. Exact pinned package versions are provided in [`requirements-lock.txt`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/requirements-lock.txt).

> **Archive verification vs. raw-data re-execution & figure artwork:** Step 1 (`--group reproduce`, `--group verify`, `--group figures`) checks the SHA-256 integrity of all 61 archived benchmark summaries, executes deterministic live core replays and symbolic/float64 theorem checks, regenerates all 27 LaTeX tables byte-for-byte (`output/tables/`), and regenerates the scientific plots for all 14 manuscript figures (`output/figures/`) directly from `diff_renewal` and `results/archived/*.json` (final publication vector artwork combining those same numerical plots with bespoke vector schematics is archived in `figures/`). Re-running every empirical benchmark from raw observations requires Step 2 (`fetch_data.py`) followed by Step 3 (domain experiment groups).

### Step 1 — Verify Archived Claims, Proofs, Figures &amp; Unit Tests (Offline)

```bash
# Fast (<3 s): verify all 61 SHA-256 archived JSONs + deterministic core replays -> results/claim_ledger.json
python -m experiments.run_suite --group reproduce

# Symbolic (SymPy) + float64 numerical instance checks (Theorems 1–7, Propositions 1–5, Corollary 1)
python -m experiments.run_suite --group verify

# Reproduce all 14 manuscript figures (output/figures/) and 27 LaTeX tables (output/tables/)
python -m experiments.run_suite --group figures

# Run the full test suite (10 test modules, 33 tests)
pytest -q
```

### Lean 4 Formal Verification (`lean/`)

All **13 formal manuscript results** (**Propositions 1–5**, **Theorems 1–7**, and **Corollary 1**, plus supplementary results in SI A.4, B.4, and B.5) are machine-verified in **Lean 4.30.0 / Mathlib `v4.30.0`** under [`lean/`](https://github.com/AI-MathPhys/diff-renewal-network/tree/main/lean) (`14` library files, `14,540` lines, `402` declarations, `0 sorry`, `0 admit`, `0 custom axioms`, `0 warnings` under `lake build --wfail`). See [`lean/README.md`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/lean/README.md) for the complete theorem-to-module ledger, Scope Notes on classical external hypotheses, and reusable `DRN/MathlibExt/` architecture:

```bash
cd lean
lake exe cache get                        # Fetch prebuilt Mathlib v4.30.0 oleans
lake build --wfail                        # Zero-warning full build
lake env lean Audit/DRNAxiomAudit.lean    # Verify all 133 audited theorems use standard axioms only
python3 scripts/check_lean_placeholders.py # Verify zero sorry / admit / custom axioms
```

### Step 2 — Fetch Public Empirical Datasets (Required Only to Re-Run From Raw Data)

Raw third-party datasets are **not** redistributed in this repository; each remains governed by its upstream license. Inspect all 12 datasets and verified license terms in **[`DATA_LICENSES.md`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/DATA_LICENSES.md)** or via **[`experiments/fetch_data.py`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/experiments/fetch_data.py)** (downloads require explicit `--accept-licenses` and verify SHA-256 / MD5 checksums):

```bash
# Inspect datasets, sizes, access tiers, and upstream licenses
python -m experiments.fetch_data --list
python -m experiments.fetch_data --licenses

# Option 1: download ONLY permissively licensed datasets (CC0 / CC BY / Apache-2.0 / ODC-By 1.0)
python -m experiments.fetch_data --all-auto --only-permissive --accept-licenses

# Option 2: download all 7 auto-fetchable datasets (acknowledging upstream terms)
python -m experiments.fetch_data --all-auto --accept-licenses

# Export DRN_* paths pointing experiment scripts to data_cache/
eval "$(python -m experiments.fetch_data --env)"
```

> **Licensing note:** Both PhysioNet datasets (`sleep-edfx` v1.0.0 and `bidsleep-dataset` v1.0.1) are **Open Access** under **ODC-By 1.0** (no credentialed DUA; attribution required; only tiny sleep-stage annotation files are fetched). **Hematopoiesis FACS** (Bast et al., 2021) is under **CC BY-NC-ND 4.0** (no repo `LICENSE`), ***E. coli* Si et al. (2019)** is under the non-commercial **Elsevier Open-Access User License v1.0** (manual download + `--verify-only`), **IT Helpdesk** carries **4TU General Terms of Use**, and **MOOC** carries no explicit open license. See [`DATA_LICENSES.md`](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/DATA_LICENSES.md) for complete citations, DOIs, and conditions.

### Step 3 — Run Experiment Groups or Individual Scripts

```bash
# List every group and script
python -m experiments.run_suite --list

# Run by topic group
python -m experiments.run_suite --group theory        # BT near-cancellation, real BT failure, Talbot & trained 24-mode S4D pruning
python -m experiments.run_suite --group compression   # 400-dataset cyclic Pos-Sens 33 & multiscale D=63->27 benchmarks (Fig. 2)
python -m experiments.run_suite --group scaling       # Marked-race & SparseDRN scaling to V = 1,024 (Fig. 3)
python -m experiments.run_suite --group neural        # Nonlinear contextual timing laws & neural clocks vs. Volterra SMM / Mamba / ODE (Fig. 3, S5–S6)
python -m experiments.run_suite --group biology       # E. coli longitudinal validation, hematopoiesis UQ/growth, Sleep-EDF, Influenza (Fig. 4)
python -m experiments.run_suite --group systems       # IT Helpdesk, MOOC (V = 98), StackOverflow (V = 22), warm-starts (Fig. 4)
python -m experiments.run_suite --group defi          # 183,881-window multi-pool DeFi & 2L-Mamba+M4 hybrid (Fig. S10)
python -m experiments.run_suite --group audits        # Cross-domain uniformity & baseline controls

# Or run a single script
python -m experiments.run_suite --script biology/run_influenza_mean_field.py
```

---

## Summary of Cross-Domain Benchmarks

Lower is better (`KL` in nats; DeFi binary event `NLL`). All values are verified against `results/claim_ledger.json`:

| Domain (Task) | Metric | Full DRN | Univ. Pos-Sens | CTMC | Best Neural (age=0) | Warm-Start Best | Ratio vs. Neural |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **MOOC** (*V* = 98, 0-shot ≥6h) | KL | **0.2024** | 0.2690 | 1.8756 | 1.3743 (`2L-Mamba`) | 1.1419 (`2L-Mamba`) | **6.8×** |
| **MOOC** (Joint / 24h entry-anch.) | KL | **0.1489** (**0.3897**) | 0.1518 (0.4673) | 0.6467 (1.0851) | 0.1515 (`2L-Mamba`) / 0.4661 (`1-Hawkes`) | — | **1.02× / 1.20×** |
| **DeFi** (BSC→Base / Δ*t* = 10m) | NLL | **0.3134** (**0.4325**) | — | 0.3592 (0.4512) | 0.3194 (`2L-Mamba`) / 0.4342 (`2L-Mamba`) | — | **#1 / #1** |
| **DeFi Hybrid** (BSC→Base, &gt;60m) | NLL | **0.0570** (`2L-Mamba+M4`) | — | — | 0.0652 (`2L-Mamba Sigmoid`) | — | **−0.0082 nats** |
| **IT Helpdesk** (*V* = 5, 0-shot ≥7d) | KL | **0.0397** ± .004 | 0.0468 ± .003 | 0.1556 | 0.2428 (`LTC`) | 0.0522 (`LTC`) | **6.1×** |
| **IT Helpdesk** (Chrono / Δ*t* = 14d) | KL | **0.1341** (0.0686) | 0.1896 (**0.0434**) | 0.3381 (0.1904) | 0.5807 (`Latent ODE`) / 0.2507 (`LTC`) | — | **4.3× / 5.8×** |
| **1978 Influenza** (Days 9–14 extrap., causal CV) | KL | **0.0168** | — | 0.0573 | 0.0440 (`Neural-CME`) | — | **2.6×** |
| **Hematopoiesis** (Pooled / Donor D7) | KL | **0.0082** (0.1480) | 0.0102 (0.1506) | 0.0413 (0.1923) | 0.0362 (`LTC`) / **0.1434** (`Latent ODE`) | — | **4.4×** / 0.97× |
| **Sleep-EDF** (*V* = 5, 0-shot ≥5m) | KL | **0.0622** ± .013 | 0.0875 ± .017 | 0.1111 | 0.0844 (`Neural-CME`) | 0.1115 (`Neural-CME`) | **1.36×** |
| ***E. coli* Cycle** (*V* = 3, 0-shot) | KL | **0.0569** ± .003 | — | 0.3247 | 0.4106 (`S4D`) | — | **7.2×** |
| **StackOverflow** (*V* = 22, 0-sh. / Jnt.) | KL | 0.1319 (0.0669) | 0.1531 (0.0691) | 0.0802 (0.0706) | **0.0658** (**0.0527**, `1L-Mamba`) | — | 0.50× |

*(Negative controls &amp; complementary regimes: `1L-Mamba` leads on near-Markovian StackOverflow, `Mamba` leads jointly supervised Helpdesk at `0.0056` nats, and neural sequence models lead longer-horizon DeFi volatility regimes of 30–120 min.)*

---

## Repository Structure

```text
diff-renewal-network/
├── src/diff_renewal/       # Core JAX/Diffrax library (19 modules + py.typed)
├── lean/                   # Lean 4.30.0 / Mathlib formalization of all 13 results (Props. 1–5, Thms. 1–7, Cor. 1; 0 sorry)
├── experiments/            # 48 scripts: self-contained benchmarks, fetch_data.py, verify_theory.py, run_suite.py
├── examples/               # 4 runnable library quickstarts
├── tests/                  # Pytest unit, float64 gradient, API, fetcher & reproducibility suite (33 tests)
├── results/                # manifest.json, claim_ledger.json, theory_verification.json & 61 archives
├── figures/                # 4 main (`Figure_1_DRN_vector.pdf`–`Figure_4_DRN_real_world_mechanisms.pdf`) + 10 supp. (`FigS1`–`FigS10`)
├── output/tables/          # 27 generated LaTeX benchmark tables (.tex)
├── manuscript/             # Compiled 73-page manuscript PDF snapshot
├── requirements-lock.txt   # Pinned experimental environment package versions
├── CITATION.cff            # Structured citation metadata
├── DATA_LICENSES.md        # Upstream dataset licenses, DOIs & terms of use
├── REPRODUCIBILITY.md      # Complete claim/figure/table-to-script-and-archive map
├── pyproject.toml          # PEP 621 pip package definition
└── LICENSE                 # MIT License
```

---

## Citation

If you use this software or reproduce results from the paper, please cite the arXiv preprint (and the Zenodo archive for bundled empirical datasets and reproducibility artifacts):

```bibtex
@article{pelissier2026drn,
  title         = {Differentiable renewal networks for learning interpretable non-Markovian dynamics},
  author        = {P{\'e}lissier, Aur{\'e}lien},
  year          = {2026},
  eprint        = {2612.16195},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.16195}
}
```

Archival code, result summaries, and multi-license empirical datasets: [10.5281/zenodo.24872995](https://doi.org/10.5281/zenodo.24872995)

## License

Released under the [MIT License](https://github.com/AI-MathPhys/diff-renewal-network/blob/main/LICENSE).
