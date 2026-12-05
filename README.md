# Differentiable Renewal Networks (`diff-renewal-network`)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![JAX + Diffrax](https://img.shields.io/badge/backend-JAX%20%2F%20Diffrax-orange.svg)](pyproject.toml)
[![Manuscript](https://img.shields.io/badge/Manuscript-PDF-red.svg)](manuscript/Diff_Renewal_Network_manuscript.pdf)

Official Python library (`diff-renewal-network`, imported as `diff_renewal`), complete paper experimental suite (`experiments/`, 32 scripts across 8 topic groups), 46 SHA-256-verified benchmark archives (`results/`), publication figures (`figures/`), and LaTeX benchmark tables (`output/tables/`) accompanying:

> **Differentiable renewal networks: when predictive minimality fails parameter learning**  
> Aurélien Pélissier · [Manuscript PDF](manuscript/Diff_Renewal_Network_manuscript.pdf) · [Reproducibility Map](REPRODUCIBILITY.md)

<p align="center">
  <img src="figures/fig1_architecture_and_separation.png" width="96%" alt="Differentiable Renewal Networks architecture and exact 33-vs-48 sensitivity separation"/>
</p>

*A reduced realization can match every observable trajectory identically across all times and initial conditions while still producing an O(1) gradient error for parameter learning: on the symmetric 3-node Erlang-16 cycle, 15 common-mode poles cancel from the occupation transfer (48 → 33 states), yet every canceled pole is restored by a local clock perturbation.*

---

## Core Contributions & Paper Map

Many real-world systems—MOOC interaction graphs, on-chain DeFi liquidity pools, IT service queues, epidemic outbreaks, stem-cell and hematopoietic differentiation, bacterial cell cycles, and human sleep stages—remember elapsed residence time inside a state. **Differentiable Renewal Networks (DRNs)** provide an end-to-end differentiable framework built around four pillars:

1. **Prediction Is Not Learning (Theorems 1–3, 6 & Corollary 1):** Minimal realizations for forward prediction can omit modes that remain essential for parameter derivatives. Near exact pole–zero cancellation, balanced truncation achieves vanishing *O*(δ) forward error alongside a non-vanishing Ω(1) sensitivity error (up to 4.10 × 10<sup>6</sup>× distortion on synthetic networks at δ = 10<sup>−5</sup>; Corollary 1 extends the same obstruction to diagonal S4D state-space model modal pruning, stalling Adam at MSE 0.021 vs. 6.1 × 10<sup>−14</sup> unpruned).
2. **Sensitivity-Aware Positive Reduction (Theorems 4–5):** Standard signed projections violate probability positivity on real fitted systems (`400/400` early-negative fits on cyclic recovery; down to `−0.0479` on IT Helpdesk). **Pos-Sens** and **Hyper-Pos-Sens** calibrate strictly Metzler positive Coxian chains (`0/400` violations) with uniform survival and shape-sensitivity certificates over the full representable cone *k* ∈ [1.4, 7.8] (`sup |S̃ − S| = 0.00385`).
3. **Exact Marked-Race, Matrix-Free Sparse & Stiffness-Free Talbot Solvers (Propositions 1–2, 4–5):**
   - Exact mixed-Erlang (*K*<sup><i>d</i></sup> → 1 + ∑(*K<sub>e</sub>* − 1)) and multi-rate Hyper-Erlang ((*MK*)<sup><i>d</i></sup> → *M*<sup><i>d</i></sup>(1 + *d*(*K* − 1))) marked-race compilation (up to **1,074.4×** state compression at *d* = 4, *K* = 16).
   - Matrix-free **SparseDRN** scaling exact reverse-mode Diffrax gradients to *V* = 1,024 nodes (`31,744` states, `0.97 MB` operator, `644 MB` peak autodiff RSS, `451.9 ms/grad`).
   - Stiffness- and stage-count-independent **Talbot-DRN** (`laplace_solver.py`) inverting the Theorem 3 resolvent along a Weideman–Trefethen contour (`4.06e-10` error at 10<sup>5</sup>× stiffness; `29,493×` faster than `Tsit5` at *V* = 64 stiff; `82.3 ms/grad` on real *V* = 98 MOOC vs. `789.5 ms` dense `expm`).
   - Nonlinear **MeanFieldDRN** with verified Kurtz *O*(*M*<sup>−1/2</sup>) propagation-of-chaos scaling (`slope = −0.532`).
4. **Conditional Neural Clocks, Incoming-Edge Semi-Markov Memory & Fisher Design (Proposition 3, Theorem 7):** Exact analytical survivor-phase conditioning for unseen residence ages and time-varying interventions, persistent latent-speed **Frailty-DRN**, incoming-edge lifted **EdgeMemoryHyperDRN**, and convex scenario-robust A-optimal Fisher experimental design.

<p align="center">
  <img src="figures/fig2_compression_and_sensitivity.png" width="96%" alt="Sensitivity-aware model compression and parameter recovery"/>
</p>

---

## Installation (`pip` Package)

Requires **Python 3.10+**. Core dependencies are **JAX**, **Diffrax**, **NumPy**, and **SciPy**.

### Install via `pip`

```bash
# Once published to PyPI (see "Building & Publishing the Pip Package" below):
pip install diff-renewal-network

# Or install directly from GitHub right now:
pip install "git+https://github.com/AI-MathPhys/diff-renewal-network.git"
```

Optional dependency extras:

```bash
pip install "diff-renewal-network[theory]"       # SymPy for symbolic proof verification
pip install "diff-renewal-network[experiments]"  # matplotlib, pandas, requests, PyMuPDF for benchmarks & figures
pip install "diff-renewal-network[dev]"          # pytest, build, twine
pip install "diff-renewal-network[all]"          # everything
```

### Editable Install for Development & Paper Reproduction

```bash
git clone https://github.com/AI-MathPhys/diff-renewal-network.git
cd diff-renewal-network
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[all]"

# Verify installation and run the fast (<2 s) numerical self-check
drn-info --check
```

> **Precision tip:** Enable 64-bit JAX floats (`jax.config.update("jax_enable_x64", True)`) before running high-accuracy ODE solves, Laplace–Talbot contour inversions, or sensitivity audits.

---

## Python Library Quickstart (`diff_renewal`)

### 1. Build, Simulate, Differentiate, Fit & Design Experiments (`RenewalNetwork`)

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

# Fit (means, shapes) directly from noisy multinomial snapshot counts via L-BFGS-B
rng = np.random.default_rng(42)
counts = np.stack([[rng.multinomial(2000, p / p.sum()) for p in row] for row in probs])
fit = net.fit(preps, ts, counts, maxiter=120)
print("Recovered means :", np.round(fit.means, 3))
print("Recovered shapes:", np.round(fit.shapes, 3))

# Scenario-robust A-optimal Fisher observation design targeting clock shapes
design = net.optimal_design(fit.means, fit.shapes, preps, ts, budget=4000, interest="shapes")
print(f"A-optimal trace: {design['initial_criterion']:.4f} -> {design['criterion']:.4f}")
```

### 2. Prediction-vs-Learning Separation & Positive Compression

```python
from diff_renewal import calibrate_clock_compressor, sensitivity_separation_demo

rep = sensitivity_separation_demo(n_nodes=3, stages=16, mean=2.0)
print(f"{rep.full_states} -> {rep.reduced_states} states ({rep.canceled_modes} canceled poles)")
print(f"Max occupation error       : {rep.max_occupation_error:.2e}")       # ~1.4e-14
print(f"Max rate sensitivity defect: {rep.max_rate_sensitivity_defect:.4f}") #  0.2620

comp = calibrate_clock_compressor(stages_red=8, stages_full=16, k_min=1.4, k_max=7.8)
stage_rates, entry = comp.clock(mean=2.0, shape=6.0)  # strictly positive Metzler Coxian chain
```

### 3. Stiffness-Free Fresh & Zero-Shot Aged Rollout (`TalbotRenewalNetwork`)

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

Runnable example scripts in [`examples/`](examples/):
- [`examples/quickstart_drn.py`](examples/quickstart_drn.py) — End-to-end `RenewalNetwork` simulation, Jacobian, L-BFGS-B fitting, and A-optimal Fisher design.
- [`examples/sensitivity_separation_demo.py`](examples/sensitivity_separation_demo.py) — Exact 48-vs-33 Erlang-16 separation + universal `Pos-Sens` calibration.
- [`examples/talbot_stiff_network_demo.py`](examples/talbot_stiff_network_demo.py) — Stiff (10,000×) Hyper-Erlang network with simultaneous fresh & aged forecasts and reverse-mode autodiff.
- [`examples/minimal_renewal_network.py`](examples/minimal_renewal_network.py) — Low-level primitive comparison of `solve_renewal_network` vs. `solve_compact_renewal_network`.

---

## Library Architecture (`src/diff_renewal/`)

| Module | Paper Result / Scope | Key Public Exports |
| :--- | :--- | :--- |
| [`api.py`](src/diff_renewal/api.py) | High-level ergonomic API | `RenewalNetwork`, `TalbotRenewalNetwork`, `FitResult`, `ClockCompressor`, `SensitivitySeparationReport`, `calibrate_clock_compressor`, `sensitivity_separation_demo` |
| [`phase_type.py`](src/diff_renewal/phase_type.py) | Mixed-Erlang & Coxian clocks | `erlang_generator`, `coxian_generator`, `smooth_erlang_logits`, `mixed_erlang_components`, `mixed_erlang_moments`, `phase_type_dynamics` |
| [`renewal.py`](src/diff_renewal/renewal.py) | Sequential chain solver | `solve_erlang_chain` |
| [`race.py`](src/diff_renewal/race.py) | Propositions 1 & 2 | `mixed_erlang_race`, `hyper_erlang_race`, `compact_network_state_size`, `hyper_race_state_size`, `solve_compact_renewal_network` |
| [`network.py`](src/diff_renewal/network.py) | Reference *K*<sup><i>d</i></sup> tensor solver | `network_layout`, `network_state_size`, `solve_renewal_network` |
| [`sparse_network.py`](src/diff_renewal/sparse_network.py) | Matrix-free *O*(*V* + *KE*) `SparseDRN` | `compile_sparse_regular_network`, `apply_sparse_generator`, `solve_sparse_renewal_network` |
| [`laplace_solver.py`](src/diff_renewal/laplace_solver.py) | Proposition 5 (`Talbot-DRN` & `Frailty-DRN`) | `weideman_talbot_contour`, `hyper_erlang_aged_phases_and_log_surv`, `solve_renewal_talbot`, `solve_frailty_renewal_talbot`, `solve_coxian_hyper_talbot`, `laplace_schur_implicit_solve` |
| [`mean_field.py`](src/diff_renewal/mean_field.py) | Proposition 4 (`MeanFieldDRN`) | `solve_mean_field_renewal`, `seicr_mean_field_predict`, `simulate_interacting_seicr_gillespie` |
| [`semi_markov.py`](src/diff_renewal/semi_markov.py) | Incoming-edge lifted DRN | `build_edge_memory_hyper_generator`, `edge_memory_param_size`, `init_edge_memory_params` |
| [`reduction.py`](src/diff_renewal/reduction.py) | Theorems 1–6 (`Pos-Sens` / `Hyper-Pos-Sens`) | `cycle_symmetry_matrices`, `make_cycle_engine`, `build_interpolatory_basis`, `make_interpolatory_engine`, `calibrate_positive_33_surrogate`, `make_positive_33_engine`, `calibrate_universal_pos_clock`, `universal_pos_clock`, `build_universal_pos_network_generator`, `build_universal_hyper_pos_network_generator`, `resolvent_sensitivity_diagnostic` |
| [`neural_clock.py`](src/diff_renewal/neural_clock.py) | Conditional Neural Clocks | `ClockNetwork`, `init_clock_network`, `neural_clock`, `survivor_phases` |
| [`traits.py`](src/diff_renewal/traits.py) | Trait regressions & shape JVP | `trait_mean_shape`, `endpoint_coefficients`, `moment_matched_logits`, `trait_network_probabilities` |
| [`design.py`](src/diff_renewal/design.py) | Fisher experimental design | `a_optimal_value_gradient`, `optimize_fisher_allocation`, `largest_remainder` |
| [`diagnostics.py`](src/diff_renewal/diagnostics.py) | Fisher & adjoint accounting | `multinomial_score_design`, `coarsened_fisher`, `efficient_fisher`, `adjoint_residual_estimate`, `adjoint_sensitivity_residual` |
| [`memory.py`](src/diff_renewal/memory.py) | Proposition 3 (SOE memory) | `MemoryCutoff`, `fit_positive_soe`, `fixed_partition_cutoff`, `static_preserving_cutoff`, `solve_memory` |
| [`capping.py`](src/diff_renewal/capping.py) | Phase-capping bounds | `cap_mixed_erlang`, `capped_network_tv_bound`, `capped_clock_bank_gradient_bound` |
| [`observations.py`](src/diff_renewal/observations.py) | Snapshot likelihood | `multinomial_nll` |
| [`baselines.py`](src/diff_renewal/baselines.py) | Neural ODE/SSM baselines | `init_population_baseline`, `predict_population_baseline`, `make_baseline_engine` (`latent_ode`, `ltc_ode`, `s4d_ode`, `neural_cme`, `mamba_ode`) |
| [`cli.py`](src/diff_renewal/cli.py) | Diagnostic CLI | `drn-info [--check]` / `python -m diff_renewal [--check]` |

---

## Reproducing Paper Experiments & Figures (`experiments/`)

All 32 paper scripts live in [`experiments/`](experiments/) and build directly on `diff_renewal`. Use the unified dispatcher `experiments/run_suite.py`:

```bash
# List every group and script
python -m experiments.run_suite --list

# Fast (<3 s): verify all 46 SHA-256 archived JSONs + deterministic replays -> results/claim_ledger.json
python -m experiments.run_suite --group reproduce

# Independent symbolic (SymPy) + float64 proof suite (Theorems 1–7, Propositions 1–5, Corollary 1)
python -m experiments.run_suite --group verify

# Rebuild all 6 publication figures (figures/) and 17 LaTeX tables (output/tables/)
python -m experiments.run_suite --group figures

# Run any topic group or single experiment
python -m experiments.run_suite --group theory        # BT near-cancellation, real BT failure, Talbot & S4D pruning
python -m experiments.run_suite --group compression   # 400-dataset cyclic Pos-Sens 33 benchmark
python -m experiments.run_suite --group scaling       # Marked-race & SparseDRN scaling (up to V = 1,024)
python -m experiments.run_suite --group neural        # Multi-start Latent ODE, LTC, S4D, Neural-CME, Mamba, THP
python -m experiments.run_suite --group biology       # Hematopoiesis FACS, Sleep-EDF, E. coli, 1978 Influenza
python -m experiments.run_suite --group systems       # IT Helpdesk, MOOC (V = 98), StackOverflow (V = 22), warm-starts
python -m experiments.run_suite --group defi          # 183,881-window multi-pool DeFi & 2L-Mamba+M4 hybrid
python -m experiments.run_suite --group audits        # Integrity fixes & cross-domain uniformity controls

# Run the full pytest test suite (unit tests, float64 FD gradient audits, API & reproducibility)
pytest -q
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the complete claim-by-claim, figure-by-figure, and table-by-table mapping to scripts and SHA-256 archives.

---

## Headline Cross-Domain Summary (`results/claim_ledger.json`)

Lower is better (`KL` in nats, except DeFi binary event `NLL` / log-loss). All figures below are verified verbatim by `python -m experiments.run_suite --group reproduce`:

| Domain (Task) | Metric | Full DRN | Univ. Pos-Sens | CTMC | Best Neural (age=0) | Warm-Start Best | Ratio vs. Neural |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **MOOC** (*V* = 98, 0-shot ≥6h) | KL | **0.2024** | 0.2690 | 1.8756 | 1.3743 (`2L-Mamba`) | 1.1419 (`2L-Mamba`) | **6.8×** |
| **MOOC** (Joint / 24h entry-anch.) | KL | **0.1489** (**0.3897**) | 0.1518 (0.4673) | 0.6467 (1.0851) | 0.1515 (`2L-Mamba`) / 0.4661 (`1-Hawkes`) | — | **1.02× / 1.20×** |
| **DeFi** (BSC→Base / Δ*t* = 10m) | NLL | **0.3134** (**0.4325**) | — | 0.3592 (0.4512) | 0.3194 (`2L-Mamba`) / 0.4351 (`MLP+Age`) | — | **#1 / #1** |
| **DeFi Hybrid** (BSC→Base, >60m) | NLL | **0.0570** (`2L-Mamba+M4`) | — | — | 0.0652 (`2L-Mamba Sigmoid`) | — | **−0.0082 nats** |
| **IT Helpdesk** (*V* = 5, 0-shot ≥7d) | KL | **0.0397** ± .004 | 0.0468 ± .003 | 0.1556 | 0.2428 (`LTC`) | 0.0522 (`LTC`) | **6.1×** |
| **IT Helpdesk** (Chrono / Δ*t* = 14d) | KL | **0.1341** (0.0686) | 0.1896 (**0.0434**) | 0.3381 (0.1904) | 0.5807 (`Latent ODE`) / 0.2507 (`LTC`) | — | **4.3× / 5.8×** |
| **1978 Influenza** (Days 9–14 extrap.) | KL | **0.0168** | — | 0.0573 | 0.0393 (`Neural-CME`) | — | **2.3×** |
| **Hematopoiesis** (Pooled / Donor D7) | KL | **0.0082** (0.1480) | 0.0102 (0.1506) | 0.0413 (0.1923) | 0.0362 (`LTC`) / **0.1434** (`Latent ODE`) | — | **4.4× / 0.97×** |
| **Sleep-EDF** (*V* = 5, 0-shot ≥5m) | KL | **0.0622** ± .013 | 0.0875 ± .017 | 0.1111 | 0.0844 (`Neural-CME`) | 0.1115 (`Neural-CME`) | **1.36×** |
| ***E. coli* Cycle** (*V* = 3, 0-shot) | KL | **0.0569** ± .003 | — | 0.3247 | 0.4106 (`S4D`) | — | **7.2×** |
| **StackOverflow** (*V* = 22, neg. ctrl) | KL | 0.1319 (`Frailty`) / 0.0815 (`ME-G1`) | 0.1531 | 0.0802 | **0.0658** (`1L-Mamba`) | — | 0.50× |

<p align="center">
  <img src="figures/fig6_bt_and_largescale_networks.png" width="96%" alt="Near-cancellation balanced truncation obstruction and large-scale temporal network benchmarks"/>
</p>

---

## Building & Publishing the `pip` Package

The repository is configured with PEP 621 metadata (`pyproject.toml`), dynamic versioning (`diff_renewal.__version__`), and PEP 561 typing (`py.typed`). The built wheel contains **only** `src/diff_renewal/` (~64 KB); `experiments/`, `results/`, `figures/`, and `manuscript/` stay outside the installed wheel.

```bash
# Build sdist (.tar.gz) and universal wheel (.whl) locally and validate metadata
python -m build
python -m twine check --strict dist/*

# Upload to PyPI (or TestPyPI with --repository testpypi)
python -m twine upload dist/*
```

---

## Public Empirical Datasets & Data-Download Script

Raw third-party datasets are **not** bundled or redistributed in this MIT-licensed repository because they remain governed by their respective upstream licenses and terms of use. Full license terms, attribution requirements, and restrictions are documented in **[`DATA_LICENSES.md`](DATA_LICENSES.md)** and checked by **[`experiments/fetch_data.py`](experiments/fetch_data.py)**:

```bash
# Inspect all 12 datasets, sizes, access tiers, and verified upstream licenses
python -m experiments.fetch_data --list
python -m experiments.fetch_data --licenses

# Download ONLY permissively licensed datasets (CC0 / CC BY / Apache-2.0 / ODC-By 1.0)
python -m experiments.fetch_data --all-auto --only-permissive --accept-licenses

# Download all 7 automatically fetchable datasets (explicitly acknowledging upstream terms)
python -m experiments.fetch_data --all-auto --accept-licenses

# Wire every experiment script to data_cache/
eval "$(python -m experiments.fetch_data --env)"
```

> **Note on PhysioNet & restricted datasets:** Both PhysioNet datasets (`sleep-edfx` v1.0.0 and `bidsleep-dataset` v1.0.1) are **Open Access** (no credentialed DUA required) under **ODC-By 1.0** (attribution required; only tiny sleep-stage annotation files are fetched, never multi-GB raw PSG waveforms). By contrast, **Hematopoiesis FACS** (Bast et al., 2021) is under **CC BY-NC-ND 4.0** (no `LICENSE` file in its GitHub repo), ***E. coli* Si et al. (2019)** is under the non-commercial **Elsevier Open-Access User License v1.0** (manual download only), **IT Helpdesk** carries the fallback **4TU General Terms of Use**, and **MOOC** carries no explicit open license. `experiments/fetch_data.py` refuses to download any external dataset without `--accept-licenses`.

- **MOOC Student Interaction Network (*V* = 98):** 7,047 students, 411,749 interactions, 1,355 sparse edges (Kumar et al., *KDD*, 2019) — *no explicit license specified (academic/research release)*.
- **StackOverflow Badge Awards (*V* = 22):** 2,203 users, 142,777 badge events, official EasyTPP splits (Mei & Eisner, *NeurIPS*, 2017) — *Apache-2.0 packaging; underlying Stack Exchange dump CC BY-SA*.
- **Multi-Chain DeFi Quiet-Pool Panels (BSC & Base, Jan–Jul 2025):** 16 panels across 35 pools, 183,881 windows (`164,376` test windows), SHA-256 pinned in `results/archived/r7_defi_neural_clock.json` — *public EVM logs + Binance reference prices (subject to Binance Terms)*.
- **IT Helpdesk Event Log (*V* = 5):** 4,576 tickets, MD5 `a91d74377c55be5cbdfda05dae69db30` (Polato, 4TU.ResearchData, 2017; DOI `10.4121/uuid:0c60edf1-6f83-4e75-9367-4c63b3e9d5bb`) — *4TU General Terms of Use*.
- **1978 English Boarding School Influenza Outbreak:** Daily prevalence counts, *N* = 763 boys over 14 days (Anonymous, *BMJ*, 1978) — *built-in factual historical count table*.
- **Human Hematopoiesis FACS (*V* = 7):** 78 samples across 10 bone-marrow donors over Days 1–7 (Bast et al., *iScience*, 2021) — *CC BY-NC-ND 4.0 article; no repo LICENSE (non-commercial)*.
- **Mouse Embryonic Stem-Cell Differentiation (`ESC → EPI → NPC`):** R1 cell line (Stumpf et al., *Cell Systems*, 2017; Pélissier et al., *Briefings in Bioinformatics*, 2026) — *CC BY 4.0 (built-in pilot proportions)*.
- ***E. coli* Mother-Machine Lineages:** Tanouchi et al. (*Scientific Data*, 2017; 18,972 cycles; *CC0 1.0*) and Si et al. (*Current Biology*, 2019; 9,449 cycles; *Elsevier OA User License v1.0, manual download*).
- **Human Multi-Night Sleep Staging:** Sleep-EDF Expanded v1.0.0 (Kemp et al., *IEEE TBME*, 2000; 75 subjects; *PhysioNet Open Access, ODC-By 1.0*), BIDSleep v1.0.1 (Song et al., *IEEE TBME*, 2026; 253 nights; *PhysioNet Open Access, ODC-By 1.0*), and Ying et al. (*Scientific Data*, 2025; 58 recordings; *OSF `gx36m` data CC0 1.0, article CC BY-NC-ND 4.0*).

---

## Repository Structure

```text
diff-renewal-network/
├── src/diff_renewal/       # Standalone JAX/Diffrax pip library (19 modules + py.typed)
├── experiments/            # Paper experiments, proof verifier, asset builders & run_suite.py
│   ├── theory/             # Theorem 6 BT separation, real BT failure, Prop. 5 Talbot & Cor. 1 S4D
│   ├── compression/        # 400-dataset Pos-Sens 33 calibration & parameter recovery
│   ├── scaling/            # Marked-race & SparseDRN scaling up to V = 1,024 nodes
│   ├── neural_clocks/      # Multi-start Latent ODE, LTC, S4D, Neural-CME, Mamba & THP
│   ├── biology/            # Hematopoiesis FACS, Sleep-EDF, E. coli & 1978 Influenza
│   ├── systems/            # IT Helpdesk, MOOC (V = 98), StackOverflow (V = 22) & warm-starts
│   ├── defi/               # 183,881-window multi-pool DeFi & 2L-Mamba+M4 hybrid
│   └── audits/             # Integrity fixes & cross-domain uniformity controls
├── examples/               # 4 standalone runnable library quickstarts
├── tests/                  # Pytest unit, float64 gradient-audit, API & reproducibility suite
├── results/                # manifest.json, claim_ledger.json, theory_verification.json & 46 archives
├── figures/                # 6 publication figures (PDF / PNG / SVG)
├── output/tables/          # 17 generated LaTeX benchmark tables (.tex)
├── manuscript/             # Compiled manuscript PDF snapshot
├── CITATION.cff            # Structured software/paper citation metadata
├── DATA_LICENSES.md        # Verified upstream dataset licenses, PhysioNet & NC notes
├── REPRODUCIBILITY.md      # Complete claim/figure/table-to-script-and-archive map
├── pyproject.toml          # PEP 621 pip package definition
└── LICENSE                 # MIT License
```

---

## Citation

If you use `diff-renewal-network` or reproduce results from the manuscript, please cite:

```bibtex
@article{pelissier2026drn,
  title   = {Differentiable renewal networks: when predictive minimality fails parameter learning},
  author  = {P{\'e}lissier, Aur{\'e}lien},
  year    = {2026},
  url     = {https://github.com/AI-MathPhys/diff-renewal-network}
}
```

Machine-readable citation metadata is also provided in [`CITATION.cff`](CITATION.cff).

## License

Released under the [MIT License](LICENSE).
