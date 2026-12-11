"""Unified experiment dispatcher for Differentiable Renewal Networks.

Examples
--------
List all registered paper experiments and groups::

    python -m experiments.run_suite --list

Verify all 61 SHA-256 archived JSONs + deterministic theorem/pilot replays (~2 s)::

    python -m experiments.run_suite --group reproduce

Run full symbolic + float64 proof verification (Theorems 1-7, Props. 1-5, Cor. 1)::

    python -m experiments.run_suite --group verify

Rebuild all publication figures (PDF/PNG/SVG) and LaTeX tables::

    python -m experiments.run_suite --group figures

Run any individual experiment script by short name::

    python -m experiments.run_suite --script theory/run_bt_separation.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

EXP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EXP_ROOT.parent

GROUPS: dict[str, list[tuple[str, str]]] = {
    "reproduce": [
        ("reproduce_all.py", "Verify all 61 SHA-256 archives + replay Erlang-16 & stem-cell claims (~2 s)"),
    ],
    "verify": [
        ("verify_theory.py", "Independent SymPy + float64 JAX/SciPy proof suite (Thms. 1-7, Props. 1-5, Cor. 1)"),
    ],
    "figures": [
        ("build_paper_assets.py --tables-only", "Rebuild the 17 base LaTeX tables (output/tables/tab1-4, tab_a1-13)"),
        ("build_submission_figures.py", "Rebuild all 14 manuscript figures (output/figures/) & 10 NMI/supplementary tables"),
    ],
    "theory": [
        ("theory/run_bt_separation.py", "Theorem 4 near-cancellation balanced-truncation sweeps (K=3,4,6 & het [4,3,3])"),
        ("theory/run_real_bt_failure.py", "Real-network BT vs. Universal Pos-Sens on Hematopoiesis & IT Helpdesk"),
        ("theory/run_talbot_and_ssm_pruning.py", "Prop. 3 Talbot stiffness/crossover & Cor. 1 diagonal S4D pruning"),
        ("theory/run_ssm_adaptation_benchmark.py", "Trained 24-mode (48-state) S4D pruning & regime-shift adaptation (10 seeds)"),
    ],
    "compression": [
        ("compression/run_positive_sensitivity.py", "400-dataset cyclic Pos-Sens 33 calibration & recovery benchmark"),
        ("compression/run_possens_multiscale_benchmark.py", "Multiscale two-rate Hyper-Erlang compression (D=63->27, 30 paired datasets)"),
    ],
    "scaling": [
        ("scaling/run_graph_scaling.py", "Marked-race state/gradient scaling + high-dim Gamma recovery (V=4,8,12)"),
        ("scaling/run_sparse_large_graph.py", "Matrix-free SparseDRN scaling up to V=1,024 (31,744 states)"),
        ("scaling/run_sparse_e2e_memory.py", "Peak RSS scaling up to V=1,024 + V=64 E2E optimization"),
        ("scaling/run_sparse_converged.py", "Converged V=64 (256p) & V=256 (1,024p) E2E sparse optimization"),
    ],
    "neural": [
        ("neural_clocks/run_modern_baselines.py", "3-start Latent ODE, LTC, S4D baselines on 10 paired seeds (PH & Lognormal)"),
        ("neural_clocks/run_neural_cme.py", "3-start Time-Inhomogeneous Neural-CME baseline"),
        ("neural_clocks/run_mamba_and_thp.py", "Selective-SSM (Mamba) & Transformer Hawkes Process (THP) baselines"),
        ("neural_clocks/run_neural_semi_markov_baselines.py", "Matched neural/Weibull/lognormal Volterra semi-Markov baselines + Talbot scaling"),
        ("neural_clocks/run_volterra_convergence.py", "Discrete-age Volterra grid-resolution convergence (dt=0.125..0.0125, 10 seeds)"),
        ("neural_clocks/run_effective_age_smm.py", "Effective-age & entry-context neural semi-Markov Volterra controls (10 seeds, PH & LN)"),
        ("neural_clocks/run_nonlinear_contextual_clocks.py", "Nonlinear multivariate contextual timing-law discovery (2x2 DRN, spline, Neural-SMM, Latent ODE; 10 seeds, ME & LN)"),
    ],
    "biology": [
        ("biology/run_hematopoiesis.py", "Human hematopoiesis FACS 7-node branching benchmark (Bast et al., 2021)"),
        ("biology/run_hematopoiesis_donor_extrap.py", "Strict 5-fold donor-held-out Day-6/7 extrapolation"),
        ("biology/run_sleep_continuous.py", "Continuous E. coli cycle & 5-node Sleep-EDF benchmarks"),
        ("biology/run_ecoli_mechanism_validation.py", "E. coli & Sleep-EDF longitudinal PDF/survival/hazard validation, sparsity & LOTO"),
        ("biology/run_ecoli_protocol_audit.py", "Strictly snapshot-only & causal E. coli protocol audit vs. nonparametric PAVA+PCHIP"),
        ("biology/run_ecoli_info_matched_audit.py", "Information-matched 3-way sparse E. coli validation & strict-snapshot distribution curves"),
        ("biology/run_bio_uncertainty_and_proliferation.py", "Biological bootstrap 95% CIs & growth-aware birth-transition hematopoiesis DRN"),
        ("biology/run_influenza_uq_audit.py", "1978 Influenza widened-ceiling, profile-likelihood & Gillespie epidemic bootstrap UQ"),
        ("biology/run_sleep_edge_memory.py", "EdgeMemoryHyperDRN on Sleep-EDF (75 subjects, 5-fold CV)"),
        ("biology/run_sleep_extended.py", "Extended Sleep-EDF baselines (Universal Pos-Sens, LTC, S4D)"),
        ("biology/run_influenza_mean_field.py", "1978 Influenza MeanFieldDRN + Kurtz finite-M convergence"),
        ("biology/run_influenza_nonretro_control.py", "1978 Influenza non-retrospective L2 & causal internal-split neural comparator control"),
        ("biology/run_bio_influenza_suite.py", "Full-cone Universal/Hyper-Pos-Sens + LTC/S4D bio/epidemic suite"),
    ],
    "systems": [
        ("systems/run_helpdesk.py", "IT Helpdesk ticketing benchmark (4,576 tickets) + panel coarsening"),
        ("systems/run_helpdesk_extended.py", "Helpdesk chronological 70/30 drift & extended neural baselines"),
        ("systems/run_helpdesk_suite.py", "Equalized 3-start clean age=0 Helpdesk & Hyper-Pos-Sens suite"),
        ("systems/run_temporal_networks.py", "MOOC (V=98) & StackOverflow (V=22) sparse temporal networks"),
        ("systems/run_temporal_networks_talbot.py", "Talbot-DRN, Frailty-DRN, entry-anchored coarsening & Deep 2L-Mamba"),
        ("systems/run_warmstart_and_bootstraps.py", "Clamped warm-start controls & paired user-level bootstraps"),
    ],
    "defi": [
        ("defi/run_defi_neural_clock.py", "183,881-window multi-pool DeFi Conditional Neural Clock (Regimes A-C)"),
        ("defi/run_defi_multihorizon.py", "Unclipped multi-horizon (dt=10..120m) & Deep 2L-Mamba DeFi suite"),
        ("defi/run_defi_mamba_hybrid.py", "Matched-encoder 2L-Mamba + M4 Clock hybrid vs. 2L-Mamba Sigmoid"),
    ],
    "audits": [
        ("audits/run_integrity_fixes.py", "Sleep CTMC leak fix, Influenza Neural-CME & Plain-ME 33 ablation"),
        ("audits/run_uniformity_closure.py", "E. coli full neural ODE suite & Helpdesk Hyper-Pos-Sens coarsening"),
    ],
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.run_suite",
        description="Run paper verification, figure generation, or benchmark experiments.",
    )
    parser.add_argument("--list", action="store_true", help="List all experiment groups and scripts.")
    parser.add_argument(
        "--group",
        choices=sorted(GROUPS.keys()),
        action="append",
        help="Run all scripts in the specified group (may be passed multiple times).",
    )
    parser.add_argument(
        "--script",
        action="append",
        help="Run a specific script relative to experiments/ (e.g. theory/run_bt_separation.py).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args = parser.parse_args(argv)

    if args.list or (not args.group and not args.script):
        print("Available experiment groups in experiments/:\n")
        for gname, items in GROUPS.items():
            print(f"  [{gname}]")
            for rel, desc in items:
                print(f"    {rel:42s} — {desc}")
            print()
        return 0

    targets: list[str] = []
    for g in args.group or []:
        targets.extend(rel for rel, _ in GROUPS[g])
    for s in args.script or []:
        targets.append(s.removeprefix("experiments/"))

    for rel in targets:
        parts = rel.split()
        script_path = EXP_ROOT / parts[0]
        if not script_path.is_file():
            print(f"ERROR: script not found: {script_path}", file=sys.stderr)
            return 2
        cmd = [sys.executable, str(script_path), *parts[1:]]
        print(f"==> Running: {' '.join(cmd)}", flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
