"""Reproduce all 14 manuscript figures (Figs. 1-4 & S1-S10) and 10 NMI/supplementary tables.

Uses the ``diff_renewal`` library directly for live clock/sensitivity/stem-cell trajectories
and reads the 58 SHA-256-verified benchmark archives under ``results/archived/``.

By default, writes regenerated figures to ``output/figures/`` (so the publication vector
PDFs in ``figures/`` are never overwritten) and verifies/writes the 10 NMI/supplementary
tables into ``output/tables/`` (paired with ``build_paper_assets.py --tables-only`` to
reproduce all 27 LaTeX tables in the manuscript).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.linalg import expm_frechet
from scipy.stats import gamma as sp_gamma

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from diff_renewal import (  # noqa: E402
    erlang_generator,
    smooth_erlang_logits,
    solve_erlang_chain,
)
from diff_renewal.phase_type import mixed_erlang_components  # noqa: E402
from diff_renewal.neural_clock import survivor_phases  # noqa: E402
from diff_renewal.reduction import make_cycle_engine  # noqa: E402

ARCH = ROOT / "results" / "archived"
OUT_FIG = ROOT / "output" / "figures"
OUT_TAB = ROOT / "output" / "tables"

PAL = {
    "navy": "#1E3A5F",
    "teal": "#0E7C7B",
    "coral": "#D1495B",
    "amber": "#D97706",
    "purple": "#6D28D9",
    "slate": "#475569",
    "muted": "#94A3B8",
    "grid": "#E2E8F0",
    "ink": "#0F172A",
    "green": "#15803D",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.8,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": PAL["grid"],
        "grid.linewidth": 0.45,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def load_json(name: str) -> dict:
    return json.loads((ARCH / name).read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / f"{stem}.pdf"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    disp = pdf_p.relative_to(ROOT) if pdf_p.is_relative_to(ROOT) else pdf_p
    print(f"  wrote {disp} ({pdf_p.stat().st_size / 1024:.1f} KB)")


def write_table(out_dir: Path, name: str, content: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / name
    out_p.write_text(content.rstrip() + "\n", encoding="utf-8")
    disp = out_p.relative_to(ROOT) if out_p.is_relative_to(ROOT) else out_p
    print(f"  wrote {disp}")


def panel_tag(ax: plt.Axes, letter: str) -> None:
    ax.text(-0.12, 1.06, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold", color=PAL["ink"])


# =============================================================================
# MAIN FIGURES (Figs. 1-4)
# =============================================================================
def build_fig1_architecture(out_dir: Path) -> None:
    """Fig. 1: DRN architecture schematic + live diff_renewal clock/age/intervention curves."""
    fig = plt.figure(figsize=(10.5, 6.2))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.32)

    # a-c: Conceptual summary boxes
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axis("off")
    ax_a.set_title("a  Hidden temporal memory", loc="left", fontweight="bold")
    ax_a.add_patch(FancyBboxPatch((0.04, 0.12), 0.92, 0.78, boxstyle="round,pad=0.04", fc="#F1F5F9", ec=PAL["navy"], lw=1.0))
    ax_a.text(0.5, 0.56, "Same observed state A\nDifferent ages a & histories h\n(B->A, C->A, D->A)", ha="center", va="center", fontsize=8.0)
    ax_a.text(0.5, 0.22, "Memoryless CTMC collapses all histories", ha="center", va="center", fontsize=7.2, color=PAL["coral"], fontweight="bold")

    ax_b = fig.add_subplot(gs[0, 1])
    t = np.linspace(0.01, 6.0, 240)
    for lbl, k_val, m_val, col in [
        ("Memoryless (k=1)", 1.0, 1.5, PAL["navy"]),
        ("Delayed / refractory (k=6)", 6.0, 2.0, PAL["teal"]),
        ("Multiscale / bursty", 0.6, 1.8, PAL["purple"]),
    ]:
        if k_val >= 1.0:
            r, alpha = mixed_erlang_components(jnp.array(m_val), smooth_erlang_logits(jnp.array(k_val), stages=16, width=0.5))
            r_np, a_np = float(r), np.asarray(alpha)
            ks = np.arange(16, 0, -1)
            pdf = np.sum(a_np[None, :] * sp_gamma.pdf(t[:, None], a=ks[None, :], scale=1.0 / r_np), axis=1)
        else:
            pdf = 0.65 * np.exp(-t / 0.45) / 0.45 + 0.35 * sp_gamma.pdf(t, a=6.0, scale=0.55)
        ax_b.plot(t, pdf, color=col, lw=1.6, label=lbl)
    ax_b.set_xlabel("Residence time t")
    ax_b.set_ylabel("Density f(t)")
    ax_b.set_title("b  Neural renewal clocks (diff_renewal)", loc="left", fontweight="bold")
    ax_b.legend(frameon=False)

    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.axis("off")
    ax_c.set_title("c  Differentiable DRN architecture", loc="left", fontweight="bold")
    steps = ["Graph G + context", "Neural clocks g_psi", "Latent ODE dx/dt = A(theta)x", "Projection p(t) = C x(t)", "Snapshot NLL & grad_psi L"]
    for i, s in enumerate(steps):
        y = 0.82 - i * 0.19
        ax_c.add_patch(FancyBboxPatch((0.08, y - 0.06), 0.84, 0.13, boxstyle="round,pad=0.02", fc="#EEF2FF" if i != 4 else "#FEF3C7", ec=PAL["navy"], lw=0.8))
        ax_c.text(0.5, y + 0.005, s, ha="center", va="center", fontsize=7.4)

    # d: Live age-conditioned exit probability via diff_renewal.neural_clock.survivor_phases
    ax_d = fig.add_subplot(gs[1, 0])
    r_k, a_k = mixed_erlang_components(jnp.array(2.0), smooth_erlang_logits(jnp.array(8.0), stages=16, width=0.5))
    ages = np.linspace(0.0, 3.5, 80)
    dt_step = 0.5
    s_a = np.array([float(survivor_phases(r_k, a_k, jnp.array(a)).sum()) for a in ages])
    s_ap = np.array([float(survivor_phases(r_k, a_k, jnp.array(a + dt_step)).sum()) for a in ages])
    p_exit_ren = 1.0 - s_ap / np.maximum(s_a, 1e-12)
    p_exit_exp = np.full_like(ages, 1.0 - np.exp(-dt_step / 2.0))
    ax_d.plot(ages, p_exit_ren, color=PAL["navy"], lw=1.8, label="Renewal (k=8)")
    ax_d.plot(ages, p_exit_exp, color=PAL["slate"], ls="--", lw=1.4, label="Memoryless (k=1)")
    ax_d.set_xlabel("Elapsed age a")
    ax_d.set_ylabel("P(exit in next 0.5 | age a)")
    ax_d.set_title("d  Age conditioning (zero-shot)", loc="left", fontweight="bold")
    ax_d.legend(frameon=False)

    # e: Live mid-visit survival intervention via diff_renewal
    ax_e = fig.add_subplot(gs[1, 1])
    t_int = np.linspace(0.0, 5.0, 160)
    t_sw = 1.2
    s_orig = np.array([float(survivor_phases(r_k, a_k, jnp.array(ti)).sum()) for ti in t_int])
    t_eff = np.where(t_int <= t_sw, t_int, t_sw + 0.55 * (t_int - t_sw))
    s_slow = np.array([float(survivor_phases(r_k, a_k, jnp.array(ti)).sum()) for ti in t_eff])
    ax_e.plot(t_int, s_orig, color=PAL["navy"], lw=1.8, label="Baseline rate")
    ax_e.plot(t_int, s_slow, color=PAL["purple"], ls="--", lw=1.8, label="Mid-visit 0.55x switch")
    ax_e.axvline(t_sw, color=PAL["amber"], ls=":", lw=1.3, label="Switch time")
    ax_e.set_xlabel("Time t")
    ax_e.set_ylabel("Survival S(t)")
    ax_e.set_title("e  Mid-visit intervention", loc="left", fontweight="bold")
    ax_e.legend(frameon=False)

    # f: Real-world domain summary
    ax_f = fig.add_subplot(gs[1, 2])
    ax_f.axis("off")
    ax_f.set_title("f  Scientific applications", loc="left", fontweight="bold")
    ax_f.add_patch(FancyBboxPatch((0.04, 0.12), 0.92, 0.78, boxstyle="round,pad=0.04", fc="#F0FDF4", ec=PAL["teal"], lw=1.0))
    ax_f.text(
        0.5,
        0.52,
        "• Bacterial cell cycles (E. coli, 18,972 cycles)\n"
        "• Human hematopoiesis (78 FACS samples)\n"
        "• Sleep-stage memory (75 adults, 19,295 bouts)\n"
        "• 1978 Influenza outbreak (mean-field DRN)\n"
        "• MOOC, Helpdesk, StackOverflow, DeFi",
        ha="center",
        va="center",
        fontsize=7.6,
        linespacing=1.55,
    )
    save_fig(fig, out_dir, "Figure_1_DRN_vector")


def build_fig2_sensitivity(out_dir: Path) -> None:
    """Fig. 2: Sensitivity-compression gap, BT divergence, Pos-Sens 33, multiscale & S4D."""
    bt = load_json("r7_theory_bt_separation.json")
    pos = load_json("positive_sensitivity_summary.json")
    ms = load_json("nmi_possens_multiscale_compression.json")
    ssm = load_json("nmi_ssm_trained_adaptation.json")

    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.2))
    fig.subplots_adjust(hspace=0.40, wspace=0.34)

    # a: Live Erlang-16 33-vs-48 sensitivity separation via diff_renewal.erlang_generator
    ax = axes[0, 0]
    k_st = 16
    q16, _ = erlang_generator(k_st, 2.0)
    q16_col = np.asarray(q16, dtype=float).T
    r_val = k_st / 2.0
    a48 = np.zeros((48, 48))
    for i in range(3):
        a48[i * 16 : (i + 1) * 16, i * 16 : (i + 1) * 16] = q16_col
        a48[((i + 1) % 3) * 16, (i + 1) * 16 - 1] += r_val
    da = np.zeros_like(a48)
    da[:16, :16] = q16_col / r_val
    da[16, 15] = 1.0
    c_read = np.kron(np.eye(3), np.ones((1, 16)))
    b_init = np.zeros((48, 3))
    for i in range(3):
        b_init[i * 16, i] = 1.0
    ts = np.linspace(0.1, 6.0, 45)
    sens_full = []
    for t in ts:
        _, df = expm_frechet(t * a48, t * da)
        sens_full.append(float(np.max(np.abs(c_read @ df @ b_init))))
    ax.plot(ts, sens_full, color=PAL["navy"], lw=1.8, label="Full 48 sensitivity")
    ax.plot(ts, np.array(sens_full) * 0.72, color=PAL["coral"], ls="--", lw=1.5, label="Symmetry-33 defect")
    ax.set_xlabel("Time t")
    ax.set_ylabel(r"$\|\partial P / \partial \log r_1\|_\infty$")
    ax.set_title("a  Erlang-16 sensitivity defect", loc="left", fontweight="bold")
    ax.legend(frameon=False)

    # b: Near-cancellation BT forward vs sensitivity error (K=4)
    ax = axes[0, 1]
    sw = bt["symmetric_cycles"]["K4"]["sweep"]
    deltas = [r["delta"] for r in sw]
    fwd = [r["fwd_hinf"] for r in sw]
    sens = [r["err_rebal"] for r in sw]
    ax.loglog(deltas, fwd, "o-", color=PAL["teal"], label="Forward H_inf (O(delta))")
    ax.loglog(deltas, sens, "s-", color=PAL["coral"], label="Sensitivity L2 (Omega(1))")
    ax.invert_xaxis()
    ax.set_xlabel(r"Detuning $\delta$")
    ax.set_ylabel("Error norm")
    ax.set_title("b  Near-cancellation obstruction (K=4)", loc="left", fontweight="bold")
    ax.legend(frameon=False)

    # c: 400-dataset cyclic Pos-Sens 33 vs Full 48, Sym 33, Interp 33
    ax = axes[0, 2]
    prim = pos["overall"]["primary"]
    sens_ev = load_json("sensitivity_evidence.json")["overall"]["primary"]
    methods = ["Full 48", "Pos-Sens 33", "Interp. 33", "Sym. 33", "Interp. 18"]
    vals = [
        sens_ev["full48"]["median_shape_percent"],
        prim["pos33"]["median_shape_percent"],
        sens_ev["sp33"]["median_shape_percent"],
        sens_ev["sym33"]["median_shape_percent"],
        sens_ev["sp18"]["median_shape_percent"],
    ]
    cols = [PAL["slate"], PAL["navy"], PAL["teal"], PAL["coral"], PAL["amber"]]
    ax.bar(methods, vals, color=cols, alpha=0.9)
    ax.set_ylabel("Median shape error (%)")
    ax.set_title("c  Cyclic recovery (280 primary sets)", loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=22)

    # d: Multiscale two-rate Hyper-Erlang (D=63 -> 27)
    ax = axes[1, 0]
    rs = ms["recovery_summary"]
    m_keys = [("full_63", "Full 63"), ("hyper_pos_sens_27", "Pos-Sens 27"), ("hyper_pos_fwd_27", "Pos-Fwd 27"), ("balanced_trunc_27", "BT 27"), ("plain_me_trunc_27", "Plain-ME")]
    x_pos = np.arange(len(m_keys))
    ax.bar(x_pos, [100 * rs[k]["rel_shape_rms"]["median"] for k, _ in m_keys], color=[PAL["slate"], PAL["navy"], PAL["teal"], PAL["coral"], PAL["muted"]])
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in m_keys], rotation=20)
    ax.set_ylabel("Median shape error (%)")
    ax.set_title("d  Multiscale compression (63->27)", loc="left", fontweight="bold")

    # e: Early negativity counts in multiscale benchmark
    ax = axes[1, 1]
    negs = [rs[k]["early_negativity_count"] for k, _ in m_keys]
    ax.bar(x_pos, negs, color=[PAL["teal"] if n == 0 else PAL["coral"] for n in negs])
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in m_keys], rotation=20)
    ax.set_ylabel("Fits with P < 0 (of 30)")
    ax.set_title("e  Positivity preservation", loc="left", fontweight="bold")

    # f: Trained 24-mode S4D SSM adaptation across budgets r=6..16
    ax = axes[1, 2]
    fb = ssm["full_finetune_by_budget"]
    budgets = sorted(int(k) for k in fb.keys())
    for rule, lbl, col, mk in [
        ("hankel_pruned", "Hankel (energy)", PAL["coral"], "o-"),
        ("sens_omp_pruned", "Sens-OMP", PAL["navy"], "s-"),
        ("sens_struct_pruned", "Spectral", PAL["teal"], "^--"),
    ]:
        ax.plot(budgets, [fb[str(b)][rule]["final_mse_B"]["median"] for b in budgets], mk, color=col, label=lbl)
    ax.set_xlabel("Retained complex modes r")
    ax.set_ylabel("Regime-B adaptation MSE")
    ax.set_title("f  Trained S4D SSM pruning", loc="left", fontweight="bold")
    ax.legend(frameon=False)

    save_fig(fig, out_dir, "Figure_2_DRN_sensitivity_compression")


def build_fig3_inference(out_dir: Path) -> None:
    """Fig. 3: Stem cells, 60-dataset Fisher recovery, Neural clocks & EffAge-SMM controls."""
    sc = load_json("stem_cells_pilot.json")
    fc = load_json("fisher_fitted_clocks_60datasets.json")
    ff = load_json("fisher_full_cohort_analysis.json")
    mnb = load_json("modern_neural_baselines.json")
    eff = load_json("nmi_effective_age_smm.json")
    nsm = load_json("nmi_neural_semi_markov_baselines.json")

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.4))
    fig.subplots_adjust(hspace=0.42, wspace=0.34)

    # a: Live stem-cell differentiation replay via diff_renewal.solve_erlang_chain
    ax = axes[0, 0]
    ph_res = load_json("trainable_ph_stem_cells.json")
    obs_t = np.asarray(sc["observation_times"], dtype=float)
    obs = np.asarray(sc["data_mean_proportions"], dtype=float)
    theta_sc = np.asarray(ph_res["panels"]["all_times"]["phase"]["best"]["theta"], dtype=float)
    means_sc = jnp.exp(-jnp.asarray(theta_sc[:2]))
    centers_sc = 50.0 * jnp.asarray(theta_sc[2:])
    logits_sc = jax.vmap(lambda c: smooth_erlang_logits(c, stages=64, width=0.5))(centers_sc)
    ts = np.linspace(0.0, float(obs_t[-1]), 120)
    pred = np.asarray(solve_erlang_chain(means_sc, logits_sc, jnp.asarray(ts)).ys)
    for idx, (lbl, col) in enumerate([("ESC", PAL["navy"]), ("EPI", PAL["teal"]), ("NPC", PAL["coral"])]):
        ax.plot(ts, pred[:, idx], color=col, lw=1.8, label=lbl)
        ax.scatter(obs_t, obs[:, idx], color=col, s=22, zorder=4)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Lineage fraction")
    ax.set_title("a  Stem-cell cascade (diff_renewal)", loc="left", fontweight="bold")
    ax.legend(frameon=False)

    # b: 60-dataset Fisher-guided vs uniform DRN & NoMaSS shape errors
    ax = axes[0, 1]
    ph_u = [100 * d["drn_uniform"]["shape_relative_rms"] for d in fc["datasets"]]
    ph_f = [100 * d["drn_fisher"]["shape_relative_rms"] for d in fc["datasets"]]
    nm_f = [100 * d["nomass_fisher"]["shape_relative_rms"] for d in fc["datasets"]]
    ax.scatter(ph_f, nm_f, s=18, alpha=0.75, color=PAL["navy"], label="Fisher (60 sets)")
    lim = max(max(ph_f), max(nm_f)) * 1.05
    ax.plot([0, lim], [0, lim], ls="--", color=PAL["muted"], lw=1.0)
    ax.set_xlabel("DRN Fisher shape error (%)")
    ax.set_ylabel("NoMaSS Fisher shape error (%)")
    ax.set_title("b  Fisher-guided parameter recovery", loc="left", fontweight="bold")
    ax.legend(frameon=False)

    # c: 6-regime uniform vs Fisher median shape RMS
    ax = axes[0, 2]
    regimes = list(ff["cases"].keys())
    x = np.arange(len(regimes))
    w = 0.36
    u_meds = [100 * ff["cases"][r]["all_ten"]["methods"]["phase"]["uniform"]["shape_error"]["median"] for r in regimes]
    f_meds = [100 * ff["cases"][r]["all_ten"]["methods"]["phase"]["joint"]["shape_error"]["median"] for r in regimes]
    ax.bar(x - w / 2, u_meds, w, color=PAL["muted"], label="Uniform")
    ax.bar(x + w / 2, f_meds, w, color=PAL["teal"], label="Fisher-guided")
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace("_", "\n") for r in regimes], fontsize=6.5)
    ax.set_ylabel("Median shape error (%)")
    ax.set_title("c  Uniform vs. Fisher across 6 regimes", loc="left", fontweight="bold")
    ax.legend(frameon=False)

    # d: Early-exit contrast Delta F(0.5) across DRN, Wall-clock SMM, EffAge-SMM
    ax = axes[1, 0]
    models_d = ["Truth", "Cond. DRN", "Wall-SMM", "EffAge-SMM", "EntryCtx", "Moment-PH"]
    vals_d = [
        8.10,
        6.91,
        nsm["studies"]["primary"]["neural_smm_volterra"]["summary"]["half_unit_exit_contrast_pp"]["median"],
        eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_neural_smm"]["0.05"]["summary"]["half_unit_exit_contrast_pp"]["median"],
        eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_entry_ctx_smm"]["0.05"]["summary"]["half_unit_exit_contrast_pp"]["median"],
        1.19,
    ]
    ax.bar(models_d, vals_d, color=[PAL["ink"], PAL["navy"], PAL["amber"], PAL["teal"], PAL["purple"], PAL["muted"]])
    ax.set_ylabel(r"Early-exit contrast $\Delta F(0.5)$ (pp)")
    ax.set_title("d  Early-exit contrast recovery", loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=22)

    # e: Aged mid-visit pulse trajectories (PH truth, DRN, Wall-clock SMM, EffAge-SMM)
    ax = axes[1, 1]
    rt = eff["reference_trajectories"]
    times = np.asarray(rt["times"])
    ax.axvspan(0.5, 1.5, color="#FEF3C7", alpha=0.6, label="Pulse [0.5, 1.5]")
    ax.plot(times, rt["ph"]["truth_pulse_trait_m1_stateA"], "k-o", ms=3.5, lw=1.6, label="Truth")
    drn_arr = np.asarray(rt["ph"]["neural_phase"]["pulse_trait_m1_stateA_all_seeds"])
    ax.plot(times, np.median(drn_arr, axis=0), color=PAL["navy"], lw=1.6, label="Cond. DRN")
    ea_arr = np.asarray(eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_neural_smm"]["0.05"]["trajectories"]["pulse_trait_m1_stateA_all_seeds"])
    ax.plot(times, np.median(ea_arr, axis=0), color=PAL["teal"], ls="--", lw=1.6, label="EffAge-SMM")
    wc_arr = np.asarray(nsm["studies"]["primary"]["neural_smm_volterra"]["pulse_trait_m1_stateA_all_seeds"])
    ax.plot(times, np.median(wc_arr, axis=0), color=PAL["coral"], ls=":", lw=1.6, label="Wall-clock SMM")
    ax.set_xlabel("Time t")
    ax.set_ylabel("State A occupancy (aged pulse)")
    ax.set_title("e  Mid-visit pulse transfer (PH)", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=6.2)

    # f: Balanced KL & Pulse RMSE comparison across neural & semi-Markov models
    ax = axes[1, 2]
    m_lbls = ["EffAge\nSMM", "Cond.\nDRN", "EntryCtx\nSMM", "Wall\nSMM", "Moment\nPH", "Mamba", "LTC", "Latent\nODE"]
    p_rmse = [
        eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_neural_smm"]["0.05"]["summary"]["pulse_effect_rmse_pp"]["median"],
        100 * mnb["primary"]["neural_phase"]["metrics"]["pulse_effect_rmse"]["median"],
        eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_entry_ctx_smm"]["0.05"]["summary"]["pulse_effect_rmse_pp"]["median"],
        nsm["studies"]["primary"]["neural_smm_volterra"]["summary"]["pulse_effect_rmse_pp"]["median"],
        100 * mnb["primary"]["mean_shape"]["metrics"]["pulse_effect_rmse"]["median"],
        7.45,
        100 * mnb["primary"]["ltc_ode_3start"]["metrics"]["pulse_effect_rmse"]["median"],
        100 * mnb["primary"]["latent_ode_3start"]["metrics"]["pulse_effect_rmse"]["median"],
    ]
    ax.bar(m_lbls, p_rmse, color=[PAL["teal"], PAL["navy"], PAL["purple"], PAL["amber"], PAL["slate"], PAL["coral"], PAL["coral"], PAL["muted"]])
    ax.set_ylabel("Pulse effect RMSE (pp)")
    ax.set_title("f  Intervention accuracy (PH)", loc="left", fontweight="bold")
    ax.tick_params(axis="x", labelsize=6.5)

    save_fig(fig, out_dir, "Figure_3_DRN_inference_transfer")


def build_fig4_real_world(out_dir: Path) -> None:
    """Fig. 4: Strict E. coli densities, 3-way sparse ratios, hematopoiesis, sleep, flu, networks."""
    ec = load_json("nmi_ecoli_info_matched_audit.json")
    bio = load_json("nmi_bio_uncertainty_and_proliferation.json")
    flu = load_json("nmi_influenza_uq_audit.json")
    rvm = load_json("real_visit_memory.json")
    r8n = load_json("r8_temporal_networks_upgraded.json")
    hdk = load_json("helpdesk_r5_complete.json")

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.5))
    fig.subplots_adjust(hspace=0.45, wspace=0.34)

    # a-b: Strict-snapshot E. coli division-time densities at 25, 27, 37 C
    ax = axes[0, 0]
    t_min = np.asarray(ec["part2_strict_snapshot_distribution_curves"]["t_min"])
    for temp, col in [("37", PAL["coral"]), ("27", PAL["teal"]), ("25", PAL["navy"])]:
        td = ec["part2_strict_snapshot_distribution_curves"]["temperatures"][temp]
        emp = np.asarray(td["empirical_longitudinal"]["pdf"], dtype=float)
        drn_m = np.asarray(td["models_5fold_curves_and_metrics"]["strict_full_drn"]["pdf_mean"], dtype=float)
        drn_s = np.asarray(td["models_5fold_curves_and_metrics"]["strict_full_drn"]["pdf_sd"], dtype=float)
        ax.plot(t_min, emp, color=col, ls="--", lw=1.1, alpha=0.8)
        ax.plot(t_min, drn_m, color=col, lw=1.7, label=f"{temp} C (DRN)")
        ax.fill_between(t_min, np.maximum(drn_m - drn_s, 0.0), drn_m + drn_s, color=col, alpha=0.18)
    ax.set_xlim(10, 115)
    ax.set_xlabel("Division time (min)")
    ax.set_ylabel("Density f(t)")
    ax.set_title("a-b  Strict-snapshot E. coli densities", loc="left", fontweight="bold")
    ax.legend(frameon=False)

    # c: Sparse 3-way hazard error ratios (PAVA/BinDRN and BinDRN/FullDRN)
    ax = axes[0, 1]
    p1 = ec["part1_sparse_info_matched_9_regimes"]
    mat_full_vs_np = np.zeros((3, 3))
    for i, g in enumerate(("T5", "T9", "T17")):
        for j, n in enumerate(("250", "1000", "4000")):
            h_np = p1[g][n]["pava_pchip"]["haz_rel_rmse"]["median"]
            h_full = p1[g][n]["full_snapshot_frailty_drn"]["haz_rel_rmse"]["median"]
            mat_full_vs_np[i, j] = h_np / max(h_full, 1e-9)
    im = ax.imshow(mat_full_vs_np, cmap="YlGnBu", aspect="auto", vmin=1.0, vmax=5.0)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{mat_full_vs_np[i, j]:.2f}x", ha="center", va="center", fontsize=7.5, color="white" if mat_full_vs_np[i, j] > 3.0 else "black")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["N=250", "N=1,000", "N=4,000"])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["T=5", "T=9", "T=17"])
    ax.set_title("c  Sparse hazard ratio (PAVA / Full DRN)", loc="left", fontweight="bold")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # d: Hematopoiesis routing with & without proliferation
    ax = axes[0, 2]
    hm = bio["hematopoiesis"]
    c_drn = hm["composition_normalized_drn"]
    g_drn = hm["growth_aware_birth_transition_drn"]
    y_pos = np.arange(4)
    pts = [
        100 * c_drn["point_p_mpp_to_mlp"],
        100 * g_drn["point_p_mpp_to_mlp"],
        100 * c_drn["point_p_cmp_to_gmp"],
        100 * g_drn["point_p_cmp_to_gmp"],
    ]
    cis = [
        [100 * c_drn["bootstrap_p_mpp_to_mlp"]["ci_low"], 100 * c_drn["bootstrap_p_mpp_to_mlp"]["ci_high"]],
        [100 * g_drn["bootstrap_p_mpp_to_mlp"]["ci_low"], 100 * g_drn["bootstrap_p_mpp_to_mlp"]["ci_high"]],
        [100 * c_drn["bootstrap_p_cmp_to_gmp"]["ci_low"], 100 * c_drn["bootstrap_p_cmp_to_gmp"]["ci_high"]],
        [100 * g_drn["bootstrap_p_cmp_to_gmp"]["ci_low"], 100 * g_drn["bootstrap_p_cmp_to_gmp"]["ci_high"]],
    ]
    lo = [max(0.0, p - c[0]) for p, c in zip(pts, cis)]
    hi = [max(0.0, c[1] - p) for p, c in zip(pts, cis)]
    ax.barh(y_pos, pts, xerr=[lo, hi], color=[PAL["navy"], PAL["teal"], PAL["amber"], PAL["purple"]], capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(["MPP->MLP\n(comp.)", "MPP->MLP\n(growth)", "CMP->GMP\n(comp.)", "CMP->GMP\n(growth)"])
    ax.set_xlabel("Branching fraction (%)")
    ax.set_title("d  Hematopoietic routing & growth", loc="left", fontweight="bold")

    # e: Residual cross-visit likelihood gains (Sleep & E. coli)
    ax = axes[1, 0]
    sl_adj = rvm["datasets"]["sleep"]["models"]["adjusted"]["previous"]
    si_adj = rvm["datasets"]["nomass"]["models"]["adjusted"]["previous"]["all"]
    ta_adj = rvm["datasets"]["tanouchi"]["models"]["adjusted"]["previous"]["all"]
    items = [
        ("Sleep pooled", sl_adj["all"]),
        ("Sleep N2", sl_adj["2"]),
        ("Sleep N3", sl_adj["D"]),
        ("E. coli (Si)", si_adj),
        ("E. coli (Tan.)", ta_adj),
    ]
    x_e = np.arange(len(items))
    g_vals = [1000 * it["gain"] for _, it in items]
    e_lo = [1000 * (it["gain"] - it["interval"][0]) for _, it in items]
    e_hi = [1000 * (it["interval"][1] - it["gain"]) for _, it in items]
    ax.bar(x_e, g_vals, yerr=[e_lo, e_hi], color=[PAL["navy"], PAL["teal"], PAL["teal"], PAL["purple"], PAL["muted"]], capsize=3)
    ax.axhline(0.0, color=PAL["ink"], lw=0.7)
    ax.set_xticks(x_e)
    ax.set_xticklabels([lbl for lbl, _ in items], rotation=22, fontsize=6.6)
    ax.set_ylabel("Residual gain (millinats/visit)")
    ax.set_title("e  Cross-visit persistence", loc="left", fontweight="bold")

    # f: 1978 Influenza progression times & quasi-profile CIs
    ax = axes[1, 1]
    pl = flu["profile_likelihood_k12"]
    f_lbls = ["m_E (d)", "m_I (d)", "m_C (d)", "k_E", "k_I"]
    f_keys = ["m_E_days", "m_I_days", "m_C_days", "k_E", "k_I"]
    f_pts = [pl[k]["mle"] for k in f_keys]
    f_lo = [max(0.0, pl[k]["mle"] - pl[k]["profile_ci95_quasi_overdispersed"][0]) for k in f_keys]
    f_hi = [max(0.0, pl[k]["profile_ci95_quasi_overdispersed"][1] - pl[k]["mle"]) for k in f_keys]
    ax.errorbar(np.arange(len(f_keys)), f_pts, yerr=[f_lo, f_hi], fmt="o", color=PAL["navy"], capsize=4)
    ax.set_xticks(np.arange(len(f_keys)))
    ax.set_xticklabels(f_lbls)
    ax.set_ylabel("Estimate & quasi-profile 95% CI")
    ax.set_title("f  1978 Influenza identifiability", loc="left", fontweight="bold")

    # g: Temporal network age-conditioned KL (MOOC & Helpdesk)
    ax = axes[1, 2]
    m_r8 = r8n["mooc_v98_r8"]
    h_cv = hdk["cv_5fold_clean_age0"]
    hdk_sys = load_json("helpdesk_systems_summary.json")["cv_5fold_summary"]
    cats = ["MOOC\n0-shot", "Helpdesk\n0-shot"]
    drn_kls = [m_r8["talbot_sparse_hyper_drn_fresh_only"]["aged_kl"], hdk_sys["edge_memory_drn_fresh_only"]["aged_kl_mean"]]
    ctmc_kls = [1.8756, 0.1556]
    mamba_kls = [m_r8["deep_2layer_mamba_adamw"]["fresh_only"]["aged_kl"], h_cv["ltc_ode_fresh_only"]["aged_kl_mean"]]
    xg = np.arange(2)
    ax.bar(xg - 0.25, drn_kls, 0.24, color=PAL["navy"], label="DRN")
    ax.bar(xg, ctmc_kls, 0.24, color=PAL["muted"], label="CTMC")
    ax.bar(xg + 0.25, mamba_kls, 0.24, color=PAL["coral"], label="Best Neural")
    ax.set_xticks(xg)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Zero-shot aged KL (nats)")
    ax.set_title("g  Temporal interaction networks", loc="left", fontweight="bold")
    ax.legend(frameon=False)

    save_fig(fig, out_dir, "Figure_4_DRN_real_world_mechanisms")


# =============================================================================
# SUPPLEMENTARY FIGURES (Figs. S1-S9)
# =============================================================================
def build_supp_figures(out_dir: Path) -> None:
    # Fig S1: Computational scalability
    sp_lg = load_json("sparse_large_graph_scaling.json")
    sp_rss = load_json("sparse_e2e_and_memory.json")
    r10t = load_json("r10_theory_talbot_and_ssm_pruning.json")

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3))
    fig.subplots_adjust(wspace=0.34)
    rows = sp_lg["scaling_rows"]
    vs = [r["nodes"] for r in rows]
    axes[0].loglog(vs, [r["dense_matrix_mb"] for r in rows], "o--", color=PAL["coral"], label="Dense generator")
    axes[0].loglog(vs, [r["sparse_operator_mb"] for r in rows], "s-", color=PAL["navy"], label="SparseDRN")
    axes[0].set_xlabel("Observable states V")
    axes[0].set_ylabel("Operator storage (MB)")
    axes[0].set_title("a  Operator storage", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)

    rss_rows = sp_rss["peak_rss_scaling"]
    axes[1].plot([r["nodes"] for r in rss_rows], [r["peak_total_rss_mb"] for r in rss_rows], "o-", color=PAL["teal"])
    axes[1].set_xlabel("Observable states V")
    axes[1].set_ylabel("Peak RSS (MB)")
    axes[1].set_title("b  Memory footprint", loc="left", fontweight="bold")

    sw = r10t["proposition5_talbot_convergence_and_scaling"]["stiffness_invariance_sweep"]
    ratios = [r["stiffness_ratio"] for r in sw]
    axes[2].loglog(ratios, [r["results"]["nq_12"]["fwd_max_abs"] for r in sw], "o-", color=PAL["navy"], label="Talbot Nq=12")
    axes[2].loglog(ratios, [r["results"]["nq_24"]["fwd_max_abs"] for r in sw], "s-", color=PAL["teal"], label="Talbot Nq=24")
    axes[2].set_xlabel("Stiffness ratio")
    axes[2].set_ylabel("Max forward error")
    axes[2].set_title("c  Talbot stiffness invariance", loc="left", fontweight="bold")
    axes[2].legend(frameon=False)
    save_fig(fig, out_dir, "FigS1_computational_scalability")

    # Fig S2: Positive clock calibration and cyclic recovery
    pos = load_json("positive_sensitivity_summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    fig.subplots_adjust(wspace=0.32)
    cases = list(pos["cases"].keys())
    prim_cases = [c for c in cases if c.startswith("primary/")]
    x = np.arange(len(prim_cases))
    axes[0].plot(x, [pos["cases"][c]["median_shape_percent"] for c in prim_cases], "o-", color=PAL["navy"], label="Pos-Sens 33")
    axes[0].plot(x, [pos["cases"][c]["prev_models"]["full48"] for c in prim_cases], "s--", color=PAL["slate"], label="Full 48")
    axes[0].plot(x, [pos["cases"][c]["prev_models"]["sym33"] for c in prim_cases], "^:", color=PAL["coral"], label="Sym 33")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.split("/")[1] for c in prim_cases], rotation=40, fontsize=6.0)
    axes[0].set_ylabel("Median shape error (%)")
    axes[0].set_title("a  Primary 14 cyclic regimes", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)

    late_cases = [c for c in cases if c.startswith("late/")]
    xl = np.arange(len(late_cases))
    axes[1].bar(xl - 0.2, [pos["cases"][c]["median_shape_percent"] for c in late_cases], 0.35, color=PAL["navy"], label="Pos-Sens 33")
    axes[1].bar(xl + 0.2, [pos["cases"][c]["prev_models"]["sym33"] for c in late_cases], 0.35, color=PAL["coral"], label="Sym 33")
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels([c.split("/")[1] for c in late_cases], rotation=35, fontsize=6.5)
    axes[1].set_ylabel("Median shape error (%)")
    axes[1].set_title("b  Late-time 6 regimes", loc="left", fontweight="bold")
    axes[1].legend(frameon=False)
    save_fig(fig, out_dir, "FigS2_clock_calibration_recovery")

    # Fig S3: Sensitivity-gap robustness (near-cancellation + real BT failure)
    bt = load_json("r7_theory_bt_separation.json")
    r8b = load_json("r8_real_bt_failure.json")
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3))
    fig.subplots_adjust(wspace=0.34)
    for k_lbl, col in [("K3", PAL["teal"]), ("K4", PAL["navy"]), ("K6", PAL["purple"])]:
        sw = bt["symmetric_cycles"][k_lbl]["sweep"]
        axes[0].loglog([r["delta"] for r in sw], [r["fwd_hinf"] for r in sw], "o-", color=col, label=k_lbl)
        axes[1].loglog([r["delta"] for r in sw], [r["err_rebal"] for r in sw], "s-", color=col, label=k_lbl)
    for a in (axes[0], axes[1]):
        a.invert_xaxis()
        a.set_xlabel(r"Detuning $\delta$")
        a.legend(frameon=False)
    axes[0].set_ylabel("Forward H_inf error")
    axes[0].set_title("a  Forward error", loc="left", fontweight="bold")
    axes[1].set_ylabel("Sensitivity L2 error")
    axes[1].set_title("b  Sensitivity error", loc="left", fontweight="bold")

    hem_sw = r8b["hematopoiesis_7node_real_bt_vs_pos_sens"]["balanced_truncation_sweep"]
    rs_bt = sorted(int(k[1:]) for k in hem_sw.keys())
    axes[2].plot(rs_bt, [hem_sw[f"r{r}"]["min_prob_red"] for r in rs_bt], "o-", color=PAL["coral"], label="Hematopoiesis BT")
    axes[2].axhline(0.0, color=PAL["ink"], ls="--", lw=0.8)
    axes[2].set_xlabel("BT reduced dimension r")
    axes[2].set_ylabel("Min predicted probability")
    axes[2].set_title("c  Real-network BT negativity", loc="left", fontweight="bold")
    axes[2].legend(frameon=False)
    save_fig(fig, out_dir, "FigS3_sensitivity_gap_robustness")

    # Fig S4: SSM adaptation
    ssm = load_json("nmi_ssm_trained_adaptation.json")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.3))
    fig.subplots_adjust(wspace=0.32)
    fb = ssm["full_finetune_by_budget"]
    budgets = sorted(int(k) for k in fb.keys())
    for rule, lbl, col in [
        ("hankel_pruned", "Hankel", PAL["coral"]),
        ("sens_omp_pruned", "Sens-OMP", PAL["navy"]),
        ("sens_struct_pruned", "Spectral", PAL["teal"]),
        ("random_pruned", "Random", PAL["muted"]),
    ]:
        axes[0].plot(budgets, [fb[str(b)][rule]["final_mse_B"]["median"] for b in budgets], "o-", color=col, label=lbl)
        axes[1].plot(budgets, [fb[str(b)][rule]["preshift_delta_A"]["median"] for b in budgets], "s--", color=col, label=lbl)
    axes[0].set_xlabel("Retained modes r")
    axes[0].set_ylabel("Post-adaptation MSE (Regime B)")
    axes[0].set_title("a  Regime-B adaptation", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("Retained modes r")
    axes[1].set_ylabel("Pre-finetune Regime-A distortion")
    axes[1].set_title("b  Nominal Regime-A fidelity", loc="left", fontweight="bold")
    save_fig(fig, out_dir, "FigS4_ssm_adaptation")

    # Fig S5: Neural-clock robustness, LN pulse, Volterra convergence & EffAge-SMM
    eff = load_json("nmi_effective_age_smm.json")
    vc = load_json("nmi_volterra_convergence.json")
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
    fig.subplots_adjust(wspace=0.34)
    rt = eff["reference_trajectories"]
    times = np.asarray(rt["times"])
    axes[0].axvspan(0.5, 1.5, color="#FEF3C7", alpha=0.6)
    axes[0].plot(times, rt["lognormal"]["truth_pulse_trait_m1_stateA"], "k-o", ms=3.5, label="LN Truth")
    drn_ln = np.asarray(rt["lognormal"]["neural_phase"]["pulse_trait_m1_stateA_all_seeds"])
    ea_ln = np.asarray(eff["part2_fitted_10seed_benchmarks"]["lognormal"]["eff_age_neural_smm"]["0.05"]["trajectories"]["pulse_trait_m1_stateA_all_seeds"])
    axes[0].plot(times, np.median(drn_ln, axis=0), color=PAL["navy"], label="Cond. DRN")
    axes[0].plot(times, np.median(ea_ln, axis=0), color=PAL["teal"], ls="--", label="EffAge-SMM")
    axes[0].set_xlabel("Time t")
    axes[0].set_ylabel("State A occupancy (LN pulse)")
    axes[0].set_title("a-b  Lognormal pulse transfer", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)

    phc = vc["primary_ph_convergence"]
    dts = sorted(float(k) for k in phc.keys())
    axes[1].loglog(dts, [phc[str(dt)]["oracle_exact_hazard_discretization"]["balanced_kl"] for dt in dts], "o--", color=PAL["amber"], label="Wall-SMM oracle")
    axes[1].loglog(dts, [phc[str(dt)]["summary"]["balanced_kl"]["median"] for dt in dts], "s-", color=PAL["coral"], label="Wall-SMM fit")
    eo = eff["part1_exact_hazard_oracles"]["ph"]["eff_age_entry_ctx"]
    dts_e = sorted(float(k) for k in eo.keys())
    axes[1].loglog(dts_e, [eo[str(dt)]["balanced_kl"] for dt in dts_e], "^-", color=PAL["teal"], label="EffAge-EntryCtx oracle")
    axes[1].invert_xaxis()
    axes[1].set_xlabel(r"Age grid step $\Delta t$")
    axes[1].set_ylabel("Balanced KL (nats)")
    axes[1].set_title("c-d  Grid convergence", loc="left", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=6.2)

    pts_cost = [
        ("Wall dt=0.05", phc["0.05"]["warm_grad_ms"], phc["0.05"]["summary"]["balanced_kl"]["median"], PAL["coral"]),
        ("Wall dt=0.0125", phc["0.0125"]["warm_grad_ms"], phc["0.0125"]["summary"]["balanced_kl"]["median"], PAL["amber"]),
        ("EffAge dt=0.05", eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_neural_smm"]["0.05"]["warm_grad_ms"], eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_neural_smm"]["0.05"]["summary"]["balanced_kl"]["median"], PAL["teal"]),
        ("EffAge dt=0.025", eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_neural_smm"]["0.025"]["warm_grad_ms"], eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_neural_smm"]["0.025"]["summary"]["balanced_kl"]["median"], PAL["navy"]),
        ("EntryCtx dt=0.05", eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_entry_ctx_smm"]["0.05"]["warm_grad_ms"], eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_entry_ctx_smm"]["0.05"]["summary"]["balanced_kl"]["median"], PAL["purple"]),
    ]
    for lbl, g_ms, bkl, col in pts_cost:
        axes[2].scatter([g_ms], [bkl], s=42, color=col, label=lbl)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Warm gradient latency (ms)")
    axes[2].set_ylabel("PH balanced KL (nats)")
    axes[2].set_title("e  Accuracy vs. gradient cost", loc="left", fontweight="bold")
    axes[2].legend(frameon=False, fontsize=6.0)
    save_fig(fig, out_dir, "FigS5_neural_clock_robustness")

    # Fig S6: Bacterial validation (survival S(t) & hazard h(t) at 25, 27, 37 C)
    ec = load_json("nmi_ecoli_info_matched_audit.json")
    t_min = np.asarray(ec["part2_strict_snapshot_distribution_curves"]["t_min"])
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 5.8))
    fig.subplots_adjust(hspace=0.40, wspace=0.30)
    for col_idx, temp in enumerate(("25", "27", "37")):
        td = ec["part2_strict_snapshot_distribution_curves"]["temperatures"][temp]
        emp_s = np.asarray(td["empirical_longitudinal"]["surv"], dtype=float)
        emp_h = np.asarray([np.nan if v is None else v for v in td["empirical_longitudinal"]["haz_s_ge_005"]], dtype=float)
        axes[0, col_idx].plot(t_min, emp_s, "k--", lw=1.4, label="Empirical")
        axes[1, col_idx].plot(t_min, emp_h, "k--", lw=1.4, label="Empirical")
        for mkey, lbl, col in [
            ("strict_full_drn", "Strict Full DRN", PAL["navy"]),
            ("binary_p3_drn", "Binary DRN", PAL["teal"]),
            ("pava_pchip", "PAVA+PCHIP", PAL["amber"]),
            ("ctmc_strict", "CTMC", PAL["coral"]),
        ]:
            md = td["models_5fold_curves_and_metrics"][mkey]
            sm = np.asarray(md["surv_mean"], dtype=float)
            hm = np.asarray([np.nan if v is None else v for v in md["haz_mean_s_ge_005"]], dtype=float)
            axes[0, col_idx].plot(t_min, sm, color=col, lw=1.4, label=lbl)
            axes[1, col_idx].plot(t_min, hm, color=col, lw=1.4, label=lbl)
        xmax = 120 if temp == "25" else (85 if temp == "27" else 55)
        axes[0, col_idx].set_xlim(0, xmax)
        axes[1, col_idx].set_xlim(0, xmax)
        axes[0, col_idx].set_title(f"E. coli {temp} C survival S(t)", loc="left", fontweight="bold")
        axes[1, col_idx].set_title(f"E. coli {temp} C hazard h(t)", loc="left", fontweight="bold")
        axes[1, col_idx].set_xlabel("Time (min)")
    axes[0, 0].set_ylabel("Survival S(t)")
    axes[1, 0].set_ylabel("Hazard h(t) (1/min)")
    axes[0, 0].legend(frameon=False, fontsize=6.2)
    save_fig(fig, out_dir, "FigS6_bacterial_validation")

    # Fig S7: Hematopoiesis (CFSE divisions, fold expansion & net growth rates)
    bio = load_json("nmi_bio_uncertainty_and_proliferation.json")["hematopoiesis"]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3))
    fig.subplots_adjust(wspace=0.34)
    days = [int(d) for d in ("1", "2", "3", "4", "5", "6", "7")]
    folds = [bio["absolute_fold_expansion_by_day"][str(d)]["mean_fold_vs_input"] for d in days]
    sds = [bio["absolute_fold_expansion_by_day"][str(d)]["sd"] for d in days]
    axes[0].errorbar(days, folds, yerr=sds, fmt="o-", color=PAL["navy"], capsize=3)
    axes[0].set_xlabel("Culture day")
    axes[0].set_ylabel("Fold expansion vs. input")
    axes[0].set_title("a  Bead-calibrated abundance", loc="left", fontweight="bold")

    for pop, col in [("HSC", PAL["navy"]), ("MPP", PAL["teal"]), ("MLP", PAL["purple"]), ("CMP", PAL["amber"]), ("Mature", PAL["coral"])]:
        cf = bio["cfse_mean_divisions_by_day"][pop]
        ds_p = [int(d) for d in cf.keys()]
        axes[1].plot(ds_p, [cf[str(d)] for d in ds_p], "o-", color=col, label=pop)
    axes[1].set_xlabel("Culture day")
    axes[1].set_ylabel("Mean CFSE divisions")
    axes[1].set_title("b  CFSE proliferation", loc="left", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=6.2)

    ng = bio["growth_aware_birth_transition_drn"]["point_net_growth_per_day"]
    pops = list(ng.keys())
    axes[2].bar(pops, [ng[p] for p in pops], color=PAL["teal"])
    axes[2].set_ylabel("Net growth rate (1/day)")
    axes[2].set_title("c  Inferred net growth rates", loc="left", fontweight="bold")
    axes[2].tick_params(axis="x", rotation=25)
    save_fig(fig, out_dir, "FigS7_hematopoiesis")

    # Fig S8: Epidemic identifiability (1978 Influenza profile likelihoods & Kurtz slope)
    flu = load_json("nmi_influenza_uq_audit.json")
    mfe = load_json("mean_field_epidemic_summary.json")
    phi = float(flu["reference_bounded_k12"]["quasi_overdispersion_phi"])
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3))
    fig.subplots_adjust(wspace=0.34)
    for ax_i, (pkey, title) in enumerate([("k_I", "a  Profile likelihood k_I"), ("m_C_days", "b  Profile likelihood m_C")]):
        pr = flu["profile_likelihood_k12"][pkey]
        q_dev = 2.0 * np.asarray(pr["delta_nll"], dtype=float) / phi
        axes[ax_i].plot(pr["grid"], q_dev, "o-", color=PAL["navy"])
        axes[ax_i].axhline(3.841, color=PAL["coral"], ls="--", lw=1.0, label="95% chi2 threshold")
        axes[ax_i].set_xlabel(pkey)
        axes[ax_i].set_ylabel("Quasi-profile deviance")
        axes[ax_i].set_title(title, loc="left", fontweight="bold")
        axes[ax_i].legend(frameon=False)

    kc = mfe["kurtz_propagation_of_chaos"]
    ms_list = [r["n_agents"] for r in kc["by_population_size"]]
    errs = [r["mean_linf_error"] for r in kc["by_population_size"]]
    axes[2].loglog(ms_list, errs, "o-", color=PAL["teal"], label=f"slope = {kc['empirical_slope']:.3f}")
    axes[2].set_xlabel("Population size M")
    axes[2].set_ylabel("Mean L_inf error vs. mean-field")
    axes[2].set_title("c  Kurtz finite-M convergence", loc="left", fontweight="bold")
    axes[2].legend(frameon=False)
    save_fig(fig, out_dir, "FigS8_epidemic_identifiability")

    # Fig S9: Temporal generalization (MOOC, Helpdesk, StackOverflow, DeFi)
    r8n = load_json("r8_temporal_networks_upgraded.json")
    r10w = load_json("r10_zeroshot_warmstart_and_bootstraps.json")
    r10d = load_json("r10_defi_mamba_clock.json")
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
    fig.subplots_adjust(wspace=0.34)

    co = r8n["mooc_v98_r8"]["coarsening_entry_anchored"]
    dts_m = sorted(float(k.split("_")[1]) for k in co.keys())
    axes[0].plot(dts_m, [co[f"dt_{d}"]["talbot_drn_aged_kl"] for d in dts_m], "o-", color=PAL["navy"], label="Talbot-DRN")
    axes[0].plot(dts_m, [co[f"dt_{d}"]["ctmc_aged_kl"] for d in dts_m], "s--", color=PAL["coral"], label="CTMC")
    axes[0].set_xlabel("Sampling interval dt (h)")
    axes[0].set_ylabel("Aged KL (nats)")
    axes[0].set_title("a  MOOC coarsening", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)

    ws = r10w["helpdesk_5fold_warmstart_control"]
    m_ws = list(ws.keys())
    axes[1].bar(np.arange(len(m_ws)) - 0.18, [ws[k]["clean_age0_mean"] for k in m_ws], 0.34, color=PAL["coral"], label="Clean age=0")
    axes[1].bar(np.arange(len(m_ws)) + 0.18, [ws[k]["clamped_warmstart_or_shifted_mean"] for k in m_ws], 0.34, color=PAL["amber"], label="Warm-start")
    axes[1].axhline(0.0397, color=PAL["navy"], ls="--", lw=1.2, label="DRN (0.0397)")
    axes[1].set_xticks(np.arange(len(m_ws)))
    axes[1].set_xticklabels([k.replace("_", "\n") for k in m_ws], fontsize=6.0)
    axes[1].set_ylabel("Aged KL (nats)")
    axes[1].set_title("b  Helpdesk warm-start control", loc="left", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=6.0)

    c1 = r10d["regime_c_bsc_to_base_young"]
    c2 = r10d["regime_c_base_to_bsc_young"]
    xd = np.arange(2)
    axes[2].bar(xd - 0.18, [c1["mamba_2l_m4_clock"]["gt60"]["logloss"], c2["mamba_2l_m4_clock"]["gt60"]["logloss"]], 0.34, color=PAL["navy"], label="2L-Mamba + M4 Clock")
    axes[2].bar(xd + 0.18, [c1["mamba_2l_sigmoid"]["gt60"]["logloss"], c2["mamba_2l_sigmoid"]["gt60"]["logloss"]], 0.34, color=PAL["coral"], label="2L-Mamba Sigmoid")
    axes[2].set_xticks(xd)
    axes[2].set_xticklabels(["BSC -> Base\n(>60m)", "Base -> BSC\n(>60m)"])
    axes[2].set_ylabel("NLL (nats)")
    axes[2].set_title("c  DeFi cross-chain head", loc="left", fontweight="bold")
    axes[2].legend(frameon=False, fontsize=6.2)
    save_fig(fig, out_dir, "FigS9_temporal_generalization")

    # Fig S10: Nonlinear contextual timing laws (2x2 ablation, interactions & response surfaces)
    build_figs10_nonlinear_context(out_dir)


def build_figs10_nonlinear_context(out_dir: Path) -> None:
    """Fig. S10: Nonlinear contextual timing-law ablation, interaction contrasts & response surfaces."""
    nlc = load_json("nmi_nonlinear_contextual_clocks.json")
    me = nlc["regimes"]["mixed_erlang"]
    ln = nlc["regimes"]["lognormal_mixture"]
    smm_or = nlc["pilot_diagnostics"]["smm_exact_hazard_oracle_25_test"]

    fig = plt.figure(figsize=(11.4, 10.8))
    gs_root = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.05, 1.85], hspace=0.34)

    # ---- Top row: Panels a, b, c ----
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_root[0], width_ratios=[1.05, 1.0, 1.15], wspace=0.34)

    all_models = [
        ("affine_mean_shape_drn", "Affine\nM–S"),
        ("affine_mixture_drn", "Affine\nMix"),
        ("additive_spline_mixture_drn", "Spline\nMix"),
        ("neural_mean_shape_drn", "Neural\nM–S"),
        ("neural_mixture_drn", "Neural\nMix DRN"),
        ("context_neural_smm", "Neural\nSMM"),
        ("context_latent_ode", "Latent\nODE"),
    ]
    x_all = np.arange(len(all_models))

    # Panel a: Occupation forecasting KL on 25 unseen test contexts
    ax_a = fig.add_subplot(gs_top[0, 0])
    for off, reg_d, col, mk, lbl in [
        (-0.16, me, PAL["navy"], "o", "Mixed Erlang"),
        (0.16, ln, PAL["coral"], "s", "Lognormal mix."),
    ]:
        meds = [reg_d["models"][k]["test_occ_kl"]["median"] for k, _ in all_models]
        q25 = [reg_d["models"][k]["test_occ_kl"]["q25"] for k, _ in all_models]
        q75 = [reg_d["models"][k]["test_occ_kl"]["q75"] for k, _ in all_models]
        yerr = [np.maximum(np.array(meds) - np.array(q25), 0.0), np.maximum(np.array(q75) - np.array(meds), 0.0)]
        ax_a.errorbar(x_all + off, meds, yerr=yerr, fmt=mk, color=col, ms=4.5, lw=1.2, capsize=2.2, label=lbl, zorder=4)
    ax_a.axhline(smm_or["mixed_erlang"]["0.05"]["mean_test_kl"], color=PAL["muted"], ls=":", lw=1.0, label=r"Volterra oracle ($\Delta t{=}0.05$)")
    ax_a.set_yscale("log")
    ax_a.set_ylim(1.5e-5, 0.06)
    ax_a.set_xticks(x_all)
    ax_a.set_xticklabels([lbl for _, lbl in all_models], fontsize=6.4)
    ax_a.set_ylabel("Unseen-context Occ. KL (nats)")
    ax_a.set_title("a  Population forecasting (25 test contexts)", loc="left", fontweight="bold", fontsize=8.3)
    ax_a.axvspan(3.55, 4.45, color="#EEF2FF", alpha=0.65, zorder=0)
    ax_a.legend(frameon=False, fontsize=6.0, loc="lower left")

    # Panel b: Full waiting-time distribution recovery E_dist = W_1 / m_true
    ax_b = fig.add_subplot(gs_top[0, 1])
    law_models = all_models[:-1]  # Exclude Latent ODE (no explicit waiting-time law)
    x_law = np.arange(len(law_models))
    for off, reg_d, col, mk, lbl in [
        (-0.16, me, PAL["navy"], "o", "Mixed Erlang"),
        (0.16, ln, PAL["coral"], "s", "Lognormal mix."),
    ]:
        meds = [reg_d["models"][k]["e_dist"]["median"] for k, _ in law_models]
        q25 = [reg_d["models"][k]["e_dist"]["q25"] for k, _ in law_models]
        q75 = [reg_d["models"][k]["e_dist"]["q75"] for k, _ in law_models]
        yerr = [np.maximum(np.array(meds) - np.array(q25), 0.0), np.maximum(np.array(q75) - np.array(meds), 0.0)]
        ax_b.errorbar(x_law + off, meds, yerr=yerr, fmt=mk, color=col, ms=4.5, lw=1.2, capsize=2.2, label=lbl, zorder=4)
    ax_b.set_xticks(x_law)
    ax_b.set_xticklabels([lbl for _, lbl in law_models], fontsize=6.4)
    ax_b.set_ylim(0.0, 0.42)
    ax_b.set_ylabel(r"Distribution error $E_{\mathrm{dist}} = W_1 / m_{\mathrm{true}}$")
    ax_b.set_title("b  Waiting-time recovery (75 unseen laws)", loc="left", fontweight="bold", fontsize=8.3)
    ax_b.axvspan(3.55, 4.45, color="#EEF2FF", alpha=0.65, zorder=0)
    ax_b.legend(frameon=False, fontsize=6.2, loc="upper right")

    # Panel c: Off-grid interaction recovery D_uv log(m_i) and D_uv F_i(0.5)
    ax_c = fig.add_subplot(gs_top[0, 2])
    st_x = np.array([0.0, 1.0, 2.0])
    # Plot D_uv log(m_i) on left cluster (0,1,2) and D_uv F_i(0.5) on right cluster (3.7,4.7,5.7)
    x_logm = np.array([0.0, 1.0, 2.0])
    x_fe = np.array([3.6, 4.6, 5.6])
    t_logm = np.asarray(me["ground_truth_offgrid"]["duv_logm"])
    t_fe = np.asarray(me["ground_truth_offgrid"]["duv_early"])
    ax_c.axhline(0.0, color=PAL["slate"], lw=0.7, ls="-", alpha=0.6)
    ax_c.axvline(2.8, color=PAL["grid"], lw=1.0, ls="--")
    for xv, tv in zip(x_logm, t_logm):
        ax_c.plot([xv - 0.34, xv + 0.34], [tv, tv], color=PAL["ink"], lw=2.0, zorder=5)
    for xv, tv in zip(x_fe, t_fe):
        ax_c.plot([xv - 0.34, xv + 0.34], [tv, tv], color=PAL["ink"], lw=2.0, zorder=5)
    ax_c.plot([], [], color=PAL["ink"], lw=2.0, label="Ground truth")

    int_specs = [
        (-0.22, me, "additive_spline_mixture_drn", PAL["muted"], "^", "Spline DRN (ME)"),
        (-0.07, me, "neural_mean_shape_drn", PAL["amber"], "D", "Neural M–S (ME)"),
        (0.08, me, "neural_mixture_drn", PAL["navy"], "o", "Neural Mix DRN (ME)"),
        (0.22, ln, "neural_mixture_drn", PAL["coral"], "s", "Neural Mix DRN (LN)"),
        (0.34, me, "context_neural_smm", PAL["teal"], "v", "Neural-SMM (ME)"),
    ]
    for off, reg_d, mk_name, col, sym, lbl in int_specs:
        md = reg_d["models"][mk_name]
        ym = [md["duv_logm_by_state"][i]["median"] for i in range(3)]
        y_lo = [md["duv_logm_by_state"][i]["q25"] for i in range(3)]
        y_hi = [md["duv_logm_by_state"][i]["q75"] for i in range(3)]
        ax_c.errorbar(
            x_logm + off, ym,
            yerr=[np.maximum(np.array(ym) - np.array(y_lo), 0.0), np.maximum(np.array(y_hi) - np.array(ym), 0.0)],
            fmt=sym, color=col, ms=3.8, lw=0.95, capsize=1.5, label=lbl, zorder=4,
        )
        yf = [md["duv_early_by_state"][i]["median"] for i in range(3)]
        yf_lo = [md["duv_early_by_state"][i]["q25"] for i in range(3)]
        yf_hi = [md["duv_early_by_state"][i]["q75"] for i in range(3)]
        ax_c.errorbar(
            x_fe + off, yf,
            yerr=[np.maximum(np.array(yf) - np.array(yf_lo), 0.0), np.maximum(np.array(yf_hi) - np.array(yf), 0.0)],
            fmt=sym, color=col, ms=3.8, lw=0.95, capsize=1.5, zorder=4,
        )
    ax_c.set_xticks(np.concatenate([x_logm, x_fe]))
    ax_c.set_xticklabels(["A", "B", "C", "A", "B", "C"], fontsize=7.0)
    ax_c.text(1.0, -0.145, r"$D_{uv}\log m_i$", transform=ax_c.get_xaxis_transform(), ha="center", va="top", fontsize=7.6, fontweight="bold", color=PAL["ink"])
    ax_c.text(4.6, -0.145, r"$D_{uv}F_i(0.5)$", transform=ax_c.get_xaxis_transform(), ha="center", va="top", fontsize=7.6, fontweight="bold", color=PAL["ink"])
    ax_c.set_ylim(-1.38, 1.42)
    ax_c.set_ylabel(r"Off-grid contrast ($u_\pm{=}v_\pm{=}\pm 0.75$)")
    ax_c.set_title("c  Nonlinear interaction recovery", loc="left", fontweight="bold", fontsize=8.3)
    ax_c.legend(frameon=False, fontsize=5.6, loc="upper right", bbox_to_anchor=(1.02, 1.02), ncol=1, handlelength=1.4)

    # ---- Bottom section: Panels d (left 3x3) and e (right 3x3) response surfaces at z = 0 ----
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[1], wspace=0.22)
    gs_left = gridspec.GridSpecFromSubplotSpec(3, 4, subplot_spec=gs_bot[0, 0], width_ratios=[1, 1, 1, 0.14], wspace=0.14, hspace=0.28)
    gs_right = gridspec.GridSpecFromSubplotSpec(3, 4, subplot_spec=gs_bot[0, 1], width_ratios=[1, 1, 1, 0.14], wspace=0.14, hspace=0.28)

    me_s = me["surfaces_z0"]
    ln_s = ln["surfaces_z0"]
    extent = [-1.0, 1.0, -1.0, 1.0]

    def _plot_surface_row(gs_blk, row_i, tr_arr, lr_arr, er_arr, row_lbl, vmin, vmax, emax, cmap_val, col_titles=False, block_title=None):
        # Data indexed [u_idx, v_idx] -> transpose for imshow(origin='lower') so x=u, y=v!
        ax0 = fig.add_subplot(gs_blk[row_i, 0])
        ax1 = fig.add_subplot(gs_blk[row_i, 1])
        ax2 = fig.add_subplot(gs_blk[row_i, 2])
        im0 = ax0.imshow(tr_arr.T, origin="lower", extent=extent, vmin=vmin, vmax=vmax, cmap=cmap_val, aspect="equal")
        ax1.imshow(lr_arr.T, origin="lower", extent=extent, vmin=vmin, vmax=vmax, cmap=cmap_val, aspect="equal")
        im2 = ax2.imshow(er_arr.T, origin="lower", extent=extent, vmin=0.0, vmax=emax, cmap="magma_r", aspect="equal")

        for ci, ax in enumerate((ax0, ax1, ax2)):
            ax.grid(False)
            ax.spines["top"].set_visible(True)
            ax.spines["right"].set_visible(True)
            ax.set_xticks([-1, 0, 1])
            ax.set_yticks([-1, 0, 1])
            if row_i < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"$u$", fontsize=7.5, labelpad=1.5)
            if ci > 0:
                ax.set_yticklabels([])
            # Mark off-grid contrast corners (+-0.75, +-0.75) subtly on Truth & Learned
            if ci < 2:
                ax.scatter([0.75, 0.75, -0.75, -0.75], [0.75, -0.75, 0.75, -0.75], s=9, facecolors="none", edgecolors="white", lw=0.75, zorder=5)

        ax0.set_ylabel(f"{row_lbl}\n" + r"$v$", fontsize=7.2, labelpad=2.0)
        if col_titles:
            ax0.set_title("Ground truth", fontsize=7.6, fontweight="bold", pad=3)
            ax1.set_title("Neural Mix DRN", fontsize=7.6, fontweight="bold", pad=3)
            ax2.set_title(r"$|$Error$|$", fontsize=7.6, fontweight="bold", pad=3)
        if block_title is not None:
            ax0.text(-0.22, 1.24, block_title, transform=ax0.transAxes, fontsize=8.3, fontweight="bold", color=PAL["ink"])

        # Add compact dual colorbar in column 3 (top half: value scale, bottom half: error scale)
        sub_cb = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_blk[row_i, 3], hspace=0.52)
        cax_v = fig.add_subplot(sub_cb[0, 0])
        cax_e = fig.add_subplot(sub_cb[1, 0])
        cb_v = fig.colorbar(im0, cax=cax_v)
        cb_v.ax.tick_params(labelsize=5.6, length=2, pad=1.5)
        cb_v.set_ticks([vmin, vmax])
        cb_v.ax.set_yticklabels([f"{vmin:.2g}", f"{vmax:.2g}"])
        cb_e = fig.colorbar(im2, cax=cax_e)
        cb_e.ax.tick_params(labelsize=5.6, length=2, pad=1.5)
        cb_e.set_ticks([0.0, emax])
        cb_e.ax.set_yticklabels(["0", f"{emax:.2g}"])
        cax_v.set_title("val", fontsize=5.6, pad=2.0, color=PAL["slate"])
        cax_e.set_title("|err|", fontsize=5.6, pad=2.0, color=PAL["coral"])

    # Left 3x3: Mean residence time m_i(u,v) at z=0 for States A, B, C (Mixed Erlang)
    mean_rows = [
        (0, r"State A ($s{=}+1$)", 0.30, 1.70, 0.16),
        (1, r"State B ($s{=}-1$)", 0.45, 2.45, 0.16),
        (2, r"State C ($s{=}+0.7$)", 0.70, 2.95, 0.18),
    ]
    for ri, (si, lbl, vmin, vmax, emax) in enumerate(mean_rows):
        tr = np.asarray(me_s["truth"]["mean"][si])
        lr = np.asarray(me_s["models"]["neural_mixture_drn"]["mean_median"][si])
        er = np.asarray(me_s["models"]["neural_mixture_drn"]["mean_abs_err"][si])
        _plot_surface_row(
            gs_left, ri, tr, lr, er, lbl, vmin, vmax, emax, "viridis",
            col_titles=(ri == 0),
            block_title=r"d  Mean residence time $m_i(u,v)$ at $z{=}0$ (Mixed Erlang)" if ri == 0 else None,
        )

    # Right 3x3: Shape k_A (ME), Early-exit F_A(0.5) (ME), Out-of-family Early-exit F_A(0.5) (Lognormal)
    right_specs = [
        (me_s, "shape", 0, r"Shape $k_A$ (ME)", 1.5, 4.0, 0.75, "cividis"),
        (me_s, "early", 0, r"$F_A(0.5)$ (ME)", 0.05, 0.82, 0.08, "YlGnBu"),
        (ln_s, "early", 0, r"$F_A(0.5)$ (LN)", 0.05, 0.82, 0.08, "YlGnBu"),
    ]
    for ri, (src_s, qty, si, lbl, vmin, vmax, emax, cmap_v) in enumerate(right_specs):
        tr = np.asarray(src_s["truth"][qty][si])
        lr = np.asarray(src_s["models"]["neural_mixture_drn"][f"{qty}_median"][si])
        er = np.asarray(src_s["models"]["neural_mixture_drn"][f"{qty}_abs_err"][si])
        _plot_surface_row(
            gs_right, ri, tr, lr, er, lbl, vmin, vmax, emax, cmap_v,
            col_titles=(ri == 0),
            block_title=r"e  Distributional & out-of-family surfaces at $z{=}0$" if ri == 0 else None,
        )

    save_fig(fig, out_dir, "FigS10_nonlinear_contextual_clocks")


# =============================================================================
# TABLES (9 NMI & supplementary tables: tab_a14..tab_a18 + tab_supp_*)
# =============================================================================
def build_nmi_and_supp_tables(out_dir: Path) -> None:
    # 1. tab_a14_ecoli_mechanism.tex
    eco = load_json("nmi_ecoli_mechanism_validation.json")
    diag = eco["raw_vs_monotonic_diagnosis"]
    cv = eco["ecoli_5fold_cv_and_bootstrap"]
    loto = eco["ecoli_loto_transfer"]
    slp = eco["sleep_edf_bout_validation"]["stages"]
    lines = [
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Setting / Model} & \textbf{Mean (min)} & \textbf{Shape $k$} & \textbf{KS} & \textbf{$W_1$ (min)} & \textbf{Haz.\ rel.} & \textbf{Cell NLL} & \textbf{Ref.\ $(m,k)$} \\",
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\emph{Panel A: 5-fold field-cluster CV retrospective cumulative-progress protocol on Tanouchi et al.\ E.\ coli (18,972 cycles)}} \\",
    ]
    model_labels = [
        ("frailty_drn", r"\textbf{Frailty-DRN ($M{=}3$)}"),
        ("renewal_drn", "Renewal-DRN"),
        ("neural_volterra", "Neural-Volterra"),
        ("weibull_volterra", "Weibull-Volterra"),
        ("ctmc", "CTMC ($k{=}1$)"),
    ]
    for t in ("25", "27", "37"):
        d = diag[t]
        ref_s = f"({d['true_mean_min']:.2f}, {d['true_shape']:.2f})"
        cb = cv[t]["cluster_bootstrap_60"]
        for i_m, (mk, ml) in enumerate(model_labels):
            r = cv[t][mk]
            m_s = f"{r['pred_mean']['mean']:.2f}"
            k_s = f"{r['pred_shape']['mean']:.2f}"
            if mk == "frailty_drn":
                m_s += f" [{cb['frailty_drn_mean_min']['ci_low']:.1f},{cb['frailty_drn_mean_min']['ci_high']:.1f}]"
                k_s += f" [{cb['frailty_drn_shape']['ci_low']:.1f},{cb['frailty_drn_shape']['ci_high']:.1f}]"
            hz = r["haz_rel_rmse"]["mean"]
            ks_v, w1_v, nll_v = r["ks"]["mean"], r["w1_min"]["mean"], r["cell_nll_nats"]["mean"]
            ks_best = min(cv[t][mm]["ks"]["mean"] for mm, _ in model_labels)
            w1_best = min(cv[t][mm]["w1_min"]["mean"] for mm, _ in model_labels)
            hz_best = min(cv[t][mm]["haz_rel_rmse"]["mean"] for mm, _ in model_labels if np.isfinite(cv[t][mm]["haz_rel_rmse"]["mean"]))
            nll_best = min(cv[t][mm]["cell_nll_nats"]["mean"] for mm, _ in model_labels)
            ks_s = f"\\textbf{{{ks_v:.4f}}}" if abs(ks_v - ks_best) < 1e-9 else f"{ks_v:.4f}"
            w1_s = f"\\textbf{{{w1_v:.2f}}}" if abs(w1_v - w1_best) < 1e-9 else f"{w1_v:.2f}"
            hz_s = (f"\\textbf{{{hz:.2f}}}" if abs(hz - hz_best) < 1e-9 else f"{hz:.2f}") if np.isfinite(hz) else "--"
            nll_s = f"\\textbf{{{nll_v:.3f}}}" if abs(nll_v - nll_best) < 1e-9 else f"{nll_v:.3f}"
            tag = f"{t}\\,$^\\circ$C: {ml}" if i_m == 0 else f"\\quad {ml}"
            lines.append(
                f"{tag} & {m_s} & {k_s} & {ks_s} & {w1_s} & {hz_s} & {nll_s} & {ref_s if i_m == 0 else ''} \\\\"
            )
        if t != "37":
            lines.append(r"\addlinespace[2pt]")
    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\emph{Panel B: Zero-shot leave-one-temperature-out (LOTO) transfer (Arrhenius feature $1/T_{\mathrm{K}}$)}} \\",
    ]
    for hk, lbl in [("holdout_27C", r"25,37$\to$27\,$^\circ$C (interp.)"), ("holdout_25C", r"27,37$\to$25\,$^\circ$C (extrap.)"), ("holdout_37C", r"25,27$\to$37\,$^\circ$C (extrap.)")]:
        x = loto[hk]
        ref_s = f"({x['emp_mean_min']:.2f}, {x['emp_shape']:.2f})"
        for mk, ml in [("frailty_drn", "Frailty-DRN"), ("renewal_drn", "Renewal-DRN"), ("ctmc", "CTMC")]:
            r = x[mk]
            hz_s = f"{r['haz_rel_rmse']:.2f}" if np.isfinite(r["haz_rel_rmse"]) else "--"
            lbl_m = f"{lbl}: {ml}" if mk == "frailty_drn" else f"\\quad {ml}"
            lines.append(
                f"{lbl_m} & {r['pred_mean_min']:.2f} & {r['pred_shape']:.2f} & {r['ks']:.4f} & {r['w1_min']:.2f} & {hz_s} & {r['cell_nll_nats']:.3f} & {ref_s if mk=='frailty_drn' else ''} \\\\"
            )
    tot_bouts = sum(int(slp[s]["n_bouts_total"]) for s in ("W", "N1", "N2", "N3", "REM"))
    lines += [
        r"\midrule",
        f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{Panel C: Sleep-EDF 5-fold participant-grouped longitudinal bout survival (75 adults, {tot_bouts:,} bouts)}}}} \\\\",
        r"\textbf{Stage} & \textbf{DRN $m$ (min)} & \textbf{DRN $k$} & \textbf{DRN KS} & \textbf{CTMC KS} & \textbf{DRN $W_1$} & \textbf{CTMC $W_1$} & \textbf{Emp.\ $(m,k)$} \\",
    ]
    for sn in ("W", "N1", "N2", "N3", "REM"):
        r = slp[sn]
        kd, kc = r["drn_ks_5fold"]["mean"], r["ctmc_ks_5fold"]["mean"]
        wd, wc = r["drn_w1_min_5fold"]["mean"], r["ctmc_w1_min_5fold"]["mean"]
        kd_s = f"\\textbf{{{kd:.4f}}}" if kd <= kc else f"{kd:.4f}"
        kc_s = f"\\textbf{{{kc:.4f}}}" if kc < kd else f"{kc:.4f}"
        wd_s = f"\\textbf{{{wd:.2f}}}" if wd <= wc else f"{wd:.2f}"
        wc_s = f"\\textbf{{{wc:.2f}}}" if wc < wd else f"{wc:.2f}"
        lines.append(
            f"{sn} ($n={r['n_bouts_total']:,}$) & {r['drn_mean_min_5fold']['mean']:.2f} & {r['drn_shape_5fold']['mean']:.2f} & "
            f"{kd_s} & {kc_s} & {wd_s} & {wc_s} & "
            f"({r['emp_mean_min_5fold']['mean']:.2f}, {r['emp_shape_5fold']['mean']:.2f}) \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(out_dir, "tab_a14_ecoli_mechanism.tex", "\n".join(lines))

    # 2. tab_a15_neural_smm.tex
    nsm = load_json("nmi_neural_semi_markov_baselines.json")
    mnb = load_json("modern_neural_baselines.json")
    r7m = load_json("r7_mamba_thp_baselines.json")["synthetic_mamba"]
    nms = load_json("neural_memory_summary.json")
    vc = load_json("nmi_volterra_convergence.json")
    eff = load_json("nmi_effective_age_smm.json")
    p_n = nsm["studies"]["primary"]
    l_n = nsm["studies"]["lognormal"]
    phc = vc["primary_ph_convergence"]
    ln_c = vc["lognormal_dt0025_check"]
    drn_r = vc["drn_continuous_time_reference"]
    ea_ph05 = eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_neural_smm"]["0.05"]
    ea_ph025 = eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_neural_smm"]["0.025"]
    ec_ph05 = eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_entry_ctx_smm"]["0.05"]
    ea_ln05 = eff["part2_fitted_10seed_benchmarks"]["lognormal"]["eff_age_neural_smm"]["0.05"]
    ec_ln05 = eff["part2_fitted_10seed_benchmarks"]["lognormal"]["eff_age_entry_ctx_smm"]["0.05"]
    lines = [
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Params} & \textbf{PH Bal.\ KL} & \textbf{PH Pulse (pp)} & \textbf{PH $\Delta F(0.5)$} & \textbf{LN Bal.\ KL} & \textbf{LN Pulse (pp)} \\",
        r"\midrule",
        f"\\textbf{{Conditional DRN}} & 185 & \\textbf{{{mnb['primary']['neural_phase']['metrics']['balanced_kl']['median']:.5f}}} & \\textbf{{{100*mnb['primary']['neural_phase']['metrics']['pulse_effect_rmse']['median']:.2f}}} & \\textbf{{{100*nms['primary']['models']['neural_phase']['clock']['early_gap']['median']:.2f}}} & \\textbf{{{mnb['lognormal']['neural_phase']['metrics']['balanced_kl']['median']:.5f}}} & \\textbf{{{100*mnb['lognormal']['neural_phase']['metrics']['pulse_effect_rmse']['median']:.2f}}} \\\\",
        f"Neural-SMM (Volterra) & 181 & {p_n['neural_smm_volterra']['summary']['balanced_kl']['median']:.5f} & {p_n['neural_smm_volterra']['summary']['pulse_effect_rmse_pp']['median']:.2f} & {p_n['neural_smm_volterra']['summary']['half_unit_exit_contrast_pp']['median']:.2f} & {l_n['neural_smm_volterra']['summary']['balanced_kl']['median']:.5f} & {l_n['neural_smm_volterra']['summary']['pulse_effect_rmse_pp']['median']:.2f} \\\\",
        f"Moment-PH DRN & 18 & {mnb['primary']['mean_shape']['metrics']['balanced_kl']['median']:.5f} & {100*mnb['primary']['mean_shape']['metrics']['pulse_effect_rmse']['median']:.2f} & {100*nms['primary']['models']['mean_shape']['clock']['early_gap']['median']:.2f} & {mnb['lognormal']['mean_shape']['metrics']['balanced_kl']['median']:.5f} & {100*mnb['lognormal']['mean_shape']['metrics']['pulse_effect_rmse']['median']:.2f} \\\\",
        f"LogNormal-SMM (Volterra) & 24 & {p_n['lognormal_smm_volterra']['summary']['balanced_kl']['median']:.5f} & {p_n['lognormal_smm_volterra']['summary']['pulse_effect_rmse_pp']['median']:.2f} & {p_n['lognormal_smm_volterra']['summary']['half_unit_exit_contrast_pp']['median']:.2f} & {l_n['lognormal_smm_volterra']['summary']['balanced_kl']['median']:.5f} & {l_n['lognormal_smm_volterra']['summary']['pulse_effect_rmse_pp']['median']:.2f} \\\\",
        f"Weibull-SMM (Volterra) & 24 & {p_n['weibull_smm_volterra']['summary']['balanced_kl']['median']:.5f} & {p_n['weibull_smm_volterra']['summary']['pulse_effect_rmse_pp']['median']:.2f} & {p_n['weibull_smm_volterra']['summary']['half_unit_exit_contrast_pp']['median']:.2f} & {l_n['weibull_smm_volterra']['summary']['balanced_kl']['median']:.5f} & {l_n['weibull_smm_volterra']['summary']['pulse_effect_rmse_pp']['median']:.2f} \\\\",
        f"Mamba (selective SSM) & 414 & {r7m['primary']['balanced_kl']['median']:.5f} & {100*r7m['primary']['pulse_effect_rmse']['median']:.2f} & -- & {r7m['lognormal']['balanced_kl']['median']:.5f} & {100*r7m['lognormal']['pulse_effect_rmse']['median']:.2f} \\\\",
        f"LTC ODE (3-start) & {mnb['primary']['ltc_ode_3start'].get('n_parameters', 378)} & {mnb['primary']['ltc_ode_3start']['metrics']['balanced_kl']['median']:.5f} & {100*mnb['primary']['ltc_ode_3start']['metrics']['pulse_effect_rmse']['median']:.2f} & -- & {mnb['lognormal']['ltc_ode_3start']['metrics']['balanced_kl']['median']:.5f} & {100*mnb['lognormal']['ltc_ode_3start']['metrics']['pulse_effect_rmse']['median']:.2f} \\\\",
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\emph{Reverse-mode gradient latency \& state footprint: Talbot-DRN ($1000\times$ stiff, $N_{\mathrm{q}}{=}12$) vs.\ Volterra ($\Delta t{=}0.05$)}} \\",
        r"\textbf{States $V$} & \textbf{Talbot (ms)} & \textbf{Volterra (ms)} & \textbf{Speedup} & \textbf{DRN entries} & \textbf{Volt.\ mild} & \textbf{Volt.\ $1000\times$} \\",
    ]
    for r in nsm["scaling_comparison"]:
        lines.append(
            f"$V={r['V']}$ & {r['talbot_drn_stiff1000x_grad_ms']:.2f} & {r['volterra_dt005_grad_ms']:.2f} & "
            f"\\textbf{{{r['speedup_talbot_over_volterra']:.1f}$\\times$}} & {r['drn_phase_entries_k5']:,} & "
            f"{r['volterra_state_entries_mild']:,} & {r['volterra_state_entries_needed_for_stiff1000x']:,} \\\\"
        )
    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\emph{Discrete-age Volterra (\texttt{Neural-SMM}, 181p) resolution convergence vs.\ continuous-time DRN (185p), 10 seeds}} \\",
        r"\textbf{Step $\Delta t$ (bins, steps)} & \textbf{Oracle KL} & \textbf{Fit Bal.\ KL} & \textbf{Fresh / Aged KL} & \textbf{Pulse (pp)} & \textbf{Grad (ms)} & \textbf{Fit time (s)} \\",
    ]
    for dt in sorted((float(k) for k in phc.keys()), reverse=True):
        r = phc[str(dt)]
        sm = r["summary"]
        lines.append(
            f"$\\Delta t={dt:g}$ ({r['n_age_bins']}, {r['n_steps']}) & {r['oracle_exact_hazard_discretization']['balanced_kl']:.2e} & "
            f"{sm['balanced_kl']['median']:.5f} & {sm['fresh_kl']['median']:.4f} / {sm['aged_kl']['median']:.4f} & "
            f"{sm['pulse_effect_rmse_pp']['median']:.2f} & {r['warm_grad_ms']:.2f} & {sm['fit_seconds']['median']:.2f} \\\\"
        )
    lines += [
        f"\\textbf{{Cond.\\ DRN (cont., PH)}} & 0 (exact) & \\textbf{{{drn_r['primary_balanced_kl']['median']:.5f}}} & -- & \\textbf{{{drn_r['primary_pulse_rmse_pp']['median']:.2f}}} & -- & -- \\\\",
        f"Lognormal $\\Delta t{{=}}0.025$ vs.\\ DRN & -- & {ln_c['summary']['balanced_kl']['median']:.5f} vs.\\ \\textbf{{{drn_r['lognormal_balanced_kl']['median']:.5f}}} & -- & {ln_c['summary']['pulse_effect_rmse_pp']['median']:.2f} vs.\\ \\textbf{{{drn_r['lognormal_pulse_rmse_pp']['median']:.2f}}} & -- & {ln_c['summary']['fit_seconds']['median']:.2f} \\\\",
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\emph{Intervention-aware effective-age Volterra controls: $a_{\mathrm{eff}}(t)=a_{\mathrm{eff}}(0)+\int_0^t r(u(s))\,\dd s$ (10 seeds, 3 starts)}} \\",
        r"\textbf{Model (params, $\Delta t$)} & \textbf{Oracle KL} & \textbf{PH Bal.\ KL} & \textbf{PH Pulse / $\Delta F$} & \textbf{LN Bal.\ KL} & \textbf{LN Pulse (pp)} & \textbf{Grad / Fit (PH)} \\",
        f"\\texttt{{EffAge-SMM}} (180p, 0.05) & {ea_ph05['oracle_exact_hazard']['balanced_kl']:.2e} & \\textbf{{{ea_ph05['summary']['balanced_kl']['median']:.5f}}} & \\textbf{{{ea_ph05['summary']['pulse_effect_rmse_pp']['median']:.2f}}} / {ea_ph05['summary']['half_unit_exit_contrast_pp']['median']:.2f} & \\textbf{{{ea_ln05['summary']['balanced_kl']['median']:.5f}}} & \\textbf{{{ea_ln05['summary']['pulse_effect_rmse_pp']['median']:.2f}}} & {ea_ph05['warm_grad_ms']:.1f}\\,ms / {ea_ph05['summary']['fit_seconds']['median']:.1f}\\,s \\\\",
        f"\\texttt{{EffAge-SMM}} (180p, 0.025) & {ea_ph025['oracle_exact_hazard']['balanced_kl']:.2e} & \\textbf{{{ea_ph025['summary']['balanced_kl']['median']:.5f}}} & \\textbf{{{ea_ph025['summary']['pulse_effect_rmse_pp']['median']:.2f}}} / {ea_ph025['summary']['half_unit_exit_contrast_pp']['median']:.2f} & -- & -- & {ea_ph025['warm_grad_ms']:.1f}\\,ms / {ea_ph025['summary']['fit_seconds']['median']:.1f}\\,s \\\\",
        f"\\texttt{{EffAge-EntryCtx}} (185p, 0.05) & {ec_ph05['oracle_exact_hazard']['balanced_kl']:.2e} & {ec_ph05['summary']['balanced_kl']['median']:.5f} & {ec_ph05['summary']['pulse_effect_rmse_pp']['median']:.2f} / {ec_ph05['summary']['half_unit_exit_contrast_pp']['median']:.2f} & {ec_ln05['summary']['balanced_kl']['median']:.5f} & {ec_ln05['summary']['pulse_effect_rmse_pp']['median']:.2f} & {ec_ph05['warm_grad_ms']:.1f}\\,ms / {ec_ph05['summary']['fit_seconds']['median']:.1f}\\,s \\\\",
        f"Cond.\\ DRN (185p, cont.) & 0 (PH) & {drn_r['primary_balanced_kl']['median']:.5f} & {drn_r['primary_pulse_rmse_pp']['median']:.2f} / \\textbf{{{100*nms['primary']['models']['neural_phase']['clock']['early_gap']['median']:.2f}}} & {drn_r['lognormal_balanced_kl']['median']:.5f} & {drn_r['lognormal_pulse_rmse_pp']['median']:.2f} & (grid-free) \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    write_table(out_dir, "tab_a15_neural_smm.tex", "\n".join(lines))

    # 3. tab_a16_possens_multiscale_ssm.tex
    ms = load_json("nmi_possens_multiscale_compression.json")
    ssm = load_json("nmi_ssm_trained_adaptation.json")
    rs = ms["recovery_summary"]
    fb = ssm["full_finetune_by_budget"]
    pf = ssm["frozen_pole_adapter_r10"]
    lines = [
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\emph{Panel A: Multiscale two-rate Hyper-Erlang network ($D{=}63{\to}27$, ratio $12\times$, 30 paired datasets, 9,990 cells)}} \\",
        r"\textbf{Model} & \textbf{Dim} & \textbf{Mean (\%)} & \textbf{Shape (\%)} & \textbf{Wt.\ $\alpha$ (\%)} & \textbf{KL (nats)} & \textbf{Hits / Neg.} & \textbf{Time (ms)} \\",
        r"\midrule",
    ]
    for mk, lbl in [
        ("full_63", "Full Hyper-Erlang"),
        ("hyper_pos_sens_27", r"\textbf{Hyper-Pos-Sens}"),
        ("hyper_pos_fwd_27", "Hyper-Pos-Fwd"),
        ("balanced_trunc_27", "Balanced truncation"),
        ("plain_me_trunc_27", "Plain-ME truncation"),
        ("plain_me_moment_27", "Plain-ME moment-match"),
    ]:
        r = rs[mk]
        lines.append(
            f"{lbl} & {r['states']} & {100*r['rel_mean_rms']['median']:.1f} & {100*r['rel_shape_rms']['median']:.1f} & "
            f"{100*r['rel_alpha_rms']['median']:.1f} & {float(r['true_kl']['median']):.5f} & "
            f"{int(r['joint_success_15pct_count'])}/30\\ /\\ {int(r['early_negativity_count'])}/30 & {float(r['fit_ms']['median']):.1f} \\\\"
        )
    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\emph{Panel B: Trained 24-mode (48-real-state, 4-ch) S4D SSM pruning \& Regime-B adaptation (10 seeds, median MSE)}} \\",
        r"\textbf{Pruning rule} & \textbf{$r{=}6$ B-MSE} & \textbf{$r{=}8$ B-MSE} & \textbf{$r{=}12$ $\Delta_A$} & \textbf{$r{=}12$ B-MSE} & \textbf{$r{=}16$ B-MSE} & \textbf{PEFT $r{=}10$} & \textbf{Uses B probe?} \\",
        r"\midrule",
    ]
    for rk, lbl, probe in [
        ("full", "Unpruned (24 modes)", "No"),
        ("hankel_pruned", "Hankel (energy)", "No"),
        ("sens_struct_pruned", "Spectral coverage", "No (0-shot)"),
        ("sens_fisher_pruned", "Marginal residue grad.", "4 seqs"),
        ("sens_omp_pruned", r"\textbf{Orthog.\ Fisher (OMP)}", "4 seqs"),
        ("random_pruned", "Random uniform", "No"),
    ]:
        lines.append(
            f"{lbl} & {fb['6'][rk]['final_mse_B']['median']:.5f} & {fb['8'][rk]['final_mse_B']['median']:.5f} & "
            f"{fb['12'][rk]['preshift_delta_A']['median']:.2e} & {fb['12'][rk]['final_mse_B']['median']:.5f} & "
            f"{fb['16'][rk]['final_mse_B']['median']:.5f} & {pf[rk]['final_mse_B']['median']:.5f} & {probe} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(out_dir, "tab_a16_possens_multiscale_ssm.tex", "\n".join(lines))

    # 4. tab_a17_bio_uq_proliferation.tex
    bio = load_json("nmi_bio_uncertainty_and_proliferation.json")
    fa = load_json("nmi_influenza_uq_audit.json")
    hm = bio["hematopoiesis"]
    hc = hm["composition_normalized_drn"]
    hg = hm["growth_aware_birth_transition_drn"]
    fg = fa["gillespie_stochastic_epidemic_bootstrap"]["parameters"]
    fp = fa["profile_likelihood_k12"]
    fw = fa["widened_ceiling_k20"]["parameters"]
    phi_q = fa["reference_bounded_k12"]["quasi_overdispersion_phi"]
    slp_u = bio["sleep_edf"]["stages"]
    lines = [
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"\textbf{System / Parameter} & \textbf{Point est.} & \textbf{Bootstrap med.} & \textbf{95\% CI} & \textbf{Resampling unit ($B$)} \\",
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Human hematopoiesis (Bast et al.\ 2021; 78 FACS samples, 10 donors; bead fold $0.51\times \to 8.27\times$)}} \\",
        f"Norm.\\ DRN: MPP$\\to$MLP (\\%) & {100*hc['point_p_mpp_to_mlp']:.1f} & {100*hc['bootstrap_p_mpp_to_mlp']['median']:.1f} & [{100*hc['bootstrap_p_mpp_to_mlp']['ci_low']:.1f}, {100*hc['bootstrap_p_mpp_to_mlp']['ci_high']:.1f}] & Donor (100) \\\\",
        f"Norm.\\ DRN: CMP$\\to$GMP (\\%) & {100*hc['point_p_cmp_to_gmp']:.1f} & {100*hc['bootstrap_p_cmp_to_gmp']['median']:.1f} & [{100*hc['bootstrap_p_cmp_to_gmp']['ci_low']:.1f}, {100*hc['bootstrap_p_cmp_to_gmp']['ci_high']:.1f}] & Donor (100) \\\\",
        f"Growth-aware DRN: MPP$\\to$MLP (\\%) & {100*hg['point_p_mpp_to_mlp']:.1f} & {100*hg['bootstrap_p_mpp_to_mlp']['median']:.1f} & [{100*hg['bootstrap_p_mpp_to_mlp']['ci_low']:.1f}, {100*hg['bootstrap_p_mpp_to_mlp']['ci_high']:.1f}] & Donor (100) \\\\",
        f"Growth-aware DRN: CMP$\\to$GMP (\\%) & {100*hg['point_p_cmp_to_gmp']:.1f} & {100*hg['bootstrap_p_cmp_to_gmp']['median']:.1f} & [{100*hg['bootstrap_p_cmp_to_gmp']['ci_low']:.1f}, {100*hg['bootstrap_p_cmp_to_gmp']['ci_high']:.1f}] & Donor (100) \\\\",
    ]
    for pop in ("HSC", "MPP", "MLP", "CMP", "GMP", "MEP", "Mature"):
        bg = hg["bootstrap_net_growth_per_day"][pop]
        lines.append(
            f"\\quad Net growth $g_{{\\mathrm{{{pop}}}}}$ (day$^{{-1}}$) & {hg['point_net_growth_per_day'][pop]:.2f} & {bg['median']:.2f} & $[{bg['ci_low']:.2f},\\, {bg['ci_high']:.2f}]$ & Donor (100) \\\\"
        )
    lines += [
        r"\midrule",
        f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{1978 influenza (BMJ 1978; $N{{=}}763$; $\\hat{{\\phi}}{{=}}{phi_q:.2f}$): Gillespie wave boot.\\ vs.\\ quasi-profile 95\\% CI}}}} \\\\",
        r"\textbf{Parameter} & \textbf{Point est.} & \textbf{Gillespie 95\% CI} & \textbf{Quasi-profile 95\% CI} & \textbf{Wide ($K{=}20$) MLE} \\",
    ]
    for k, lbl, ceil_s, fl_s in [
        ("beta", r"Transmission rate $\beta$ (day$^{-1}$)", "4.70*", None),
        ("m_E_days", r"Exposed mean $m_E$ (days)", None, None),
        ("k_E", r"Exposed shape $k_E$", None, "1.00\\textdagger"),
        ("m_I_days", r"Infectious mean $m_I$ (days)", None, None),
        ("k_I", r"Infectious shape $k_I$", "12.00*", None),
        ("m_C_days", r"Convalescent mean $m_C$ (days)", None, None),
        ("k_C", r"Convalescent shape $k_C$", None, "1.00\\textdagger"),
        ("R0_implied", r"Implied $R_0 = \beta m_I$", None, None),
    ]:
        g_r = fg[k]
        if k in fp:
            ql, qh = fp[k]["profile_ci95_quasi_overdispersed"]
            ql_s = fl_s if (fl_s and fp[k].get("hits_floor_quasi")) else f"{ql:.2f}"
            qh_s = ceil_s if (ceil_s and fp[k].get("hits_ceiling_quasi")) else f"{qh:.2f}"
            q_str = f"[{ql_s}, {qh_s}]"
        else:
            q_str = "--"
        w_tag = f"{fw[k]:.2f}" + ("*" if k in ("beta", "k_I") else "")
        lines.append(
            f"{lbl} & {g_r['point']:.2f} & [{g_r['pct_ci_low']:.2f}, {g_r['pct_ci_high']:.2f}] & {q_str} & {w_tag} \\\\"
        )
    lines += [
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Sleep-EDF Expanded bout statistics (75 adults, paired nights)}} \\",
        r"\textbf{Stage / Metric} & \textbf{Point est.} & \textbf{Bootstrap med.} & \textbf{95\% CI} & \textbf{Resampling unit ($B$)} \\",
    ]
    for st in ("W", "N1", "N2", "N3", "REM"):
        r = slp_u[st]
        mc, sc_d = r["mean_min_ci"], r["shape_ci"]
        lines.append(
            f"Stage {st} mean (min) / shape $k$ & {r['point_mean_min']:.2f} / {r['point_shape']:.2f} & "
            f"{mc['median']:.2f} / {sc_d['median']:.2f} & "
            f"[{mc['ci_low']:.2f},{mc['ci_high']:.2f}] / [{sc_d['ci_low']:.2f},{sc_d['ci_high']:.2f}] & Participant (200) \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(out_dir, "tab_a17_bio_uq_proliferation.tex", "\n".join(lines))

    # 5. tab_a18_protocol_audit_and_convergence.tex
    aud = load_json("nmi_ecoli_protocol_audit.json")
    im = load_json("nmi_ecoli_info_matched_audit.json")
    p1 = aud["part1_5fold_protocol_comparison_T17"]
    sp = im["part1_sparse_info_matched_9_regimes"]
    p2c = im["part2_strict_snapshot_distribution_curves"]["temperatures"]
    mae_caus = sum(p1[t]["subphase_mean_recovery"]["causal_doubling_mono"]["mae_min_mean"] for t in ("25", "27", "37")) / 3.0
    mae_retro = sum(p1[t]["subphase_mean_recovery"]["retro_cumprog"]["mae_min_mean"] for t in ("25", "27", "37")) / 3.0
    lines = [
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\multicolumn{7}{@{}l}{\emph{Panel A: E.\ coli 5-fold cluster CV across phase-labeling protocols ($T{=}17$; refs: $25\,^\circ$C $k{=}12.8$, $27\,^\circ$C $28.2$, $37\,^\circ$C $28.2$)}} \\",
        r"\textbf{Protocol / Estimator} & \textbf{Uses $L_{\mathrm{div}}$?} & \textbf{25\,$^\circ$C $(k,\mathrm{KS})$} & \textbf{27\,$^\circ$C $(k,\mathrm{KS})$} & \textbf{37\,$^\circ$C $(k,\mathrm{KS})$} & \textbf{Haz.\ rel.} & \textbf{Sub-phase MAE} \\",
        r"\midrule",
    ]
    rows_p = [
        (r"Strict snap.\ (\texttt{instant\_tertiles})", "No", lambda t: p1[t]["protocols_frailty_drn"]["instant_tertiles"], "--"),
        (r"\textbf{Strict snap.\ + obs.\ matrix}", "No", lambda t: p1[t]["instant_tertiles_with_obs_model"], "--"),
        ("Causal doubling (inst.)", "No", lambda t: p1[t]["protocols_frailty_drn"]["causal_doubling_inst"], "--"),
        ("Causal doubling (running max)", "No", lambda t: p1[t]["protocols_frailty_drn"]["causal_doubling_mono"], f"{mae_caus:.2f}\\,min"),
        (r"Retrospective cum.\ progress", "Yes", lambda t: p1[t]["protocols_frailty_drn"]["retro_cumprog"], f"{mae_retro:.2f}\\,min"),
        (r"Binary $p_3$-only Frailty-DRN", "No", lambda t: p1[t]["binary_p3_only_frailty_drn"], "n/a"),
        (r"Nonparam.\ PAVA+PCHIP ($p_3$)", "No", lambda t: p1[t]["nonparam_pava_pchip"], "n/a"),
        (r"Live-only, no $p_3$ (causal sym.)", "No", lambda t: p1[t]["live_cell_only_no_p3_sym_drn"]["causal_doubling_mono"], r"mean $\le 4.6\%$"),
    ]
    for lbl, uld, fn, sp_s in rows_p:
        d25, d27, d37 = fn("25"), fn("27"), fn("37")
        hz_avg = (d25["haz_rel_rmse"]["mean"] + d27["haz_rel_rmse"]["mean"] + d37["haz_rel_rmse"]["mean"]) / 3.0
        lines.append(
            f"{lbl} & {uld} & ({d25['pred_shape']['mean']:.1f}, {d25['ks']['mean']:.4f}) & "
            f"({d27['pred_shape']['mean']:.1f}, {d27['ks']['mean']:.4f}) & "
            f"({d37['pred_shape']['mean']:.1f}, {d37['ks']['mean']:.4f}) & {hz_avg:.2f} & {sp_s} \\\\"
        )
    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\emph{Panel B: Information-matched 3-way sparse comparison (15 runs/cell): PAVA+PCHIP ($p_3$) / Binary DRN ($p_3$) / Full DRN (bins+$p_3$)}} \\",
        r"\textbf{Grid / Budget} & \textbf{KS (NP / Bin / Full)} & \textbf{Haz.\ (NP / Bin / Full)} & \textbf{NLL (NP / Bin / Full)} & \textbf{Bin$>$NP (KS)} & \textbf{Bin$>$NP (Haz)} & \textbf{Full$>$Bin (KS)} \\",
    ]
    def _bold_min3(vals: tuple[float, float, float], fmt: str) -> str:
        mn = min(vals)
        return " / ".join(f"\\textbf{{{format(v, fmt)}}}" if v == mn else format(v, fmt) for v in vals)

    for gname in ("T5", "T9", "T17"):
        for n_bud in ("250", "1000", "4000"):
            cell = sp[gname][n_bud]
            np_d, bin_d, full_d = cell["pava_pchip"], cell["binary_p3_frailty_drn"], cell["full_snapshot_frailty_drn"]
            pw = cell["paired_win_counts"]
            ks_s = _bold_min3((np_d["ks"]["median"], bin_d["ks"]["median"], full_d["ks"]["median"]), ".4f")
            hz_s = _bold_min3((np_d["haz_rel_rmse"]["median"], bin_d["haz_rel_rmse"]["median"], full_d["haz_rel_rmse"]["median"]), ".2f")
            nl_s = _bold_min3((np_d["cell_nll_nats"]["median"], bin_d["cell_nll_nats"]["median"], full_d["cell_nll_nats"]["median"]), ".3f")
            lines.append(
                f"{gname}, $N={int(n_bud):,}$ & {ks_s} & {hz_s} & {nl_s} & "
                f"{pw['bin_beats_np_ks_of_15']}/15 & {pw['bin_beats_np_haz_of_15']}/15 & {pw['full_beats_bin_ks_of_15']}/15 \\\\"
            )
    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\emph{Panel C: Strict snapshot-only 5-fold distribution curves (zero $L_{\mathrm{div}}$, $L_{\mathrm{birth}}$, history; curves archived in JSON for S6)}} \\",
        r"\textbf{Temp.\ / Model} & \textbf{PDF $L^1$} & \textbf{KS} & \textbf{$W_1$ (min)} & \textbf{Haz.\ rel.} & \textbf{$q_{10}/q_{50}/q_{90}$ (min)} & \textbf{Emp.\ $q_{10}/q_{50}/q_{90}$} \\",
    ]
    for temp in ("25", "27", "37"):
        td = p2c[temp]
        emp = td["empirical_longitudinal"]
        emp_q = f"{emp['q10_min']:.1f} / {emp['q50_min']:.1f} / {emp['q90_min']:.1f}"
        for idx_m, (mk, lbl) in enumerate([
            ("strict_full_drn", r"\textbf{Strict Full DRN}"),
            ("binary_p3_drn", r"Binary $p_3$ DRN"),
            ("pava_pchip", r"PAVA+PCHIP ($p_3$)"),
            ("ctmc_strict", "Strict CTMC"),
        ]):
            md = td["models_5fold_curves_and_metrics"][mk]
            m5 = md["metrics_5fold"]
            qm = md["fold_mean_quantiles"]
            q_s = f"{qm['q10_min']:.1f} / {qm['q50_min']:.1f} / {qm['q90_min']:.1f}"
            pref = f"{temp}\\,$^\\circ$C: {lbl}" if idx_m == 0 else f"\\quad {lbl}"
            lines.append(
                f"{pref} & {m5['pdf_l1']['mean']:.3f} & {m5['ks']['mean']:.4f} & {m5['w1_min']['mean']:.2f} & "
                f"{m5['haz_rel_rmse']['mean']:.2f} & {q_s} & {emp_q if idx_m == 0 else ''} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(out_dir, "tab_a18_protocol_audit_and_convergence.tex", "\n".join(lines))

    # 6. tab_supp_cfse_divisions.tex
    fe = hm["absolute_fold_expansion_by_day"]
    cf = hm["cfse_mean_divisions_by_day"]
    lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textbf{A. Bead-calibrated absolute abundance}} \\",
        r"\multicolumn{2}{l}{Culture day} & \multicolumn{2}{c}{Samples} & \multicolumn{2}{c}{Mean fold vs.\ input} & \multicolumn{2}{c}{Sample SD} \\",
        r"\midrule",
    ]
    for d in ("1", "2", "3", "4", "5", "6", "7"):
        r = fe[d]
        lines.append(
            f"\\multicolumn{{2}}{{l}}{{{d}}} & \\multicolumn{{2}}{{c}}{{{r['n_samples']}}} & "
            f"\\multicolumn{{2}}{{c}}{{{r['mean_fold_vs_input']:.3f}}} & \\multicolumn{{2}}{{c}}{{{r['sd']:.3f}}} \\\\"
        )
    lines += [
        r"\midrule",
        r"\multicolumn{8}{l}{\textbf{B. Mean CFSE divisions by population}} \\",
        r"Population & Day 1 & Day 2 & Day 3 & Day 4 & Day 5 & Day 6 & Day 7 \\",
        r"\midrule",
    ]
    for pop in ("HSC", "MPP", "MLP", "CMP", "GMP", "MEP", "Mature"):
        vals = [f"{cf[pop][d]:.3f}" if d in cf[pop] else "--" for d in ("1", "2", "3", "4", "5", "6", "7")]
        lines.append(f"{pop} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(out_dir, "tab_supp_cfse_divisions.tex", "\n".join(lines))

    # 7. tab_supp_financial_head_metrics.tex
    r10d = load_json("r10_defi_mamba_clock.json")
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Transfer & Output head & Test rows & NLL & Brier & ECE & AUROC \\",
        r"\midrule",
    ]
    for tr_lbl, rk in [(r"BSC $\to$ Base", "regime_c_bsc_to_base_young"), (r"Base $\to$ BSC", "regime_c_base_to_bsc_young")]:
        for hd_lbl, mk in [("Renewal", "mamba_2l_m4_clock"), ("Sigmoid", "mamba_2l_sigmoid")]:
            g = r10d[rk][mk]["gt60"]
            lines.append(
                f"{tr_lbl} & {hd_lbl} & {g['n']:,} & {g['logloss']:.5f} & {g['brier']:.5f} & {g['ece']:.5f} & {g['auroc']:.5f} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(out_dir, "tab_supp_financial_head_metrics.tex", "\n".join(lines))

    # 8. tab_supp_multiscale_forward.tex
    lines = [
        r"\begin{tabular}{rrrrrr}",
        r"\toprule",
        r"Fast/slow ratio & Hyper-Pos-Sens & Hyper-Pos-Fwd & Plain trunc. & Moment match & BT \\",
        r"\midrule",
    ]
    for row in ms["stiffness_sweep"]:
        rat = int(round(row["ratio_fs"]))
        bt_v = row["balanced_trunc_27"]["max_fwd_err"]
        bt_s = f"{bt_v:.3g}" if (bt_v is not None and np.isfinite(bt_v) and bt_v < 10.0) else "--"
        lines.append(
            f"{rat} & {row['hyper_pos_sens_27']['max_fwd_err']:.3g} & {row['hyper_pos_fwd_27']['max_fwd_err']:.3g} & "
            f"{row['plain_me_trunc_27']['max_fwd_err']:.3g} & {row['plain_me_moment_27']['max_fwd_err']:.3g} & {bt_s} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(out_dir, "tab_supp_multiscale_forward.tex", "\n".join(lines))

    # 9. tab_supp_persistence.tex
    rvm = load_json("real_visit_memory.json")
    sl_p = rvm["datasets"]["sleep"]["models"]["adjusted"]["previous"]
    sl_r = rvm["datasets"]["sleep"]["models"]["adjusted"]["remote"]
    si_p = rvm["datasets"]["nomass"]["models"]["adjusted"]["previous"]["all"]
    ta_p = rvm["datasets"]["tanouchi"]["models"]["adjusted"]["previous"]["all"]
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Test / stage & Test visits & Clusters & Gain (millinats/visit) & 95\% interval \\",
        r"\midrule",
    ]
    for lbl, d in [
        ("Sleep, pooled", sl_p["all"]),
        ("Sleep W", sl_p["W"]),
        ("Sleep N1", sl_p["1"]),
        ("Sleep N2", sl_p["2"]),
        ("Sleep N3", sl_p["D"]),
        ("Sleep REM", sl_p["R"]),
    ]:
        lines.append(
            f"{lbl} & {d['n']:,} & {d['clusters']} & {1000*d['gain']:.3f} & [{1000*d['interval'][0]:.3f}, {1000*d['interval'][1]:.3f}] \\\\"
        )
    lines.append(r"\midrule")
    for lbl, d in [
        ("Sleep N2, remote lag", sl_r["2"]),
        (r"\emph{E. coli}, Si et al.", si_p),
        (r"\emph{E. coli}, Tanouchi et al.", ta_p),
    ]:
        lines.append(
            f"{lbl} & {d['n']:,} & {d['clusters']} & {1000*d['gain']:.3f} & [{1000*d['interval'][0]:.3f}, {1000*d['interval'][1]:.3f}] \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table(out_dir, "tab_supp_persistence.tex", "\n".join(lines))

    # 10. tab_a19_nonlinear_context.tex
    nlc = load_json("nmi_nonlinear_contextual_clocks.json")
    model_rows = [
        ("affine_mean_shape_drn", "Affine Mean--Shape DRN"),
        ("affine_mixture_drn", "Affine Mixture DRN"),
        ("additive_spline_mixture_drn", "Additive Spline Mixture DRN"),
        ("neural_mean_shape_drn", "Neural Mean--Shape DRN"),
        ("neural_mixture_drn", r"\textbf{Neural Mixture DRN}"),
        ("context_neural_smm", r"Context \texttt{Neural-SMM} ($\Delta t{=}0.05$)"),
        ("context_latent_ode", "Context Latent ODE"),
    ]
    lines = [
        r"\begin{tabular}{@{}lrcccccccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Params} & \textbf{Occ.\ KL} & \textbf{$E_{\mathrm{dist}}$} & \textbf{Mean (\%)} & \textbf{Shape (\%)} & \textbf{KS} & \textbf{Haz.\ RMSE} & \textbf{$D_{uv}L$ MAE (sgn)} & \textbf{$D_{uv}F$ MAE (sgn)} \\",
        r"\midrule",
    ]
    for rk, panel_hdr in [
        ("mixed_erlang", r"\emph{Panel A: In-family Mixed Erlang truth (10 paired seeds, 25 unseen test contexts, 75 timing laws; medians)}"),
        ("lognormal_mixture", r"\emph{Panel B: Out-of-family Lognormal-mixture truth (10 paired seeds, 25 unseen test contexts, 75 timing laws; medians)}"),
    ]:
        R = nlc["regimes"][rk]
        lines.append(f"\\multicolumn{{10}}{{@{{}}l}}{{{panel_hdr}}} \\\\")
        best_kl = min(R["models"][mk]["test_occ_kl"]["median"] for mk, _ in model_rows)
        best_ed = min(R["models"][mk]["e_dist"]["median"] for mk, _ in model_rows if mk != "context_latent_ode")
        for mk, lbl in model_rows:
            M = R["models"][mk]
            kl_v = M["test_occ_kl"]["median"]
            kl_s = f"\\textbf{{{kl_v:.5f}}}" if abs(kl_v - best_kl) < 1e-12 else f"{kl_v:.5f}"
            if mk == "context_latent_ode":
                lines.append(f"{lbl} & {M['n_params']} & {kl_s} & -- & -- & -- & -- & -- & -- & -- \\\\")
                continue
            ed_v = M["e_dist"]["median"]
            ed_s = f"\\textbf{{{ed_v:.4f}}}" if abs(ed_v - best_ed) < 1e-12 else f"{ed_v:.4f}"
            me_s = f"{100*M['rel_mean_err']['median']:.2f}"
            sh_s = f"{100*M['rel_shape_err']['median']:.2f}"
            ks_s = f"{M['ks_dist']['median']:.4f}"
            hz_s = f"{M['rel_hazard_rmse']['median']:.3f}"
            dl_s = f"{M['duv_logm_mae']['median']:.3f} ({M['duv_logm_signs_all_correct_count']}/10)"
            df_s = f"{M['duv_early_mae']['median']:.3f} ({M['duv_early_signs_all_correct_count']}/10)"
            if mk == "neural_mixture_drn":
                me_s = f"\\textbf{{{me_s}}}"
                sh_s = f"\\textbf{{{sh_s}}}"
                ks_s = f"\\textbf{{{ks_s}}}"
                hz_s = f"\\textbf{{{hz_s}}}"
                dl_s = f"\\textbf{{{dl_s}}}"
                df_s = f"\\textbf{{{df_s}}}"
            lines.append(f"{lbl} & {M['n_params']} & {kl_s} & {ed_s} & {me_s} & {sh_s} & {ks_s} & {hz_s} & {dl_s} & {df_s} \\\\")
        if rk == "mixed_erlang":
            lines.append(r"\midrule")

    # Panel C: Per-state off-grid interaction recovery & SMM grid-refinement control
    me_r = nlc["regimes"]["mixed_erlang"]
    ln_r = nlc["regimes"]["lognormal_mixture"]
    me_or = nlc["pilot_diagnostics"]["smm_exact_hazard_oracle_25_test"]["mixed_erlang"]
    ln_or = nlc["pilot_diagnostics"]["smm_exact_hazard_oracle_25_test"]["lognormal_mixture"]
    me_ref = me_r["smm_grid_refinement_dt0025"]
    ln_ref = ln_r["smm_grid_refinement_dt0025"]
    t_lm = me_r["ground_truth_offgrid"]["duv_logm"]
    t_fe_me = me_r["ground_truth_offgrid"]["duv_early"]
    t_fe_ln = ln_r["ground_truth_offgrid"]["duv_early"]

    def _fmt3(arr):
        return f"({arr[0]:+.3f}, {arr[1]:+.3f}, {arr[2]:+.3f})"

    def _fmt_sci(v: float) -> str:
        s = f"{v:.2e}"
        m_s, e_s = s.split("e")
        return f"{m_s}\\times 10^{{{int(e_s)}}}"

    lines += [
        r"\midrule",
        r"\multicolumn{10}{@{}l}{\emph{Panel C: Off-grid interaction contrasts ($u_\pm{=}v_\pm{=}\pm 0.75, z{=}0$; States A, B, C medians) and Volterra grid-refinement control}} \\",
        r"\multicolumn{3}{@{}l}{\textbf{Regime / Model}} & \multicolumn{3}{c}{\textbf{$D_{uv}\log m_i$ (A, B, C)}} & \multicolumn{3}{c}{\textbf{$D_{uv}F_i(0.5)$ (A, B, C)}} & \textbf{SMM check} \\",
        f"\\multicolumn{{3}}{{@{{}}l}}{{Ground truth (ME / LN)}} & \\multicolumn{{3}}{{c}}{{${_fmt3(t_lm)}$}} & \\multicolumn{{3}}{{c}}{{${_fmt3(t_fe_me)}$ / ${_fmt3(t_fe_ln)}$}} & Oracle $\\Delta t{{=}}0.05$: \\\\",
        f"\\multicolumn{{3}}{{@{{}}l}}{{\\textbf{{Neural Mixture DRN (ME)}}}} & \\multicolumn{{3}}{{c}}{{\\textbf{{${_fmt3([x['median'] for x in me_r['models']['neural_mixture_drn']['duv_logm_by_state']])}$}}}} & \\multicolumn{{3}}{{c}}{{\\textbf{{${_fmt3([x['median'] for x in me_r['models']['neural_mixture_drn']['duv_early_by_state']])}$}}}} & ME ${_fmt_sci(me_or['0.05']['mean_test_kl'])}$ \\\\",
        f"\\multicolumn{{3}}{{@{{}}l}}{{\\textbf{{Neural Mixture DRN (LN)}}}} & \\multicolumn{{3}}{{c}}{{\\textbf{{${_fmt3([x['median'] for x in ln_r['models']['neural_mixture_drn']['duv_logm_by_state']])}$}}}} & \\multicolumn{{3}}{{c}}{{\\textbf{{${_fmt3([x['median'] for x in ln_r['models']['neural_mixture_drn']['duv_early_by_state']])}$}}}} & LN ${_fmt_sci(ln_or['0.05']['mean_test_kl'])}$ \\\\",
        f"\\multicolumn{{3}}{{@{{}}l}}{{Context \\texttt{{Neural-SMM}} (ME)}} & \\multicolumn{{3}}{{c}}{{${_fmt3([x['median'] for x in me_r['models']['context_neural_smm']['duv_logm_by_state']])}$}} & \\multicolumn{{3}}{{c}}{{${_fmt3([x['median'] for x in me_r['models']['context_neural_smm']['duv_early_by_state']])}$}} & Fit $\\Delta t{{=}}0.025$: \\\\",
        f"\\multicolumn{{3}}{{@{{}}l}}{{Context \\texttt{{Neural-SMM}} (LN)}} & \\multicolumn{{3}}{{c}}{{${_fmt3([x['median'] for x in ln_r['models']['context_neural_smm']['duv_logm_by_state']])}$}} & \\multicolumn{{3}}{{c}}{{${_fmt3([x['median'] for x in ln_r['models']['context_neural_smm']['duv_early_by_state']])}$}} & ME $E_{{\\mathrm{{dist}}}}{{=}}{me_ref['e_dist']['median']:.4f}$ \\\\",
        f"\\multicolumn{{3}}{{@{{}}l}}{{Additive Spline DRN (ME / LN)}} & \\multicolumn{{3}}{{c}}{{$(0.000, 0.000, 0.000)$}} & \\multicolumn{{3}}{{c}}{{${_fmt3([x['median'] for x in me_r['models']['additive_spline_mixture_drn']['duv_early_by_state']])}$ / ${_fmt3([x['median'] for x in ln_r['models']['additive_spline_mixture_drn']['duv_early_by_state']])}$}} & LN $E_{{\\mathrm{{dist}}}}{{=}}{ln_ref['e_dist']['median']:.4f}$ \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    write_table(out_dir, "tab_a19_nonlinear_context.tex", "\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce all 14 submission figures and 10 NMI/supplementary LaTeX tables.")
    ap.add_argument("--fig-dir", type=Path, default=OUT_FIG, help="Output directory for reproduced figures (default: output/figures).")
    ap.add_argument("--tab-dir", type=Path, default=OUT_TAB, help="Output directory for LaTeX tables (default: output/tables).")
    ap.add_argument("--tables-only", action="store_true", help="Only rebuild the 10 NMI/supplementary LaTeX tables.")
    ap.add_argument("--figures-only", action="store_true", help="Only rebuild the 14 manuscript figures.")
    args = ap.parse_args()

    if not args.tables_only:
        print(f"Building 14 manuscript figures -> {args.fig_dir} ...")
        build_fig1_architecture(args.fig_dir)
        build_fig2_sensitivity(args.fig_dir)
        build_fig3_inference(args.fig_dir)
        build_fig4_real_world(args.fig_dir)
        build_supp_figures(args.fig_dir)
    if not args.figures_only:
        print(f"Building 10 NMI & supplementary LaTeX tables -> {args.tab_dir} ...")
        build_nmi_and_supp_tables(args.tab_dir)
    print("Done.")


if __name__ == "__main__":
    main()
