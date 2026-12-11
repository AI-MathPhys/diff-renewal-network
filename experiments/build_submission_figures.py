"""Reproduce all 14 manuscript figures (Figs. 1-4 & S1-S10) and 10 NMI/supplementary tables.

Uses the ``diff_renewal`` library directly for live clock/sensitivity/Fisher/calibration
computations and reads the 61 SHA-256-verified benchmark archives under ``results/archived/``.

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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Wedge
import numpy as np
from scipy.linalg import expm, expm_frechet
from scipy.stats import erlang as sp_erlang, gamma as sp_gamma, lognorm as sp_lognorm

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from diff_renewal import (  # noqa: E402
    RenewalNetwork,
    calibrate_universal_pos_clock,
    erlang_generator,
    smooth_erlang_logits,
    universal_pos_clock,
)
from diff_renewal.neural_clock import survivor_phases  # noqa: E402
from diff_renewal.phase_type import mixed_erlang_components  # noqa: E402
from diff_renewal.reduction import _pos_node_chain  # noqa: E402
from experiments.neural_clocks.synthetic_benchmarks import (  # noqa: E402
    K as SYN_K,
    MEANS as SYN_MEANS,
    _LN_LOC,
    _LN_PROB,
    _LN_SIGMA2,
    ph_truth_clock,
)

ARCH = ROOT / "results" / "archived"
OUT_FIG = ROOT / "output" / "figures"
OUT_TAB = ROOT / "output" / "tables"

PAL = {
    "navy": "#1E3A5F",
    "blue": "#2563A8",
    "teal": "#0F8B6D",
    "coral": "#C4512D",
    "rust": "#C4632D",
    "amber": "#C47D18",
    "gold": "#9C8138",
    "purple": "#73429A",
    "olive": "#5A7A43",
    "slate": "#5B6B7D",
    "muted": "#94A3B8",
    "grid": "#E2E8F0",
    "ink": "#162436",
    "green": "#15803D",
    "soft_blue": "#EBF3FA",
    "soft_teal": "#E6F4F1",
    "soft_amber": "#FEF3E2",
    "soft_slate": "#F1F5F9",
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


def panel_tag(ax: plt.Axes, letter: str, title: str = "", x: float = -0.14, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.0, fontweight="bold", color=PAL["ink"], va="bottom")
    if title:
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.4, color=PAL["ink"], pad=5)


def _coxian_surv_and_deriv(stage_rates: np.ndarray, entry: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Exact survival S(t) = 1^T exp(t Q) b for a forward Coxian chain."""
    k = len(stage_rates)
    q = -np.diag(stage_rates) + np.diag(stage_rates[:-1], k=-1)
    return np.array([float(np.sum(expm(float(t) * q) @ entry)) for t in ts], dtype=float)


def _exact_erlang16_cycle_system():
    """Build exact 48-state full and 33-state symmetry-reduced 3-node Erlang-16 cycle operators."""
    k_st = 16
    q16, _ = erlang_generator(k_st, 2.0)
    q16_col = np.asarray(q16, dtype=float).T
    r_val = k_st / 2.0  # 8.0
    a48 = np.zeros((48, 48), dtype=float)
    for i in range(3):
        a48[i * 16 : (i + 1) * 16, i * 16 : (i + 1) * 16] = q16_col
        a48[((i + 1) % 3) * 16, (i + 1) * 16 - 1] += r_val
    # Derivative w.r.t. log(lambda_A): scales node 0's local block and outgoing flux
    da48 = np.zeros_like(a48)
    da48[:16, :16] = q16_col
    da48[16, 15] = r_val
    b48 = np.zeros((48, 3), dtype=float)
    for i in range(3):
        b48[i * 16, i] = 1.0
    c48 = np.kron(np.eye(3), np.ones((1, 16)))

    # Exact 33-state symmetry quotient (2 contrast copies x 16 stages + 1 total-mass invariant)
    contrasts = np.array(
        [[1.0 / np.sqrt(2.0), 1.0 / np.sqrt(6.0)], [-1.0 / np.sqrt(2.0), 1.0 / np.sqrt(6.0)], [0.0, -2.0 / np.sqrt(6.0)]]
    )
    d_mat = np.kron(contrasts, np.eye(16))
    w33 = np.vstack([d_mat.T, np.ones(48)])
    v33 = np.column_stack([d_mat, np.ones(48) / 48.0])
    cr33 = np.column_stack([c48 @ d_mat, np.ones(3) / 3.0])
    g33 = w33 @ a48 @ v33
    dg33 = w33 @ da48 @ v33
    return a48, da48, b48, c48, g33, dg33, w33, cr33


# =============================================================================
# MAIN FIGURES (Figs. 1-4)
# =============================================================================
def build_fig1_architecture(out_dir: Path) -> None:
    """Fig. 1 (5 panels, a-e): Architecture, neural renewal clocks, pipeline, capabilities & domains."""
    fig = plt.figure(figsize=(11.4, 8.2))
    gs = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1.25, 0.95, 1.35], hspace=0.34)

    # ---- Top row: Panels a & b ----
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], width_ratios=[0.92, 1.35], wspace=0.22)

    # Panel a: Hidden temporal memory (observable 4-node network + elapsed age dials)
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 6.2)
    ax_a.axis("off")
    ax_a.text(0.0, 6.05, "a  Hidden temporal memory", fontsize=9.2, fontweight="bold", color=PAL["ink"], va="top")
    ax_a.text(0.0, 5.45, "Observable states carry unmeasured elapsed ages", fontsize=7.2, color=PAL["slate"], va="top")

    nodes_xy = {"A": (2.2, 3.3), "B": (5.2, 4.5), "C": (5.2, 2.0), "D": (8.1, 3.3)}
    for u, v, rad in [("A", "B", 0.14), ("A", "C", -0.14), ("B", "D", 0.12), ("C", "D", -0.12), ("B", "C", 0.0), ("C", "A", -0.26)]:
        x0, y0 = nodes_xy[u]
        x1, y1 = nodes_xy[v]
        ax_a.add_patch(
            FancyArrowPatch(
                (x0, y0), (x1, y1),
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>,head_length=4.5,head_width=2.6",
                color=PAL["slate"], lw=1.1, shrinkA=16, shrinkB=16,
            )
        )
    for lbl, (x, y) in nodes_xy.items():
        fc = PAL["soft_blue"] if lbl == "A" else PAL["soft_slate"]
        ec = PAL["blue"] if lbl == "A" else PAL["navy"]
        ax_a.add_patch(Circle((x, y), 0.56, fc=fc, ec=ec, lw=1.3, zorder=3))
        ax_a.text(x, y, lbl, ha="center", va="center", fontsize=8.8, fontweight="bold", color=PAL["ink"], zorder=4)

    # Three elapsed-age clock dials under State A
    ax_a.text(5.0, 1.15, "Individuals in state A at elapsed ages a:", ha="center", fontsize=7.0, color=PAL["slate"])
    for idx, (age_v, frac, col) in enumerate([(0.2, 0.08, PAL["blue"]), (1.6, 0.45, PAL["teal"]), (3.1, 0.85, PAL["coral"])]):
        cx = 2.6 + idx * 2.4
        cy = 0.48
        ax_a.add_patch(Circle((cx, cy), 0.34, fc="white", ec=PAL["slate"], lw=0.8))
        ax_a.add_patch(Wedge((cx, cy), 0.32, 90.0 - 360.0 * frac, 90.0, fc=col, alpha=0.75))
        ax_a.text(cx + 0.48, cy, f"a = {age_v}", va="center", fontsize=7.0, color=PAL["ink"], fontweight="bold")

    # Panel b: Neural renewal clocks g_psi: (i, c) -> f_psi(tau | i, c)
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[0, 1], width_ratios=[1.05, 1.05], wspace=0.32)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b1.set_xlim(0, 10)
    ax_b1.set_ylim(0, 6.2)
    ax_b1.axis("off")
    ax_b1.text(0.0, 6.05, "b  Neural renewal clocks", fontsize=9.0, fontweight="bold", color=PAL["ink"], va="top")
    ax_b1.text(0.0, 5.42, r"$g_\psi:(i,c)\mapsto f_\psi(\tau\mid i,c)$", fontsize=7.2, color=PAL["slate"], va="top")
    inp_labels = ["State i", "Traits", "Exposure", "History"]
    for j, lb in enumerate(inp_labels):
        y = 4.65 - j * 1.1
        ax_b1.add_patch(FancyBboxPatch((0.2, y - 0.34), 2.5, 0.68, boxstyle="round,pad=0.08", fc=PAL["soft_slate"], ec=PAL["slate"], lw=0.8))
        ax_b1.text(1.45, y, lb, ha="center", va="center", fontsize=7.1, color=PAL["ink"])
        ax_b1.add_patch(FancyArrowPatch((2.75, y), (3.85, 3.0), arrowstyle="-|>,head_length=4,head_width=2.2", color=PAL["slate"], lw=0.85))
    ax_b1.add_patch(FancyBboxPatch((3.9, 1.65), 2.75, 2.7, boxstyle="round,pad=0.12", fc=PAL["soft_teal"], ec=PAL["teal"], lw=1.2))
    ax_b1.text(5.28, 3.0, "Shared\nneural\nclock\n" + r"$g_\psi(i,c)$", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["ink"])
    ax_b1.add_patch(FancyArrowPatch((6.72, 3.0), (7.65, 3.0), arrowstyle="-|>,head_length=4.5,head_width=2.5", color=PAL["teal"], lw=1.2))
    ax_b1.add_patch(FancyBboxPatch((7.7, 2.05), 2.15, 1.9, boxstyle="round,pad=0.1", fc=PAL["soft_blue"], ec=PAL["blue"], lw=1.0))
    ax_b1.text(8.78, 3.0, "Clock\nparams\n" + r"$(\lambda_i, w_i)$", ha="center", va="center", fontsize=7.2, color=PAL["ink"])

    ax_b2 = fig.add_subplot(gs_b[0, 1])
    t_grid = np.linspace(0.01, 5.5, 240)
    ks_arr = np.arange(16, 0, -1)
    for lbl, k_val, m_val, col in [
        (r"Context $c_1$ (fast, $k{=}3$)", 3.0, 1.2, PAL["blue"]),
        (r"Context $c_2$ (delayed, $k{=}8$)", 8.0, 2.2, PAL["teal"]),
        (r"Context $c_3$ (broad, $k{=}1.5$)", 1.5, 2.6, PAL["coral"]),
    ]:
        r_c, alpha_c = mixed_erlang_components(jnp.array(m_val), smooth_erlang_logits(jnp.array(k_val), stages=16, width=0.5))
        pdf_c = np.sum(np.asarray(alpha_c)[None, :] * sp_gamma.pdf(t_grid[:, None], a=ks_arr[None, :], scale=1.0 / float(r_c)), axis=1)
        ax_b2.plot(t_grid, pdf_c, color=col, lw=1.7, label=lbl)
    ax_b2.set_xlabel(r"Waiting time $\tau$")
    ax_b2.set_ylabel(r"Density $f_\psi(\tau\mid i,c)$")
    ax_b2.set_title("Learned conditional laws", loc="left", fontsize=7.8, color=PAL["slate"])
    ax_b2.legend(frameon=False, fontsize=6.4, loc="upper right")

    # ---- Middle row: Panel c (Differentiable probability-conserving dynamics pipeline) ----
    ax_c = fig.add_subplot(gs[1])
    ax_c.set_xlim(0, 15.0)
    ax_c.set_ylim(-0.25, 3.4)
    ax_c.axis("off")
    ax_c.text(0.0, 3.3, "c  Differentiable probability-conserving dynamics", fontsize=9.2, fontweight="bold", color=PAL["ink"], va="top")

    boxes_c = [
        (0.2, 2.35, "Graph & context\n" + r"$\mathcal{G},\,R,\,c$", PAL["soft_slate"], PAL["slate"]),
        (3.15, 2.45, "Learned clocks\n" + r"$(T_i(c),\,b_i(c))$", PAL["soft_teal"], PAL["teal"]),
        (6.2, 2.75, "Latent master eq.\n" + r"$\dot{x}=A_\theta x,\;A=T+BJ$", PAL["soft_blue"], PAL["blue"]),
        (9.55, 2.35, "Predicted occup.\n" + r"$p(t)=Cx(t)$", PAL["soft_blue"], PAL["navy"]),
        (12.5, 2.3, "Snapshot NLL\n" + r"$\mathcal{L}(\psi)$", PAL["soft_amber"], PAL["amber"]),
    ]
    for idx, (bx, bw, txt, fc, ec) in enumerate(boxes_c):
        ax_c.add_patch(FancyBboxPatch((bx, 1.15), bw, 1.35, boxstyle="round,pad=0.1", fc=fc, ec=ec, lw=1.15))
        ax_c.text(bx + bw / 2.0, 1.82, txt, ha="center", va="center", fontsize=7.6, color=PAL["ink"], fontweight="bold" if idx in (2, 4) else "normal")
        if idx < len(boxes_c) - 1:
            nx = boxes_c[idx + 1][0]
            ax_c.add_patch(FancyArrowPatch((bx + bw + 0.08, 1.82), (nx - 0.08, 1.82), arrowstyle="-|>,head_length=5,head_width=2.8", color=PAL["navy"], lw=1.2))
    # Backprop gradient arrow from Snapshot NLL back to Learned clocks
    ax_c.add_patch(
        FancyArrowPatch(
            (13.65, 1.05), (4.35, 1.05),
            connectionstyle="arc3,rad=-0.12",
            arrowstyle="-|>,head_length=5,head_width=2.8",
            color=PAL["coral"], lw=1.35, ls="--",
        )
    )
    ax_c.text(9.0, 0.02, r"End-to-end exact autodiff gradients  $\nabla_\psi \mathcal{L}$  (Diffrax / Laplace–Talbot)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=PAL["coral"])

    # ---- Bottom row: Panel d (3 live diff_renewal mini-plots) & Panel e (3 scientific application cards) ----
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], width_ratios=[1.55, 1.0], wspace=0.20)
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_bot[0, 0], wspace=0.34)

    # d1: Timing laws
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d1.text(-0.20, 1.15, "d  What DRNs recover and enable", transform=ax_d1.transAxes, fontsize=9.0, fontweight="bold", color=PAL["ink"])
    r_ref, a_ref = mixed_erlang_components(jnp.array(2.0), smooth_erlang_logits(jnp.array(8.0), stages=16, width=0.5))
    pdf_ref = np.sum(np.asarray(a_ref)[None, :] * sp_gamma.pdf(t_grid[:, None], a=ks_arr[None, :], scale=1.0 / float(r_ref)), axis=1)
    ax_d1.plot(t_grid, pdf_ref, color=PAL["blue"], lw=1.7, label="DRN (k=8)")
    ax_d1.plot(t_grid, 0.5 * np.exp(-0.5 * t_grid), color=PAL["slate"], ls="--", lw=1.2, label="Markov (k=1)")
    ax_d1.set_title("Timing laws", fontsize=7.8, color=PAL["ink"])
    ax_d1.set_xlabel(r"$\tau$")
    ax_d1.set_ylabel("Density")
    ax_d1.legend(frameon=False, fontsize=6.0)

    # d2: Age conditioning (zero-shot via survivor_phases)
    ax_d2 = fig.add_subplot(gs_d[0, 1])
    ages = np.linspace(0.0, 3.5, 70)
    dt_step = 0.5
    s_a = np.array([float(survivor_phases(r_ref, a_ref, jnp.array(a)).sum()) for a in ages])
    s_ap = np.array([float(survivor_phases(r_ref, a_ref, jnp.array(a + dt_step)).sum()) for a in ages])
    ax_d2.plot(ages, 1.0 - s_ap / np.maximum(s_a, 1e-12), color=PAL["teal"], lw=1.7, label="Renewal")
    ax_d2.plot(ages, np.full_like(ages, 1.0 - np.exp(-dt_step / 2.0)), color=PAL["slate"], ls="--", lw=1.2, label="Markov")
    ax_d2.set_title("Age conditioning", fontsize=7.8, color=PAL["ink"])
    ax_d2.set_xlabel("Elapsed age a")
    ax_d2.set_ylabel("Exit prob.")
    ax_d2.legend(frameon=False, fontsize=6.0)

    # d3: Mid-visit intervention
    ax_d3 = fig.add_subplot(gs_d[0, 2])
    t_int = np.linspace(0.0, 5.0, 120)
    t_sw = 1.2
    s_orig = np.array([float(survivor_phases(r_ref, a_ref, jnp.array(ti)).sum()) for ti in t_int])
    t_eff = np.where(t_int <= t_sw, t_int, t_sw + 0.55 * (t_int - t_sw))
    s_slow = np.array([float(survivor_phases(r_ref, a_ref, jnp.array(ti)).sum()) for ti in t_eff])
    ax_d3.plot(t_int, s_orig, color=PAL["blue"], lw=1.6, label="Original")
    ax_d3.plot(t_int, s_slow, color=PAL["purple"], ls="--", lw=1.6, label="Slower")
    ax_d3.axvline(t_sw, color=PAL["amber"], ls=":", lw=1.2)
    ax_d3.set_title("Interventions", fontsize=7.8, color=PAL["ink"])
    ax_d3.set_xlabel("Time t")
    ax_d3.set_ylabel("Survival S(t)")
    ax_d3.legend(frameon=False, fontsize=6.0)

    # Panel e: Scientific applications (3 structured cards)
    ax_e = fig.add_subplot(gs_bot[0, 1])
    ax_e.set_xlim(0, 10)
    ax_e.set_ylim(0, 6.2)
    ax_e.axis("off")
    ax_e.text(0.0, 6.15, "e  Scientific applications", fontsize=9.0, fontweight="bold", color=PAL["ink"], va="top")
    cards = [
        (3.85, "Bacterial cell cycles", "18,972 E. coli divisions (25–37 °C)\nStrict snapshot density & hazard recovery", PAL["soft_teal"], PAL["teal"]),
        (2.00, "Cell differentiation", "Human hematopoiesis (78 FACS samples)\nLineage routing & growth-aware inference", PAL["soft_blue"], PAL["blue"]),
        (0.15, "Physiological & network memory", "Sleep-EDF, 1978 Influenza, MOOC & Helpdesk\nCross-visit persistence & aged transfer", PAL["soft_amber"], PAL["amber"]),
    ]
    for cy, head, body, fc, ec in cards:
        ax_e.add_patch(FancyBboxPatch((0.15, cy), 9.6, 1.55, boxstyle="round,pad=0.1", fc=fc, ec=ec, lw=1.0))
        ax_e.text(0.55, cy + 1.15, head, fontsize=7.8, fontweight="bold", color=PAL["ink"], va="center")
        ax_e.text(0.55, cy + 0.50, body, fontsize=6.6, color=PAL["slate"], va="center", linespacing=1.3)

    save_fig(fig, out_dir, "Figure_1_DRN_vector")


def build_fig2_sensitivity(out_dir: Path) -> None:
    """Fig. 2 (7 panels, a-g): Exact sensitivity-compression obstruction, Pos-Sens multiscale & S4D."""
    bt = load_json("r7_theory_bt_separation.json")
    ms_aud = load_json("nmi_possens_multiscale_moment_audit.json")
    ssm = load_json("nmi_ssm_trained_adaptation.json")

    fig = plt.figure(figsize=(12.0, 9.6))
    gs_root = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1.12, 1.12, 1.08], hspace=0.42)

    # ---- Row 1: Panels a, b, c ----
    gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_root[0], width_ratios=[1.55, 0.92, 1.05], wspace=0.30)

    # Panel a: EXACT 48-vs-33 Erlang-16 cycle nominal occupation & local rate sensitivity via expm_frechet
    a48, da48, b48, c48, g33, dg33, w33, cr33 = _exact_erlang16_cycle_system()
    ts_e16 = np.linspace(0.0, 6.0, 121)
    p_full_b, p_red_b = [], []
    s_full_b, s_red_b = [], []
    max_nom_err = 0.0
    for t in ts_e16:
        e_f, df_f = expm_frechet(t * a48, t * da48)
        e_r, df_r = expm_frechet(t * g33, t * dg33)
        pf = c48 @ e_f @ b48
        pr = cr33 @ e_r @ (w33 @ b48)
        sf = c48 @ df_f @ b48
        sr = cr33 @ df_r @ (w33 @ b48)
        max_nom_err = max(max_nom_err, float(np.max(np.abs(pf - pr))))
        # Entry in A (col 0), observe B (row 1)
        p_full_b.append(float(pf[1, 0]))
        p_red_b.append(float(pr[1, 0]))
        s_full_b.append(float(sf[1, 0]))
        s_red_b.append(float(sr[1, 0]))
    assert max_nom_err < 1e-12

    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r1[0, 0], wspace=0.32)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a1.plot(ts_e16, p_full_b, color=PAL["blue"], lw=2.0, label="Full 48")
    ax_a1.plot(ts_e16, p_red_b, color=PAL["coral"], ls="--", lw=1.6, label="Predictive 33")
    ax_a1.text(0.04, 0.90, r"$\max|\Delta p|<10^{-12}$", transform=ax_a1.transAxes, fontsize=6.6, color=PAL["teal"], fontweight="bold")
    ax_a1.set_xlabel("Time t")
    ax_a1.set_ylabel(r"Occupation $p_B(t\mid A)$")
    ax_a1.set_title("Nominal prediction", fontsize=7.8, color=PAL["slate"])
    ax_a1.legend(frameon=False, fontsize=6.3, loc="lower right")
    ax_a1.text(-0.22, 1.14, "a  Same prediction, different parameter sensitivities (48 -> 33)", transform=ax_a1.transAxes, fontsize=8.8, fontweight="bold", color=PAL["ink"])

    ax_a2 = fig.add_subplot(gs_a[0, 1])
    ax_a2.plot(ts_e16, s_full_b, color=PAL["blue"], lw=2.0, label="Full 48")
    ax_a2.plot(ts_e16, s_red_b, color=PAL["coral"], ls="--", lw=1.6, label="Predictive 33")
    ax_a2.fill_between(ts_e16, s_full_b, s_red_b, color=PAL["coral"], alpha=0.16, label="Exact defect")
    ax_a2.axhline(0.0, color=PAL["slate"], lw=0.6, alpha=0.5)
    ax_a2.set_xlabel("Time t")
    ax_a2.set_ylabel(r"$\partial p_B/\partial \log \lambda_A$")
    ax_a2.set_title("Local rate sensitivity", fontsize=7.8, color=PAL["slate"])
    ax_a2.legend(frameon=False, fontsize=6.2, loc="upper right")

    # Panel b: Hidden dynamical modes (exact eigenvalues of a48 vs g33)
    ax_b = fig.add_subplot(gs_r1[0, 1])
    eig_full = np.linalg.eigvals(a48)
    eig_red = np.linalg.eigvals(g33)
    is_retained = np.array([np.min(np.abs(eig_red - z)) < 1e-6 for z in eig_full])
    th_circ = np.linspace(0.0, 2.0 * np.pi, 200)
    ax_b.plot(-8.0 + 8.0 * np.cos(th_circ), 8.0 * np.sin(th_circ), color=PAL["grid"], lw=0.9, zorder=1)
    ax_b.scatter(eig_full[is_retained].real, eig_full[is_retained].imag, s=16, color=PAL["blue"], label=f"Retained ({int(is_retained.sum())})", zorder=3)
    ax_b.scatter(eig_full[~is_retained].real, eig_full[~is_retained].imag, s=28, marker="x", lw=1.4, color=PAL["coral"], label=f"Restored ({int((~is_retained).sum())})", zorder=4)
    ax_b.set_aspect("equal", adjustable="datalim")
    ax_b.set_xlabel(r"$\mathrm{Re}(s)$")
    ax_b.set_ylabel(r"$\mathrm{Im}(s)$")
    ax_b.set_title("b  Hidden dynamical modes", loc="left", fontweight="bold", fontsize=8.4)
    ax_b.legend(frameon=False, fontsize=6.3, loc="lower left")

    # Panel c: Near-cancellation obstruction (3-state Erlang-4 cycle)
    ax_c = fig.add_subplot(gs_r1[0, 2])
    sw = bt["symmetric_cycles"]["K4"]["sweep"]
    deltas = [r["delta"] for r in sw]
    ax_c.loglog(deltas, [r["fwd_hinf"] for r in sw], "o-", color=PAL["blue"], ms=4, lw=1.5, label=r"Forward $H_\infty$ ($O(\delta)$)")
    ax_c.loglog(deltas, [r["err_frozen"] for r in sw], "s-", color=PAL["coral"], ms=4, lw=1.5, label=r"Frozen sens. $L^2$ ($\Omega(1)$)")
    ax_c.loglog(deltas, [r["err_rebal"] for r in sw], "^--", color=PAL["purple"], ms=4, lw=1.5, label=r"Rebal. sens. $L^2$ ($\Omega(1)$)")
    ax_c.invert_xaxis()
    ax_c.set_xlabel(r"Detuning $\delta$")
    ax_c.set_ylabel("Error norm")
    ax_c.set_title("c  Near-cancellation obstruction", loc="left", fontweight="bold", fontsize=8.4)
    ax_c.legend(frameon=False, fontsize=6.2, loc="lower left")

    # ---- Row 2: Panels d & e ----
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[1], width_ratios=[1.15, 1.35], wspace=0.28)

    # Panel d: Positive sensitivity-aware reduction (20 -> 8 stage calibration curves at c=6)
    cal = ms_aud["calibration_curves_k6"]
    t_cal = np.asarray(cal["t"], dtype=float)
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r2[0, 0], wspace=0.34)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d1.plot(t_cal, cal["ref_surv"], color=PAL["ink"], lw=2.0, label="Ref (20)")
    ax_d1.plot(t_cal, cal["pos_sens_surv"], color=PAL["teal"], ls="--", lw=1.6, label="Pos-Sens (8)")
    ax_d1.plot(t_cal, cal["pos_fwd_surv"], color=PAL["amber"], ls=":", lw=1.6, label="Pos-Fwd (8)")
    ax_d1.set_xlabel("Time / mean")
    ax_d1.set_ylabel("Survival S(t)")
    ax_d1.set_title("Match survival", fontsize=7.8, color=PAL["slate"])
    ax_d1.legend(frameon=False, fontsize=6.0)
    ax_d1.text(-0.22, 1.14, "d  Positive sensitivity-aware reduction (20 -> 8 stages, c = 6)", transform=ax_d1.transAxes, fontsize=8.6, fontweight="bold", color=PAL["ink"])

    ax_d2 = fig.add_subplot(gs_d[0, 1])
    ax_d2.plot(t_cal, cal["ref_ds_dlogk"], color=PAL["ink"], lw=2.0, label="Ref (20)")
    ax_d2.plot(t_cal, cal["pos_sens_ds_dlogk"], color=PAL["teal"], ls="--", lw=1.6, label="Pos-Sens")
    ax_d2.plot(t_cal, cal["pos_fwd_ds_dlogk"], color=PAL["amber"], ls=":", lw=1.6, label="Pos-Fwd")
    ax_d2.axhline(0.0, color=PAL["slate"], lw=0.6, alpha=0.5)
    ax_d2.set_xlabel("Time / mean")
    ax_d2.set_ylabel(r"$\partial S / \partial \log c$")
    ax_d2.set_title("Match coordinate sens.", fontsize=7.8, color=PAL["slate"])

    # Panel e: Recovery of multiscale timing mechanisms (canonical moment-audit archive!)
    ax_e = fig.add_subplot(gs_r2[0, 1])
    rs = ms_aud["recovery_summary"]
    m_rows = [
        ("full_63", "Full (63)", PAL["blue"]),
        ("hyper_pos_sens_27", "Hyper-Pos-Sens (27)", PAL["teal"]),
        ("hyper_pos_fwd_27", "Hyper-Pos-Fwd (27)", PAL["amber"]),
        ("balanced_trunc_27", "Balanced trunc. (27)", PAL["coral"]),
        ("plain_me_trunc_27", "ME truncation (27)", PAL["muted"]),
        ("plain_me_moment_27", "ME moment-match (27)", PAL["slate"]),
    ]
    y_e = np.arange(len(m_rows))[::-1]
    mapped_vals = [100.0 * rs[k]["rel_mapped_moment_shape_rms"]["median"] for k, _, _ in m_rows]
    ax_e.barh(y_e, mapped_vals, height=0.58, color=[c for _, _, c in m_rows], alpha=0.88)
    ax_e.set_yticks(y_e)
    ax_e.set_yticklabels([lbl for _, lbl, _ in m_rows], fontsize=7.2)
    ax_e.set_xlabel("Mapped slow-clock moment-shape error (%)")
    ax_e.set_xlim(0.0, 104.0)
    ax_e.set_ylim(-0.75, len(m_rows) + 0.15)
    ax_e.set_title("e  Recovery of multiscale timing mechanisms (30 datasets)", loc="left", fontweight="bold", fontsize=8.4)
    ax_e.text(65.5, len(m_rows) - 0.25, "Map. | Tot.m | Tot.k | Neg", fontsize=6.2, fontweight="bold", color=PAL["slate"])
    realized_valid = {"full_63", "hyper_pos_sens_27", "hyper_pos_fwd_27"}
    for yi, (mk, _, _), mv in zip(y_e, m_rows, mapped_vals):
        ng = int(rs[mk]["early_negativity_count"])
        if mk in realized_valid:
            tm_s = f"{100.0 * rs[mk]['rel_total_mean_rms']['median']:3.1f}%"
            tk_s = f"{100.0 * rs[mk]['rel_total_moment_shape_rms']['median']:4.1f}%"
        else:
            tm_s = "  — "
            tk_s = "  —  "
        ax_e.text(65.5, yi, f"{mv:4.1f}% | {tm_s} | {tk_s} | {ng}/30", va="center", fontsize=6.3, color=PAL["coral"] if ng > 0 else PAL["ink"])
    ax_e.text(65.5, -0.68, "—: realized-law moments not reported.", fontsize=5.6, color=PAL["slate"])

    # ---- Row 3: Panels f & g ----
    gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[2], width_ratios=[0.95, 1.55], wspace=0.28)

    # Panel f: Preserving shape sensitivity across slow/fast ratio (canonical moment-audit archive!)
    ax_f = fig.add_subplot(gs_r3[0, 0])
    sw_m = ms_aud["stiffness_sweep"]
    ratios = [r["ratio_fs"] for r in sw_m]
    jac_s = [r["hyper_pos_sens_27"]["max_jac_defect_shape"] for r in sw_m]
    jac_f = [r["hyper_pos_fwd_27"]["max_jac_defect_shape"] for r in sw_m]
    ax_f.plot(ratios, jac_f, "s--", color=PAL["amber"], lw=1.6, ms=4.5, label="Hyper-Pos-Fwd")
    ax_f.plot(ratios, jac_s, "o-", color=PAL["teal"], lw=1.8, ms=4.5, label="Hyper-Pos-Sens")
    ax_f.fill_between(ratios, jac_s, jac_f, color=PAL["teal"], alpha=0.14)
    ax_f.set_xscale("log")
    ax_f.set_xticks(ratios)
    ax_f.set_xticklabels([f"{int(r)}x" for r in ratios])
    ax_f.set_xlabel("Slow / fast mean ratio")
    ax_f.set_ylabel("Max. coord. Jacobian defect")
    ax_f.set_title("f  Preserving shape sensitivity", loc="left", fontweight="bold", fontsize=8.4)
    ax_f.legend(frameon=False, fontsize=6.6, loc="upper right")

    # Panel g: Neural state-space models (r=12 post-shift MSE vs source excess MSE Delta_A)
    gs_g = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r3[0, 1], width_ratios=[1.25, 0.95], wspace=0.14)
    ax_g1 = fig.add_subplot(gs_g[0, 0])
    b12 = ssm["full_finetune_by_budget"]["12"]
    full_ref = b12["full"]["final_mse_B"]["median"]
    ax_g1.axhline(full_ref, color=PAL["blue"], ls="--", lw=1.1, label=f"Unpruned 24 ({full_ref:.5f})")
    rules_g = [
        ("hankel_pruned", "Hankel", PAL["purple"], "^"),
        ("sens_fisher_pruned", "Marginal grad*", PAL["rust"], "v"),
        ("sens_struct_pruned", "Spectral cov.", PAL["olive"], "D"),
        ("random_pruned", "Random", PAL["slate"], "o"),
        ("sens_omp_pruned", "Sens-OMP*", PAL["teal"], "s"),
    ]
    for rk, lbl, col, mk in rules_g:
        dx = b12[rk]["preshift_delta_A"]
        dy = b12[rk]["final_mse_B"]
        ax_g1.errorbar(
            dx["median"], dy["median"],
            xerr=[[max(dx["median"] - dx["q25"], 0.0)], [max(dx["q75"] - dx["median"], 0.0)]],
            yerr=[[max(dy["median"] - dy["q25"], 0.0)], [max(dy["q75"] - dy["median"], 0.0)]],
            fmt=mk, color=col, ms=5.5, lw=1.2, capsize=2.5, label=lbl, zorder=4,
        )
    ax_g1.set_xscale("log")
    ax_g1.set_yscale("log")
    ax_g1.set_xlabel(r"Source excess MSE $\Delta_A$")
    ax_g1.set_ylabel("Post-shift test MSE (Regime B)")
    ax_g1.set_title("g  Neural state-space models (r = 12 of 24)", loc="left", fontweight="bold", fontsize=8.4)
    ax_g1.legend(frameon=False, fontsize=5.8, loc="lower left")

    ax_g2 = fig.add_subplot(gs_g[0, 1])
    ax_g2.set_xlim(0.0, 1.0)
    ax_g2.set_ylim(0.0, 1.0)
    ax_g2.axis("off")
    ax_g2.text(0.02, 0.94, "r = 12 Pruning Rule", fontsize=7.0, fontweight="bold", color=PAL["ink"])
    ax_g2.text(0.62, 0.94, "B-MSE", fontsize=7.0, fontweight="bold", color=PAL["ink"])
    ax_g2.plot([0.0, 0.98], [0.87, 0.87], color=PAL["slate"], lw=0.7)
    for idx, (rk, lbl, col, _) in enumerate(rules_g):
        y = 0.74 - idx * 0.14
        val = b12[rk]["final_mse_B"]["median"]
        ax_g2.text(0.02, y, lbl, fontsize=6.9, color=col, fontweight="bold" if rk == "sens_omp_pruned" else "normal")
        ax_g2.text(0.62, y, f"{val:.5f}", fontsize=6.9, color=PAL["ink"], fontweight="bold" if rk == "sens_omp_pruned" else "normal")
    ax_g2.text(0.02, 0.04, "* Uses 4 shifted-regime probes\n  Full 24 ref: 0.00043", fontsize=6.0, color=PAL["slate"])

    save_fig(fig, out_dir, "Figure_2_DRN_sensitivity_compression")


def build_fig3_inference(out_dir: Path) -> None:
    """Fig. 3 (7 panels, a-g): Fisher inference, moment-matched clocks, nonlinear context & transfer."""
    fc = load_json("fisher_fitted_clocks_60datasets.json")
    ff = load_json("fisher_full_cohort_analysis.json")
    nms = load_json("neural_memory_summary.json")
    mnb = load_json("modern_neural_baselines.json")
    nsm = load_json("nmi_neural_semi_markov_baselines.json")
    eff = load_json("nmi_effective_age_smm.json")
    nlc = load_json("nmi_nonlinear_contextual_clocks.json")

    fig = plt.figure(figsize=(12.2, 10.6))
    gs_root = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1.12, 1.15, 1.12], hspace=0.44)

    # ---- Row 1: Panels a, b, c ----
    gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_root[0], width_ratios=[0.88, 1.48, 1.18], wspace=0.30)

    # Panel a: Infer clocks schematic (cyclic 3-node + branching 4-node + snapshot cohorts)
    ax_a = fig.add_subplot(gs_r1[0, 0])
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 8.0)
    ax_a.axis("off")
    ax_a.text(0.0, 7.9, "a  Infer clocks from snapshots", fontsize=8.6, fontweight="bold", color=PAL["ink"], va="top")
    # Cyclic 3-node
    ax_a.text(2.5, 6.8, "Cyclic (3-node)", ha="center", fontsize=6.8, color=PAL["slate"], fontweight="bold")
    cyc_xy = {"A": (2.5, 5.9), "B": (1.1, 4.3), "C": (3.9, 4.3)}
    for u, v in [("A", "B"), ("B", "C"), ("C", "A")]:
        ax_a.add_patch(FancyArrowPatch(cyc_xy[u], cyc_xy[v], arrowstyle="-|>,head_length=4,head_width=2.2", color=PAL["blue"], lw=1.0, shrinkA=11, shrinkB=11))
    for k, (x, y) in cyc_xy.items():
        ax_a.add_patch(Circle((x, y), 0.42, fc=PAL["soft_blue"], ec=PAL["blue"], lw=1.0, zorder=3))
        ax_a.text(x, y, k, ha="center", va="center", fontsize=7.0, fontweight="bold", color=PAL["ink"], zorder=4)
    # Branching 4-node
    ax_a.text(7.5, 6.8, "Branching (4-node)", ha="center", fontsize=6.8, color=PAL["slate"], fontweight="bold")
    br_xy = {"1": (7.5, 6.1), "2": (6.1, 4.9), "3": (8.9, 4.9), "4": (7.5, 3.8)}
    for u, v in [("1", "2"), ("1", "3"), ("2", "4"), ("3", "4")]:
        ax_a.add_patch(FancyArrowPatch(br_xy[u], br_xy[v], arrowstyle="-|>,head_length=4,head_width=2.2", color=PAL["teal"], lw=1.0, shrinkA=11, shrinkB=11))
    for k, (x, y) in br_xy.items():
        ax_a.add_patch(Circle((x, y), 0.38, fc=PAL["soft_teal"], ec=PAL["teal"], lw=1.0, zorder=3))
        ax_a.text(x, y, k, ha="center", va="center", fontsize=6.8, fontweight="bold", color=PAL["ink"], zorder=4)
    # Independent cohorts bar diagram
    ax_a.add_patch(FancyBboxPatch((0.4, 0.4), 9.2, 2.5, boxstyle="round,pad=0.1", fc=PAL["soft_slate"], ec=PAL["slate"], lw=0.8))
    ax_a.text(5.0, 2.45, "Independent destructive snapshot cohorts", ha="center", fontsize=6.8, fontweight="bold", color=PAL["ink"])
    for idx, t_lbl in enumerate([r"$t_1$", r"$t_2$", r"$t_3$", r"$t_4$"]):
        bx = 1.2 + idx * 2.1
        heights = [0.75 - 0.14 * idx, 0.20 + 0.12 * idx, 0.15 + 0.08 * idx]
        for j, (h, col) in enumerate(zip(heights, [PAL["blue"], PAL["teal"], PAL["coral"]])):
            ax_a.add_patch(FancyBboxPatch((bx + j * 0.38, 0.95), 0.30, max(h, 0.1), boxstyle="square,pad=0", fc=col, ec="none", alpha=0.85))
        ax_a.text(bx + 0.48, 0.60, t_lbl, ha="center", fontsize=6.8, color=PAL["ink"])

    # Panel b: Recover timing parameters across 210 clocks (60 paired Fisher datasets)
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r1[0, 1], wspace=0.34)
    tr_m, drn_m, nm_m = [], [], []
    tr_k, drn_k, nm_k = [], [], []
    for ds in fc["datasets"]:
        tr_m.extend(ds["truth"]["means"])
        drn_m.extend(ds["drn_fisher"]["means"])
        nm_m.extend(ds["nomass_fisher"]["means"])
        tr_k.extend(ds["truth"]["shapes"])
        drn_k.extend(ds["drn_fisher"]["shapes"])
        nm_k.extend(ds["nomass_fisher"]["shapes"])
    tr_m, drn_m, nm_m = map(np.asarray, (tr_m, drn_m, nm_m))
    tr_k, drn_k, nm_k = map(np.asarray, (tr_k, drn_k, nm_k))

    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b1.scatter(tr_m, nm_m, s=11, alpha=0.45, color=PAL["rust"], marker="^", label="NoMaSS")
    ax_b1.scatter(tr_m, drn_m, s=11, alpha=0.65, color=PAL["blue"], marker="o", label="DRN")
    mlim = [0.0, float(max(tr_m.max(), drn_m.max(), nm_m.max())) * 1.05]
    ax_b1.plot(mlim, mlim, ls="--", color=PAL["slate"], lw=0.9)
    ax_b1.set_xlim(mlim)
    ax_b1.set_ylim(mlim)
    ax_b1.set_xlabel("True mean")
    ax_b1.set_ylabel("Inferred mean")
    ax_b1.set_title("Mean residence time", fontsize=7.6, color=PAL["slate"])
    ax_b1.legend(frameon=False, fontsize=6.2, loc="upper left")
    ax_b1.text(-0.24, 1.14, "b  Recover timing parameters (210 clocks, 60 paired sets)", transform=ax_b1.transAxes, fontsize=8.5, fontweight="bold", color=PAL["ink"])

    ax_b2 = fig.add_subplot(gs_b[0, 1])
    ax_b2.scatter(tr_k, nm_k, s=11, alpha=0.45, color=PAL["rust"], marker="^", label="NoMaSS (7.7%)")
    ax_b2.scatter(tr_k, drn_k, s=11, alpha=0.65, color=PAL["blue"], marker="o", label="DRN (4.5%)")
    klim = [0.0, float(max(tr_k.max(), np.percentile(drn_k, 99), np.percentile(nm_k, 99))) * 1.08]
    ax_b2.plot(klim, klim, ls="--", color=PAL["slate"], lw=0.9)
    ax_b2.set_xlim(klim)
    ax_b2.set_ylim(klim)
    ax_b2.set_xlabel("True shape k")
    ax_b2.set_ylabel("Inferred shape k")
    ax_b2.set_title("Timing shape k", fontsize=7.6, color=PAL["slate"])
    ax_b2.legend(frameon=False, fontsize=6.0, loc="upper left")

    # Panel c: Choose observations (live A-optimal Fisher allocation via diff_renewal + joint recovery bars)
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_r1[0, 2], height_ratios=[1.15, 0.95], hspace=0.48)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    # Compute live convex A-optimal Fisher allocation using diff_renewal.RenewalNetwork
    br_ds = next(d for d in fc["datasets"] if d["case"] == "branching_broad")
    net_br = RenewalNetwork(n_nodes=4, edges=[(0, 1), (0, 2), (1, 3), (2, 3)], stages=10)
    preps_br = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    ts_br = np.linspace(0.25, 6.0, 24)
    des_br = net_br.optimal_design(
        np.asarray(br_ds["truth"]["means"], dtype=float),
        np.asarray(br_ds["truth"]["shapes"], dtype=float),
        preps_br,
        ts_br,
        budget=4800,
        interest="shapes",
    )
    alloc_grid = np.asarray(des_br["counts"], dtype=float).reshape(3, len(ts_br))
    ax_c1.imshow(alloc_grid, aspect="auto", cmap="YlGnBu", interpolation="nearest")
    ax_c1.grid(False)
    ax_c1.set_yticks([0, 1, 2])
    ax_c1.set_yticklabels(["Prep 1", "Prep 2", "Prep 3"], fontsize=6.4)
    ax_c1.set_xticks([0, 11, 23])
    ax_c1.set_xticklabels([f"{ts_br[0]:.1f}", f"{ts_br[11]:.1f}", f"{ts_br[-1]:.1f}"], fontsize=6.4)
    ax_c1.set_xlabel("Snapshot time t", fontsize=6.8)
    ax_c1.set_title("c  Choose observations (Fisher allocation)", loc="left", fontweight="bold", fontsize=8.3)

    ax_c2 = fig.add_subplot(gs_c[1, 0])
    ff_m = ff["overall"]["all_ten"]["methods"]
    rec_rows = [
        ("DRN uniform", int(ff_m["phase"]["uniform"]["successes"]["both"]), PAL["muted"]),
        ("NoMaSS Fisher", int(ff_m["nomass"]["joint"]["successes"]["both"]), PAL["rust"]),
        ("DRN Fisher", int(ff_m["phase"]["joint"]["successes"]["both"]), PAL["teal"]),
    ]
    y_c = np.arange(len(rec_rows))
    ax_c2.barh(y_c, [v for _, v, _ in rec_rows], height=0.58, color=[c for _, _, c in rec_rows])
    ax_c2.set_yticks(y_c)
    ax_c2.set_yticklabels([lbl for lbl, _, _ in rec_rows], fontsize=6.8)
    ax_c2.set_xlim(0, 68)
    ax_c2.set_xlabel("Joint recovery (of 60 sets)", fontsize=6.8)
    for yi, (_, v, _) in zip(y_c, rec_rows):
        ax_c2.text(v + 1.0, yi, f"{v}/60", va="center", fontsize=6.8, fontweight="bold", color=PAL["ink"])

    # ---- Row 2: Panels d & e ----
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[1], width_ratios=[1.15, 1.35], wspace=0.28)

    # Panel d: Recovery beyond mean & variance (exact PH moment-matched densities + early-exit contrast bars)
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r2[0, 0], width_ratios=[1.1, 1.0], wspace=0.34)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    tau_d = np.linspace(0.01, 4.5, 220)
    k_vec_syn = np.arange(SYN_K, 0, -1)
    for trait_v, lbl, col in [(-1.0, "Trait -1", PAL["blue"]), (1.0, "Trait +1", PAL["purple"])]:
        rates_t, alpha_t = ph_truth_clock(trait_v, 0.0)
        dens_mean = np.mean(
            [sp_erlang.pdf(tau_d[:, None], k_vec_syn[None, :], scale=1.0 / rates_t[node]) @ alpha_t for node in range(3)],
            axis=0,
        )
        ax_d1.plot(tau_d, dens_mean, color=col, lw=1.7, label=lbl)
        if trait_v < 0:
            ax_d1.fill_between(tau_d[tau_d <= 0.5], 0.0, dens_mean[tau_d <= 0.5], color=col, alpha=0.20)
    ax_d1.axvline(0.5, color=PAL["slate"], ls=":", lw=0.9)
    ax_d1.set_xlabel("Residence time")
    ax_d1.set_ylabel("Mean density (A–C)")
    ax_d1.set_title("Moment-matched laws", fontsize=7.6, color=PAL["slate"])
    ax_d1.legend(frameon=False, fontsize=6.2)
    ax_d1.text(-0.24, 1.14, "d  Recovery beyond mean and variance", transform=ax_d1.transAxes, fontsize=8.5, fontweight="bold", color=PAL["ink"])

    ax_d2 = fig.add_subplot(gs_d[0, 1])
    ea_ph05 = eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_neural_smm"]["0.05"]["summary"]
    ec_ph05 = eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_entry_ctx_smm"]["0.05"]["summary"]
    wc_ph = nsm["studies"]["primary"]["neural_smm_volterra"]["summary"]
    drn_eg = nms["primary"]["models"]["neural_phase"]["clock"]["early_gap"]
    ms_eg = nms["primary"]["models"]["mean_shape"]["clock"]["early_gap"]
    ee_rows = [
        ("Moment-PH", 100 * ms_eg["median"], 100 * ms_eg["q25"], 100 * ms_eg["q75"], PAL["muted"]),
        ("EffAge+entry", ec_ph05["half_unit_exit_contrast_pp"]["median"], ec_ph05["half_unit_exit_contrast_pp"]["q25"], ec_ph05["half_unit_exit_contrast_pp"]["q75"], PAL["gold"]),
        ("EffAge-SMM", ea_ph05["half_unit_exit_contrast_pp"]["median"], ea_ph05["half_unit_exit_contrast_pp"]["q25"], ea_ph05["half_unit_exit_contrast_pp"]["q75"], PAL["rust"]),
        ("Wall-clock", wc_ph["half_unit_exit_contrast_pp"]["median"], wc_ph["half_unit_exit_contrast_pp"]["q25"], wc_ph["half_unit_exit_contrast_pp"]["q75"], PAL["purple"]),
        ("Cond. DRN", 100 * drn_eg["median"], 100 * drn_eg["q25"], 100 * drn_eg["q75"], PAL["teal"]),
    ]
    y_d2 = np.arange(len(ee_rows))
    ax_d2.axvline(8.10, color=PAL["ink"], ls="--", lw=1.1, label="Truth (8.10)")
    for yi, (_, med, q25, q75, col) in zip(y_d2, ee_rows):
        ax_d2.barh(yi, med, height=0.55, color=col, alpha=0.85)
        ax_d2.errorbar(med, yi, xerr=[[max(med - q25, 0.0)], [max(q75 - med, 0.0)]], fmt="none", ecolor=PAL["ink"], elinewidth=1.0, capsize=2.0)
    ax_d2.set_yticks(y_d2)
    ax_d2.set_yticklabels([r[0] for r in ee_rows], fontsize=6.6)
    ax_d2.set_xlabel(r"$\Delta F(0.5)$ (pp)")
    ax_d2.set_title("Early-exit contrast", fontsize=7.6, color=PAL["slate"])
    ax_d2.legend(frameon=False, fontsize=6.0, loc="lower right")

    # Panel e: Learn contextual timing laws (25 withheld contexts, 75 laws, 10 paired seeds)
    gs_e = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r2[0, 1], width_ratios=[1.1, 1.0], wspace=0.34)
    me_nlc = nlc["regimes"]["mixed_erlang"]
    ln_nlc = nlc["regimes"]["lognormal_mixture"]

    ax_e1 = fig.add_subplot(gs_e[0, 0])
    ctx_models = [
        ("neural_mean_shape_drn", "Mean-shape\nDRN"),
        ("context_neural_smm", "Neural-\nSMM"),
        ("neural_mixture_drn", "Mixture\nDRN"),
    ]
    xe = np.arange(len(ctx_models))
    w_e = 0.34
    me_vals = [me_nlc["models"][k]["e_dist"]["median"] for k, _ in ctx_models]
    ln_vals = [ln_nlc["models"][k]["e_dist"]["median"] for k, _ in ctx_models]
    ax_e1.bar(xe - w_e / 2, me_vals, w_e, color=PAL["blue"], label="Mixed Erlang")
    ax_e1.bar(xe + w_e / 2, ln_vals, w_e, color=PAL["rust"], label="Lognormal mix.")
    for xi, (mv, lv) in enumerate(zip(me_vals, ln_vals)):
        ax_e1.text(xi - w_e / 2, mv + 0.003, f"{mv:.3f}", ha="center", fontsize=5.8, color=PAL["ink"])
        ax_e1.text(xi + w_e / 2, lv + 0.003, f"{lv:.3f}", ha="center", fontsize=5.8, color=PAL["ink"])
    ax_e1.set_xticks(xe)
    ax_e1.set_xticklabels([lbl for _, lbl in ctx_models], fontsize=6.7)
    ax_e1.set_ylim(0.0, 0.132)
    ax_e1.set_ylabel(r"Normalized $W_1$ / true mean")
    ax_e1.set_title("Held-out law recovery", fontsize=7.6, color=PAL["slate"])
    ax_e1.legend(frameon=False, fontsize=6.0, loc="upper right")
    ax_e1.text(-0.24, 1.14, "e  Learn contextual timing laws (25 unseen contexts, 75 laws)", transform=ax_e1.transAxes, fontsize=8.5, fontweight="bold", color=PAL["ink"])

    ax_e2 = fig.add_subplot(gs_e[0, 1])
    st_y = np.array([2.0, 1.0, 0.0])
    t_duv = me_nlc["ground_truth_offgrid"]["duv_logm"]
    ax_e2.axvline(0.0, color=PAL["slate"], lw=0.7, alpha=0.6)
    ax_e2.scatter(t_duv, st_y, marker="D", s=40, color=PAL["ink"], label="Truth", zorder=5)
    for off, reg_d, col, mk, mfc, lbl in [
        (0.14, me_nlc, PAL["teal"], "o", PAL["teal"], "DRN (ME)"),
        (-0.14, ln_nlc, PAL["teal"], "s", "white", "DRN (LN)"),
    ]:
        md = reg_d["models"]["neural_mixture_drn"]["duv_logm_by_state"]
        meds = [md[i]["median"] for i in range(3)]
        lo = [max(md[i]["median"] - md[i]["q25"], 0.0) for i in range(3)]
        hi = [max(md[i]["q75"] - md[i]["median"], 0.0) for i in range(3)]
        ax_e2.errorbar(meds, st_y + off, xerr=[lo, hi], fmt=mk, color=col, mfc=mfc, ms=4.5, lw=1.1, capsize=2.0, label=lbl, zorder=4)
    ax_e2.set_yticks(st_y)
    ax_e2.set_yticklabels(["State A", "State B", "State C"], fontsize=6.9)
    ax_e2.set_xlabel(r"Off-grid $D_{uv}\log m_i$")
    ax_e2.set_title("Interaction contrasts", fontsize=7.6, color=PAL["slate"])
    ax_e2.legend(frameon=False, fontsize=5.8, loc="lower left")

    # ---- Row 3: Panels f & g ----
    gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[2], width_ratios=[1.25, 1.25], wspace=0.28)

    # Panel f: Predict under unseen ages and exposure pulses (State A occupancy + Pulse-induced change pp)
    gs_f = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r3[0, 0], wspace=0.34)
    rt = eff["reference_trajectories"]
    times = np.asarray(rt["times"], dtype=float)
    tr_p = np.asarray(rt["ph"]["truth_pulse_trait_m1_stateA"], dtype=float)
    tr_eff = 100.0 * np.asarray(rt["ph"]["truth_pulse_effect_trait_m1_stateA"], dtype=float)
    drn_p = np.median(np.asarray(rt["ph"]["neural_phase"]["pulse_trait_m1_stateA_all_seeds"]), axis=0)
    drn_eff = 100.0 * np.median(np.asarray(rt["ph"]["neural_phase"]["pulse_effect_trait_m1_stateA_all_seeds"]), axis=0)
    ea_tr = eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_neural_smm"]["0.05"]["trajectories"]
    ec_tr = eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_entry_ctx_smm"]["0.05"]["trajectories"]
    ea_p = np.median(np.asarray(ea_tr["pulse_trait_m1_stateA_all_seeds"]), axis=0)
    ea_eff = 100.0 * np.median(np.asarray(ea_tr["pulse_effect_trait_m1_stateA_all_seeds"]), axis=0)
    ec_p = np.median(np.asarray(ec_tr["pulse_trait_m1_stateA_all_seeds"]), axis=0)
    ec_eff = 100.0 * np.median(np.asarray(ec_tr["pulse_effect_trait_m1_stateA_all_seeds"]), axis=0)
    wc_p = np.median(np.asarray(nsm["studies"]["primary"]["neural_smm_volterra"]["pulse_trait_m1_stateA_all_seeds"]), axis=0)

    ax_f1 = fig.add_subplot(gs_f[0, 0])
    ax_f1.axvspan(0.5, 1.5, color=PAL["soft_amber"], alpha=0.75)
    ax_f1.plot(times, tr_p, color=PAL["ink"], lw=2.0, label="Truth")
    ax_f1.plot(times, drn_p, color=PAL["teal"], ls="--", lw=1.6, label="DRN")
    ax_f1.plot(times, ea_p, color=PAL["rust"], ls="-.", lw=1.4, label="EffAge")
    ax_f1.plot(times, ec_p, color=PAL["gold"], ls=":", lw=1.5, label="+ entry")
    ax_f1.plot(times, wc_p, color=PAL["purple"], ls=":", lw=1.5, label="Wall-clock")
    ax_f1.set_xlabel("Time after prep.")
    ax_f1.set_ylabel(r"State A occ. $P_{AA}$")
    ax_f1.set_title("Aged-pulse trajectory", fontsize=7.6, color=PAL["slate"])
    ax_f1.legend(frameon=False, fontsize=5.8, loc="upper right")
    ax_f1.text(-0.24, 1.14, "f  Predict under unseen ages & exposure pulses (age 1.5)", transform=ax_f1.transAxes, fontsize=8.5, fontweight="bold", color=PAL["ink"])

    ax_f2 = fig.add_subplot(gs_f[0, 1])
    ax_f2.axvspan(0.5, 1.5, color=PAL["soft_amber"], alpha=0.75)
    ax_f2.axhline(0.0, color=PAL["slate"], lw=0.6, alpha=0.6)
    ax_f2.plot(times, tr_eff, color=PAL["ink"], lw=2.0, label="Truth")
    ax_f2.plot(times, drn_eff, color=PAL["teal"], ls="--", lw=1.6, label="DRN")
    ax_f2.plot(times, ea_eff, color=PAL["rust"], ls="-.", lw=1.4, label="EffAge")
    ax_f2.plot(times, ec_eff, color=PAL["gold"], ls=":", lw=1.5, label="+ entry")
    ax_f2.set_xlabel("Time after prep.")
    ax_f2.set_ylabel(r"Pulse change $\Delta P_{AA}$ (pp)")
    ax_f2.set_title("Pulse-induced effect", fontsize=7.6, color=PAL["slate"])

    # Panel g: Transfer across clock models (Phase-type truth, 10 paired seeds: Excess KL & Pulse RMSE)
    gs_g = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r3[0, 1], wspace=0.18)
    m_ph = mnb["primary"]
    g_rows = [
        ("Moment-PH", m_ph["mean_shape"]["metrics"]["balanced_kl"], m_ph["mean_shape"]["metrics"]["pulse_effect_rmse"], 100.0, PAL["slate"]),
        ("Wall-clock SMM", wc_ph["balanced_kl"], wc_ph["pulse_effect_rmse_pp"], 1.0, PAL["purple"]),
        ("EffAge+entry", ec_ph05["balanced_kl"], ec_ph05["pulse_effect_rmse_pp"], 1.0, PAL["gold"]),
        ("EffAge-SMM", ea_ph05["balanced_kl"], ea_ph05["pulse_effect_rmse_pp"], 1.0, PAL["rust"]),
        ("Conditional DRN", m_ph["neural_phase"]["metrics"]["balanced_kl"], m_ph["neural_phase"]["metrics"]["pulse_effect_rmse"], 100.0, PAL["teal"]),
    ]
    y_g = np.arange(len(g_rows))
    ax_g1 = fig.add_subplot(gs_g[0, 0])
    ax_g2 = fig.add_subplot(gs_g[0, 1], sharey=ax_g1)
    for yi, (lbl, kl_d, pr_d, pr_scale, col) in zip(y_g, g_rows):
        kl_m, kl_lo, kl_hi = 1e3 * kl_d["median"], 1e3 * kl_d["q25"], 1e3 * kl_d["q75"]
        pr_m, pr_lo, pr_hi = pr_scale * pr_d["median"], pr_scale * pr_d["q25"], pr_scale * pr_d["q75"]
        ax_g1.barh(yi, kl_m, height=0.56, color=col, alpha=0.85)
        ax_g1.errorbar(kl_m, yi, xerr=[[max(kl_m - kl_lo, 0.0)], [max(kl_hi - kl_m, 0.0)]], fmt="none", ecolor=PAL["ink"], elinewidth=1.0, capsize=2.0)
        ax_g1.text(kl_hi + 0.35, yi, f"{kl_m:.2f}", va="center", fontsize=6.4, color=PAL["ink"])
        ax_g2.barh(yi, pr_m, height=0.56, color=col, alpha=0.85)
        ax_g2.errorbar(pr_m, yi, xerr=[[max(pr_m - pr_lo, 0.0)], [max(pr_hi - pr_m, 0.0)]], fmt="none", ecolor=PAL["ink"], elinewidth=1.0, capsize=2.0)
        ax_g2.text(pr_hi + 0.14, yi, f"{pr_m:.2f}", va="center", fontsize=6.4, color=PAL["ink"])
    ax_g1.set_yticks(y_g)
    ax_g1.set_yticklabels([r[0] for r in g_rows], fontsize=6.9)
    ax_g1.set_xlim(0.0, 14.5)
    ax_g1.set_xlabel(r"Excess KL ($\times 10^{-3}$ nats)")
    ax_g1.set_title("Balanced transfer KL", fontsize=7.6, color=PAL["slate"])
    ax_g1.text(-0.28, 1.14, "g  Transfer across clock models (phase-type truth, 10 seeds)", transform=ax_g1.transAxes, fontsize=8.5, fontweight="bold", color=PAL["ink"])
    plt.setp(ax_g2.get_yticklabels(), visible=False)
    ax_g2.set_xlim(0.0, 5.2)
    ax_g2.set_xlabel("Pulse effect RMSE (pp)")
    ax_g2.set_title("Intervention RMSE", fontsize=7.6, color=PAL["slate"])

    save_fig(fig, out_dir, "Figure_3_DRN_inference_transfer")


def build_fig4_real_world(out_dir: Path) -> None:
    """Fig. 4 (7 panels, a-g): Bacterial distributions, 3-way sparse controls, hematopoiesis, sleep, flu & networks."""
    ec = load_json("nmi_ecoli_info_matched_audit.json")
    eco_m = load_json("nmi_ecoli_mechanism_validation.json")
    bio = load_json("nmi_bio_uncertainty_and_proliferation.json")
    flu = load_json("nmi_influenza_uq_audit.json")
    rvm = load_json("real_visit_memory.json")
    r8n = load_json("r8_temporal_networks_upgraded.json")
    r10w = load_json("r10_zeroshot_warmstart_and_bootstraps.json")
    hdk_sys = load_json("helpdesk_systems_summary.json")

    fig = plt.figure(figsize=(12.2, 10.8))
    gs_root = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[0.95, 1.05, 1.15], hspace=0.44)

    # ---- Row 1: Panel a (schematic) & Panel b (3 strict-snapshot E. coli density overlays) ----
    gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[0], width_ratios=[0.95, 2.05], wspace=0.26)

    ax_a = fig.add_subplot(gs_r1[0, 0])
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 5.6)
    ax_a.axis("off")
    ax_a.text(0.0, 5.5, "a  Bacterial snapshot inference", fontsize=8.6, fontweight="bold", color=PAL["ink"], va="top")
    ax_a.text(0.0, 4.8, "18,972 E. coli cell cycles (25, 27, 37 °C)", fontsize=6.9, color=PAL["slate"], va="top")
    pipe_a = [
        (0.2, 3.2, 2.7, 1.15, "Microfluidic\nlineages", PAL["soft_slate"], PAL["slate"]),
        (3.5, 3.2, 2.7, 1.15, "Strict snaps.\n(no tracking)", PAL["soft_blue"], PAL["blue"]),
        (6.8, 3.2, 2.9, 1.15, "Fit Frailty-\nDRN (5-fold)", PAL["soft_teal"], PAL["teal"]),
        (1.6, 0.7, 3.2, 1.35, "Inferred division-\ntime law f(t), h(t)", PAL["soft_teal"], PAL["teal"]),
        (5.6, 0.7, 3.6, 1.35, "Validate vs. held-out\nlongitudinal lineages", PAL["soft_amber"], PAL["amber"]),
    ]
    for bx, by, bw, bh, txt, fc_b, ec_b in pipe_a:
        ax_a.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.08", fc=fc_b, ec=ec_b, lw=1.0))
        ax_a.text(bx + bw / 2, by + bh / 2, txt, ha="center", va="center", fontsize=6.7, color=PAL["ink"])
    for (p0, p1) in [((2.95, 3.78), (3.45, 3.78)), ((6.25, 3.78), (6.75, 3.78)), ((8.2, 3.12), (3.2, 2.12)), ((4.85, 1.38), (5.55, 1.38))]:
        ax_a.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=4,head_width=2.2", color=PAL["navy"], lw=1.0))

    gs_b = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_r1[0, 1], wspace=0.28)
    t_min = np.asarray(ec["part2_strict_snapshot_distribution_curves"]["t_min"], dtype=float)
    for ti, (temp, xmax) in enumerate([("25", 120), ("27", 85), ("37", 55)]):
        ax_b = fig.add_subplot(gs_b[0, ti])
        td = ec["part2_strict_snapshot_distribution_curves"]["temperatures"][temp]
        emp = np.asarray(td["empirical_longitudinal"]["pdf"], dtype=float)
        md = td["models_5fold_curves_and_metrics"]["strict_full_drn"]
        drn_m = np.asarray(md["pdf_mean"], dtype=float)
        drn_s = np.asarray(md["pdf_sd"], dtype=float)
        m5 = md["metrics_5fold"]
        ax_b.plot(t_min, emp, color=PAL["ink"], lw=1.6, label="Longitudinal")
        ax_b.plot(t_min, drn_m, color=PAL["teal"], ls="--", lw=1.6, label="Strict DRN")
        ax_b.fill_between(t_min, np.maximum(drn_m - drn_s, 0.0), drn_m + drn_s, color=PAL["teal"], alpha=0.20)
        ax_b.set_xlim(0, xmax)
        ax_b.set_xlabel("Division time (min)")
        if ti == 0:
            ax_b.set_ylabel("Density f(t)")
            ax_b.legend(frameon=False, fontsize=6.0, loc="upper right")
            ax_b.text(-0.24, 1.15, "b  Recovering division-time distributions (strict snapshot 5-fold CV)", transform=ax_b.transAxes, fontsize=8.5, fontweight="bold", color=PAL["ink"])
        ax_b.set_title(f"{temp} °C (KS {m5['ks']['mean']:.3f}, L1 {m5['pdf_l1']['mean']:.2f})", fontsize=7.2, color=PAL["slate"])

    # ---- Row 2: Panel c (TWO 3x3 diverging hazard-ratio heatmaps + win summary) & Panel d (Hematopoiesis) ----
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[1], width_ratios=[1.55, 1.15], wspace=0.28)
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_r2[0, 0], width_ratios=[1.0, 1.0, 0.85], wspace=0.28)
    p1_sp = ec["part1_sparse_info_matched_9_regimes"]
    mat_ren = np.zeros((3, 3))
    mat_len = np.zeros((3, 3))
    for i, g in enumerate(("T5", "T9", "T17")):
        for j, n in enumerate(("250", "1000", "4000")):
            h_np = p1_sp[g][n]["pava_pchip"]["haz_rel_rmse"]["median"]
            h_bin = p1_sp[g][n]["binary_p3_frailty_drn"]["haz_rel_rmse"]["median"]
            h_full = p1_sp[g][n]["full_snapshot_frailty_drn"]["haz_rel_rmse"]["median"]
            mat_ren[i, j] = h_np / max(h_bin, 1e-9)
            mat_len[i, j] = h_bin / max(h_full, 1e-9)

    for ci, (mat, sub_t) in enumerate([
        (mat_ren, "Renewal modelling\nPAVA / binary DRN"),
        (mat_len, "Length measurements\nBinary / full DRN"),
    ]):
        ax_c = fig.add_subplot(gs_c[0, ci])
        ax_c.imshow(np.log2(mat), cmap="RdBu", vmin=-1.6, vmax=1.6, aspect="auto")
        ax_c.grid(False)
        for i in range(3):
            for j in range(3):
                v = mat[i, j]
                ax_c.text(j, i, f"{v:.2f}x", ha="center", va="center", fontsize=6.7, fontweight="bold", color="white" if abs(np.log2(v)) > 0.85 else PAL["ink"])
        ax_c.set_xticks([0, 1, 2])
        ax_c.set_xticklabels(["250", "1k", "4k"], fontsize=6.6)
        ax_c.set_yticks([0, 1, 2])
        ax_c.set_yticklabels(["T=5", "T=9", "T=17"] if ci == 0 else [], fontsize=6.6)
        ax_c.set_xlabel("Cells N", fontsize=6.8)
        ax_c.set_title(sub_t, fontsize=7.0, color=PAL["slate"])
        if ci == 0:
            ax_c.text(-0.28, 1.20, "c  Separating renewal structure from measurement info.", transform=ax_c.transAxes, fontsize=8.4, fontweight="bold", color=PAL["ink"])

    ax_c3 = fig.add_subplot(gs_c[0, 2])
    ax_c3.set_xlim(0.0, 1.0)
    ax_c3.set_ylim(0.0, 1.0)
    ax_c3.axis("off")
    wt = ec["part1_win_tally_of_9"]
    bn = wt["binary_drn_vs_pava_pchip_median_wins_of_9"]
    fb = wt["full_drn_vs_binary_drn_median_wins_of_9"]
    ax_c3.text(0.0, 0.94, "Lower median\n(of 9 regimes)", fontsize=7.0, fontweight="bold", color=PAL["ink"], va="top")
    ax_c3.text(0.0, 0.68, "Renewal (Bin>NP):", fontsize=6.5, fontweight="bold", color=PAL["blue"])
    ax_c3.text(0.0, 0.56, f"  KS: {bn['ks']}/9\n  Haz: {bn['haz_rel_rmse']}/9\n  NLL: {bn['cell_nll_nats']}/9", fontsize=6.4, color=PAL["ink"], va="top")
    ax_c3.text(0.0, 0.25, "Length (Full>Bin):", fontsize=6.5, fontweight="bold", color=PAL["teal"])
    ax_c3.text(0.0, 0.14, f"  KS: {fb['ks']}/9\n  Haz: {fb['haz_rel_rmse']}/9\n  NLL: {fb['cell_nll_nats']}/9", fontsize=6.4, color=PAL["ink"], va="top")

    # Panel d: Hematopoiesis DAG schematic + bootstrap CI forest plot
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r2[0, 1], width_ratios=[0.85, 1.20], wspace=0.72)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d1.set_xlim(0, 10)
    ax_d1.set_ylim(0, 6.8)
    ax_d1.axis("off")
    ax_d1.text(0.0, 1.18, "d  Differentiation vs. proliferation", transform=ax_d1.transAxes, fontsize=8.4, fontweight="bold", color=PAL["ink"], va="bottom")
    dag_xy = {"HSC": (1.4, 3.7), "MPP": (3.8, 3.7), "MLP": (6.4, 5.4), "CMP": (6.4, 2.2), "GMP": (8.8, 3.3), "MEP": (8.8, 1.1), "Mat": (8.8, 5.4)}
    for u, v in [("HSC", "MPP"), ("MPP", "MLP"), ("MPP", "CMP"), ("MLP", "Mat"), ("CMP", "GMP"), ("CMP", "MEP")]:
        ax_d1.add_patch(FancyArrowPatch(dag_xy[u], dag_xy[v], arrowstyle="-|>,head_length=3.5,head_width=2.0", color=PAL["slate"], lw=0.95, shrinkA=10, shrinkB=10))
    for nm, (x, y) in dag_xy.items():
        ax_d1.add_patch(FancyBboxPatch((x - 1.0, y - 0.48), 2.0, 0.96, boxstyle="round,pad=0.06", fc=PAL["soft_blue"] if nm in ("HSC", "MPP") else PAL["soft_teal"], ec=PAL["navy"], lw=0.8, zorder=3))
        ax_d1.text(x, y, nm, ha="center", va="center", fontsize=6.2, fontweight="bold", color=PAL["ink"], zorder=4)

    ax_d2 = fig.add_subplot(gs_d[0, 1])
    hm = bio["hematopoiesis"]
    c_drn = hm["composition_normalized_drn"]
    g_drn = hm["growth_aware_birth_transition_drn"]
    rows_d = [
        ("CMP->GMP (growth)", 100 * g_drn["point_p_cmp_to_gmp"], 100 * g_drn["bootstrap_p_cmp_to_gmp"]["ci_low"], 100 * g_drn["bootstrap_p_cmp_to_gmp"]["ci_high"], PAL["teal"]),
        ("CMP->GMP (comp.)", 100 * c_drn["point_p_cmp_to_gmp"], 100 * c_drn["bootstrap_p_cmp_to_gmp"]["ci_low"], 100 * c_drn["bootstrap_p_cmp_to_gmp"]["ci_high"], PAL["blue"]),
        ("MPP->MLP (growth)", 100 * g_drn["point_p_mpp_to_mlp"], 100 * g_drn["bootstrap_p_mpp_to_mlp"]["ci_low"], 100 * g_drn["bootstrap_p_mpp_to_mlp"]["ci_high"], PAL["teal"]),
        ("MPP->MLP (comp.)", 100 * c_drn["point_p_mpp_to_mlp"], 100 * c_drn["bootstrap_p_mpp_to_mlp"]["ci_low"], 100 * c_drn["bootstrap_p_mpp_to_mlp"]["ci_high"], PAL["blue"]),
    ]
    y_d = np.arange(len(rows_d))
    for yi, (_, pt, lo, hi, col) in zip(y_d, rows_d):
        ax_d2.errorbar(pt, yi, xerr=[[max(pt - lo, 0.0)], [max(hi - pt, 0.0)]], fmt="o", color=col, ms=5.0, lw=1.5, capsize=3.0)
        ax_d2.text(hi + 1.5, yi, f"{pt:.1f}%", va="center", fontsize=6.4, color=PAL["ink"])
    ax_d2.set_yticks(y_d)
    ax_d2.set_yticklabels([r[0] for r in rows_d], fontsize=6.4)
    ax_d2.set_xlim(20, 108)
    ax_d2.set_xlabel("Branch fraction (% ± 95% CI)")

    # ---- Row 3: Panels e, f, g ----
    gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_root[2], width_ratios=[1.18, 1.18, 1.0], wspace=0.30)

    # Panel e: Memory within and across visits (Cross-visit forest + Sleep-bout W1 grouped bars)
    gs_e = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r3[0, 0], wspace=0.40)
    ax_e1 = fig.add_subplot(gs_e[0, 0])
    sl_adj = rvm["datasets"]["sleep"]["models"]["adjusted"]["previous"]
    sl_rem = rvm["datasets"]["sleep"]["models"]["adjusted"]["remote"]
    e_items = [
        ("E. coli (Tan.)", rvm["datasets"]["tanouchi"]["models"]["adjusted"]["previous"]["all"], PAL["muted"]),
        ("E. coli (Si)", rvm["datasets"]["nomass"]["models"]["adjusted"]["previous"]["all"], PAL["teal"]),
        ("N2 remote", sl_rem["2"], PAL["blue"]),
        ("N2 prior", sl_adj["2"], PAL["navy"]),
    ]
    ye1 = np.arange(len(e_items))
    ax_e1.axvline(0.0, color=PAL["slate"], lw=0.7)
    for yi, (_, it, col) in zip(ye1, e_items):
        g = 1000.0 * it["gain"]
        ax_e1.errorbar(g, yi, xerr=[[1000.0 * (it["gain"] - it["interval"][0])], [1000.0 * (it["interval"][1] - it["gain"])]], fmt="o", color=col, ms=4.5, capsize=2.5)
    ax_e1.set_yticks(ye1)
    ax_e1.set_yticklabels([r[0] for r in e_items], fontsize=6.3)
    ax_e1.set_xlabel("Gain (millinats)")
    ax_e1.set_title("Cross-visit memory", fontsize=7.4, color=PAL["slate"])
    ax_e1.text(-0.34, 1.14, "e  Memory within and across visits", transform=ax_e1.transAxes, fontsize=8.4, fontweight="bold", color=PAL["ink"])

    ax_e2 = fig.add_subplot(gs_e[0, 1])
    slp_st = eco_m["sleep_edf_bout_validation"]["stages"]
    stages = ["W", "N1", "N2", "N3", "REM"]
    xs = np.arange(len(stages))
    ax_e2.bar(xs - 0.18, [slp_st[s]["ctmc_w1_min_5fold"]["mean"] for s in stages], 0.34, color=PAL["muted"], label="CTMC")
    ax_e2.bar(xs + 0.18, [slp_st[s]["drn_w1_min_5fold"]["mean"] for s in stages], 0.34, color=PAL["teal"], label="DRN")
    ax_e2.set_xticks(xs)
    ax_e2.set_xticklabels(stages, fontsize=6.6)
    ax_e2.set_ylabel(r"Bout $W_1$ (min)")
    ax_e2.set_title("Sleep bout laws", fontsize=7.4, color=PAL["slate"])
    ax_e2.legend(frameon=False, fontsize=5.8)

    # Panel f: Identifiable vs. uncertain kinetics (1978 Influenza profile likelihood m_I + ref->wider table)
    gs_f = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r3[0, 1], width_ratios=[1.15, 0.95], wspace=0.14)
    ax_f1 = fig.add_subplot(gs_f[0, 0])
    pr_mi = flu["profile_likelihood_k12"]["m_I_days"]
    q_ci = pr_mi["profile_ci95_quasi_overdispersed"]
    q_thr = 0.5 * 3.84145882 * float(flu["reference_bounded_k12"]["quasi_overdispersion_phi"])
    ax_f1.axvspan(q_ci[0], q_ci[1], color=PAL["soft_blue"], alpha=0.85)
    ax_f1.plot(pr_mi["grid"], pr_mi["delta_nll"], "o-", color=PAL["blue"], ms=3.0, lw=1.5)
    ax_f1.axhline(q_thr, color=PAL["ink"], ls="--", lw=0.9, label=f"Quasi 95% ({q_thr:.1f})")
    ax_f1.set_xlabel("Infectious mean (d)")
    ax_f1.set_ylabel(r"Profile $\Delta$NLL")
    ax_f1.set_title("Identifiable duration", fontsize=7.4, color=PAL["slate"])
    ax_f1.legend(frameon=False, fontsize=5.8, loc="upper center")
    ax_f1.text(-0.24, 1.14, "f  Identifiable vs. uncertain kinetics (1978 flu)", transform=ax_f1.transAxes, fontsize=8.4, fontweight="bold", color=PAL["ink"])

    ax_f2 = fig.add_subplot(gs_f[0, 1])
    ax_f2.set_xlim(0.0, 1.0)
    ax_f2.set_ylim(0.0, 1.0)
    ax_f2.axis("off")
    ref_p = flu["reference_bounded_k12"]["parameters"]
    wid_p = flu["widened_ceiling_k20"]["parameters"]
    ax_f2.text(0.02, 0.92, "Ref -> Wider fit", fontsize=6.9, fontweight="bold", color=PAL["ink"])
    ax_f2.plot([0.0, 0.98], [0.84, 0.84], color=PAL["slate"], lw=0.7)
    f_tbl = [
        ("m_I (d)", f"{ref_p['m_I_days']:.2f} -> {wid_p['m_I_days']:.2f}", PAL["teal"]),
        ("beta", f"{ref_p['beta']:.2f} -> {wid_p['beta']:.2f}*", PAL["coral"]),
        ("k_I", f"{ref_p['k_I']:.2f} -> {wid_p['k_I']:.2f}*", PAL["coral"]),
        ("R_0", f"{ref_p['R0_implied']:.2f} -> {wid_p['R0_implied']:.2f}", PAL["coral"]),
    ]
    for idx, (nm, val_s, col) in enumerate(f_tbl):
        y = 0.68 - idx * 0.17
        ax_f2.text(0.02, y, nm, fontsize=6.7, fontweight="bold", color=PAL["ink"])
        ax_f2.text(0.36, y, val_s, fontsize=6.5, color=col, fontweight="bold" if col == PAL["teal"] else "normal")
    ax_f2.text(0.02, 0.04, "* hits upper ceiling\n  95% CI m_I: [1.87, 2.32] d", fontsize=5.8, color=PAL["slate"])

    # Panel g: When does timing structure help? (MOOC, Helpdesk, StackOverflow log-x dumbbell)
    ax_g = fig.add_subplot(gs_r3[0, 2])
    m_r8 = r8n["mooc_v98_r8"]
    so_r8 = r8n["stackoverflow_v22_r8"]
    mooc_ws = min(v["clamped_warmstart_or_shifted_aged_kl"] for v in r10w["mooc_warmstart_control"].values())
    hdk_ws = min(v["clamped_warmstart_or_shifted_mean"] for v in r10w["helpdesk_5fold_warmstart_control"].values())
    g_doms = [
        ("StackOverflow", so_r8["pure_mixed_erlang_g1_fresh_only"]["aged_kl"], None, 0.0658),
        ("Helpdesk", hdk_sys["cv_5fold_summary"]["edge_memory_drn_fresh_only"]["aged_kl_mean"], hdk_ws, 0.2428),
        ("MOOC", m_r8["talbot_sparse_hyper_drn_fresh_only"]["aged_kl"], mooc_ws, m_r8["deep_2layer_mamba_adamw"]["fresh_only"]["aged_kl"]),
    ]
    yg = np.arange(len(g_doms))
    for yi, (_, d_kl, ws_kl, a0_kl) in zip(yg, g_doms):
        comp_kl = ws_kl if ws_kl is not None else a0_kl
        ax_g.plot([d_kl, comp_kl], [yi, yi], color=PAL["muted"], lw=1.6, zorder=2)
        ax_g.scatter([d_kl], [yi], s=42, color=PAL["teal"], zorder=4, label="DRN" if yi == 2 else None)
        if ws_kl is not None:
            ax_g.scatter([ws_kl], [yi], s=42, marker="D", facecolors="white", edgecolors=PAL["rust"], lw=1.4, zorder=4, label="Warm-start neural" if yi == 2 else None)
        ax_g.scatter([a0_kl], [yi], s=32, marker="s", color=PAL["slate"], zorder=3, label="Age-zero neural" if yi == 2 else None)
    ax_g.set_xscale("log")
    ax_g.set_yticks(yg)
    ax_g.set_yticklabels([r[0] for r in g_doms], fontsize=7.0)
    ax_g.set_xlabel("Zero-shot aged KL (nats, log)")
    ax_g.set_title("g  When does timing structure help?", loc="left", fontweight="bold", fontsize=8.3)
    ax_g.legend(frameon=False, fontsize=5.8, loc="lower right")

    save_fig(fig, out_dir, "Figure_4_DRN_real_world_mechanisms")


# =============================================================================
# SUPPLEMENTARY FIGURES (Figs. S1-S10)
# =============================================================================
def build_supp_figures(out_dir: Path) -> None:
    # -------------------------------------------------------------------------
    # Fig S1: Computational scalability (6 panels, a-f)
    # -------------------------------------------------------------------------
    sp_lg = load_json("sparse_large_graph_scaling.json")
    sp_rss = load_json("sparse_e2e_and_memory.json")
    r10t = load_json("r10_theory_talbot_and_ssm_pruning.json")
    nsm = load_json("nmi_neural_semi_markov_baselines.json")

    fig, axes = plt.subplots(3, 2, figsize=(10.2, 9.4))
    fig.subplots_adjust(hspace=0.42, wspace=0.32)

    rows = sp_lg["scaling_rows"]
    vs = [r["nodes"] for r in rows]
    axes[0, 0].loglog(vs, [r["dense_matrix_mb"] for r in rows], "o--", color=PAL["coral"], lw=1.5, ms=4.5, label="Dense generator")
    axes[0, 0].loglog(vs, [r["sparse_operator_mb"] for r in rows], "s-", color=PAL["blue"], lw=1.7, ms=4.5, label="SparseDRN")
    axes[0, 0].set_xlabel("Observable states V")
    axes[0, 0].set_ylabel("Static storage (MB)")
    axes[0, 0].set_title("a  Static operator storage", loc="left", fontweight="bold")
    axes[0, 0].legend(frameon=False)

    rss_rows = sp_rss["peak_rss_scaling"]
    v_rss = [r["nodes"] for r in rss_rows]
    axes[0, 1].plot(v_rss, [r["peak_total_rss_mb"] for r in rss_rows], "o-", color=PAL["teal"], lw=1.7, label="Peak RSS")
    axes[0, 1].plot(v_rss, [r["baseline_jax_rss_mb"] for r in rss_rows], "s--", color=PAL["slate"], lw=1.3, label="Baseline JAX RSS")
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_xticks(v_rss)
    axes[0, 1].set_xticklabels([str(v) for v in v_rss])
    axes[0, 1].set_xlabel("Observable states V")
    axes[0, 1].set_ylabel("Process memory (MB)")
    axes[0, 1].set_title("b  End-to-end process memory", loc="left", fontweight="bold")
    axes[0, 1].legend(frameon=False)

    sc_t = r10t["proposition5_talbot_convergence_and_scaling"]["scaling_crossover_v32_to_512"]
    vt = [r["V"] for r in sc_t]
    for ci, (regime_k, title_s) in enumerate([("mild_5x", "c  Gradient cost: 5x stiffness"), ("stiff_1e4x", "d  Gradient cost: 10,000x stiffness")]):
        ax = axes[1, ci]
        ax.loglog(vt, [r[regime_k]["talbot_dense_grad_ms"] for r in sc_t], "o-", color=PAL["blue"], lw=1.7, label="Talbot-DRN")
        tsit_v = [r[regime_k]["sparse_tsit5_grad_ms"] for r in sc_t]
        vt_ok = [v for v, y in zip(vt, tsit_v) if y is not None and np.isfinite(y)]
        y_ok = [y for y in tsit_v if y is not None and np.isfinite(y)]
        ax.loglog(vt_ok, y_ok, "s--", color=PAL["coral"], lw=1.6, label="Sparse Tsit5")
        ax.set_xticks(vt)
        ax.set_xticklabels([str(v) for v in vt])
        ax.set_xlabel("Observable states V")
        ax.set_ylabel("Warm gradient latency (ms)")
        ax.set_title(title_s, loc="left", fontweight="bold")
        ax.legend(frameon=False)

    sc_v = nsm["scaling_comparison"]
    vv = [r["V"] for r in sc_v]
    axes[2, 0].loglog(vv, [r["volterra_dt005_grad_ms"] for r in sc_v], "s--", color=PAL["purple"], lw=1.6, label=r"Volterra ($\Delta t{=}0.05$)")
    axes[2, 0].loglog(vv, [r["talbot_drn_stiff1000x_grad_ms"] for r in sc_v], "o-", color=PAL["teal"], lw=1.7, label="Talbot-DRN (1,000x)")
    axes[2, 0].set_xticks(vv)
    axes[2, 0].set_xticklabels([str(v) for v in vv])
    axes[2, 0].set_xlabel("Observable states V")
    axes[2, 0].set_ylabel("Warm gradient latency (ms)")
    axes[2, 0].set_title("e  Discrete-age solver comparison", loc="left", fontweight="bold")
    axes[2, 0].legend(frameon=False)

    axes[2, 1].loglog(vv, [r["volterra_state_entries_needed_for_stiff1000x"] for r in sc_v], "^:", color=PAL["coral"], lw=1.5, label="Volterra (1,000x stiff)")
    axes[2, 1].loglog(vv, [r["volterra_state_entries_mild"] for r in sc_v], "s--", color=PAL["purple"], lw=1.5, label="Volterra (mild)")
    axes[2, 1].loglog(vv, [r["drn_phase_entries_k5"] for r in sc_v], "o-", color=PAL["blue"], lw=1.7, label="DRN phases (K=5)")
    axes[2, 1].set_xticks(vv)
    axes[2, 1].set_xticklabels([str(v) for v in vv])
    axes[2, 1].set_xlabel("Observable states V")
    axes[2, 1].set_ylabel("Explicit state-array size")
    axes[2, 1].set_title("f  Explicit state-array footprint", loc="left", fontweight="bold")
    axes[2, 1].legend(frameon=False)
    save_fig(fig, out_dir, "FigS1_computational_scalability")

    # -------------------------------------------------------------------------
    # Fig S2: Positive clock calibration and cyclic recovery (8 panels, a-h)
    # -------------------------------------------------------------------------
    pos = load_json("positive_sensitivity_summary.json")
    sev = load_json("sensitivity_evidence.json")
    psi_cyc = jnp.asarray(pos["psi_star"], dtype=jnp.float64)
    psi_univ, _ = calibrate_universal_pos_clock(stages_red=8, stages_full=16, maxiter=140, k_min=1.4, k_max=7.8)
    psi_univ_j = jnp.asarray(psi_univ, dtype=jnp.float64)

    ts_cal = np.linspace(0.0, 4.0, 91)
    ks_eval = [2.0, 4.0, 6.0, 7.5]
    eps_k = 1e-3

    def _ref16_surv(k_v: float) -> np.ndarray:
        r_v, ent_v = mixed_erlang_components(jnp.array(1.0), smooth_erlang_logits(jnp.array(k_v), stages=16, width=0.5))
        ks_16 = np.arange(16, 0, -1)
        return sp_erlang.sf(ts_cal[:, None], ks_16[None, :], scale=1.0 / float(r_v)) @ np.asarray(ent_v)

    def _cyc11_surv(k_v: float) -> np.ndarray:
        sr, ent = _pos_node_chain(jnp.array(1.0), jnp.array(k_v), psi_cyc)
        return _coxian_surv_and_deriv(np.asarray(sr), np.asarray(ent), ts_cal)

    def _univ8_surv(k_v: float) -> np.ndarray:
        sr, ent = universal_pos_clock(jnp.array(1.0), jnp.array(k_v), psi_univ_j, stages_red=8)
        return _coxian_surv_and_deriv(np.asarray(sr), np.asarray(ent), ts_cal)

    cyc_s_err, univ_s_err, cyc_d_err, univ_d_err = [], [], [], []
    extrap_curves = {}
    for kv in ks_eval:
        s_ref = _ref16_surv(kv)
        ds_ref = (_ref16_surv(kv * np.exp(eps_k)) - _ref16_surv(kv * np.exp(-eps_k))) / (2.0 * eps_k)
        s_c = _cyc11_surv(kv)
        ds_c = (_cyc11_surv(kv * np.exp(eps_k)) - _cyc11_surv(kv * np.exp(-eps_k))) / (2.0 * eps_k)
        s_u = _univ8_surv(kv)
        ds_u = (_univ8_surv(kv * np.exp(eps_k)) - _univ8_surv(kv * np.exp(-eps_k))) / (2.0 * eps_k)
        cyc_s_err.append(float(np.max(np.abs(s_c - s_ref))))
        univ_s_err.append(float(np.max(np.abs(s_u - s_ref))))
        cyc_d_err.append(float(np.sqrt(np.mean((ds_c - ds_ref) ** 2))))
        univ_d_err.append(float(np.sqrt(np.mean((ds_u - ds_ref) ** 2))))
        if kv == 2.0:
            extrap_curves = {"ref": ds_ref, "cyc": ds_c, "univ": ds_u}

    fig = plt.figure(figsize=(11.6, 10.0))
    gs_s2 = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[0.95, 1.05, 1.05], hspace=0.44)
    gs_s2_r1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_s2[0], wspace=0.34)
    gs_s2_r2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_s2[1], wspace=0.32)
    gs_s2_r3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_s2[2], width_ratios=[1.2, 1.15], wspace=0.28)

    ax_s2a = fig.add_subplot(gs_s2_r1[0, 0])
    xk = np.arange(len(ks_eval))
    ax_s2a.bar(xk - 0.18, cyc_s_err, 0.34, color=PAL["blue"], label="Cyclic 11")
    ax_s2a.bar(xk + 0.18, univ_s_err, 0.34, color=PAL["teal"], label="Universal 8")
    ax_s2a.set_xticks(xk)
    ax_s2a.set_xticklabels([f"k={k:g}" for k in ks_eval])
    ax_s2a.set_ylabel(r"$\max|S_r - S|$")
    ax_s2a.set_title("a  Survival calibration", loc="left", fontweight="bold")
    ax_s2a.legend(frameon=False, fontsize=6.4)

    ax_s2b = fig.add_subplot(gs_s2_r1[0, 1])
    ax_s2b.bar(xk - 0.18, cyc_d_err, 0.34, color=PAL["blue"], label="Cyclic 11")
    ax_s2b.bar(xk + 0.18, univ_d_err, 0.34, color=PAL["teal"], label="Universal 8")
    ax_s2b.set_xticks(xk)
    ax_s2b.set_xticklabels([f"k={k:g}" for k in ks_eval])
    ax_s2b.set_ylabel(r"RMS error $\partial S/\partial\log k$")
    ax_s2b.set_title("b  Sensitivity calibration", loc="left", fontweight="bold")

    ax_s2c = fig.add_subplot(gs_s2_r1[0, 2])
    ax_s2c.plot(ts_cal, extrap_curves["ref"], color=PAL["ink"], lw=2.0, label="Ref 16")
    ax_s2c.plot(ts_cal, extrap_curves["cyc"], color=PAL["blue"], ls="--", lw=1.6, label="Cyclic 11")
    ax_s2c.plot(ts_cal, extrap_curves["univ"], color=PAL["teal"], ls=":", lw=1.7, label="Universal 8")
    ax_s2c.axhline(0.0, color=PAL["slate"], lw=0.6, alpha=0.5)
    ax_s2c.set_xlabel("Time / mean")
    ax_s2c.set_ylabel(r"$\partial S/\partial\log k$")
    ax_s2c.set_title("c  Extrapolation at k = 2", loc="left", fontweight="bold")
    ax_s2c.legend(frameon=False, fontsize=6.2)

    eps_prim = [0.0, 0.25, 0.75, 1.5, 2.5]
    keys_prim = ["symmetric", "mixed_025", "mixed_075", "mixed_150", "mixed_250"]
    eps_late = [0.0, 0.75, 1.5]
    keys_late = ["symmetric", "mixed_075", "mixed_150"]
    s2_panels = [
        (fig.add_subplot(gs_s2_r2[0, 0]), "primary", "PH", eps_prim, keys_prim, "d  Primary PH"),
        (fig.add_subplot(gs_s2_r2[0, 1]), "primary", "Gamma", eps_prim, keys_prim, "e  Primary Gamma"),
        (fig.add_subplot(gs_s2_r2[0, 2]), "late", "PH", eps_late, keys_late, "f  Late PH"),
        (fig.add_subplot(gs_s2_r3[0, 0]), "late", "Gamma", eps_late, keys_late, "g  Late Gamma"),
    ]
    for ax_p, reg_p, fam, eps_x, ckeys, t_lbl in s2_panels:
        c_full = [pos["cases"][f"{reg_p}/{k}_{fam}"]["prev_models"]["full48"] for k in ckeys]
        c_pos = [pos["cases"][f"{reg_p}/{k}_{fam}"]["median_shape_percent"] for k in ckeys]
        c_sym = [pos["cases"][f"{reg_p}/{k}_{fam}"]["prev_models"]["sym33"] for k in ckeys]
        c_sp33 = [pos["cases"][f"{reg_p}/{k}_{fam}"]["prev_models"]["sp33"] for k in ckeys]
        c_sp18 = [pos["cases"][f"{reg_p}/{k}_{fam}"]["prev_models"]["sp18"] for k in ckeys]
        ax_p.plot(eps_x, c_full, "o-", color=PAL["ink"], lw=1.6, ms=4, label="Full 48 / Plain-ME 33")
        ax_p.plot(eps_x, c_pos, "s-", color=PAL["teal"], lw=1.6, ms=4, label="Pos-Sens 33")
        ax_p.plot(eps_x, c_sp33, "D--", color=PAL["blue"], lw=1.3, ms=3.5, label="Signed Interp. 33")
        ax_p.plot(eps_x, c_sym, "^:", color=PAL["coral"], lw=1.4, ms=4, label="Symmetry 33")
        ax_p.plot(eps_x, c_sp18, "v:", color=PAL["amber"], lw=1.3, ms=3.5, label="Signed Interp. 18")
        ax_p.set_xlabel(r"Heterogeneity $\varepsilon$")
        ax_p.set_ylabel("Shape RMS error (%)")
        ax_p.set_title(t_lbl, loc="left", fontweight="bold")
        if t_lbl.startswith("d"):
            ax_p.legend(frameon=False, fontsize=5.7, loc="upper left")

    ax_s2h = fig.add_subplot(gs_s2_r3[0, 1])
    ax_s2h.set_xlim(0.0, 1.0)
    ax_s2h.set_ylim(0.0, 1.0)
    ax_s2h.axis("off")
    ax_s2h.set_title("h  400-dataset cyclic recovery & positivity summary", loc="left", fontweight="bold")
    p_all, l_all = sev["overall"]["primary"], sev["overall"]["late"]
    p_pos, l_pos = pos["overall"]["primary"]["pos33"], pos["overall"]["late"]["pos33"]
    rows_h = [
        ("Full 48 (ref.)", p_all["full48"]["joint"] + l_all["full48"]["joint"], "0/400", PAL["ink"]),
        ("Pos-Sens 33", p_pos["joint"] + l_pos["joint"], "0/400", PAL["teal"]),
        ("Signed Interp. 33", p_all["sp33"]["joint"] + l_all["sp33"]["joint"], "400/400*", PAL["blue"]),
        ("Symmetry 33", p_all["sym33"]["joint"] + l_all["sym33"]["joint"], "0/400", PAL["coral"]),
        ("Signed Interp. 18", p_all["sp18"]["joint"] + l_all["sp18"]["joint"], "400/400*", PAL["amber"]),
    ]
    ax_s2h.text(0.02, 0.88, "Model", fontsize=7.4, fontweight="bold", color=PAL["ink"])
    ax_s2h.text(0.48, 0.88, "Joint hits", fontsize=7.4, fontweight="bold", color=PAL["ink"])
    ax_s2h.text(0.75, 0.88, "Early P<0", fontsize=7.4, fontweight="bold", color=PAL["ink"])
    ax_s2h.plot([0.0, 0.98], [0.82, 0.82], color=PAL["slate"], lw=0.8)
    for idx, (lbl, hits, neg_s, col) in enumerate(rows_h):
        y = 0.70 - idx * 0.13
        ax_s2h.text(0.02, y, lbl, fontsize=7.2, color=col, fontweight="bold" if "Pos-Sens" in lbl else "normal")
        ax_s2h.text(0.48, y, f"{hits}/400", fontsize=7.2, color=PAL["ink"])
        ax_s2h.text(0.75, y, neg_s, fontsize=7.2, color=PAL["coral"] if "*" in neg_s else PAL["teal"])
    ax_s2h.text(0.02, 0.02, "*Signed projections violate early-time non-negativity.\n Plain-ME 33 matches Full 48 on k <= 11 (exact submodel).", fontsize=6.3, color=PAL["slate"])
    save_fig(fig, out_dir, "FigS2_clock_calibration_recovery")

    # -------------------------------------------------------------------------
    # Fig S3: Sensitivity-gap robustness (6 panels, a-f)
    # -------------------------------------------------------------------------
    bt = load_json("r7_theory_bt_separation.json")
    r8b = load_json("r8_real_bt_failure.json")
    fig, axes = plt.subplots(3, 2, figsize=(10.6, 9.6))
    fig.subplots_adjust(hspace=0.42, wspace=0.32)

    for k_lbl, col in [("K3", PAL["teal"]), ("K4", PAL["blue"]), ("K6", PAL["purple"])]:
        sw = bt["symmetric_cycles"][k_lbl]["sweep"]
        ds = [r["delta"] for r in sw]
        axes[0, 0].loglog(ds, [r["fwd_hinf"] for r in sw], "o-", color=col, ms=4, lw=1.5, label=k_lbl)
        axes[0, 1].loglog(ds, [r["err_frozen"] for r in sw], "s-", color=col, ms=4, lw=1.5, label=f"{k_lbl} frozen")
        axes[0, 1].loglog(ds, [r["err_rebal"] for r in sw], "^--", color=col, ms=3.5, lw=1.2, alpha=0.8, label=f"{k_lbl} rebal.")
    for ax in (axes[0, 0], axes[0, 1]):
        ax.invert_xaxis()
        ax.set_xlabel(r"Detuning $\delta$")
        ax.legend(frameon=False, fontsize=6.0, ncol=2)
    axes[0, 0].set_ylabel(r"Forward $H_\infty$ error")
    axes[0, 0].set_title("a  Symmetric cycles: forward error", loc="left", fontweight="bold")
    axes[0, 1].set_ylabel(r"Sensitivity $L^2$ error")
    axes[0, 1].set_title("b  Symmetric cycles: sensitivity error", loc="left", fontweight="bold")

    het = bt["heterogeneous_common_zero"]["sweep"]
    dh = [r["delta"] for r in het]
    axes[1, 0].loglog(dh, [r["fwd_hinf"] for r in het], "o-", color=PAL["blue"], lw=1.6, label=r"Forward $H_\infty$")
    axes[1, 0].loglog(dh, [r["err_frozen"] for r in het], "s-", color=PAL["coral"], lw=1.6, label=r"Frozen sens. $L^2$")
    axes[1, 0].loglog(dh, [r["err_rebal"] for r in het], "^--", color=PAL["purple"], lw=1.5, label=r"Rebal. sens. $L^2$")
    axes[1, 0].invert_xaxis()
    axes[1, 0].set_xlabel(r"Common-zero detuning $\delta$")
    axes[1, 0].set_ylabel("Absolute error norm")
    axes[1, 0].set_title("c  Heterogeneous [4,3,3] common-zero network", loc="left", fontweight="bold")
    axes[1, 0].legend(frameon=False, fontsize=6.2)

    s4_sw = r10t["theorem6_corollary_s4d_modal_pruning"]["delta_sweep"]
    ds4 = [r["delta"] for r in s4_sw]
    axes[1, 1].loglog(ds4, [r["fwd_hinf"] for r in s4_sw], "o-", color=PAL["blue"], lw=1.6, label=r"Forward $H_\infty$ ($O(\delta)$)")
    axes[1, 1].loglog(ds4, [r["sens_l2_err"] for r in s4_sw], "s-", color=PAL["coral"], lw=1.6, label=r"Sensitivity $L^2$ ($\Omega(1)$)")
    axes[1, 1].invert_xaxis()
    axes[1, 1].set_xlabel(r"Residue scale $\delta$")
    axes[1, 1].set_ylabel("Absolute error norm")
    axes[1, 1].set_title("d  Diagonal SSM near cancellation", loc="left", fontweight="bold")
    axes[1, 1].legend(frameon=False, fontsize=6.2)

    for ci, (dom_k, pos_k, title_s) in enumerate([
        ("hematopoiesis_7node_real_bt_vs_pos_sens", "universal_pos_sens_49", "e  Hematopoiesis: BT vs. Pos-Sens"),
        ("helpdesk_5node_real_bt_vs_hyper_pos_sens", "universal_hyper_pos_sens_37", "f  Helpdesk: BT vs. Hyper-Pos-Sens"),
    ]):
        ax = axes[2, ci]
        dd = r8b[dom_k]
        bt_sw = dd["balanced_truncation_sweep"]
        for rk in sorted(bt_sw.keys(), key=lambda x: int(x[1:])):
            row = bt_sw[rk]
            neg = row["min_prob_red"] < 0.0
            ax.scatter(row["fwd_l2"], row["mean_sens_l2_err"], s=36, color=PAL["purple"], marker="o", zorder=3, label="Frozen BT" if rk == sorted(bt_sw.keys(), key=lambda x: int(x[1:]))[0] else None)
            ax.scatter(row["fwd_l2"], row["rebal_mean_sens_l2_err"], s=36, color=PAL["rust"], marker="^", zorder=3, label="Rebalanced BT" if rk == sorted(bt_sw.keys(), key=lambda x: int(x[1:]))[0] else None)
            if neg:
                ax.scatter(row["fwd_l2"], row["mean_sens_l2_err"], s=58, color=PAL["coral"], marker="x", lw=1.4, zorder=5)
        pr = dd[pos_k]
        ax.scatter(pr["fwd_l2"], pr["mean_sens_l2_err"], s=65, color=PAL["teal"], marker="s", zorder=5, label="Positive reduction (P>=0)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Forward $L^2$ error")
        ax.set_ylabel(r"Mean sensitivity $L^2$ error")
        ax.set_title(title_s, loc="left", fontweight="bold")
        ax.legend(frameon=False, fontsize=6.0)
    save_fig(fig, out_dir, "FigS3_sensitivity_gap_robustness")

    # -------------------------------------------------------------------------
    # Fig S4: SSM adaptation (3 panels, a-c)
    # -------------------------------------------------------------------------
    ssm = load_json("nmi_ssm_trained_adaptation.json")
    fb = ssm["full_finetune_by_budget"]
    pf = ssm["frozen_pole_adapter_r10"]
    budgets = sorted(int(k) for k in fb.keys())

    fig = plt.figure(figsize=(10.2, 7.6))
    gs_s4 = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], hspace=0.45, wspace=0.32)
    ax_s4a = fig.add_subplot(gs_s4[0, :])
    full_b = fb["12"]["full"]["final_mse_B"]
    ax_s4a.axhline(full_b["median"], color=PAL["blue"], lw=1.7, label="Unpruned (24)")
    ax_s4a.axhspan(full_b["q25"], full_b["q75"], color=PAL["blue"], alpha=0.14)
    ssm_rules = [
        ("hankel_pruned", "Hankel", PAL["purple"], "^", "-"),
        ("sens_struct_pruned", "Spectral coverage", PAL["olive"], "D", "--"),
        ("random_pruned", "Random", PAL["slate"], "o", ":"),
        ("sens_fisher_pruned", "Marginal gradient*", PAL["rust"], "v", "-."),
        ("sens_omp_pruned", "Sens-OMP*", PAL["teal"], "s", "-"),
    ]
    for rk, lbl, col, mk, ls in ssm_rules:
        meds = [fb[str(b)][rk]["final_mse_B"]["median"] for b in budgets]
        lo = [max(fb[str(b)][rk]["final_mse_B"]["median"] - fb[str(b)][rk]["final_mse_B"]["q25"], 0.0) for b in budgets]
        hi = [max(fb[str(b)][rk]["final_mse_B"]["q75"] - fb[str(b)][rk]["final_mse_B"]["median"], 0.0) for b in budgets]
        ax_s4a.errorbar(budgets, meds, yerr=[lo, hi], fmt=mk + ls, color=col, lw=1.5, ms=5, capsize=2.5, label=lbl)
    ax_s4a.set_yscale("log")
    ax_s4a.set_xticks(budgets)
    ax_s4a.set_xlabel("Retained complex modes (of 24)")
    ax_s4a.set_ylabel("Post-shift test MSE")
    ax_s4a.set_title("a  Adaptation across the retained-mode budget (250 Adam steps, 10 seeds)", loc="left", fontweight="bold")
    ax_s4a.legend(frameon=False, ncol=3, fontsize=6.7, loc="lower left")

    ax_s4b = fig.add_subplot(gs_s4[1, 0])
    steps_b = sorted(int(k) for k in fb["12"]["full"]["curve_B"].keys())
    for rk, lbl, col, _, ls in [("full", "Unpruned", PAL["blue"], "", "-")] + ssm_rules:
        cb = fb["12"][rk]["curve_B"]
        m_c = [cb[str(st)]["median"] for st in steps_b]
        q25_c = [cb[str(st)]["q25"] for st in steps_b]
        q75_c = [cb[str(st)]["q75"] for st in steps_b]
        ax_s4b.plot(steps_b, m_c, ls=ls, color=col, lw=1.6, label=lbl)
        if rk in ("full", "sens_omp_pruned"):
            ax_s4b.fill_between(steps_b, q25_c, q75_c, color=col, alpha=0.14)
    ax_s4b.set_yscale("log")
    ax_s4b.set_xlabel("Adam steps in shifted regime")
    ax_s4b.set_ylabel("Held-out test MSE")
    ax_s4b.set_title("b  Learning curves after 50% pruning (r = 12)", loc="left", fontweight="bold")

    ax_s4c = fig.add_subplot(gs_s4[1, 1])
    pf_order = [
        ("sens_struct_pruned", "Spectral coverage", PAL["olive"], "D"),
        ("random_pruned", "Random", PAL["slate"], "o"),
        ("sens_fisher_pruned", "Marginal gradient", PAL["rust"], "v"),
        ("hankel_pruned", "Hankel", PAL["purple"], "^"),
        ("sens_omp_pruned", "Sens-OMP", PAL["teal"], "s"),
        ("full", "Unpruned (24)", PAL["blue"], "o"),
    ]
    yp = np.arange(len(pf_order))
    for yi, (rk, lbl, col, mk) in zip(yp, pf_order):
        d = pf[rk]["final_mse_B"]
        ax_s4c.errorbar(d["median"], yi, xerr=[[max(d["median"] - d["q25"], 0.0)], [max(d["q75"] - d["median"], 0.0)]], fmt=mk, color=col, ms=5.5, capsize=3.0)
    ax_s4c.set_yticks(yp)
    ax_s4c.set_yticklabels([r[1] for r in pf_order], fontsize=7.0)
    ax_s4c.set_xlabel("Post-shift test MSE")
    ax_s4c.set_title("c  Frozen-pole adapter (10 modes)", loc="left", fontweight="bold")
    save_fig(fig, out_dir, "FigS4_ssm_adaptation")

    # -------------------------------------------------------------------------
    # Fig S5: Neural-clock robustness (7 panels, a-g)
    # -------------------------------------------------------------------------
    eff = load_json("nmi_effective_age_smm.json")
    vc = load_json("nmi_volterra_convergence.json")
    mnb = load_json("modern_neural_baselines.json")
    rt_tr = load_json("renewal_transfer_summary.json")

    fig = plt.figure(figsize=(11.4, 11.2))
    gs_s5 = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[0.95, 1.15, 1.0], hspace=0.45)
    gs_s5_r1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_s5[0], wspace=0.34)
    gs_s5_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_s5[1], wspace=0.30)
    gs_s5_r3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_s5[2], wspace=0.30)

    # a: Moment-matched lognormal truth densities (State A, Trait -1 vs Trait +1)
    ax_s5a = fig.add_subplot(gs_s5_r1[0, 0])
    t_ln = np.linspace(0.01, 5.0, 260)
    sigma_ln = float(np.sqrt(_LN_SIGMA2))
    for tr_v, lbl, col in [(-1.0, "Trait -1", PAL["blue"]), (1.0, "Trait +1", PAL["purple"])]:
        blend = (1.0 + tr_v) / 2.0
        z_norm = t_ln / float(SYN_MEANS[0])
        pdf_mix = np.zeros_like(z_norm)
        for bi, bw in enumerate([1.0 - blend, blend]):
            p_comp = _LN_PROB[bi]
            loc_lo, loc_hi = _LN_LOC[bi]
            # Exact lognormal pdf matching lognormal_cdf_normalized: mean=loc, log-var=_LN_SIGMA2
            for w_c, loc_c in [(p_comp, loc_lo), (1.0 - p_comp, loc_hi)]:
                scale_c = loc_c * np.exp(-0.5 * _LN_SIGMA2)
                pdf_mix += bw * w_c * sp_lognorm.pdf(z_norm, s=sigma_ln, scale=scale_c) / float(SYN_MEANS[0])
        ax_s5a.plot(t_ln, pdf_mix, color=col, lw=1.7, label=lbl)
    ax_s5a.set_xlabel("Residence time")
    ax_s5a.set_ylabel("Density")
    ax_s5a.set_title("a  Moment-matched laws (LN, State A)", loc="left", fontweight="bold")
    ax_s5a.legend(frameon=False, fontsize=6.4)

    # b: Aged-pulse forecast (Lognormal truth)
    ax_s5b = fig.add_subplot(gs_s5_r1[0, 1])
    rt_e = eff["reference_trajectories"]
    times_e = np.asarray(rt_e["times"], dtype=float)
    ax_s5b.axvspan(0.5, 1.5, color=PAL["soft_amber"], alpha=0.75)
    ax_s5b.plot(times_e, rt_e["lognormal"]["truth_pulse_trait_m1_stateA"], color=PAL["ink"], lw=2.0, label="Truth")
    ax_s5b.plot(times_e, np.median(np.asarray(rt_e["lognormal"]["neural_phase"]["pulse_trait_m1_stateA_all_seeds"]), axis=0), color=PAL["teal"], ls="--", lw=1.6, label="DRN")
    ax_s5b.plot(times_e, np.median(np.asarray(nsm["studies"]["lognormal"]["neural_smm_volterra"]["pulse_trait_m1_stateA_all_seeds"]), axis=0), color=PAL["purple"], ls=":", lw=1.5, label="Wall-clock")
    ax_s5b.plot(times_e, np.median(np.asarray(eff["part2_fitted_10seed_benchmarks"]["lognormal"]["eff_age_neural_smm"]["0.05"]["trajectories"]["pulse_trait_m1_stateA_all_seeds"]), axis=0), color=PAL["rust"], ls="-.", lw=1.4, label="EffAge")
    ax_s5b.plot(times_e, np.median(np.asarray(eff["part2_fitted_10seed_benchmarks"]["lognormal"]["eff_age_entry_ctx_smm"]["0.05"]["trajectories"]["pulse_trait_m1_stateA_all_seeds"]), axis=0), color=PAL["gold"], ls=":", lw=1.5, label="+ entry")
    ax_s5b.set_xlabel("Time after preparation")
    ax_s5b.set_ylabel(r"$P_{AA}$")
    ax_s5b.set_title("b  Aged-pulse forecast (LN)", loc="left", fontweight="bold")
    ax_s5b.legend(frameon=False, fontsize=5.8, loc="upper right")

    # c: Out-of-family balanced KL (Lognormal truth)
    ax_s5c = fig.add_subplot(gs_s5_r1[0, 2])
    l_n = nsm["studies"]["lognormal"]
    ln_rows = [
        ("Weibull", l_n["weibull_smm_volterra"]["summary"]["balanced_kl"], PAL["slate"]),
        ("LN-SMM", l_n["lognormal_smm_volterra"]["summary"]["balanced_kl"], PAL["blue"]),
        ("Moment-PH", mnb["lognormal"]["mean_shape"]["metrics"]["balanced_kl"], PAL["muted"]),
        ("Wall-clock", l_n["neural_smm_volterra"]["summary"]["balanced_kl"], PAL["purple"]),
        ("DRN", mnb["lognormal"]["neural_phase"]["metrics"]["balanced_kl"], PAL["teal"]),
        ("+ entry", eff["part2_fitted_10seed_benchmarks"]["lognormal"]["eff_age_entry_ctx_smm"]["0.05"]["summary"]["balanced_kl"], PAL["gold"]),
        ("EffAge", eff["part2_fitted_10seed_benchmarks"]["lognormal"]["eff_age_neural_smm"]["0.05"]["summary"]["balanced_kl"], PAL["rust"]),
    ]
    yc = np.arange(len(ln_rows))
    for yi, (_, d, col) in zip(yc, ln_rows):
        ax_s5c.errorbar(d["median"], yi, xerr=[[max(d["median"] - d["q25"], 0.0)], [max(d["q75"] - d["median"], 0.0)]], fmt="o", color=col, ms=4.8, capsize=2.2)
    ax_s5c.set_xscale("log")
    ax_s5c.set_yticks(yc)
    ax_s5c.set_yticklabels([r[0] for r in ln_rows], fontsize=6.8)
    ax_s5c.set_xlabel("Excess KL (nats)")
    ax_s5c.set_title("c  Out-of-family error (LN)", loc="left", fontweight="bold")

    # d: Internal progression & grid convergence (Balanced KL vs dt)
    ax_s5d = fig.add_subplot(gs_s5_r2[0, 0])
    phc = vc["primary_ph_convergence"]
    dts_vc = sorted((float(k) for k in phc.keys()), reverse=True)
    ax_s5d.loglog(dts_vc, [phc[str(dt)]["summary"]["balanced_kl"]["median"] for dt in dts_vc], "s-", color=PAL["purple"], lw=1.6, label="Wall-clock fit")
    ax_s5d.loglog(dts_vc, [phc[str(dt)]["oracle_exact_hazard_discretization"]["balanced_kl"] for dt in dts_vc], "s:", color=PAL["purple"], mfc="white", lw=1.3, label="Wall-clock oracle")
    ea_f = eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_neural_smm"]
    dts_ea = sorted((float(k) for k in ea_f.keys()), reverse=True)
    ax_s5d.loglog(dts_ea, [ea_f[str(dt)]["summary"]["balanced_kl"]["median"] for dt in dts_ea], "o-", color=PAL["rust"], lw=1.6, label="EffAge fit")
    eo_only = eff["part1_exact_hazard_oracles"]["ph"]["eff_age_only"]
    dts_eo = sorted((float(k) for k in eo_only.keys()), reverse=True)
    ax_s5d.loglog(dts_eo, [eo_only[str(dt)]["balanced_kl"] for dt in dts_eo], "o:", color=PAL["rust"], mfc="white", lw=1.3, label="EffAge oracle")
    ec_or_ph = eff["part1_exact_hazard_oracles"]["ph"]["eff_age_entry_ctx"]
    ec_or_ln = eff["part1_exact_hazard_oracles"]["lognormal"]["eff_age_entry_ctx"]
    dts_ec = sorted((float(k) for k in ec_or_ph.keys()), reverse=True)
    ax_s5d.loglog(dts_ec, [ec_or_ph[str(dt)]["balanced_kl"] for dt in dts_ec], "^-", color=PAL["blue"], lw=1.5, label="Entry oracle (PH)")
    ax_s5d.loglog(dts_ec, [ec_or_ln[str(dt)]["balanced_kl"] for dt in dts_ec], "v--", color=PAL["gold"], lw=1.5, label="Entry oracle (LN)")
    drn_bkl = mnb["primary"]["neural_phase"]["metrics"]["balanced_kl"]
    ax_s5d.axhline(drn_bkl["median"], color=PAL["teal"], ls="--", lw=1.5, label="DRN fit (cont.)")
    ax_s5d.axhspan(drn_bkl["q25"], drn_bkl["q75"], color=PAL["teal"], alpha=0.12)
    ax_s5d.invert_xaxis()
    ax_s5d.set_xticks(dts_vc)
    ax_s5d.set_xticklabels([f"{dt:g}" for dt in dts_vc])
    ax_s5d.set_xlabel(r"Age step $\Delta t$")
    ax_s5d.set_ylabel("Balanced excess KL (nats)")
    ax_s5d.set_title("d  Internal progression & grid convergence", loc="left", fontweight="bold")
    ax_s5d.legend(frameon=False, fontsize=5.8, ncol=2, loc="lower left")

    # e: Intervention error vs fitting cost (Pulse RMSE pp vs Median 3-start fit time s)
    ax_s5e = fig.add_subplot(gs_s5_r2[0, 1])
    drn_pr = mnb["primary"]["neural_phase"]["metrics"]["pulse_effect_rmse"]
    ax_s5e.axhline(100 * drn_pr["median"], color=PAL["teal"], ls="--", lw=1.5, label="DRN error reference")
    ax_s5e.axhspan(100 * drn_pr["q25"], 100 * drn_pr["q75"], color=PAL["teal"], alpha=0.14)
    wc_t = [phc[str(dt)]["summary"]["fit_seconds"]["median"] for dt in dts_vc]
    wc_p = [phc[str(dt)]["summary"]["pulse_effect_rmse_pp"]["median"] for dt in dts_vc]
    ax_s5e.plot(wc_t, wc_p, "s-", color=PAL["purple"], lw=1.6, label="Wall-clock")
    for dt, xt, yp_v in zip(dts_vc, wc_t, wc_p):
        ax_s5e.annotate(f"{dt:g}", (xt, yp_v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.3, color=PAL["purple"])
    ea_t = [ea_f[str(dt)]["summary"]["fit_seconds"]["median"] for dt in dts_ea]
    ea_p = [ea_f[str(dt)]["summary"]["pulse_effect_rmse_pp"]["median"] for dt in dts_ea]
    ax_s5e.plot(ea_t, ea_p, "o-", color=PAL["rust"], lw=1.6, label="EffAge")
    for dt, xt, yp_v in zip(dts_ea, ea_t, ea_p):
        ax_s5e.annotate(f"{dt:g}", (xt, yp_v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.3, color=PAL["rust"])
    ec_05 = eff["part2_fitted_10seed_benchmarks"]["ph"]["eff_age_entry_ctx_smm"]["0.05"]["summary"]
    ax_s5e.scatter([ec_05["fit_seconds"]["median"]], [ec_05["pulse_effect_rmse_pp"]["median"]], s=48, marker="D", color=PAL["gold"], label="+ entry (0.05)", zorder=5)
    ax_s5e.set_xscale("log")
    ax_s5e.set_xlabel("Median three-start fit time (s)")
    ax_s5e.set_ylabel("Pulse-effect RMSE (pp)")
    ax_s5e.set_title("e  Intervention error and fitting cost", loc="left", fontweight="bold")
    ax_s5e.legend(frameon=False, fontsize=6.3, loc="center left")

    # f & g: Few-shot reuse (phase-type targets & lognormal target)
    budgets_tr = [400, 2000, 8000]
    tr_arms = [
        ("neural_phase.pretrained_code", "DRN: 4-coeff code", PAL["blue"], "o", "-"),
        ("neural_phase.pretrained_full", "DRN: full adapt.", PAL["teal"], "^", "--"),
        ("neural_phase.scratch", "DRN: scratch", PAL["navy"], "s", ":"),
        ("latent_ode.pretrained_code", "Latent ODE: code", PAL["rust"], "o", "-"),
        ("latent_ode.pretrained_full", "Latent ODE: full", PAL["purple"], "^", "-."),
        ("latent_ode.scratch", "Latent ODE: scratch", PAL["amber"], "s", "--"),
    ]
    for ci, (tk, title_s) in enumerate([("heldout_ph", "f  Few-shot reuse: phase-type targets"), ("lognormal", "g  Few-shot reuse: lognormal target")]):
        ax = fig.add_subplot(gs_s5_r3[0, ci])
        for ak, lbl, col, mk, ls in tr_arms:
            vals = [rt_tr[tk][str(b)]["arms"][ak]["balanced_kl"] for b in budgets_tr]
            ax.plot(budgets_tr, vals, marker=mk, ls=ls, color=col, lw=1.5, ms=4.8, label=lbl)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(budgets_tr)
        ax.set_xticklabels(["400", "2,000", "8,000"])
        ax.set_xlabel("Target cells")
        ax.set_ylabel("Balanced KL (nats)")
        ax.set_title(title_s, loc="left", fontweight="bold")
        if ci == 0:
            ax.legend(frameon=False, fontsize=5.8, ncol=2, loc="lower left")
    save_fig(fig, out_dir, "FigS5_neural_clock_robustness")

    # -------------------------------------------------------------------------
    # Fig S6: Bacterial validation (10 panels, a-j)
    # -------------------------------------------------------------------------
    ec = load_json("nmi_ecoli_info_matched_audit.json")
    aud = load_json("nmi_ecoli_protocol_audit.json")
    eco_m = load_json("nmi_ecoli_mechanism_validation.json")
    t_min = np.asarray(ec["part2_strict_snapshot_distribution_curves"]["t_min"], dtype=float)

    fig = plt.figure(figsize=(11.6, 12.6))
    gs_s6 = gridspec.GridSpec(4, 1, figure=fig, height_ratios=[0.95, 0.95, 1.15, 0.95], hspace=0.46)
    gs_s6_r1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_s6[0], wspace=0.28)
    gs_s6_r2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_s6[1], wspace=0.28)
    gs_s6_r3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_s6[2], wspace=0.30)
    gs_s6_r4 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_s6[3], wspace=0.32)

    for ci, (temp, xmax, l_s, l_h) in enumerate([("25", 120, "a", "d"), ("27", 85, "b", "e"), ("37", 55, "c", "f")]):
        td = ec["part2_strict_snapshot_distribution_curves"]["temperatures"][temp]
        ax_s = fig.add_subplot(gs_s6_r1[0, ci])
        ax_h = fig.add_subplot(gs_s6_r2[0, ci])
        emp_s = np.asarray(td["empirical_longitudinal"]["surv"], dtype=float)
        emp_h = np.asarray([np.nan if v is None else v for v in td["empirical_longitudinal"]["haz_s_ge_005"]], dtype=float)
        ax_s.plot(t_min, emp_s, color=PAL["ink"], lw=1.7, label="Longitudinal")
        ax_h.plot(t_min, emp_h, color=PAL["ink"], lw=1.7, label="Longitudinal")
        for mkey, lbl, col, ls in [
            ("strict_full_drn", "Strict DRN", PAL["teal"], "--"),
            ("binary_p3_drn", "Binary DRN", PAL["blue"], "-."),
            ("pava_pchip", "PAVA+PCHIP", PAL["slate"], ":"),
            ("ctmc_strict", "CTMC", PAL["rust"], ":"),
        ]:
            md = td["models_5fold_curves_and_metrics"][mkey]
            ax_s.plot(t_min, np.asarray(md["surv_mean"], dtype=float), color=col, ls=ls, lw=1.4, label=lbl)
            ax_h.plot(t_min, np.asarray([np.nan if v is None else v for v in md["haz_mean_s_ge_005"]], dtype=float), color=col, ls=ls, lw=1.4, label=lbl)
        ax_s.set_xlim(0, xmax)
        ax_h.set_xlim(0, xmax)
        ax_s.set_title(f"{l_s}  {temp} °C Survival", loc="left", fontweight="bold")
        ax_h.set_title(f"{l_h}  {temp} °C Hazard", loc="left", fontweight="bold")
        ax_h.set_xlabel("Division time (min)")
        if ci == 0:
            ax_s.set_ylabel("Survival S(t)")
            ax_h.set_ylabel(r"Hazard ($\mathrm{min}^{-1}$)")
            ax_s.legend(frameon=False, fontsize=5.8, loc="lower left")

    # g & h: Protocol audit (KS & Relative hazard RMSE across 6 protocols x 3 temperatures)
    p1_aud = aud["part1_5fold_protocol_comparison_T17"]
    proto_defs = [
        ("PAVA+PCHIP", lambda t: p1_aud[t]["nonparam_pava_pchip"]),
        ("Binary DRN", lambda t: p1_aud[t]["binary_p3_only_frailty_drn"]),
        ("Retrospective", lambda t: p1_aud[t]["protocols_frailty_drn"]["retro_cumprog"]),
        ("Birth-assisted", lambda t: p1_aud[t]["protocols_frailty_drn"]["causal_doubling_mono"]),
        ("Strict, fixed labels", lambda t: p1_aud[t]["protocols_frailty_drn"]["instant_tertiles"]),
        ("Strict + emission", lambda t: p1_aud[t]["instant_tertiles_with_obs_model"]),
    ]
    for ci, (metric_k, xl, title_s) in enumerate([("ks", "Held-out KS", "g  Protocol audit: distributional error"), ("haz_rel_rmse", "Relative hazard RMSE", "h  Protocol audit: hazard error")]):
        ax = fig.add_subplot(gs_s6_r3[0, ci])
        ax.axhspan(4.5, 5.5, color=PAL["soft_teal"], alpha=0.85, zorder=0)
        for pi, (plbl, pfn) in enumerate(proto_defs):
            for off, temp, col, mk in [(-0.18, "25", PAL["blue"], "o"), (0.0, "27", PAL["teal"], "s"), (0.18, "37", PAL["rust"], "^")]:
                d = pfn(temp)[metric_k]
                ax.errorbar(d["mean"], pi + off, xerr=d["sd"], fmt=mk, color=col, ms=4.2, capsize=2.0, label=f"{temp} °C" if pi == 0 else None)
        ax.set_yticks(np.arange(len(proto_defs)))
        ax.set_yticklabels([r[0] for r in proto_defs] if ci == 0 else [], fontsize=6.9)
        ax.set_xlabel(xl)
        ax.set_title(title_s, loc="left", fontweight="bold")
        if ci == 0:
            ax.legend(frameon=False, fontsize=6.2, loc="lower right")

    # i: Birth-assisted sub-phase recovery scatter
    ax_s6i = fig.add_subplot(gs_s6_r4[0, 0])
    all_v = []
    for temp, col, mk in [("25", PAL["blue"], "o"), ("27", PAL["teal"], "s"), ("37", PAL["rust"], "^")]:
        sp_d = p1_aud[temp]["subphase_mean_recovery"]["causal_doubling_mono"]
        ax_s6i.scatter(sp_d["emp_means_avg"], sp_d["pred_means_avg"], color=col, marker=mk, s=36, label=f"{temp} °C (MAE {sp_d['mae_min_mean']:.2f} min)")
        all_v.extend(sp_d["emp_means_avg"] + sp_d["pred_means_avg"])
    lo_s, hi_s = min(all_v) - 1.5, max(all_v) + 1.5
    ax_s6i.plot([lo_s, hi_s], [lo_s, hi_s], ls="--", color=PAL["slate"], lw=0.9)
    ax_s6i.set_xlabel("Longitudinal phase mean (min)")
    ax_s6i.set_ylabel("Inferred phase mean (min)")
    ax_s6i.set_title("i  Birth-assisted sub-phase recovery", loc="left", fontweight="bold")
    ax_s6i.legend(frameon=False, fontsize=6.2, loc="upper left")

    # j: Temperature-transfer limits (LOTO)
    ax_s6j = fig.add_subplot(gs_s6_r4[0, 1])
    loto = eco_m["ecoli_loto_transfer"]
    lk = [("holdout_27C", "27 °C\ninterp."), ("holdout_25C", "25 °C\nextrap."), ("holdout_37C", "37 °C\nextrap.")]
    xl_j = np.arange(len(lk))
    w_j = 0.25
    ax_s6j.bar(xl_j - w_j, [loto[k]["frailty_drn"]["ks"] for k, _ in lk], w_j, color=PAL["blue"], label="Frailty-DRN")
    ax_s6j.bar(xl_j, [loto[k]["renewal_drn"]["ks"] for k, _ in lk], w_j, color=PAL["teal"], label="Renewal-DRN")
    ax_s6j.bar(xl_j + w_j, [loto[k]["ctmc"]["ks"] for k, _ in lk], w_j, color=PAL["slate"], label="CTMC")
    ax_s6j.set_xticks(xl_j)
    ax_s6j.set_xticklabels([lbl for _, lbl in lk], fontsize=6.9)
    ax_s6j.set_ylabel("Held-out KS")
    ax_s6j.set_title("j  Temperature-transfer limits (LOTO)", loc="left", fontweight="bold")
    ax_s6j.legend(frameon=False, fontsize=6.2, loc="upper left")
    save_fig(fig, out_dir, "FigS6_bacterial_validation")

    # -------------------------------------------------------------------------
    # Fig S7: Hematopoiesis (9 panels, a-i)
    # -------------------------------------------------------------------------
    hem = load_json("hematopoiesis_branching_summary.json")
    bio_h = load_json("nmi_bio_uncertainty_and_proliferation.json")["hematopoiesis"]
    traj = hem["trajectories_days_1to7"]
    days_t = np.asarray(traj["days"], dtype=float)
    emp_f = np.asarray(traj["empirical_fractions"], dtype=float)
    drn_f = np.asarray(traj["compiled_drn_fractions"], dtype=float)
    pos_f = np.asarray(traj["universal_pos_fractions"], dtype=float)
    ctm_f = np.asarray(traj["ctmc_fractions"], dtype=float)
    comps = hem["compartments"]

    fig, axes = plt.subplots(3, 3, figsize=(10.6, 9.6))
    fig.subplots_adjust(hspace=0.44, wspace=0.34)
    letters_s7 = ["a", "b", "c", "d", "e", "f", "g"]
    for idx in range(7):
        ax = axes[idx // 3, idx % 3]
        ax.axvspan(5.0, 7.0, color=PAL["soft_slate"], alpha=0.85, zorder=0)
        ax.axvline(5.0, color=PAL["slate"], ls="--", lw=0.8)
        ax.plot(days_t, drn_f[:, idx], color=PAL["blue"], lw=1.6, label="Compiled DRN")
        ax.plot(days_t, pos_f[:, idx], color=PAL["teal"], ls="--", lw=1.5, label="Pos-Sens")
        ax.plot(days_t, ctm_f[:, idx], color=PAL["slate"], ls=":", lw=1.4, label="CTMC")
        ax.scatter(days_t, emp_f[:, idx], color=PAL["ink"], s=22, zorder=5, label="Observed")
        ax.set_xticks([1, 3, 5, 7])
        ax.set_xlabel("Culture day")
        if idx % 3 == 0:
            ax.set_ylabel("Fraction")
        ax.set_title(f"{letters_s7[idx]}  {comps[idx]}", loc="left", fontweight="bold")
        if idx == 0:
            ax.legend(frameon=False, fontsize=6.0, loc="lower left")

    # h: Bead-calibrated absolute fold expansion
    ax_h = axes[2, 1]
    ds_fe = [int(d) for d in ("1", "2", "3", "4", "5", "6", "7")]
    ax_h.plot(ds_fe, [bio_h["absolute_fold_expansion_by_day"][str(d)]["mean_fold_vs_input"] for d in ds_fe], "o-", color=PAL["blue"], lw=1.7)
    ax_h.set_xticks([1, 3, 5, 7])
    ax_h.set_xlabel("Culture day")
    ax_h.set_ylabel("Fold abundance vs. input")
    ax_h.set_title("h  Absolute expansion", loc="left", fontweight="bold")

    # i: Growth sensitivity sweep
    ax_i = axes[2, 2]
    sw_mc = bio_h["differential_proliferation_sweep"]["mlp_vs_cmp"]
    sw_gm = bio_h["differential_proliferation_sweep"]["gmp_vs_mep"]
    ax_i.axvline(0.0, color=PAL["slate"], ls=":", lw=0.8)
    ax_i.plot([r["delta_g_mlp_minus_cmp_per_day"] for r in sw_mc], [100 * r["p_mpp_to_mlp"] for r in sw_mc], "o-", color=PAL["teal"], lw=1.6, label="MPP -> MLP")
    ax_i.plot([r["delta_g_gmp_minus_mep_per_day"] for r in sw_gm], [100 * r["p_cmp_to_gmp"] for r in sw_gm], "s-", color=PAL["rust"], lw=1.6, label="CMP -> GMP")
    ax_i.set_xlabel(r"Growth contrast $\Delta g$ ($\mathrm{day}^{-1}$)")
    ax_i.set_ylabel("Inferred branch fraction (%)")
    ax_i.set_title("i  Growth sensitivity", loc="left", fontweight="bold")
    ax_i.legend(frameon=False, fontsize=6.3)
    save_fig(fig, out_dir, "FigS7_hematopoiesis")

    # -------------------------------------------------------------------------
    # Fig S8: Epidemic identifiability (6 panels, a-f)
    # -------------------------------------------------------------------------
    flu_u = load_json("nmi_influenza_uq_audit.json")
    flu_nr = load_json("nmi_influenza_nonretro_control.json")
    phi = float(flu_u["reference_bounded_k12"]["quasi_overdispersion_phi"])
    q_thr = 0.5 * 3.84145882 * phi
    m_thr = 0.5 * 3.84145882

    fig, axes = plt.subplots(3, 2, figsize=(10.4, 9.8))
    fig.subplots_adjust(hspace=0.45, wspace=0.34)

    for ci, (split_k, title_s) in enumerate([("days_1to8_to_9to14", "a  Days 9–14 forecast"), ("days_1to9_to_10to14", "b  Days 10–14 forecast")]):
        ax = axes[0, ci]
        f_rows = [
            ("LTC", flu_nr["neural_comparators"]["ltc_ode"][split_k]["causal_internal_val"]["test"]["mean_kl_nats"], PAL["rust"]),
            ("Latent ODE", flu_nr["neural_comparators"]["latent_ode"][split_k]["causal_internal_val"]["test"]["mean_kl_nats"], PAL["rust"]),
            ("S4D", flu_nr["neural_comparators"]["s4d_ode"][split_k]["causal_internal_val"]["test"]["mean_kl_nats"], PAL["rust"]),
            ("Mamba", flu_nr["neural_comparators"]["mamba_ssm"][split_k]["causal_internal_val"]["test"]["mean_kl_nats"], PAL["rust"]),
            ("Neural-CME", flu_nr["neural_comparators"]["neural_cme"][split_k]["causal_internal_val"]["test"]["mean_kl_nats"], PAL["rust"]),
            ("Markov", flu_nr["mechanistic_models"]["markov_seicr"][split_k]["mean_kl_nats"], PAL["slate"]),
            ("DRN", flu_nr["mechanistic_models"]["mean_field_drn"][split_k]["mean_kl_nats"], PAL["blue"]),
        ]
        yf = np.arange(len(f_rows))
        for yi, (_, val, col) in zip(yf, f_rows):
            ax.scatter([val], [yi], s=36, color=col, zorder=4)
            ax.text(val * 1.15, yi, f"{val:.4f}", va="center", fontsize=6.5, color=col, fontweight="bold" if col == PAL["blue"] else "normal")
        ax.set_xscale("log")
        ax.set_xlim(0.008, 2.5)
        ax.set_yticks(yf)
        ax.set_yticklabels([r[0] for r in f_rows] if ci == 0 else [], fontsize=7.0)
        ax.set_xlabel("Held-out KL (nats)")
        ax.set_title(title_s, loc="left", fontweight="bold")

    prof_specs = [
        (axes[1, 0], "m_I_days", "Mean duration (days)", "c  Infectious mean", PAL["blue"], False),
        (axes[1, 1], "m_E_days", "Mean duration (days)", "d  Exposed mean", PAL["teal"], False),
        (axes[2, 0], "beta", r"$\beta$ ($\mathrm{day}^{-1}$)", "e  Transmission rate", PAL["purple"], True),
        (axes[2, 1], "k_I", r"Shape $k_I$", "f  Infectious shape", PAL["rust"], True),
    ]
    for ax, pk, xl, title_s, col, ceil_flag in prof_specs:
        pr = flu_u["profile_likelihood_k12"][pk]
        ci_q = pr["profile_ci95_quasi_overdispersed"]
        ax.axvspan(ci_q[0], ci_q[1], color=col, alpha=0.10)
        ax.axhline(m_thr, color=PAL["slate"], ls=":", lw=0.9, label="Multinomial 95%")
        ax.axhline(q_thr, color=PAL["ink"], ls="--", lw=1.0, label="Quasi-likelihood 95%")
        ax.plot(pr["grid"], pr["delta_nll"], "o-", color=col, ms=3.2, lw=1.5)
        ax.set_ylim(-0.8, 26.0)
        ax.set_xlabel(xl)
        ax.set_ylabel(r"Profile $\Delta$NLL")
        ax.set_title(title_s, loc="left", fontweight="bold")
        if pk == "m_I_days":
            ax.legend(frameon=False, fontsize=6.0, loc="upper center")
        if ceil_flag:
            ax.axvline(pr["mle"], color=PAL["slate"], ls=":", lw=0.9)
            ax.annotate("Active ceiling", xy=(pr["mle"], 0.3), xytext=(pr["mle"] * 0.78, 6.2), arrowprops={"arrowstyle": "->", "color": col, "lw": 0.9}, fontsize=6.5, color=col)
    save_fig(fig, out_dir, "FigS8_epidemic_identifiability")

    # -------------------------------------------------------------------------
    # Fig S9: Temporal generalization (6 panels, a-f)
    # -------------------------------------------------------------------------
    r8n = load_json("r8_temporal_networks_upgraded.json")
    r10w = load_json("r10_zeroshot_warmstart_and_bootstraps.json")
    r8d = load_json("r8_defi_upgraded.json")
    r6u = load_json("r6_uniformity_closure.json")
    hdk_r5 = load_json("helpdesk_r5_complete.json")
    r7m = load_json("r7_mamba_thp_baselines.json")

    fig, axes = plt.subplots(3, 2, figsize=(10.6, 10.2))
    fig.subplots_adjust(hspace=0.45, wspace=0.34)

    # a: MOOC warm-start controls
    ws_m = r10w["mooc_warmstart_control"]
    m_order = [("mamba", "Mamba"), ("s4d", "S4D"), ("neural_cme", "Neural-CME"), ("latent_ode", "Latent ODE"), ("ltc", "LTC"), ("deep_2layer_mamba", "2L-Mamba")]
    ym = np.arange(len(m_order))
    axes[0, 0].axvline(r8n["mooc_v98_r8"]["talbot_sparse_hyper_drn_fresh_only"]["aged_kl"], color=PAL["blue"], ls="--", lw=1.3, label="DRN")
    for yi, (k, _) in zip(ym, m_order):
        a0, ws = ws_m[k]["clean_age0_aged_kl"], ws_m[k]["clamped_warmstart_or_shifted_aged_kl"]
        axes[0, 0].plot([ws, a0], [yi, yi], color=PAL["muted"], lw=1.4)
        axes[0, 0].scatter([a0], [yi], s=32, marker="s", color=PAL["slate"], label="Age zero" if yi == 0 else None, zorder=3)
        axes[0, 0].scatter([ws], [yi], s=38, marker="D", facecolors="white", edgecolors=PAL["rust"], lw=1.3, label="Warm start" if yi == 0 else None, zorder=4)
    axes[0, 0].set_yticks(ym)
    axes[0, 0].set_yticklabels([lbl for _, lbl in m_order], fontsize=7.0)
    axes[0, 0].set_xlabel("Aged KL (nats)")
    axes[0, 0].set_title("a  MOOC: warm-start controls", loc="left", fontweight="bold")
    axes[0, 0].legend(frameon=False, fontsize=6.0, loc="lower left")

    # b: Helpdesk warm-start controls
    ws_h = r10w["helpdesk_5fold_warmstart_control"]
    h_order = [("neural_cme", "Neural-CME"), ("s4d_ode", "S4D"), ("mamba", "Mamba"), ("latent_ode", "Latent ODE"), ("ltc_ode", "LTC")]
    yh = np.arange(len(h_order))
    axes[0, 1].axvline(0.0397, color=PAL["blue"], ls="--", lw=1.3, label="DRN")
    for yi, (k, _) in zip(yh, h_order):
        r = ws_h[k]
        axes[0, 1].plot([r["clamped_warmstart_or_shifted_mean"], r["clean_age0_mean"]], [yi, yi], color=PAL["muted"], lw=1.4)
        axes[0, 1].errorbar(r["clean_age0_mean"], yi, xerr=r["clean_age0_sd"], fmt="s", color=PAL["slate"], ms=4.5, capsize=2, label="Age zero" if yi == 0 else None)
        axes[0, 1].errorbar(r["clamped_warmstart_or_shifted_mean"], yi, xerr=r["clamped_warmstart_or_shifted_sd"], fmt="D", color=PAL["rust"], mfc="white", ms=5, capsize=2, label="Warm start" if yi == 0 else None)
    axes[0, 1].set_yticks(yh)
    axes[0, 1].set_yticklabels([lbl for _, lbl in h_order], fontsize=7.0)
    axes[0, 1].set_xlabel("Aged KL (nats)")
    axes[0, 1].set_title("b  Helpdesk: warm-start controls", loc="left", fontweight="bold")
    axes[0, 1].legend(frameon=False, fontsize=6.0, loc="center")

    # c: MOOC unknown entry ages coarsening
    co_m = r8n["mooc_v98_r8"]["coarsening_r8"]
    dts_m = sorted(float(k.split("_")[1]) for k in co_m.keys())
    for fk, lbl, col, mk, ls in [
        ("talbot_drn_aged_kl", "Talbot-DRN", PAL["blue"], "o", "-"),
        ("univ_hyper_pos_sens_aged_kl", "Hyper-Pos-Sens", PAL["teal"], "s", "--"),
        ("mamba_1l_aged_kl", "1L-Mamba", PAL["rust"], "D", "-"),
        ("ctmc_aged_kl", "CTMC", PAL["slate"], "v", "--"),
        ("hawkes_1jump_aged_kl", "1-jump Hawkes", PAL["purple"], "^", ":"),
    ]:
        axes[1, 0].plot(dts_m, [co_m[f"dt_{d}"][fk] for d in dts_m], marker=mk, ls=ls, color=col, lw=1.5, ms=4.5, label=lbl)
    axes[1, 0].set_xticks(dts_m)
    axes[1, 0].set_xticklabels([f"{int(d)}" for d in dts_m])
    axes[1, 0].set_xlabel("Sampling interval (h)")
    axes[1, 0].set_ylabel("Aged KL (nats)")
    axes[1, 0].set_title("c  MOOC: unknown entry ages", loc="left", fontweight="bold")
    axes[1, 0].legend(frameon=False, fontsize=6.0, ncol=2)

    # d: Helpdesk coarser observations
    hc_pos = r6u["helpdesk_r6_hyper_pos_coarsening"]
    hc_neu = hdk_r5["coarsening_neural_clean_age0"]
    hc_mt = r7m["helpdesk_mamba_and_thp"]["coarsening"]
    dts_h = [r["delta_t_days"] for r in hc_pos]
    axes[1, 1].plot(dts_h, [r["hyper_pos_sens_aged_kl"] for r in hc_pos], "o-", color=PAL["teal"], lw=1.7, label="Hyper-Pos-Sens")
    axes[1, 1].plot(dts_h, [r["ltc_ode_aged_kl_clean_age0"] for r in hc_neu], "s--", color=PAL["rust"], lw=1.4, label="LTC")
    axes[1, 1].plot(dts_h, [r["s4d_ode_aged_kl_clean_age0"] for r in hc_neu], "^:", color=PAL["purple"], lw=1.4, label="S4D")
    axes[1, 1].plot(dts_h, [r["neural_cme_aged_kl_clean_age0"] for r in hc_neu], "D-.", color=PAL["gold"], lw=1.4, label="Neural-CME")
    axes[1, 1].plot(dts_h, [r["latent_ode_aged_kl_clean_age0"] for r in hc_neu], "v--", color=PAL["amber"], lw=1.3, label="Latent ODE")
    axes[1, 1].plot(dts_h, [hc_mt[f"dt_{d}"]["mamba_aged_kl"] for d in dts_h], "o-", color=PAL["blue"], lw=1.4, label="1L-Mamba")
    axes[1, 1].plot(dts_h, [hc_mt[f"dt_{d}"]["thp_forecast_kl"] for d in dts_h], "X:", color=PAL["slate"], lw=1.4, label="THP")
    axes[1, 1].set_xticks(dts_h)
    axes[1, 1].set_xlabel("Sampling interval (days)")
    axes[1, 1].set_ylabel("Aged KL (nats)")
    axes[1, 1].set_title("d  Helpdesk: coarser observations", loc="left", fontweight="bold")
    axes[1, 1].legend(frameon=False, fontsize=5.8, ncol=2)

    # e & f: Financial horizons (all-age training & young-only training)
    mh = r8d["multi_horizon_zeroshot_transfer"]
    horizons = [10, 20, 30, 60, 120]
    for ci, (reg_k, title_s) in enumerate([("all_age_train_dt10", "e  Financial horizons: all-age training"), ("young_le15_train_dt10", "f  Financial horizons: young-only training")]):
        ax = axes[2, ci]
        ax.axhline(0.0, color=PAL["blue"], lw=1.1)
        for bk, lbl, col, mk, ls in [
            ("boot_mlp_comp_minus_nc", "MLP + age", PAL["purple"], "s", "--"),
            ("boot_m2_minus_nc", "2L-Mamba", PAL["rust"], "o", "-"),
            ("boot_weibull_minus_nc", "Weibull", PAL["slate"], "^", ":"),
        ]:
            diffs = [mh[reg_k][f"dt_{h}m"][bk]["mean_diff_alt_minus_ref"] for h in horizons]
            lo = [mh[reg_k][f"dt_{h}m"][bk]["ci95"][0] for h in horizons]
            hi = [mh[reg_k][f"dt_{h}m"][bk]["ci95"][1] for h in horizons]
            ax.plot(horizons, diffs, marker=mk, ls=ls, color=col, lw=1.6, ms=4.5, label=lbl)
            ax.fill_between(horizons, lo, hi, color=col, alpha=0.14)
        ax.set_xticks([10, 30, 60, 120])
        ax.set_xlabel("Forecast horizon (min)")
        ax.set_ylabel("NLL difference vs. DRN (nats)")
        ax.set_title(title_s, loc="left", fontweight="bold")
        if ci == 0:
            ax.legend(frameon=False, fontsize=6.4, loc="lower left")
    save_fig(fig, out_dir, "FigS9_temporal_generalization")

    # Fig S10: Nonlinear contextual timing laws (5 panels, a-e)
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
    ms = load_json("nmi_possens_multiscale_moment_audit.json")
    ssm = load_json("nmi_ssm_trained_adaptation.json")
    rs = ms["recovery_summary"]
    fb = ssm["full_finetune_by_budget"]
    pf = ssm["frozen_pole_adapter_r10"]
    lines = [
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\emph{Panel A: Multiscale two-rate Hyper-Erlang network ($D{=}63{\to}27$, ratio $12\times$, 30 paired datasets, 9,990 cells)}} \\",
        r"\textbf{Model} & \textbf{Dim} & \textbf{Slow mean (\%)} & \textbf{Coord.\ $c$ (\%)} & \textbf{Wt.\ $\alpha$ (\%)} & \textbf{KL (nats)} & \textbf{Hits / Neg.} & \textbf{Time (ms)} \\",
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
        r"Slow/fast mean ratio & Hyper-Pos-Sens & Hyper-Pos-Fwd & Plain trunc. & Moment match & BT \\",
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
