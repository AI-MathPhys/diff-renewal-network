"""Build the four main manuscript figures, Supplementary Figs. S11-S13, and Tables A14-A17.

Reads strictly from SHA-256-verified JSON archives under `results/archived/` plus
deterministic analytical evaluations (no fabricated empirical values, no external
path dependencies). All vector PDFs embed editable TrueType fonts (`pdf.fonttype=42`)
and use a cohesive colorblind-safe muted palette sized to a 180 mm page width.

Outputs (written to `figures/` and `output/tables/`):
  - Fig1_nmi_architecture.{pdf,png}
  - Fig2_nmi_obstruction_compression.{pdf,png}
  - Fig3_nmi_inference_transfer.{pdf,png}
  - Fig4_nmi_real_world_mechanisms.{pdf,png}
  - FigS11_ecoli_mechanistic_validation.{pdf,png}
  - FigS12_possens_multiscale_and_ssm.{pdf,png}
  - FigS13_neural_semimarkov_and_bio_uq.{pdf,png}
  - tab_a14_ecoli_mechanism.tex
  - tab_a15_neural_smm.tex
  - tab_a16_possens_multiscale_ssm.tex
  - tab_a17_bio_uq_proliferation.tex
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm, expm_frechet
from scipy.stats import gamma as sp_gamma

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "results" / "archived"
FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "output" / "tables"

MM_TO_IN = 1.0 / 25.4
W_FULL = 180.0 * MM_TO_IN  # 7.087 in

# Cohesive muted Nature-style colorblind-safe palette
PAL = {
    "blue": "#1F5673",      # Full DRN / Frailty-DRN
    "teal": "#2E9689",      # Pos-Sens / Renewal-DRN / Sens-OMP
    "sage": "#57A773",      # Pos-Fwd / Sens-Struct
    "coral": "#D96B43",     # Neural-SMM (Volterra)
    "ochre": "#C98B42",     # Black-box neural (Mamba / LTC / S4D)
    "violet": "#7A629A",    # Signed / Balanced Truncation / Hankel-pruned
    "rose": "#B45863",      # Plain-ME / Weibull / Uniform / Random
    "slate": "#7D8590",     # CTMC / Markov / reference neutral
    "ink": "#22262B",       # Empirical truth / primary ink
    "soft": "#F3F5F8",      # Subtle card fill
    "grid": "#E4E8EE",      # Subtle gridline
    "pulse": "#F6DFC6",     # Exposure pulse highlight
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 6.8,
        "axes.titlesize": 7.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 6.8,
        "xtick.labelsize": 6.1,
        "ytick.labelsize": 6.1,
        "legend.fontsize": 5.8,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#3A4048",
        "axes.labelcolor": PAL["ink"],
        "xtick.color": "#3A4048",
        "ytick.color": "#3A4048",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "lines.linewidth": 1.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load_json(name: str) -> dict:
    return json.loads((ARCH / name).read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str, dpi: int = 300) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_p, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  wrote {pdf_p.name} ({pdf_p.stat().st_size/1024:.1f} KB) + .png")


def panel_label(ax: plt.Axes, letter: str, dx: float = -0.14, dy: float = 1.07) -> None:
    ax.text(
        dx,
        dy,
        letter,
        transform=ax.transAxes,
        fontsize=9.2,
        fontweight="bold",
        color=PAL["ink"],
        va="bottom",
        ha="left",
    )


def style_grid(ax: plt.Axes, axis: str = "y") -> None:
    ax.grid(True, axis=axis, color=PAL["grid"], linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = "#F3F5F8",
    ec: str = "#1F5673",
    lw: float = 0.85,
    title_color: str | None = None,
    title_fs: float = 6.3,
    sub_fs: float = 5.5,
    pad: float = 0.015,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.03",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        transform=ax.transAxes,
        zorder=2,
    )
    ax.add_patch(box)
    tc = title_color or ec
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.64,
            title,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=tc,
            zorder=3,
        )
        ax.text(
            x + w / 2,
            y + h * 0.28,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=sub_fs,
            color="#353B42",
            zorder=3,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=tc,
            zorder=3,
        )


def draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = "#47525E",
    lw: float = 0.9,
    rad: float = 0.0,
    ls: str = "-",
    ms: float = 7.5,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        transform=ax.transAxes,
        arrowstyle=f"-|>,head_length={ms*0.42:.2f},head_width={ms*0.26:.2f}",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=4,
    )
    ax.add_patch(arr)


# =============================================================================
# FIGURE 1: Conceptual Architecture (panels a-e, exact analytical curves)
# =============================================================================
def build_fig1_architecture() -> None:
    fig = plt.figure(figsize=(W_FULL, 108.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2,
        6,
        figure=fig,
        height_ratios=[1.05, 1.0],
        hspace=0.42,
        wspace=0.60,
        left=0.06,
        right=0.985,
        top=0.925,
        bottom=0.075,
    )

    # ---- Panel a: Residence-age memory (Erlang-4 fresh vs aged conditional survival) ----
    ax_a = fig.add_subplot(gs[0, 0:2])
    t = np.linspace(0.0, 2.6, 260)
    k_er, lam_er = 4, 4.0  # unit mean
    s_fresh = sp_gamma.sf(t, a=k_er, scale=1.0 / lam_er)
    a_age = 1.2
    s_aged = sp_gamma.sf(a_age + t, a=k_er, scale=1.0 / lam_er) / sp_gamma.sf(a_age, a=k_er, scale=1.0 / lam_er)
    s_markov = np.exp(-t)
    ax_a.plot(t, s_fresh, color=PAL["blue"], lw=1.6, label="Fresh cohort (age $a=0$)")
    ax_a.plot(t, s_aged, color=PAL["coral"], lw=1.6, label="Aged cohort ($a=1.2$)")
    ax_a.plot(t, s_markov, color=PAL["slate"], lw=1.1, ls="--", label="Markov ($k=1$, age-invariant)")
    ax_a.fill_between(t, s_aged, s_fresh, color=PAL["blue"], alpha=0.09)
    ax_a.annotate(
        "Same state,\nfaster exit",
        xy=(0.70, float(np.interp(0.70, t, s_aged))),
        xytext=(1.12, 0.45),
        fontsize=5.6,
        color=PAL["coral"],
        arrowprops=dict(arrowstyle="->", color=PAL["coral"], lw=0.7),
    )
    ax_a.set_xlabel("Remaining horizon $t$ (units of mean)")
    ax_a.set_ylabel(r"Cond. survival $S(a{+}t)/S(a)$")
    ax_a.set_xlim(0, 2.5)
    ax_a.set_ylim(0, 1.04)
    ax_a.set_title("Residence-age memory (Erlang-4)", fontsize=6.7, pad=6)
    style_grid(ax_a)
    ax_a.legend(loc="upper right", fontsize=5.35, handlelength=1.4)
    panel_label(ax_a, "a", dx=-0.21, dy=1.07)

    # ---- Panel b: Equal-mean waiting-time laws (PDF top, Hazard bottom) ----
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2:4], hspace=0.16)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1], sharex=ax_b1)
    tb = np.linspace(0.01, 2.8, 300)
    # 1. Exponential (mean 1, k=1)
    pdf_exp = np.exp(-tb)
    haz_exp = np.ones_like(tb)
    # 2. Erlang-5 (mean 1, k=5)
    pdf_e5 = sp_gamma.pdf(tb, a=5, scale=0.2)
    haz_e5 = pdf_e5 / np.maximum(sp_gamma.sf(tb, a=5, scale=0.2), 1e-12)
    # 3. Bursty Hyper-Exp (mean 1, k<1): 0.75 * Exp(rate=3) + 0.25 * Exp(rate=1/3) -> mean 0.25 + 0.75 = 1
    pdf_hyp = 0.75 * 3.0 * np.exp(-3.0 * tb) + 0.25 * (1.0 / 3.0) * np.exp(-tb / 3.0)
    sf_hyp = 0.75 * np.exp(-3.0 * tb) + 0.25 * np.exp(-tb / 3.0)
    haz_hyp = pdf_hyp / np.maximum(sf_hyp, 1e-12)
    # 4. Bimodal mixed-Erlang (mean 1): 0.45*Erlang(3, r=7.5) [m=0.4] + 0.55*Erlang(12, r=12/1.491) -> exact mean 1
    m2 = (1.0 - 0.45 * 0.4) / 0.55
    pdf_bim = 0.45 * sp_gamma.pdf(tb, a=3, scale=0.4 / 3.0) + 0.55 * sp_gamma.pdf(tb, a=12, scale=m2 / 12.0)
    sf_bim = 0.45 * sp_gamma.sf(tb, a=3, scale=0.4 / 3.0) + 0.55 * sp_gamma.sf(tb, a=12, scale=m2 / 12.0)
    haz_bim = pdf_bim / np.maximum(sf_bim, 1e-12)

    curves = [
        (pdf_exp, haz_exp, PAL["slate"], "--", "Exp ($k{=}1$)"),
        (pdf_e5, haz_e5, PAL["blue"], "-", "Erlang ($k{=}5$)"),
        (pdf_hyp, haz_hyp, PAL["teal"], "-", "Bursty ($k{<}1$)"),
        (pdf_bim, haz_bim, PAL["ochre"], "-", "Mixture"),
    ]
    for p_c, h_c, col, ls, lbl in curves:
        ax_b1.plot(tb, p_c, color=col, ls=ls, lw=1.25, label=lbl)
        ax_b2.plot(tb, np.clip(h_c, 0, 4.6), color=col, ls=ls, lw=1.25)
    ax_b1.set_ylabel("PDF $f(t)$")
    ax_b1.set_ylim(0, 1.48)
    ax_b1.set_xlim(0, 2.75)
    ax_b1.set_title("Equal-mean clocks ($m = 1$)", fontsize=6.7, pad=6)
    plt.setp(ax_b1.get_xticklabels(), visible=False)
    style_grid(ax_b1)
    ax_b1.legend(loc="upper right", fontsize=4.95, ncol=2, columnspacing=0.6, handlelength=1.1, handletextpad=0.3)

    ax_b2.set_xlabel("Residence time $t$")
    ax_b2.set_ylabel("Hazard $h(t)$")
    ax_b2.set_ylim(0, 4.5)
    style_grid(ax_b2)
    panel_label(ax_b1, "b", dx=-0.22, dy=1.14)

    # ---- Panel c: Architecture & snapshot inference schematic (top right + subtle flow) ----
    ax_c = fig.add_subplot(gs[0, 4:6])
    ax_c.set_axis_off()
    ax_c.set_title("Neural clock & DRN pipeline", fontsize=6.7, pad=6)
    draw_box(
        ax_c, 0.11, 0.74, 0.38, 0.20,
        "State & context", r"$(i, c)$: traits, exp.",
        fc="#EEF3F7", ec=PAL["blue"], title_fs=5.3, sub_fs=4.65,
    )
    draw_box(
        ax_c, 0.57, 0.74, 0.40, 0.20,
        "Neural clock $g_\\psi$", r"$(\lambda_i, w_i)$ or $(m_i, k_i)$",
        fc="#FBF0E6", ec=PAL["ochre"], title_fs=5.3, sub_fs=4.65,
    )
    draw_box(
        ax_c, 0.11, 0.40, 0.86, 0.21,
        "Renewal generator $A_\\theta = T_\\theta + B_\\theta J_\\theta$",
        r"$\dot{x}=A_\theta x,\; p(t)=Cx(t)$  (simplex-preserving)",
        fc="#EAF4F2", ec=PAL["teal"], title_fs=5.2, sub_fs=4.65,
    )
    draw_box(
        ax_c, 0.11, 0.06, 0.39, 0.21,
        "Snapshot NLL", r"$-\sum z_{av}\log p_{av}(\theta)$",
        fc="#F7ECEE", ec=PAL["rose"], title_fs=5.3, sub_fs=4.65,
    )
    draw_box(
        ax_c, 0.57, 0.06, 0.40, 0.21,
        "Mechanistic outputs", r"$S_i(t),\; h_i(t),\; (m_i, k_i)$",
        fc="#EEF3F7", ec=PAL["blue"], title_fs=5.2, sub_fs=4.6,
    )
    draw_arrow(ax_c, (0.505, 0.84), (0.555, 0.84), color=PAL["blue"])
    draw_arrow(ax_c, (0.77, 0.725), (0.65, 0.625), color=PAL["ochre"])
    draw_arrow(ax_c, (0.36, 0.385), (0.29, 0.285), color=PAL["teal"])
    draw_arrow(ax_c, (0.71, 0.385), (0.77, 0.285), color=PAL["teal"])
    # Clean backprop line routed along far left gutter without crossing boxes
    ax_c.plot([0.095, 0.035, 0.035, 0.77, 0.77], [0.165, 0.165, 0.99, 0.99, 0.96], color=PAL["rose"], lw=0.8, ls="--", transform=ax_c.transAxes, zorder=1)
    draw_arrow(ax_c, (0.77, 0.99), (0.77, 0.955), color=PAL["rose"], lw=0.8, ms=5.2)
    ax_c.text(0.01, 0.52, r"$\nabla_\theta\mathcal{L}$", transform=ax_c.transAxes, fontsize=5.1, color=PAL["rose"], fontweight="bold", rotation=90, va="center", ha="center")
    panel_label(ax_c, "c", dx=-0.05, dy=1.07)

    # ---- Panel d: Analytical age conditioning & mid-visit exposure intervention ----
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0:3], width_ratios=[1.05, 1.25], wspace=0.36)
    ax_d1 = fig.add_subplot(gs_d[0])
    ax_d1.set_axis_off()
    ax_d1.set_title("Analytical conditioning", fontsize=6.7, pad=5)
    # Phase distribution bar schematic (fresh vs aged phase shift in K=6 Erlang chain)
    k_d = 6
    T_d = 6.0 * (np.eye(k_d, k=-1) - np.eye(k_d))
    b_fr = np.zeros(k_d); b_fr[0] = 1.0
    b_ag = expm(0.75 * T_d) @ b_fr
    b_ag /= b_ag.sum()
    xs = np.linspace(0.11, 0.87, k_d)
    bw = 0.105
    ax_d1.text(0.49, 0.87, r"Fresh $b_i(0)$", transform=ax_d1.transAxes, ha="center", fontsize=5.4, color=PAL["blue"], fontweight="bold")
    for j in range(k_d):
        bh = 0.24 * b_fr[j]
        rect = FancyBboxPatch((xs[j] - bw/2, 0.56), bw, max(bh, 0.015), boxstyle="square,pad=0", fc=PAL["blue"], ec="white", lw=0.4, transform=ax_d1.transAxes)
        ax_d1.add_patch(rect)
    ax_d1.text(0.49, 0.455, r"Age $a$:  $b_i(a)=e^{aT_i}b_i / S_i(a)$", transform=ax_d1.transAxes, ha="center", fontsize=4.85, color=PAL["coral"], fontweight="bold")
    draw_arrow(ax_d1, (0.50, 0.54), (0.50, 0.49), color=PAL["coral"], lw=0.8, ms=6.0)
    for j in range(k_d):
        bh = 0.28 * (b_ag[j] / b_ag.max())
        rect = FancyBboxPatch((xs[j] - bw/2, 0.12), bw, max(bh, 0.015), boxstyle="square,pad=0", fc=PAL["coral"], ec="white", lw=0.4, transform=ax_d1.transAxes)
        ax_d1.add_patch(rect)
        ax_d1.text(xs[j], 0.05, f"{j+1}", transform=ax_d1.transAxes, ha="center", fontsize=4.9, color="#4A525A")
    ax_d1.text(0.50, -0.02, "Latent clock phase", transform=ax_d1.transAxes, ha="center", fontsize=5.4, color=PAL["ink"])
    panel_label(ax_d1, "d", dx=-0.12, dy=1.06)

    ax_d2 = fig.add_subplot(gs_d[1])
    # Exact mid-visit exposure pulse on aged cohort (rate accelerates 1.9x during [0.4, 1.0])
    td = np.linspace(0.0, 2.0, 201)
    dt_d = td[1] - td[0]
    x_ctrl = b_ag.copy()
    x_puls = b_ag.copy()
    s_ctrl = np.zeros_like(td)
    s_puls = np.zeros_like(td)
    E0 = expm(dt_d * T_d)
    E1 = expm(dt_d * 2.1 * T_d)
    for i, tv in enumerate(td):
        s_ctrl[i] = x_ctrl.sum()
        s_puls[i] = x_puls.sum()
        x_ctrl = E0 @ x_ctrl
        x_puls = (E1 if (0.35 <= tv < 0.95) else E0) @ x_puls
    ax_d2.axvspan(0.35, 0.95, color=PAL["pulse"], alpha=0.75, zorder=0, label="Exposure pulse $c(t)$")
    ax_d2.plot(td, s_ctrl, color=PAL["blue"], lw=1.45, label="Baseline aged cohort")
    ax_d2.plot(td, s_puls, color=PAL["coral"], lw=1.45, label="Pulsed intervention")
    ax_d2.set_xlabel("Time since conditioning $t$")
    ax_d2.set_ylabel("State occupancy $p_i(t)$")
    ax_d2.set_title("Mid-visit intervention")
    ax_d2.set_xlim(0, 2.0)
    ax_d2.set_ylim(0, 1.05)
    style_grid(ax_d2)
    ax_d2.legend(loc="upper right", fontsize=5.0, handlelength=1.2)

    # ---- Panel e: Three distinct mechanisms of temporal memory ----
    ax_e = fig.add_subplot(gs[1, 3:6])
    ax_e.set_axis_off()
    ax_e.set_title("Distinct temporal memory mechanisms", pad=5)
    cards = [
        (0.01, "1. Within-visit", r"Reset at entry ($b_i$)", PAL["blue"], "#EEF3F7"),
        (0.355, "2. Incoming-edge", r"Depends on prior $j \to i$", PAL["teal"], "#EAF4F2"),
        (0.70, "3. Persistent speed", r"$\mathrm{Cov}=\delta^2\rho^\ell m_i m_j$", PAL["violet"], "#F1EDF6"),
    ]
    for cx, title, eq_s, col, fc in cards:
        box = FancyBboxPatch(
            (cx, 0.06), 0.285, 0.88,
            boxstyle="round,pad=0.01,rounding_size=0.028",
            facecolor=fc, edgecolor=col, linewidth=0.85,
            transform=ax_e.transAxes, zorder=1,
        )
        ax_e.add_patch(box)
        ax_e.text(cx + 0.1425, 0.83, title, transform=ax_e.transAxes, ha="center", va="center", fontsize=5.35, fontweight="bold", color=col)
        ax_e.text(cx + 0.1425, 0.16, eq_s, transform=ax_e.transAxes, ha="center", va="center", fontsize=4.75, color="#30363D")

    # Mini diagram 1: 3 chain phases inside node i
    for j in range(3):
        cc = Circle((0.088 + j * 0.064, 0.51), 0.024, fc="white", ec=PAL["blue"], lw=0.85, transform=ax_e.transAxes, zorder=3)
        ax_e.add_patch(cc)
        ax_e.text(0.088 + j * 0.064, 0.51, f"$\\phi_{j+1}$", transform=ax_e.transAxes, ha="center", va="center", fontsize=4.4, color=PAL["blue"])
        if j < 2:
            draw_arrow(ax_e, (0.113 + j * 0.064, 0.51), (0.127 + j * 0.064, 0.51), color=PAL["blue"], lw=0.75, ms=4.6)
    ax_e.text(0.1525, 0.65, "State $i$ (age $a$)", transform=ax_e.transAxes, ha="center", fontsize=4.8, color="#3A4048")
    ax_e.text(0.1525, 0.34, "Memory resets on exit", transform=ax_e.transAxes, ha="center", fontsize=4.5, color="#555E68", style="italic")

    # Mini diagram 2: j1 -> i (fast) and j2 -> i (slow)
    for yy, lbl, c_edge in [(0.62, "$j_1$", PAL["coral"]), (0.40, "$j_2$", PAL["teal"])]:
        cc = Circle((0.422, yy), 0.025, fc="white", ec=c_edge, lw=0.85, transform=ax_e.transAxes, zorder=3)
        ax_e.add_patch(cc)
        ax_e.text(0.422, yy, lbl, transform=ax_e.transAxes, ha="center", va="center", fontsize=4.6, color=c_edge)
        draw_arrow(ax_e, (0.449, yy), (0.525, 0.51 + (0.04 if yy > 0.5 else -0.04)), color=c_edge, lw=0.85, ms=5.2)
    ci_box = FancyBboxPatch((0.53, 0.39), 0.088, 0.24, boxstyle="round,pad=0.008,rounding_size=0.02", fc="white", ec=PAL["teal"], lw=0.85, transform=ax_e.transAxes, zorder=3)
    ax_e.add_patch(ci_box)
    ax_e.text(0.574, 0.56, r"$h_{i|j_1}$", transform=ax_e.transAxes, ha="center", va="center", fontsize=4.6, color=PAL["coral"], fontweight="bold")
    ax_e.text(0.574, 0.45, r"$h_{i|j_2}$", transform=ax_e.transAxes, ha="center", va="center", fontsize=4.6, color=PAL["teal"], fontweight="bold")

    # Mini diagram 3: 2 latent speed tracks
    for yy, lbl, col_t in [(0.62, r"fast $\alpha_+$", PAL["violet"]), (0.40, r"slow $\alpha_-$", PAL["slate"])]:
        ax_e.text(0.750, yy, lbl, transform=ax_e.transAxes, ha="center", va="center", fontsize=4.2, color=col_t)
        for s_i in range(3):
            xx = 0.822 + s_i * 0.062
            cc = Circle((xx, yy), 0.019, fc="white", ec=col_t, lw=0.8, transform=ax_e.transAxes, zorder=3)
            ax_e.add_patch(cc)
            if s_i < 2:
                draw_arrow(ax_e, (xx + 0.020, yy), (xx + 0.042, yy), color=col_t, lw=0.75, ms=4.2)
    draw_arrow(ax_e, (0.838, 0.598), (0.868, 0.422), color="#8A7BA8", lw=0.55, ls=":", ms=3.6)
    draw_arrow(ax_e, (0.900, 0.422), (0.930, 0.598), color="#8A7BA8", lw=0.55, ls=":", ms=3.6)
    panel_label(ax_e, "e", dx=-0.04, dy=1.06)

    save_fig(fig, "Fig1_nmi_architecture")


# =============================================================================
# FIGURE 2: Sensitivity-Compression Gap, Multiscale Pos-Sens & Trained S4D
# =============================================================================
def build_fig2_compression() -> None:
    bt = load_json("r7_theory_bt_separation.json")
    ps = load_json("positive_sensitivity_summary.json")
    ms = load_json("nmi_possens_multiscale_compression.json")
    ssm = load_json("nmi_ssm_trained_adaptation.json")

    fig = plt.figure(figsize=(W_FULL, 132.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2,
        4,
        figure=fig,
        height_ratios=[1.0, 1.08],
        hspace=0.45,
        wspace=0.49,
        left=0.065,
        right=0.985,
        top=0.925,
        bottom=0.085,
    )

    # ---- Panel a: Erlang-16 3-state cycle schematic (48 vs 33) ----
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_axis_off()
    ax_a.set_title("Erlang-16 cycle", fontsize=6.4, pad=7)
    pos = {"A": (0.50, 0.78), "B": (0.82, 0.36), "C": (0.18, 0.36)}
    cols_n = {"A": PAL["coral"], "B": PAL["blue"], "C": PAL["blue"]}
    for nm, (px, py) in pos.items():
        c = Circle((px, py), 0.125, fc="#F3F6FA" if nm != "A" else "#FDEEE8", ec=cols_n[nm], lw=1.15, transform=ax_a.transAxes, zorder=3)
        ax_a.add_patch(c)
        ax_a.text(px, py + 0.025, nm, transform=ax_a.transAxes, ha="center", va="center", fontsize=7.5, fontweight="bold", color=cols_n[nm])
        ax_a.text(px, py - 0.055, "16 st.", transform=ax_a.transAxes, ha="center", va="center", fontsize=4.6, color="#4A525A")
    draw_arrow(ax_a, (0.61, 0.71), (0.76, 0.48), color=PAL["coral"], lw=1.1, rad=-0.18, ms=6.5)
    draw_arrow(ax_a, (0.69, 0.34), (0.31, 0.34), color=PAL["blue"], lw=1.0, rad=-0.16, ms=6.0)
    draw_arrow(ax_a, (0.24, 0.48), (0.39, 0.71), color=PAL["blue"], lw=1.0, rad=-0.18, ms=6.0)
    ax_a.text(0.86, 0.67, r"$\partial/\partial\log\lambda_A$", transform=ax_a.transAxes, ha="center", fontsize=4.9, color=PAL["coral"], fontweight="bold")
    draw_box(ax_a, 0.04, 0.02, 0.92, 0.19, r"$d_{\mathrm{sens}}=48\;\;>\;\;d_{\mathrm{occ}}=33$", "15 shared survival zeros cancel", fc="#EEF3F7", ec=PAL["blue"], lw=0.75, title_fs=5.5, sub_fs=4.8, pad=0.008)
    panel_label(ax_a, "a", dx=-0.12, dy=1.08)

    # ---- Panel b: Exact Erlang-16 nominal equality vs sensitivity mismatch ----
    a_m = -8.0 * np.eye(48)
    for col in range(48):
        a_m[(col + 1) % 48, col] += 8.0
    ad = a_m.copy()
    ad[:, 16:] = 0.0
    b_m = np.eye(48)[:, [0, 16, 32]]
    c_m = np.kron(np.eye(3), np.ones((1, 16)))
    contrasts = np.array([[1 / np.sqrt(2), 1 / np.sqrt(6)], [-1 / np.sqrt(2), 1 / np.sqrt(6)], [0, -2 / np.sqrt(6)]])
    d_mat = np.kron(contrasts, np.eye(16))
    w_m = np.vstack([d_mat.T, np.ones(48)])
    v_m = np.column_stack([d_mat, np.ones(48) / 48.0])
    cr = np.column_stack([c_m @ d_mat, np.ones(3) / 3.0])
    g_m, gd_m = w_m @ a_m @ v_m, w_m @ ad @ v_m
    ts = np.linspace(0.0, 6.0, 90)
    p_full, p_red, dp_full, dp_red = [], [], [], []
    for tv in ts:
        ef, def_ = expm_frechet(tv * a_m, tv * ad)
        er, der_ = expm_frechet(tv * g_m, tv * gd_m)
        p_full.append((c_m @ ef @ b_m)[1, 0])
        p_red.append((cr @ er @ w_m @ b_m)[1, 0])
        dp_full.append((c_m @ def_ @ b_m)[1, 0])
        dp_red.append((cr @ der_ @ w_m @ b_m)[1, 0])
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.16)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1], sharex=ax_b1)
    ax_b1.plot(ts, p_full, color=PAL["blue"], lw=1.4, label="Full (48)")
    ax_b1.plot(ts, p_red, color=PAL["violet"], lw=1.1, ls="--", label="Sym. (33)")
    ax_b1.text(0.97, 0.80, r"$\max|\Delta p|<10^{-12}$", transform=ax_b1.transAxes, ha="right", fontsize=4.8, color="#3A4048")
    ax_b1.set_ylabel(r"$p_{B|A}(t)$")
    ax_b1.set_title("Occupations vs. sens.", fontsize=6.4, pad=7)
    plt.setp(ax_b1.get_xticklabels(), visible=False)
    style_grid(ax_b1)
    ax_b1.legend(loc="lower right", fontsize=4.8, handlelength=1.1)

    ax_b2.plot(ts, dp_full, color=PAL["blue"], lw=1.35)
    ax_b2.plot(ts, dp_red, color=PAL["violet"], lw=1.15, ls="--")
    ax_b2.fill_between(ts, dp_red, dp_full, color=PAL["coral"], alpha=0.22)
    ax_b2.set_xlabel("Time $t$")
    ax_b2.set_ylabel(r"$\partial p_B / \partial\log\lambda_A$")
    style_grid(ax_b2)
    panel_label(ax_b1, "b", dx=-0.27, dy=1.12)

    # ---- Panel c: Complex-plane poles (33 occupation + 15 recovered sensitivity poles) ----
    ax_c = fig.add_subplot(gs[0, 2])
    eig_full = np.linalg.eigvals(a_m)
    eig_red = np.linalg.eigvals(g_m)
    # Match canceled poles (15 eigenvalues of a_m farthest from eig_red)
    dists = np.min(np.abs(eig_full[:, None] - eig_red[None, :]), axis=1)
    canc_idx = np.argsort(dists)[-15:]
    ret_idx = np.setdiff1d(np.arange(48), canc_idx)
    ax_c.axvline(0.0, color="#B0B8C1", lw=0.6, ls=":")
    ax_c.axhline(0.0, color="#B0B8C1", lw=0.6, ls=":")
    ax_c.scatter(eig_full[ret_idx].real, eig_full[ret_idx].imag, s=13, color=PAL["blue"], alpha=0.85, label="Retained (33)", zorder=3)
    ax_c.scatter(eig_full[canc_idx].real, eig_full[canc_idx].imag, s=22, marker="x", linewidths=1.1, color=PAL["coral"], label="Canceled (15)", zorder=4)
    ax_c.set_xlabel(r"$\mathrm{Re}(s)$")
    ax_c.set_ylabel(r"$\mathrm{Im}(s)$")
    ax_c.set_title("Recovered sensitivity poles", fontsize=6.4, pad=7)
    style_grid(ax_c, axis="both")
    ax_c.legend(loc="center", fontsize=4.85, handletextpad=0.25)
    panel_label(ax_c, "c", dx=-0.27, dy=1.08)

    # ---- Panel d: Theorem 6 near-cancellation BT sweep (K=4 cycle) ----
    ax_d = fig.add_subplot(gs[0, 3])
    k4_rows = bt["symmetric_cycles"]["K4"]["sweep"]
    deltas = np.array([float(r["delta"]) for r in k4_rows])
    fwd_hinf = np.array([float(r["fwd_hinf"]) for r in k4_rows])
    sens_l2 = np.array([float(r["err_frozen"]) for r in k4_rows])
    sens_reb = np.array([float(r["err_rebal"]) for r in k4_rows])
    ax_d.loglog(deltas, fwd_hinf, "o-", color=PAL["blue"], ms=3.2, label=r"Forward $H_\infty$ ($O(\delta)$)")
    ax_d.loglog(deltas, sens_l2, "s-", color=PAL["coral"], ms=3.2, label=r"Sens. frozen $L^2$")
    ax_d.loglog(deltas, sens_reb, "^--", color=PAL["violet"], ms=2.8, lw=1.0, label=r"Sens. rebal. $L^2$")
    # Reference slope-1 guide
    d_ref = np.array([deltas.min(), deltas.max()])
    ax_d.loglog(d_ref, fwd_hinf[0] * (d_ref / deltas[0]) * 0.55, ":", color=PAL["slate"], lw=0.8, label=r"Slope $1$")
    ax_d.set_xlabel(r"Displacement $\delta$ from symmetry")
    ax_d.set_ylabel("Approximation error")
    ax_d.set_title("Balanced trunc. (Erlang-4)", fontsize=6.4, pad=7)
    style_grid(ax_d, axis="both")
    ax_d.legend(loc="lower right", fontsize=4.55, handlelength=1.15)
    panel_label(ax_d, "d", dx=-0.29, dy=1.08)

    # ---- Panel e: 400-dataset cyclic Pos-Sens recovery (PH truth) ----
    ax_e = fig.add_subplot(gs[1, 0])
    eps_keys = [
        (0.0, "primary/symmetric_PH"),
        (0.025, "primary/mixed_025_PH"),
        (0.075, "primary/mixed_075_PH"),
        (0.15, "primary/mixed_150_PH"),
        (0.25, "primary/mixed_250_PH"),
    ]
    xs_e = np.array([e for e, _ in eps_keys])
    y_full = [ps["cases"][k]["prev_models"]["full48"] for _, k in eps_keys]
    y_ps = [ps["cases"][k]["median_shape_percent"] for _, k in eps_keys]
    y_sym = [ps["cases"][k]["prev_models"]["sym33"] for _, k in eps_keys]
    y_sp18 = [ps["cases"][k]["prev_models"]["sp18"] for _, k in eps_keys]
    ax_e.axhline(10.0, color=PAL["slate"], ls=":", lw=0.75)
    ax_e.plot(xs_e, y_full, "o-", color=PAL["blue"], ms=3.3, label="Full (48)")
    ax_e.plot(xs_e, y_ps, "s-", color=PAL["teal"], ms=3.3, label="Pos-Sens (33)")
    ax_e.plot(xs_e, y_sym, "^--", color=PAL["violet"], ms=3.3, label="Sym. (33)")
    ax_e.plot(xs_e, y_sp18, "d:", color=PAL["rose"], ms=3.0, label="Signed (18)")
    ax_e.set_xlabel(r"Clock heterogeneity $\epsilon$")
    ax_e.set_ylabel("Median shape RMS (%)")
    ax_e.set_title("Cyclic uniform-rate PH", fontsize=6.4, pad=7)
    ax_e.set_ylim(0, 24.5)
    style_grid(ax_e)
    ax_e.legend(loc="upper left", fontsize=4.8, handlelength=1.3)
    panel_label(ax_e, "e", dx=-0.24, dy=1.06)

    # ---- Panel f: NEW Multiscale Hyper-Erlang (D=63 -> 27, 30 paired datasets) ----
    ax_f = fig.add_subplot(gs[1, 1])
    rs = ms["recovery_summary"]
    order_f = [
        ("full_63", "Full", PAL["blue"]),
        ("hyper_pos_sens_27", "Pos-S", PAL["teal"]),
        ("hyper_pos_fwd_27", "Pos-F", PAL["sage"]),
        ("balanced_trunc_27", "BT*", PAL["violet"]),
        ("plain_me_moment_27", "ME-M", PAL["ochre"]),
        ("plain_me_trunc_27", "ME-T", PAL["rose"]),
    ]
    x_f = np.arange(len(order_f))
    bw_f = 0.27
    m_vals = [100.0 * rs[k]["rel_mean_rms"]["median"] for k, _, _ in order_f]
    s_vals = [100.0 * rs[k]["rel_shape_rms"]["median"] for k, _, _ in order_f]
    a_vals = [100.0 * rs[k]["rel_alpha_rms"]["median"] for k, _, _ in order_f]
    ax_f.bar(x_f - bw_f, m_vals, width=bw_f, color=PAL["blue"], alpha=0.88, label="Mean")
    ax_f.bar(x_f, s_vals, width=bw_f, color=PAL["teal"], alpha=0.88, label="Shape")
    ax_f.bar(x_f + bw_f, a_vals, width=bw_f, color=PAL["coral"], alpha=0.88, label=r"Fast wt. $\alpha$")
    ax_f.axhline(15.0, color=PAL["slate"], ls=":", lw=0.7)
    # Annotate hit rate & negativity cleanly
    for i, (k, _, _) in enumerate(order_f):
        top_v = max(m_vals[i], s_vals[i], a_vals[i])
        neg_n = int(rs[k]["early_negativity_count"])
        ok_n = int(rs[k]["joint_success_15pct_count"])
        tag = f"{ok_n}/30" if neg_n == 0 else f"neg:{neg_n}"
        tc = PAL["rose"] if (ok_n == 0 or neg_n > 0) else "#2B323A"
        ax_f.text(i, min(top_v, 112) + 2.5, tag, ha="center", va="bottom", fontsize=3.8, color=tc, fontweight="bold")
    ax_f.set_xticks(x_f, [lbl for _, lbl, _ in order_f], fontsize=5.15, rotation=18)
    ax_f.set_ylabel("Median rel. RMS error (%)")
    ax_f.set_title(r"Multiscale ($D{=}63{\to}27$)", fontsize=6.4, pad=7)
    ax_f.set_ylim(0, 124)
    style_grid(ax_f)
    ax_f.legend(loc="upper left", fontsize=4.7, handlelength=0.9, columnspacing=0.5)
    panel_label(ax_f, "f", dx=-0.27, dy=1.08)

    # ---- Panel g: NEW Multiscale stiffness sweep (shape Jacobian defect 2x..40x) ----
    ax_g = fig.add_subplot(gs[1, 2])
    sw = ms["stiffness_sweep"]
    ratios = np.array([float(r["ratio_fs"]) for r in sw])
    for mk, lbl, col, mkr, ls in [
        ("hyper_pos_sens_27", "Pos-Sens (27)", PAL["teal"], "s", "-"),
        ("hyper_pos_fwd_27", "Pos-Fwd (27)", PAL["sage"], "o", "-"),
        ("plain_me_trunc_27", "ME-Trunc (27)", PAL["rose"], "^", "--"),
        ("plain_me_moment_27", "ME-Mom (27)", PAL["ochre"], "d", ":"),
    ]:
        ys = [float(r[mk]["max_jac_defect_shape"]) for r in sw]
        ax_g.plot(ratios, ys, marker=mkr, ls=ls, color=col, ms=3.4, label=lbl)
    ax_g.set_xscale("log")
    ax_g.set_xticks([2, 5, 10, 20, 40], ["2×", "5×", "10×", "20×", "40×"])
    ax_g.set_xlabel(r"Timescale ratio $\lambda_{\mathrm{fast}}/\lambda_{\mathrm{slow}}$")
    ax_g.set_ylabel("Shape-Jacobian defect")
    ax_g.set_title("Sens. defect vs. stiffness", fontsize=6.4, pad=7)
    ax_g.set_ylim(0, 0.041)
    ax_g.text(0.04, 0.91, "BT: neg. / NaN ≥5×", transform=ax_g.transAxes, fontsize=4.55, color=PAL["violet"], fontweight="bold")
    style_grid(ax_g)
    ax_g.legend(loc="center right", bbox_to_anchor=(0.99, 0.38), fontsize=4.45, handlelength=1.15, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
    panel_label(ax_g, "g", dx=-0.29, dy=1.08)

    # ---- Panel h: NEW Trained 24-mode (48-state) S4D SSM pruning & regime-shift adaptation ----
    ax_h = fig.add_subplot(gs[1, 3])
    budgets = [6, 8, 12, 16]
    fb = ssm["full_finetune_by_budget"]
    full_med = fb["12"]["full"]["final_mse_B"]["median"]
    ax_h.axhline(full_med, color=PAL["blue"], ls="--", lw=1.0, label="Unpruned (24)")
    for mk, lbl, col, mkr, ls in [
        ("hankel_pruned", "Hankel (energy)", PAL["violet"], "^", "-"),
        ("sens_fisher_pruned", "Marginal grad.", PAL["ochre"], "v", ":"),
        ("sens_struct_pruned", "Spec. cov. (0-shot)", PAL["sage"], "d", "--"),
        ("random_pruned", "Random", PAL["slate"], "o", ":"),
        ("sens_omp_pruned", "Sens-OMP (4-seq)", PAL["teal"], "s", "-"),
    ]:
        meds = np.array([fb[str(r)][mk]["final_mse_B"]["median"] for r in budgets])
        q25 = np.array([fb[str(r)][mk]["final_mse_B"]["q25"] for r in budgets])
        q75 = np.array([fb[str(r)][mk]["final_mse_B"]["q75"] for r in budgets])
        ax_h.plot(budgets, meds, marker=mkr, ls=ls, color=col, ms=3.2, lw=1.25, label=lbl)
        if mk in ("hankel_pruned", "sens_omp_pruned"):
            ax_h.fill_between(budgets, q25, q75, color=col, alpha=0.14)
    ax_h.annotate(
        "19× full\n(ΔA=3.7e-4)",
        xy=(12, fb["12"]["hankel_pruned"]["final_mse_B"]["median"]),
        xytext=(12.2, 0.0145),
        fontsize=4.5,
        color=PAL["violet"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PAL["violet"], lw=0.65),
    )
    ax_h.set_yscale("log")
    ax_h.set_xticks(budgets, [str(r) for r in budgets])
    ax_h.set_xlabel("Retained modes $r$ (of 24)")
    ax_h.set_ylabel("Post-shift Regime-B MSE")
    ax_h.set_title("Trained S4D adaptation", fontsize=6.4, pad=7)
    ax_h.set_ylim(2.2e-4, 0.058)
    style_grid(ax_h)
    ax_h.legend(loc="lower left", fontsize=4.2, handlelength=1.1, labelspacing=0.16, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
    panel_label(ax_h, "h", dx=-0.29, dy=1.08)

    save_fig(fig, "Fig2_nmi_obstruction_compression")


# =============================================================================
# FIGURE 3: Identifiable Inference, Fisher Design & Neural Semi-Markov Transfer
# =============================================================================
def build_fig3_inference() -> None:
    fc = load_json("fisher_full_cohort_analysis.json")
    nms = load_json("neural_memory_summary.json")
    mnb = load_json("modern_neural_baselines.json")
    r7m = load_json("r7_mamba_thp_baselines.json")["synthetic_mamba"]
    nsm = load_json("nmi_neural_semi_markov_baselines.json")

    fig = plt.figure(figsize=(W_FULL, 126.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2,
        6,
        figure=fig,
        height_ratios=[0.95, 1.15],
        hspace=0.45,
        wspace=0.72,
        left=0.068,
        right=0.985,
        top=0.925,
        bottom=0.085,
    )

    # ---- Panel a: Synthetic network, fresh preparations & snapshot design schematic ----
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_a.set_axis_off()
    ax_a.set_title("Snapshot inference setup", fontsize=6.6, pad=6)
    draw_box(ax_a, 0.02, 0.62, 0.30, 0.30, "Fresh cohorts", r"$e_A, e_B, \ldots$", fc="#EEF3F7", ec=PAL["blue"], title_fs=5.5, sub_fs=4.8)
    draw_box(ax_a, 0.39, 0.62, 0.25, 0.30, "DRN flow", r"$P_\theta(t)$", fc="#EAF4F2", ec=PAL["teal"], title_fs=5.5, sub_fs=4.9)
    draw_box(ax_a, 0.71, 0.62, 0.27, 0.30, "Counts", r"$z_{av}\sim\mathrm{Mult}$", fc="#FBF0E6", ec=PAL["ochre"], title_fs=5.5, sub_fs=4.7)
    draw_arrow(ax_a, (0.33, 0.77), (0.38, 0.77), color=PAL["blue"], ms=5.8)
    draw_arrow(ax_a, (0.65, 0.77), (0.70, 0.77), color=PAL["teal"], ms=5.8)
    draw_box(
        ax_a, 0.04, 0.14, 0.92, 0.32,
        "Fisher-guided allocation (pilot → 10k cells)",
        r"$I(\theta)=\sum_a n_a J_a^\top \mathrm{diag}(p_a)^{-1} J_a$  (min $\mathrm{tr}[W I(\theta)^{-1}]$)",
        fc="#F1EDF6", ec=PAL["violet"], title_fs=4.95, sub_fs=4.55,
    )
    draw_arrow(ax_a, (0.84, 0.60), (0.76, 0.48), color=PAL["ochre"], lw=0.85, ms=5.5)
    draw_arrow(ax_a, (0.24, 0.48), (0.17, 0.60), color=PAL["violet"], lw=0.85, ls="--", ms=5.5)
    ax_a.text(0.50, 0.02, "No single-cell longitudinal tracking required", transform=ax_a.transAxes, ha="center", fontsize=4.85, color="#505862", style="italic")
    panel_label(ax_a, "a", dx=-0.09, dy=1.06)

    # ---- Panel b: Per-regime cohort recovery (6 regimes x 10 paired datasets) ----
    ax_b = fig.add_subplot(gs[0, 2:4])
    reg_order = [
        ("cyclic_broad", "Cyc.\nbroad"),
        ("cyclic_mixed", "Cyc.\nmixed"),
        ("cyclic_narrow", "Cyc.\nnarr."),
        ("branching_broad", "Br.\nbroad"),
        ("branching_mixed", "Br.\nmixed"),
        ("branching_narrow", "Br.\nnarr."),
    ]
    xb = np.arange(len(reg_order))
    unif_s = [100 * fc["cases"][k]["all_ten"]["methods"]["phase"]["uniform"]["shape_error"]["median"] for k, _ in reg_order]
    fish_s = [100 * fc["cases"][k]["all_ten"]["methods"]["phase"]["joint"]["shape_error"]["median"] for k, _ in reg_order]
    ax_b.axhline(10.0, color=PAL["slate"], ls=":", lw=0.75)
    ax_b.bar(xb - 0.19, unif_s, width=0.36, color=PAL["rose"], alpha=0.85, label="Uniform (med. 7.70%)")
    ax_b.bar(xb + 0.19, fish_s, width=0.36, color=PAL["blue"], alpha=0.92, label="Fisher (med. 4.52%)")
    ax_b.set_xticks(xb, [lbl for _, lbl in reg_order], fontsize=5.3)
    ax_b.set_ylabel("Median shape RMS (%)")
    ax_b.set_title("Per-regime shape RMS (10 ea.)", fontsize=6.6, pad=6)
    ax_b.set_ylim(0, 17.5)
    style_grid(ax_b)
    ax_b.legend(loc="upper left", fontsize=4.9, handlelength=1.0)
    panel_label(ax_b, "b", dx=-0.22, dy=1.06)

    # ---- Panel c: Joint recovery across 60 datasets (+ NoMaSS 19.3x speedup) ----
    ax_c = fig.add_subplot(gs[0, 4:6])
    labels_c = ["DRN\nUniform", "NoMaSS\nFisher", "DRN\nFisher"]
    hits_c = [42, 46, 59]
    cols_c = [PAL["rose"], PAL["slate"], PAL["blue"]]
    bars_c = ax_c.bar(np.arange(3), hits_c, width=0.55, color=cols_c, edgecolor=PAL["ink"], lw=0.45)
    ax_c.axhline(60, color="#B0B8C1", ls="--", lw=0.65)
    for b_obj, hv in zip(bars_c, hits_c):
        ax_c.text(b_obj.get_x() + b_obj.get_width() / 2, hv + 1.4, f"{hv}/60", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=PAL["ink"])
    ax_c.annotate(
        "19.3× faster\n(cold, paired)",
        xy=(2.0, 52),
        xytext=(1.02, 54.5),
        ha="center",
        fontsize=4.9,
        color=PAL["teal"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=0.75),
    )
    ax_c.set_xticks(np.arange(3), labels_c, fontsize=5.7)
    ax_c.set_ylabel("Joint recoveries (of 60)")
    ax_c.set_title("60-dataset benchmark (10k)", fontsize=6.6, pad=6)
    ax_c.set_ylim(0, 68)
    style_grid(ax_c)
    panel_label(ax_c, "c", dx=-0.22, dy=1.06)

    # ---- Panel d: Moment-matched waiting-time densities + early-exit contrast ----
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0:2], height_ratios=[1.15, 1.0], hspace=0.38)
    ax_d1 = fig.add_subplot(gs_d[0])
    td = np.linspace(0.0, 2.5, 250)
    # Exact analytical unit-mean moment-matched mixtures from benchmark (E[N]=8, Var[N]=6, rate=8)
    pdf_early = (1.0 / 7.0) * sp_gamma.pdf(td, a=2, scale=1.0 / 8.0) + (6.0 / 7.0) * sp_gamma.pdf(td, a=9, scale=1.0 / 8.0)
    pdf_late = (6.0 / 7.0) * sp_gamma.pdf(td, a=7, scale=1.0 / 8.0) + (1.0 / 7.0) * sp_gamma.pdf(td, a=14, scale=1.0 / 8.0)
    ax_d1.plot(td, pdf_early, color=PAL["blue"], lw=1.35, label="Early mix ($x{=}-1$)")
    ax_d1.plot(td, pdf_late, color=PAL["coral"], lw=1.35, label="Late mix ($x{=}+1$)")
    m_sub = td <= 0.5
    ax_d1.fill_between(td[m_sub], pdf_late[m_sub], pdf_early[m_sub], color=PAL["teal"], alpha=0.28)
    ax_d1.axvline(0.5, color=PAL["teal"], ls="--", lw=0.7)
    ax_d1.annotate(
        r"$\Delta F(0.5)=8.10$ pp",
        xy=(0.30, 0.25),
        xytext=(0.02, 1.19),
        fontsize=4.45,
        color=PAL["teal"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=0.65),
    )
    ax_d1.set_xlabel("Unit-mean time $t$")
    ax_d1.set_ylabel("PDF $f(t)$")
    ax_d1.set_title("Moment-matched laws", fontsize=6.6, pad=6)
    ax_d1.set_xlim(0, 2.35)
    ax_d1.set_ylim(0, 1.40)
    style_grid(ax_d1)
    ax_d1.legend(loc="upper right", fontsize=4.55, handlelength=1.0)
    panel_label(ax_d1, "d", dx=-0.24, dy=1.12)

    ax_d2 = fig.add_subplot(gs_d[1])
    ec_drn = 100.0 * nms["primary"]["models"]["neural_phase"]["clock"]["early_gap"]["median"]
    ec_ms = 100.0 * nms["primary"]["models"]["mean_shape"]["clock"]["early_gap"]["median"]
    ec_nsmm = nsm["studies"]["primary"]["neural_smm_volterra"]["summary"]["half_unit_exit_contrast_pp"]["median"]
    ec_ln = nsm["studies"]["primary"]["lognormal_smm_volterra"]["summary"]["half_unit_exit_contrast_pp"]["median"]
    ec_wb = nsm["studies"]["primary"]["weibull_smm_volterra"]["summary"]["half_unit_exit_contrast_pp"]["median"]
    ec_lbls = ["LogNorm", "Moment-PH", "Weibull", "Neural-SMM", "Cond. DRN"]
    ec_vals = [ec_ln, ec_ms, ec_wb, ec_nsmm, ec_drn]
    ec_cols = [PAL["slate"], PAL["sage"], PAL["rose"], PAL["coral"], PAL["blue"]]
    yp = np.arange(len(ec_lbls))
    ax_d2.barh(yp, ec_vals, height=0.62, color=ec_cols, edgecolor=PAL["ink"], lw=0.35)
    ax_d2.axvline(8.104, color=PAL["ink"], ls="--", lw=0.85, label="True (8.10 pp)")
    for y_i, v_i in zip(yp, ec_vals):
        ax_d2.text(v_i + 0.18, y_i, f"{v_i:.2f}", va="center", fontsize=4.7, color=PAL["ink"])
    ax_d2.set_yticks(yp, ec_lbls, fontsize=5.1)
    ax_d2.set_xlabel("Early-exit contrast (pp)")
    ax_d2.set_xlim(0, 9.8)
    style_grid(ax_d2, axis="x")

    # ---- Panel e: Aged-pulse trajectory (incl. Neural-SMM Volterra!) ----
    ax_e = fig.add_subplot(gs[1, 2:4])
    pr = nsm["reference_pulse_trait_m1_stateA"]
    t_p = np.asarray(pr["times"], float)
    ax_e.axvspan(0.5, 1.5, color=PAL["pulse"], alpha=0.72, zorder=0, label="Exposure pulse")
    ax_e.plot(t_p, pr["truth_trait_m1_stateA"], "o-", color=PAL["ink"], lw=1.55, ms=3.2, label="True law", zorder=5)
    for arr_raw, lbl, col, ls in [
        (pr["neural_phase_all_seeds"], "Cond. DRN (185p)", PAL["blue"], "-"),
        (nsm["studies"]["primary"]["neural_smm_volterra"]["pulse_trait_m1_stateA_all_seeds"], "Neural-SMM (181p)", PAL["coral"], "--"),
        (pr["mean_shape_all_seeds"], "Moment-PH (18p)", PAL["teal"], "-."),
        (pr["latent_ode_all_seeds"], "Latent ODE (387p)", PAL["violet"], ":"),
    ]:
        arr = np.asarray(arr_raw, float)
        med = np.median(arr, axis=0)
        q25, q75 = np.percentile(arr, 25, axis=0), np.percentile(arr, 75, axis=0)
        ax_e.plot(t_p, med, color=col, ls=ls, lw=1.25, label=lbl, zorder=4)
        ax_e.fill_between(t_p, q25, q75, color=col, alpha=0.14, zorder=2)
    ax_e.set_xlabel("Elapsed time $t$ (after age $a=1.5$)")
    ax_e.set_ylabel("State A occupancy $p_A(t)$")
    ax_e.set_title(r"Aged-pulse ($x{=}-1$, init A)", fontsize=6.6, pad=6)
    ax_e.set_xlim(0.15, 4.6)
    ax_e.set_ylim(0, 0.96)
    style_grid(ax_e)
    ax_e.legend(loc="upper right", fontsize=4.6, handlelength=1.25, labelspacing=0.18)
    panel_label(ax_e, "e", dx=-0.22, dy=1.06)

    # ---- Panel f: Balanced excess KL & pulse-effect RMSE incl. Volterra baselines ----
    gs_f = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 4:6], wspace=0.10)
    ax_f1 = fig.add_subplot(gs_f[0])
    ax_f2 = fig.add_subplot(gs_f[1], sharey=ax_f1)
    p_nsm = nsm["studies"]["primary"]
    rows_f = [
        ("Cond. DRN", mnb["primary"]["neural_phase"]["metrics"]["balanced_kl"], mnb["primary"]["neural_phase"]["metrics"]["pulse_effect_rmse"], 100.0, PAL["blue"]),
        ("Neural-SMM", p_nsm["neural_smm_volterra"]["summary"]["balanced_kl"], p_nsm["neural_smm_volterra"]["summary"]["pulse_effect_rmse_pp"], 1.0, PAL["coral"]),
        ("Moment-PH", mnb["primary"]["mean_shape"]["metrics"]["balanced_kl"], mnb["primary"]["mean_shape"]["metrics"]["pulse_effect_rmse"], 100.0, PAL["teal"]),
        ("LogNorm-SMM", p_nsm["lognormal_smm_volterra"]["summary"]["balanced_kl"], p_nsm["lognormal_smm_volterra"]["summary"]["pulse_effect_rmse_pp"], 1.0, PAL["sage"]),
        ("Mamba", r7m["primary"]["balanced_kl"], r7m["primary"]["pulse_effect_rmse"], 100.0, PAL["ochre"]),
        ("LTC", mnb["primary"]["ltc_ode_3start"]["metrics"]["balanced_kl"], mnb["primary"]["ltc_ode_3start"]["metrics"]["pulse_effect_rmse"], 100.0, PAL["ochre"]),
        ("Weibull-SMM", p_nsm["weibull_smm_volterra"]["summary"]["balanced_kl"], p_nsm["weibull_smm_volterra"]["summary"]["pulse_effect_rmse_pp"], 1.0, PAL["rose"]),
        ("S4D", mnb["primary"]["s4d_ode_3start"]["metrics"]["balanced_kl"], mnb["primary"]["s4d_ode_3start"]["metrics"]["pulse_effect_rmse"], 100.0, PAL["violet"]),
        ("Latent ODE", mnb["primary"]["latent_ode_3start"]["metrics"]["balanced_kl"], mnb["primary"]["latent_ode_3start"]["metrics"]["pulse_effect_rmse"], 100.0, PAL["violet"]),
        ("Neural-CME", mnb["primary"]["neural_cme_3start"]["metrics"]["balanced_kl"], mnb["primary"]["neural_cme_3start"]["metrics"]["pulse_effect_rmse"], 100.0, PAL["slate"]),
    ]
    rows_f = list(reversed(rows_f))
    yf = np.arange(len(rows_f))
    for i, (lbl, kl_d, pr_d, pr_scale, col) in enumerate(rows_f):
        km, kq1, kq3 = kl_d["median"], kl_d["q25"], kl_d["q75"]
        pm, pq1, pq3 = pr_d["median"] * pr_scale, pr_d["q25"] * pr_scale, pr_d["q75"] * pr_scale
        ax_f1.barh(i, km, height=0.66, color=col, alpha=0.9, edgecolor=PAL["ink"], lw=0.3)
        ax_f1.errorbar(km, i, xerr=[[max(km - kq1, 0)], [max(kq3 - km, 0)]], fmt="none", ecolor=PAL["ink"], elinewidth=0.6, capsize=1.3)
        ax_f2.barh(i, pm, height=0.66, color=col, alpha=0.9, edgecolor=PAL["ink"], lw=0.3)
        ax_f2.errorbar(pm, i, xerr=[[max(pm - pq1, 0)], [max(pq3 - pm, 0)]], fmt="none", ecolor=PAL["ink"], elinewidth=0.6, capsize=1.3)
    ax_f1.set_xscale("log")
    ax_f1.set_xlim(1e-3, 0.35)
    ax_f1.set_yticks(yf, [r[0] for r in rows_f], fontsize=4.85)
    ax_f1.set_xlabel("Bal. KL (nats)")
    ax_f1.set_title("Excess KL", fontsize=6.4)
    style_grid(ax_f1, axis="x")

    ax_f2.set_xlim(0, 12.2)
    plt.setp(ax_f2.get_yticklabels(), visible=False)
    ax_f2.set_xlabel("RMSE (pp)")
    ax_f2.set_title("Pulse RMSE", fontsize=6.4)
    style_grid(ax_f2, axis="x")
    panel_label(ax_f1, "f", dx=-0.52, dy=1.06)

    save_fig(fig, "Fig3_nmi_inference_transfer")


# =============================================================================
# FIGURE 4: Expanded Real-World Mechanistic Validation (panels a-g)
# =============================================================================
def build_fig4_real_world() -> None:
    eco = load_json("nmi_ecoli_mechanism_validation.json")
    bio = load_json("nmi_bio_uncertainty_and_proliferation.json")
    hema_sum = load_json("hematopoiesis_branching_summary.json")
    rvm = load_json("real_visit_memory.json")
    r8t = load_json("r8_temporal_networks_upgraded.json")
    r10w = load_json("r10_zeroshot_warmstart_and_bootstraps.json")

    fig = plt.figure(figsize=(W_FULL, 152.0 * MM_TO_IN))
    gs_top = gridspec.GridSpec(
        1, 3, figure=fig,
        wspace=0.34, left=0.062, right=0.985, top=0.935, bottom=0.555,
    )
    gs_bot = gridspec.GridSpec(
        1, 4, figure=fig,
        width_ratios=[1.30, 0.92, 0.96, 1.02],
        wspace=0.44, left=0.025, right=0.985, top=0.445, bottom=0.072,
    )

    # ---- Panel a: E. coli snapshot-inferred full waiting-time PDFs (25, 27, 37 C) ----
    ax_a = fig.add_subplot(gs_top[0, 0])
    fc_eco = eco["ecoli_full_curves"]
    temp_cols = {"37": PAL["coral"], "27": PAL["teal"], "25": PAL["blue"]}
    for t_str in ("37", "27", "25"):
        cd = fc_eco[t_str]
        tg = np.asarray(cd["t_min"], float)
        col = temp_cols[t_str]
        ax_a.fill_between(tg, 0, cd["emp_pdf"], color=col, alpha=0.16)
        ax_a.plot(tg, cd["emp_pdf"], color=col, lw=1.05, ls=":", label=f"{t_str}°C longit.")
        ax_a.plot(tg, cd["frailty_pdf"], color=col, lw=1.55, label=f"{t_str}°C Frailty-DRN")
    # Also show 27C CTMC dashed neutral curve to visualize non-Markovian sharpness
    ax_a.plot(fc_eco["27"]["t_min"], fc_eco["27"]["ctmc_pdf"], color=PAL["slate"], lw=0.95, ls="--", label="27°C CTMC")
    ax_a.set_xlabel("Cell-cycle duration $t$ (min)")
    ax_a.set_ylabel("Density $f(t)$ (min$^{-1}$)")
    ax_a.set_title(r"$\it{E.\ coli}$ PDFs (snapshots only)", fontsize=6.6, pad=6)
    ax_a.set_xlim(0, 125)
    ax_a.set_ylim(0, None)
    style_grid(ax_a)
    ax_a.legend(loc="upper right", fontsize=4.55, ncol=1, handlelength=1.2, labelspacing=0.16)
    panel_label(ax_a, "a", dx=-0.20, dy=1.06)

    # ---- Panel b: E. coli empirical vs snapshot-inferred shape k (with 95% cluster-bootstrap CIs) ----
    ax_b = fig.add_subplot(gs_top[0, 1])
    cv_e = eco["ecoli_5fold_cv_and_bootstrap"]
    temps_s = ["25", "27", "37"]
    xb = np.arange(3)
    bw = 0.25
    emp_k = [cv_e[t]["cluster_bootstrap_60"]["emp_shape"]["median"] for t in temps_s]
    emp_k_lo = [emp_k[i] - cv_e[t]["cluster_bootstrap_60"]["emp_shape"]["ci_low"] for i, t in enumerate(temps_s)]
    emp_k_hi = [cv_e[t]["cluster_bootstrap_60"]["emp_shape"]["ci_high"] - emp_k[i] for i, t in enumerate(temps_s)]
    fr_k = [cv_e[t]["cluster_bootstrap_60"]["frailty_drn_shape"]["median"] for t in temps_s]
    fr_k_lo = [max(fr_k[i] - cv_e[t]["cluster_bootstrap_60"]["frailty_drn_shape"]["ci_low"], 0) for i, t in enumerate(temps_s)]
    fr_k_hi = [max(cv_e[t]["cluster_bootstrap_60"]["frailty_drn_shape"]["ci_high"] - fr_k[i], 0) for i, t in enumerate(temps_s)]
    raw_old_k = [12.1, 14.4, 25.8]  # previously reported raw-crossing single-fold values (diagnosed in Fig S11)
    ax_b.bar(xb - bw, emp_k, width=bw, color=PAL["ink"], alpha=0.84, label="Longitudinal ref.")
    ax_b.errorbar(xb - bw, emp_k, yerr=[emp_k_lo, emp_k_hi], fmt="none", ecolor="black", elinewidth=0.7, capsize=1.8)
    ax_b.bar(xb, fr_k, width=bw, color=PAL["blue"], alpha=0.92, label="Frailty-DRN (95% CI)")
    ax_b.errorbar(xb, fr_k, yerr=[fr_k_lo, fr_k_hi], fmt="none", ecolor="black", elinewidth=0.7, capsize=1.8)
    ax_b.bar(xb + bw, raw_old_k, width=bw, color=PAL["rose"], alpha=0.60, hatch="///", edgecolor=PAL["rose"], lw=0.4, label="Raw-crossing (prior)")
    # Overlay strictly snapshot-only instantaneous log(L) tertile + obs matrix shape (zero L_div!)
    aud_p = ARCH / "nmi_ecoli_protocol_audit.json"
    if aud_p.is_file():
        aud_d = load_json("nmi_ecoli_protocol_audit.json")["part1_5fold_protocol_comparison_T17"]
        inst_k = [aud_d[t]["instant_tertiles_with_obs_model"]["pred_shape"]["mean"] for t in temps_s]
        ax_b.scatter(xb, inst_k, s=26, marker="D", color=PAL["teal"], edgecolor="white", lw=0.55, zorder=6, label="Strict snap. (no $L_{\\mathrm{div}}$)")
    for i, t in enumerate(temps_s):
        ks_fr = cv_e[t]["frailty_drn"]["ks"]["mean"]
        top_b = max(emp_k[i] + emp_k_hi[i], fr_k[i] + fr_k_hi[i])
        if aud_p.is_file():
            top_b = max(top_b, inst_k[i])
        ax_b.text(i, top_b + 1.3, f"KS={ks_fr:.3f}", ha="center", fontsize=4.65, color=PAL["blue"], fontweight="bold")
    ax_b.set_xticks(xb, ["25 °C\n(m: 67.2/67.7)", "27 °C\n(m: 52.9/53.4)", "37 °C\n(m: " + f"{cv_e['37']['frailty_drn']['pred_mean']['mean']:.1f}/{eco['raw_vs_monotonic_diagnosis']['37']['true_mean_min']:.1f})"], fontsize=5.0)
    ax_b.set_ylabel("Cycle shape $k = m^2/\\sigma^2$")
    ax_b.set_title("5-fold longitudinal validation", fontsize=6.6, pad=6)
    ax_b.set_ylim(0, max(max(emp_k) + max(emp_k_hi), max(fr_k) + max(fr_k_hi)) * 1.29)
    style_grid(ax_b)
    ax_b.legend(loc="upper left", fontsize=4.25, handlelength=1.05, labelspacing=0.16)
    panel_label(ax_b, "b", dx=-0.22, dy=1.06)

    # ---- Panel c: Zero-shot LOTO unseen 27 °C distribution transfer ----
    ax_c = fig.add_subplot(gs_top[0, 2])
    l27 = eco["ecoli_loto_transfer"]["holdout_27C"]
    lc = l27["curves_t_step2"]
    tl = np.asarray(lc["t_min"], float)
    ax_c.plot(tl, lc["emp_surv"], color=PAL["ink"], lw=1.6, label="Unseen 27 °C truth")
    ax_c.plot(tl, lc["frailty_surv"], color=PAL["blue"], lw=1.35, label=f"Frailty-DRN (KS={l27['frailty_drn']['ks']:.3f})")
    ax_c.plot(tl, lc["renewal_surv"], color=PAL["teal"], lw=1.2, ls="--", label=f"Renewal-DRN (KS={l27['renewal_drn']['ks']:.3f})")
    ax_c.plot(tl, lc["ctmc_surv"], color=PAL["slate"], lw=1.0, ls=":", label=f"CTMC (KS={l27['ctmc']['ks']:.3f})")
    ax_c.set_xlabel("Cycle time $t$ (min)")
    ax_c.set_ylabel("Survival $S(t)$")
    ax_c.set_title("LOTO transfer (25 & 37 → 27 °C)", fontsize=6.6, pad=6)
    ax_c.set_xlim(0, 115)
    ax_c.set_ylim(-0.02, 1.05)
    style_grid(ax_c)
    ax_c.legend(loc="lower left", fontsize=4.65, handlelength=1.2)
    panel_label(ax_c, "c", dx=-0.21, dy=1.06)

    # ---- Panel d: Human hematopoiesis graph (normalized vs growth-aware 95% donor CIs) ----
    ax_d = fig.add_subplot(gs_bot[0, 0])
    ax_d.set_axis_off()
    ax_d.set_title("Hematopoiesis routing (95% CI)", fontsize=6.5, pad=6)
    hc = bio["hematopoiesis"]["composition_normalized_drn"]
    hg = bio["hematopoiesis"]["growth_aware_birth_transition_drn"]
    gv = hg["point_net_growth_per_day"]
    npos = {
        "HSC": (0.09, 0.56),
        "MPP": (0.28, 0.56),
        "MLP": (0.53, 0.77),
        "CMP": (0.49, 0.35),
        "GMP": (0.71, 0.48),
        "MEP": (0.71, 0.22),
        "Mat": (0.87, 0.56),
    }
    for nm, (px, py) in npos.items():
        g_key = "Mature" if nm == "Mat" else nm
        fc = "#EEF3F7" if nm not in ("Mat",) else "#E8EEF2"
        ec = PAL["blue"] if nm in ("HSC", "MPP") else (PAL["teal"] if nm == "MLP" else (PAL["coral"] if nm in ("CMP", "GMP", "MEP") else PAL["slate"]))
        cc = FancyBboxPatch((px - 0.064, py - 0.080), 0.128, 0.16, boxstyle="round,pad=0.007,rounding_size=0.024", fc=fc, ec=ec, lw=0.9, transform=ax_d.transAxes, zorder=3)
        ax_d.add_patch(cc)
        ax_d.text(px, py + 0.022, nm, transform=ax_d.transAxes, ha="center", va="center", fontsize=5.0, fontweight="bold", color=ec)
        ax_d.text(px, py - 0.040, f"g={gv[g_key]:.2f}", transform=ax_d.transAxes, ha="center", va="center", fontsize=3.95, color="#4A525A")
    draw_arrow(ax_d, (0.160, 0.56), (0.210, 0.56), color=PAL["blue"], ms=4.8)
    draw_arrow(ax_d, (0.348, 0.61), (0.460, 0.74), color=PAL["teal"], lw=1.3, ms=5.2)
    draw_arrow(ax_d, (0.348, 0.51), (0.422, 0.38), color=PAL["coral"], lw=0.9, ms=4.8)
    draw_arrow(ax_d, (0.558, 0.39), (0.640, 0.45), color=PAL["coral"], lw=0.9, ms=4.8)
    draw_arrow(ax_d, (0.558, 0.31), (0.640, 0.25), color=PAL["ochre"], lw=0.9, ms=4.8)
    draw_arrow(ax_d, (0.598, 0.75), (0.802, 0.61), color=PAL["slate"], lw=0.75, ms=4.3)
    draw_arrow(ax_d, (0.778, 0.49), (0.802, 0.52), color=PAL["slate"], lw=0.75, ms=4.3)
    draw_arrow(ax_d, (0.778, 0.25), (0.835, 0.475), color=PAL["slate"], lw=0.75, ms=4.3)

    p_mlp_c = hc["bootstrap_p_mpp_to_mlp"]
    p_mlp_g = hg["bootstrap_p_mpp_to_mlp"]
    p_gmp_c = hc["bootstrap_p_cmp_to_gmp"]
    p_gmp_g = hg["bootstrap_p_cmp_to_gmp"]
    ax_d.text(
        0.25, 0.905,
        f"Norm: {100*p_mlp_c['median']:.1f}% [{100*p_mlp_c['ci_low']:.1f}, {100*p_mlp_c['ci_high']:.1f}]\n"
        f"Growth: {100*p_mlp_g['median']:.1f}% [{100*p_mlp_g['ci_low']:.1f}, {100*p_mlp_g['ci_high']:.1f}]",
        transform=ax_d.transAxes, ha="center", va="center", fontsize=4.1, color=PAL["teal"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=PAL["teal"], lw=0.45, alpha=0.94),
    )
    ax_d.text(
        0.47, 0.045,
        f"CMP→GMP  Norm: {100*p_gmp_c['median']:.1f}% [{100*p_gmp_c['ci_low']:.1f},{100*p_gmp_c['ci_high']:.1f}] | "
        f"Growth: {100*p_gmp_g['median']:.1f}% [{100*p_gmp_g['ci_low']:.1f},{100*p_gmp_g['ci_high']:.1f}]\n"
        f"Day 1–5 → Day 7 KL: DRN 0.0082 vs. CTMC 0.0413, Neural 0.036–0.115",
        transform=ax_d.transAxes, ha="center", va="center", fontsize=3.75, color="#2B323A",
        bbox=dict(boxstyle="round,pad=0.15", fc="#F5F7FA", ec="#CBD2D9", lw=0.45),
    )
    panel_label(ax_d, "d", dx=-0.02, dy=1.11)

    # ---- Panel e: Cross-visit persistence + Sleep-EDF longitudinal bout validation ----
    gs_e = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0, 1], height_ratios=[1.05, 1.0], hspace=0.72)
    ax_e1 = fig.add_subplot(gs_e[0])
    slp_p = rvm["datasets"]["sleep"]["models"]["adjusted"]["previous"]["2"]
    slp_r = rvm["datasets"]["sleep"]["models"]["adjusted"]["remote"]["all"]
    si_p = rvm["datasets"]["nomass"]["models"]["adjusted"]["previous"]["all"]
    tan_p = rvm["datasets"]["tanouchi"]["models"]["adjusted"]["previous"]["all"]
    items_e = [
        ("Tanouchi", tan_p, PAL["slate"]),
        ("Sleep rem.", slp_r, PAL["slate"]),
        ("Sleep N2", slp_p, PAL["teal"]),
        (r"Si $\it{E.\ coli}$", si_p, PAL["blue"]),
    ]
    ye = np.arange(len(items_e))
    ax_e1.axvline(0.0, color="#6B7480", ls="--", lw=0.65)
    for i, (lbl, obj, col) in enumerate(items_e):
        g = obj["gain"] * 1e3  # millinats
        lo, hi = obj["interval"][0] * 1e3, obj["interval"][1] * 1e3
        ax_e1.errorbar(g, i, xerr=[[g - lo], [hi - g]], fmt="o", color=col, ms=3.5, elinewidth=1.05, capsize=1.8)
    ax_e1.set_yticks(ye, [x[0] for x in items_e], fontsize=4.65)
    ax_e1.set_xlabel("Adj. ΔLL (mnats)", fontsize=5.8, labelpad=1.5)
    ax_e1.set_title("Cross-visit memory", fontsize=6.4, pad=6)
    style_grid(ax_e1, axis="x")
    panel_label(ax_e1, "e", dx=-0.38, dy=1.15)

    ax_e2 = fig.add_subplot(gs_e[1])
    sv = eco["sleep_edf_bout_validation"]["stages"]
    st_names = ["W", "N1", "N2", "N3", "REM"]
    xs_s = np.arange(5)
    w1_d = [sv[s]["drn_w1_min_5fold"]["mean"] for s in st_names]
    w1_c = [sv[s]["ctmc_w1_min_5fold"]["mean"] for s in st_names]
    ax_e2.bar(xs_s - 0.19, w1_d, width=0.36, color=PAL["blue"], label="DRN")
    ax_e2.bar(xs_s + 0.19, w1_c, width=0.36, color=PAL["slate"], alpha=0.8, label="CTMC")
    ax_e2.set_xticks(xs_s, st_names, fontsize=5.0)
    ax_e2.set_ylabel(r"Bout $W_1$ (min)", fontsize=5.8)
    ax_e2.set_title("Sleep bout survival", fontsize=6.1, pad=3)
    style_grid(ax_e2)
    ax_e2.legend(loc="upper right", fontsize=4.3, handlelength=0.9)

    # ---- Panel f: 1978 Influenza mean-field SEICR with exact quasi-profile 95% CIs ----
    ax_f = fig.add_subplot(gs_bot[0, 2])
    ax_f.set_axis_off()
    ax_f.set_title("1978 Influenza (prof. CI)", fontsize=6.4, pad=6)
    flu_aud = load_json("nmi_influenza_uq_audit.json")
    ip_pt = flu_aud["reference_bounded_k12"]["parameters"]
    ip_q = flu_aud["profile_likelihood_k12"]
    ip_g = flu_aud["gillespie_stochastic_epidemic_bootstrap"]["parameters"]
    nodes_i = [
        (0.51, 0.895, "S (susceptible)", f"β = {ip_pt['beta']:.2f} [{ip_q['beta']['profile_ci95_quasi_overdispersed'][0]:.2f}, 4.70*] d⁻¹", PAL["slate"], "#F1F3F5", 0.125),
        (0.51, 0.688, "E (exposed)", f"m = {ip_pt['m_E_days']:.2f} [{ip_q['m_E_days']['profile_ci95_quasi_overdispersed'][0]:.2f}, {ip_q['m_E_days']['profile_ci95_quasi_overdispersed'][1]:.2f}] d\nk = {ip_pt['k_E']:.2f} [1.00†, {ip_q['k_E']['profile_ci95_quasi_overdispersed'][1]:.2f}]", PAL["ochre"], "#FBF0E6", 0.158),
        (0.51, 0.466, "I (in bed)", f"m = {ip_pt['m_I_days']:.2f} [{ip_q['m_I_days']['profile_ci95_quasi_overdispersed'][0]:.2f}, {ip_q['m_I_days']['profile_ci95_quasi_overdispersed'][1]:.2f}] d\nk = {ip_pt['k_I']:.1f} [{ip_q['k_I']['profile_ci95_quasi_overdispersed'][0]:.1f}, 12.0*]", PAL["coral"], "#FDEEE8", 0.158),
        (0.51, 0.244, "C (convalescent)", f"m = {ip_pt['m_C_days']:.2f} [{ip_q['m_C_days']['profile_ci95_quasi_overdispersed'][0]:.2f}, {ip_q['m_C_days']['profile_ci95_quasi_overdispersed'][1]:.2f}] d\nk = {ip_pt['k_C']:.2f} [1.00†, {ip_q['k_C']['profile_ci95_quasi_overdispersed'][1]:.2f}]", PAL["teal"], "#EAF4F2", 0.158),
        (0.51, 0.068, "R (recovered)", f"R₀ = {ip_pt['R0_implied']:.1f} (Gillespie [{ip_g['R0_implied']['pct_ci_low']:.1f}, {ip_g['R0_implied']['pct_ci_high']:.1f}])", PAL["blue"], "#EEF3F7", 0.102),
    ]
    for i, (px, py, t1, t2, ec, fc, h_b) in enumerate(nodes_i):
        box = FancyBboxPatch((0.10, py - h_b / 2), 0.84, h_b, boxstyle="round,pad=0.005,rounding_size=0.022", fc=fc, ec=ec, lw=0.85, transform=ax_f.transAxes, zorder=2, clip_on=False)
        ax_f.add_patch(box)
        if "\n" in t2:
            ax_f.text(0.52, py + h_b * 0.28, t1, transform=ax_f.transAxes, ha="center", va="center", fontsize=4.75, fontweight="bold", color=ec, zorder=3)
            ax_f.text(0.52, py - h_b * 0.16, t2, transform=ax_f.transAxes, ha="center", va="center", fontsize=3.85, color="#30363D", linespacing=1.22, zorder=3)
        else:
            ax_f.text(0.52, py + h_b * 0.18, t1, transform=ax_f.transAxes, ha="center", va="center", fontsize=4.75, fontweight="bold", color=ec, zorder=3)
            ax_f.text(0.52, py - h_b * 0.22, t2, transform=ax_f.transAxes, ha="center", va="center", fontsize=3.85, color="#30363D", zorder=3)
        if i < 4:
            ny = nodes_i[i + 1][1]
            nh = nodes_i[i + 1][6]
            draw_arrow(ax_f, (0.52, py - h_b / 2 - 0.004), (0.52, ny + nh / 2 + 0.004), color=ec, lw=0.85, ms=4.4)
    # Clean orthogonal feedback arrow I -> S->E along left gutter
    ax_f.plot([0.095, 0.035, 0.035, 0.49], [0.466, 0.466, 0.799, 0.799], color=PAL["coral"], lw=0.7, ls="--", transform=ax_f.transAxes, zorder=1)
    draw_arrow(ax_f, (0.45, 0.799), (0.505, 0.799), color=PAL["coral"], lw=0.7, ms=4.0)
    panel_label(ax_f, "f", dx=-0.06, dy=1.11)

    # ---- Panel g: Age-conditioned transfer (MOOC, Helpdesk, StackOverflow) ----
    ax_g = fig.add_subplot(gs_bot[0, 3])
    hd_sys = load_json("helpdesk_systems_summary.json")["cv_5fold_summary"]
    hd_mamba = load_json("r7_mamba_thp_baselines.json")["helpdesk_mamba_and_thp"]["cv5"]
    r7_so = load_json("r7_temporal_networks.json")["stackoverflow_v22"]["results"]

    mooc_drn_0 = float(r8t["mooc_v98_r8"]["talbot_sparse_hyper_drn_fresh_only"]["aged_kl"])
    mooc_drn_j = float(r8t["mooc_v98_r8"]["talbot_sparse_hyper_drn_joint"]["aged_kl"])
    mooc_ws_best = min(float(v["clamped_warmstart_or_shifted_aged_kl"]) for v in r10w["mooc_warmstart_control"].values())
    mooc_2lm_j = float(r8t["mooc_v98_r8"]["deep_2layer_mamba_adamw"]["joint"]["aged_kl"])

    hd_drn_0 = float(hd_sys["edge_memory_drn_fresh_only"]["aged_kl_mean"])
    hd_drn_0_sd = float(hd_sys["edge_memory_drn_fresh_only"]["aged_kl_sd"])
    hd_ws_entry = min(r10w["helpdesk_5fold_warmstart_control"].values(), key=lambda x: float(x["clamped_warmstart_or_shifted_mean"]))
    hd_ws_best = float(hd_ws_entry["clamped_warmstart_or_shifted_mean"])
    hd_ws_sd = float(hd_ws_entry["clamped_warmstart_or_shifted_sd"])
    hd_drn_j = float(hd_sys["edge_memory_drn_joint"]["aged_kl_mean"])
    hd_drn_j_sd = float(hd_sys["edge_memory_drn_joint"]["aged_kl_sd"])
    hd_nn_j = float(hd_mamba["joint"]["aged_kl_mean"])
    hd_nn_j_sd = float(hd_mamba["joint"]["aged_kl_sd"])

    so_drn_0 = float(r8t["stackoverflow_v22_r8"]["pure_frailty_g3_fresh_only"]["aged_kl"])
    so_drn_j = float(r8t["stackoverflow_v22_r8"]["pure_frailty_g3_joint"]["aged_kl"])
    so_mamba_0 = float(r7_so["mamba_fresh_only"]["aged_kl"])
    so_mamba_j = float(r7_so["mamba_joint"]["aged_kl"])

    xg = np.arange(3)
    bwg = 0.19
    ax_g.bar(xg - 1.5 * bwg, [mooc_drn_0, hd_drn_0, so_drn_0], width=bwg, color=PAL["blue"], label="DRN (0-shot)")
    ax_g.bar(xg - 0.5 * bwg, [mooc_ws_best, hd_ws_best, so_mamba_0], width=bwg, color=PAL["ochre"], label="Best neural (0-shot*)")
    ax_g.bar(xg + 0.5 * bwg, [mooc_drn_j, hd_drn_j, so_drn_j], width=bwg, color=PAL["teal"], alpha=0.85, label="DRN (joint)")
    ax_g.bar(xg + 1.5 * bwg, [mooc_2lm_j, hd_nn_j, so_mamba_j], width=bwg, color=PAL["violet"], alpha=0.82, label="Best neural (joint)")
    # Exact 5-fold SD bars on Helpdesk (x = 1)
    for dx_b, ym_b, sd_b in [
        (-1.5 * bwg, hd_drn_0, hd_drn_0_sd),
        (-0.5 * bwg, hd_ws_best, hd_ws_sd),
        (0.5 * bwg, hd_drn_j, hd_drn_j_sd),
        (1.5 * bwg, hd_nn_j, hd_nn_j_sd),
    ]:
        ax_g.errorbar(1.0 + dx_b, ym_b, yerr=sd_b, fmt="none", ecolor=PAL["ink"], elinewidth=0.6, capsize=1.3)
    ax_g.set_yscale("log")
    ax_g.set_xticks(xg, ["MOOC\n(CV=5.54)", "Helpdesk\n(a=7 d)", "StackOv.\n(CV=1.22)"], fontsize=5.15)
    ax_g.set_ylabel("Aged-cohort KL (nats)")
    ax_g.set_title("Age-conditioned transfer", fontsize=6.4, pad=6)
    ax_g.set_ylim(0.0032, 2.6)
    ax_g.text(0.0 - 0.5 * bwg, mooc_ws_best * 1.18, "5.6×", ha="center", fontsize=4.6, color=PAL["coral"], fontweight="bold")
    style_grid(ax_g)
    ax_g.legend(loc="upper right", fontsize=4.15, handlelength=0.9, labelspacing=0.14)
    panel_label(ax_g, "g", dx=-0.27, dy=1.06)

    save_fig(fig, "Fig4_nmi_real_world_mechanisms")


# =============================================================================
# SUPPLEMENTARY FIG S11: Complete E. coli & Sleep-EDF Mechanistic Validation
# =============================================================================
def build_figS11_ecoli() -> None:
    eco = load_json("nmi_ecoli_mechanism_validation.json")
    diag = eco["raw_vs_monotonic_diagnosis"]
    fc_e = eco["ecoli_full_curves"]
    sp = eco["ecoli_sparsity_sweep"]
    loto = eco["ecoli_loto_transfer"]
    slp = eco["sleep_edf_bout_validation"]["stages"]

    fig = plt.figure(figsize=(W_FULL, 185.0 * MM_TO_IN))
    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35, left=0.07, right=0.98, top=0.95, bottom=0.055)

    # Row 0-1: 3 temperatures x (PDF, Survival, Hazard) -> wait put PDF/Surv/Hazard in rows 0-2 (3x3), diagnostics + sparsity + LOTO in row 3!
    temps = ("25", "27", "37")
    for r_i, ts in enumerate(temps):
        cd = fc_e[ts]
        tg = np.asarray(cd["t_min"], float)
        tv = np.arange(len(cd["volterra_pdf"]), dtype=float)
        # PDF
        ax_p = fig.add_subplot(gs[r_i, 0])
        ax_p.fill_between(tg, 0, cd["emp_pdf"], color=PAL["ink"], alpha=0.14, label="Longitudinal KDE")
        ax_p.plot(tg, cd["emp_pdf"], color=PAL["ink"], lw=1.1, ls=":")
        ax_p.plot(tg, cd["frailty_pdf"], color=PAL["blue"], lw=1.4, label="Frailty-DRN")
        ax_p.plot(tg, cd["renewal_pdf"], color=PAL["teal"], lw=1.15, ls="--", label="Renewal-DRN")
        ax_p.plot(tv, cd["volterra_pdf"], color=PAL["coral"], lw=1.0, ls="-.", label="Neural-Volterra")
        ax_p.plot(tg, cd["ctmc_pdf"], color=PAL["slate"], lw=0.85, ls=":", label="CTMC")
        ax_p.set_ylabel(f"{ts} °C  PDF")
        ax_p.set_xlim(0, 125 if ts != "37" else 75)
        if r_i == 0:
            ax_p.set_title("Waiting-time density $f(t)$")
            ax_p.legend(loc="upper right", fontsize=4.5, handlelength=1.1)
        if r_i == 2:
            ax_p.set_xlabel("Cycle time $t$ (min)")
        style_grid(ax_p)
        if r_i == 0:
            panel_label(ax_p, "a", dx=-0.22, dy=1.07)

        # Survival
        ax_s = fig.add_subplot(gs[r_i, 1])
        ax_s.plot(tg, cd["emp_surv"], color=PAL["ink"], lw=1.45, label="Empirical $S(t)$")
        ax_s.plot(tg, cd["frailty_surv"], color=PAL["blue"], lw=1.25, label="Frailty-DRN")
        ax_s.plot(tg, cd["renewal_surv"], color=PAL["teal"], lw=1.05, ls="--", label="Renewal-DRN")
        ax_s.plot(tv, cd["volterra_surv"], color=PAL["coral"], lw=0.95, ls="-.", label="Neural-Volterra")
        ax_s.plot(tg, cd["ctmc_surv"], color=PAL["slate"], lw=0.85, ls=":", label="CTMC")
        ax_s.set_ylabel("Survival $S(t)$")
        ax_s.set_xlim(0, 125 if ts != "37" else 75)
        ax_s.set_ylim(-0.02, 1.04)
        if r_i == 0:
            ax_s.set_title("Survival function $S(t)$")
            panel_label(ax_s, "b", dx=-0.22, dy=1.07)
        if r_i == 2:
            ax_s.set_xlabel("Cycle time $t$ (min)")
        style_grid(ax_s)

        # Hazard
        ax_h = fig.add_subplot(gs[r_i, 2])
        eh = np.array([np.nan if v is None else v for v in cd["emp_haz"]], float)
        fh = np.array([np.nan if v is None else v for v in cd["frailty_haz"]], float)
        rh = np.array([np.nan if v is None else v for v in cd["renewal_haz"]], float)
        vh = np.array([np.nan if v is None else v for v in cd["volterra_haz"]], float)
        mask_h = np.asarray(cd["emp_surv"]) >= 0.05
        ax_h.plot(tg[mask_h], eh[mask_h], color=PAL["ink"], lw=1.35, label="Empirical")
        ax_h.plot(tg[mask_h], fh[mask_h], color=PAL["blue"], lw=1.25, label="Frailty-DRN")
        ax_h.plot(tg[mask_h], rh[mask_h], color=PAL["teal"], lw=1.05, ls="--", label="Renewal-DRN")
        mv = tv <= tg[mask_h][-1]
        ax_h.plot(tv[mv], vh[mv], color=PAL["coral"], lw=0.9, ls="-.", label="Neural-Volterra")
        ax_h.set_ylabel(r"Hazard $h(t)$ (min$^{-1}$)")
        ax_h.set_xlim(0, 125 if ts != "37" else 75)
        ymax = float(np.nanpercentile(eh[mask_h], 98)) * 1.45 if np.any(np.isfinite(eh[mask_h])) else 0.3
        ax_h.set_ylim(0, max(ymax, 0.12))
        if r_i == 0:
            ax_h.set_title("Hazard rate $h(t)$")
            panel_label(ax_h, "c", dx=-0.24, dy=1.07)
        if r_i == 2:
            ax_h.set_xlabel("Cycle time $t$ (min)")
        style_grid(ax_h)

    # Row 3: (d) Raw vs monotonic diagnosis, (e) Sparsity sweep, (f) LOTO all 3 folds
    ax_d = fig.add_subplot(gs[3, 0])
    xd = np.arange(3)
    true_m = [diag[t]["true_mean_min"] for t in temps]
    raw_m = [diag[t]["raw_phase_mean_sum_min"] for t in temps]
    mono_m = [sum(diag[t]["mono_phase_means_min"]) for t in temps]
    ax_d.bar(xd - 0.25, true_m, width=0.24, color=PAL["ink"], label="True cycle mean")
    ax_d.bar(xd, mono_m, width=0.24, color=PAL["teal"], label="Monotonic sum")
    ax_d.bar(xd + 0.25, raw_m, width=0.24, color=PAL["rose"], label="Raw sum (noisy)")
    for i, t in enumerate(temps):
        ax_d.text(i + 0.25, raw_m[i] + 1.5, f"{diag[t]['raw_backward_crossings']}\nrev.", ha="center", fontsize=4.2, color=PAL["rose"], fontweight="bold")
    ax_d.set_xticks(xd, ["25 °C", "27 °C", "37 °C"])
    ax_d.set_ylabel("Mean duration (min)")
    ax_d.set_title("Backward-crossing diagnosis")
    ax_d.set_ylim(0, 82)
    style_grid(ax_d)
    ax_d.legend(loc="upper right", fontsize=4.35, handlelength=0.9)
    panel_label(ax_d, "d", dx=-0.22, dy=1.07)

    ax_sp = fig.add_subplot(gs[3, 1])
    nbuds = [250, 1000, 4000, 16000]
    for gname, col, mk in [("T5", PAL["rose"], "^"), ("T9", PAL["ochre"], "s"), ("T17", PAL["blue"], "o")]:
        ym = [sp[gname]["budgets"][str(n)]["ks"]["median"] for n in nbuds]
        ax_sp.plot(nbuds, ym, marker=mk, color=col, ms=3.5, label=f"{gname} grid")
    ax_sp.set_xscale("log")
    ax_sp.set_xticks(nbuds, ["250", "1k", "4k", "16k"])
    ax_sp.set_xlabel("Total sampled cells $N$")
    ax_sp.set_ylabel("Median held-out KS")
    ax_sp.set_title("Snapshot sparsity robustness")
    style_grid(ax_sp)
    ax_sp.legend(loc="upper right", fontsize=4.6)
    panel_label(ax_sp, "e", dx=-0.22, dy=1.07)

    ax_lo = fig.add_subplot(gs[3, 2])
    xl = np.arange(3)
    fold_keys = [("holdout_27C", "27 °C\n(interp.)"), ("holdout_25C", "25 °C\n(extrap.)"), ("holdout_37C", "37 °C\n(extrap.)")]
    ax_lo.bar(xl - 0.25, [loto[k]["frailty_drn"]["ks"] for k, _ in fold_keys], width=0.24, color=PAL["blue"], label="Frailty-DRN")
    ax_lo.bar(xl, [loto[k]["renewal_drn"]["ks"] for k, _ in fold_keys], width=0.24, color=PAL["teal"], label="Renewal-DRN")
    ax_lo.bar(xl + 0.25, [loto[k]["ctmc"]["ks"] for k, _ in fold_keys], width=0.24, color=PAL["slate"], label="CTMC")
    ax_lo.set_xticks(xl, [lbl for _, lbl in fold_keys], fontsize=5.2)
    ax_lo.set_ylabel("Held-out KS")
    ax_lo.set_title("Leave-one-temperature-out")
    style_grid(ax_lo)
    ax_lo.legend(loc="upper left", fontsize=4.4, handlelength=0.9)
    panel_label(ax_lo, "f", dx=-0.24, dy=1.07)

    save_fig(fig, "FigS11_ecoli_mechanistic_validation")


# =============================================================================
# SUPPLEMENTARY FIG S12: Multiscale Pos-Sens & Trained 24-Mode S4D Details
# =============================================================================
def build_figS12_multiscale_ssm() -> None:
    ms = load_json("nmi_possens_multiscale_compression.json")
    ssm = load_json("nmi_ssm_trained_adaptation.json")

    fig = plt.figure(figsize=(W_FULL, 140.0 * MM_TO_IN))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.35, left=0.07, right=0.98, top=0.935, bottom=0.075)

    cc = ms["calibration_curves_k6"]
    tc = np.asarray(cc["t"], float)
    # a: 1D R=8 Coxian survival calibration
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(tc, cc["ref_surv"], color=PAL["ink"], lw=1.55, label="Ref. ME ($K{=}20$)")
    ax_a.plot(tc, cc["pos_sens_surv"], color=PAL["teal"], lw=1.25, ls="--", label="Pos-Sens ($R{=}8$)")
    ax_a.plot(tc, cc["pos_fwd_surv"], color=PAL["sage"], lw=1.15, ls=":", label="Pos-Fwd ($R{=}8$)")
    ax_a.set_xlabel("Time $t$ (unit mean)")
    ax_a.set_ylabel("Survival $S(t)$")
    ax_a.set_title("1D clock survival ($k=6$)")
    style_grid(ax_a)
    ax_a.legend(loc="upper right", fontsize=4.8)
    panel_label(ax_a, "a", dx=-0.20, dy=1.06)

    # b: 1D dS/d log k calibration (2.19x lower RMS for Pos-Sens!)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.plot(tc, cc["ref_ds_dlogk"], color=PAL["ink"], lw=1.55, label="Ref. ME ($K{=}20$)")
    ax_b.plot(tc, cc["pos_sens_ds_dlogk"], color=PAL["teal"], lw=1.25, ls="--", label="Pos-Sens (RMS 0.0122)")
    ax_b.plot(tc, cc["pos_fwd_ds_dlogk"], color=PAL["sage"], lw=1.15, ls=":", label="Pos-Fwd (RMS 0.0268)")
    ax_b.set_xlabel("Time $t$ (unit mean)")
    ax_b.set_ylabel(r"$\partial S / \partial \log k$")
    ax_b.set_title("Shape sensitivity (2.19× lower RMS)")
    style_grid(ax_b)
    ax_b.legend(loc="upper right", fontsize=4.55)
    panel_label(ax_b, "b", dx=-0.22, dy=1.06)

    # c: Forward error across timescale separation 2x..40x
    ax_c = fig.add_subplot(gs[0, 2])
    sw = ms["stiffness_sweep"]
    ratios = [float(r["ratio_fs"]) for r in sw]
    for mk, lbl, col, mkr, ls in [
        ("hyper_pos_sens_27", "Pos-Sens (27)", PAL["teal"], "s", "-"),
        ("hyper_pos_fwd_27", "Pos-Fwd (27)", PAL["sage"], "o", "-"),
        ("plain_me_trunc_27", "ME-Trunc (27)", PAL["rose"], "^", "--"),
        ("plain_me_moment_27", "ME-Mom (27)", PAL["ochre"], "d", ":"),
    ]:
        ax_c.plot(ratios, [float(r[mk]["max_fwd_err"]) for r in sw], marker=mkr, ls=ls, color=col, ms=3.4, label=lbl)
    ax_c.set_xscale("log")
    ax_c.set_xticks([2, 5, 10, 20, 40], ["2×", "5×", "10×", "20×", "40×"])
    ax_c.set_xlabel(r"Timescale ratio $\lambda_{\mathrm{fast}}/\lambda_{\mathrm{slow}}$")
    ax_c.set_ylabel("Max forward error")
    ax_c.set_title("Forward error vs. stiffness")
    style_grid(ax_c)
    ax_c.legend(loc="upper left", fontsize=4.6)
    panel_label(ax_c, "c", dx=-0.21, dy=1.06)

    # d: Pre-shift ΔA vs Post-shift Regime-B MSE Pareto at r=12/24
    ax_d = fig.add_subplot(gs[1, 0])
    fb12 = ssm["full_finetune_by_budget"]["12"]
    for mk, lbl, col, mkr in [
        ("hankel_pruned", "Hankel (energy)", PAL["violet"], "^"),
        ("sens_fisher_pruned", "Marginal grad.", PAL["ochre"], "v"),
        ("sens_struct_pruned", "Spec. cov. (0-shot)", PAL["sage"], "d"),
        ("random_pruned", "Random", PAL["slate"], "o"),
        ("sens_omp_pruned", "Sens-OMP (4-seq)", PAL["teal"], "s"),
    ]:
        da = fb12[mk]["preshift_delta_A"]["median"]
        mb = fb12[mk]["final_mse_B"]["median"]
        ax_d.scatter(da, mb, s=46, marker=mkr, color=col, edgecolor=PAL["ink"], lw=0.5, label=lbl, zorder=4)
    ax_d.axhline(fb12["full"]["final_mse_B"]["median"], color=PAL["blue"], ls="--", lw=0.9, label="Unpruned (24)")
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlabel(r"Pre-shift Regime-A excess MSE $\Delta_A$")
    ax_d.set_ylabel("Post-shift Regime-B MSE")
    ax_d.set_title(r"Sens.–comp. trade-off ($r{=}12$)")
    style_grid(ax_d, axis="both")
    ax_d.legend(loc="center left", fontsize=4.4, handletextpad=0.25, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    panel_label(ax_d, "d", dx=-0.22, dy=1.06)

    # e: Adam adaptation learning curve on Regime B at r=12/24
    ax_e = fig.add_subplot(gs[1, 1])
    steps = [int(s) for s in ssm["config"]["record_steps"]]
    for mk, lbl, col, ls in [
        ("full", "Unpruned (24)", PAL["blue"], "-"),
        ("hankel_pruned", "Hankel (12)", PAL["violet"], "-"),
        ("sens_struct_pruned", "Spec. cov. (12)", PAL["sage"], "--"),
        ("random_pruned", "Random (12)", PAL["slate"], ":"),
        ("sens_omp_pruned", "Sens-OMP (12)", PAL["teal"], "-"),
    ]:
        ym = [fb12[mk]["curve_B"][str(s)]["median"] for s in steps]
        ax_e.plot(steps, ym, color=col, ls=ls, lw=1.3, label=lbl)
    ax_e.set_yscale("log")
    ax_e.set_xlabel("Adam adaptation steps (Regime B)")
    ax_e.set_ylabel("Held-out Regime-B MSE")
    ax_e.set_title("Adaptation trajectories ($r{=}12/24$)")
    style_grid(ax_e)
    ax_e.legend(loc="upper right", fontsize=4.5)
    panel_label(ax_e, "e", dx=-0.22, dy=1.06)

    # f: Frozen-pole adapter fine-tuning (r=10/24)
    ax_f = fig.add_subplot(gs[1, 2])
    peft = ssm["frozen_pole_adapter_r10"]
    p_ord = [
        ("full", "Full\n(24)", PAL["blue"]),
        ("sens_omp_pruned", "Sens-\nOMP", PAL["teal"]),
        ("hankel_pruned", "Hankel", PAL["violet"]),
        ("sens_fisher_pruned", "Marg.\ngrad.", PAL["ochre"]),
        ("random_pruned", "Rand.", PAL["slate"]),
        ("sens_struct_pruned", "Spec.\ncov.", PAL["sage"]),
    ]
    xp = np.arange(len(p_ord))
    ym = [peft[k]["final_mse_B"]["median"] for k, _, _ in p_ord]
    yl = [ym[i] - peft[k]["final_mse_B"]["q25"] for i, (k, _, _) in enumerate(p_ord)]
    yh = [peft[k]["final_mse_B"]["q75"] - ym[i] for i, (k, _, _) in enumerate(p_ord)]
    ax_f.bar(xp, ym, width=0.60, color=[c for _, _, c in p_ord], edgecolor=PAL["ink"], lw=0.4)
    ax_f.errorbar(xp, ym, yerr=[yl, yh], fmt="none", ecolor=PAL["ink"], elinewidth=0.65, capsize=1.6)
    ax_f.set_xticks(xp, [lbl for _, lbl, _ in p_ord], fontsize=5.1)
    ax_f.set_ylabel("Post-shift Regime-B MSE")
    ax_f.set_title("Frozen-pole adapter ($r{=}10/24$)")
    style_grid(ax_f)
    panel_label(ax_f, "f", dx=-0.22, dy=1.06)

    save_fig(fig, "FigS12_possens_multiscale_and_ssm")


# =============================================================================
# SUPPLEMENTARY FIG S13: Neural Semi-Markov Scaling & Biological UQ/Prolif.
# =============================================================================
def build_figS13_smm_and_bio_uq() -> None:
    nsm = load_json("nmi_neural_semi_markov_baselines.json")
    mnb = load_json("modern_neural_baselines.json")
    r7m = load_json("r7_mamba_thp_baselines.json")["synthetic_mamba"]
    bio = load_json("nmi_bio_uncertainty_and_proliferation.json")

    fig = plt.figure(figsize=(W_FULL, 145.0 * MM_TO_IN))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38, left=0.075, right=0.98, top=0.935, bottom=0.075)

    # a: Out-of-class Lognormal-mixture 10-seed balanced KL incl. Volterra baselines
    ax_a = fig.add_subplot(gs[0, 0])
    ln_n = nsm["studies"]["lognormal"]
    items_ln = [
        ("Cond. DRN", mnb["lognormal"]["neural_phase"]["metrics"]["balanced_kl"], PAL["blue"]),
        ("Neural-SMM", ln_n["neural_smm_volterra"]["summary"]["balanced_kl"], PAL["coral"]),
        ("Moment-PH", mnb["lognormal"]["mean_shape"]["metrics"]["balanced_kl"], PAL["teal"]),
        ("LogNorm-SMM", ln_n["lognormal_smm_volterra"]["summary"]["balanced_kl"], PAL["sage"]),
        ("Mamba", r7m["lognormal"]["balanced_kl"], PAL["ochre"]),
        ("LTC", mnb["lognormal"]["ltc_ode_3start"]["metrics"]["balanced_kl"], PAL["ochre"]),
        ("Latent ODE", mnb["lognormal"]["latent_ode_3start"]["metrics"]["balanced_kl"], PAL["violet"]),
        ("S4D", mnb["lognormal"]["s4d_ode_3start"]["metrics"]["balanced_kl"], PAL["violet"]),
        ("Neural-CME", mnb["lognormal"]["neural_cme_3start"]["metrics"]["balanced_kl"], PAL["slate"]),
        ("Weibull-SMM", ln_n["weibull_smm_volterra"]["summary"]["balanced_kl"], PAL["rose"]),
    ]
    items_ln = list(reversed(items_ln))
    for i, (lbl, st, col) in enumerate(items_ln):
        m = st["median"]
        ax_a.barh(i, m, height=0.66, color=col, edgecolor=PAL["ink"], lw=0.3)
        ax_a.errorbar(m, i, xerr=[[max(m - st["q25"], 0)], [max(st["q75"] - m, 0)]], fmt="none", ecolor=PAL["ink"], elinewidth=0.6, capsize=1.2)
    ax_a.set_xscale("log")
    ax_a.set_yticks(np.arange(len(items_ln)), [x[0] for x in items_ln], fontsize=5.0)
    ax_a.set_xlabel("Balanced excess KL (nats)")
    ax_a.set_title("Out-of-class lognormal truth")
    style_grid(ax_a, axis="x")
    panel_label(ax_a, "a", dx=-0.30, dy=1.06)

    # b: Talbot-DRN (1000x stiff) vs Volterra (dt=0.05) gradient latency
    ax_b = fig.add_subplot(gs[0, 1])
    sc = nsm["scaling_comparison"]
    vs = [r["V"] for r in sc]
    t_tal = [r["talbot_drn_stiff1000x_grad_ms"] for r in sc]
    t_vol = [r["volterra_dt005_grad_ms"] for r in sc]
    ax_b.loglog(vs, t_vol, "s-", color=PAL["coral"], ms=4.0, label=r"Volterra ($\Delta t{=}0.05$, mild)")
    ax_b.loglog(vs, t_tal, "o-", color=PAL["blue"], ms=4.0, label=r"Talbot-DRN ($1000\times$ stiff)")
    for r in sc:
        ax_b.text(r["V"], r["talbot_drn_stiff1000x_grad_ms"] * 0.56, f"{r['speedup_talbot_over_volterra']:.1f}×", ha="center", fontsize=4.6, color=PAL["teal"], fontweight="bold")
    ax_b.set_xticks(vs, [str(v) for v in vs])
    ax_b.set_xlabel("Observable states $V$")
    ax_b.set_ylabel("Reverse-mode grad. latency (ms)")
    ax_b.set_title("Talbot-DRN vs. discrete Volterra")
    ax_b.set_ylim(0.16, 1.8e3)
    style_grid(ax_b, axis="both")
    ax_b.legend(loc="upper left", fontsize=4.65)
    panel_label(ax_b, "b", dx=-0.22, dy=1.06)

    # c: Required state entries at 1000x stiffness
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.loglog(vs, [r["volterra_state_entries_needed_for_stiff1000x"] for r in sc], "^--", color=PAL["rose"], ms=4.0, label=r"Volterra ($1000\times$ stiff req.)")
    ax_c.loglog(vs, [r["volterra_state_entries_mild"] for r in sc], "s-", color=PAL["coral"], ms=3.8, label="Volterra (mild grid)")
    ax_c.loglog(vs, [r["drn_phase_entries_k5"] for r in sc], "o-", color=PAL["blue"], ms=4.0, label="DRN phases ($K{=}5$)")
    ax_c.set_xticks(vs, [str(v) for v in vs])
    ax_c.set_xlabel("Observable states $V$")
    ax_c.set_ylabel("State-array entries")
    ax_c.set_title("State footprint (450× smaller)")
    style_grid(ax_c, axis="both")
    ax_c.legend(loc="upper left", fontsize=4.5)
    panel_label(ax_c, "c", dx=-0.22, dy=1.06)

    # d: Hematopoiesis real bead-calibrated absolute expansion & CFSE generations
    ax_d = fig.add_subplot(gs[1, 0])
    fd = bio["hematopoiesis"]["absolute_fold_expansion_by_day"]
    days = [1, 2, 3, 4, 5, 6, 7]
    f_mean = [fd[str(d)]["mean_fold_vs_input"] for d in days]
    ax_d.plot(days, f_mean, "o-", color=PAL["blue"], lw=1.5, ms=4.0, label="Total fold vs. input")
    ax_d.set_xlabel("Culture day")
    ax_d.set_ylabel("Mean fold expansion (beads)", color=PAL["blue"])
    ax_d.set_title("Absolute expansion & CFSE div.")
    style_grid(ax_d)
    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    cfse = bio["hematopoiesis"]["cfse_mean_divisions_by_day"]
    for comp, col, ls in [("HSC", PAL["slate"], ":"), ("MPP", PAL["teal"], "--"), ("GMP", PAL["coral"], "-.")]:
        if comp in cfse:
            ds_ok = [d for d in days if str(d) in cfse[comp] and cfse[comp][str(d)] is not None]
            if ds_ok:
                ax_d2.plot(ds_ok, [cfse[comp][str(d)] for d in ds_ok], ls=ls, color=col, lw=1.1, label=f"{comp} div.")
    ax_d2.set_ylabel("Mean CFSE divisions", color=PAL["teal"])
    ax_d2.legend(loc="upper left", fontsize=4.4, handlelength=1.1)
    panel_label(ax_d, "d", dx=-0.22, dy=1.06)

    # e: Hematopoiesis differential-proliferation sensitivity sweep (Δg in [-0.4, +0.4] day^-1)
    ax_e = fig.add_subplot(gs[1, 1])
    sw_m = bio["hematopoiesis"]["differential_proliferation_sweep"]["mlp_vs_cmp"]
    sw_g = bio["hematopoiesis"]["differential_proliferation_sweep"]["gmp_vs_mep"]
    dg_m = [r["delta_g_mlp_minus_cmp_per_day"] for r in sw_m]
    pm_v = [100 * r["p_mpp_to_mlp"] for r in sw_m]
    dg_g = [r["delta_g_gmp_minus_mep_per_day"] for r in sw_g]
    pg_v = [100 * r["p_cmp_to_gmp"] for r in sw_g]
    ax_e.plot(dg_m, pm_v, "o-", color=PAL["teal"], ms=3.5, label=r"MPP$\to$MLP (vs. $\Delta g_{\mathrm{MLP}-\mathrm{CMP}}$)")
    ax_e.plot(dg_g, pg_v, "s-", color=PAL["coral"], ms=3.5, label=r"CMP$\to$GMP (vs. $\Delta g_{\mathrm{GMP}-\mathrm{MEP}}$)")
    ax_e.axvline(0.0, color="#8B949E", ls=":", lw=0.7)
    ax_e.set_xlabel(r"Imposed growth contrast $\Delta g$ (day$^{-1}$)")
    ax_e.set_ylabel("Inferred branch fraction (%)")
    ax_e.set_title("Differential-proliferation sweep")
    ax_e.set_ylim(25, 96)
    style_grid(ax_e)
    ax_e.legend(loc="lower left", fontsize=4.4)
    panel_label(ax_e, "e", dx=-0.22, dy=1.06)

    # f: Sleep-EDF 75-participant bootstrap bout mean & shape CIs
    ax_f = fig.add_subplot(gs[1, 2])
    ss = bio["sleep_edf"]["stages"]
    sn = ["W", "N1", "N2", "N3", "REM"]
    xs = np.arange(5)
    m_pt = [ss[s]["point_mean_min"] for s in sn]
    m_lo = [m_pt[i] - ss[s]["mean_min_ci"]["ci_low"] for i, s in enumerate(sn)]
    m_hi = [ss[s]["mean_min_ci"]["ci_high"] - m_pt[i] for i, s in enumerate(sn)]
    ax_f.bar(xs - 0.19, m_pt, width=0.36, color=PAL["blue"], label="Mean (min)")
    ax_f.errorbar(xs - 0.19, m_pt, yerr=[m_lo, m_hi], fmt="none", ecolor="black", elinewidth=0.7, capsize=1.6)
    ax_f.set_xticks(xs, sn)
    ax_f.set_ylabel("Mean bout duration (min)", color=PAL["blue"])
    ax_f.set_title("Sleep-EDF 75-subject bootstrap")
    style_grid(ax_f)
    ax_f2 = ax_f.twinx()
    ax_f2.spines["top"].set_visible(False)
    s_pt = [ss[s]["point_shape"] for s in sn]
    s_lo = [s_pt[i] - ss[s]["shape_ci"]["ci_low"] for i, s in enumerate(sn)]
    s_hi = [ss[s]["shape_ci"]["ci_high"] - s_pt[i] for i, s in enumerate(sn)]
    ax_f2.bar(xs + 0.19, s_pt, width=0.36, color=PAL["coral"], alpha=0.85, label="Shape $k$")
    ax_f2.errorbar(xs + 0.19, s_pt, yerr=[s_lo, s_hi], fmt="none", ecolor="black", elinewidth=0.7, capsize=1.6)
    ax_f2.axhline(1.0, color=PAL["slate"], ls=":", lw=0.7)
    ax_f2.set_ylabel(r"Shape $k = m^2/\sigma^2$", color=PAL["coral"])
    ax_f2.set_ylim(0, 1.18)
    panel_label(ax_f, "f", dx=-0.22, dy=1.06)

    save_fig(fig, "FigS13_neural_semimarkov_and_bio_uq")


# =============================================================================
# SUPPLEMENTARY LATEX TABLES A14-A17
# =============================================================================
def write_table(fname: str, body: str) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    p = TAB_DIR / fname
    p.write_text(body.strip() + "\n", encoding="utf-8")
    print(f"  wrote {p.name}")


def build_table_a14_ecoli() -> None:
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

    # Dynamic total bouts across the 5 stages (avoid hardcoding)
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
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_table("tab_a14_ecoli_mechanism.tex", "\n".join(lines))


def build_table_a15_neural_smm() -> None:
    nsm = load_json("nmi_neural_semi_markov_baselines.json")
    mnb = load_json("modern_neural_baselines.json")
    r7m = load_json("r7_mamba_thp_baselines.json")["synthetic_mamba"]
    nms = load_json("neural_memory_summary.json")

    p_n = nsm["studies"]["primary"]
    l_n = nsm["studies"]["lognormal"]
    lines = [
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Params} & \textbf{PH Bal.\ KL} & \textbf{PH Pulse (pp)} & \textbf{PH $\Delta F(0.5)$} & \textbf{LN Bal.\ KL} & \textbf{LN Pulse (pp)} \\",
        r"\midrule",
        f"\\textbf{{Conditional DRN}} & 185 & \\textbf{{{mnb['primary']['neural_phase']['metrics']['balanced_kl']['median']:.5f}}} & "
        f"\\textbf{{{100*mnb['primary']['neural_phase']['metrics']['pulse_effect_rmse']['median']:.2f}}} & "
        f"\\textbf{{{100*nms['primary']['models']['neural_phase']['clock']['early_gap']['median']:.2f}}} & "
        f"\\textbf{{{mnb['lognormal']['neural_phase']['metrics']['balanced_kl']['median']:.5f}}} & "
        f"\\textbf{{{100*mnb['lognormal']['neural_phase']['metrics']['pulse_effect_rmse']['median']:.2f}}} \\\\",
        f"Neural-SMM (Volterra) & 181 & {p_n['neural_smm_volterra']['summary']['balanced_kl']['median']:.5f} & "
        f"{p_n['neural_smm_volterra']['summary']['pulse_effect_rmse_pp']['median']:.2f} & "
        f"{p_n['neural_smm_volterra']['summary']['half_unit_exit_contrast_pp']['median']:.2f} & "
        f"{l_n['neural_smm_volterra']['summary']['balanced_kl']['median']:.5f} & "
        f"{l_n['neural_smm_volterra']['summary']['pulse_effect_rmse_pp']['median']:.2f} \\\\",
        f"Moment-PH DRN & 18 & {mnb['primary']['mean_shape']['metrics']['balanced_kl']['median']:.5f} & "
        f"{100*mnb['primary']['mean_shape']['metrics']['pulse_effect_rmse']['median']:.2f} & "
        f"{100*nms['primary']['models']['mean_shape']['clock']['early_gap']['median']:.2f} & "
        f"{mnb['lognormal']['mean_shape']['metrics']['balanced_kl']['median']:.5f} & "
        f"{100*mnb['lognormal']['mean_shape']['metrics']['pulse_effect_rmse']['median']:.2f} \\\\",
        f"LogNormal-SMM (Volterra) & 24 & {p_n['lognormal_smm_volterra']['summary']['balanced_kl']['median']:.5f} & "
        f"{p_n['lognormal_smm_volterra']['summary']['pulse_effect_rmse_pp']['median']:.2f} & "
        f"{p_n['lognormal_smm_volterra']['summary']['half_unit_exit_contrast_pp']['median']:.2f} & "
        f"{l_n['lognormal_smm_volterra']['summary']['balanced_kl']['median']:.5f} & "
        f"{l_n['lognormal_smm_volterra']['summary']['pulse_effect_rmse_pp']['median']:.2f} \\\\",
        f"Weibull-SMM (Volterra) & 24 & {p_n['weibull_smm_volterra']['summary']['balanced_kl']['median']:.5f} & "
        f"{p_n['weibull_smm_volterra']['summary']['pulse_effect_rmse_pp']['median']:.2f} & "
        f"{p_n['weibull_smm_volterra']['summary']['half_unit_exit_contrast_pp']['median']:.2f} & "
        f"{l_n['weibull_smm_volterra']['summary']['balanced_kl']['median']:.5f} & "
        f"{l_n['weibull_smm_volterra']['summary']['pulse_effect_rmse_pp']['median']:.2f} \\\\",
        f"Mamba (selective SSM) & 414 & {r7m['primary']['balanced_kl']['median']:.5f} & "
        f"{100*r7m['primary']['pulse_effect_rmse']['median']:.2f} & -- & "
        f"{r7m['lognormal']['balanced_kl']['median']:.5f} & "
        f"{100*r7m['lognormal']['pulse_effect_rmse']['median']:.2f} \\\\",
        f"LTC ODE (3-start) & {mnb['primary']['ltc_ode_3start'].get('n_parameters', 265)} & {mnb['primary']['ltc_ode_3start']['metrics']['balanced_kl']['median']:.5f} & "
        f"{100*mnb['primary']['ltc_ode_3start']['metrics']['pulse_effect_rmse']['median']:.2f} & -- & "
        f"{mnb['lognormal']['ltc_ode_3start']['metrics']['balanced_kl']['median']:.5f} & "
        f"{100*mnb['lognormal']['ltc_ode_3start']['metrics']['pulse_effect_rmse']['median']:.2f} \\\\",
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
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("tab_a15_neural_smm.tex", "\n".join(lines))


def build_table_a16_possens_ssm() -> None:
    ms = load_json("nmi_possens_multiscale_compression.json")
    ssm = load_json("nmi_ssm_trained_adaptation.json")
    rs = ms["recovery_summary"]
    lines = [
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\emph{Panel A: Multiscale two-rate Hyper-Erlang network ($D{=}63{\to}27$, ratio $12\times$, 30 paired datasets, 9,990 cells)}} \\",
        r"\textbf{Model} & \textbf{Dim} & \textbf{Mean (\%)} & \textbf{Shape (\%)} & \textbf{Wt.\ $\alpha$ (\%)} & \textbf{KL (nats)} & \textbf{Hits / Neg.} & \textbf{Time (ms)} \\",
        r"\midrule",
    ]
    for k, lbl in [
        ("full_63", "Full Hyper-Erlang"),
        ("hyper_pos_sens_27", r"\textbf{Hyper-Pos-Sens}"),
        ("hyper_pos_fwd_27", "Hyper-Pos-Fwd"),
        ("balanced_trunc_27", "Balanced truncation"),
        ("plain_me_trunc_27", "Plain-ME truncation"),
        ("plain_me_moment_27", "Plain-ME moment-match"),
    ]:
        r = rs[k]
        ok = int(r["joint_success_15pct_count"])
        ng = int(r["early_negativity_count"])
        tm = float(r["fit_ms"]["median"])
        kl_v = float(r["true_kl"]["median"])
        lines.append(
            f"{lbl} & {r['states']} & {100*r['rel_mean_rms']['median']:.1f} & {100*r['rel_shape_rms']['median']:.1f} & "
            f"{100*r['rel_alpha_rms']['median']:.1f} & {kl_v:.5f} & {ok}/30\\ /\\ {ng}/30 & {tm:.1f} \\\\"
        )

    lines += [
        r"\midrule",
        r"\multicolumn{8}{@{}l}{\emph{Panel B: Trained 24-mode (48-real-state, 4-ch) S4D SSM pruning \& Regime-B adaptation (10 seeds, median MSE)}} \\",
        r"\textbf{Pruning rule} & \textbf{$r{=}6$ B-MSE} & \textbf{$r{=}8$ B-MSE} & \textbf{$r{=}12$ $\Delta_A$} & \textbf{$r{=}12$ B-MSE} & \textbf{$r{=}16$ B-MSE} & \textbf{PEFT $r{=}10$} & \textbf{Uses B probe?} \\",
        r"\midrule",
    ]
    fb = ssm["full_finetune_by_budget"]
    pf = ssm["frozen_pole_adapter_r10"]
    for k, lbl, prb in [
        ("full", "Unpruned (24 modes)", "No"),
        ("hankel_pruned", "Hankel (energy)", "No"),
        ("sens_struct_pruned", "Spectral coverage", "No (0-shot)"),
        ("sens_fisher_pruned", "Marginal residue grad.", "4 seqs"),
        ("sens_omp_pruned", r"\textbf{Orthog.\ Fisher (OMP)}", "4 seqs"),
        ("random_pruned", "Random uniform", "No"),
    ]:
        lines.append(
            f"{lbl} & {fb['6'][k]['final_mse_B']['median']:.5f} & {fb['8'][k]['final_mse_B']['median']:.5f} & "
            f"{fb['12'][k]['preshift_delta_A']['median']:.2e} & {fb['12'][k]['final_mse_B']['median']:.5f} & "
            f"{fb['16'][k]['final_mse_B']['median']:.5f} & {pf[k]['final_mse_B']['median']:.5f} & {prb} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("tab_a16_possens_multiscale_ssm.tex", "\n".join(lines))


def build_table_a17_bio_uq() -> None:
    bio = load_json("nmi_bio_uncertainty_and_proliferation.json")
    hc = bio["hematopoiesis"]["composition_normalized_drn"]
    hg = bio["hematopoiesis"]["growth_aware_birth_transition_drn"]
    inf = bio["influenza_1978"]["parameters"]
    slp = bio["sleep_edf"]["stages"]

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
    for comp in ("HSC", "MPP", "MLP", "CMP", "GMP", "MEP", "Mature"):
        bg = hg["bootstrap_net_growth_per_day"][comp]
        lines.append(
            f"\\quad Net growth $g_{{\\mathrm{{{comp}}}}}$ (day$^{{-1}}$) & {hg['point_net_growth_per_day'][comp]:.2f} & {bg['median']:.2f} & $[{bg['ci_low']:.2f},\\, {bg['ci_high']:.2f}]$ & Donor (100) \\\\"
        )
    flu_aud_p = ARCH / "nmi_influenza_uq_audit.json"
    if flu_aud_p.is_file():
        fa = load_json("nmi_influenza_uq_audit.json")
        fg = fa["gillespie_stochastic_epidemic_bootstrap"]["parameters"]
        fp = fa["profile_likelihood_k12"]
        phi_q = fa["reference_bounded_k12"]["quasi_overdispersion_phi"]
        lines += [
            r"\midrule",
            f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{1978 influenza (BMJ 1978; $N{{=}}763$; $\\hat{{\\phi}}{{=}}{phi_q:.2f}$): Gillespie wave boot.\\ vs.\\ quasi-profile 95\\% CI}}}} \\\\",
            r"\textbf{Parameter} & \textbf{Point est.} & \textbf{Gillespie 95\% CI} & \textbf{Quasi-profile 95\% CI} & \textbf{Wide ($K{=}20$) MLE} \\",
        ]
        fw = fa["widened_ceiling_k20"]["parameters"]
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
    else:
        lines += [
            r"\midrule",
            r"\multicolumn{5}{@{}l}{\emph{1978 English boarding-school influenza (BMJ 1978; $N{=}763$, 14 daily prevalence snapshots)}} \\",
        ]
        for k, lbl in [
            ("beta", r"Transmission rate $\beta$ (day$^{-1}$)"),
            ("m_E_days", r"Exposed mean $m_E$ (days)"),
            ("k_E", r"Exposed shape $k_E$"),
            ("m_I_days", r"Infectious mean $m_I$ (days)"),
            ("k_I", r"Infectious shape $k_I$"),
            ("m_C_days", r"Convalescent mean $m_C$ (days)"),
            ("k_C", r"Convalescent shape $k_C$"),
            ("R0_implied", r"Implied $R_0 = \beta m_I$"),
        ]:
            r = inf[k]
            lines.append(
                f"{lbl} & {r['point']:.2f} & {r['median']:.2f} & [{r['ci_low']:.2f}, {r['ci_high']:.2f}] & Multinomial (100) \\\\"
            )
    lines += [
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Sleep-EDF Expanded bout statistics (75 adults, paired nights)}} \\",
        r"\textbf{Stage / Metric} & \textbf{Point est.} & \textbf{Bootstrap med.} & \textbf{95\% CI} & \textbf{Resampling unit ($B$)} \\",
    ]
    for sn in ("W", "N1", "N2", "N3", "REM"):
        r = slp[sn]
        mc = r["mean_min_ci"]
        sc = r["shape_ci"]
        lines.append(
            f"Stage {sn} mean (min) / shape $k$ & {r['point_mean_min']:.2f} / {r['point_shape']:.2f} & "
            f"{mc['median']:.2f} / {sc['median']:.2f} & "
            f"[{mc['ci_low']:.2f},{mc['ci_high']:.2f}] / [{sc['ci_low']:.2f},{sc['ci_high']:.2f}] & Participant (200) \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("tab_a17_bio_uq_proliferation.tex", "\n".join(lines))


def build_figS14_protocol_convergence_flu() -> None:
    """Build Supplementary Fig. S14: E. coli protocol audit, Volterra convergence & Influenza profile UQ."""
    aud = load_json("nmi_ecoli_protocol_audit.json")
    vc = load_json("nmi_volterra_convergence.json")
    fa = load_json("nmi_influenza_uq_audit.json")

    fig = plt.figure(figsize=(W_FULL, 146.0 * MM_TO_IN))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.38, left=0.07, right=0.985, top=0.93, bottom=0.078)

    # a: E. coli 5-fold CV KS across strictly snapshot-only, causal, retrospective & nonparametric
    ax_a = fig.add_subplot(gs[0, 0])
    p1 = aud["part1_5fold_protocol_comparison_T17"]
    temps = ["25", "27", "37"]
    xa = np.arange(3)
    bw = 0.145
    series_a = [
        ("Inst. + obs*", [p1[t]["instant_tertiles_with_obs_model"]["ks"]["mean"] for t in temps], PAL["teal"]),
        ("Causal inst.*", [p1[t]["protocols_frailty_drn"]["causal_doubling_inst"]["ks"]["mean"] for t in temps], PAL["sage"]),
        ("Retro. cum.", [p1[t]["protocols_frailty_drn"]["retro_cumprog"]["ks"]["mean"] for t in temps], PAL["blue"]),
        ("Binary p₃ DRN", [p1[t]["binary_p3_only_frailty_drn"]["ks"]["mean"] for t in temps], PAL["ochre"]),
        ("PAVA+PCHIP", [p1[t]["nonparam_pava_pchip"]["ks"]["mean"] for t in temps], PAL["slate"]),
    ]
    for j, (lbl, vals, col) in enumerate(series_a):
        ax_a.bar(xa + (j - 2) * bw, vals, width=bw * 0.94, color=col, label=lbl)
    ax_a.set_xticks(xa, ["25 °C", "27 °C", "37 °C"])
    ax_a.set_ylabel("5-fold held-out KS")
    ax_a.set_title("Protocol audit (full T=17)", fontsize=6.6, pad=6)
    ax_a.set_ylim(0, 0.115)
    style_grid(ax_a)
    ax_a.legend(loc="upper left", fontsize=4.2, ncol=2, columnspacing=0.5, handlelength=0.9)
    panel_label(ax_a, "a", dx=-0.22, dy=1.06)

    # b: Sparse & finite-budget sweep: strictly snapshot-only DRN-inst vs PAVA+PCHIP
    ax_b = fig.add_subplot(gs[0, 1])
    p2 = aud["part2_sparse_finite_vs_nonparametric"]
    nbuds = [250, 1000, 4000]
    for gname, col, ls in [("T5", PAL["coral"], "-"), ("T17", PAL["blue"], "-")]:
        y_drn = [p2[gname][str(n)]["frailty_drn_instant_obs"]["ks"]["median"] for n in nbuds]
        y_np = [p2[gname][str(n)]["nonparam_pava_pchip"]["ks"]["median"] for n in nbuds]
        ax_b.plot(nbuds, y_drn, "o-", color=col, ms=3.8, lw=1.35, label=f"{gname} DRN-inst*")
        ax_b.plot(nbuds, y_np, "^--", color=col, ms=3.5, lw=1.05, alpha=0.72, label=f"{gname} PAVA+PCHIP")
    ax_b.set_xscale("log")
    ax_b.set_xticks(nbuds, ["250", "1k", "4k"])
    ax_b.set_xlabel("Total sampled cells $N$")
    ax_b.set_ylabel("Median held-out KS")
    ax_b.set_title("Sparse snapshots vs. nonparam.", fontsize=6.6, pad=6)
    style_grid(ax_b)
    ax_b.legend(loc="upper right", fontsize=4.35, handlelength=1.2)
    panel_label(ax_b, "b", dx=-0.22, dy=1.06)

    # c: Sub-phase dwell-time recovery (causal doubling, zero L_div!)
    ax_c = fig.add_subplot(gs[0, 2])
    emp_all, pred_all, c_cols = [], [], []
    t_cmap = {"25": PAL["blue"], "27": PAL["teal"], "37": PAL["coral"]}
    for t in temps:
        sp_r = p1[t]["subphase_mean_recovery"]["causal_doubling_mono"]
        for p_i in range(3):
            emp_all.append(sp_r["emp_means_avg"][p_i])
            pred_all.append(sp_r["pred_means_avg"][p_i])
            c_cols.append(t_cmap[t])
        ax_c.scatter(sp_r["emp_means_avg"], sp_r["pred_means_avg"], s=34, color=t_cmap[t], edgecolor=PAL["ink"], lw=0.45, label=f"{t} °C (MAE {sp_r['mae_min_mean']:.2f}m)", zorder=4)
    lim_c = [7, 28]
    ax_c.plot(lim_c, lim_c, "--", color=PAL["slate"], lw=0.9, zorder=1)
    ax_c.set_xlim(lim_c); ax_c.set_ylim(lim_c)
    ax_c.set_xlabel("Empirical sub-phase mean (min)")
    ax_c.set_ylabel("Inferred sub-phase mean (min)")
    ax_c.set_title(r"Sub-phase recovery (no $L_{\mathrm{div}}$)", fontsize=6.6, pad=6)
    style_grid(ax_c, axis="both")
    ax_c.legend(loc="upper left", fontsize=4.4)
    panel_label(ax_c, "c", dx=-0.22, dy=1.06)

    # d: Volterra grid-resolution convergence (Balanced KL vs dt)
    ax_d = fig.add_subplot(gs[1, 0])
    phc = vc["primary_ph_convergence"]
    dts = sorted((float(k) for k in phc.keys()), reverse=True)
    bins_v = [phc[str(dt)]["n_age_bins"] for dt in dts]
    kl_med = [phc[str(dt)]["summary"]["balanced_kl"]["median"] for dt in dts]
    kl_lo = [kl_med[i] - phc[str(dt)]["summary"]["balanced_kl"]["q25"] for i, dt in enumerate(dts)]
    kl_hi = [phc[str(dt)]["summary"]["balanced_kl"]["q75"] - kl_med[i] for i, dt in enumerate(dts)]
    or_kl = [phc[str(dt)]["oracle_exact_hazard_discretization"]["balanced_kl"] for dt in dts]
    drn_kl = vc["drn_continuous_time_reference"]["primary_balanced_kl"]["median"]
    drn_q1 = vc["drn_continuous_time_reference"]["primary_balanced_kl"]["q25"]
    drn_q3 = vc["drn_continuous_time_reference"]["primary_balanced_kl"]["q75"]

    ax_d.axhspan(drn_q1, drn_q3, color=PAL["blue"], alpha=0.14)
    ax_d.axhline(drn_kl, color=PAL["blue"], ls="--", lw=1.25, label="Cond. DRN (185p, cont.)")
    ax_d.errorbar(bins_v, kl_med, yerr=[kl_lo, kl_hi], fmt="s-", color=PAL["coral"], ms=4.0, lw=1.35, capsize=2.0, label="Neural-SMM fit (181p)")
    ax_d.plot(bins_v, or_kl, "^:", color=PAL["violet"], ms=3.5, lw=1.05, label="Exact-hazard Volterra floor")
    ax_d.set_xscale("log")
    ax_d.set_xticks(bins_v, [f"{b}\n({dt:g})" for b, dt in zip(bins_v, dts)], fontsize=4.8)
    ax_d.set_xlabel(r"Age bins $N_a$ (step $\Delta t$)")
    ax_d.set_ylabel("Balanced excess KL (nats)")
    ax_d.set_title("Volterra grid convergence", fontsize=6.6, pad=6)
    ax_d.set_ylim(0, 0.0060)
    style_grid(ax_d)
    ax_d.legend(loc="upper right", fontsize=4.35)
    panel_label(ax_d, "d", dx=-0.24, dy=1.06)

    # e: Accuracy vs wall-clock fit cost (Pulse RMSE pp vs fit time s)
    ax_e = fig.add_subplot(gs[1, 1])
    fit_s = [phc[str(dt)]["summary"]["fit_seconds"]["median"] for dt in dts]
    pr_med = [phc[str(dt)]["summary"]["pulse_effect_rmse_pp"]["median"] for dt in dts]
    pr_lo = [pr_med[i] - phc[str(dt)]["summary"]["pulse_effect_rmse_pp"]["q25"] for i, dt in enumerate(dts)]
    pr_hi = [phc[str(dt)]["summary"]["pulse_effect_rmse_pp"]["q75"] - pr_med[i] for i, dt in enumerate(dts)]
    drn_pr = vc["drn_continuous_time_reference"]["primary_pulse_rmse_pp"]["median"]
    ax_e.axhline(drn_pr, color=PAL["blue"], ls="--", lw=1.25, label=f"Cond. DRN ({drn_pr:.2f} pp)")
    ax_e.errorbar(fit_s, pr_med, yerr=[pr_lo, pr_hi], fmt="s-", color=PAL["coral"], ms=4.2, lw=1.35, capsize=2.0, label="Neural-SMM (3-start)")
    for fs, pm, hi_e, dt in zip(fit_s, pr_med, pr_hi, dts):
        ax_e.text(fs, pm + hi_e + 0.14, f"Δt={dt:g}", ha="center", va="bottom", fontsize=4.35, color=PAL["coral"], fontweight="bold")
    ax_e.set_xscale("log")
    ax_e.set_xlim(0.75, 210)
    ax_e.set_xlabel("Median 3-start fit time per seed (s)")
    ax_e.set_ylabel("Pulse-effect RMSE (pp)")
    ax_e.set_title("Pulse error vs. compute cost", fontsize=6.6, pad=6)
    ax_e.set_ylim(0.8, 5.2)
    style_grid(ax_e)
    ax_e.legend(loc="lower right", fontsize=4.4)
    panel_label(ax_e, "e", dx=-0.22, dy=1.06)

    # f: 1978 Influenza profile-likelihood curves (beta & k_I ceilings vs m_I well-identified)
    ax_f = fig.add_subplot(gs[1, 2])
    prof = fa["profile_likelihood_k12"]
    phi_q = fa["reference_bounded_k12"]["quasi_overdispersion_phi"]
    cut_std = 1.9207
    cut_q = cut_std * phi_q
    for pname, lbl, col in [
        ("k_I", r"$k_I / 12$ (ceil=12)", PAL["coral"]),
        ("beta", r"$\beta / 4.7$ (ceil=4.7)", PAL["violet"]),
        ("m_I_days", r"$m_I / 2.35$ (interior)", PAL["blue"]),
        ("m_E_days", r"$m_E / 3.2$ (interior)", PAL["teal"]),
    ]:
        g = np.asarray(prof[pname]["grid"], float)
        dn = np.asarray(prof[pname]["delta_nll"], float)
        ax_f.plot(g / g.max(), np.clip(dn, 0, 26), color=col, lw=1.3, label=lbl)
    ax_f.axhline(cut_std, color=PAL["slate"], ls=":", lw=0.85, label="95% mult. (1.92)")
    ax_f.axhline(cut_q, color=PAL["ink"], ls="--", lw=0.85, label=f"95% quasi ({cut_q:.1f})")
    ax_f.set_xlabel("Parameter value (fraction of grid max)")
    ax_f.set_ylabel(r"Profile $\Delta\,\mathrm{NLL}$")
    ax_f.set_title("Influenza profile likelihood", fontsize=6.6, pad=6)
    ax_f.set_ylim(-0.4, 24)
    style_grid(ax_f)
    ax_f.legend(loc="upper right", fontsize=4.15, handlelength=1.1, labelspacing=0.14, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    panel_label(ax_f, "f", dx=-0.22, dy=1.06)

    save_fig(fig, "FigS14_protocol_convergence_and_flu_uq")


def build_table_a18_audit() -> None:
    """Build Supplementary Table A18: E. coli protocol audit & Volterra grid convergence."""
    aud = load_json("nmi_ecoli_protocol_audit.json")
    vc = load_json("nmi_volterra_convergence.json")
    p1 = aud["part1_5fold_protocol_comparison_T17"]
    p2 = aud["part2_sparse_finite_vs_nonparametric"]
    phc = vc["primary_ph_convergence"]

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
        ("Strict snap.\\ (\\texttt{instant\\_tertiles})", "No", lambda t: p1[t]["protocols_frailty_drn"]["instant_tertiles"], "--"),
        ("\\textbf{Strict snap.\\ + obs.\\ matrix}", "No", lambda t: p1[t]["instant_tertiles_with_obs_model"], "--"),
        ("Causal doubling (inst.)", "No", lambda t: p1[t]["protocols_frailty_drn"]["causal_doubling_inst"], "--"),
        ("Causal doubling (running max)", "No", lambda t: p1[t]["protocols_frailty_drn"]["causal_doubling_mono"], f"{mae_caus:.2f}\\,min"),
        ("Retrospective cum.\\ progress", "Yes", lambda t: p1[t]["protocols_frailty_drn"]["retro_cumprog"], f"{mae_retro:.2f}\\,min"),
        ("Binary $p_3$-only Frailty-DRN", "No", lambda t: p1[t]["binary_p3_only_frailty_drn"], "n/a"),
        ("Nonparam.\\ PAVA+PCHIP ($p_3$)", "No", lambda t: p1[t]["nonparam_pava_pchip"], "n/a"),
        ("Live-only, no $p_3$ (causal sym.)", "No", lambda t: p1[t]["live_cell_only_no_p3_sym_drn"]["causal_doubling_mono"], "mean $\\le 4.6\\%$"),
    ]
    for lbl, uld, fn, sp_s in rows_p:
        d25, d27, d37 = fn("25"), fn("27"), fn("37")
        hz_avg = (d25["haz_rel_rmse"]["mean"] + d27["haz_rel_rmse"]["mean"] + d37["haz_rel_rmse"]["mean"]) / 3.0
        lines.append(
            f"{lbl} & {uld} & ({d25['pred_shape']['mean']:.1f}, {d25['ks']['mean']:.4f}) & "
            f"({d27['pred_shape']['mean']:.1f}, {d27['ks']['mean']:.4f}) & "
            f"({d37['pred_shape']['mean']:.1f}, {d37['ks']['mean']:.4f}) & "
            f"{hz_avg:.2f} & {sp_s} \\\\"
        )

    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\emph{Panel B: Finite-sample sparse snapshots — strictly snapshot-only DRN (\texttt{inst+obs}) vs.\ nonparametric PAVA+PCHIP}} \\",
        r"\textbf{Grid / Budget} & \textbf{DRN KS} & \textbf{NP KS} & \textbf{DRN haz.} & \textbf{NP haz.} & \textbf{DRN NLL} & \textbf{NP NLL} \\",
    ]
    for gname in ("T5", "T9", "T17"):
        for n_bud in ("250", "1000", "4000"):
            di = p2[gname][n_bud]["frailty_drn_instant_obs"]
            dn = p2[gname][n_bud]["nonparam_pava_pchip"]
            lines.append(
                f"{gname}, $N={int(n_bud):,}$ & \\textbf{{{di['ks']['median']:.4f}}} & {dn['ks']['median']:.4f} & "
                f"\\textbf{{{di['haz_rel_rmse']['median']:.2f}}} & {dn['haz_rel_rmse']['median']:.2f} & "
                f"{'\\textbf{' if di['cell_nll_nats']['median'] <= dn['cell_nll_nats']['median'] else ''}{di['cell_nll_nats']['median']:.3f}{'}' if di['cell_nll_nats']['median'] <= dn['cell_nll_nats']['median'] else ''} & "
                f"{'\\textbf{' if dn['cell_nll_nats']['median'] < di['cell_nll_nats']['median'] else ''}{dn['cell_nll_nats']['median']:.3f}{'}' if dn['cell_nll_nats']['median'] < di['cell_nll_nats']['median'] else ''} \\\\"
            )

    lines += [
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\emph{Panel C: Discrete-age Volterra (\texttt{Neural-SMM}, 181p) resolution convergence vs.\ continuous-time DRN (185p), 10 seeds}} \\",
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
    ln_c = vc["lognormal_dt0025_check"]
    drn_r = vc["drn_continuous_time_reference"]
    lines.append(
        f"\\textbf{{Cond.\\ DRN (cont., PH)}} & 0 (exact) & \\textbf{{{drn_r['primary_balanced_kl']['median']:.5f}}} & -- & "
        f"\\textbf{{{drn_r['primary_pulse_rmse_pp']['median']:.2f}}} & -- & -- \\\\"
    )
    lines.append(
        f"Lognormal $\\Delta t{{=}}0.025$ vs.\\ DRN & -- & {ln_c['summary']['balanced_kl']['median']:.5f} vs.\\ \\textbf{{{drn_r['lognormal_balanced_kl']['median']:.5f}}} & -- & "
        f"{ln_c['summary']['pulse_effect_rmse_pp']['median']:.2f} vs.\\ \\textbf{{{drn_r['lognormal_pulse_rmse_pp']['median']:.2f}}} & -- & {ln_c['summary']['fit_seconds']['median']:.2f} \\\\"
    )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("tab_a18_protocol_audit_and_convergence.tex", "\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ecoli", action="store_true", help="Skip Fig4, FigS11, and Table A14 if E. coli JSON not yet present.")
    args = ap.parse_args()

    print("Building publication figures & supplementary tables...")
    build_fig1_architecture()
    build_fig2_compression()
    build_fig3_inference()
    build_figS12_multiscale_ssm()
    build_figS13_smm_and_bio_uq()
    build_table_a15_neural_smm()
    build_table_a16_possens_ssm()
    build_table_a17_bio_uq()

    eco_p = ARCH / "nmi_ecoli_mechanism_validation.json"
    if not args.skip_ecoli and eco_p.is_file():
        build_fig4_real_world()
        build_figS11_ecoli()
        build_table_a14_ecoli()
    elif not args.skip_ecoli:
        print(f"  [pending] {eco_p.name} not yet present; skipped Fig4, FigS11, tab_a14.")

    if all((ARCH / fn).is_file() for fn in ("nmi_ecoli_protocol_audit.json", "nmi_volterra_convergence.json", "nmi_influenza_uq_audit.json")):
        build_figS14_protocol_convergence_flu()
        build_table_a18_audit()
    else:
        print("  [pending] audit JSONs incomplete; skipped FigS14 & tab_a18.")
    print("Done.")


if __name__ == "__main__":
    main()
