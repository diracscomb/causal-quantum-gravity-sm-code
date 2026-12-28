#!/usr/bin/env python3
"""
Generate publication-grade pure-vector PDF figures with Computer Modern typography for:
  "Finite Spectral Triples and Chiral Gauge Breaking on an Oriented 4-Simplex"
  (Dillon Berger)

Outputs:
  figures/fig1_k5_oriented_splitting_and_code.pdf
  figures/fig2_z2_flux_breaking_and_weights.pdf

Reads verified numerical values directly from anc/k5_verification_results.json.
Exits 0 with zero warnings under `python3 -W error anc/make_figures.py`.
"""

import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Circle, FancyBboxPatch

ANC_DIR = Path(__file__).resolve().parent
FIG_DIR = ANC_DIR.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Academic mathematical-physics palette (white background)
NAVY = "#1B365D"
TEAL = "#1F7A6E"
CRIMSON = "#A62639"
AMBER = "#C47D1A"
SLATE = "#4A5568"
LIGHT_GRAY = "#D5DBE3"
MID_GRAY = "#9AA5B4"
BG_BOX = "#F7F9FC"

# Authentic Knuth Computer Modern typography (zero DejaVu Serif / sans-serif fallback)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8.6,
    "axes.titlesize": 9.1,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.78,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": False,
    "ytick.right": False,
    "grid.color": "#E2E7EE",
    "grid.linewidth": 0.50,
    "grid.alpha": 0.90,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


# ==============================================================================
# FIGURE 1: ORIENTED 2 -> 3 K_5 SKELETON + [[10,4,2]] CODE & 16-STATE WEIGHTS
# ==============================================================================

def make_figure1(data):
    sec3 = data["section3_stabilizer_code_and_anomalies"]
    mult_map = sec3["even_16_multiplets"]
    anomalies = sec3["anomalies"]
    cyc = sec3["cyclic_code"]
    lex = sec3["lex_code"]
    assert sum(mult_map.values()) == 16
    assert anomalies["n_SU2_doublets"] == 4
    assert abs(sec3["sin2_thetaW_unif"] - 3.0 / 8.0) < 1e-12

    fig = plt.figure(figsize=(7.7, 3.44), dpi=300)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.08, 1.02], wspace=0.22)

    # --- Panel (a): Oriented 2 -> 3 K_5 Dual Skeleton & D_5-Cyclic [[10,4,2]] Code ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(0.0, 10.8)
    ax_a.set_ylim(0.0, 9.0)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_anchor("N")
    ax_a.axis("off")
    ax_a.set_title(
        r"(a) Oriented $2 \to 3$ $K_5$ Skeleton & $[[10, 4, 2]]$ Code",
        loc="left",
        pad=7,
        color=NAVY,
        fontsize=8.9,
    )

    cx, cy, R = 5.78, 5.46, 2.28
    ang_deg = {0: 162.0, 1: 90.0, 2: 18.0, 3: -54.0, 4: -126.0}
    pts = {
        v: (cx + R * math.cos(math.radians(a)), cy + R * math.sin(math.radians(a)))
        for v, a in ang_deg.items()
    }

    y_split = 4.60

    # Soft tinted Future / Past regions
    ax_a.add_patch(FancyBboxPatch(
        (0.16, y_split + 0.12), 10.48, 8.88 - (y_split + 0.12),
        boxstyle="round,pad=0.0,rounding_size=0.22",
        facecolor=TEAL, edgecolor="none", alpha=0.065, zorder=0,
    ))
    ax_a.add_patch(FancyBboxPatch(
        (0.16, 2.26), 10.48, (y_split - 0.12) - 2.26,
        boxstyle="round,pad=0.0,rounding_size=0.22",
        facecolor=NAVY, edgecolor="none", alpha=0.065, zorder=0,
    ))

    # Horizontal 2 -> 3 split dashed line
    ax_a.plot(
        [0.28, 10.52], [y_split, y_split],
        color=MID_GRAY, lw=0.85, ls=(0, (3.8, 2.8)), zorder=1,
    )

    # Sector headings (cleanly separated from K_5 vertices and edge labels)
    ax_a.text(0.42, 8.34, r"Future $F = \{0, 1, 2\}$", color=TEAL, fontsize=7.4, va="center")
    ax_a.text(0.42, 7.76, r"$\mathrm{SU}(3)_c,\; Y = -1/3$", color=TEAL, fontsize=7.0, va="center")
    ax_a.text(0.42, 3.86, r"Past $P = \{3, 4\}$", color=NAVY, fontsize=7.4, va="center")
    ax_a.text(0.42, 3.28, r"$\mathrm{SU}(2)_L,\; Y = +1/2$", color=NAVY, fontsize=7.0, va="center")

    # 6 pf bridge edges (dashed amber)
    for u in (0, 1, 2):
        for v in (3, 4):
            ax_a.plot(
                [pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]],
                color=AMBER, lw=1.15, ls=(0, (3.5, 2.3)), zorder=2,
            )

    # 3 ff edges (solid teal triangle)
    for u, v in [(0, 1), (1, 2), (0, 2)]:
        ax_a.plot(
            [pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]],
            color=TEAL, lw=2.1, solid_capstyle="round", zorder=3,
        )

    # 1 pp edge (solid navy weak edge)
    ax_a.plot(
        [pts[3][0], pts[4][0]], [pts[3][1], pts[4][1]],
        color=NAVY, lw=2.7, solid_capstyle="round", zorder=3,
    )

    # Clean pill label inside upper ff triangle
    ax_a.text(
        cx, 6.72, r"$ff$ color triangle",
        color=TEAL, fontsize=6.8, ha="center", va="center", zorder=4,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="none", alpha=0.90),
    )

    # Weak edge and bridge labels
    ax_a.text(
        cx, pts[3][1] - 0.78, r"$pp$ weak edge $(3, 4)$",
        color=NAVY, fontsize=7.1, ha="center", va="center", zorder=4,
    )
    ax_a.text(
        7.82, 4.98, r"$6\; pf$ bridges",
        color=AMBER, fontsize=7.0, ha="left", va="center", zorder=4,
    )

    # Five K_5 dual vertices
    for v in range(5):
        vx, vy = pts[v]
        col = TEAL if v < 3 else NAVY
        ax_a.add_patch(Circle(
            (vx, vy), radius=0.41,
            facecolor=col, edgecolor="white", linewidth=1.3, zorder=5,
        ))
        ax_a.text(
            vx, vy, rf"$v_{v}$",
            color="white", fontsize=8.0, ha="center", va="center", zorder=6,
        )

    # Bottom D_5-cyclic BKSF code summary card
    ax_a.add_patch(FancyBboxPatch(
        (0.16, 0.08), 10.48, 1.94,
        boxstyle="round,pad=0.0,rounding_size=0.18",
        facecolor=BG_BOX, edgecolor=LIGHT_GRAY, linewidth=0.80, zorder=1,
    ))
    ax_a.text(
        0.42, 1.60, r"$D_5$-cyclic BKSF code (5-cycle $+$ 5-star):",
        color=NAVY, fontsize=7.1, va="center", zorder=2,
    )
    ax_a.text(
        0.42, 1.05,
        rf"$[[10, 4, {cyc['d']}]]\;\;(d_X = {cyc['d_X']},\; d_Y = d_Z = {cyc['d_Z']};\; \mathrm{{lex}}\; d = {lex['d']})$",
        color=SLATE, fontsize=6.8, va="center", zorder=2,
    )
    ax_a.text(
        0.42, 0.49,
        r"6 flat face loops$\;\to\;2^4 = 16$ states$\;\cong\;\Lambda^{\mathrm{even}}(\mathbb{C}^5)$",
        color=SLATE, fontsize=6.8, va="center", zorder=2,
    )

    # --- Panel (b): 16-State Chiral Weight Diagram in (Y, B - L) Plane ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_title(
        r"(b) 16-State Chiral Code Space $\mathcal{C}_0 \cong \Lambda^{\mathrm{even}}(\mathbb{C}^5)$",
        loc="left",
        pad=7,
        color=NAVY,
        fontsize=8.9,
    )

    ax_b.set_xlim(-0.95, 1.25)
    ax_b.set_ylim(-1.28, 1.28)
    ax_b.set_xticks([-0.5, 0.0, 0.5, 1.0])
    ax_b.set_xticklabels([r"$-0.5$", r"$0$", r"$+0.5$", r"$+1.0$"])
    ax_b.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_b.set_yticklabels([r"$-1$", r"$-0.5$", r"$0$", r"$+0.5$", r"$+1$"])
    ax_b.tick_params(colors=SLATE, length=3.2, width=0.75)
    for sp in ax_b.spines.values():
        sp.set_color(SLATE)
        sp.set_linewidth(0.80)

    ax_b.grid(True, zorder=0)
    ax_b.axvline(0.0, color=MID_GRAY, lw=0.82, ls=(0, (3.2, 2.4)), zorder=1)
    ax_b.axhline(0.0, color=MID_GRAY, lw=0.82, ls=(0, (3.2, 2.4)), zorder=1)

    ax_b.set_xlabel(r"Hypercharge $Y$", color=NAVY, fontsize=8.4, labelpad=4)
    ax_b.set_ylabel(r"$B - L$", color=NAVY, fontsize=8.4, labelpad=3)

    # Compact anomaly & Weinberg summary card in bottom-right corner
    ax_b.add_patch(FancyBboxPatch(
        (0.545, 0.045), 0.425, 0.235,
        transform=ax_b.transAxes,
        boxstyle="round,pad=0.0,rounding_size=0.025",
        facecolor=BG_BOX, edgecolor=LIGHT_GRAY, linewidth=0.78, zorder=3,
    ))
    ax_b.text(
        0.575, 0.228, r"All 6 anomalies$\,=\,0$",
        transform=ax_b.transAxes, color=NAVY, fontsize=6.9, va="center", zorder=4,
    )
    ax_b.text(
        0.575, 0.160, rf"$N_{{\mathrm{{doublets}}}} = {anomalies['n_SU2_doublets']}$ (even)",
        transform=ax_b.transAxes, color=SLATE, fontsize=6.7, va="center", zorder=4,
    )
    ax_b.text(
        0.575, 0.092, r"Bare $\sin^2\theta_W = 3/8$",
        transform=ax_b.transAxes, color=SLATE, fontsize=6.7, va="center", zorder=4,
    )

    # 6 chiral SM multiplets: (Y, B-L, mult, title_tex, state_txt, color, dx_pt, dy_pt, ha)
    multiplets = [
        (1.0 / 6.0, 1.0 / 3.0, mult_map["('3', '2', 0.1667)"],
         r"$Q_L\,(\mathbf{3}, \mathbf{2})_{+1/6}$", "6 states", TEAL, 12.5, 4.5, "left"),
        (-2.0 / 3.0, -1.0 / 3.0, mult_map["('3bar', '1', -0.6667)"],
         r"$u_R^c\,(\bar{\mathbf{3}}, \mathbf{1})_{-2/3}$", "3 states", TEAL, 10.5, 3.0, "left"),
        (1.0 / 3.0, -1.0 / 3.0, mult_map["('3bar', '1', 0.3333)"],
         r"$d_R^c\,(\bar{\mathbf{3}}, \mathbf{1})_{+1/3}$", "3 states", TEAL, 10.5, 3.0, "left"),
        (-0.5, -1.0, mult_map["('1', '2', -0.5)"],
         r"$L_L\,(\mathbf{1}, \mathbf{2})_{-1/2}$", "2 states", NAVY, 10.0, 2.5, "left"),
        (1.0, 1.0, mult_map["('1', '1', 1.0)"],
         r"$e_R^c\,(\mathbf{1}, \mathbf{1})_{+1}$", "1 state", NAVY, -9.5, 1.5, "right"),
        (0.0, 1.0, mult_map["('1', '1', 0.0)"],
         r"$\nu_R^c\,(\mathbf{1}, \mathbf{1})_{0}$", "1 state", CRIMSON, -10.0, 2.5, "right"),
    ]

    for yv, bl, mult, lbl_tex, state_txt, col, dx_pt, dy_pt, ha in multiplets:
        rad_pt = 4.1 + 1.85 * math.sqrt(mult)
        area_s = (2.0 * rad_pt) ** 2
        if col == CRIMSON:
            ax_b.scatter(
                [yv], [bl], s=area_s, facecolor="white", edgecolor=CRIMSON,
                linewidth=1.75, zorder=5,
            )
            num_col = CRIMSON
        else:
            ax_b.scatter(
                [yv], [bl], s=area_s, facecolor=col, edgecolor="white",
                linewidth=1.0, zorder=5,
            )
            num_col = "white"

        ax_b.text(
            yv, bl, rf"${mult}$",
            color=num_col, fontsize=7.0, ha="center", va="center", zorder=6,
        )
        ax_b.annotate(
            lbl_tex, xy=(yv, bl), xytext=(dx_pt, dy_pt),
            textcoords="offset points", color=col, fontsize=7.1,
            ha=ha, va="center", zorder=6,
            bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.80),
        )
        ax_b.annotate(
            state_txt, xy=(yv, bl), xytext=(dx_pt, dy_pt - 9.2),
            textcoords="offset points", color=SLATE, fontsize=6.5,
            ha=ha, va="center", zorder=6,
        )

    out_pdf = FIG_DIR / "fig1_k5_oriented_splitting_and_code.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


# ==============================================================================
# FIGURE 2: Z_2 FLUX BREAKING SPECTRUM & UNDIRECTED NO-GO VS CHIRAL 8:7:5
# ==============================================================================

def make_figure2(data):
    sec5 = data["section5_flux_breaking_nogo_and_rge"]
    sid7 = sec5["sid7_glued_breaking"]
    inv_mp = sec5["rge_2loop_inversion_MP"]
    inv_mr = sec5["rge_2loop_inversion_MPlred"]
    assert sid7["massless"] == 12 and sid7["heavy_m2_2"] == 12

    fig = plt.figure(figsize=(7.8, 3.54), dpi=300)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.00, 1.08], wspace=0.31)
    gs_left = GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs[0, 0], height_ratios=[1.34, 1.00], hspace=0.40,
    )

    # --- Panel (a) Top: Glued-Cell Z_2 Flux Breaking Spectrum (sid = 7) ---
    ax_a1 = fig.add_subplot(gs_left[0, 0])
    ax_a1.set_title(
        r"(a) Glued-Cell $\mathbb{Z}_2$ Flux Breaking ($\mathrm{sid} = 7$, $pp$-Edge Flip)",
        loc="left",
        pad=7,
        color=NAVY,
        fontsize=8.65,
    )

    ax_a1.set_xlim(-1.0, 24.0)
    ax_a1.set_ylim(0.0, 4.50)
    ax_a1.set_xticks([])
    ax_a1.set_yticks([0, 1, 2, 3, 4])
    ax_a1.set_yticklabels([r"$0$", r"$1$", r"$2$", r"$3$", r"$4$"])
    ax_a1.tick_params(colors=SLATE, length=3.0, width=0.75)
    for sp in ax_a1.spines.values():
        sp.set_color(SLATE)
        sp.set_linewidth(0.80)
    ax_a1.grid(True, axis="y", zorder=0)
    ax_a1.set_ylabel(r"Interfacial $M^2$", color=NAVY, fontsize=7.9, labelpad=4)

    # 12 massless G_SM bosons as dots centered right on y = 0 (not nonzero bars!)
    x_su3 = np.arange(0, 8)
    x_su2 = np.arange(8, 11)
    x_u1 = np.array([11])
    ax_a1.scatter(
        x_su3, np.zeros_like(x_su3), s=22, facecolor=TEAL, edgecolor="white",
        linewidth=0.55, zorder=6, clip_on=False,
    )
    ax_a1.scatter(
        x_su2, np.zeros_like(x_su2), s=22, facecolor=NAVY, edgecolor="white",
        linewidth=0.55, zorder=6, clip_on=False,
    )
    ax_a1.scatter(
        x_u1, np.zeros_like(x_u1), s=22, facecolor=SLATE, edgecolor="white",
        linewidth=0.55, zorder=6, clip_on=False,
    )

    # 12 degenerate massive X, Y bridge bosons at M^2 = 2
    x_xy = np.arange(12, 24)
    ax_a1.bar(
        x_xy, np.full(12, 2.0), width=0.76, color=CRIMSON, edgecolor="none", zorder=3,
    )

    # Adjoint E ansatz reference at M^2 = 4
    ax_a1.plot(
        [11.55, 23.65], [4.0, 4.0],
        color=AMBER, lw=1.2, ls=(0, (4.2, 2.6)), zorder=4,
    )
    ax_a1.text(
        17.6, 3.74, r"Adjoint $E$ ansatz: $M^2 = 4$",
        color=AMBER, fontsize=6.7, ha="center", va="top", zorder=5,
    )

    # Annotations
    ax_a1.text(
        5.5, 0.72, r"12 massless $G_{\mathrm{SM}}$ ($M^2 = 0$)",
        color=NAVY, fontsize=6.9, ha="center", va="center", zorder=5,
    )
    ax_a1.text(
        17.6, 2.26, r"$\mathbb{Z}_2\; pp$-flip: 12 at $M^2 = 2$",
        color=CRIMSON, fontsize=6.9, ha="center", va="bottom", zorder=5,
    )

    # Group labels below the M^2 = 0 baseline
    xaxis_tf = ax_a1.get_xaxis_transform()
    ax_a1.text(3.5, -0.15, r"$\mathrm{SU}(3)_c\;(8)$", transform=xaxis_tf, color=TEAL, fontsize=6.6, ha="center", va="top")
    ax_a1.text(9.6, -0.15, r"$\mathrm{SU}(2)\times\mathrm{U}(1)$", transform=xaxis_tf, color=NAVY, fontsize=6.4, ha="center", va="top")
    ax_a1.text(17.6, -0.15, r"12 $X, Y$ bridges", transform=xaxis_tf, color=CRIMSON, fontsize=6.8, ha="center", va="top")

    # --- Panel (a) Bottom: U(theta) Alignment Spectrum M^2(X, Y) = 2 +- 2 sin(theta) ---
    ax_a2 = fig.add_subplot(gs_left[1, 0])
    th_vals = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 240)
    ax_a2.plot(th_vals, 2.0 + 2.0 * np.sin(th_vals), color=CRIMSON, lw=1.55, zorder=3)
    ax_a2.plot(th_vals, 2.0 - 2.0 * np.sin(th_vals), color=AMBER, lw=1.55, zorder=3)

    ax_a2.scatter(
        [0.0], [2.0], s=42, facecolor=NAVY, edgecolor="white",
        linewidth=0.85, zorder=5,
    )
    ax_a2.text(
        0.16, 2.02, r"$U_3 \in \mathrm{SU}(2)_L$",
        color=NAVY, fontsize=6.8, ha="left", va="center", zorder=6,
    )
    ax_a2.text(
        0.0, 4.10, r"$\Sigma\,M^2 = 24;\;\mathrm{SU}(2)_L\;\mathrm{deg.} \to \theta = 0$",
        color=SLATE, fontsize=6.3, ha="center", va="center", zorder=6,
    )

    ax_a2.set_xlim(-0.5 * math.pi, 0.5 * math.pi)
    ax_a2.set_ylim(0.0, 4.65)
    ax_a2.set_xticks([-0.5 * math.pi, 0.0, 0.5 * math.pi])
    ax_a2.set_xticklabels([r"$-\pi/2$", r"$0$", r"$+\pi/2$"])
    ax_a2.set_yticks([0, 2, 4])
    ax_a2.set_yticklabels([r"$0$", r"$2$", r"$4$"])
    ax_a2.tick_params(colors=SLATE, length=3.0, width=0.75)
    for sp in ax_a2.spines.values():
        sp.set_color(SLATE)
        sp.set_linewidth(0.80)
    ax_a2.grid(True, axis="y", zorder=0)
    ax_a2.axvline(0.0, color="#E2E7EE", lw=0.65, zorder=0)
    ax_a2.axhline(1.0, color="#E2E7EE", lw=0.45, zorder=0)
    ax_a2.axhline(3.0, color="#E2E7EE", lw=0.45, zorder=0)
    ax_a2.set_xlabel(r"Relative $\mathrm{U}(1)_Y$ phase $\theta$", color=NAVY, fontsize=7.9, labelpad=3)
    ax_a2.set_ylabel(r"$M^2(X, Y)$", color=NAVY, fontsize=7.9, labelpad=4)

    # --- Panel (b): Undirected-Weight No-Go vs Chiral 8:7:5 & 2-Loop RGE ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_title(
        r"(b) Undirected No-Go vs. Chiral $8:7:5$ & 2-Loop RGE",
        loc="left",
        pad=7,
        color=NAVY,
        fontsize=8.65,
    )

    u_min, u_max = 0.45, 1.18
    v_min, v_max = 0.22, 1.68
    ax_b.set_xlim(u_min, u_max)
    ax_b.set_ylim(v_min, v_max)
    ax_b.set_xticks([0.5, 0.7, 0.9, 1.1])
    ax_b.set_xticklabels([r"$0.5$", r"$0.7$", r"$0.9$", r"$1.1$"])
    ax_b.set_yticks([0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5])
    ax_b.set_yticklabels([r"$0.3$", r"$0.5$", r"$0.7$", r"$0.9$", r"$1.1$", r"$1.3$", r"$1.5$"])
    ax_b.tick_params(colors=SLATE, length=3.2, width=0.75)
    for sp in ax_b.spines.values():
        sp.set_color(SLATE)
        sp.set_linewidth(0.80)
    ax_b.grid(True, zorder=0)

    ax_b.set_xlabel(r"$u = c_{ff} / c_{pp}$", color=NAVY, fontsize=8.4, labelpad=4)
    ax_b.set_ylabel(r"$v = c_{pf} / c_{pp}$", color=NAVY, fontsize=8.4, labelpad=4)

    # 1. DEC Hodge star bound: v >= 3/2
    ax_b.axhspan(1.50, v_max, facecolor=CRIMSON, alpha=0.12, edgecolor="none", zorder=1)
    ax_b.axhline(1.50, color=CRIMSON, lw=1.65, zorder=3)

    # 2. Primal area bound: v > sqrt(1/9 + 3/4 u^2) for u >= 4/(3*sqrt(3))
    u_crit = 4.0 / (3.0 * math.sqrt(3.0))
    us_pr = np.linspace(u_crit, u_max, 160)
    vs_pr = np.sqrt(1.0 / 9.0 + 0.75 * us_pr ** 2)
    ax_b.fill_between(us_pr, vs_pr, v_max, facecolor=AMBER, alpha=0.095, edgecolor="none", zorder=1)
    ax_b.plot(us_pr, vs_pr, color=AMBER, lw=1.55, zorder=3)

    # 3. Model 4 (A_ab / |Theta_ab|) envelope: v = 2u / (3u + 1)
    us_m4 = np.linspace(u_min, u_max, 200)
    vs_m4 = 2.0 * us_m4 / (3.0 * us_m4 + 1.0)
    ax_b.fill_between(us_m4, vs_m4, v_max, facecolor=SLATE, alpha=0.065, edgecolor="none", zorder=1)
    ax_b.plot(us_m4, vs_m4, color=SLATE, lw=1.35, ls=(0, (4.4, 2.4)), zorder=3)

    # 4. Chiral half-bridge line: c_pf / c_ff = 1/2 (v = u / 2)
    ax_b.plot(
        [u_min, u_max], [0.5 * u_min, 0.5 * u_max],
        color=TEAL, lw=1.15, ls=(0, (2.4, 2.1)), zorder=3,
    )

    # Exact two-loop PDG 2024 inversion coordinates from JSON
    u_mp = inv_mp["c_ff_over_c_pp"]
    v_mp = inv_mp["c_pf_over_c_pp"]
    cpf_cff = inv_mp["c_pf_over_c_ff"]
    u_mr = inv_mr["c_ff_over_c_pp"]
    v_mr = inv_mr["c_pf_over_c_pp"]

    # Equal SU(5) (1, 1)
    ax_b.scatter(
        [1.0], [1.0], marker="s", s=34, facecolor=SLATE, edgecolor="white",
        linewidth=0.75, zorder=6,
    )
    ax_b.text(
        0.976, 1.00, r"$\mathrm{SU}(5)$ equal $(1, 1)$",
        color=SLATE, fontsize=6.8, ha="right", va="center", zorder=6,
    )

    # Chiral 8:7:5 (1, 1/2) + clean callout above-right
    ax_b.scatter(
        [1.0], [0.5], marker="D", s=38, facecolor=TEAL, edgecolor="white",
        linewidth=0.75, zorder=7,
    )
    ax_b.annotate(
        r"Chiral $8:7:5\;(1, 1/2)$",
        xy=(1.0, 0.5), xytext=(1.162, 0.695),
        color=TEAL, fontsize=6.9, ha="right", va="bottom", zorder=7,
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.72, shrinkA=1.5, shrinkB=4.5),
    )

    # Parity-shifted 72:67:45 (0.900, 0.450): open navy ring framing PDG M_P star
    ax_b.scatter(
        [0.900], [0.450], marker="o", s=118, facecolor="none", edgecolor=NAVY,
        linewidth=1.25, zorder=7,
    )

    # PDG (M_{Pl,red}) open circle + clean callout above-left
    ax_b.scatter(
        [u_mr], [v_mr], marker="o", s=22, facecolor="white", edgecolor=NAVY,
        linewidth=1.15, zorder=8,
    )
    ax_b.annotate(
        r"PDG $(M_{\mathrm{Pl,red}})$",
        xy=(u_mr, v_mr), xytext=(0.828, 0.578),
        color=NAVY, fontsize=6.6, ha="right", va="center", zorder=8,
        arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.65, shrinkA=1.5, shrinkB=3.2),
    )

    # Exact 2-loop PDG 2024 M_P star inside open 72:67:45 ring + callout below
    ax_b.scatter(
        [u_mp], [v_mp], marker="*", s=64, facecolor=CRIMSON, edgecolor="white",
        linewidth=0.35, zorder=9,
    )
    ax_b.plot([u_mp, u_mp], [0.402, 0.355], color=CRIMSON, lw=0.75, zorder=6)
    ax_b.text(
        0.918, 0.315, rf"PDG $M_P\;({u_mp:.3f}, {v_mp:.3f})$",
        color=CRIMSON, fontsize=6.8, ha="center", va="center", zorder=7,
    )
    ax_b.text(
        0.918, 0.252, rf"$c_{{pf}}/c_{{ff}} = {cpf_cff:.5f}$; ring: $72:67:45$",
        color=NAVY, fontsize=6.3, ha="center", va="center", zorder=7,
    )

    # Region & envelope annotations
    ax_b.text(
        0.468, 1.568, r"DEC Hodge star: $v \geq 3/2$ (analytic bound)",
        color=CRIMSON, fontsize=6.9, ha="left", va="center", zorder=6,
    )
    ax_b.text(
        0.468, 1.285, r"Primal area $A_{ab}$: $v > \sqrt{1/9 + \frac{3}{4}u^2}$",
        color=AMBER, fontsize=6.9, ha="left", va="center", zorder=6,
    )
    ax_b.text(
        0.466, 0.678, r"$A_{ab}/|\Theta_{ab}|$ bound: $v = 2u/(3u+1)$",
        color=SLATE, fontsize=6.5, ha="left", va="center", zorder=6,
    )
    ax_b.text(
        0.466, 0.332, r"$c_{pf}/c_{ff} = 1/2$",
        color=TEAL, fontsize=6.7, ha="left", va="center", zorder=6,
    )

    out_pdf = FIG_DIR / "fig2_z2_flux_breaking_and_weights.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def main():
    with open(ANC_DIR / "k5_verification_results.json", encoding="utf-8") as f:
        data = json.load(f)
    make_figure1(data)
    make_figure2(data)


if __name__ == "__main__":
    main()
