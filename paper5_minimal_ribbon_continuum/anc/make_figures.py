#!/usr/bin/env python3
"""
make_figures.py
================================================================================
Generates all six publication-quality vector PDF figures directly from the six
verified JSON result files in anc/ for:
  "Emergent Four-Dimensional General Relativity and Chiral Matter from Minimal
   j = 1/2 Causal Entanglement Ribbons" (Dillon Berger)

Zero hardcoded mock arrays, zero external repository paths. Runs cleanly under
`python3 -W error` from any working directory.
"""

import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Circle, FancyBboxPatch

ANC_DIR = Path(__file__).resolve().parent
PROJ_DIR = ANC_DIR.parent
FIG_DIR = PROJ_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.8,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.85,
    "lines.linewidth": 1.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe house palette matching companion Paper 4
C_NAVY = "#1d3557"
C_TEAL = "#1b8a6b"
C_BLUE = "#3a6ea5"
C_AMBER = "#d97706"
C_RED = "#c0392b"
C_PURPLE = "#6d4c9c"
C_GRAY = "#64748b"
C_LIGHT = "#f1f5f9"


def load_json(name):
    with open(ANC_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def fmt_sci_tex(val, digits=1):
    """Format a positive float as LaTeX scientific notation, e.g. 6.7 \\times 10^{-15}."""
    v = abs(float(val))
    if v == 0.0:
        return "0"
    exp = int(math.floor(math.log10(v)))
    mant = v / (10.0 ** exp)
    if round(mant, digits) >= 10.0:
        mant /= 10.0
        exp += 1
    return rf"{mant:.{digits}f} \times 10^{{{exp}}}"


# ==============================================================================
# FIGURE 1: Minimal j = 1/2 Selection (BH Tiling + 4D CDT Phase Placement)
# ==============================================================================

def make_fig1(d01):
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.6, 3.70),
        gridspec_kw={"wspace": 0.30, "width_ratios": [1.00, 0.98, 1.24]},
    )

    # Panel (a): Bekenstein-Hawking tiling theorem (integer N_f, exact half-integer J = N_f - 1/2)
    trows = d01["part_a_bh_tiling_and_kostant"]["tiling_rows"]
    Js = np.array([r["J_macro"] for r in trows])
    r_single = np.array([r["ratio_single_Kostant_over_BH"] for r in trows])
    r_tiled = np.array([r["ratio_tiled_over_BH"] for r in trows])

    ax1.loglog(Js, r_single, "s-", color=C_RED, markersize=4.6,
               label=r"Single spin-$J$ shell ($S/S_{\mathrm{BH}} = 2J$)")
    ax1.loglog(Js, r_tiled, "o-", color=C_TEAL, markersize=4.6,
               label=r"Minimal $j_0 = 1/2$ tiling ($= 1.000000$)")
    ax1.scatter([0.5], [1.0], s=80, facecolors="none", edgecolors=C_NAVY, linewidths=1.7, zorder=5)
    ax1.annotate(
        "Unique match\n$N_f = 1$ ($J = 1/2$)",
        xy=(0.5, 1.0), xytext=(1.50, 0.32),
        fontsize=7.1, color=C_NAVY, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.0),
    )
    ax1.annotate(
        r"$199\times$ overshoot" "\nat $N_f = 100$ ($J = 99.5$)",
        xy=(99.5, 199.0), xytext=(12.0, 5.2),
        fontsize=6.8, color=C_RED,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9),
    )
    ax1.set_xlim(0.38, 155.0)
    ax1.set_ylim(0.22, 550.0)
    ax1.set_xlabel(r"Matching Spin $J = N_f - 1/2$ (Fixed $A = N_f A_{\mathrm{lin}}$)")
    ax1.set_ylabel(r"Entropy Ratio $S_{\mathrm{EE}} / S_{\mathrm{BH}}$")
    ax1.set_title(r"(a) Horizon Entropy at $\gamma_{\mathrm{lock}}$")
    ax1.grid(True, which="major", alpha=0.25, lw=0.6)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.4)
    despine(ax1)

    # Panel (b): 4D CDT Phase C bulk order parameter N_32 / N_41 at N_4 = 8k across j = 1/2, 1, 3/2
    p8 = {r["tag"]: r for r in d01["part_b1_phase_placement_8k"]}
    tags = [
        "Ph. B\n" + r"$\Delta=-0.3$",
        "Min.\n" + r"$j=\frac{1}{2}$" + "\n" + r"($2\ln 2$)",
        "AJL\nPh. C\n(2.2)",
        "Single\n" + r"$j=1$" + "\n" + r"($6\ln 2$)",
        "Single\n" + r"$j=\frac{3}{2}$" + "\n" + r"($12\ln 2$)",
    ]
    vals = [
        p8["AJL_PhaseB"]["N32_over_N41"],
        p8["Minimal_jhalf_PhaseC"]["N32_over_N41"],
        p8["AJL_PhaseC"]["N32_over_N41"],
        p8["Single_j1_CA_boundary"]["N32_over_N41"],
        p8["Single_j3half_PhaseA"]["N32_over_N41"],
    ]
    cols = [C_GRAY, C_TEAL, C_NAVY, C_AMBER, C_RED]
    bars = ax2.bar(range(5), vals, color=cols, width=0.60, alpha=0.90)
    ax2.set_xticks(range(5))
    ax2.set_xticklabels(tags, fontsize=6.3)
    ax2.set_ylabel(r"Bulk Phase-C Ratio $N_{32} / N_{41}$")
    ax2.set_ylim(0.0, 2.08)
    ax2.set_title(r"(b) 4D CDT Phase Placement ($8\mathrm{k}$)")
    ax2.grid(True, axis="y", alpha=0.25, lw=0.6)
    for bar, v in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 0.045, f"{v:.2f}",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e293b")
    ax2.text(0.50, 0.96, r"Exact DS shift $\Delta\kappa_0^{\mathrm{DS}} = 2j(2j+1)\ln 2$" "\n" r"($\kappa_0^{\mathrm{bare}} = 0$, $\Delta = 0.6$)",
             transform=ax2.transAxes, ha="center", va="top", fontsize=6.3, color=C_TEAL,
             bbox=dict(boxstyle="round,pad=0.24", facecolor=C_LIGHT, edgecolor="#cbd5e1", lw=0.7))
    despine(ax2)

    # Panel (c): 4D S^3 x S^1 CDT Spectral Dimension d_s(sigma)
    fss_jhalf_32k = d01["part_b2_fss_4k_to_32k"]["Minimal_jhalf_PhaseC"]["rows"][-1]
    lruns = {r["label"]: r for r in d01["part_b3_large_volume_60k_to_116k"]}
    ajl_107 = lruns["AJL_100k_T80_uniform"]["spectral_dim"]
    jhalf_116 = lruns["Minimal_jhalf_100k_T80_droplet"]["spectral_dim"]
    j1_8k = p8["Single_j1_CA_boundary"]
    j3half_8k = p8["Single_j3half_PhaseA"]

    ax3.plot(ajl_107["ds_curve_sigma"], ajl_107["ds_curve_vals"], "-", color=C_NAVY, lw=1.8,
             label=r"AJL Ph. C ($\kappa_0=2.2$, $107\mathrm{k}$, $d_s^{\mathrm{pk}}=3.16$)")
    ax3.plot(fss_jhalf_32k["ds_curve_sigma"], fss_jhalf_32k["ds_curve_vals"], "-", color=C_TEAL, lw=1.65,
             label=r"Min. $j=1/2$ ($32\mathrm{k}$, $d_H=3.75$)")
    ax3.plot(jhalf_116["ds_curve_sigma"], jhalf_116["ds_curve_vals"], "-.", color=C_BLUE, lw=1.5,
             label=r"Min. $j=1/2$ ($116\mathrm{k}$, $N_{32}/N_{41}=1.55$)")
    ax3.plot(j1_8k["ds_curve_sigma"], j1_8k["ds_curve_vals"], "--", color=C_AMBER, lw=1.6,
             label=rf"Single $j=1$ ($6\ln 2$, C-A, $d_s={j1_8k['ds_100']:.2f}$)")
    ax3.plot(j3half_8k["ds_curve_sigma"], j3half_8k["ds_curve_vals"], ":", color=C_RED, lw=1.7,
             label=rf"Single $j=3/2$ ($12\ln 2$, Ph. A, $d_s={j3half_8k['ds_100']:.2f}$)")
    ax3.axhline(4.0, color=C_GRAY, ls=":", lw=1.1)
    ax3.text(405.0, 4.06, r"Continuum $d_s = 4$", ha="right", va="bottom", fontsize=7.0, color=C_GRAY)

    ax3.set_xlim(0, 420)
    ax3.set_ylim(1.05, 4.42)
    ax3.set_xlabel(r"Diffusion Time $\sigma$")
    ax3.set_ylabel(r"Spectral Dimension $d_s(\sigma)$")
    ax3.set_title(r"(c) 4D $S^3 \times S^1$ Spectral Dimension")
    ax3.grid(True, alpha=0.25, lw=0.6)
    ax3.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=5.8)
    despine(ax3)

    fig.subplots_adjust(left=0.060, right=0.988, bottom=0.18, top=0.88)
    out = FIG_DIR / "fig1_minimal_jhalf_selection.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# ==============================================================================
# FIGURE 2: Dual K_5 Bravyi-Kitaev Architecture & 16_even SM Hypercharge Spectrum
# ==============================================================================

def make_fig2(d02):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.25), gridspec_kw={"wspace": 0.24, "width_ratios": [1.05, 1.0]})

    # Panel (a): Dual K_5 graph with 2 -> 3 causal split and 10 shared faces
    ax1.set_xlim(-1.55, 1.65)
    ax1.set_ylim(-1.62, 1.38)
    ax1.axis("off")
    ax1.set_title(r"(a) Dual $K_5$ 10-Face Link-Local Bosonization ($2^{10-6} = 16_{\mathrm{even}}$)")

    # Vertex positions: 2 Past (left) + 3 Future (right)
    pos = {
        1: (-1.05, +0.58),
        2: (-1.05, -0.50),
        3: (+0.95, +0.84),
        4: (+1.22, +0.04),
        5: (+0.95, -0.76),
    }
    # Draw all 10 edges by causal type
    for i in range(1, 6):
        for j in range(i + 1, 6):
            x1, y1 = pos[i]
            x2, y2 = pos[j]
            if i <= 2 and j <= 2:
                col, lw, ls = C_NAVY, 2.3, "-"
            elif i >= 3 and j >= 3:
                col, lw, ls = C_TEAL, 2.2, "-"
            else:
                col, lw, ls = C_AMBER, 1.45, "--"
            ax1.plot([x1, x2], [y1, y2], color=col, lw=lw, ls=ls, alpha=0.82, zorder=1)

    # Highlight one minimal triangle cycle (1-2-3) to illustrate flat Z_2 holonomy
    tri_x = [pos[1][0], pos[2][0], pos[3][0], pos[1][0]]
    tri_y = [pos[1][1], pos[2][1], pos[3][1], pos[1][1]]
    ax1.fill(tri_x, tri_y, color=C_BLUE, alpha=0.08, zorder=0)

    # Draw 5 vertices (tetrahedra)
    v_labels = {
        1: (r"$\tau_1$", C_NAVY),
        2: (r"$\tau_2$", C_NAVY),
        3: (r"$\tau_3$", C_TEAL),
        4: (r"$\tau_4$", C_TEAL),
        5: (r"$\tau_5$", C_TEAL),
    }
    for k, (lbl, col) in v_labels.items():
        x, y = pos[k]
        circ = Circle((x, y), 0.165, facecolor=col, edgecolor="white", lw=1.6, zorder=4)
        ax1.add_patch(circ)
        ax1.text(x, y, lbl, color="white", ha="center", va="center", fontsize=8.8, fontweight="bold", zorder=5)

    # Sector headers
    ax1.text(-1.05, 1.08, "Past (2)\n" + r"$\mathrm{SU}(2)_L$", ha="center", va="center",
             fontsize=8.2, fontweight="bold", color=C_NAVY)
    ax1.text(+1.02, 1.18, "Future (3)\n" + r"$\mathrm{SU}(3)_c$", ha="center", va="center",
             fontsize=8.2, fontweight="bold", color=C_TEAL)

    # Edge-type legend cleanly above the summary box
    ax1.plot([-1.45, -1.20], [-1.06, -1.06], color=C_NAVY, lw=2.3)
    ax1.text(-1.14, -1.06, "1 past-past", va="center", fontsize=7.0, color=C_NAVY)
    ax1.plot([-0.38, -0.13], [-1.06, -1.06], color=C_AMBER, lw=1.6, ls="--")
    ax1.text(-0.07, -1.06, "6 causal cross", va="center", fontsize=7.0, color=C_AMBER)
    ax1.plot([+0.78, +1.03], [-1.06, -1.06], color=C_TEAL, lw=2.2)
    ax1.text(+1.09, -1.06, "3 future", va="center", fontsize=7.0, color=C_TEAL)

    p4 = d02["part4_k5_10face_link_bosonization"]
    su5_tex = fmt_sci_tex(p4["link_local_su5_24gen_err"], 1)
    box_txt = (
        rf"10 face qubits ($2^{{10}} = 1024$) $\to$ $b_1(K_5) = 6$ flat cycles $\to$ $\dim = {p4['dim_flat_cycle_code_space']}$"
        "\n"
        rf"$\prod_I B_I = +I$ (zero mirrors)  |  $\mathfrak{{su}}(5)$ err $= {su5_tex}$  |  $\pi$-flux defect $= {p4['single_piflux_loop_su5_defect']:.2f}$"
    )
    ax1.text(0.05, -1.40, box_txt, ha="center", va="center", fontsize=6.6, color="#1e293b",
             bbox=dict(boxstyle="round,pad=0.34", facecolor=C_LIGHT, edgecolor="#cbd5e1", lw=0.8))

    # Panel (b): Exact 16_even SM Hypercharge Weight Diagram from JSON
    mults = d02["part2_causal_2to3_weights_32D"]["even_16_multiplets"]
    order = ["u_R^c", "L_L", "nu_R^c", "Q_L", "d_R^c", "e_R^c"]
    disp_lbl = {
        "u_R^c": r"$u_R^c\;(\bar{3},1)$",
        "L_L": r"$L_L\;(1,2)$",
        "nu_R^c": r"$\nu_R^c\;(1,1)$",
        "Q_L": r"$Q_L\;(3,2)$",
        "d_R^c": r"$d_R^c\;(\bar{3},1)$",
        "e_R^c": r"$e_R^c\;(1,1)$",
    }
    ys = np.arange(len(order))
    Y_vals = [mults[k]["Y"] for k in order]
    counts = [mults[k]["count"] for k in order]
    cols = [C_TEAL if k in ("u_R^c", "Q_L", "d_R^c") else C_NAVY for k in order]

    ax2.axvline(0.0, color=C_GRAY, lw=0.9, ls="--")
    for idx, (k, yv, cnt, col) in enumerate(zip(order, Y_vals, counts, cols)):
        ax2.barh(idx, yv, height=0.52, color=col, alpha=0.82, edgecolor="white", lw=0.7)
        # Bubble showing state multiplicity
        x_txt = yv + (0.045 if yv >= 0 else -0.045)
        ha = "left" if yv >= 0 else "right"
        if abs(yv) < 1e-9:
            ax2.scatter([0.0], [idx], s=48, color=C_NAVY, zorder=4)
            x_txt, ha = 0.055, "left"
        y_frac = {
            "u_R^c": "-2/3", "L_L": "-1/2", "nu_R^c": "0",
            "Q_L": "+1/6", "d_R^c": "+1/3", "e_R^c": "+1",
        }[k]
        ax2.text(x_txt, idx, f"$Y={y_frac}$  ({cnt} st.)", va="center", ha=ha, fontsize=7.3, color="#0f172a")

    ax2.set_yticks(ys)
    ax2.set_yticklabels([disp_lbl[k] for k in order], fontsize=8.0)
    ax2.set_xlim(-1.45, 1.56)
    ax2.set_xlabel(r"Causal Hypercharge $Y = \frac{1}{2}(n_1+n_2) - \frac{1}{3}(n_3+n_4+n_5)$")
    ax2.set_title(r"(b) Exact Chiral $16_{\mathrm{even}}$ Spectrum ($\sin^2\theta_W = 3/8$)")
    ax2.grid(True, axis="x", alpha=0.25, lw=0.6)

    anom = d02["part2_causal_2to3_weights_32D"]["cartan_anomalies_16_even"]
    try3_tex = fmt_sci_tex(anom["Tr_Y3"], 1)
    ax2.text(
        0.97, 0.07,
        "Total: 16 chiral states\n"
        rf"All 6 anomalies $\leq 2.2 \times 10^{{-16}}$" "\n"
        rf"$\mathrm{{Tr}}(Y^3) = {try3_tex}$",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=C_LIGHT, edgecolor="#cbd5e1", lw=0.8),
    )
    despine(ax2)

    fig.subplots_adjust(left=0.03, right=0.98, bottom=0.14, top=0.89)
    out = FIG_DIR / "fig2_k5_bravyi_kitaev_sm16.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# ==============================================================================
# FIGURE 3: N-Ribbon Bundling Crossover & Ferromagnetic Condensation
# ==============================================================================

def make_fig3(d03):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.65), gridspec_kw={"wspace": 0.30})

    # Panel (a): Log-log sharpening vs N = 1..64 + crossover lines
    rows_a = d03["part_a_coherent_bundling"]["rows"]
    Ns = np.array([r["N_ribbons"] for r in rows_a], dtype=float)
    s_face = np.array([r["sigma_theta_face_rad"] for r in rows_a])
    s_glue = np.array([r["glued_normal_closure_err_coh"] for r in rows_a])
    s_tet = np.array([r["tet_sigma_theta_rad"] for r in rows_a])
    s_twist = np.array([r["shape_twist_blur_rad"] for r in rows_a])

    thr = d03["part_c_crossover_to_sec5"]["crossover_thresholds_coherent"]
    n_on = thr["N_star_saddle_onset_0p25rad"]
    n_1p = thr["N_star_stiffness_1pct_sec5"]
    n_cl = thr["N_star_classical_0p10rad"]

    ax1.loglog(Ns, s_glue, "^-", color=C_BLUE, ms=4.2, label=r"Glued closure $2/\sqrt{N}$")
    ax1.loglog(Ns, s_face, "o-", color=C_NAVY, ms=4.2, label=r"Face normal $\sqrt{2/N}$")
    ax1.loglog(Ns, s_twist, "s-", color=C_AMBER, ms=4.0, label=r"Twist blur $\sigma_{\mathrm{twist}}$")
    ax1.loglog(Ns, s_tet, "d-", color=C_TEAL, ms=4.2, label=r"Tet dihedral $\sigma_\theta^{\mathrm{tet}}$")

    # Extend guide to N=150 for N_*=119
    N_ext = np.geomspace(1.0, 160.0, 60)
    ax1.loglog(N_ext, np.sqrt(2.0 / N_ext), ":", color=C_NAVY, lw=0.9, alpha=0.55)
    for xv, col, lbl, yt in [
        (n_on, C_GRAY, r"$N_*=19$", 1.55),
        (n_1p, C_PURPLE, r"$N_*=77$", 1.55),
        (n_cl, C_RED, r"$N_*=119$", 0.65),
    ]:
        ax1.axvline(xv, color=col, ls="--", lw=1.0, alpha=0.8)
        ax1.text(xv * 0.92, yt, lbl, rotation=90, ha="right", va="top", fontsize=6.7, color=col, fontweight="bold")

    ax1.set_xlim(0.85, 175.0)
    ax1.set_ylim(0.08, 2.8)
    ax1.set_xlabel(r"Parallel $j=1/2$ Ribbons $N$")
    ax1.set_ylabel("Angular Blur / Closure Error (rad)")
    ax1.set_title(r"(a) Coherent $N^{-1/2}$ Sharpening")
    ax1.grid(True, which="major", alpha=0.25, lw=0.6)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.4)
    despine(ax1)

    # Panel (b): Macroscopic area scaling coherent vs unbiased / singlet-glued
    rows_b = d03["part_b_thermal_and_singlet"]["singlet_and_unbiased_rows"]
    Nb = np.array([r["N_ribbons"] for r in rows_b], dtype=float)
    a_coh = np.sqrt(0.5 * Nb * (0.5 * Nb + 1.0))
    a_unb = np.array([r["unbiased_beta0_mean_sqrt_jj1"] for r in rows_b])
    a_sng = np.array([r["singlet_glued_mean_sqrt_jj1"] for r in rows_b])

    ax2.loglog(Nb, a_coh, "o-", color=C_TEAL, ms=4.5, label=r"Coherent $j=N/2$ ($\propto N^{1.00}$)")
    ax2.loglog(Nb, a_unb, "s-", color=C_AMBER, ms=4.2, label=r"Unbiased $\beta=0$ ($\propto N^{0.507}$)")
    ax2.loglog(Nb, a_sng, "^-", color=C_RED, ms=4.2, label=r"Singlet-glued ($\propto N^{0.513}$)")
    ax2.annotate(
        r"$A/A_{\mathrm{coh}} = 0.139$" "\nat $N=64$",
        xy=(64.0, a_sng[-1]), xytext=(10.5, 0.85),
        fontsize=7.0, color=C_RED, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95),
    )
    ax2.set_xlim(0.85, 85.0)
    ax2.set_ylim(0.55, 45.0)
    ax2.set_xlabel(r"Parallel $j=1/2$ Ribbons $N$")
    ax2.set_ylabel(r"Macroscopic Spin $\langle \sqrt{j(j+1)} \rangle$")
    ax2.set_title("(b) Area Additivity vs. Random Walk")
    ax2.grid(True, which="major", alpha=0.25, lw=0.6)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.5)
    despine(ax2)

    # Panel (c): Schur-Weyl ferromagnetic condensation curve at N = 64
    fscan = d03["part_b_thermal_and_singlet"]["ferromagnetic_condensation_N64"]["scan"]
    Ks = np.array([r["K"] for r in fscan])
    mj = np.array([r["mean_j_over_jmax_N64"] for r in fscan])

    ax3.plot(Ks, mj, "o-", color=C_NAVY, ms=5.0, lw=1.8, label=r"Exact Schur-Weyl ($N=64$)")
    ax3.axvline(2.0, color=C_RED, ls="--", lw=1.2)
    ax3.axvspan(2.0, 6.3, color=C_TEAL, alpha=0.09)
    ax3.text(2.12, 0.22, r"Coherent phase" "\n" r"$K > K_c = 2.0$", fontsize=7.3, color=C_TEAL, fontweight="bold")
    ax3.text(0.15, 0.85, "Random\nwalk", fontsize=7.2, color=C_RED)
    ax3.set_xlim(-0.15, 6.25)
    ax3.set_ylim(0.0, 1.07)
    ax3.set_xlabel(r"Ferromagnetic Coupling $K$ in $-(K/N)\mathbf{J}_{\mathrm{tot}}^2$")
    ax3.set_ylabel(r"Order Parameter $\langle j \rangle / j_{\max}$")
    ax3.set_title(r"(c) Alignment Threshold $K_c = 2.0$")
    ax3.grid(True, alpha=0.25, lw=0.6)
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.7)
    despine(ax3)

    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.15, top=0.88)
    out = FIG_DIR / "fig3_n_ribbon_bundling_crossover.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# ==============================================================================
# FIGURE 4: Exact Graviton Masslessness Audit (4->2, 5->1, and 1D RG Flow)
# ==============================================================================

def make_fig4(d04):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.70), gridspec_kw={"wspace": 0.30})
    mc = d04["part_c_graviton_masslessness"]

    # Panel (a): 4 -> 2 interior spectrum
    p42 = mc["pachner_42"]
    x42 = np.arange(4)
    froz42 = [abs(p42["metric_mode_frozen"]["Re"])] + [abs(v) for v in p42["non_metric_3D_Re_eigs_frozen"]]
    dyn42 = [abs(p42["metric_mode_dynamic"]["Re"])] + [abs(v) for v in p42["non_metric_3D_Re_eigs_dynamic"]]
    w = 0.34
    ax1.bar(x42 - w / 2, froz42, width=w, color=C_RED, alpha=0.85, label="Frozen normals")
    ax1.bar(x42 + w / 2, dyn42, width=w, color=C_TEAL, alpha=0.90, label="Dynamic intertwiners")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-13, 2e3)
    ax1.set_xticks(x42)
    ax1.set_xticklabels(["Metric\n" + r"$\delta\ell_{45}$", "NM 1", "NM 2", "NM 3"], fontsize=7.4)
    ax1.set_ylabel(r"$|\mathrm{Re}\,M_{II}|$")
    ax1.set_title(r"(a) Exact 4D $4 \to 2$ Spectrum")
    ax1.annotate(
        r"$2.6 \times 10^{13}\times$" "\nsuppression",
        xy=(0 + w / 2, dyn42[0] * 3.5), xytext=(0.14, 1.2e-7),
        ha="center", va="bottom",
        fontsize=6.8, color=C_TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95),
    )
    ax1.grid(True, axis="y", alpha=0.25, lw=0.6)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.7)
    despine(ax1)

    # Panel (b): 5 -> 1 exact 4 + 1 + 5 decomposition (4D Diffeo + 1D Metric + 5D Non-Metric)
    p51 = mc["pachner_51"]
    froz_diff = [abs(v) for v in p51["diff_4D_Re_eigs_frozen"]]
    dyn_diff = [abs(v) for v in p51["diff_4D_Re_eigs_dynamic"]]
    froz_met1 = abs(p51["metric_1D_mode_frozen"]["Re"])
    dyn_met1 = abs(p51["metric_1D_mode_dynamic"]["Re"])
    dyn_nm5 = [abs(v) for v in p51["non_metric_5D_Re_eigs_dynamic"]]
    froz_nm5 = [abs(v) for v in p51["non_metric_5D_Re_eigs_frozen"]]

    ax2.axvspan(4.5, 5.5, color=C_PURPLE, alpha=0.09, zorder=0)
    ax2.semilogy(np.arange(1, 5), froz_diff, "s-", color=C_RED, ms=4.8, label="Frozen: 4 diff. + 1 metric")
    ax2.semilogy([5], [froz_met1], "s", color=C_RED, ms=5.4, zorder=4)
    ax2.semilogy(np.arange(1, 5), dyn_diff, "o-", color=C_TEAL, ms=4.8, label="Dynamic: 4 diff. (exact 0)")
    ax2.semilogy([5], [dyn_met1], "*", color=C_PURPLE, ms=8.0, zorder=5,
                 label=r"Dynamic: 1 metric ($\mathrm{Re}=0$, $\mathrm{Im}\neq 0$)")
    ax2.semilogy(np.arange(6, 11), froz_nm5, "s--", color=C_AMBER, ms=3.9, alpha=0.82, label="Frozen: 5 non-metric")
    ax2.semilogy(np.arange(6, 11), dyn_nm5, "d-", color=C_NAVY, ms=4.3, label="Dynamic: 5 non-metric (gapped)")
    ax2.axvline(4.5, color=C_GRAY, ls=":", lw=1.0)
    ax2.axvline(5.5, color=C_GRAY, ls=":", lw=1.0)
    ax2.text(2.5, 4.2e3, "4D Diffeo", ha="center", va="top", fontsize=6.6, color=C_GRAY, fontweight="bold")
    ax2.text(5.0, 4.2e3, "1D\nMet.", ha="center", va="top", fontsize=6.1, color=C_PURPLE, fontweight="bold")
    ax2.text(8.0, 4.2e3, "5D Non-Metric\nShape Modes", ha="center", va="top", fontsize=6.5, color=C_NAVY, fontweight="bold")
    ax2.annotate(
        r"$\mathrm{Im}\,M = -11.45$",
        xy=(5.05, dyn_met1 * 2.2), xytext=(6.45, 5.0e-7),
        fontsize=6.2, color=C_PURPLE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.85),
    )
    ax2.set_xlim(0.5, 10.5)
    ax2.set_ylim(1e-16, 7.5e3)
    ax2.set_xticks([1, 2, 3, 4, 5, 6, 8, 10])
    ax2.set_xlabel("Interior Eigenmode Index")
    ax2.set_ylabel(r"$|\mathrm{Re}\,M_{II}|$")
    ax2.set_title(r"(b) Exact 4D $5 \to 1$ ($4 + 1 + 5$ Split)")
    ax2.grid(True, axis="y", alpha=0.25, lw=0.6)
    ax2.legend(loc="lower right", bbox_to_anchor=(1.00, 0.01), frameon=True, framealpha=0.95, fontsize=5.15, handlelength=1.4, borderpad=0.32)
    despine(ax2)

    # Panel (c): 1D shift-symmetric Gaussian chain RG doubling L = 1 -> 64
    rg = mc["rg_doubling"]
    Ls = [r["L"] for r in rg["rg_gauge_inv_pure"]]
    g_pure = [r["abs_G_eff_over_G0"] for r in rg["rg_gauge_inv_pure"]]
    g_der = [r["abs_G_eff_over_G0"] for r in rg["rg_gauge_inv_deriv"]]
    g_fsc = [r["abs_G_eff_over_G0"] for r in rg["rg_frozen_scaled"]]
    g_fraw = [max(r["abs_G_eff_over_G0"], 1e-20) for r in rg["rg_frozen_raw"]]

    ax3.loglog(Ls, g_pure, "o-", color=C_TEAL, ms=4.5, lw=1.9, label=r"Dynamic Regge ($|G/G_0|=1.0000$)")
    ax3.loglog(Ls, g_der, "--", color=C_NAVY, lw=1.6, label=r"Shift-symm. deriv. ($1.0034$)")
    ax3.loglog(Ls, g_fsc, "s-", color=C_AMBER, ms=4.2, label=rf"Frozen scaled ($\xi = {rg['xi_frozen_scaled_blocks']:.2f}$)")
    ax3.loglog(Ls[:5], g_fraw[:5], "^-", color=C_RED, ms=4.2, label=rf"Frozen raw ($\xi = {rg['xi_frozen_raw_blocks']:.2f}$)")
    ax3.annotate(
        r"Overlapping: Regge $= 1.0000$, Deriv. $= 1.0034$",
        xy=(16.0, 1.35), xytext=(8.5, 42.0),
        ha="center", va="center", fontsize=5.8, color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=C_LIGHT, edgecolor="#cbd5e1", lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9),
    )
    ax3.set_xlim(0.85, 80.0)
    ax3.set_ylim(1e-14, 350.0)
    ax3.set_xticks(Ls)
    ax3.set_xticklabels([str(L) for L in Ls])
    ax3.set_xlabel("Coarse-Grained Block Scale $L$")
    ax3.set_ylabel(r"Effective Coupling $|G_{\mathrm{eff}}(L) / G_0|$")
    ax3.set_title(r"(c) 1D Gaussian Chain RG ($L = 1 \to 64$)")
    ax3.grid(True, which="major", alpha=0.25, lw=0.6)
    ax3.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=5.7, handlelength=1.7)
    despine(ax3)

    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.15, top=0.88)
    out = FIG_DIR / "fig4_graviton_masslessness_audit.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# ==============================================================================
# FIGURE 5: Nonlinear 4D General Relativity & Diffeomorphism Restoration (2x2)
# ==============================================================================

def make_fig5(d05):
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10.2, 6.75), gridspec_kw={"wspace": 0.27, "hspace": 0.34})

    # Panel (a): Nonlinear 4D Schwarzschild Regge convergence
    p2 = d05["part2_nonlinear_schwarzschild"]
    arows = p2["asymptotic_light_bending_and_2PN"]["rows"]
    Next = np.array([r["N_ext"] for r in arows], dtype=float)
    e_c1 = np.array([r["c1_err"] for r in arows])
    e_c2 = np.array([r["c2_rel_err"] for r in arows])
    e_per = np.array([r["weak_field_perih_rel_err_vs_GR"] for r in arows])

    ax1.loglog(Next, e_c2, "s-", color=C_TEAL, ms=4.8,
               label=rf"2PN $c_2 \to 15\pi/4$ (slope {p2['asymptotic_light_bending_and_2PN']['c2_convergence_slope']:.2f})")
    ax1.loglog(Next, e_per, "^-", color=C_AMBER, ms=4.8,
               label="Perihelion precession (err $1.17\\times 10^{-4}$)")
    ax1.loglog(Next, e_c1, "o-", color=C_NAVY, ms=4.8,
               label=rf"Light bending $c_1 \to 4$ (slope {p2['asymptotic_light_bending_and_2PN']['c1_convergence_slope']:.2f})")
    # O(a^2) guide
    ref_x = np.array([64.0, 512.0])
    ax1.loglog(ref_x, 0.005 * (64.0 / ref_x) ** 2, ":", color=C_GRAY, lw=1.1, label=r"Exact $O(a^2)$ slope")
    ax1.set_xticks([64, 128, 256, 512])
    ax1.set_xticklabels(["64", "128", "256", "512"])
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_xlabel(r"Radial Simplicial Shells $N_{\mathrm{ext}}$")
    ax1.set_ylabel("Relative Error vs. Exact GR")
    ax1.set_title("(a) Nonlinear 4D Schwarzschild Observables")
    ax1.grid(True, which="major", alpha=0.25, lw=0.6)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.6)
    despine(ax1)

    # Panel (b): Kuhn T^4 cubic 3-graviton vertex convergence
    p3a = d05["part3_cubic_graviton_and_diffeos"]["partA_cubic_3graviton_vertex"]
    specs = [
        ("Triple_I_DiagTT_2D", "Triple I: Diag TT", C_NAVY, "o-"),
        ("Triple_II_ShearTT_2D", "Triple II: Shear TT", C_TEAL, "s-"),
        ("Triple_III_Full3DWave", "Triple III: Full 3D TT", C_AMBER, "^-"),
    ]
    for key, lbl, col, sty in specs:
        geo = p3a[key]["by_edge_mode"]["geodesic"]
        a_vals = np.array([r["a"] for r in geo["rows"]])
        v3_err = np.array([r["V3_rel_err"] for r in geo["rows"]])
        re = geo["V3_richardson_rel_err"]
        exp_i = int(math.floor(math.log10(re)))
        mant = re / (10.0 ** exp_i)
        ax2.loglog(a_vals, v3_err, sty, color=col, ms=4.6,
                   label=rf"{lbl} (Rich. err ${mant:.1f}\times 10^{{{exp_i}}}$)")
    ax2.loglog([0.26, 1.57], [0.017, 0.017 * (1.57 / 0.26) ** 2], ":", color=C_GRAY, lw=1.1, label=r"$O(a^2)$ slope")
    ax2.set_xticks([0.3, 0.5, 1.0, 1.5])
    ax2.set_xticklabels(["0.3", "0.5", "1.0", "1.5"])
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_xlabel(r"Lattice Spacing $a$ on Kuhn $T^4$")
    ax2.set_ylabel(r"$|V_3^{\mathrm{Regge}} - V_3^{\mathrm{EH}}| / |V_3^{\mathrm{EH}}|$")
    ax2.set_title("(b) Cubic 3-Graviton Vertex Convergence")
    ax2.grid(True, which="major", alpha=0.25, lw=0.6)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.3)
    despine(ax2)

    # Panel (c): EPRL shape-mismatch leakage 0.082314 (ka)^2
    p1 = d05["part1_area_angle_and_decoupling"]
    ka_rows = p1["adversarial_soft_constraint_audit"]["C_continuum_ka_decoupling_at_gamma_lock"]
    kas = np.array([r["ka"] for r in ka_rows])
    leaks = np.array([r["schur_grav4_leak_at_gamma_lock"] for r in ka_rows])

    ax3.loglog(kas, leaks, "o-", color=C_TEAL, ms=5.2, lw=1.8,
               label=r"Exact Schur leakage $= 0.082314\,(ka)^2$")
    ax3.axhline(0.01, color=C_RED, ls="--", lw=1.0)
    ka_1pct = math.sqrt(0.01 / 0.0823136554)
    ax3.axvline(ka_1pct, color=C_RED, ls="--", lw=1.0)
    ax3.axvspan(0.025, ka_1pct, color=C_TEAL, alpha=0.09)
    ax3.text(0.036, 0.013, r"$< 1\%$ leakage for $ka < 0.3485$ ($\lambda > 18\,a$)",
             fontsize=7.0, color=C_RED, fontweight="bold")
    ax3.set_xlim(0.025, 0.65)
    ax3.set_ylim(5e-5, 5e-2)
    ax3.set_xticks([0.03, 0.06, 0.1, 0.2, 0.35, 0.6])
    ax3.set_xticklabels(["0.03", "0.06", "0.10", "0.20", "0.35", "0.60"])
    ax3.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax3.set_xlabel(r"Dimensionless Graviton Momentum $ka$")
    ax3.set_ylabel("Relative Shape Leakage into Spin-2")
    ax3.set_title(r"(c) EPRL Shape-Mismatch Decoupling at $\gamma_{\mathrm{lock}}$")
    ax3.grid(True, which="major", alpha=0.25, lw=0.6)
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8)
    despine(ax3)

    # Panel (d): Curved diffeomorphism restoration m_diff^2 ~ a^2 R^2
    p3b = d05["part3_cubic_graviton_and_diffeos"]["partB_diffeomorphism_restoration"]
    w_rows = p3b["weyl_vacuum_vs_a"]
    s4_rows = p3b["s4_lambda_vs_a"]
    aw = np.array([r["a"] for r in w_rows])
    mw = np.array([r["m2_diff_phys"] for r in w_rows])
    as4 = np.array([r["a_over_rc"] for r in s4_rows])
    ms4 = np.array([r["m2_diff_phys"] for r in s4_rows])
    fe = p3b["fitted_exponents"]

    ax4.loglog(aw, mw, "o-", color=C_NAVY, ms=5.0,
               label=rf"Weyl vacuum ($0.02443\,a^2 R_{{\mathrm{{Weyl}}}}^2$, slope {fe['weyl_m2_diff_vs_a']:.3f})")
    ax4.loglog(as4, ms4, "s-", color=C_PURPLE, ms=4.8,
               label=rf"$S^4 + \Lambda$ ($0.003108\,a^2 R^2$, slope {fe['s4_m2_diff_vs_a']:.3f})")
    ax4.set_xticks([0.02, 0.05, 0.1, 0.2])
    ax4.set_xticklabels(["0.02", "0.05", "0.10", "0.20"])
    ax4.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax4.set_xlabel(r"Lattice Spacing $a$ (or $a / r_c$)")
    ax4.set_ylabel(r"Diffeomorphism Mass-Squared $m_{\mathrm{diff}}^2$")
    ax4.set_title(r"(d) Curved Diffeomorphism Restoration $O(a^2 R^2)$")
    ax4.grid(True, which="major", alpha=0.25, lw=0.6)
    ax4.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)
    despine(ax4)

    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.09, top=0.94)
    out = FIG_DIR / "fig5_nonlinear_4d_gr_convergence.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


# ==============================================================================
# FIGURE 6: Two-Loop Higgs Trajectory & 39-Candidate K_0 Null-Hypothesis Audit
# ==============================================================================

def make_fig6(d06):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.15), gridspec_kw={"wspace": 0.27, "width_ratios": [1.0, 1.12]})

    # Panel (a): Two-loop Higgs quartic trajectories at PDG 2024 central m_t = 172.57 GeV
    trajs = d06["part2_higgs_and_gauge"]["rge_2loop_audit_and_trajectories"]["rg_trajectories_PDG_central"]
    sm_t = trajs["pure_SM_SW"]
    r124_t = trajs["rho_1p24"]
    r125_t = trajs["exact_125p20"]

    ax1.plot(sm_t["log10_mu_hi"] + sm_t["log10_mu_lo"], sm_t["lamH_hi"] + sm_t["lamH_lo"],
             "--", color=C_GRAY, lw=1.55, label=rf"Pure SM ($\lambda_H(M_P)=0^+ \to {sm_t['mH_pole_GeV']:.2f}\,\mathrm{{GeV}}$)")

    # Plot complex-sigma rho=1.24 (with jump at M_R = 1e14)
    ax1.plot(r124_t["log10_mu_hi"], r124_t["lamH_hi"], "-", color=C_BLUE, lw=1.6)
    ax1.plot(r124_t["log10_mu_lo"], r124_t["lamH_lo"], "-", color=C_BLUE, lw=1.6,
             label=rf"Complex $\sigma$, $\rho=1.24$ ($\to {r124_t['mH_pole_GeV']:.2f}\,\mathrm{{GeV}}$)")
    ax1.plot([14.0, 14.0], [r124_t["lamH_hi"][-1], r124_t["lamH_lo"][0]], ":", color=C_BLUE, lw=1.0)

    # Plot complex-sigma exact 125.20 GeV (rho=1.423)
    ax1.plot(r125_t["log10_mu_hi"], r125_t["lamH_hi"], "-", color=C_TEAL, lw=2.0)
    ax1.plot(r125_t["log10_mu_lo"], r125_t["lamH_lo"], "-", color=C_TEAL, lw=2.0,
             label=rf"Complex $\sigma$, $\rho={r125_t['rho']:.3f}$ ($\to 125.20\,\mathrm{{GeV}}$)")
    ax1.plot([14.0, 14.0], [r125_t["lamH_hi"][-1], r125_t["lamH_lo"][0]], ":", color=C_TEAL, lw=1.1)

    # Also plot induced portal lambda_p and lambda_s above M_R for rho=1.423
    ax1.plot(r125_t["log10_mu_hi"], r125_t["lamp_hi"], "-.", color=C_AMBER, lw=1.35, label=r"Portal $\lambda_p(\mu)$ ($\mu > M_R$)")
    ax1.plot(r125_t["log10_mu_hi"], r125_t["lams_hi"], ":", color=C_PURPLE, lw=1.45, label=r"Singlet $\lambda_s(\mu)$ ($\mu > M_R$)")

    ax1.axhline(0.0, color="#334155", lw=0.8, alpha=0.6)
    ax1.axvline(14.0, color=C_GRAY, ls=":", lw=0.9)
    ax1.text(13.65, 0.056, r"$M_R = 10^{14}\,\mathrm{GeV}$", ha="right", va="center", fontsize=7.0, color=C_GRAY)
    ax1.scatter([math.log10(172.69)], [0.12604], s=55, color=C_RED, zorder=6, label=r"Observed $m_H = 125.20\,\mathrm{GeV}$")

    ax1.set_xlim(2.0, 19.4)
    ax1.set_ylim(-0.025, 0.205)
    ax1.set_xlabel(r"Renormalization Scale $\log_{10}(\mu / \mathrm{GeV})$")
    ax1.set_ylabel(r"Quartic Couplings $\lambda_H, \lambda_p, \lambda_s$")
    ax1.set_title(r"(a) Two-Loop Running from $\lambda_i(M_P) = 0^+$ ($m_t = 172.57\,\mathrm{GeV}$)")
    ax1.grid(True, alpha=0.25, lw=0.6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.415, 0.99), frameon=True, framealpha=0.95, fontsize=6.0)
    despine(ax1)

    # Panel (b): Ranked strip plot of all 39 pre-registered K_0 candidates
    p4 = d06["part4_k0_null_hypothesis_audit"]
    target_K0 = p4["targets"]["K0_SM_nH1"]
    cands = p4["scored_candidates"]

    fam_meta = [
        ("F1_", r"F1: $\{6j\}/\{15j\}$ (7)", C_NAVY, "o", 3),
        ("F2_", r"F2: $K_5$ Plaquette (10)", C_TEAL, "s", 2),
        ("F3_", r"F3: $\mathrm{SU}(5)$/Connes (10)", C_PURPLE, "D", 1),
        ("F4_", r"F4: FRG DHR (12)", C_AMBER, "^", 0),
    ]
    ax2.axvspan(0.95 * target_K0, 1.05 * target_K0, color=C_RED, alpha=0.16, label=r"$\pm 5\%$ band ($0/39$)")
    ax2.axvspan(0.90 * target_K0, 1.10 * target_K0, color=C_AMBER, alpha=0.11, label=r"$\pm 10\%$ band ($1/39$)")
    ax2.axvline(target_K0, color=C_RED, ls="--", lw=1.4, label=rf"Target $K_0 = {target_K0:.2f}$ ($1/137.036$)")

    for pref, lbl, col, mk, ybase in fam_meta:
        sub = sorted([c["K0"] for c in cands if c["id"].startswith(pref)])
        # Small vertical jitter to prevent identical points from overlapping
        offsets = np.linspace(-0.24, 0.24, len(sub)) if len(sub) > 1 else [0.0]
        ax2.scatter(sub, ybase + offsets, s=34, color=col, marker=mk, edgecolor="white", lw=0.45, zorder=4)

    # Annotate the sole +-10% entry (2*pi = 6.283) and FRG DHR max cleanly outside the shaded band
    ax2.annotate(
        r"$2\pi = 6.283$ ($-7.6\%$)" "\n" r"$\alpha_{\mathrm{EM}}^{-1}(0)=129.1$",
        xy=(2.0 * math.pi, 2.21), xytext=(7.68, 2.48),
        fontsize=6.8, color=C_TEAL, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9),
    )
    ax2.annotate(
        r"FRG DHR max: $4.84$",
        xy=(4.8358, 0.24), xytext=(0.95, 0.56),
        fontsize=6.8, color=C_AMBER, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.9),
    )

    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_yticklabels([m[1] for m in reversed(fam_meta)], fontsize=7.6)
    ax2.set_xlim(-0.2, 10.6)
    ax2.set_ylim(-0.55, 3.55)
    ax2.set_xlabel(r"Predicted Bare Gauge Stiffness $K_0$ (in $8:7:5$ units)")
    ax2.set_title("(b) Pre-Registered $1/137$ Audit (39 Candidates)")
    ax2.grid(True, axis="x", alpha=0.25, lw=0.6)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=6.4)
    despine(ax2)

    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.14, top=0.89)
    out = FIG_DIR / "fig6_frg_higgs_and_k0_audit.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    d01 = load_json("01_minimal_jhalf_entropy_and_cdt_results.json")
    d02 = load_json("02_jhalf_simplex_to_sm32_and_k5_results.json")
    d03 = load_json("03_n_ribbon_bundling_crossover_results.json")
    d04 = load_json("04_graviton_masslessness_and_pachner_results.json")
    d05 = load_json("05_nonlinear_4d_gr_and_diffeos_results.json")
    d06 = load_json("06_frg_fixed_point_spectral_and_k0_audit_results.json")

    make_fig1(d01)
    make_fig2(d02)
    make_fig3(d03)
    make_fig4(d04)
    make_fig5(d05)
    make_fig6(d06)
    print("All 6 vector PDF figures generated cleanly!")


if __name__ == "__main__":
    main()
