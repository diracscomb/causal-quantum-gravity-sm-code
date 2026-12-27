"""
Generate the two publication-grade 4-panel figures for:
  "Causal Quantum Gravity from Quantum 2-Spheres"
  (Dillon Berger, December 2026)

Usage:
  python3 -W error anc/make_figures.py

Reads verified JSON outputs from the six companion scripts in anc/
(running any missing script automatically so clean-room builds work out of the box).
Outputs vector PDFs and 300-DPI PNGs to ../figures/.
"""

import json
import math
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "figures")
os.makedirs(OUT_DIR, exist_ok=True)

NAVY = "#1B365D"
TEAL = "#1F7A6E"
CRIMSON = "#A62639"
VIOLET = "#5B3E96"
AMBER = "#C47D1A"
SLATE = "#4A5568"
LIGHT_BG = "#F4F6F9"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8.6,
    "axes.titlesize": 9.0,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.78,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "grid.color": "#D5DBE3",
    "grid.linewidth": 0.45,
    "grid.alpha": 0.55,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


def load_json(json_name, script_name):
    jpath = os.path.join(SCRIPT_DIR, json_name)
    if not os.path.exists(jpath):
        spath = os.path.join(SCRIPT_DIR, script_name)
        subprocess.check_call([sys.executable, "-W", "error", spath], cwd=SCRIPT_DIR)
    with open(jpath, "r", encoding="utf-8") as f:
        return json.load(f)


def make_fig1(res_tet, res_twistor, res_bind, res_causal):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), dpi=300)
    fig.subplots_adjust(wspace=0.28, hspace=0.36)

    # (a) Four quantum 2-spheres dynamically bound into a rigid regular tetrahedron
    ax = axes[0, 0]
    rows_bind = res_bind["part1a_4sphere_dynamical_binding"]["large_j_scaling_J0"]
    js = np.array([row["j"] for row in rows_bind], dtype=float)
    v_rat = np.array([row["V_over_Vcl_casimir"] for row in rows_bind], dtype=float)
    sig_cos = np.array([row["sigma_cos_12_on_R"] for row in rows_bind], dtype=float)
    ls_ov = np.array([row["LS_regular_overlap_max_chiral"] for row in rows_bind], dtype=float)

    ax.plot(js, v_rat, "o-", color=NAVY, lw=1.8, ms=4.5, label=r"Volume ratio $\langle\hat{V}\rangle / V_{\mathrm{cl}}$")
    ax.plot(js, ls_ov, "s--", color=TEAL, lw=1.4, ms=3.8, label=r"Coherent overlap $|\langle \mathrm{reg}|R\rangle|^2$")
    ax.plot(js, sig_cos, "^-", color=CRIMSON, lw=1.5, ms=4.2, label=r"Angle width $\sigma(\cos\theta_{ab}) \propto j^{-1/2}$")
    ax.axhline(1.0, color=SLATE, ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlabel(r"Face spin $j$ (four closed quantum 2-spheres)")
    ax.set_ylabel("Dimensionless ratio / width")
    ax.set_ylim(0.0, 1.08)
    ax.set_title("(a) Rigid Regular Tetrahedron from Four Quantum 2-Spheres", loc="left", pad=6)
    ax.grid(True)
    ax.legend(loc="center right", frameon=True, framealpha=0.92)
    ax.annotate("99.97% coherent match\nat $j = 16$ (zero floppy modes)",
                xy=(16.0, 0.9997), xytext=(2.6, 0.72),
                fontsize=6.8, color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.85))

    # (b) Kostant-Steinberg face entropy vs logarithmic LQG entropy
    ax = axes[0, 1]
    rows_2c = res_tet["part2_gluing_and_kostant_area_law_audit"]["2C_entropy_vs_area_scaling_table"]
    ncs = np.array([row["Nc"] for row in rows_2c], dtype=float)
    s_lqg = np.array([row["S_LQG_ln_Nc"] for row in rows_2c], dtype=float)
    s_kos = np.array([row["S_Kostant_shelf"] for row in rows_2c], dtype=float)
    s_bh = np.array([row["S_BH_fuzzy_target"] for row in rows_2c], dtype=float)

    ax.loglog(ncs, s_bh, "--", color=SLATE, lw=1.5, label=r"Area law $A_{\mathrm{fuzzy}}/(4G) = \frac{\ln 2}{2} N_c^2$")
    ax.loglog(ncs, s_kos, "o-", color=NAVY, lw=1.8, ms=4.5, label=r"Kostant face shell $\frac{\ln 2}{2} N_c(N_c-1)$")
    ax.loglog(ncs, s_lqg, "s-", color=CRIMSON, lw=1.5, ms=4.2, label=r"Standard LQG face $\ln N_c$ (logarithmic)")
    ax.set_xticks([2, 5, 10, 20, 65])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0.32, 4.5e3)
    ax.set_xlabel(r"Face rank $N_c = 2j + 1$")
    ax.set_ylabel(r"Single-face entanglement entropy $S$")
    ax.set_title("(b) Kostant Face Area Law vs. Logarithmic LQG", loc="left", pad=6)
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.annotate(r"Locks $\gamma = \frac{\ln 2}{2\pi} \approx 0.1103$" + "\n" + r"($k_{\mathrm{U}(1)}/N^2 = 1.000\times$)",
                xy=(2.0, math.log(2.0)), xytext=(11.0, 0.72),
                fontsize=6.7, color=NAVY,
                bbox=dict(boxstyle="round,pad=0.25", fc=LIGHT_BG, ec=NAVY, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.85))

    # (c) Causal single-orientation Lorentzian SL(2,C) amplitude (gamma = 0.5)
    ax = axes[1, 0]
    g_entries = res_causal["part2A_engle_proper_vertex_projector"]["proper_vertex_boost_integral_by_gamma"]
    g05 = [e for e in g_entries if abs(e["gamma"] - 0.5) < 1e-6][0]
    scan = g05["scan_lambda_2_to_16"]
    lams = np.array([row["lambda"] for row in scan], dtype=float)
    re_y = np.array([row["Re_y_proper"] for row in scan], dtype=float) / g05["C21_exact_abs"]
    im_y = np.array([row["Im_y_proper"] for row in scan], dtype=float) / g05["C21_exact_abs"]
    abs_y = np.array([row["abs_y_proper"] for row in scan], dtype=float) / g05["C21_exact_abs"]

    ax.plot(lams, abs_y, "-", color=NAVY, lw=1.9, label=r"Causal $\sqrt{\lambda}\,|A_{\mathrm{proper}}| / |C_{21}| \to 1$")
    ax.plot(lams, re_y, "o-", color=TEAL, lw=1.35, ms=3.5, label=r"$\sqrt{\lambda}\,\mathrm{Re}\,A_{\mathrm{proper}}$ (pure Regge phase)")
    ax.plot(lams, im_y, "s--", color=VIOLET, lw=1.35, ms=3.5, label=r"$\sqrt{\lambda}\,\mathrm{Im}\,A_{\mathrm{proper}} \neq 0$ (no cosine)")
    ax.axhline(0.0, color=SLATE, lw=0.7, ls=":")
    ax.set_xlabel(r"Spin scale $\lambda$ ($\gamma = 1/2$, Lorentzian 4-simplex)")
    ax.set_ylabel(r"Normalized amplitude $\sqrt{\lambda}\,A / |C_{21}|$")
    ax.set_ylim(-1.62, 1.42)
    ax.set_title(r"(c) Causal Lorentzian $\mathrm{SL}(2,\mathbb{C})$ Amplitude (Zero Folded Saddles)", loc="left", pad=6)
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=1, fontsize=6.2)
    ax.text(15.7, 1.32, "Factored 2-simplex folded:\n50.5% $\\to 4.8\\times 10^{-8}\\%$",
            ha="right", va="top", fontsize=6.4, color=CRIMSON,
            bbox=dict(boxstyle="round,pad=0.22", fc="#FDF2F4", ec=CRIMSON, lw=0.6))

    # (d) Curved 4-simplex ring: coarse damping vs refined curved-Regge cure window
    ax = axes[1, 1]
    regimes = res_twistor["part3_multi_simplex_curvature_and_flatness"]["3C_interior_spin_sum_flatness_and_cure"]["scaling_regimes"]
    for key, label, col, sty, mk in [
        ("interior_cure_p0.75", r"Refined curved ($\varepsilon_t \propto \lambda^{-3/4}$)", TEAL, "-", "o"),
        ("critical_cure_p0.5", r"Critical cure ($\varepsilon_t \propto \lambda^{-1/2}$)", NAVY, "--", "s"),
        ("coarse_p0", r"Fixed coarse mesh ($\varepsilon_t = 0.5$, 196D)", AMBER, "-.", "^"),
    ]:
        rows_r = regimes[key]
        xl = np.array([row["lambda"] for row in rows_r], dtype=float)
        yl = np.array([row["suppression_196D"] for row in rows_r], dtype=float)
        ax.semilogx(xl, yl, sty + mk, color=col, lw=1.6, ms=4.2, label=label)

    # Also show frozen 176D coarse collapse for contrast
    rows_c = regimes["coarse_p0"]
    ax.semilogx([row["lambda"] for row in rows_c],
                [row["suppression_176D"] for row in rows_c],
                ":d", color=CRIMSON, lw=1.35, ms=3.8, label=r"Frozen coarse ($\varepsilon_t = 0.5$, 176D)")
    ax.set_xlabel(r"Spin scale $\lambda$ (curved $K=4$ Lorentzian ring)")
    ax.set_ylabel(r"Curved amplitude retention $|Z(\varepsilon_t) / Z(0)|$")
    ax.set_ylim(-0.04, 1.08)
    ax.set_title("(d) Curved 4D Multi-Simplex Retention Window", loc="left", pad=6)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax.text(8.5e4, 0.90, r"$\Phi_{\mathrm{Regge}} = 142\text{ to }2530\,\mathrm{rad}$" + "\nunsuppressed (99.9%)",
            ha="right", va="top", fontsize=6.6, color=TEAL,
            bbox=dict(boxstyle="round,pad=0.22", fc="#EEF7F5", ec=TEAL, lw=0.6))

    pdf_path = os.path.join(OUT_DIR, "fig1_atoms_of_space_and_lorentzian_4d.pdf")
    png_path = os.path.join(OUT_DIR, "fig1_atoms_of_space_and_lorentzian_4d.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print("Wrote", pdf_path)


def make_fig2(res_tet, res_bind, res_grav):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), dpi=300)
    fig.subplots_adjust(wspace=0.29, hspace=0.37)

    # (a) Exact 10x10 4D Lorentzian spin-2 graviton propagator (graviton_propagator_and_uv)
    ax = axes[0, 0]
    g05 = res_grav["part2_lorentzian_sl2c_twistor_eprl_propagator"]["by_gamma"]["0.5000"]
    reg05 = res_grav["part1_exact_4d_lorentzian_regge_propagator"]["propagator_by_gamma"]["0.5000"]["by_lambda"]
    sc = g05["scaling_by_regime"]["regge_coherent"]["frob_by_lambda"]
    lams = np.array(sorted(int(k) for k in sc.keys()), dtype=float)
    f_eprl = np.array([sc[str(int(L))] for L in lams], dtype=float)
    f_regge = np.array([reg05[str(int(L))]["frob_norm"] for L in lams], dtype=float)
    sc_fix = g05["scaling_by_regime"]["norm_fixed_xi"]["frob_by_lambda"]
    f_fix = np.array([sc_fix[str(int(L))] for L in lams], dtype=float)

    ax.loglog(lams, f_regge, "-", color=NAVY, lw=2.0, label=r"Exact 4D linearized Regge ($\propto \lambda^{-1}$)")
    ax.loglog(lams, f_eprl, "o", color=TEAL, ms=6.2, mfc="white", mew=1.7,
              label=r"Lorentzian twistor EPRL (err $3.3\times 10^{-10}$)")
    ax.loglog(lams, f_fix, "s--", color=AMBER, lw=1.25, ms=4.2,
              label=r"Frozen-normal boundary (37% Frob. / 63% shear)")
    ax.set_xlabel(r"Area scale $\lambda \propto L^2 / \ell_P^2$")
    ax.set_ylabel(r"Propagator norm $\|G_{tt'}\|_F$")
    ax.set_title("(a) Single-Simplex 4D Graviton Propagator ($1/L^2$ Scaling)", loc="left", pad=6)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Small inset bar chart comparing 5 representative symmetry orbits at lam=1
    ax_in = ax.inset_axes([0.50, 0.45, 0.46, 0.43])
    orb_keys = ["BB_diag", "BS_adj", "BS_opp", "SS_diag", "SS_opp"]
    orb_lbls = ["BB", "BS", "BS*", "SS", "SS*"]
    orbs_R = g05["propagator_orbits_lam1"]["Regge"]
    orbs_E = g05["propagator_orbits_lam1"]["EPRL_regge_coherent"]
    x_pos = np.arange(len(orb_keys))
    ax_in.bar(x_pos - 0.18, [orbs_R[k]["abs"] for k in orb_keys], width=0.34, color=NAVY, label="Regge")
    ax_in.bar(x_pos + 0.18, [orbs_E[k]["abs"] for k in orb_keys], width=0.34, color=TEAL, label="EPRL")
    ax_in.set_xticks(x_pos)
    ax_in.set_xticklabels(orb_lbls, fontsize=5.8)
    ax_in.tick_params(axis="y", labelsize=5.8)
    ax_in.set_ylim(0.0, 0.42)
    ax_in.set_title(r"$|G|$ orbits (*non-adj.)", fontsize=6.2, pad=3)
    ax_in.legend(loc="upper left", frameon=False, fontsize=5.5, handlelength=1.0, borderpad=0.2)

    # (b) 1-Loop 4D Graviton Self-Energy UV Finiteness under SU(2)_q cutoff
    ax = axes[0, 1]
    rows_uv = res_grav["part3_1loop_bubble_and_su2q_uv_finiteness"]["3D_6D_riello_melon_by_k_CS"]["rows"]
    ks = np.array([row["k_CS"] for row in rows_uv], dtype=float)
    a1_h = np.array([row["alpha1_hard_rank"] for row in rows_uv], dtype=float) / 1e5
    a1_q = np.array([row["alpha1_SU2q"] for row in rows_uv], dtype=float) / 1e5
    a2_h = np.array([row["alpha2_hard_rank"] for row in rows_uv], dtype=float) / 1e5
    a2_q = np.array([row["alpha2_SU2q"] for row in rows_uv], dtype=float) / 1e5

    ax.loglog(ks, a2_h, "^:", color=CRIMSON, lw=1.35, ms=4.2, label=r"$\alpha = 2$ hard cutoff ($\propto k_{\mathrm{SU}(2)}^6$)")
    ax.loglog(ks, a2_q, "d--", color=AMBER, lw=1.45, ms=4.2, label=r"$\alpha = 2$ $\mathrm{SU}(2)_q$ ($230\times$ damped)")
    ax.loglog(ks, a1_h, "s-", color=NAVY, lw=1.6, ms=4.2, label=r"Canonical $\alpha = 1$ hard ($\propto \ln k_{\mathrm{SU}(2)}$)")
    ax.loglog(ks, a1_q, "o-", color=TEAL, lw=1.9, ms=4.8, label=r"Canonical $\alpha = 1$ $\mathrm{SU}(2)_q$ (mild finite)")
    ax.set_xlabel(r"De Sitter cutoff $k_{\mathrm{SU}(2)} = S_{\mathrm{dS}}/(2\pi\gamma) = S_{\mathrm{dS}}/\ln 2$")
    ax.set_ylabel(r"1-loop 4D melon surrogate $\Pi_{\mathrm{1\text{-}loop}} / 10^5$")
    ax.set_title("(b) 1-Loop 4D UV Finiteness via Finite-Rank Cutoff", loc="left", pad=6)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.2)
    ax.text(155.0, 2.5e2, r"At $S_{\mathrm{dS}}=2.9\times 10^{122}$:" + "\n" + r"$\ln k_{\mathrm{SU}(2)} = 282.4$ (benign)" + "\n" + r"$\delta_{\mathrm{IR}} < 3.6\times 10^{-62}$ (1 AU)",
            ha="right", va="center", fontsize=6.3, color=TEAL,
            bbox=dict(boxstyle="round,pad=0.22", fc="#EEF7F5", ec=TEAL, lw=0.6))

    # (c) Finite-T MCMC 3D flux-stabilized quantum-2-sphere crystallization (sphere_binding_and_3d_crystal)
    ax = axes[1, 0]
    mc32 = res_bind["part2_3d_bulk_matrix_foam"]["finite_T_MCMC_2C"]["M=32"]
    mc64 = res_bind["part2_3d_bulk_matrix_foam"]["finite_T_MCMC_2C"]["M=64"]
    g32 = np.array([row["Gamma_OCP"] for row in mc32], dtype=float)
    sl32 = np.array([100.0 * row["sliver_frac_mean"] for row in mc32], dtype=float)
    g64 = np.array([row["Gamma_OCP"] for row in mc64], dtype=float)
    sl64 = np.array([100.0 * row["sliver_frac_mean"] for row in mc64], dtype=float)
    cv64 = np.array([100.0 * row["nn_cv_mean"] for row in mc64], dtype=float)

    ax.semilogx(g64, sl64, "o-", color=NAVY, lw=1.9, ms=5.0, label=r"$M=64$ sliver fraction (%)")
    ax.semilogx(g32, sl32, "s--", color=TEAL, lw=1.5, ms=4.4, label=r"$M=32$ sliver fraction (%)")
    ax.semilogx(g64, cv64, "^-.", color=VIOLET, lw=1.4, ms=4.2, label=r"$M=64$ spacing variation CV (%)")
    ax.axhline(50.93, color=CRIMSON, ls=":", lw=1.1, label="Random 3D Poisson slivers (50.9%)")
    ax.set_xlabel(r"Inverse-temperature coupling $\Gamma = \beta Q_{\mathrm{eff}}^2 / a_{\mathrm{WS}}$")
    ax.set_ylabel("Sliver fraction / spacing CV (%)")
    ax.set_ylim(-1.0, 56.0)
    ax.set_title("(c) Auxiliary 3D Flux-Matrix Crystal (Zero Voids, $d_s = 2.95$)", loc="left", pad=6)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper right", bbox_to_anchor=(0.985, 0.87), frameon=True, framealpha=0.94)
    ax.text(920.0, 17.5, r"$T = 0$ minimum ($M=64$):" + "\n193/193 exact Delaunay\ntets (1.04% slivers)",
            ha="right", va="center", fontsize=6.3, color=NAVY,
            bbox=dict(boxstyle="round,pad=0.22", fc=LIGHT_BG, ec=NAVY, lw=0.6))

    # (d) Quantum bounce replacing the Big Bang (quantum_tetrahedron_and_bounce Part 4A exact curve)
    ax = axes[1, 1]
    bounce_free = res_tet["part4_gft_condensate_vs_600cell_bounce"]["4A_free_GFT_quantum_bounce"]
    V_min = bounce_free["V_min_exact"]
    V_j = bounce_free["V_j_from_Part1_j4"]
    G_N = bounce_free["G_Newton"]
    tau = np.linspace(-0.75, 0.75, 300)
    omega_gr = math.sqrt(12.0 * math.pi * G_N)
    V_bounce = V_min * np.cosh(omega_gr * tau)
    # True classical GR solutions to (V'/V)^2 = 12*pi*G are pure exponentials
    # V_cl^+/- = (1/2) V_min exp(+/- sqrt(12*pi*G) * tau), hitting V -> 0 as tau -> -/+ inf.
    V_cl_exp = 0.5 * V_min * np.exp(omega_gr * tau)
    V_cl_con = 0.5 * V_min * np.exp(-omega_gr * tau)

    ax.semilogy(tau, V_bounce / V_j, "-", color=NAVY, lw=2.0,
                label=r"Quantum tetrahedron fluid $N_{\mathrm{tet}}(\tau) = V(\tau)/V_j$")
    ax.semilogy(tau, V_cl_exp / V_j, "--", color=CRIMSON, lw=1.4,
                label=r"Classical GR branches ($V \propto e^{\pm\sqrt{12\pi G}\tau}$)")
    ax.semilogy(tau, V_cl_con / V_j, "--", color=CRIMSON, lw=1.4)
    ax.plot([0.0], [V_min / V_j], "o", color=TEAL, ms=6.2, zorder=5,
            label=r"Quantum bounce ($N_{\min} = 16.3$ tetrahedra)")
    ax.set_xlabel(r"Relational clock time $\tau - \tau_b$")
    ax.set_ylabel(r"Number of elementary tetrahedra $N_{\mathrm{tet}} = V / V_j$")
    ax.set_ylim(0.4, 3.0e3)
    ax.set_title("(d) Relational-Clock Quantum Bounce vs. Classical GR", loc="left", pad=6)
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper center", frameon=True, framealpha=0.92, fontsize=6.2)
    ax.text(0.0, 0.52, r"Matched GR $(V'/V)^2 = 12\pi G$" + "\n" + r"($\Lambda = 0,\,Q = 50$; ODE err $5.0\times 10^{-13}$)",
            ha="center", va="bottom", fontsize=6.1, color=TEAL,
            bbox=dict(boxstyle="round,pad=0.22", fc="#EEF7F5", ec=TEAL, lw=0.6))

    pdf_path = os.path.join(OUT_DIR, "fig2_graviton_propagator_uv_and_bounce.pdf")
    png_path = os.path.join(OUT_DIR, "fig2_graviton_propagator_uv_and_bounce.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print("Wrote", pdf_path)


# =============================================================================
# MATHEMATICAL-PHYSICS TECHNICAL FIGURE (FIG. 1 / fig0_geometric_overview)
# =============================================================================
from matplotlib.patches import Circle, FancyArrowPatch, Polygon


def _rot_mat(yaw, pitch, roll=0.0):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    Rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Rx @ Ry


def _plot_3d_sphere_curve(ax, pts3, R, center, radius,
                          front_col, back_col, lw_front=0.72, lw_back=0.45,
                          alpha_front=0.85, alpha_back=0.45,
                          ls_front="-", ls_back=(0, (2.4, 2.4)), zord=4.0):
    """Plot a 3D curve on the unit sphere split into front (solid) and back (dashed)."""
    s = pts3 @ R.T
    x = center[0] + radius * s[:, 0]
    y = center[1] + radius * s[:, 1]
    z = s[:, 2]

    def _emit(want_front):
        segs_x, segs_y = [], []
        cur_x, cur_y = [], []
        n = len(z)
        for i in range(n - 1):
            z0, z1 = z[i], z[i + 1]
            in0 = (z0 >= 0.0) if want_front else (z0 <= 0.0)
            in1 = (z1 >= 0.0) if want_front else (z1 <= 0.0)
            if in0 and in1:
                if not cur_x:
                    cur_x.append(x[i]); cur_y.append(y[i])
                cur_x.append(x[i + 1]); cur_y.append(y[i + 1])
            elif in0 and not in1:
                frac = z0 / (z0 - z1) if abs(z0 - z1) > 1e-12 else 0.5
                xi = x[i] + frac * (x[i + 1] - x[i])
                yi = y[i] + frac * (y[i + 1] - y[i])
                if not cur_x:
                    cur_x.append(x[i]); cur_y.append(y[i])
                cur_x.append(xi); cur_y.append(yi)
                segs_x.append(cur_x); segs_y.append(cur_y)
                cur_x, cur_y = [], []
            elif not in0 and in1:
                frac = z0 / (z0 - z1) if abs(z0 - z1) > 1e-12 else 0.5
                xi = x[i] + frac * (x[i + 1] - x[i])
                yi = y[i] + frac * (y[i + 1] - y[i])
                cur_x = [xi, x[i + 1]]; cur_y = [yi, y[i + 1]]
        if len(cur_x) >= 2:
            segs_x.append(cur_x); segs_y.append(cur_y)
        return segs_x, segs_y

    for sx, sy in zip(*_emit(False)):
        ax.plot(sx, sy, color=back_col, ls=ls_back, lw=lw_back, alpha=alpha_back, zorder=zord)
    for sx, sy in zip(*_emit(True)):
        ax.plot(sx, sy, color=front_col, ls=ls_front, lw=lw_front, alpha=alpha_front, zorder=zord + 0.15)


def _draw_wire_tet(ax, center, scale, R, face_fill="#F1F5F9", edge_col="#1B365D",
                   back_col="#94A3B8", lw_front=0.95, lw_back=0.60, face_alpha=0.55, zord=4.0):
    """Architectural orthographic 3D regular tetrahedron with front/back occlusion."""
    r_b = math.sqrt(8.0 / 9.0)
    verts = np.array([
        [0.0, 1.0, 0.0],
        [r_b * math.cos(math.radians(76.0)),  -1.0 / 3.0, r_b * math.sin(math.radians(76.0))],
        [r_b * math.cos(math.radians(196.0)), -1.0 / 3.0, r_b * math.sin(math.radians(196.0))],
        [r_b * math.cos(math.radians(-44.0)), -1.0 / 3.0, r_b * math.sin(math.radians(-44.0))],
    ]) * scale
    p3 = verts @ R.T
    p2 = p3[:, :2] + center[None, :]
    faces = [(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 2, 3)]
    all_edges = [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3), (3, 1)]
    front_edges = set()
    face_meta = []
    for f_i, (a, b, c) in enumerate(faces):
        fc3 = (p3[a] + p3[b] + p3[c]) / 3.0
        cr = np.cross(p3[b] - p3[a], p3[c] - p3[a])
        nrm = cr / max(1e-12, float(np.linalg.norm(cr)))
        if float(np.dot(nrm, fc3)) < 0.0:
            nrm = -nrm
        is_front = (nrm[2] > 0.0)
        if is_front:
            for u, v in [(a, b), (b, c), (c, a)]:
                front_edges.add((min(u, v), max(u, v)))
        face_meta.append((f_i, (a, b, c), fc3, nrm, is_front))

    # Back hidden edges
    for u, v in all_edges:
        if (min(u, v), max(u, v)) not in front_edges:
            ax.plot([p2[u, 0], p2[v, 0]], [p2[u, 1], p2[v, 1]],
                    color=back_col, ls=(0, (3.2, 2.4)), lw=lw_back, alpha=0.80, zorder=zord)

    # Subtle matte planar shading on front faces (distinct light tint per plane, zero gloss)
    light = np.array([-0.38, 0.55, 0.74]); light /= np.linalg.norm(light)
    f_rgb = matplotlib.colors.to_rgb(face_fill)
    for f_i, (a, b, c), fc3, nrm, is_front in face_meta:
        if is_front:
            lam = max(0.0, float(np.dot(nrm, light)))
            mix = 0.45 * lam
            col = tuple(f_rgb[k] + (1.0 - f_rgb[k]) * mix for k in range(3))
            ax.add_patch(Polygon(p2[[a, b, c]], closed=True, facecolor=col,
                                 edgecolor="none", alpha=face_alpha, zorder=zord + 0.2))

    # Crisp front edges
    for u, v in all_edges:
        if (min(u, v), max(u, v)) in front_edges:
            ax.plot([p2[u, 0], p2[v, 0]], [p2[u, 1], p2[v, 1]],
                    color=edge_col, lw=lw_front, alpha=0.95, zorder=zord + 0.5)

    return p3, p2, face_meta


def make_fig0_geometry():
    # Exact 1:1 print width matching LaTeX \textwidth (6.38 in)
    fig = plt.figure(figsize=(6.44, 5.66), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.04, 1.04],
                          left=0.014, right=0.986, top=0.946, bottom=0.016,
                          wspace=0.055, hspace=0.165)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    specs = [
        (ax_a, r"(a) Coherent Quantum 2-Sphere $S^2_j$ ($Q_j$ & Phase Field)"),
        (ax_b, r"(b) Minkowski Closure: Four Faces $\rightarrow$ Rigid Tetrahedron"),
        (ax_c, r"(c) Dual 4-Valent Spin Network & Entangling Cut $\Sigma$"),
    ]
    for ax, ttl in specs:
        ax.set_facecolor("#FFFFFF")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.75)
        ax.set_title(ttl, fontsize=8.7, pad=5.5, color="#0F172A")

    # =========================================================================
    # Panel (a): Orthographic Wireframe S^2 + Exact Husimi Q_j(theta) Contours
    #            + Exact Projected Symplectic Azimuthal Vector Field
    # =========================================================================
    ax = ax_a
    ax.set_ylim(-1.46, 1.44)
    ax.set_xlim(-1.87, 1.87)
    c_a = np.array([-0.06, -0.02])
    r_a = 0.78
    j_val = 4.5
    Ra = _rot_mat(yaw=math.radians(14.0), pitch=math.radians(28.0), roll=math.radians(-5.0))

    # Flat architectural paper sphere interior + crisp silhouette
    base_circ = Circle(c_a, r_a, facecolor="#F8FAFC", edgecolor="none", zorder=2.0)
    ax.add_patch(base_circ)
    rim_circ = Circle(c_a, r_a, facecolor="none", edgecolor=NAVY, lw=1.08, zorder=5.2)
    ax.add_patch(rim_circ)

    # Full mathematical spherical graticule: 6 meridians + 5 parallels
    ts = np.linspace(0.0, 2.0 * math.pi, 240)
    for phi_deg in range(0, 180, 30):
        ph = math.radians(phi_deg)
        mer = np.column_stack([math.cos(ph) * np.sin(ts), np.cos(ts), math.sin(ph) * np.sin(ts)])
        _plot_3d_sphere_curve(ax, mer, Ra, c_a, r_a,
                              front_col="#94A3B8", back_col="#CBD5E1",
                              lw_front=0.45, lw_back=0.36, alpha_front=0.68, alpha_back=0.48, zord=3.0)
    for th_deg in (30, 60, 90, 120, 150):
        th = math.radians(th_deg)
        par = np.column_stack([math.sin(th) * np.cos(ts),
                               np.full_like(ts, math.cos(th)),
                               math.sin(th) * np.sin(ts)])
        is_eq = (th_deg == 90)
        _plot_3d_sphere_curve(ax, par, Ra, c_a, r_a,
                              front_col="#475569" if is_eq else "#94A3B8",
                              back_col="#94A3B8" if is_eq else "#CBD5E1",
                              lw_front=0.78 if is_eq else 0.45,
                              lw_back=0.52 if is_eq else 0.36,
                              alpha_front=0.88 if is_eq else 0.65,
                              alpha_back=0.55 if is_eq else 0.45, zord=3.1)

    # Exact Husimi Q-function contours: Q_j(theta) = cos^{4j}(theta/2) = level
    # Levels 0.15, 1/e (0.368), 0.55, 0.78 drawn outermost -> innermost
    q_levels = [
        (0.15, "#CCFBF1", 0.32, TEAL, 0.62, "-"),
        (math.exp(-1.0), "#99F6E4", 0.38, TEAL, 0.92, "--"),
        (0.55, "#5EEAD4", 0.36, TEAL, 0.72, "-"),
        (0.78, "#2DD4BF", 0.42, "#0F766E", 0.78, "-"),
    ]
    cap_phi = np.linspace(0.0, 2.0 * math.pi, 180)
    contour_1e_2d = None
    for lvl, fill_c, alf, edge_c, lw_c, ls_c in q_levels:
        th_lvl = 2.0 * math.acos(lvl ** (1.0 / (4.0 * j_val)))
        c3 = np.column_stack([
            math.sin(th_lvl) * np.cos(cap_phi),
            np.full_like(cap_phi, math.cos(th_lvl)),
            math.sin(th_lvl) * np.sin(cap_phi),
        ])
        cs = c3 @ Ra.T
        c2 = np.column_stack([c_a[0] + r_a * cs[:, 0], c_a[1] + r_a * cs[:, 1]])
        poly = Polygon(c2, closed=True, facecolor=fill_c, edgecolor="none", alpha=alf, zorder=3.6)
        poly.set_clip_path(base_circ)
        ax.add_patch(poly)
        _plot_3d_sphere_curve(ax, c3, Ra, c_a, r_a,
                              front_col=edge_c, back_col=edge_c,
                              lw_front=lw_c, lw_back=0.45, alpha_front=0.92, alpha_back=0.40,
                              ls_front=ls_c, ls_back=(0, (2, 2)), zord=4.2)
        if abs(lvl - math.exp(-1.0)) < 1e-6:
            contour_1e_2d = c2

    # Exact 1/sqrt(j) polar width circle (solid crisp ring)
    sig_th = 1.0 / math.sqrt(j_val)
    sig3 = np.column_stack([
        math.sin(sig_th) * np.cos(cap_phi),
        np.full_like(cap_phi, math.cos(sig_th)),
        math.sin(sig_th) * np.sin(cap_phi),
    ])
    _plot_3d_sphere_curve(ax, sig3, Ra, c_a, r_a,
                          front_col=NAVY, back_col=NAVY,
                          lw_front=0.82, lw_back=0.45, alpha_front=0.88, alpha_back=0.35, zord=4.35)

    # Exact projected azimuthal symplectic phase-gradient vector field:
    # e_phi(theta, phi) = (-sin phi, 0, cos phi) along front-hemisphere parallels
    # (magnitude visually proportional to sin(theta) * tan(theta/2) capped gently for legibility)
    vec_sample_pt = None
    for th_deg, phis_deg in [
        (58.0,  [-30.0, 5.0, 40.0, 75.0, 110.0]),
        (90.0,  [-35.0, 0.0, 35.0, 70.0, 105.0, 140.0]),
        (122.0, [-15.0, 20.0, 55.0, 90.0, 125.0]),
    ]:
        th = math.radians(th_deg)
        for ph_deg in phis_deg:
            ph = math.radians(ph_deg)
            p3 = np.array([math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph)])
            # Azimuthal tangent vector in direction of increasing phase (-phi -> rightward on front)
            t3 = np.array([math.sin(ph), 0.0, -math.cos(ph)])
            ps = p3 @ Ra.T
            if ps[2] < 0.24:
                continue
            ts_proj = (t3 @ Ra.T)[:2]
            p2_0 = c_a + r_a * ps[:2]
            # Vector length scales gently with local phase density (crisp tangent arrows)
            v_len = 0.22 * (0.76 + 0.32 * math.sin(th))
            p2_1 = p2_0 + v_len * ts_proj
            arr = FancyArrowPatch(p2_0 - 0.35 * v_len * ts_proj, p2_1 - 0.35 * v_len * ts_proj,
                                  arrowstyle="-|>,head_length=2.5,head_width=1.4",
                                  color=CRIMSON, lw=0.76, alpha=0.88, zorder=4.8)
            ax.add_patch(arr)
            if abs(th_deg - 90.0) < 1e-3 and abs(ph_deg - 35.0) < 1e-3:
                vec_sample_pt = p2_1 - 0.35 * v_len * ts_proj

    # Subtle internal Cartesian axes + bold unit spin normal n_hat
    for ax_v, lbl_ax in [(np.array([1.0, 0.0, 0.0]), None), (np.array([0.0, 0.0, 1.0]), None)]:
        v_s = ax_v @ Ra.T
        p_end = c_a + r_a * v_s[:2]
        ax.plot([c_a[0], p_end[0]], [c_a[1], p_end[1]], color="#94A3B8", ls=":", lw=0.55, alpha=0.65, zorder=3.3)

    pole_s = np.array([0.0, 1.0, 0.0]) @ Ra.T
    p_pole = c_a + r_a * pole_s[:2]
    p_tip = c_a + (1.56 * r_a) * pole_s[:2]
    ax.scatter([c_a[0]], [c_a[1]], s=9, color=NAVY, zorder=4.9)
    ax.plot([c_a[0], p_pole[0]], [c_a[1], p_pole[1]], color=NAVY, ls=":", lw=0.85, alpha=0.75, zorder=4.9)
    ax.scatter([p_pole[0]], [p_pole[1]], s=11, color=TEAL, zorder=5.4)
    ax.add_patch(FancyArrowPatch(p_pole, p_tip,
                                 arrowstyle="-|>,head_length=4.6,head_width=2.5",
                                 color=NAVY, lw=1.35, zorder=5.6))
    ax.text(p_tip[0] + 0.09, p_tip[1] - 0.02, r"$\hat{n}$",
            color=NAVY, fontsize=8.6, ha="left", va="center", zorder=8)

    # Clean mathematical leader annotations
    left_idx = int(np.argmin(contour_1e_2d[:, 0]))
    p_c1e = contour_1e_2d[left_idx]
    ax.annotate(r"Husimi $Q_j(\theta)$" + "\n" + r"$\cos^{4j}(\theta/2)$" + "\n" + r"$\sigma_\theta = j^{-1/2}$",
                xy=(p_c1e[0] - 0.02, p_c1e[1] + 0.02),
                xytext=(-1.78, 0.78),
                fontsize=6.8, color="#0F766E", ha="left", va="center", linespacing=1.18,
                arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.65, shrinkA=2, shrinkB=2),
                zorder=8)

    if vec_sample_pt is not None:
        ax.annotate(r"phase flow" + "\n" + r"$\vec{J}=Q\nabla\arg\psi$",
                    xy=(vec_sample_pt[0] + 0.03, vec_sample_pt[1] - 0.01),
                    xytext=(0.86, -0.34),
                    fontsize=6.8, color=CRIMSON, ha="left", va="center", linespacing=1.18,
                    arrowprops=dict(arrowstyle="-", color=CRIMSON, lw=0.65, shrinkA=2, shrinkB=2),
                    zorder=8)

    ax.text(0.0, -1.07, r"$j = 4.5\;(N_c = 10),\;\;\sigma_\theta = 0.47\,\mathrm{rad}$",
            color="#0F172A", fontsize=7.6, ha="center", va="center")
    ax.text(0.0, -1.30, r"Area $A_j = 8\pi\gamma\ell_P^2\,(j + \frac{1}{2})$; Kostant shell $R_\rho$",
            color="#475569", fontsize=7.0, ha="center", va="center")

    # =========================================================================
    # Panel (b): Architectural 3D Regular Tetrahedron + Area Bivectors A_a
    # =========================================================================
    ax = ax_b
    ax.set_ylim(-1.58, 1.50)
    ax.set_xlim(-2.00, 2.00)
    c_b = np.array([0.0, 0.22])
    Rb = _rot_mat(yaw=math.radians(-6.0), pitch=math.radians(22.0))

    v3, v2, face_meta = _draw_wire_tet(ax, c_b, scale=0.88, R=Rb,
                                       face_fill="#E2E8F0", edge_col=NAVY, back_col="#94A3B8",
                                       lw_front=1.22, lw_back=0.78, face_alpha=0.58, zord=3.0)

    # Central 4-valent intertwiner vertex i_0
    ax.scatter([c_b[0]], [c_b[1]], s=22, color="#FFFFFF", edgecolors=NAVY, lw=1.18, zorder=5.0)
    ax.text(c_b[0] + 0.10, c_b[1] + 0.08, r"$i_0$", color=NAVY, fontsize=7.6, ha="left", va="bottom", zorder=7.0)

    # Exact outward area-bivector normals A_a = A_a n_a from each face centroid
    # 0=(0,1,2) front-left, 1=(0,3,1) front-right, 2=(0,2,3) back-upper, 3=(1,2,3) bottom
    norm_specs = [
        (TEAL,      r"$\vec{A}_1$", (-0.24,  0.06), 0.80, True),
        (TEAL,      r"$\vec{A}_2$", ( 0.24,  0.06), 0.80, True),
        ("#64748B", r"$\vec{A}_3$", (-0.24,  0.08), 0.94, False),
        (NAVY,      r"$\vec{A}_4$", ( 0.25, -0.02), 0.68, True),
    ]
    for f_i, (a, b, c), fc3, nrm, is_front in face_meta:
        col, lbl, (ldx, ldy), length, bold = norm_specs[f_i]
        p_fc = c_b + fc3[:2]
        p_tip = c_b + (fc3 + length * nrm)[:2]
        z_n = 5.4 if bold else 2.2
        ax.plot([c_b[0], p_fc[0]], [c_b[1], p_fc[1]],
                color=col, ls=":", lw=0.78, alpha=0.72, zorder=3.8 if bold else 2.1)
        ax.scatter([p_fc[0]], [p_fc[1]], s=11, color=col, zorder=z_n - 0.1)
        ax.add_patch(FancyArrowPatch(p_fc, p_tip,
                                     arrowstyle="-|>,head_length=4.6,head_width=2.5",
                                     color=col, lw=1.32 if bold else 0.96,
                                     ls="-" if bold else "--", alpha=0.95 if bold else 0.78,
                                     zorder=z_n))
        ax.text(p_tip[0] + ldx, p_tip[1] + ldy, lbl,
                color=col, fontsize=8.2, ha="center", va="center", zorder=8.0)

    # Clean dihedral-angle note in open upper-right space (zero box collision!)
    ax.text(1.78, 1.18, r"$\cos\theta_{ab} = -\frac{1}{3}$" + "\n" + r"$(\theta_{ab} = 109.5^\circ)$",
            color="#475569", fontsize=7.2, ha="right", va="top", linespacing=1.28, zorder=7.0)

    ax.text(0.0, -1.14, r"Closure: $\sum_{a=1}^{4} A_a \hat{n}_a = 0$ (rigid; 0 floppy modes)",
            color="#0F172A", fontsize=7.6, ha="center", va="center")
    ax.text(0.0, -1.40, r"Dual 4-valent intertwiner $i_0$ with orthogonal face bivectors $\vec{A}_a$",
            color="#475569", fontsize=6.9, ha="center", va="center")

    # =========================================================================
    # Panel (c): Dual 4-Valent Spin Network, Shared Face Gluing & Cut Sigma
    # =========================================================================
    ax = ax_c
    ax.set_ylim(-2.42, 2.42)
    ax.set_xlim(-3.45, 8.65)
    Rc = _rot_mat(yaw=math.radians(-10.0), pitch=math.radians(20.0))
    c0 = np.array([-0.42, -0.04])

    # Central architectural tetrahedron tau_0
    _draw_wire_tet(ax, c0, scale=0.52, R=Rc, face_fill="#E0F2FE", edge_col=NAVY,
                   back_col="#94A3B8", lw_front=1.05, lw_back=0.62, face_alpha=0.58, zord=4.5)
    ax.scatter([c0[0]], [c0[1]], s=24, color=NAVY, edgecolors="#FFFFFF", lw=0.65, zorder=6.0)
    ax.text(c0[0], c0[1] - 0.56, r"$\tau_0$", color=NAVY, fontsize=7.6, ha="center", va="top", zorder=7.5)

    # Four neighboring wireframe tetrahedra connected by straight dual links through shared triangles
    nb_specs = [
        (math.radians(32.0),   2.18, r"$\tau_1$"),
        (math.radians(148.0),  2.18, r"$\tau_2$"),
        (math.radians(-146.0), 2.12, r"$\tau_3$"),
        (math.radians(-32.0),  2.12, r"$\tau_4$"),
    ]
    r_cut = 1.09
    cut_pts = []

    for idx_nb, (ang, dist_nb, t_lbl) in enumerate(nb_specs):
        u = np.array([math.cos(ang), math.sin(ang)])
        perp = np.array([-u[1], u[0]])
        nb_c = c0 + dist_nb * u

        # Neighbor wireframe tetrahedron (muted technical slate)
        _draw_wire_tet(ax, nb_c, scale=0.42, R=Rc, face_fill="#F1F5F9", edge_col="#475569",
                       back_col="#CBD5E1", lw_front=0.82, lw_back=0.50, face_alpha=0.55, zord=4.2)
        ax.scatter([nb_c[0]], [nb_c[1]], s=16, color="#475569", edgecolors="#FFFFFF", lw=0.55, zorder=5.8)
        ax.text(nb_c[0] + 0.44 * u[0], nb_c[1] + 0.44 * u[1], t_lbl,
                color="#475569", fontsize=7.1, ha="center", va="center", zorder=7.0)

        # Short open external dual half-edges (dashed continuation ticks, zero balls)
        for d_ang in (-1.05, 1.05):
            u_ext = np.array([math.cos(ang + d_ang), math.sin(ang + d_ang)])
            p_ext0 = nb_c + 0.16 * u_ext
            p_ext1 = nb_c + 0.56 * u_ext
            ax.plot([p_ext0[0], p_ext1[0]], [p_ext0[1], p_ext1[1]],
                    color="#94A3B8", ls=(0, (2.2, 2.0)), lw=0.78, zorder=4.0)

        # Crisp dual spin-network edge connecting i_0 to neighbor intertwiner
        ax.plot([c0[0], nb_c[0]], [c0[1], nb_c[1]],
                color=TEAL, lw=1.28, alpha=0.92, zorder=5.2)

        # Shared face interface plane (perpendicular projected triangle/bar at midpoint)
        mid = c0 + r_cut * u
        p_t1 = mid + 0.24 * perp + 0.06 * u
        p_t2 = mid - 0.24 * perp - 0.06 * u
        p_t3 = mid + 0.14 * perp - 0.11 * u
        p_t4 = mid - 0.14 * perp + 0.11 * u
        ax.add_patch(Polygon([p_t1, p_t3, p_t2, p_t4], closed=True,
                             facecolor="#CCFBF1", edgecolor=TEAL, lw=0.72, alpha=0.72, zorder=5.6))

        # Antiparallel face-normal ticks on lower-left link & (j, R_rho) on lower-right link (clean symmetry)
        if idx_nb == 2:
            off_p = 0.34 * perp
            ax.annotate("", xy=mid - 0.28 * u + off_p, xytext=mid - 0.04 * u + off_p,
                        arrowprops=dict(arrowstyle="<-", color=NAVY, lw=0.72), zorder=7.2)
            ax.annotate("", xy=mid + 0.28 * u + off_p, xytext=mid + 0.04 * u + off_p,
                        arrowprops=dict(arrowstyle="<-", color=NAVY, lw=0.72), zorder=7.2)
            ax.text(mid[0] + 0.24, mid[1] - 0.44, r"$\hat{n}_a + \hat{n}'_a = 0$",
                    color=NAVY, fontsize=6.8, ha="center", va="top", zorder=7.5)
        if idx_nb == 3:
            ax.text(mid[0] + 0.16, mid[1] - 0.44, r"$(j,\,R_\rho)$",
                    color=TEAL, fontsize=6.8, ha="center", va="top", zorder=7.5)

        cut_pts.append(mid)

    # Crisp dashed crimson entangling surface Sigma crossing the M shared faces
    th_cut = np.linspace(0.0, 2.0 * math.pi, 220)
    ax.plot(c0[0] + r_cut * np.cos(th_cut), c0[1] + r_cut * np.sin(th_cut),
            color=CRIMSON, ls=(0, (4.5, 2.8)), lw=1.42, alpha=0.95, zorder=6.8)
    for cp in cut_pts:
        ax.scatter([cp[0]], [cp[1]], s=34, color="#FFFFFF", edgecolors=CRIMSON, lw=1.25, zorder=7.3)

    ax.text(c0[0], c0[1] + r_cut + 0.22, r"entangling surface $\Sigma$",
            color=CRIMSON, fontsize=7.8, ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.88), zorder=8.0)

    # Right side: clean technical legend + crisp framed mathematical area-law box
    x_div = 2.86
    x0 = 3.24
    ax.plot([x_div, x_div], [-2.10, 2.10], color="#CBD5E1", lw=0.80, zorder=2)
    ax.text(x0, 1.82, r"Dual Triangulation & Area-Law Scaling",
            color="#0F172A", fontsize=8.4, ha="left", va="center")

    # Legend item 1: wireframe tetrahedron + node
    _draw_wire_tet(ax, np.array([x0 + 0.22, 1.08]), scale=0.23, R=Rc,
                   face_fill="#E0F2FE", edge_col=NAVY, back_col="#94A3B8",
                   lw_front=0.82, lw_back=0.50, face_alpha=0.58, zord=6.0)
    ax.scatter([x0 + 0.22], [1.08], s=14, color=NAVY, zorder=6.6)
    ax.text(x0 + 0.62, 1.08, r"4-valent intertwiner node (quantum tetrahedron $\tau_0$)",
            color="#1E293B", fontsize=7.6, ha="left", va="center")

    # Legend item 2: dual spin link + shared face plane
    ax.plot([x0 - 0.02, x0 + 0.46], [0.34, 0.34], color=TEAL, lw=1.25, zorder=6.0)
    ax.add_patch(Polygon([[x0 + 0.16, 0.18], [x0 + 0.28, 0.18], [x0 + 0.28, 0.50], [x0 + 0.16, 0.50]],
                         closed=True, facecolor="#CCFBF1", edgecolor=TEAL, lw=0.70, alpha=0.78, zorder=6.2))
    ax.text(x0 + 0.62, 0.34, r"Glued singlet face $f$ ($\hat{n}_a + \hat{n}'_a = 0$, $\mathcal{H}_f = R_\rho$)",
            color="#1E293B", fontsize=7.6, ha="left", va="center")

    # Legend item 3: crimson dashed surface + puncture dot
    ax.plot([x0 - 0.02, x0 + 0.46], [-0.40, -0.40], color=CRIMSON, ls=(0, (4.0, 2.4)), lw=1.35, zorder=6.0)
    ax.scatter([x0 + 0.22], [-0.40], s=30, color="#FFFFFF", edgecolors=CRIMSON, lw=1.20, zorder=6.5)
    ax.text(x0 + 0.62, -0.40, r"Entangling cut $\Sigma$ crossing $M$ shared faces",
            color="#1E293B", fontsize=7.6, ha="left", va="center")

    # Crisp mathematical theorem box (clean matte slate-navy framing)
    ax.text(x0, -1.42,
            r"Kostant shell entanglement across $\Sigma$:" + "\n"
            + r"$S_{\mathrm{EE}}(\Sigma) \;=\; M \cdot \frac{\ln 2}{2}\,N_c(N_c - 1) \;=\; \frac{A(\Sigma)}{4G}$",
            color=NAVY, fontsize=7.7, ha="left", va="center", linespacing=1.48,
            bbox=dict(boxstyle="round,pad=0.38", fc="#F8FAFC", ec=NAVY, lw=0.75), zorder=6.5)

    pdf_path = os.path.join(OUT_DIR, "fig0_geometric_overview.pdf")
    png_path = os.path.join(OUT_DIR, "fig0_geometric_overview.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print("Wrote", pdf_path)


def main():
    res_tet = load_json("quantum_tetrahedron_and_bounce_results.json", "quantum_tetrahedron_and_bounce.py")
    res_twistor = load_json("lorentzian_twistor_vertex_results.json", "lorentzian_twistor_vertex.py")
    res_bind = load_json("sphere_binding_and_3d_crystal_results.json", "sphere_binding_and_3d_crystal.py")
    res_causal = load_json("causal_orientation_projector_results.json", "causal_orientation_projector.py")
    res_grav = load_json("graviton_propagator_and_uv_results.json", "graviton_propagator_and_uv.py")
    make_fig0_geometry()
    make_fig1(res_tet, res_twistor, res_bind, res_causal)
    make_fig2(res_tet, res_bind, res_grav)


if __name__ == "__main__":
    main()
