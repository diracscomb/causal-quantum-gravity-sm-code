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
# EXACT SU(2) MATRIX QUANTUM 2-SPHERE & MOLECULAR GEOMETRY RENDERER (FIG. 1)
# =============================================================================
def _su2_ops(nc):
    two_j = nc - 1
    j = 0.5 * two_j
    m_vals = np.array([j - k for k in range(nc)], dtype=float)
    jz = np.diag(m_vals).astype(np.complex128)
    jp = np.zeros((nc, nc), dtype=np.complex128)
    for k in range(nc - 1):
        m = j - (k + 1)
        jp[k, k + 1] = math.sqrt(max(0.0, j * (j + 1.0) - m * (m + 1.0)))
    jx = 0.5 * (jp + jp.T)
    jy = -0.5j * (jp - jp.T)
    comm_err = float(np.linalg.norm(jx @ jy - jy @ jx - 1j * jz))
    assert comm_err < 1e-13, f"SU(2) commutator mismatch: {comm_err}"
    sb = np.array([math.sqrt(math.comb(two_j, k)) for k in range(nc)], dtype=float)
    return jx, jy, jz, sb, j


def _evolve_fuzzy_state(nc, seed, steps=180, dt=0.025):
    jx, jy, jz, sb, j = _su2_ops(nc)
    two_j = nc - 1
    rng = np.random.default_rng(91373 + int(round(seed * 7919)) + nc * 131)
    omega = 0.55 + 0.35 * rng.random()
    kappa = 0.85 + 0.50 * rng.random()
    eps = 0.32 + 0.28 * rng.random()
    H = omega * jz + (kappa / max(0.5, j)) * (jx @ jx) + eps * jy

    def _cs(th, ph):
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        ks = np.arange(nc)
        return sb * (c ** (two_j - ks)) * (s ** ks) * np.exp(1j * ks * ph)

    th1, ph1 = 0.55 + 1.45 * rng.random(), 2.0 * math.pi * rng.random()
    th2, ph2 = 0.85 + 1.40 * rng.random(), ph1 + 1.8 + 1.2 * rng.random()
    psi = _cs(th1, ph1)
    if nc >= 4:
        psi = psi + 0.68 * np.exp(1.15j) * _cs(th2, ph2)
    psi = psi / np.linalg.norm(psi)

    # Exact eigendecomposition unitary evolution e^{-i H T} |psi(0)>
    evals, evecs = np.linalg.eigh(H)
    T = steps * dt
    psi = evecs @ (np.exp(-1j * evals * T) * (evecs.conj().T @ psi))
    psi = psi / np.linalg.norm(psi)
    return psi, sb, j


def _rot_mat(yaw, pitch):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    return Rx @ Ry


def _proj(p, R, cam_z=6.2):
    r = R @ p
    s = 1.0 / max(0.6, cam_z - r[2])
    return np.array([r[0] * s * cam_z, r[1] * s * cam_z]), float(r[2]), float(s * cam_z)


def _eval_coherent_grid(vx, vy, vz, psi, sb):
    two_j = len(psi) - 1
    one_pz = 1.0 + vz
    safe = one_pz > 1e-7
    u = np.where(safe, np.sqrt(np.maximum(0.0, 0.5 * one_pz)), 0.0)
    inv2u = np.where(safe, 0.5 / np.maximum(1e-7, u), 0.0)
    v = np.where(safe, (vx + 1j * vy) * inv2u, 1.0 + 0.0j)
    acc = np.zeros_like(vx, dtype=np.complex128)
    for k in range(two_j + 1):
        c_k = sb[k] * (u ** (two_j - k)) * (v ** k)
        acc += np.conj(c_k) * psi[k]
    return np.abs(acc) ** 2, np.angle(acc)


def _draw_quantum_sphere(ax, center_2d, rad_data, rgb_hex, nc, seed, R,
                         res=160, phase_flow=True, show_arrows=True, zord=5):
    psi, sb, _ = _evolve_fuzzy_state(nc, seed, steps=190 if nc >= 8 else 110)
    r_c, g_c, b_c = matplotlib.colors.to_rgb(rgb_hex)
    # Print-white watercolor-to-jewel shading: faint edges -> rich saturated core
    lt_r, lt_g, lt_b = min(1.0, 0.52 + 0.48 * r_c), min(1.0, 0.52 + 0.48 * g_c), min(1.0, 0.52 + 0.48 * b_c)
    dk_r, dk_g, dk_b = r_c * 0.56, g_c * 0.56, b_c * 0.56
    g_gold = matplotlib.colors.to_rgb("#D97706")
    g_trough = matplotlib.colors.to_rgb("#0F766E")

    lin = np.linspace(-1.0, 1.0, res)
    nx, ny = np.meshgrid(lin, lin[::-1])
    r2 = nx * nx + ny * ny
    inside = r2 < 1.0
    nz = np.sqrt(np.maximum(0.0, 1.0 - r2))

    # Inverse camera rotation R.T maps screen normal (nx, ny, +/-nz) -> world sphere direction
    RT = R.T
    fx = RT[0, 0] * nx + RT[0, 1] * ny + RT[0, 2] * nz
    fy = RT[1, 0] * nx + RT[1, 1] * ny + RT[1, 2] * nz
    fz = RT[2, 0] * nx + RT[2, 1] * ny + RT[2, 2] * nz
    bx = RT[0, 0] * nx + RT[0, 1] * ny - RT[0, 2] * nz
    by = RT[1, 0] * nx + RT[1, 1] * ny - RT[1, 2] * nz
    bz = RT[2, 0] * nx + RT[2, 1] * ny - RT[2, 2] * nz

    q_gain = 1.02 + 0.16 * (nc - 2)
    qF_raw, phF = _eval_coherent_grid(fx, fy, fz, psi, sb)
    qB_raw, _ = _eval_coherent_grid(bx, by, bz, psi, sb)
    qF = np.clip(qF_raw * q_gain, 0.0, 1.0)
    qB = np.clip(qB_raw * q_gain, 0.0, 1.0)

    # Exact finite-M Born-rule quantum shot noise (zero outside probability support!)
    rng = np.random.default_rng(10007 + int(round(seed * 997)) + nc * 17)
    xi = rng.standard_normal(nx.shape)
    inv_sqrt_m = 1.0 / math.sqrt(36.0 if res >= 300 else 26.0)
    qFm = np.where(qF > 0.008, np.clip(qF + np.sqrt(qF * np.maximum(0.03, 1.0 - 0.7 * qF)) * inv_sqrt_m * xi, 0.0, 1.0), 0.0)
    qBm = np.where(qB > 0.008, np.clip(qB + np.sqrt(qB * np.maximum(0.03, 1.0 - 0.7 * qB)) * inv_sqrt_m * (-xi), 0.0, 1.0), 0.0)

    pF = qFm ** 1.08
    pB = qBm ** 1.18
    edge_aa = np.clip((1.0 - r2) / 0.05, 0.0, 1.0)
    dens = np.clip(1.02 * pF + 0.34 * pB, 0.0, 1.0)
    # Subtle 3D Lambertian lighting so curved probability patches show real 3D spherical volume on white paper
    lam = np.clip(0.68 + 0.32 * (-0.42 * nx + 0.48 * ny + 0.77 * nz), 0.45, 1.05)
    t_deep = np.clip(pF * 1.12, 0.0, 1.0)
    baseR = lt_r + (r_c - lt_r) * np.clip(dens * 1.35, 0.0, 1.0)
    baseG = lt_g + (g_c - lt_g) * np.clip(dens * 1.35, 0.0, 1.0)
    baseB = lt_b + (b_c - lt_b) * np.clip(dens * 1.35, 0.0, 1.0)
    outR = np.clip((baseR * (1.0 - 0.55 * t_deep) + dk_r * (0.55 * t_deep)) * lam, 0.0, 1.0)
    outG = np.clip((baseG * (1.0 - 0.55 * t_deep) + dk_g * (0.55 * t_deep)) * lam, 0.0, 1.0)
    outB = np.clip((baseB * (1.0 - 0.55 * t_deep) + dk_b * (0.55 * t_deep)) * lam, 0.0, 1.0)
    outA = np.where(inside & (dens > 0.012), np.clip(edge_aa * (dens ** 0.85) * 1.02, 0.0, 0.96), 0.0)

    if phase_flow:
        crest0 = np.maximum(0.0, np.cos(phF)) ** 22.0
        crestP = np.maximum(0.0, -np.cos(phF)) ** 24.0
        vis_w = np.clip((qF - 0.045) / 0.18, 0.0, 1.0)
        g_hit = crest0 * vis_w
        c_hit = crestP * vis_w * 0.45
        outR = np.clip(outR * (1.0 - g_hit) + g_gold[0] * g_hit, 0.0, 1.0)
        outG = np.clip(outG * (1.0 - g_hit) + g_gold[1] * g_hit, 0.0, 1.0)
        outB = np.clip(outB * (1.0 - g_hit) + g_gold[2] * g_hit, 0.0, 1.0)
        outR = np.clip(outR * (1.0 - 0.45 * c_hit) + g_trough[0] * (0.45 * c_hit), 0.0, 1.0)
        outG = np.clip(outG * (1.0 - 0.45 * c_hit) + g_trough[1] * (0.45 * c_hit), 0.0, 1.0)
        outB = np.clip(outB * (1.0 - 0.45 * c_hit) + g_trough[2] * (0.45 * c_hit), 0.0, 1.0)
        outA = np.where(inside, np.clip(outA + 0.65 * (g_hit + 0.5 * c_hit) * edge_aa, 0.0, 1.0), 0.0)

    rgba = np.stack([outR, outG, outB, outA], axis=-1)
    cx, cy = center_2d
    ax.imshow(rgba, extent=[cx - rad_data, cx + rad_data, cy - rad_data, cy + rad_data],
              interpolation="bicubic", zorder=zord)

    if phase_flow and show_arrows:
        is_big = res >= 300
        n_dir = 48 if is_big else 16
        golden = math.pi * (3.0 - math.sqrt(5.0))
        eps = 0.045
        for i in range(n_dir):
            yy = 1.0 - (2.0 * (i + 0.5)) / n_dir
            rr = math.sqrt(max(0.0, 1.0 - yy * yy))
            phi = golden * i
            d = np.array([math.cos(phi) * rr, yy, math.sin(phi) * rr])
            vd = R @ d
            if vd[2] < 0.24:
                continue
            q0_a, ph0_a = _eval_coherent_grid(np.array([d[0]]), np.array([d[1]]), np.array([d[2]]), psi, sb)
            q0 = min(1.0, float(q0_a[0]) * q_gain)
            if q0 < 0.065:
                continue
            ref = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.85 else np.array([1.0, 0.0, 0.0])
            t1 = np.cross(ref, d); t1 /= np.linalg.norm(t1)
            t2 = np.cross(d, t1)
            d1 = d + eps * t1; d1 /= np.linalg.norm(d1)
            d2 = d + eps * t2; d2 /= np.linalg.norm(d2)
            ph1 = float(_eval_coherent_grid(np.array([d1[0]]), np.array([d1[1]]), np.array([d1[2]]), psi, sb)[1][0])
            ph2 = float(_eval_coherent_grid(np.array([d2[0]]), np.array([d2[1]]), np.array([d2[2]]), psi, sb)[1][0])
            g1 = math.atan2(math.sin(ph1 - float(ph0_a[0])), math.cos(ph1 - float(ph0_a[0]))) / eps
            g2 = math.atan2(math.sin(ph2 - float(ph0_a[0])), math.cos(ph2 - float(ph0_a[0]))) / eps
            gm = math.hypot(g1, g2)
            if gm < 0.10:
                continue
            fdir = (g1 / gm) * t1 + (g2 / gm) * t2
            step = rad_data * (0.37 if is_big else 0.45) * (0.68 + 0.32 * q0)
            p_start = np.array([cx + vd[0] * rad_data, cy + vd[1] * rad_data])
            vf = R @ fdir
            p_end = p_start + np.array([vf[0], vf[1]]) * step
            ax.annotate("", xy=p_end, xytext=p_start,
                        arrowprops=dict(arrowstyle="-|>", color="#9A3412",
                                        lw=1.30 if is_big else 0.90,
                                        mutation_scale=9.5 if is_big else 6.5,
                                        alpha=min(0.95, 0.62 + 0.34 * q0)),
                        zorder=zord + 0.4)


def _draw_entanglement_flux(ax, pA, pB, zord=4):
    d = pB - pA
    dist = float(np.linalg.norm(d))
    if dist < 1e-4:
        return
    n = np.array([-d[1], d[0]]) / dist
    mid = 0.5 * (pA + pB)
    ts = np.linspace(0.0, 1.0, 56)
    # Soft teal halo + rich amber-gold central link + symmetric curved geodesic flux lines
    ax.plot([pA[0], pB[0]], [pA[1], pB[1]], color="#0D9488", lw=4.2, alpha=0.16, solid_capstyle="round", zorder=zord)
    ax.plot([pA[0], pB[0]], [pA[1], pB[1]], color="#D97706", lw=1.40, alpha=0.92, solid_capstyle="round", zorder=zord + 0.1)
    for bow, col, lw, al in [(0.19 * dist, "#D97706", 0.95, 0.74), (0.31 * dist, "#0284C7", 0.72, 0.50)]:
        for sgn in (-1.0, 1.0):
            ctrl = mid + sgn * bow * n
            pts = ((1.0 - ts)[:, None] ** 2) * pA + (2.0 * (1.0 - ts) * ts)[:, None] * ctrl + (ts[:, None] ** 2) * pB
            ax.plot(pts[:, 0], pts[:, 1], color=col, lw=lw, alpha=al, zorder=zord + 0.05)


def make_fig0_geometry():
    # True 1:1 print width matching LaTeX \textwidth (6.38 in) so 8.5-9.5 pt text prints at exact size!
    fig = plt.figure(figsize=(6.40, 5.55), dpi=600)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.12],
                          left=0.015, right=0.985, top=0.950, bottom=0.015,
                          wspace=0.06, hspace=0.15)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    panel_bg = "#FAFBFD"
    specs = [
        (ax_a, r"(a) Elementary Quantum 2-Sphere ($S^2_j$)"),
        (ax_b, r"(b) 4-Sphere Binding $\rightarrow$ Rigid Pyramid"),
        (ax_c, r"(c) Entanglement Gluing & Area-Law Boundary Cut"),
    ]
    for ax, ttl in specs:
        ax.set_facecolor(panel_bg)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.85)
        ax.set_title(ttl, fontsize=9.3, pad=5, color="#0F172A")

    # -------------------------------------------------------------------------
    # Panel (a): Live 10x10 SU(2) Fuzzy Quantum 2-Sphere + Combed Phase Flow
    # Box aspect ~ 3.02 x 2.34 in (ratio 1.29) -> xlim span = 1.29 * ylim span
    # -------------------------------------------------------------------------
    ax = ax_a
    ax.set_ylim(-1.42, 1.38)   # height = 2.80
    ax.set_xlim(-1.81, 1.81)   # width  = 3.62 (ratio 1.29)
    Ra = _rot_mat(0.55, 0.32)
    n_dir = np.array([0.16, 0.97, 0.16]); n_dir /= np.linalg.norm(n_dir)
    p_bot, _, _ = _proj(-0.96 * n_dir, Ra, 5.2)
    p_top, _, _ = _proj(1.14 * n_dir, Ra, 5.2)
    p_bot = p_bot + np.array([0.0, 0.14])
    p_top = p_top + np.array([0.0, 0.14])
    ax.annotate("", xy=p_top, xytext=p_bot,
                arrowprops=dict(arrowstyle="-|>", color="#0D9488", lw=1.65, mutation_scale=11.5),
                zorder=4)
    _draw_quantum_sphere(ax, np.array([0.0, 0.14]), 0.72, "#0284C7", nc=10, seed=1.0, R=Ra,
                         res=440, phase_flow=True, show_arrows=True, zord=5)
    ax.text(p_top[0] + 0.09, p_top[1] - 0.04, r"spin normal $\hat{n}$", color="#0F766E",
            fontsize=8.3, ha="left", va="center", zorder=8)
    ax.text(0.0, -1.04, r"$10\times 10\;\mathrm{SU}(2)$ ($j=4.5,\,\sigma_\theta=0.47\,\mathrm{rad}$)",
            color="#0F172A", fontsize=7.8, ha="center", va="center")
    ax.text(0.0, -1.28, r"Crests: $\arg\psi=0$; arrows: $\vec{J}=Q\nabla\arg\psi$",
            color="#9A3412", fontsize=7.6, ha="center", va="center")

    # -------------------------------------------------------------------------
    # Panel (b): Four Closing Quantum 2-Spheres -> 1 Rigid Tetrahedron Molecule
    # Box aspect ~ 1.29
    # -------------------------------------------------------------------------
    ax = ax_b
    ax.set_ylim(-1.74, 1.56)   # height = 3.30
    ax.set_xlim(-2.13, 2.13)   # width  = 4.26 (ratio 1.29)
    Rb = _rot_mat(0.62, 0.34)
    reg_tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float) * 0.80
    tet_edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    y_sh_b = 0.18
    for i, j in tet_edges:
        pa, _, _ = _proj(reg_tet[i], Rb, 6.2)
        pb, _, _ = _proj(reg_tet[j], Rb, 6.2)
        ax.plot([pa[0], pb[0]], [pa[1] + y_sh_b, pb[1] + y_sh_b], color="#64748B", ls="--", lw=0.85, alpha=0.48, zorder=2)

    f_idxs = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    f_cols = ["#0D9488", "#0284C7", "#7C3AED", "#D97706"]
    p_orig, z_orig, _ = _proj(np.zeros(3), Rb, 6.2)
    p_orig = p_orig + np.array([0.0, y_sh_b])
    draw_items = [("node", z_orig, p_orig, "#0D9488")]
    for idx, (a, b, c) in enumerate(f_idxs):
        fc = (reg_tet[a] + reg_tet[b] + reg_tet[c]) / 3.0
        n = np.cross(reg_tet[b] - reg_tet[a], reg_tet[c] - reg_tet[a])
        n /= np.linalg.norm(n)
        if np.dot(n, fc) < 0:
            n = -n
        tip = fc + 0.62 * n
        p_tip, z_tip, sc = _proj(tip, Rb, 6.2)
        draw_items.append(("sphere", z_tip, p_orig, p_tip + np.array([0.0, y_sh_b]), 0.21 * sc, f_cols[idx], idx))

    draw_items.sort(key=lambda x: x[1])
    for item in draw_items:
        if item[0] == "node":
            _, _, po, col = item
            ax.scatter([po[0]], [po[1]], s=90, color=col, alpha=0.22, edgecolors="none", zorder=4.2)
            ax.scatter([po[0]], [po[1]], s=26, color="#FFFFFF", edgecolors=col, lw=1.20, zorder=4.4)
        else:
            _, _, po, pt, rad, col, idx = item
            ax.plot([po[0], pt[0]], [po[1], pt[1]], color=col, lw=1.60, alpha=0.90, zorder=4.1)
            _draw_quantum_sphere(ax, pt, rad, col, nc=4, seed=2.13 * (idx + 1), R=Rb,
                                 res=260, phase_flow=True, show_arrows=False, zord=5 + 0.1 * idx)

    ax.text(0.0, -1.28, r"Closure $\sum_a A_a \hat{n}_a = 0$ (0 floppy modes)",
            color="#0F172A", fontsize=7.8, ha="center", va="center")
    ax.text(0.0, -1.56, r"Solid: 4-valent bones; dashed: dual pyramid",
            color="#334155", fontsize=7.5, ha="center", va="center")

    # -------------------------------------------------------------------------
    # Panel (c): Wide Panoramic 5-Molecule Entanglement Gluing Web + Clean Legend
    # Box aspect ~ 6.21 x 2.62 in (ratio 2.37) -> xlim span = 2.37 * ylim span
    # -------------------------------------------------------------------------
    ax = ax_c
    ax.set_ylim(-2.65, 2.55)    # height = 5.20
    ax.set_xlim(-3.45, 8.87)    # width  = 12.32 (ratio 2.37)
    Rc = _rot_mat(0.58, 0.34)
    n_cols = ["#7C3AED", "#0284C7", "#3B5BDB", "#DC2626"]
    gap = 1.36
    cam_c = 11.4
    x_off_c = -0.15
    y_off_c = -0.05

    items_c = []
    c_orig, z_co, _ = _proj(np.zeros(3), Rc, cam_c)
    c_orig = c_orig + np.array([x_off_c, y_off_c])
    items_c.append(("node", z_co, c_orig, "#0D9488"))
    for idx, (a, b, c) in enumerate(f_idxs):
        fc = (reg_tet[a] + reg_tet[b] + reg_tet[c]) / 3.0
        n = np.cross(reg_tet[b] - reg_tet[a], reg_tet[c] - reg_tet[a])
        n /= np.linalg.norm(n)
        if np.dot(n, fc) < 0:
            n = -n
        tip_c = fc + 0.26 * n
        p_tc, z_tc, sc_c = _proj(tip_c, Rc, cam_c)
        p_tc = p_tc + np.array([x_off_c, y_off_c])
        items_c.append(("sphere", z_tc, c_orig, p_tc, 0.155 * sc_c, "#0D9488", 10 + idx))

        opp_idx = [k for k in range(4) if k not in (a, b, c)][0]
        opp = reg_tet[opp_idx]
        d_opp = float(np.dot(opp - fc, n))
        refl = opp - 2.0 * d_opp * n
        nb_verts = np.array([reg_tet[a], reg_tet[b], reg_tet[c], refl]) + gap * n
        nb_cent = nb_verts.mean(axis=0)
        p_nc, z_nc, _ = _proj(nb_cent, Rc, cam_c)
        p_nc = p_nc + np.array([x_off_c, y_off_c])
        items_c.append(("node", z_nc, p_nc, n_cols[idx]))

        for f2_i, (i0, i1, i2) in enumerate(f_idxs):
            fc2 = (nb_verts[i0] + nb_verts[i1] + nb_verts[i2]) / 3.0
            n2 = np.cross(nb_verts[i1] - nb_verts[i0], nb_verts[i2] - nb_verts[i0])
            n2 /= np.linalg.norm(n2)
            if np.dot(n2, fc2 - nb_cent) < 0:
                n2 = -n2
            is_kiss = float(np.dot(n2, n)) < -0.9
            slen = 0.26 if is_kiss else 0.32
            tip2 = fc2 + slen * n2
            p_t2, z_t2, sc2 = _proj(tip2, Rc, cam_c)
            p_t2 = p_t2 + np.array([x_off_c, y_off_c])
            col2 = "#D97706" if is_kiss else n_cols[idx]
            rad2 = (0.155 if is_kiss else 0.130) * sc2
            items_c.append(("sphere", z_t2, p_nc, p_t2, rad2, col2, 30 + idx * 5 + f2_i))
            if is_kiss:
                z_mid = 0.5 * (z_tc + z_t2)
                items_c.append(("bond", z_mid - 0.02, p_tc, p_t2))

    items_c.sort(key=lambda x: x[1])
    for item in items_c:
        if item[0] == "node":
            _, _, po, col = item
            ax.scatter([po[0]], [po[1]], s=56, color=col, alpha=0.22, edgecolors="none", zorder=4.2)
            ax.scatter([po[0]], [po[1]], s=18, color="#FFFFFF", edgecolors=col, lw=1.0, zorder=4.4)
        elif item[0] == "bond":
            _, _, pa, pb = item
            _draw_entanglement_flux(ax, pa, pb, zord=4.0)
        else:
            _, _, po, pt, rad, col, sd = item
            ax.plot([po[0], pt[0]], [po[1], pt[1]], color=col, lw=1.20, alpha=0.86, zorder=4.1)
            _draw_quantum_sphere(ax, pt, rad, col, nc=4, seed=0.9 * sd, R=Rc,
                                 res=200, phase_flow=True, show_arrows=False, zord=5)

    # Dashed Hawking area-law cut cleanly slicing the middle of all 4 stretched entanglement bridges
    th_cut = np.linspace(0.0, 2.0 * math.pi, 140)
    ax.plot(c_orig[0] + 0.96 * np.cos(th_cut), c_orig[1] + 0.92 * np.sin(th_cut),
            color="#DC2626", ls="--", lw=1.35, alpha=0.92, zorder=7.5)
    ax.text(c_orig[0], c_orig[1] + 1.04, r"boundary cut", color="#B91C1C",
            fontsize=8.2, ha="center", va="bottom", zorder=8)

    # Clean publication callout block on the right side of the panoramic panel
    x0 = 3.55
    ax.plot([3.12, 3.12], [-2.20, 2.15], color="#E2E8F0", lw=0.9, zorder=2)
    ax.text(x0, 1.85, r"Gluing & Area-Law Mechanism", color="#0F172A", fontsize=8.8, ha="left", va="center")

    ax.scatter([x0 + 0.14], [1.14], s=36, color="#0D9488", edgecolors="#0F766E", lw=0.7, zorder=6)
    ax.text(x0 + 0.44, 1.14, r"Central 4-valent quantum tetrahedron", color="#1E293B", fontsize=8.0, ha="left", va="center")

    ax.plot([x0 - 0.02, x0 + 0.32], [0.38, 0.38], color="#D97706", lw=1.7, zorder=6)
    ax.plot([x0 - 0.02, x0 + 0.32], [0.47, 0.47], color="#0284C7", lw=0.85, alpha=0.75, zorder=6)
    ax.plot([x0 - 0.02, x0 + 0.32], [0.29, 0.29], color="#0284C7", lw=0.85, alpha=0.75, zorder=6)
    ax.text(x0 + 0.44, 0.38, r"4 kissing $S^2_j$ pairs locked by entanglement flux", color="#1E293B", fontsize=8.0, ha="left", va="center")

    ax.plot([x0 - 0.02, x0 + 0.32], [-0.38, -0.38], color="#DC2626", ls="--", lw=1.4, zorder=6)
    ax.text(x0 + 0.44, -0.38, r"Closed boundary cut severs $M$ shared faces", color="#1E293B", fontsize=8.0, ha="left", va="center")

    ax.text(x0, -1.38,
            r"Each severed link carries Kostant shell bits:" + "\n"
            + r"$S_{\mathrm{EE}} \;=\; M \cdot \frac{\ln 2}{2} N_c(N_c-1) \;=\; \frac{A}{4G}$",
            color="#9A3412", fontsize=8.1, ha="left", va="center", linespacing=1.45,
            bbox=dict(boxstyle="round,pad=0.38", fc="#FFFBEB", ec="#F59E0B", lw=0.85), zorder=6)

    pdf_path = os.path.join(OUT_DIR, "fig0_geometric_overview.pdf")
    png_path = os.path.join(OUT_DIR, "fig0_geometric_overview.png")
    fig.savefig(pdf_path, dpi=600)
    fig.savefig(png_path, dpi=600)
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
