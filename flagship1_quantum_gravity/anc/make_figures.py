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


def main():
    res_tet = load_json("quantum_tetrahedron_and_bounce_results.json", "quantum_tetrahedron_and_bounce.py")
    res_twistor = load_json("lorentzian_twistor_vertex_results.json", "lorentzian_twistor_vertex.py")
    res_bind = load_json("sphere_binding_and_3d_crystal_results.json", "sphere_binding_and_3d_crystal.py")
    res_causal = load_json("causal_orientation_projector_results.json", "causal_orientation_projector.py")
    res_grav = load_json("graviton_propagator_and_uv_results.json", "graviton_propagator_and_uv.py")
    make_fig1(res_tet, res_twistor, res_bind, res_causal)
    make_fig2(res_tet, res_bind, res_grav)


if __name__ == "__main__":
    main()
