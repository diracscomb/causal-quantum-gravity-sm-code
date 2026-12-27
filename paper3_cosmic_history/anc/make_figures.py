#!/usr/bin/env python3
"""
make_figures.py
================================================================================
Generates the two 4-panel publication-grade vector PDF figures for:
  "Cosmic History from Causal Quantum Gravity" (Dillon Berger)

Run cleanly under `python3 -W error`.
"""

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.patches import FancyBboxPatch, Circle, Wedge

ANC_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(os.path.dirname(ANC_DIR), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.1,
    "axes.linewidth": 0.85,
    "lines.linewidth": 1.75,
})

C_NAVY = "#1d3557"
C_TEAL = "#1b8a6b"
C_BLUE = "#3a6ea5"
C_AMBER = "#d97706"
C_RED = "#c0392b"
C_PURPLE = "#6d4c9c"
C_GRAY = "#64748b"


def load_json(name):
    with open(os.path.join(ANC_DIR, name), "r") as f:
        return json.load(f)


def make_fig1():
    cov = load_json("covariant_bounce_results.json")
    clk = load_json("clock_dm_and_remnants_results.json")

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.9), gridspec_kw={"wspace": 0.42, "hspace": 0.35})

    # --- (a) Covariant Bounce: Pure SM Radiation & Q-Independent Stiff Clock to de Sitter ---
    ax = axes[0, 0]
    tr = cov["part1"]["traj_Q50"]
    rad = cov["part1"]["rad_bounce"]
    H_dS = tr["H_dS_exact"]
    ax.plot(rad["t"], rad["H"], color=C_NAVY, lw=2.0,
            label=r"Pure SM radiation (Meissner ref., $\rho_c=0.41$)")
    ax.plot(tr["t"], tr["H"], color=C_BLUE, ls="--", lw=1.45, alpha=0.85,
            label=r"Stiff-clock bounce ($Q = 50$ to $500$)")
    ax.axhline(H_dS, color=C_TEAL, ls=":", lw=1.5,
               label=r"Exact $H_{\mathrm{dS}}^{\mathrm{LQC}}$")
    ax.axhline(0.0, color=C_GRAY, ls=":", lw=0.8)
    ax.axvline(0.0, color=C_AMBER, ls=":", lw=1.0)
    ax.scatter([0.0], [0.0], color=C_AMBER, zorder=5, s=36, edgecolor="white", lw=0.8)
    ax.annotate("Quantum bounce\n($H=0, V_{\\min}>0$)", xy=(-0.4, 0.03), xytext=(-20.8, 0.44),
                fontsize=7.3, color=C_AMBER,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_AMBER, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.1))
    ax.set_xlim(-22, 58)
    ax.set_ylim(-1.05, 1.08)
    ax.set_xlabel(r"Proper time $t$ (Planck units)")
    ax.set_ylabel(r"Hubble rate $H(t)$ ($M_P$)")
    ax.set_title("(a) Covariant Quantum Bounce to de Sitter")
    ax.legend(loc="upper right", fontsize=6.7, frameon=True, framealpha=0.95)
    ax.grid(alpha=0.22, lw=0.6)

    # Inset: Bare mu_6 Q^2 scaling (1x, 4x, 16x) vs GFT Eq.(4) covariant mu_6(Q) (1.000x)
    ins = ax.inset_axes([0.52, 0.12, 0.44, 0.31])
    qs = [50, 100, 200]
    bare_r = [r["ratio_to_Lam_bench"] for r in cov["part1"]["bare_rows"]]
    gft_r = [(r["H_late"] ** 2) / (r["H_dS_gft"] ** 2) for r in cov["part1"]["gft_rows"][:3]]
    x_pos = np.arange(len(qs))
    ins.bar(x_pos - 0.17, bare_r, width=0.32, color=C_RED, alpha=0.82, label=r"Bare $|\phi|^6$")
    ins.bar(x_pos + 0.17, gft_r, width=0.32, color=C_TEAL, alpha=0.90, label=r"Covariant $\mu_6(Q)$")
    ins.set_xticks(x_pos)
    ins.set_xticklabels(["50", "100", "200"], fontsize=6.8)
    ins.set_yscale("log")
    ins.set_ylim(0.4, 40)
    ins.set_ylabel(r"$\Lambda_{\mathrm{eff}}/\Lambda$", fontsize=6.7)
    ins.set_xlabel(r"Clock $Q$", fontsize=6.7, labelpad=1)
    ins.tick_params(labelsize=6.4)
    ins.legend(loc="upper left", fontsize=5.9, frameon=False)
    ins.set_title(r"GFT $Q$-scaling audit", fontsize=6.9, pad=2,
                  bbox=dict(boxstyle="square,pad=0.10", fc="white", ec="none", alpha=0.92))

    # --- (b) Complex-Sigma Majoron Pendulum Wakeup (w_theta: -1 -> 0) ---
    ax = axes[0, 1]
    p1 = clk["part1"]
    u_arr = np.array(p1["curve_u"])
    w_arr = np.array(p1["curve_w"])
    th_arr = np.array(p1["curve_theta"])
    mask = u_arr <= 45.0
    ax.plot(u_arr[mask], w_arr[mask], color=C_BLUE, lw=1.1, alpha=0.68, label=r"Instantaneous $w_\theta(u)$")
    ax.plot(u_arr[mask], th_arr[mask], color=C_PURPLE, lw=1.9, label=r"Majoron phase $\theta(u) = \arg(\sigma)$")
    ax.axhline(0.0, color=C_TEAL, ls="--", lw=1.5,
               label=rf"Cycle avg $\langle w_\theta\rangle = {p1['theta1_w_avg']:+.4f}$ (CDM)")
    ax.axhline(-1.0, color=C_GRAY, ls=":", lw=0.9)
    ax.text(16.0, 0.72, r"Majoron DM ($H \ll m_\theta$):" + "\n"
            + rf"$\rho_\theta \propto a^{{-3}}$ (std ${100.0*p1['theta1_a3rho_std']:.2f}\%$)",
            fontsize=7.3, color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_TEAL, alpha=0.94))
    ax.set_xlim(0, 45)
    ax.set_ylim(-1.14, 1.16)
    ax.set_xlabel(r"Dimensionless cosmic time $u = m_\theta t$")
    ax.set_ylabel(r"Equation of state $w_\theta$ / Phase $\theta$ [rad]")
    ax.set_title(r"(b) Complex-$\sigma$ Majoron Wakeup ($\theta_i = 1.0\,\mathrm{rad}$)")
    ax.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.95)
    ax.grid(alpha=0.22, lw=0.6)

    # --- (c) Complex-Sigma Majoron Lock Point, Superradiance Bands & CMB Isocurvature Fork ---
    ax = axes[1, 0]
    p2 = clk["part2"]
    maj = p2["majoron"]
    m_sc = np.array(p2["m_scan_eV"])
    f_sc = np.array(p2["f_scan_GeV"])
    r_sc = np.array(p2["r_scan"])

    ax.loglog(m_sc, f_sc, color=C_NAVY, lw=2.2, label=r"Decay constant $f(m_\theta)$ ($\Omega_{\mathrm{DM}}h^2 = 0.12$)")
    ax.axvspan(1e-22, 2e-20, color=C_RED, alpha=0.14, label=r"Lyman-$\alpha$ excluded ($< 2\!\times\!10^{-20}\,\mathrm{eV}$)")
    ax.axvspan(1e-19, 2e-17, color=C_PURPLE, alpha=0.12, label=r"BH superradiance (SMBH & stellar)")
    ax.axvspan(2.5e-13, 2e-11, color=C_PURPLE, alpha=0.12)
    ax.scatter([maj["m_theta_eV"]], [maj["f_sigma_GeV"]], color=C_TEAL, marker="*", s=145, zorder=7,
               edgecolor="white", lw=0.8,
               label=r"Locked $\sigma \in \mathbb{C}$ Majoron ($f_\sigma = 1.23\!\times\!10^{14}\,\mathrm{GeV}$)")
    ax.annotate(r"$\sigma \in \mathbb{C}$ Majoron" + "\n" + r"$m_\theta = 4.1\!\times\!10^{-10}\,\mathrm{eV}$"
                + "\n" + r"$r < 1.7\!\times\!10^{-10}$",
                xy=(maj["m_theta_eV"], maj["f_sigma_GeV"]),
                xytext=(4.5e-10, 4.5e15),
                fontsize=6.9, color=C_TEAL, ha="left",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_TEAL, alpha=0.95),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2))
    ax.set_xlim(1e-22, 1e-5)
    ax.set_ylim(1e11, 5e17)
    ax.set_xlabel(r"Majoron mass $m_\theta$ [eV]")
    ax.set_ylabel(r"Decay constant $f_\sigma$ [GeV]", color=C_NAVY)
    ax.tick_params(axis="y", labelcolor=C_NAVY)
    ax.set_title(r"(c) Majoron Window, Superradiance & CMB Fork")
    ax.grid(alpha=0.22, which="major", lw=0.6)

    ax2 = ax.twinx()
    ax2.loglog(m_sc, r_sc, color=C_AMBER, ls="--", lw=1.8, label=r"Max tensor ratio $r_{\max}$ (anharmonic)")
    ax2.axhline(1e-3, color=C_RED, ls=":", lw=1.25)
    ax2.text(2.5e-14, 2.7e-3, r"CMB-S4 / LiteBIRD ($r \sim 10^{-3}$)", fontsize=6.7, color=C_RED, ha="center")
    ax2.set_ylim(1e-18, 1e-1)
    ax2.set_ylabel(r"CMB tensor bound $r_{\max}$", color=C_AMBER)
    ax2.tick_params(axis="y", labelcolor=C_AMBER)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6.1, frameon=True, framealpha=0.94)

    # --- (d) Full-SM Page Evaporation & Pre-BBN Remnant Window ---
    ax = axes[1, 1]
    p3 = clk["part3"]
    Mi = np.array(p3["Mi_grid_g"])
    dump = np.array(p3["dump_grid"])
    ax.loglog(Mi, dump, color=C_NAVY, lw=2.2, label=r"$\rho_{\mathrm{PBH}}/\rho_{\mathrm{rad}}$ at $t_{\mathrm{ev}}$ ($\Omega_{\mathrm{rem}}=0.265$)")
    ax.axhline(1.0, color=C_AMBER, ls="--", lw=1.3, label=r"PBH domination ($\rho_{\mathrm{PBH}} = \rho_{\mathrm{rad}}$)")
    ax.axvspan(1e-4, p3["M_i_eq_g"], color=C_TEAL, alpha=0.12,
               label=r"Subdominant pre-BBN ($M_i < 7.2\!\times\!10^5\,\mathrm{g}$)")
    ax.axvspan(p3["M_i_BBN_g"], 1e11, color=C_RED, alpha=0.14,
               label=r"BBN / CMB excluded ($t_{\mathrm{ev}} > 1\,\mathrm{s}$)")
    wh_row = p3["pbh_rows"][-1]
    ax.scatter([wh_row["M_i_g"]], [wh_row["rho_PBH_over_rad"]], color=C_RED, marker="X", s=65, zorder=6,
               label=r"White-hole $\tau_{\mathrm{WH}}=t_0$ ($3\!\times\!10^{11}\times$ dump)")
    ax.set_xlim(1e-4, 1e11)
    ax.set_ylim(1e-26, 1e15)
    ax.set_xlabel(r"Initial PBH mass $M_i$ [g]")
    ax.set_ylabel(r"Hawking dump $\rho_{\mathrm{PBH}}/\rho_{\mathrm{rad}}(t_{\mathrm{ev}})$")
    ax.set_title(r"(d) Planck Remnant Audit (Full-SM Page, $M_{\mathrm{rem}} = 0.47\,M_P$)")
    ax.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.94)
    ax.grid(alpha=0.22, which="major", lw=0.6)

    # Inset: Discrete Kostant T_disc / T_Hawk hitting N_c = 2 floor
    ins2 = ax.inset_axes([0.55, 0.12, 0.41, 0.34])
    ev_r = [r for r in p3["evap_rows"] if r["Nc"] > 2]
    ncs = [r["Nc"] for r in ev_r]
    trats = [r["T_ratio"] for r in ev_r]
    ins2.semilogx(ncs, trats, "o-", color=C_PURPLE, lw=1.4, ms=3.5)
    ins2.axhline(1.0, color=C_GRAY, ls=":", lw=0.9)
    ins2.axvline(2.0, color=C_RED, ls="--", lw=1.1)
    ins2.text(5.2, 1.22, r"$N_c=2$ floor", fontsize=6.3, color=C_RED)
    ins2.set_xlim(1.6, 140)
    ins2.set_ylim(0.95, 1.32)
    ins2.set_xlabel(r"Rank $N_c$", fontsize=6.7, labelpad=1)
    ins2.set_ylabel(r"$T_{\mathrm{disc}}/T_{\mathrm{H}}$", fontsize=6.7)
    ins2.tick_params(labelsize=6.4)
    ins2.set_title("Discrete Kostant $T_H$", fontsize=6.8, pad=2)

    fig.subplots_adjust(left=0.072, right=0.96, top=0.95, bottom=0.07)
    pdf_path = os.path.join(FIG_DIR, "fig1_bounce_clock_and_remnants.pdf")
    fig.savefig(pdf_path, dpi=300)
    plt.close(fig)
    print(f"Wrote {pdf_path}")


def make_fig2():
    cov = load_json("covariant_bounce_results.json")
    clk = load_json("clock_dm_and_remnants_results.json")
    lep = load_json("fuzzy_s2_leptogenesis_results.json")
    maj = clk["part2"]["majoron"]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.9), gridspec_kw={"wspace": 0.36, "hspace": 0.35})

    # --- (a) Full Stiff Coupled Nardi Boltzmann Evolution (Zero vs Thermal Initial N_1) ---
    ax = axes[0, 0]
    b1 = lep["bench_casimir_8p_dcp270"]
    b2 = lep["bench_casimir_9p_dcp195"]
    tr = b1["boltzmann"]["traj"]
    z = np.array(tr["z"])
    ax.loglog(z, tr["N1_eq"], color=C_GRAY, ls=":", lw=1.3, label=r"Equilibrium $N_{N_1}^{\mathrm{eq}}(z)$")
    ax.loglog(z, np.maximum(tr["N1_zero"], 1e-14), color=C_BLUE, lw=1.6, label=r"$N_{N_1}(z)$ (zero init)")
    ax.loglog(z, np.maximum(tr["N1_thermal"], 1e-14), color=C_BLUE, ls="--", lw=1.4, label=r"$N_{N_1}(z)$ (thermal init)")
    ax.loglog(z, np.maximum(tr["etaB_2f_zero"], 1e-14), color=C_TEAL, lw=2.2, label=r"$|\eta_B(z)|$ (2-fl Nardi, zero)")
    ax.loglog(z, np.maximum(tr["etaB_2f_thermal"], 1e-14), color=C_AMBER, ls="--", lw=1.6, label=r"$|\eta_B(z)|$ (2-fl Nardi, therm)")
    ax.loglog(z, np.maximum(tr["etaB_1f_zero"], 1e-14), color=C_PURPLE, ls=":", lw=1.5, label=r"$|\eta_B(z)|$ (1-fl)")
    ax.axhline(6.12e-10, color=C_RED, ls="-.", lw=1.4, label=r"Planck 2018 ($6.12\!\times\!10^{-10}$)")
    ax.set_xlim(0.05, 50.0)
    ax.set_ylim(1e-12, 3.0)
    ax.set_xlabel(r"Inverse temperature $z = M_1 / T$")
    ax.set_ylabel(r"Abundance $N_{N_1}$ and $|\eta_B|$")
    ax.set_title(rf"(a) Coupled Nardi Boltzmann ($j_L=400$, $K_1={b1['boltzmann']['K1']:.1f}$)")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=6.3, frameon=True, framealpha=0.94)
    ax.grid(alpha=0.22, which="major", lw=0.6)

    # --- (b) Simultaneous Casimir Fuzzy-S^2 + Complex-Sigma Scorecard ---
    ax = axes[0, 1]
    mH_c = maj["mH_GeV"]
    o1, o2 = b1["obs"], b2["obs"]
    ye_cas = lep["casimir_ye_ratios_MP"]
    ye_obs = lep["casimir_ye_ratios_obs_MP"]
    labels = [
        r"$m_H / 125.2$ ($\sigma \in \mathbb{C}$)",
        r"$(y_\mu / y_\tau)_{M_P}$ ($T_{q\ell}$)",
        r"$\Delta m_{21}^2 / 7.49\!\times\!10^{-5}$",
        r"$\Delta m_{31}^2 / 2.513\!\times\!10^{-3}$",
        r"$\sin^2\theta_{12} / 0.308$",
        r"$\sin^2\theta_{13} / 0.0222$",
        r"$\eta_B^{(2\mathrm{f})} / 6.12\!\times\!10^{-10}$",
    ]
    vals_270 = [
        mH_c / 125.2,
        ye_cas[1] / ye_obs[1],
        o1["dm21_sq_eV2"] / 7.49e-5,
        o1["dm31_sq_eV2"] / 2.513e-3,
        o1["s12_2"] / 0.308,
        o1["s13_2"] / 0.0222,
        b1["boltzmann"]["eta_2f_zero"] / 6.12e-10,
    ]
    vals_195 = [
        mH_c / 125.2,
        ye_cas[1] / ye_obs[1],
        o2["dm21_sq_eV2"] / 7.49e-5,
        o2["dm31_sq_eV2"] / 2.513e-3,
        o2["s12_2"] / 0.308,
        o2["s13_2"] / 0.0222,
        b2["boltzmann"]["eta_2f_zero"] / 6.12e-10,
    ]
    y_pos = np.arange(len(labels))
    ax.axvline(1.0, color=C_RED, ls="--", lw=1.4, label="NuFIT 6.0 / Planck target (1.0)")
    ax.axvspan(0.95, 1.05, color=C_TEAL, alpha=0.12, label=r"$\pm 5\%$ band")
    ax.barh(y_pos - 0.18, vals_270, height=0.34, color=C_NAVY, alpha=0.90,
            label=r"8p coplanar ($\delta_{\mathrm{CP}}\!=\!270^\circ,\;\Sigma m_\nu\!=\!0.059\,\mathrm{eV}$)")
    ax.barh(y_pos + 0.18, vals_195, height=0.34, color=C_TEAL, alpha=0.85,
            label=r"9p non-copl. ($\delta_{\mathrm{CP}}\!=\!195^\circ,\;\Sigma m_\nu\!=\!0.100\,\mathrm{eV}$)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 2.18)
    ax.set_xlabel(r"Model / Observed Ratio (Locked $y_{\nu 3}=0.443$, $M_3=f_\sigma$)")
    ax.set_title(r"(b) Casimir Fuzzy-$S^2$ Scorecard ($j_L=400$)")
    ax.legend(loc="center right", fontsize=5.9, frameon=True, framealpha=0.96)
    ax.grid(axis="x", alpha=0.22, lw=0.6)

    # --- (c) Unified Cosmic Energy Scale Ladder (61 Orders of Magnitude) ---
    ax = axes[1, 0]
    T_b_lock = cov["part1"]["locked_gamma_bounce"]["cases"][0]["T_bounce_GeV"]
    scales = [
        (r"$M_P$ (Planck)", math.log10(1.22089e19), C_NAVY),
        (r"$T_{\mathrm{bounce}}$ (locked $\gamma$)", math.log10(T_b_lock), C_NAVY),
        (r"$T_{\mathrm{rest}}$ ($B\!-\!L$ symm)", math.log10(maj["T_rest_H_GeV"]), C_PURPLE),
        (r"$f_\sigma \approx m_{\rho_\sigma}$ (Seesaw)", math.log10(maj["f_sigma_GeV"]), C_PURPLE),
        (r"$T_{\mathrm{RH}}^{\max}$ (Iso)", math.log10(maj["T_RH_max_GeV"]), C_AMBER),
        (r"$T_{\mathrm{dec}}$ ($HH^*\!\to\!JJ$)", math.log10(maj["T_dec_HH_GeV"]), C_BLUE),
        (r"$M_1$ (Lepto)", math.log10(b1["M_eigs"][0]), C_TEAL),
        (r"$H_{\mathrm{inf}}^{\max}$", math.log10(maj["H_inf_max_GeV"]), C_AMBER),
        (r"$v$ (Electroweak)", math.log10(246.22), C_BLUE),
        (r"$T_{\mathrm{BBN}}$ ($1\,\mathrm{MeV}$)", -3.0, C_RED),
        (r"$m_\theta$ (Majoron DM)", math.log10(maj["m_theta_eV"] * 1e-9), C_PURPLE),
        (r"$H_0$ (Today)", math.log10(1.43772e-42), C_GRAY),
    ]
    ys = np.arange(len(scales))
    xs = [s[1] for s in scales]
    cols = [s[2] for s in scales]
    ax.hlines(ys, -45, xs, color=cols, lw=1.5, alpha=0.55)
    ax.scatter(xs, ys, color=cols, s=38, zorder=5, edgecolor="white", lw=0.7)
    for yi, (nm, xv, col) in enumerate(scales):
        ax.text(xv + 1.4, yi + 0.06, f"$10^{{{xv:.1f}}}$", fontsize=6.7, color=col, va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels([s[0] for s in scales], fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlim(-45, 29)
    ax.set_xlabel(r"Energy scale $\log_{10}(E / \mathrm{GeV})$")
    ax.set_title(r"(c) Scale Ladder ($T_{\mathrm{rest}} > f_\sigma > T_{\mathrm{RH}}^{\max} \gg M_1$)")
    ax.grid(axis="x", alpha=0.22, lw=0.6)

    # --- (d) Full Cosmic Energy Budget Evolution Omega_i(a) ---
    ax = axes[1, 1]
    p2c = cov["part2"]
    a = np.array(p2c["a_grid"])
    ax.semilogx(a, p2c["Om_r"], color=C_AMBER, lw=1.8, label=r"Radiation $\Omega_r$")
    ax.semilogx(a, p2c["Om_dm"], color=C_PURPLE, lw=2.2, label=r"Majoron Dark Matter $\Omega_{\mathrm{DM}}$ (26.5%)")
    ax.semilogx(a, p2c["Om_b"], color=C_TEAL, lw=2.0, label=r"Leptogenesis Baryons $\Omega_b$ (4.9%)")
    ax.semilogx(a, p2c["Om_l"], color=C_NAVY, lw=2.2, label=r"Horizon Dark Energy $\Omega_\Lambda$ (68.5%)")
    ax.axvline(1.0, color=C_RED, ls="--", lw=1.3)
    ax.axvline(1.0 / (1.0 + p2c["z_eq"]), color=C_GRAY, ls=":", lw=1.1)
    ax.text(1.0 / (1.0 + p2c["z_eq"]) * 1.45, 0.87, rf"$z_{{\mathrm{{eq}}}} = {p2c['z_eq']:.0f}$", fontsize=7.3, color=C_GRAY)
    ax.text(1.30, 0.44, "Today\n($a=1$)", fontsize=7.4, color=C_RED,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_RED, alpha=0.92))
    ax.set_xlim(1e-5, 10.0)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel(r"Cosmic scale factor $a$ ($a_0 = 1$ today)")
    ax.set_ylabel(r"Fractional energy density $\Omega_i(a)$")
    ax.set_title(r"(d) Unified Cosmic Budget ($N_{\mathrm{hor}} = 3.09\!\times\!10^{61}$)")
    ax.legend(loc="center left", fontsize=6.7, frameon=True, framealpha=0.94)
    ax.grid(alpha=0.22, lw=0.6)

    fig.subplots_adjust(left=0.16, right=0.96, top=0.95, bottom=0.07)
    pdf_path = os.path.join(FIG_DIR, "fig2_leptogenesis_and_cosmic_pie.pdf")
    fig.savefig(pdf_path, dpi=300)
    plt.close(fig)
    print(f"Wrote {pdf_path}")


def make_fig0_cosmic_overview():
    """
    True 1:1 print-width (6.40 in, 600 DPI) white-paper 2+1 visual overview matching
    Papers 1 and 2 identically:
      (a) Zero-clock quantum bounce throat -> finite-rank de Sitter horizon (68.5% DE)
      (b) Complex-sigma Mexican-hat potential & tilted Majoron valley (26.5% DM)
      (c) Unified cosmic budget timeline + decisive 10-year experimental fork
    """
    fig = plt.figure(figsize=(6.40, 5.55), dpi=600)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08],
                          left=0.015, right=0.985, top=0.950, bottom=0.015,
                          wspace=0.06, hspace=0.16)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    panel_bg = "#FAFBFD"
    for ax, ttl in [
        (ax_a, r"(a) Quantum Bounce $\rightarrow$ Horizon Dark Energy"),
        (ax_b, r"(b) Complex-$\sigma$ Valley $\rightarrow$ Majoron DM"),
        (ax_c, r"(c) Complete Cosmic Energy Budget & Decisive 10-Year Experimental Fork"),
    ]:
        ax.set_facecolor(panel_bg)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.85)
        ax.set_title(ttl, fontsize=9.0, pad=5, color="#0F172A", fontweight="normal")

    # -------------------------------------------------------------------------
    # Panel (a): Contracting Universe -> Smooth Quantum Bounce -> de Sitter Horizon
    # Box aspect ~ 3.02 x 2.34 in (ratio 1.29)
    # -------------------------------------------------------------------------
    ax = ax_a
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.82, 1.82)
    ax.set_ylim(-1.42, 1.40)

    # Smooth bouncing cosmic hourglass radius a(t) = sqrt(a_min^2 + c * t^2) with exponential de Sitter flare on right
    xs_l = np.linspace(-1.48, 0.0, 140)
    xs_r = np.linspace(0.0, 1.38, 180)
    ys_l = 0.24 + 0.19 * (xs_l ** 2)
    ys_r = 0.24 + 0.16 * (xs_r ** 2) + 0.16 * (np.exp(1.12 * xs_r) - 1.0) / (math.exp(1.12 * 1.38) - 1.0)
    y_sh = 0.16

    # Translucent volume fill (slate-blue contraction -> warm amber throat -> teal-navy expansion)
    ax.fill_between(xs_l, -ys_l + y_sh, ys_l + y_sh, color="#3B82F6", alpha=0.11, zorder=2)
    ax.fill_between(xs_r, -ys_r + y_sh, ys_r + y_sh, color="#0D9488", alpha=0.14, zorder=2)
    ax.plot(xs_l, ys_l + y_sh, color="#3B5BDB", lw=1.55, alpha=0.85, zorder=4)
    ax.plot(xs_l, -ys_l + y_sh, color="#3B5BDB", lw=1.55, alpha=0.85, zorder=4)
    ax.plot(xs_r, ys_r + y_sh, color="#0D9488", lw=1.65, alpha=0.92, zorder=4)
    ax.plot(xs_r, -ys_r + y_sh, color="#0D9488", lw=1.65, alpha=0.92, zorder=4)

    # Subtle 3D perspective cross-section ellipses along the throat
    th = np.linspace(0.0, 2.0 * math.pi, 120)
    for xv, col, lw_e, al_e in [(-1.15, "#3B5BDB", 0.75, 0.35), (-0.55, "#3B5BDB", 0.75, 0.35),
                                (0.55, "#0D9488", 0.80, 0.40), (1.05, "#0D9488", 0.85, 0.45)]:
        yv = (0.24 + 0.19 * (xv ** 2)) if xv < 0 else (0.24 + 0.16 * (xv ** 2) + 0.16 * (math.exp(1.12 * xv) - 1.0) / (math.exp(1.12 * 1.38) - 1.0))
        ax.plot(xv + 0.11 * np.cos(th), y_sh + yv * np.sin(th), color=col, lw=lw_e, ls="--", alpha=al_e, zorder=3)

    # Quantum bounce throat ring at x = 0 (finite V_min > 0, discrete quantum tetrahedra!)
    ax.plot(0.085 * np.cos(th), y_sh + 0.24 * np.sin(th), color="#D97706", lw=1.8, zorder=6)
    ax.fill(0.085 * np.cos(th), y_sh + 0.24 * np.sin(th), color="#FEF3C7", alpha=0.85, zorder=5)
    # 5 tiny quantum-2-sphere dots inside the bounce throat (showing discrete spatial quanta)
    for dx, dy, dc in [(0.0, 0.0, "#0D9488"), (-0.03, 0.10, "#D97706"), (0.03, -0.10, "#0284C7"),
                       (0.04, 0.05, "#7C3AED"), (-0.04, -0.05, "#0D9488")]:
        ax.scatter([dx], [y_sh + dy], s=14, color=dc, edgecolors="white", lw=0.4, zorder=7)

    # Right de Sitter fuzzy horizon shell ellipse at x = 1.38
    y_hor = ys_r[-1]
    ax.fill(1.38 + 0.18 * np.cos(th), y_sh + y_hor * np.sin(th), color="#0F766E", alpha=0.14, zorder=4)
    ax.plot(1.38 + 0.18 * np.cos(th), y_sh + y_hor * np.sin(th), color="#0F766E", lw=1.7, zorder=6)
    # Subtle pixelated horizon nodes around the de Sitter shell
    th_pts = np.linspace(0.0, 2.0 * math.pi, 18, endpoint=False)
    ax.scatter(1.38 + 0.18 * np.cos(th_pts), y_sh + y_hor * np.sin(th_pts),
               s=8, color="#0D9488", alpha=0.82, zorder=7)

    # Clean directional time arrow through center
    ax.annotate("", xy=(1.22, y_sh), xytext=(-1.32, y_sh),
                arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=0.95, ls=":"), zorder=3.5)

    # Callouts with crisp breathing room
    ax.annotate(r"Smooth Bounce" + "\n" + r"($V_{\min}>0,\;0.58\,M_P$)",
                xy=(0.0, y_sh + 0.26), xytext=(-0.10, 1.07),
                fontsize=7.3, color="#B45309", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec="#F59E0B", lw=0.8),
                arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.0), zorder=8)
    ax.text(-1.02, y_sh - 0.82, r"Contraction", fontsize=7.2, color="#3B5BDB", ha="center", va="center")
    ax.text(0.95, y_sh - 0.84, r"Horizon $S^2_{N_{\mathrm{hor}}}$", fontsize=7.3, color="#0F766E", ha="center", va="center")

    ax.text(0.0, -1.04, r"Zero-clock SM bounce ($T_b = 7.1\!\times\!10^{18}\,\mathrm{GeV}$, locked $\gamma$)",
            color="#0F172A", fontsize=7.1, ha="center", va="center")
    ax.text(0.0, -1.28, r"Finite horizon $N_{\mathrm{hor}} = 3.09\!\times\!10^{61} \Rightarrow \Omega_\Lambda = 68.5\%$",
            color="#0F766E", fontsize=7.3, ha="center", va="center")

    # -------------------------------------------------------------------------
    # Panel (b): 3D Tilted Complex-Sigma Mexican Hat & Majoron Valley (26.5% DM)
    # -------------------------------------------------------------------------
    ax = ax_b
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.82, 1.82)
    ax.set_ylim(-1.42, 1.40)

    # Project clean 3D Mexican-hat wireframe + translucent rings (pure orthographic 3D projection)
    def proj_hat(x3, y3, z3):
        # Gentle isometric tilt: view from front-top
        px = 0.86 * x3 - 0.22 * y3
        py = 0.34 * y3 + 0.78 * z3 + 0.16
        return px, py

    # Draw tilted potential surface rings (r from 0.08 to 1.48) + radial ribs
    phi_grid = np.linspace(0.0, 2.0 * math.pi, 160)
    r_rings = [0.16, 0.38, 0.62, 0.84, 1.04, 1.24, 1.42]
    tilt = 0.16  # visual exaggeration of gravitational instanton cosine ripple

    def V_hat(rr, pp):
        v0 = 0.72 * ((rr ** 2 - 1.0) ** 2)
        return v0 + tilt * (rr / 1.0) ** 2 * (1.0 - np.cos(pp + 0.55)) * 0.45

    # Back-to-front surface rings for clean 3D depth on white paper
    for ri, rr in enumerate(r_rings):
        x3 = rr * np.cos(phi_grid)
        y3 = rr * np.sin(phi_grid)
        z3 = V_hat(rr, phi_grid) - 0.36
        px, py = proj_hat(x3, y3, z3)
        is_val = abs(rr - 1.04) < 0.08
        col_r = "#0D9488" if is_val else ("#7C3AED" if rr < 1.0 else "#0284C7")
        lw_r = 2.0 if is_val else 0.72
        al_r = 0.92 if is_val else 0.42
        ax.plot(px, py, color=col_r, lw=lw_r, alpha=al_r, zorder=4 if is_val else 3)

    # Radial ribs showing the steep radial seesaw wall m_{rho_sigma}
    r_rib = np.linspace(0.0, 1.42, 60)
    for ang in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False):
        x3 = r_rib * math.cos(ang)
        y3 = r_rib * math.sin(ang)
        z3 = V_hat(r_rib, ang) - 0.36
        px, py = proj_hat(x3, y3, z3)
        ax.plot(px, py, color="#94A3B8", lw=0.55, alpha=0.45, zorder=2.5)

    # Central symmetry peak dot at |sigma| = 0
    px0, py0 = proj_hat(0.0, 0.0, V_hat(0.0, 0.0) - 0.36)
    ax.scatter([px0], [py0], s=26, color="#7C3AED", edgecolors="white", lw=0.6, zorder=6)

    # Oscillating Majoron phase ball + curved oscillation arrows along bottom of tilted valley
    phi_min = -0.55
    phi_arc = np.linspace(phi_min - 0.62, phi_min + 0.62, 60)
    r_val = 1.04
    px_a, py_a = proj_hat(r_val * np.cos(phi_arc), r_val * np.sin(phi_arc), V_hat(r_val, phi_arc) - 0.36)
    ax.plot(px_a, py_a, color="#D97706", lw=2.6, alpha=0.88, zorder=6.5)

    # Majoron condensate ball slightly displaced at theta_i = 1.0 rad rolling toward minimum
    phi_ball = phi_min + 0.48
    px_b, py_b = proj_hat(r_val * math.cos(phi_ball), r_val * math.sin(phi_ball), V_hat(r_val, phi_ball) - 0.36)
    ax.scatter([px_b], [py_b], s=64, color="#D97706", edgecolors="#FFFFFF", lw=1.0, zorder=8)
    # Arrow showing pendulum oscillation along the valley
    px_t, py_t = proj_hat(r_val * math.cos(phi_min + 0.04), r_val * math.sin(phi_min + 0.04), V_hat(r_val, phi_min + 0.04) - 0.36)
    ax.annotate("", xy=(px_t, py_t), xytext=(px_b, py_b),
                arrowprops=dict(arrowstyle="-|>", color="#9A3412", lw=1.4, mutation_scale=10), zorder=7.5)

    # Crisp callout labels
    ax.text(px0, py0 + 0.21, r"$|\sigma|=0$ ($\mathrm{U}(1)_{B-L}$)", fontsize=7.2, color="#6D28D9", ha="center", va="bottom", zorder=8)
    ax.annotate(r"Radial wall $m_{\rho_\sigma}$",
                xy=proj_hat(-1.32, 0.30, V_hat(1.35, 2.92) - 0.36),
                xytext=(-1.22, 1.18),
                fontsize=7.2, color="#0369A1", ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color="#0284C7", lw=0.95), zorder=8)
    ax.annotate(r"Majoron $\theta=\arg(\sigma)$" + "\n" + r"(oscillates, $w_\theta\!\to\!0$)",
                xy=(px_b + 0.04, py_b - 0.04), xytext=(0.98, -0.68),
                fontsize=7.1, color="#9A3412", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.20", fc="#FFFBEB", ec="#F59E0B", lw=0.75),
                arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.0), zorder=8)
    ax.text(-0.98, -0.66, r"Valley radius" + "\n" + r"$f_\sigma = 1.23\!\times\!10^{14}\,\mathrm{GeV}$",
            fontsize=7.0, color="#0F766E", ha="center", va="center", zorder=8)

    ax.text(0.0, -1.04, r"0 new fields: complex $\sigma$ locks $f_\sigma$ & $m_H = 129.2\,\mathrm{GeV}$",
            color="#0F172A", fontsize=7.4, ha="center", va="center")
    ax.text(0.0, -1.28, r"Instanton tilt ($S_{\mathrm{inst}}=195.6$) $\Rightarrow m_\theta=4.1\!\times\!10^{-10}\,\mathrm{eV}$",
            color="#9A3412", fontsize=7.3, ha="center", va="center")

    # -------------------------------------------------------------------------
    # Panel (c): Wide Panoramic Cosmic Budget Bar + Timeline + 10-Year Fork Card
    # Box aspect ~ 6.21 x 2.52 in (ratio 2.46)
    # -------------------------------------------------------------------------
    ax = ax_c
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 4.05)

    # Left half (x in [0.22, 5.28]): Cosmic Energy Budget Bar + Epoch Timeline
    ax.text(2.75, 3.66, r"Observed Cosmic Budget (Zero New Particle Fields)",
            fontsize=8.0, color="#0F172A", ha="center", va="center")

    # Stacked horizontal bar at y = 2.72..3.28 spanning x = 0.26..5.22 (total width 4.96)
    bx0, bw, by0, bh = 0.26, 4.96, 2.72, 0.56
    w_de = bw * 0.685
    w_dm = bw * 0.265
    w_bm = bw * 0.050

    ax.add_patch(FancyBboxPatch((bx0, by0), w_de, bh, boxstyle="round,pad=0.0,rounding_size=0.05",
                                fc="#1D3557", ec="white", lw=1.0, zorder=4))
    ax.add_patch(FancyBboxPatch((bx0 + w_de, by0), w_dm, bh, boxstyle="round,pad=0.0,rounding_size=0.0",
                                fc="#6D28D9", ec="white", lw=1.0, zorder=4))
    ax.add_patch(FancyBboxPatch((bx0 + w_de + w_dm, by0), w_bm, bh, boxstyle="round,pad=0.0,rounding_size=0.05",
                                fc="#0D9488", ec="white", lw=1.0, zorder=4))

    ax.text(bx0 + 0.5 * w_de, by0 + 0.5 * bh, r"Dark Energy  68.5%",
            color="white", fontsize=7.8, ha="center", va="center", zorder=6)
    ax.text(bx0 + w_de + 0.5 * w_dm, by0 + 0.5 * bh, r"DM 26.5%",
            color="white", fontsize=7.3, ha="center", va="center", zorder=6)

    # Crisp sub-labels directly beneath each slice
    ax.text(bx0 + 0.5 * w_de, 2.40, r"Horizon rank $N_{\mathrm{hor}} = 3.09\!\times\!10^{61}$",
            color="#1D3557", fontsize=7.0, ha="center", va="center")
    ax.text(bx0 + w_de + 0.36 * w_dm, 2.40, r"Majoron $\arg(\sigma)$",
            color="#5B21B6", fontsize=7.0, ha="center", va="center")
    ax.annotate(r"Baryons 4.9%" + "\n" + r"($q\!=\!3$ $S^2$ lepto.)",
                xy=(bx0 + w_de + w_dm + 0.5 * w_bm, by0),
                xytext=(4.78, 1.98),
                color="#0F766E", fontsize=6.7, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color="#0D9488", lw=0.9), zorder=7)

    # Clean 5-epoch horizontal timeline across bottom-left (y = 1.05)
    ty = 1.05
    ax.annotate("", xy=(5.24, ty), xytext=(0.26, ty),
                arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=1.35, mutation_scale=11), zorder=3)
    stops = [
        (0.66, r"Bounce", r"$7.1\!\times\!10^{18}\,\mathrm{GeV}$", "#D97706"),
        (1.70, r"Seesaw $f_\sigma$", r"$1.2\!\times\!10^{14}$", "#6D28D9"),
        (2.74, r"Lepto. $M_1$", r"$7.9\!\times\!10^{10}$", "#0D9488"),
        (3.88, r"DM Wakeup", r"$361\,\mathrm{MeV}$", "#0284C7"),
        (4.88, r"Today", r"$H_0$", "#1D3557"),
    ]
    for sx, top_l, bot_l, scol in stops:
        ax.scatter([sx], [ty], s=42, color=scol, edgecolors="white", lw=0.9, zorder=6)
        ax.text(sx, ty + 0.28, top_l, color=scol, fontsize=7.0, ha="center", va="bottom")
        ax.text(sx, ty - 0.28, bot_l, color="#334155", fontsize=6.7, ha="center", va="top")

    ax.text(2.75, 0.28, r"Margin: $T_{\mathrm{rest}} = 5.9\,T_{\mathrm{RH}}^{\max}$ (0 strings) and $T_{\mathrm{RH}}^{\max} = 604\,M_1$",
            color="#475569", fontsize=6.9, ha="center", va="center")

    # Right half (x in [5.74, 9.75]): Decisive 10-Year Experimental Fork Card
    ax.plot([5.50, 5.50], [0.26, 3.78], color="#E2E8F0", lw=0.95, zorder=2)
    rx = 5.74
    ax.text(rx, 3.64, r"Decisive 10-Year Experimental Fork", color="#0F172A", fontsize=8.3, ha="left", va="center")
    ax.text(rx, 3.04, r"$\bullet$  CMB-S4 / LiteBIRD null ($r < 1.7\!\times\!10^{-10}$):",
            color="#0F766E", fontsize=7.4, ha="left", va="center")
    ax.text(rx + 0.16, 2.70, r"Selects Majoron DM (optional $\Delta N_{\mathrm{eff}} \approx 0.027$)",
            color="#1E293B", fontsize=7.1, ha="left", va="center")
    ax.text(rx, 2.18, r"$\bullet$  Confirmed $B$-modes ($r \sim 10^{-3}$):",
            color="#B91C1C", fontsize=7.4, ha="left", va="center")
    ax.text(rx + 0.16, 1.84, r"Falsifies Majoron; selects $n_H\!=\!2$ inert Higgs",
            color="#1E293B", fontsize=7.1, ha="left", va="center")
    ax.text(rx, 1.32, r"$\bullet$  DUNE + DESI + Euclid + LEGEND:",
            color="#1D3557", fontsize=7.4, ha="left", va="center")
    ax.text(rx + 0.16, 0.98, r"NO: $\sum m_\nu = 0.059\,\mathrm{eV}$ ($270^\circ$) vs $0.100\,\mathrm{eV}$ ($195^\circ$)",
            color="#1E293B", fontsize=7.0, ha="left", va="center")

    ax.text(rx, 0.40,
            r"1 added scale ($m_\theta$): clears Lyman-$\alpha$ & BH SR",
            color="#9A3412", fontsize=7.0, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.26", fc="#FFFBEB", ec="#F59E0B", lw=0.8), zorder=6)

    pdf_path = os.path.join(FIG_DIR, "fig0_cosmic_overview.pdf")
    png_path = os.path.join(FIG_DIR, "fig0_cosmic_overview.png")
    fig.savefig(pdf_path, dpi=600)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    make_fig0_cosmic_overview()
    make_fig1()
    make_fig2()
