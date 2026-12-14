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

ANC_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(os.path.dirname(ANC_DIR), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.1,
    "axes.linewidth": 0.85,
    "lines.linewidth": 1.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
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
            label=r"Pure SM radiation bounce ($T_b = 0.33\,M_P$)")
    ax.plot(tr["t"], tr["H"], color=C_BLUE, ls="--", lw=1.45, alpha=0.85,
            label=r"Stiff-clock bounce ($Q = 50$ to $500$)")
    ax.axhline(H_dS, color=C_TEAL, ls=":", lw=1.5,
               label=r"Exact $H_{\mathrm{dS}}^{\mathrm{LQC}}$")
    ax.axhline(0.0, color=C_GRAY, ls=":", lw=0.8)
    ax.axvline(0.0, color=C_AMBER, ls=":", lw=1.0)
    ax.scatter([0.0], [0.0], color=C_AMBER, zorder=5, s=36, edgecolor="white", lw=0.8)
    ax.annotate("Quantum bounce\n($H=0, V_{\\min}>0$)", xy=(-0.4, 0.03), xytext=(-20.8, 0.44),
                fontsize=7.3, color=C_AMBER, fontweight="bold",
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
            fontsize=7.3, color=C_TEAL, fontweight="bold",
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
                fontsize=6.9, color=C_TEAL, fontweight="bold", ha="left",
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
    ins2.text(5.2, 1.22, r"$N_c=2$ floor", fontsize=6.3, color=C_RED, fontweight="bold")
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
    b1 = lep["bench_N1_j220_eta18"]
    tr = b1["boltzmann"]["traj"]
    z = np.array(tr["z"])
    ax.loglog(z, tr["N1_eq"], color=C_GRAY, ls=":", lw=1.3, label=r"Equilibrium $N_{N_1}^{\mathrm{eq}}(z)$")
    ax.loglog(z, np.maximum(tr["N1_zero"], 1e-14), color=C_BLUE, lw=1.6, label=r"$N_{N_1}(z)$ (zero init)")
    ax.loglog(z, np.maximum(tr["N1_thermal"], 1e-14), color=C_BLUE, ls="--", lw=1.4, label=r"$N_{N_1}(z)$ (thermal init)")
    ax.loglog(z, np.maximum(tr["etaB_2f_zero"], 1e-14), color=C_TEAL, lw=2.2, label=r"$|\eta_B(z)|$ (2-fl Nardi, zero)")
    ax.loglog(z, np.maximum(tr["etaB_2f_thermal"], 1e-14), color=C_AMBER, ls="--", lw=1.6, label=r"$|\eta_B(z)|$ (2-fl Nardi, therm)")
    ax.loglog(z, np.maximum(tr["etaB_1f_zero"], 1e-14), color=C_PURPLE, ls=":", lw=1.5, label=r"$|\eta_B(z)|$ (1-fl, $0.0\%$ spread)")
    ax.axhline(6.12e-10, color=C_RED, ls="-.", lw=1.4, label=r"Planck 2018 ($6.12\!\times\!10^{-10}$)")
    ax.set_xlim(0.05, 45.0)
    ax.set_ylim(1e-12, 3.0)
    ax.set_xlabel(r"Inverse temperature $z = M_1 / T$")
    ax.set_ylabel(r"Abundance $N_{N_1}$ and $|\eta_B|$")
    ax.set_title(rf"(a) Coupled Nardi Boltzmann ($j_L=220$, $K_1={b1['boltzmann']['K1']:.1f}$)")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=6.3, frameon=True, framealpha=0.94)
    ax.grid(alpha=0.22, which="major", lw=0.6)

    # --- (b) Semi-Quantitative Simultaneous Fuzzy S^2 + Complex-Sigma Scorecard ---
    ax = axes[0, 1]
    mH_c = maj["mH_GeV"]
    labels = [
        r"$m_H / 125.2$ ($\sigma \in \mathbb{C}$)",
        r"$m_{\nu 3} / 0.050$",
        r"$m_{\nu 2} / 0.0086$",
        r"$|U_{e2}| / 0.548$",
        r"$|U_{\mu 3}| / 0.730$",
        r"$|U_{e3}| / 0.148$",
        r"$\eta_B^{(2\mathrm{f})} / 6.12\!\times\!10^{-10}$",
    ]
    vals_18 = [
        mH_c / 125.2,
        b1["m_nu_eV"][2] / 0.050,
        b1["m_nu_eV"][1] / 0.0086,
        b1["PMNS"]["Ue2"] / 0.548,
        b1["PMNS"]["Umu3"] / 0.730,
        b1["PMNS"]["Ue3"] / 0.148,
        b1["boltzmann"]["eta_2f_zero"] / 6.12e-10,
    ]
    b35 = lep["bench_N1_j220_eta35"]
    vals_35 = [
        mH_c / 125.2,
        b35["m_nu_eV"][2] / 0.050,
        b35["m_nu_eV"][1] / 0.0086,
        b35["PMNS"]["Ue2"] / 0.548,
        b35["PMNS"]["Umu3"] / 0.730,
        b35["PMNS"]["Ue3"] / 0.148,
        b35["boltzmann"]["eta_2f_zero"] / 6.12e-10,
    ]
    y_pos = np.arange(len(labels))
    ax.axvline(1.0, color=C_RED, ls="--", lw=1.4, label="PDG / Planck target (1.0)")
    ax.axvspan(0.8, 1.2, color=C_TEAL, alpha=0.10, label=r"$\pm 20\%$ band")
    ax.barh(y_pos - 0.18, vals_18, height=0.34, color=C_NAVY, alpha=0.90,
            label=rf"$\eta_u = 18$ ($K_1={b1['boltzmann']['K1']:.1f}$)")
    ax.barh(y_pos + 0.18, vals_35, height=0.34, color=C_TEAL, alpha=0.85,
            label=rf"$\eta_u = 35$ ($K_1={b35['boltzmann']['K1']:.1f}$)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 2.25)
    ax.set_xlabel(r"Model / Observed Ratio (Locked $y_{\nu 3}=0.445$, $M_3=10^{14}\,\mathrm{GeV}$)")
    ax.set_title(r"(b) Simultaneous Fuzzy-$S^2$ Scorecard ($j_L=220$)")
    ax.legend(loc="upper right", fontsize=6.5, frameon=True, framealpha=0.94)
    ax.grid(axis="x", alpha=0.22, lw=0.6)

    # --- (c) Unified Cosmic Energy Scale Ladder (61 Orders of Magnitude) ---
    ax = axes[1, 0]
    scales = [
        (r"$M_P$ (Planck)", math.log10(1.22089e19), C_NAVY),
        (r"$T_{\mathrm{bounce}}$ (SM rad)", math.log10(cov["part1"]["rad_bounce"]["T_bounce_GeV"]), C_NAVY),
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
    ax.text(1.30, 0.44, "Today\n($a=1$)", fontsize=7.4, color=C_RED, fontweight="bold",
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


if __name__ == "__main__":
    make_fig1()
    make_fig2()
