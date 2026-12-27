"""
Generate the three publication-grade figures for:
  "The Standard Model from Causal Spacetime Geometry" (Dillon Berger)

Usage:
  python3 -W error anc/make_figures.py

Reads JSON outputs from the companion scripts in anc/
(running any missing script automatically so clean-room builds work out of the box).
Outputs vector PDFs to ../figures/.
"""

import json
import math
import os
import subprocess
import sys

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "figures")
os.makedirs(OUT_DIR, exist_ok=True)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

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
    "legend.fontsize": 6.4,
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


def make_fig1(res_alg, res_split, res_hodge, res_connes, res_spec):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), dpi=300)
    fig.subplots_adjust(wspace=0.29, hspace=0.38)

    # (a) Causal 2 -> 3 Adjoint Breaking & Face Partition
    ax = axes[0, 0]
    cats = [r"$\mathrm{SU}(3)_c$" + "\n(3 fut-fut)", r"$\mathrm{SU}(2)_L$" + "\n(1 past-past)",
            r"$\mathrm{U}(1)_Y$" + "\n(Cartan $E$)", r"$X,Y$ bridges" + "\n(6 past-fut)"]
    counts = [8, 3, 1, 12]
    colors = [NAVY, TEAL, VIOLET, CRIMSON]
    x = np.arange(len(cats))
    bars = ax.bar(x, counts, width=0.56, color=colors, edgecolor="#222222", linewidth=0.7, zorder=3)
    for bar, cnt, tag in zip(bars, counts, [r"$M^2=0$", r"$M^2=0$", r"$M^2=0$", r"$M^2=4$"]):
        ax.text(bar.get_x() + bar.get_width() / 2.0, cnt + 0.35, f"{cnt}\n({tag})",
                ha="center", va="bottom", fontsize=6.9, color="#1A202C")
    ax.axvline(2.5, color=SLATE, ls="--", lw=0.95, zorder=2)
    ax.text(1.0, 16.05, r"12 massless SM bosons", ha="center", va="top", fontsize=7.2, color=NAVY)
    ax.text(3.0, 16.05, r"12 Planck-heavy", ha="center", va="top", fontsize=7.2, color=CRIMSON)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.2)
    ax.set_ylabel(r"Adjoint generators in $\mathfrak{su}(5)$ (dim 24)")
    ax.set_ylim(0, 17.0)
    ax.grid(True, axis="y")
    ax.text(0.03, 0.80,
            r"$E_{\mathrm{tr}} = -\frac{12}{5}Y$ ($1.1\times 10^{-16}$)" + "\n"
            + r"$\mathbb{Z}_6$ exact ($4.9\times 10^{-16}$)",
            transform=ax.transAxes, fontsize=6.6, va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc=LIGHT_BG, ec=SLATE, lw=0.5))
    ax.set_title(r"(a) Causal $2\to 3$ adjoint breaking of $\mathfrak{su}(5)$")

    # (b) Exact 16D Chiral Generation Multiplet Chart in (Y, B - L)
    ax = axes[0, 1]
    pts = [
        ("Q_L",    +1.0 / 6.0, +1.0 / 3.0, 6, NAVY,    (+0.10, +0.16), r"$Q_L\;(\mathbf{3},\mathbf{2})$"),
        ("u_R^c",  -2.0 / 3.0, -1.0 / 3.0, 3, TEAL,    (+0.06, -0.22), r"$u_R^c\;(\bar{\mathbf{3}},\mathbf{1})$"),
        ("d_R^c",  +1.0 / 3.0, -1.0 / 3.0, 3, AMBER,   (+0.08, -0.14), r"$d_R^c\;(\bar{\mathbf{3}},\mathbf{1})$"),
        ("L_L",    -1.0 / 2.0, -1.0,       2, CRIMSON, (+0.08, +0.04), r"$L_L\;(\mathbf{1},\mathbf{2})$"),
        ("e_R^c",  +1.0,       +1.0,       1, VIOLET,  (-0.34, -0.20), r"$e_R^c\;(\mathbf{1},\mathbf{1})$"),
        ("nu_R^c",  0.0,       +1.0,       1, SLATE,   (-0.50, +0.02), r"$\nu_R^c\;(\mathbf{1},\mathbf{1})$"),
    ]
    ax.axhline(0.0, color=SLATE, ls=":", lw=0.75)
    ax.axvline(0.0, color=SLATE, ls=":", lw=0.75)
    for _, yv, blv, mult, col, (dx, dy), lbl in pts:
        ax.scatter([yv], [blv], s=55 + 32 * mult, color=col, edgecolor="white", linewidth=0.9, zorder=4)
        ax.text(yv + dx, blv + dy, lbl, fontsize=7.0, color=col, va="center")
    ax.set_xlabel(r"Hypercharge $Y$")
    ax.set_ylabel(r"Exact $B - L = \frac{4}{5}Y - \frac{1}{5}(2N_F - 5)$")
    ax.set_xlim(-0.92, 1.25)
    ax.set_ylim(-1.35, 1.32)
    ax.grid(True)
    ax.text(0.97, 0.05,
            r"Even $\Lambda^*(\mathbb{C}^5) = \mathbf{16}$ (6 anomalies $= 0$)" + "\n"
            + r"KO-dim 6: $J^2=+1,\; JD=+DJ,\; J\gamma=-\gamma J$",
            transform=ax.transAxes, fontsize=6.1, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.24", fc=LIGHT_BG, ec=SLATE, lw=0.5))
    ax.set_title(r"(b) Exact chiral generation in $(Y,\, B-L)$")

    # (c) Causal Doublet-Triplet Splitting & Schematic Spectral-Action Potential
    ax = axes[1, 0]
    phi = np.linspace(-1.45, 1.45, 300)
    V_H = -2.0 * phi ** 2 + phi ** 4
    V_T = +4.0 * phi ** 2 + phi ** 4
    ax.plot(phi, V_H, "-", color=NAVY, lw=1.9, label=r"Higgs $H$ ($P_{\mathrm{fut}}=0$; spectral $-\mu_H^2|H|^2 + \lambda|H|^4$)")
    ax.plot(phi, V_T, "--", color=CRIMSON, lw=1.6, label=r"Color triplet $T$ ($P_{\mathrm{fut}}=+1 \Rightarrow +M_T^2|T|^2$)")
    ax.scatter([-1.0, 1.0], [-1.0, -1.0], s=38, color=TEAL, edgecolor="white", zorder=5,
               label=r"Neutral vacuum $\langle H\rangle = (0,v)$ ($m_\gamma^2 = 0$)")
    ax.axhline(0.0, color=SLATE, ls=":", lw=0.75)
    ax.set_xlabel(r"Scalar field amplitude $\Phi / v$")
    ax.set_ylabel(r"Schematic potential $V(\Phi) / V_0$")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.85, 3.65)
    ax.grid(True)
    ax.legend(loc="upper center", frameon=True, framealpha=0.92, fontsize=6.1)
    ax.text(0.50, 0.03,
            r"1st-order excludes triplets; inner fluct dim 4 (leak $2.5\times 10^{-32}$)",
            transform=ax.transAxes, fontsize=5.9, ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.22", fc=LIGHT_BG, ec=SLATE, lw=0.5))
    ax.set_title(r"(c) Causal doublet-triplet split and Mexican hat")

    # (d) Linearized 4D 12^4 Periodic Lattice Proca/Landau Propagator (12 SM vs 12 X,Y)
    ax = axes[1, 1]
    rows_ym = res_hodge["part2_4d_ym_propagator"]["propagator_by_r"]
    rs = np.array([row["r"] for row in rows_ym], dtype=float)
    g_sm = np.array([row["G_SM"] for row in rows_ym], dtype=float)
    g_sm_sh = np.array([row["G_SM_shifted"] for row in rows_ym], dtype=float)
    g_cont = np.array([row["G_4D_cont"] for row in rows_ym], dtype=float)
    g_xy = np.array([row["G_XY"] for row in rows_ym], dtype=float)

    ax.semilogy(rs, g_sm_sh, "o-", color=NAVY, lw=1.8, ms=5.0, label=r"12 massless SM ($G_{\mathrm{SM}} - G_{\mathrm{antipode}}$)")
    ax.semilogy(rs, g_sm, "o:", color=VIOLET, lw=1.1, ms=3.5, alpha=0.75, label=r"Raw periodic $12^4$ torus $G_{\mathrm{SM}}(r)$")
    ax.semilogy(rs, g_cont, "--", color=TEAL, lw=1.4, label=r"Continuum 4D law $1/(4\pi^2 r^2)$")
    ax.semilogy(rs, g_xy, "s-", color=CRIMSON, lw=1.6, ms=4.5, label=r"12 heavy $X,Y$ bosons ($M_X^2 = 4$)")
    ax.set_xlabel(r"Lattice separation $r$ ($12^4$ Euclidean torus)")
    ax.set_ylabel(r"Position-space propagator $G(r)$")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(5e-7, 8e-2)
    ax.grid(True, which="both")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=5.9)
    ax.text(0.97, 0.94,
            r"Pos-space $\partial_\mu^- G_{\mu 0}$: $2.2\times 10^{-17}$" + "\n"
            + r"Raw $G_{XY}/G_{\mathrm{SM}}(r=5) = 3.2\times 10^{-3}$",
            transform=ax.transAxes, fontsize=6.2, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc=LIGHT_BG, ec=SLATE, lw=0.5))
    ax.set_title(r"(d) Linearized 4D lattice Proca screening")

    pdf_path = os.path.join(OUT_DIR, "fig1_2to3_causal_sm_and_higgs.pdf")
    fig.savefig(pdf_path)
    plt.close(fig)
    print("Wrote", pdf_path)


def make_fig2(res_rg, res_hodge, res_connes, res_spec):
    import hodge_star_and_lattice_proca as hslp

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), dpi=300)
    fig.subplots_adjust(wspace=0.29, hspace=0.38)

    # (a) Exact 2-Loop SM Gauge Coupling Running (M_Z -> M_P) + Causal 8:7:5 Benchmark
    ax = axes[0, 0]
    M_Z, M_P = 91.1876, 1.2209e19
    t_P = math.log(M_P / M_Z)
    aem_inv, s2w, as_0 = 127.951, 0.23122, 0.1180
    a1_0 = (5.0 / 3.0) / (aem_inv * (1.0 - s2w))
    a2_0 = 1.0 / (aem_inv * s2w)
    y0 = [math.sqrt(4 * math.pi * a1_0), math.sqrt(4 * math.pi * a2_0), math.sqrt(4 * math.pi * as_0), 0.95]
    b = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
    B = np.array([[199 / 50, 27 / 10, 44 / 5], [9 / 10, 35 / 6, 12.0], [11 / 10, 9 / 2, -26.0]])
    c_yt = np.array([17 / 10, 3 / 2, 2.0])
    l1 = 1.0 / (16.0 * math.pi ** 2)
    l2 = l1 * l1

    def rhs_g(t, y):
        g = np.array(y[:3])
        dg = l1 * b * g ** 3 + l2 * g ** 3 * (B @ (g * g) - c_yt * y[3] ** 2)
        dyt = l1 * y[3] * (4.5 * y[3] ** 2 - 8 * y[2] ** 2 - 2.25 * y[1] ** 2 - 0.85 * y[0] ** 2)
        return [dg[0], dg[1], dg[2], dyt]

    ts = np.linspace(0.0, t_P, 200)
    sol = solve_ivp(rhs_g, (0.0, t_P), y0, t_eval=ts, method="DOP853", rtol=1e-10, atol=1e-12)
    log_mu = np.log10(M_Z * np.exp(ts))
    a1_inv = 4 * math.pi / sol.y[0] ** 2
    a2_inv = 4 * math.pi / sol.y[1] ** 2
    a3_inv = 4 * math.pi / sol.y[2] ** 2

    ax.plot(log_mu, a1_inv, "-", color=VIOLET, lw=1.7, label=r"$\alpha_1^{-1}(\mu)$ ($\mathrm{U}(1)_Y$)")
    ax.plot(log_mu, a2_inv, "-", color=TEAL, lw=1.7, label=r"$\alpha_2^{-1}(\mu)$ ($\mathrm{SU}(2)_L$)")
    ax.plot(log_mu, a3_inv, "-", color=NAVY, lw=1.7, label=r"$\alpha_3^{-1}(\mu)$ ($\mathrm{SU}(3)_c$)")
    K0_vis = a2_inv[-1] / 7.0
    x_mp = log_mu[-1]
    ax.scatter([x_mp, x_mp, x_mp], [5.0 * K0_vis, 7.0 * K0_vis, 8.0 * K0_vis],
               marker="D", s=26, color=CRIMSON, edgecolor="white", linewidth=0.5, zorder=5,
               label=r"Causal $8:7:5$ at $M_P$")
    ax.set_xlabel(r"Renormalization scale $\log_{10}(\mu / \mathrm{GeV})$")
    ax.set_ylabel(r"Inverse gauge coupling $\alpha_i^{-1}(\mu)$")
    ax.set_xlim(1.8, 19.6)
    ax.set_ylim(0, 66)
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax.text(0.97, 0.06,
            r"SM+8:7:5 ($n_H\!=\!1$): $\sin^2\theta_W=0.219,\;\alpha_s=0.100$" + "\n"
            + r"Inert $n_H\!=\!2$+8:7:5: $\sin^2\theta_W=0.220,\;\alpha_s=0.113$",
            transform=ax.transAxes, fontsize=6.0, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.24", fc=LIGHT_BG, ec=SLATE, lw=0.5))
    ax.set_title(r"(a) Two-loop gauge running and causal $8:7:5$ split")

    # (b) Two-Loop Higgs Quartic: Pure SM Criticality vs Exact O_Maj Sigma-Portal Stabilization
    ax = axes[0, 1]
    r_higgs = res_connes["part2_thresholds_and_higgs"]
    lmu_h = np.array(r_higgs["higgs_curve_log10_mu"])
    lam_h = np.array(r_higgs["higgs_curve_lam"])
    mu_z_log = math.log10(r_higgs["mu_zero_GeV"])

    c_sig = res_spec["part2_sigma_portal_and_hierarchy"]["curve_stable_rho1p2"]
    lmu_s = np.array(c_sig["log10_mu"])
    lam_s = np.array(c_sig["lam_H"])

    ax.plot(lmu_h, lam_h, "-", color=NAVY, lw=1.8, label=r"Pure SM $\lambda_H(\mu)$ (Buttazzo benchmark)")
    ax.plot(lmu_s, lam_s, "-", color=TEAL, lw=1.8, label=r"Spectral SM+$\sigma$ ($\rho=1.2,\,y_M=2g_2$)")
    ax.axhline(0.0, color=CRIMSON, ls="--", lw=0.95, label=r"Stability boundary $\lambda_H = 0$")
    ax.scatter([mu_z_log], [0.0], s=30, color=AMBER, edgecolor="white", zorder=5)
    ax.annotate(r"$\mu_0 = 9.0\times 10^9$ GeV", xy=(mu_z_log, -0.002), xytext=(mu_z_log - 5.2, -0.038),
                fontsize=6.4, color=AMBER, arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.9))
    ax.set_xlabel(r"Renormalization scale $\log_{10}(\mu / \mathrm{GeV})$")
    ax.set_ylabel(r"Higgs quartic coupling $\lambda_H(\mu)$")
    ax.set_xlim(2.1, 19.6)
    ax.set_ylim(-0.068, 0.32)
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.0)
    ax.text(0.97, 0.04,
            r"SM+$\sigma$ ($M_R=10^{14}$): $m_H = 131.5$ GeV" + "\n"
            + r"$m_\nu = 0.060$ eV, $\lambda_{\mathrm{eff}}(M_R)=+0.010$",
            transform=ax.transAxes, fontsize=6.0, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.22", fc=LIGHT_BG, ec=SLATE, lw=0.5))
    ax.set_title(r"(b) Two-loop Higgs criticality and $\sigma$-portal stability")

    # (c) Geometric Obstruction Plane: True 2D Reachable Classical Regions vs Chiral Causal 8:7:5
    ax = axes[1, 0]
    ff_hodge, pf_hodge = [], []
    ff_m1, pf_m1 = [], []
    ff_m4, pf_m4 = [], []

    def mdot(a, b):
        return -a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]

    s3 = math.sqrt(3.0)
    for Z in np.linspace(0.25, 1.80, 48):
        for T in np.linspace(0.03, 0.485, 42):
            if Z <= T + 0.01:
                continue
            h = hslp.lorentzian_2to3_hodge_star(float(Z), float(T))
            if h is not None:
                cf, cp, cpf = h["signed"]
                if cp > 1e-9 and 0.40 <= cf / cp <= 2.35 and 1.48 <= cpf / cp <= 2.60:
                    ff_hodge.append(cf / cp)
                    pf_hodge.append(cpf / cp)
            # Model 1 (primal area A_ab) & Model 4 (A_ab / |Theta_ab|) reachable 2D clouds:
            A_pp = 0.75 * s3
            A_ff = Z * math.sqrt(1.0 - T * T)
            A_pf = 0.5 * s3 * math.sqrt(0.25 + Z * Z - T * T)
            u1, v1 = A_ff / A_pp, A_pf / A_pp
            if 0.45 <= u1 <= 2.35 and 0.15 <= v1 <= 2.45:
                ff_m1.append(u1); pf_m1.append(v1)
            # Compute rapidities for Model 4 with outward-normal sign matching causal_split_and_higgs.py:
            V = [
                np.array([0.0, 1.0, 0.0, 0.0]),
                np.array([0.0, -0.5, 0.5 * s3, 0.0]),
                np.array([0.0, -0.5, -0.5 * s3, 0.0]),
                np.array([T, 0.0, 0.0, Z]),
                np.array([T, 0.0, 0.0, -Z]),
            ]
            Ns = []
            ok_sp = True
            for a in range(5):
                vs = [V[i] for i in range(5) if i != a]
                E_m = np.array([vs[1] - vs[0], vs[2] - vs[0], vs[3] - vs[0]])
                vec = np.zeros(4)
                for mu in range(4):
                    cols = [c for c in range(4) if c != mu]
                    vec[mu] = (-1.0 if mu == 0 else 1.0) * ((-1.0) ** mu) * np.linalg.det(E_m[:, cols])
                if mdot(vec, V[a] - vs[0]) < 0.0:
                    vec = -vec
                n2 = mdot(vec, vec)
                if n2 >= 0:
                    ok_sp = False
                    break
                Ns.append(vec / math.sqrt(-n2))
            if ok_sp:
                t_ff = math.acosh(max(1.0, abs(mdot(Ns[0], Ns[1]))))
                t_pp = math.acosh(max(1.0, abs(mdot(Ns[3], Ns[4]))))
                t_pf = math.acosh(max(1.0, abs(mdot(Ns[0], Ns[3]))))
                if min(t_ff, t_pp, t_pf) > 1e-8:
                    u4 = (A_ff / t_ff) / (A_pp / t_pp)
                    v4 = (A_pf / t_pf) / (A_pp / t_pp)
                    if 0.45 <= u4 <= 2.35 and 0.15 <= v4 <= 2.45:
                        ff_m4.append(u4); pf_m4.append(v4)

    ax.axhspan(1.50, 2.55, color=TEAL, alpha=0.10, zorder=1)
    ax.scatter(ff_hodge, pf_hodge, s=6, color=TEAL, alpha=0.40, edgecolors="none", zorder=2,
               label=r"4D DEC Hodge $|A^*_{ab}/A_{ab}|$ ($\geq 3/2$)")
    ax.axhline(1.50, color=TEAL, ls="--", lw=1.0, zorder=3)
    ax.scatter(ff_m1, pf_m1, s=5, color=CRIMSON, alpha=0.22, edgecolors="none", zorder=2,
               label=r"Primal area $A_{ab}$ (2D cloud)")
    ax.scatter(ff_m4, pf_m4, s=5, color=SLATE, alpha=0.18, edgecolors="none", zorder=2,
               label=r"Boost $A_{ab}/|\Theta_{ab}|$ ($v > 2u/(3u+1)$)")
    u_line = np.linspace(0.77, 2.35, 100)
    ax.plot(u_line, np.sqrt(1.0 / 9.0 + 0.75 * u_line ** 2), ":", color=CRIMSON, lw=1.2, zorder=4)
    u_m4 = np.linspace(0.45, 2.35, 120)
    ax.plot(u_m4, 2.0 * u_m4 / (3.0 * u_m4 + 1.0), ":", color=SLATE, lw=1.1, zorder=4)
    ax.scatter([1.0], [0.5], marker="D", s=46, color=AMBER, edgecolor="#222222", linewidth=0.65, zorder=6,
               label=r"Chiral causal $\Pi_{\mathrm{causal}}$ ($8:7:5$)")
    ax.scatter([0.9022], [0.4509], marker="*", s=115, color=NAVY, edgecolor="white", linewidth=0.55, zorder=7,
               label=r"2-loop PDG SM target ($0.902,\,0.451$)")
    w2h = res_connes["part2_thresholds_and_higgs"]["2HDM_MP_weights"]
    ax.scatter([w2h["c_ff"] / w2h["c_pp"]], [w2h["c_pf"] / w2h["c_pp"]], marker="^", s=46,
               color=VIOLET, edgecolor="white", linewidth=0.5, zorder=6,
               label=r"Inert $n_H\!=\!2$ target ($0.930,\,0.453$)")
    ax.text(0.50, 1.56, r"DEC Hodge $\geq 3/2$", fontsize=6.2, color=TEAL, ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))
    ax.set_xlabel(r"Spatial face-weight ratio $c_{ff} / c_{pp}$")
    ax.set_ylabel(r"Bridge face-weight ratio $c_{pf} / c_{pp}$")
    ax.set_xlim(0.45, 2.35)
    ax.set_ylim(0.15, 2.45)
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=5.5)
    ax.set_title(r"(c) 2D classical weight clouds vs causal $\Pi_{\mathrm{causal}}$")

    # (d) Exact Fuzzy 2-Sphere Monopole Flux q = 3: 3 Chiral Zero Modes & Boost Yukawa Hierarchy
    ax = axes[1, 1]
    r_gen = res_spec["part3_fuzzy_s2_monopole_3gen"]
    scan = r_gen["eta_hierarchy_scan"]
    etas = np.array([row["eta"] for row in scan], dtype=float)
    m1s = np.array([row["diag_kz_plus1"] for row in scan], dtype=float)
    m2s = np.array([row["diag_kz_0"] for row in scan], dtype=float)
    m3s = np.array([row["diag_kz_minus1"] for row in scan], dtype=float)

    ax.semilogy(etas, m3s, "o-", color=NAVY, lw=1.8, ms=4.6, label=r"3rd gen ($K_z=-1$, North pole)")
    ax.semilogy(etas, m2s, "s-", color=TEAL, lw=1.8, ms=4.4, label=r"2nd gen ($K_z=0$, floor $1/9$)")
    ax.semilogy(etas, m1s, "^-", color=CRIMSON, lw=1.8, ms=4.8, label=r"1st gen ($K_z=+1$, floor $1/153$)")
    ax.axhline(1.0 / 9.0, color=TEAL, ls=":", lw=0.85, alpha=0.7)
    ax.axhline(1.0 / 153.0, color=CRIMSON, ls=":", lw=0.85, alpha=0.7)
    ax.set_xlabel(r"Causal Higgs boost rapidity $\eta$ on fuzzy $S^2$ ($q=3$)")
    ax.set_ylabel(r"Normalized Yukawa eigenvalue $m_k / m_3$")
    ax.set_xlim(-0.6, 16.8)
    ax.set_ylim(2.5e-3, 22.0)
    ax.grid(True, which="both")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.0)
    ax.text(0.97, 0.95,
            r"Fuzzy $S^2$ ($j_L=8,\,q=3$, dim 680)" + "\n"
            + r"Index $= +3$ (3 chiral, 0 mirrors)" + "\n"
            + r"$M_{\mathrm{KK}} = 1.84\,R_{S^2}^{-1}$ (exact $\sqrt{17/5}$)",
            transform=ax.transAxes, fontsize=6.0, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.24", fc=LIGHT_BG, ec=SLATE, lw=0.5))
    ax.set_title(r"(d) Fuzzy $S^2$ ($q=3$) 3-gen chiral index and hierarchy")

    pdf_path = os.path.join(OUT_DIR, "fig2_rg_hodge_stability_and_3gen.pdf")
    fig.savefig(pdf_path)
    plt.close(fig)
    print("Wrote", pdf_path)


# =============================================================================
# VECTOR 3D GEOMETRIC 2 -> 3 CAUSAL PACHNER FLIP RENDERER (FIG. 1)
# =============================================================================
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.path import Path as MplPath


def _mix_rgb_p2(hex_a, hex_b, t):
    ra, ga, ba = matplotlib.colors.to_rgb(hex_a)
    rb, gb, bb = matplotlib.colors.to_rgb(hex_b)
    return (ra + (rb - ra) * t, ga + (gb - ga) * t, ba + (bb - bb) * t)


def _draw_ribbon_p2(ax, pA, pB, bow=0.22, col_main="#D97706", col_soft="#FEF3C7",
                    lw=1.15, alpha=1.0, dashed=False, zord=5.0):
    d = pB - pA
    dist = float(np.linalg.norm(d))
    if dist < 1e-6:
        return
    n = np.array([-d[1], d[0]]) / dist
    mid = 0.5 * (pA + pB)
    ts = np.linspace(0.0, 1.0, 56)
    ctrl_p = mid + (bow * dist) * n
    ctrl_m = mid - (bow * dist) * n
    pts_p = ((1.0 - ts)[:, None] ** 2) * pA + (2.0 * (1.0 - ts) * ts)[:, None] * ctrl_p + (ts[:, None] ** 2) * pB
    pts_m = ((1.0 - ts)[:, None] ** 2) * pA + (2.0 * (1.0 - ts) * ts)[:, None] * ctrl_m + (ts[:, None] ** 2) * pB
    if not dashed:
        poly_pts = np.vstack([pts_p, pts_m[::-1]])
        ax.add_patch(Polygon(poly_pts, closed=True, facecolor=col_soft, edgecolor="none",
                             alpha=0.45 * alpha, zorder=zord))
    ls = (0, (3.2, 2.2)) if dashed else "-"
    ax.plot(pts_p[:, 0], pts_p[:, 1], color=col_main, ls=ls, lw=lw, alpha=0.92 * alpha, zorder=zord + 0.1)
    ax.plot(pts_m[:, 0], pts_m[:, 1], color=col_main, ls=ls, lw=lw, alpha=0.92 * alpha, zorder=zord + 0.1)


def _draw_curved_bridge_3d(ax, p0_3d, p1_3d, proj_fn, offset2d, scale, bulge_3d,
                           col_main="#D97706", col_soft="#FEF3C7", lw=1.12, zord=5.2):
    """Draw a smooth 3D perspective-projected curved double-ribbon bridge between two dual nodes."""
    ts = np.linspace(0.0, 1.0, 64)
    mid3 = 0.5 * (p0_3d + p1_3d) + bulge_3d
    c3 = ((1.0 - ts)[:, None] ** 2) * p0_3d + (2.0 * (1.0 - ts) * ts)[:, None] * mid3 + (ts[:, None] ** 2) * p1_3d
    pts_list, zs = [], []
    for pt in c3:
        p2, zv = proj_fn(pt, offset2d, scale)
        pts_list.append(p2)
        zs.append(zv)
    pts = np.array(pts_list)
    z_mean = float(np.mean(zs))

    tang = np.gradient(pts, axis=0)
    tnorm = np.maximum(1e-8, np.linalg.norm(tang, axis=1))
    perp = np.column_stack([-tang[:, 1] / tnorm, tang[:, 0] / tnorm])
    env = 0.048 * scale * np.sin(math.pi * ts)
    upper = pts + env[:, None] * perp
    lower = pts - env[:, None] * perp

    is_back = z_mean < -0.18
    al = 0.58 if is_back else 0.94
    ls = (0, (3.2, 2.2)) if is_back else "-"
    if not is_back:
        ax.add_patch(Polygon(np.vstack([upper, lower[::-1]]), closed=True,
                             facecolor=col_soft, edgecolor="none", alpha=0.40, zorder=zord))
    ax.plot(upper[:, 0], upper[:, 1], color=col_main, ls=ls, lw=lw, alpha=al, zorder=zord + 0.1)
    ax.plot(lower[:, 0], lower[:, 1], color=col_main, ls=ls, lw=lw, alpha=al, zorder=zord + 0.1)


def make_fig0_2to3_geometry():
    # Exact 1:1 print width matching LaTeX \textwidth (6.38 in) with aligned outer panel edges
    # and clean architectural gutters for the Past -> Transition -> Future flow cues.
    fig_w, fig_h = 6.44, 6.00
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Exact aspect-matched panel boxes so left/right borders of (a), (b), and (c) align cleanly
    # while leaving a crisp 0.36 in horizontal gutter between (a) and (b), an uncluttered
    # middle transition channel above (c), and a subtle architectural flow strip at top.
    x_left, x_right = 0.014, 0.986
    w_full = x_right - x_left                                     # 0.972 -> 6.260 in
    g_ab = 0.056                                                  # 0.361 in horizontal gutter
    w_ab = 0.5 * (w_full - g_ab)                                  # 0.458 -> 2.950 in each
    h_ab = (w_ab * fig_w) / (4.32 / 3.40) / fig_h                 # exact equal-aspect height for (a),(b)
    h_c = (w_full * fig_w) / (11.90 / 4.84) / fig_h               # exact equal-aspect height for (c)

    y0_c = 0.012
    y1_c = y0_c + h_c
    y0_ab = y1_c + 0.085                                          # ~0.51 in channel for (c) title + (b)->(c) flow
    y1_ab = y0_ab + h_ab

    ax_a = fig.add_axes([x_left, y0_ab, w_ab, h_ab])
    ax_b = fig.add_axes([x_right - w_ab, y0_ab, w_ab, h_ab])
    ax_c = fig.add_axes([x_left, y0_c, w_full, h_c])

    for ax, ttl in [
        (ax_a, r"(a) Past Slice: 2 Tetrahedra ($P_1, P_2$, $Y = +\frac{1}{2}$)"),
        (ax_b, r"(b) Mid-Transition $2 \rightarrow 3$ Recoupling"),
        (ax_c, r"(c) Future Slice: 3 Color-Triplet Wedges ($F_1, F_2, F_3$, $Y = -\frac{1}{3}$) & Symmetry Breaking"),
    ]:
        ax.set_facecolor("#FFFFFF")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([]); ax.set_yticks([])
        for sp_ax in ax.spines.values():
            sp_ax.set_edgecolor("#CBD5E1")
            sp_ax.set_linewidth(0.78)
        ax.set_title(ttl, fontsize=8.65, pad=5.2, color="#0F172A")

    # -------------------------------------------------------------------------
    # Subtle Architectural Time-Evolution Flow Cues (100% pure Computer Modern)
    # -------------------------------------------------------------------------
    # 1. Top architectural flow strip: one elementary 2 -> 3 forward tick
    bar_h = 0.036
    bar_y0 = 0.992 - bar_h
    bar_yc = bar_y0 + 0.5 * bar_h
    fig.add_artist(FancyBboxPatch(
        (x_left + 0.002, bar_y0), w_full - 0.004, bar_h,
        boxstyle="round,pad=0.002,rounding_size=0.007",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.68,
        transform=fig.transFigure, zorder=2.0
    ))
    fig.text(x_left + 0.018, bar_yc,
             r"Forward $2 \rightarrow 3$ spacetime tick (fixed 6-faced shell)",
             fontsize=7.45, color="#334155", ha="left", va="center",
             transform=fig.transFigure, zorder=3.0)

    # Subtle vertical divider separating the physical headline from the 3-step sequence
    fig.add_artist(plt.Line2D(
        [0.436, 0.436], [bar_y0 + 0.007, bar_y0 + bar_h - 0.007],
        color="#CBD5E1", linewidth=0.75, transform=fig.transFigure, zorder=3.0
    ))

    # Three color-keyed stages with symmetric crisp vector arrows inside the right half
    stages = [
        (0.520, r"(a) Past (2 tet)", "#4338CA"),
        (0.701, r"(b) Transition", "#1D4ED8"),
        (0.892, r"(c) Future (3 wedges)", "#0F766E"),
    ]
    for sx, stxt, scol in stages:
        fig.text(sx, bar_yc, stxt, fontsize=7.45, color=scol,
                 ha="center", va="center", transform=fig.transFigure, zorder=3.0)
    for ax0, ax1 in [(0.598, 0.634), (0.768, 0.804)]:
        fig.add_artist(FancyArrowPatch(
            (ax0, bar_yc), (ax1, bar_yc),
            arrowstyle="-|>,head_length=3.3,head_width=1.8",
            color="#64748B", linewidth=0.92,
            transform=fig.transFigure, zorder=3.0
        ))

    # 2. Horizontal gutter flow arrow linking Panel (a) -> Panel (b)
    y_arr_ab = y0_ab + 0.55 * h_ab
    x_arr_l = x_left + w_ab + 0.009
    x_arr_r = (x_right - w_ab) - 0.009
    fig.add_artist(FancyArrowPatch(
        (x_arr_l, y_arr_ab), (x_arr_r, y_arr_ab),
        arrowstyle="-|>,head_length=4.1,head_width=2.3",
        color="#475569", linewidth=1.18,
        transform=fig.transFigure, zorder=4.0
    ))
    fig.text(0.500, y_arr_ab + 0.012, r"$2 \rightarrow 3$",
             fontsize=7.3, color="#334155", ha="center", va="bottom",
             transform=fig.transFigure, zorder=4.0)

    # 3. Seamless architectural rounded-elbow connector from Panel (b) down-left to Panel (c)
    # Clears Panel (b)'s bottom border and stops with balanced padding above Panel (c)'s title.
    xb_mid = (x_right - w_ab) + 0.5 * w_ab
    xc_mid = 0.500
    y_top_elbow = y0_ab - 0.009
    y_rail = y0_ab - 0.026
    y_tip = y1_c + 0.043
    rx = 0.014
    ry = 0.011
    verts = [
        (xb_mid, y_top_elbow),
        (xb_mid, y_rail + ry),
        (xb_mid, y_rail), (xb_mid - rx, y_rail),
        (xc_mid + rx, y_rail),
        (xc_mid, y_rail), (xc_mid, y_rail - ry),
        (xc_mid, y_tip),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE3, MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CURVE3, MplPath.CURVE3,
        MplPath.LINETO,
    ]
    fig.add_artist(FancyArrowPatch(
        path=MplPath(verts, codes),
        arrowstyle="-|>,head_length=4.1,head_width=2.3",
        facecolor="#475569", edgecolor="#475569",
        linewidth=1.12, shrinkA=0, shrinkB=0,
        transform=fig.transFigure, zorder=3.8
    ))
    fig.text(0.5 * (xb_mid + xc_mid), y_rail, r"  spine locks  ",
             fontsize=6.9, color="#0F766E", ha="center", va="center",
             bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none"),
             transform=fig.transFigure, zorder=4.2)

    # Shared canonical 3D triangular bipyramid geometry with elevated 3D perspective:
    # Azimuths (228, 108, -12 deg) + pitch 30 deg + gentle perspective foreshortening (d_cam = 6.8)
    # opens up the horizontal pp triangle and clearly separates all three 120-deg ff wedges from the N-S spine.
    R_eq, H_bi = 1.08, 1.24
    ang_e = [math.radians(228.0), math.radians(108.0), math.radians(-12.0)]
    V3 = {
        "N":  np.array([0.0,  H_bi, 0.0]),
        "S":  np.array([0.0, -H_bi, 0.0]),
        "E1": np.array([R_eq * math.cos(ang_e[0]), 0.0, R_eq * math.sin(ang_e[0])]),
        "E2": np.array([R_eq * math.cos(ang_e[1]), 0.0, R_eq * math.sin(ang_e[1])]),
        "E3": np.array([R_eq * math.cos(ang_e[2]), 0.0, R_eq * math.sin(ang_e[2])]),
    }

    pitch = math.radians(30.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    R_cam = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    d_cam = 6.8

    def proj2(pt3, off, sc=1.0):
        s = pt3 @ R_cam.T
        persp = d_cam / (d_cam - s[2])
        return s[:2] * persp * sc + off, float(s[2])

    # Exact visibility determination for the 6 outer faces of the bipyramid
    outer_tris = [
        ("N", "E1", "E2"), ("N", "E2", "E3"), ("N", "E3", "E1"),
        ("S", "E1", "E2"), ("S", "E2", "E3"), ("S", "E3", "E1"),
    ]
    all_outer_edges = [
        ("N", "E1"), ("N", "E2"), ("N", "E3"),
        ("S", "E1"), ("S", "E2"), ("S", "E3"),
        ("E1", "E2"), ("E2", "E3"), ("E1", "E3"),
    ]
    cam_pos = np.array([0.0, 0.0, d_cam])
    front_tris = []
    front_edge_set = set()
    for tri in outer_tris:
        pts_c = [V3[k] @ R_cam.T for k in tri]
        cent = (pts_c[0] + pts_c[1] + pts_c[2]) / 3.0
        nrm = np.cross(pts_c[1] - pts_c[0], pts_c[2] - pts_c[0])
        if float(np.dot(nrm, cent)) < 0.0:
            nrm = -nrm
        if float(np.dot(nrm, cam_pos - cent)) > 0.0:
            front_tris.append(tri)
            for u, v in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])]:
                front_edge_set.add(tuple(sorted((u, v))))

    outer_front_edges = [e for e in all_outer_edges if tuple(sorted(e)) in front_edge_set]
    outer_back_edges = [e for e in all_outer_edges if tuple(sorted(e)) not in front_edge_set]

    def draw_bipyramid_cage(ax, off, sc, front_col="#1E293B", back_col="#94A3B8",
                            lw_f=1.18, lw_b=0.86, alpha_f=0.90, alpha_b=0.66, z_back=2.2, z_front=6.2):
        for a, b in outer_back_edges:
            pa, _ = proj2(V3[a], off, sc); pb, _ = proj2(V3[b], off, sc)
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=back_col, ls=(0, (3.4, 2.5)),
                    lw=lw_b, alpha=alpha_b, zorder=z_back)
        for a, b in outer_front_edges:
            pa, _ = proj2(V3[a], off, sc); pb, _ = proj2(V3[b], off, sc)
            ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=front_col, ls="-",
                    lw=lw_f, alpha=alpha_f, zorder=z_front)

    # -------------------------------------------------------------------------
    # Panel (a): Past Slice: 2 Glued Tetrahedra (P1, P2) across Warm Amber pp Triangle
    # -------------------------------------------------------------------------
    ax = ax_a
    ax.set_ylim(-1.84, 1.56)
    ax.set_xlim(-2.16, 2.16)
    off_a = np.array([-0.34, 0.18])
    sc_a = 0.88

    # Subtle faceted shading on visible outer faces
    face_shades_a = {
        ("N", "E1", "E2"): ("#C7D2FE", 0.24),
        ("N", "E2", "E3"): ("#A5B4FC", 0.16),
        ("N", "E3", "E1"): ("#818CF8", 0.12),
        ("S", "E1", "E2"): ("#BAE6FD", 0.28),
        ("S", "E2", "E3"): ("#7DD3FC", 0.20),
        ("S", "E3", "E1"): ("#38BDF8", 0.14),
    }
    for tri in front_tris:
        col, al = face_shades_a[tri]
        pts = np.array([proj2(V3[k], off_a, sc_a)[0] for k in tri])
        ax.add_patch(Polygon(pts, closed=True, facecolor=col, edgecolor="none", alpha=al, zorder=2.6))

    # Wide perspective equatorial pp weak face
    eq_pts_a = np.array([proj2(V3[k], off_a, sc_a)[0] for k in ("E1", "E2", "E3")])
    ax.add_patch(Polygon(eq_pts_a, closed=True, facecolor="#F59E0B", edgecolor="none", alpha=0.34, zorder=3.6))
    for k0, k1 in [("E1", "E2"), ("E2", "E3"), ("E1", "E3")]:
        is_bk = tuple(sorted((k0, k1))) not in front_edge_set
        p0, _ = proj2(V3[k0], off_a, sc_a); p1, _ = proj2(V3[k1], off_a, sc_a)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#D97706",
                ls=(0, (3.2, 2.2)) if is_bk else "-", lw=1.35 if not is_bk else 1.05,
                alpha=0.95 if not is_bk else 0.72, zorder=4.2)

    draw_bipyramid_cage(ax, off_a, sc_a, front_col="#334155", back_col="#94A3B8",
                        lw_f=1.15, lw_b=0.82, z_back=2.3, z_front=5.8)

    c_p1 = (V3["N"] + V3["E1"] + V3["E2"] + V3["E3"]) / 4.0 + np.array([0.0, 0.16, 0.0])
    c_p2 = (V3["S"] + V3["E1"] + V3["E2"] + V3["E3"]) / 4.0 - np.array([0.0, 0.24, 0.0])
    p_p1, _ = proj2(c_p1, off_a, sc_a)
    p_p2, _ = proj2(c_p2, off_a, sc_a)
    p_eq_c, _ = proj2(np.zeros(3), off_a, sc_a)

    _draw_ribbon_p2(ax, p_p1, p_p2, bow=0.14, col_main="#D97706", col_soft="#FDE68A", lw=1.12, zord=4.7)
    ax.scatter([p_eq_c[0]], [p_eq_c[1]], s=16, color="#D97706", edgecolor="#FFFFFF", lw=0.7, zorder=5.1)
    for pp, col in [(p_p1, "#4338CA"), (p_p2, "#0284C7")]:
        ax.scatter([pp[0]], [pp[1]], s=84, color=col, alpha=0.20, edgecolors="none", zorder=6.2)
        ax.scatter([pp[0]], [pp[1]], s=28, color="#FFFFFF", edgecolors=col, lw=1.55, zorder=6.4)

    for lbl, pp, bpos, col in [
        (r"$P_1\,(+\frac{1}{2})$", p_p1, (1.42, 0.88), "#4338CA"),
        (r"$P_2\,(+\frac{1}{2})$", p_p2, (1.42, -0.56), "#0369A1"),
    ]:
        ax.annotate(lbl, xy=(pp[0] + 0.07, pp[1]), xytext=bpos,
                    color=col, fontsize=7.8, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.23", fc="#FFFFFF", ec=col, lw=0.88),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.78, shrinkA=2, shrinkB=4),
                    zorder=8.0)

    p_pp_target, _ = proj2(0.58 * V3["E1"] + 0.16 * V3["E2"], off_a, sc_a)
    ax.annotate(r"shared $pp$" + "\n" + r"weak face",
                xy=(p_pp_target[0], p_pp_target[1]), xytext=(-2.02, 0.96),
                color="#B45309", fontsize=7.0, ha="left", va="center", linespacing=1.15,
                arrowprops=dict(arrowstyle="-", color="#D97706", lw=0.72, shrinkA=2, shrinkB=2),
                zorder=8.0)

    ax.text(0.0, -1.38, r"Weak doublet $\mathrm{SU}(2)_L$: 1 shared $pp$ face",
            color="#0F172A", fontsize=7.5, ha="center", va="center")
    ax.text(0.0, -1.66, r"$|c_2|^2 = 1.00,\;|c_3|^2 = 0.00$",
            color="#9A3412", fontsize=7.4, ha="center", va="center")

    # -------------------------------------------------------------------------
    # Panel (b): Mid-Transition 2 -> 3 Recoupling (Pachner Move)
    # -------------------------------------------------------------------------
    ax = ax_b
    ax.set_ylim(-1.84, 1.56)
    ax.set_xlim(-2.16, 2.16)
    off_b = np.array([-0.08, 0.18])
    sc_b = 0.88

    for tri in front_tris:
        pts = np.array([proj2(V3[k], off_b, sc_b)[0] for k in tri])
        ax.add_patch(Polygon(pts, closed=True, facecolor="#93C5FD", edgecolor="none", alpha=0.11, zorder=2.4))

    draw_bipyramid_cage(ax, off_b, sc_b, front_col="#2563EB", back_col="#93C5FD",
                        lw_f=1.08, lw_b=0.82, alpha_f=0.74, alpha_b=0.65, z_back=2.5, z_front=5.2)
    for vk in ("N", "S", "E1", "E2", "E3"):
        pv, _ = proj2(V3[vk], off_b, sc_b)
        ax.scatter([pv[0]], [pv[1]], s=16, color="#1D4ED8", edgecolor="#FFFFFF", lw=0.6, zorder=6.5)

    eq_pts_b = np.array([proj2(V3[k], off_b, sc_b)[0] for k in ("E1", "E2", "E3")])
    ax.add_patch(Polygon(eq_pts_b, closed=True, facecolor="#F59E0B", edgecolor="none", alpha=0.14, zorder=3.2))
    for k0, k1 in [("E1", "E2"), ("E2", "E3"), ("E3", "E1")]:
        p0, _ = proj2(V3[k0], off_b, sc_b); p1, _ = proj2(V3[k1], off_b, sc_b)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#D97706", ls=(0, (3.2, 2.6)), lw=1.08, alpha=0.70, zorder=3.8)

    pN_b, _ = proj2(V3["N"], off_b, sc_b)
    pS_b, _ = proj2(V3["S"], off_b, sc_b)
    p0_b, _ = proj2(np.zeros(3), off_b, sc_b)
    ax.plot([pN_b[0], pS_b[0]], [pN_b[1], pS_b[1]], color="#14B8A6", lw=5.0, alpha=0.18,
            solid_capstyle="round", zorder=5.4)
    ax.plot([pN_b[0], pS_b[0]], [pN_b[1], pS_b[1]], color="#0F766E", lw=2.15, alpha=0.96,
            solid_capstyle="round", zorder=5.6)
    ax.scatter([pN_b[0], pS_b[0]], [pN_b[1], pS_b[1]], s=26, color="#0F766E", edgecolor="#FFFFFF", lw=0.8, zorder=6.8)

    for ek in ("E1", "E2", "E3"):
        p_e, _ = proj2(0.52 * V3[ek], off_b, sc_b)
        arr_c = FancyArrowPatch(p0_b, p_e, arrowstyle="-|>,head_length=3.6,head_width=2.0",
                                color="#0D9488", lw=1.02, alpha=0.82, zorder=5.8)
        ax.add_patch(arr_c)

    ax.annotate(r"N-S spine" + "\n" + r"emerges",
                xy=(pN_b[0] + 0.03, pN_b[1] - 0.34), xytext=(0.98, 1.04),
                color="#0F766E", fontsize=7.1, ha="left", va="center", linespacing=1.15,
                arrowprops=dict(arrowstyle="-", color="#0F766E", lw=0.72, shrinkA=2, shrinkB=2),
                zorder=8.0)
    p_pp_b, _ = proj2(0.60 * V3["E1"] + 0.14 * V3["E2"], off_b, sc_b)
    ax.annotate(r"$pp$ face" + "\n" + r"dissolves",
                xy=(p_pp_b[0], p_pp_b[1]), xytext=(-2.02, 1.00),
                color="#B45309", fontsize=7.1, ha="left", va="center", linespacing=1.15,
                arrowprops=dict(arrowstyle="-", color="#D97706", lw=0.72, shrinkA=2, shrinkB=2),
                zorder=8.0)
    p_e3_b, _ = proj2(V3["E3"], off_b, sc_b)
    ax.annotate(r"6 persistent" + "\n" + r"outer faces",
                xy=(0.50 * (pS_b[0] + p_e3_b[0]), 0.50 * (pS_b[1] + p_e3_b[1])),
                xytext=(0.94, -0.82),
                color="#1D4ED8", fontsize=7.0, ha="left", va="center", linespacing=1.15,
                arrowprops=dict(arrowstyle="-", color="#2563EB", lw=0.72, shrinkA=2, shrinkB=2),
                zorder=8.0)

    ax.text(0.0, -1.38, r"6 boundary faces persist; $pp$ cleaves to N-S spine",
            color="#0F172A", fontsize=7.4, ha="center", va="center")
    ax.text(0.0, -1.66, r"Unitary handoff: $|c_2|^2 = |c_3|^2 = 0.50$",
            color="#9A3412", fontsize=7.4, ha="center", va="center")

    # -------------------------------------------------------------------------
    # Panel (c): Future Slice: 3 Color-Triplet Wedges (F1, F2, F3) around N-S Spine
    # -------------------------------------------------------------------------
    ax = ax_c
    ax.set_ylim(-2.42, 2.42)
    ax.set_xlim(-3.26, 8.64)
    off_c = np.array([-0.34, -0.04])
    sc_c = 1.38

    # 3 internal ff color triangles fanning unmistakably at 120 deg around the N-S spine
    # Depth order: back-left E1 (z<0), mid-right E3 (z~-0.2), front-left E2 (z>0)
    ff_tris = [
        ("E1", "#6366F1", "#4338CA", 0.24, 3.1),   # back-left indigo fin
        ("E3", "#10B981", "#047857", 0.26, 3.6),   # right emerald fin
        ("E2", "#0EA5E9", "#0369A1", 0.25, 4.4),   # front-left sky-blue fin
    ]
    for ek, f_fill, f_edge, f_al, f_z in ff_tris:
        pts_tri = np.array([proj2(V3[k], off_c, sc_c)[0] for k in ("N", "S", ek)])
        ax.add_patch(Polygon(pts_tri, closed=True, facecolor=f_fill, edgecolor="none",
                             alpha=f_al, zorder=f_z))
        for apex_idx, apex_k in [(0, "N"), (1, "S")]:
            if tuple(sorted((apex_k, ek))) in front_edge_set:
                ax.plot([pts_tri[apex_idx, 0], pts_tri[2, 0]],
                        [pts_tri[apex_idx, 1], pts_tri[2, 1]],
                        color=f_edge, lw=1.10, alpha=0.72, zorder=f_z + 0.1)

    draw_bipyramid_cage(ax, off_c, sc_c, front_col="#334155", back_col="#94A3B8",
                        lw_f=1.12, lw_b=0.85, alpha_f=0.84, alpha_b=0.58, z_back=2.5, z_front=5.5)

    pN_c, _ = proj2(V3["N"], off_c, sc_c)
    pS_c, _ = proj2(V3["S"], off_c, sc_c)
    ax.plot([pN_c[0], pS_c[0]], [pN_c[1], pS_c[1]], color="#10B981", lw=6.0, alpha=0.18,
            solid_capstyle="round", zorder=4.8)
    ax.plot([pN_c[0], pS_c[0]], [pN_c[1], pS_c[1]], color="#0F766E", lw=2.55, alpha=0.98,
            solid_capstyle="round", zorder=5.0)
    ax.scatter([pN_c[0], pS_c[0]], [pN_c[1], pS_c[1]], s=30, color="#0F766E", edgecolor="#FFFFFF", lw=0.85, zorder=6.2)
    ax.text(pN_c[0], pN_c[1] + 0.22, r"N-S color spine", color="#0F766E",
            fontsize=7.8, ha="center", va="bottom", zorder=8.0)

    # 3 future wedge dual nodes cleanly inside each 120-deg wedge (clear of edges & spine!)
    # F1: front-left wedge (between E1 & E2), F2: front-right wedge (between E2 & E3), F3: back-upper wedge (between E3 & E1)
    f_nodes3 = [
        0.74 * 0.5 * (V3["E1"] + V3["E2"]) + np.array([0.0, -0.04, 0.0]),
        0.76 * 0.5 * (V3["E2"] + V3["E3"]) + np.array([0.0, -0.10, 0.0]),
        0.84 * 0.5 * (V3["E3"] + V3["E1"]) + np.array([0.0, +0.16, 0.0]),
    ]
    f_nodes2 = [proj2(fn, off_c, sc_c)[0] for fn in f_nodes3]
    f_cols = ["#0F766E", "#0369A1", "#4338CA"]

    # 3 curved radial entanglement bridges connecting F1 <-> F2 <-> F3 around the spine
    for (i, j), ek in [((0, 1), "E2"), ((1, 2), "E3"), ((2, 0), "E1")]:
        bulge = 0.26 * V3[ek]
        z_br = 4.0 if ek == "E1" else (4.6 if ek == "E3" else 5.8)
        _draw_curved_bridge_3d(ax, f_nodes3[i], f_nodes3[j], proj2, off_c, sc_c,
                               bulge_3d=bulge, col_main="#D97706", col_soft="#FEF3C7",
                               lw=1.12, zord=z_br)

    for idx_f, (p2, col) in enumerate(zip(f_nodes2, f_cols)):
        zf = 6.4 if idx_f != 2 else 4.6
        ax.scatter([p2[0]], [p2[1]], s=92, color=col, alpha=0.20, edgecolors="none", zorder=zf)
        ax.scatter([p2[0]], [p2[1]], s=30, color="#FFFFFF", edgecolors=col, lw=1.65, zorder=zf + 0.2)

    badge_specs = [
        (r"$F_1\,(-\frac{1}{3})$", 0, (-2.38, -1.08), "#0F766E"),
        (r"$F_2\,(-\frac{1}{3})$", 1, ( 1.84, -1.24), "#0369A1"),
        (r"$F_3\,(-\frac{1}{3})$", 2, ( 1.84,  1.24), "#4338CA"),
    ]
    for lbl, bi, bpos, col in badge_specs:
        pf = f_nodes2[bi]
        ax.annotate(lbl, xy=(pf[0], pf[1]), xytext=bpos,
                    color=col, fontsize=7.9, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.24", fc="#FFFFFF", ec=col, lw=0.88),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.82, shrinkA=3, shrinkB=5),
                    zorder=8.2)

    p_fin = 0.56 * proj2(V3["E1"], off_c, sc_c)[0] + 0.44 * pN_c
    ax.annotate(r"3 internal $ff$" + "\n" + r"color triangles",
                xy=(p_fin[0] + 0.08, p_fin[1] - 0.02), xytext=(-3.08, 1.38),
                color="#047857", fontsize=7.1, ha="left", va="center", linespacing=1.18,
                arrowprops=dict(arrowstyle="-", color="#059669", lw=0.75, shrinkA=2, shrinkB=2),
                zorder=8.0)

    # Right side: clean airy 3-bullet summary + crisp formula box
    x_div = 2.86
    x0 = 3.24
    ax.plot([x_div, x_div], [-2.08, 2.08], color="#CBD5E1", lw=0.85, zorder=2)
    ax.text(x0, 1.78, r"Causal $2 \rightarrow 3$ Symmetry Breaking", color="#0F172A", fontsize=8.6, ha="left", va="center")

    bullets = [
        (1.06, "#4338CA", r"Past doublet $(P_1, P_2)$: $\mathrm{SU}(2)_L$, $Y = +\frac{1}{2}$"),
        (0.34, "#0F766E", r"Future triplet $(F_1, F_2, F_3)$: $\mathrm{SU}(3)_c$, $Y = -\frac{1}{3}$"),
        (-0.38, "#D97706", r"3 internal $ff$ triangles hinge on N-S color spine"),
    ]
    for yb, col, txt in bullets:
        ax.scatter([x0 + 0.12], [yb], s=24, color=col, edgecolors="none", zorder=6.0)
        ax.text(x0 + 0.40, yb, txt, color="#1E293B", fontsize=7.8, ha="left", va="center")

    ax.text(x0, -1.40,
            r"Traceless orientation $E_{\mathrm{tr}} = -\frac{12}{5}Y_{\mathrm{SM}}$:" + "\n"
            + r"$\mathrm{Tr}(Y) = 3(-\frac{1}{3}) + 2(+\frac{1}{2}) = 0 \;\Rightarrow\; G_{\mathrm{SM}}$",
            color="#1B365D", fontsize=7.8, ha="left", va="center", linespacing=1.48,
            bbox=dict(boxstyle="round,pad=0.38", fc="#F8FAFC", ec="#1B365D", lw=0.78), zorder=6.5)

    pdf_path = os.path.join(OUT_DIR, "fig0_2to3_flip_geometry.pdf")
    fig.savefig(pdf_path)
    plt.close(fig)
    print("Wrote", pdf_path)


def main():
    res_alg = load_json("simplex_algebra_and_anomalies.json", "simplex_algebra_and_anomalies.py")
    res_split = load_json("causal_split_and_higgs.json", "causal_split_and_higgs.py")
    res_rg = load_json("gauge_running_and_obstructions.json", "gauge_running_and_obstructions.py")
    res_hodge = load_json("hodge_star_and_lattice_proca.json", "hodge_star_and_lattice_proca.py")
    res_connes = load_json("connes_geometry_and_causal_weights.json", "connes_geometry_and_causal_weights.py")
    res_spec = load_json("spectral_higgs_and_generations.json", "spectral_higgs_and_generations.py")
    make_fig0_2to3_geometry()
    make_fig1(res_alg, res_split, res_hodge, res_connes, res_spec)
    make_fig2(res_rg, res_hodge, res_connes, res_spec)


if __name__ == "__main__":
    main()
