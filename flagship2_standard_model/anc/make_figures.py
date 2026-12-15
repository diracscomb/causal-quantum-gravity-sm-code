"""
Generate the two publication-grade 4-panel figures for:
  "The Standard Model from Causal Spacetime Geometry" (Dillon Berger)

Usage:
  python3 -W error anc/make_figures.py

Reads verified JSON outputs from the companion scripts in anc/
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
            r"SM+8:7:5: $\sin^2\theta_W=0.219,\;\alpha_s=0.100$" + "\n"
            + r"2HDM+8:7:5: $\sin^2\theta_W=0.220,\;\alpha_s=0.113$",
            transform=ax.transAxes, fontsize=6.2, ha="right", va="bottom",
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
               label=r"2-loop 2HDM target ($0.930,\,0.453$)")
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
# EXACT 3-STAGE CONTINUOUS 2 -> 3 CAUSAL FLIP GEOMETRIC FIGURE 1
# =============================================================================
def _su2_ops_p2(nc):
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
    sb = np.array([math.sqrt(math.comb(two_j, k)) for k in range(nc)], dtype=float)
    return jx, jy, jz, sb, j


def _evolve_sphere_p2(nc, seed, steps=110, dt=0.025, kappa_boost=1.0):
    jx, jy, jz, sb, j = _su2_ops_p2(nc)
    two_j = nc - 1
    rng = np.random.default_rng(91373 + int(round(seed * 7919)) + nc * 131)
    omega = 0.55 + 0.35 * rng.random()
    kappa = (0.85 + 0.48 * rng.random()) * kappa_boost
    eps = 0.32 + 0.28 * rng.random()
    H = omega * jz + (kappa / max(0.5, j)) * (jx @ jx) + eps * jy

    def _cs(th, ph):
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        ks = np.arange(nc)
        return sb * (c ** (two_j - ks)) * (s ** ks) * np.exp(1j * ks * ph)

    th1, ph1 = 0.55 + 1.45 * rng.random(), 2.0 * math.pi * rng.random()
    th2, ph2 = 0.85 + 1.40 * rng.random(), ph1 + 1.8 + 1.2 * rng.random()
    psi = _cs(th1, ph1) + 0.68 * np.exp(1.15j) * _cs(th2, ph2)
    psi = psi / np.linalg.norm(psi)
    evals, evecs = np.linalg.eigh(H)
    psi = evecs @ (np.exp(-1j * evals * (steps * dt)) * (evecs.conj().T @ psi))
    return psi / np.linalg.norm(psi), sb


def _eval_coh_p2(vx, vy, vz, psi, sb):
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


def _draw_q2sphere_p2(ax, c2d, rad, rgb_tuple, nc, seed, R, alpha=1.0, res=88, kappa_boost=1.0, zord=5):
    if alpha < 0.03:
        return
    psi, sb = _evolve_sphere_p2(nc, seed, kappa_boost=kappa_boost)
    r_c, g_c, b_c = rgb_tuple
    lt_r, lt_g, lt_b = min(1.0, 0.52 + 0.48 * r_c), min(1.0, 0.52 + 0.48 * g_c), min(1.0, 0.52 + 0.48 * b_c)
    dk_r, dk_g, dk_b = r_c * 0.56, g_c * 0.56, b_c * 0.56
    g_gold = matplotlib.colors.to_rgb("#D97706")

    lin = np.linspace(-1.0, 1.0, res)
    nx, ny = np.meshgrid(lin, lin[::-1])
    r2 = nx * nx + ny * ny
    inside = r2 < 1.0
    nz = np.sqrt(np.maximum(0.0, 1.0 - r2))
    RT = R.T
    fx = RT[0, 0] * nx + RT[0, 1] * ny + RT[0, 2] * nz
    fy = RT[1, 0] * nx + RT[1, 1] * ny + RT[1, 2] * nz
    fz = RT[2, 0] * nx + RT[2, 1] * ny + RT[2, 2] * nz
    bx = RT[0, 0] * nx + RT[0, 1] * ny - RT[0, 2] * nz
    by = RT[1, 0] * nx + RT[1, 1] * ny - RT[1, 2] * nz
    bz = RT[2, 0] * nx + RT[2, 1] * ny - RT[2, 2] * nz

    q_gain = 1.02 + 0.16 * (nc - 2)
    qF_raw, phF = _eval_coh_p2(fx, fy, fz, psi, sb)
    qB_raw, _ = _eval_coh_p2(bx, by, bz, psi, sb)
    qF = np.clip(qF_raw * q_gain, 0.0, 1.0)
    qB = np.clip(qB_raw * q_gain, 0.0, 1.0)

    rng = np.random.default_rng(20011 + int(round(seed * 997)))
    xi = rng.standard_normal(nx.shape)
    inv_sm = 1.0 / math.sqrt(26.0)
    qFm = np.where(qF > 0.008, np.clip(qF + np.sqrt(qF * np.maximum(0.03, 1.0 - 0.7 * qF)) * inv_sm * xi, 0.0, 1.0), 0.0)
    qBm = np.where(qB > 0.008, np.clip(qB + np.sqrt(qB * np.maximum(0.03, 1.0 - 0.7 * qB)) * inv_sm * (-xi), 0.0, 1.0), 0.0)

    pF = qFm ** 1.10
    pB = qBm ** 1.20
    edge_aa = np.clip((1.0 - r2) / 0.05, 0.0, 1.0)
    dens = np.clip(1.02 * pF + 0.34 * pB, 0.0, 1.0)
    lam = np.clip(0.68 + 0.32 * (-0.42 * nx + 0.48 * ny + 0.77 * nz), 0.45, 1.05)
    t_deep = np.clip(pF * 1.12, 0.0, 1.0)
    baseR = lt_r + (r_c - lt_r) * np.clip(dens * 1.35, 0.0, 1.0)
    baseG = lt_g + (g_c - lt_g) * np.clip(dens * 1.35, 0.0, 1.0)
    baseB = lt_b + (b_c - lt_b) * np.clip(dens * 1.35, 0.0, 1.0)
    outR = np.clip((baseR * (1.0 - 0.55 * t_deep) + dk_r * (0.55 * t_deep)) * lam, 0.0, 1.0)
    outG = np.clip((baseG * (1.0 - 0.55 * t_deep) + dk_g * (0.55 * t_deep)) * lam, 0.0, 1.0)
    outB = np.clip((baseB * (1.0 - 0.55 * t_deep) + dk_b * (0.55 * t_deep)) * lam, 0.0, 1.0)
    outA = np.where(inside & (dens > 0.012), np.clip(edge_aa * (dens ** 0.85) * 1.02 * alpha, 0.0, 0.96), 0.0)

    crest0 = np.maximum(0.0, np.cos(phF)) ** 22.0
    vis_w = np.clip((qF - 0.05) / 0.19, 0.0, 1.0)
    g_hit = crest0 * vis_w
    outR = np.clip(outR * (1.0 - g_hit) + g_gold[0] * g_hit, 0.0, 1.0)
    outG = np.clip(outG * (1.0 - g_hit) + g_gold[1] * g_hit, 0.0, 1.0)
    outB = np.clip(outB * (1.0 - g_hit) + g_gold[2] * g_hit, 0.0, 1.0)
    outA = np.where(inside, np.clip(outA + 0.60 * g_hit * edge_aa * alpha, 0.0, 1.0), 0.0)

    rgba = np.stack([outR, outG, outB, outA], axis=-1)
    cx, cy = c2d
    ax.imshow(rgba, extent=[cx - rad, cx + rad, cy - rad, cy + rad], interpolation="bicubic", zorder=zord)


def _draw_flux_p2(ax, pA, pB, alpha=1.0, zord=4):
    d = pB - pA
    dist = float(np.linalg.norm(d))
    if dist < 1e-4 or alpha < 0.04:
        return
    n = np.array([-d[1], d[0]]) / dist
    mid = 0.5 * (pA + pB)
    ts = np.linspace(0.0, 1.0, 56)
    ax.plot([pA[0], pB[0]], [pA[1], pB[1]], color="#0D9488", lw=4.0, alpha=0.16 * alpha, solid_capstyle="round", zorder=zord)
    ax.plot([pA[0], pB[0]], [pA[1], pB[1]], color="#D97706", lw=1.40, alpha=0.92 * alpha, solid_capstyle="round", zorder=zord + 0.1)
    for bow, col, lw, al in [(0.20 * dist, "#D97706", 0.95, 0.74), (0.33 * dist, "#0284C7", 0.72, 0.48)]:
        for sgn in (-1.0, 1.0):
            ctrl = mid + sgn * bow * n
            pts = ((1.0 - ts)[:, None] ** 2) * pA + (2.0 * (1.0 - ts) * ts)[:, None] * ctrl + (ts[:, None] ** 2) * pB
            ax.plot(pts[:, 0], pts[:, 1], color=col, lw=lw, alpha=al * alpha, zorder=zord + 0.05)


def make_fig0_2to3_geometry():
    # True 1:1 print width matching LaTeX \textwidth (6.38 in) so 8-9.3 pt text prints at exact size!
    fig = plt.figure(figsize=(6.40, 5.60), dpi=600)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08],
                          left=0.015, right=0.985, top=0.950, bottom=0.015,
                          wspace=0.06, hspace=0.15)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    panel_bg = "#FAFBFD"

    R_bi, H_bi = 1.12, 1.30
    BI = {
        "N": np.array([0.0, H_bi, 0.0]),
        "S": np.array([0.0, -H_bi, 0.0]),
        "E1": np.array([R_bi * math.cos(0.0), 0.0, R_bi * math.sin(0.0)]),
        "E2": np.array([R_bi * math.cos(2.0 * math.pi / 3.0), 0.0, R_bi * math.sin(2.0 * math.pi / 3.0)]),
        "E3": np.array([R_bi * math.cos(4.0 * math.pi / 3.0), 0.0, R_bi * math.sin(4.0 * math.pi / 3.0)]),
    }
    cy, sy = math.cos(0.56), math.sin(0.56)
    cp, sp = math.cos(0.34), math.sin(0.34)
    R = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
    cam_z = 7.4

    def proj(p):
        r = R @ p
        s = cam_z / max(0.6, cam_z - r[2])
        return np.array([r[0] * s, r[1] * s]), float(r[2]), float(s)

    def build_tet(verts, off):
        pts = [v + off for v in verts]
        cent = sum(pts) / 4.0
        fidxs = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
        faces = []
        for i, j, k in fidxs:
            a, b, c = pts[i], pts[j], pts[k]
            fc = (a + b + c) / 3.0
            cr = np.cross(b - a, c - a)
            area = 0.5 * float(np.linalg.norm(cr))
            n = cr / max(1e-12, float(np.linalg.norm(cr)))
            if float(np.dot(n, fc - cent)) < 0:
                n = -n
            faces.append((fc, n, area))
        edges = [(pts[i], pts[j]) for i, j in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]]
        return cent, faces, edges

    bf_specs = [
        ([BI["N"], BI["E1"], BI["E2"]], 0, 0),
        ([BI["N"], BI["E2"], BI["E3"]], 0, 1),
        ([BI["N"], BI["E3"], BI["E1"]], 0, 2),
        ([BI["S"], BI["E1"], BI["E2"]], 1, 0),
        ([BI["S"], BI["E2"], BI["E3"]], 1, 1),
        ([BI["S"], BI["E3"], BI["E1"]], 1, 2),
    ]
    bf_data = []
    for idx, (vs, pi, fi) in enumerate(bf_specs):
        fc = sum(vs) / 3.0
        cr = np.cross(vs[1] - vs[0], vs[2] - vs[0])
        area = 0.5 * float(np.linalg.norm(cr))
        n = cr / float(np.linalg.norm(cr))
        if float(np.dot(n, fc)) < 0:
            n = -n
        bf_data.append((idx, fc, n, area, pi, fi))

    past_cols = [matplotlib.colors.to_rgb("#7C3AED"), matplotlib.colors.to_rgb("#2563EB")]
    fut_cols = [matplotlib.colors.to_rgb("#0D9488"), matplotlib.colors.to_rgb("#0284C7"), matplotlib.colors.to_rgb("#4F46E5")]
    gold_rgb = matplotlib.colors.to_rgb("#D97706")

    def sstep(e0, e1, x):
        u = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
        return u * u * (3.0 - 2.0 * u)

    # Top row boxes: ratio ~ 1.27; Bottom row wide panoramic box: ratio ~ 2.40
    panel_specs = [
        (0.00, r"(a) Past Slice: 2 Pyramids ($Y = +\frac{1}{2}$)",
         (-3.36, 3.36), (-2.86, 2.42), 0.0, 0.04,
         r"Weak doublet $\mathrm{SU}(2)_L$: 1 vertical bond",
         r"$|c_2|^2 = 1.00,\;|c_3|^2 = 0.00$"),
        (0.50, r"(b) Mid-Transition $2 \rightarrow 3$ Recoupling",
         (-2.36, 2.36), (-2.04, 1.66), 0.0, 0.12,
         r"6 boundary $S^2_j$ persist; center cleaves 3-ways",
         r"Unitary handoff: $|c_2|^2 = |c_3|^2 = 0.50$"),
        (1.00, r"(c) Future Slice: 3 Color-Triplet Wedges ($Y = -\frac{1}{3}$) & Symmetry Breaking",
         (-3.15, 8.20), (-2.42, 2.30), -0.10, 0.08,
         None, None),
    ]

    for ax, (t, ttl, xlims, ylims, xoff, yoff, cap1, cap2) in zip(axes, panel_specs):
        ax.set_facecolor(panel_bg)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(*xlims); ax.set_ylim(*ylims)
        ax.set_xticks([]); ax.set_yticks([])
        for sp_ax in ax.spines.values():
            sp_ax.set_edgecolor("#CBD5E1")
            sp_ax.set_linewidth(0.85)
        ax.set_title(ttl, fontsize=9.1, pad=5, color="#0F172A")

        off2 = np.array([xoff, yoff])
        split = 0.78
        u_rec = sstep(0.24, 0.76, t)
        c2_sq = math.cos(0.5 * math.pi * u_rec) ** 2
        c3_sq = math.sin(0.5 * math.pi * u_rec) ** 2
        past_pull = 1.0 - sstep(0.05, 0.54, t)
        fut_push = sstep(0.46, 0.95, t)
        bud_out = sstep(0.32, 0.68, t)
        col_blend = sstep(0.30, 0.70, t)
        past_sep = split * 1.08 * past_pull
        fut_sep = split * 1.28 * fut_push

        top_c, top_f, top_e = build_tet([BI["N"], BI["E1"], BI["E2"], BI["E3"]], np.array([0.0, past_sep, 0.0]))
        bot_c, bot_f, bot_e = build_tet([BI["S"], BI["E1"], BI["E2"], BI["E3"]], np.array([0.0, -past_sep, 0.0]))
        f_dirs = [
            (BI["E1"] + BI["E2"]) / np.linalg.norm(BI["E1"] + BI["E2"]),
            (BI["E2"] + BI["E3"]) / np.linalg.norm(BI["E2"] + BI["E3"]),
            (BI["E3"] + BI["E1"]) / np.linalg.norm(BI["E3"] + BI["E1"]),
        ]
        f_verts = [
            [BI["N"], BI["S"], BI["E1"], BI["E2"]],
            [BI["N"], BI["S"], BI["E2"], BI["E3"]],
            [BI["N"], BI["S"], BI["E3"], BI["E1"]],
        ]
        f_tets = [build_tet(vs, np.array([d[0], 0.0, d[2]]) * fut_sep) for vs, d in zip(f_verts, f_dirs)]

        p_cs = 1.0 - sstep(0.14, 0.64, t)
        f_cs = sstep(0.36, 0.86, t)
        p_cores = [top_c * p_cs, bot_c * p_cs]
        f_cores = [fc * f_cs for fc, _, _ in f_tets]

        items = []
        if c2_sq > 0.7:
            for ea, eb in top_e + bot_e:
                pa, za, _ = proj(ea); pb, zb, _ = proj(eb)
                items.append(("edge", 0.5 * (za + zb) - 0.5, pa + off2, pb + off2, "#6D28D9", 0.34))
        if c3_sq > 0.7:
            for _, _, fedges in f_tets:
                for ea, eb in fedges:
                    pa, za, _ = proj(ea); pb, zb, _ = proj(eb)
                    items.append(("edge", 0.5 * (za + zb) - 0.5, pa + off2, pb + off2, "#0F766E", 0.32))
            pN, zN, _ = proj(BI["N"]); pS, zS, _ = proj(BI["S"])
            items.append(("spine", 0.5 * (zN + zS) - 0.1, pN + off2, pS + off2))

        inter_amp = 4.0 * c2_sq * c3_sq
        for idx, fc, n, area, pi, fi in bf_data:
            p_off = np.array([0.0, past_sep, 0.0]) if pi == 0 else np.array([0.0, -past_sep, 0.0])
            f_off = np.array([f_dirs[fi][0], 0.0, f_dirs[fi][2]]) * fut_sep
            fpos = fc + p_off + f_off
            tip = fpos + 0.45 * n
            pt, zt, sc = proj(tip)
            rad = 0.155 * math.sqrt(area / 1.15) * sc
            rgb = tuple(past_cols[pi][c] * (1.0 - col_blend) + fut_cols[fi][c] * col_blend for c in range(3))
            bone_orig = p_cores[pi] * (1.0 - u_rec) + f_cores[fi] * u_rec
            po, _, _ = proj(bone_orig)
            items.append(("sphere", zt + 0.02, po + off2, pt + off2, rad, rgb, 1.0, idx * 1.91 + 1.0, 1.0 + 1.4 * inter_amp))

        if c2_sq > 0.02:
            pv = math.sqrt(c2_sq)
            for pc, pcol in zip(p_cores, ["#7C3AED", "#2563EB"]):
                po, zo, _ = proj(pc)
                items.append(("node", zo, po + off2, pcol, pv))
            top_eq = [f for f in top_f if abs(f[1][1]) > 0.95][0]
            bot_eq = [f for f in bot_f if abs(f[1][1]) > 0.95][0]
            slen = 0.22 * past_pull
            pA3 = top_eq[0] + slen * top_eq[1]
            pB3 = bot_eq[0] + slen * bot_eq[1]
            pA, zA, sA = proj(pA3); pB, zB, sB = proj(pB3)
            poA, _, _ = proj(p_cores[0]); poB, _, _ = proj(p_cores[1])
            r_eq = 0.155 * math.sqrt(top_eq[2] / 1.15) * (0.48 + 0.52 * pv)
            items.append(("sphere", zA + 0.02, poA + off2, pA + off2, r_eq * sA, gold_rgb, pv, 11.3, 1.0))
            items.append(("sphere", zB + 0.02, poB + off2, pB + off2, r_eq * sB, gold_rgb, pv, 13.7, 1.0))
            if float(np.linalg.norm(pA3 - pB3)) > 0.06:
                items.append(("bond", 0.5 * (zA + zB) - 0.01, pA + off2, pB + off2, pv))

        if c3_sq > 0.02:
            fv = math.sqrt(c3_sq)
            int_i = 0
            for bi, (fc_c, ffaces, _) in enumerate(f_tets):
                po, zo, _ = proj(f_cores[bi])
                items.append(("node", zo, po + off2, ["#0D9488", "#0284C7", "#4F46E5"][bi], fv))
                for fcen, fn, farea in ffaces:
                    if abs(fn[1]) >= 0.15:
                        continue
                    bud_b = fcen * bud_out
                    tip3 = bud_b + (0.19 * fut_push) * fn
                    pt, zt, sc = proj(tip3)
                    r_in = 0.148 * math.sqrt(farea / 1.15) * (0.48 + 0.52 * fv) * sc
                    items.append(("sphere", zt + 0.02, po + off2, pt + off2, r_in, gold_rgb, fv, 20.0 + int_i * 1.73, 1.0))
                    int_i += 1
            for ia, ib in [(0, 1), (1, 2), (2, 0)]:
                def _find_kiss(c_a, f_a, c_b):
                    d_ab = (c_b - c_a) / max(1e-9, float(np.linalg.norm(c_b - c_a)))
                    cands = [ff for ff in f_a if abs(ff[1][1]) < 0.15]
                    return max(cands, key=lambda ff: float(np.dot(ff[1], d_ab)))
                fA = _find_kiss(f_tets[ia][0], f_tets[ia][1], f_tets[ib][0])
                fB = _find_kiss(f_tets[ib][0], f_tets[ib][1], f_tets[ia][0])
                pA3 = fA[0] * bud_out + (0.19 * fut_push) * fA[1]
                pB3 = fB[0] * bud_out + (0.19 * fut_push) * fB[1]
                if float(np.linalg.norm(pA3 - pB3)) > 0.06:
                    pA, zA, _ = proj(pA3); pB, zB, _ = proj(pB3)
                    items.append(("bond", 0.5 * (zA + zB) - 0.01, pA + off2, pB + off2, fv))

        items.sort(key=lambda x: x[1])
        for it in items:
            kind = it[0]
            if kind == "edge":
                _, _, pa, pb, col, al = it
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=col, ls="--", lw=0.80, alpha=al, zorder=2.2)
            elif kind == "spine":
                _, _, pa, pb = it
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="#0D9488", lw=4.0, alpha=0.18, solid_capstyle="round", zorder=3.0)
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="#0D9488", lw=1.55, alpha=0.90, solid_capstyle="round", zorder=3.1)
            elif kind == "node":
                _, _, po, col, al = it
                ax.scatter([po[0]], [po[1]], s=60, color=col, alpha=0.22 * al, edgecolors="none", zorder=4.2)
                ax.scatter([po[0]], [po[1]], s=18, color="#FFFFFF", edgecolors=col, lw=1.0, alpha=al, zorder=4.4)
            elif kind == "bond":
                _, _, pa, pb, al = it
                _draw_flux_p2(ax, pa, pb, alpha=al, zord=4.0)
            else:
                _, _, po, pt, rad, rgb, al, sd, kb = it
                ax.plot([po[0], pt[0]], [po[1], pt[1]], color=rgb, lw=1.25, alpha=0.88 * al, zorder=4.1)
                _draw_q2sphere_p2(ax, pt, rad, rgb, nc=4, seed=sd, R=R, alpha=al, res=210, kappa_boost=kb, zord=5)

        if c2_sq > 0.9:
            for lbl, pos3, col, dx, dy in [
                (r"$P_1\,(+\frac{1}{2})$", top_c + np.array([0, 0.50, 0]), "#6D28D9", 1.68, -0.05),
                (r"$P_2\,(+\frac{1}{2})$", bot_c + np.array([0, -0.50, 0]), "#1D4ED8", 1.68, 0.05),
            ]:
                pp, _, _ = proj(pos3)
                ax.text(pp[0] + dx, pp[1] + dy + yoff, lbl, color=col, fontsize=8.0, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.24", fc="#FFFFFF", ec=col, lw=0.90), zorder=8)

        if c3_sq > 0.9:
            for lbl, bi, col, dx, dy in [
                (r"$F_1\,(-\frac{1}{3})$", 0, "#0F766E",  0.00, -0.88),
                (r"$F_2\,(-\frac{1}{3})$", 1, "#0369A1", -0.36, +0.80),
                (r"$F_3\,(-\frac{1}{3})$", 2, "#4338CA", +0.36, +0.80),
            ]:
                pp, _, _ = proj(f_tets[bi][0] + np.array([f_dirs[bi][0], 0.0, f_dirs[bi][2]]) * 0.72)
                ax.text(pp[0] + dx + xoff, pp[1] + dy + yoff, lbl, color=col, fontsize=8.0, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.24", fc="#FFFFFF", ec=col, lw=0.90), zorder=8)

            # Clean right-side causal symmetry-breaking summary card in the wide bottom panel
            x0 = 3.25
            ax.plot([2.85, 2.85], [-2.00, 1.98], color="#E2E8F0", lw=0.9, zorder=2)
            ax.text(x0, 1.66, r"Causal $2 \rightarrow 3$ Symmetry Breaking", color="#0F172A", fontsize=8.8, ha="left", va="center")
            ax.text(x0, 0.96, r"$\bullet$  Past doublet $(P_1, P_2)$: $\mathrm{SU}(2)_L$, $Y = +\frac{1}{2}$",
                    color="#5B21B6", fontsize=7.9, ha="left", va="center")
            ax.text(x0, 0.28, r"$\bullet$  Future triplet $(F_1, F_2, F_3)$: $\mathrm{SU}(3)_c$, $Y = -\frac{1}{3}$",
                    color="#0F766E", fontsize=7.9, ha="left", va="center")
            ax.text(x0, -0.40, r"$\bullet$  3 radial entanglement bridges around N-S spine",
                    color="#1E293B", fontsize=7.9, ha="left", va="center")
            ax.text(x0, -1.36,
                    r"Traceless orientation matrix $E_{\mathrm{tr}} = -\frac{12}{5}Y_{\mathrm{SM}}$:" + "\n"
                    + r"$\mathrm{Tr}(Y) = 3(-\frac{1}{3}) + 2(+\frac{1}{2}) = 0 \;\Rightarrow\; G_{\mathrm{SM}}$",
                    color="#9A3412", fontsize=8.0, ha="left", va="center", linespacing=1.45,
                    bbox=dict(boxstyle="round,pad=0.38", fc="#FFFBEB", ec="#F59E0B", lw=0.85), zorder=6)

        if cap1 is not None:
            y1 = ylims[0] + 0.13 * (ylims[1] - ylims[0])
            y2 = ylims[0] + 0.05 * (ylims[1] - ylims[0])
            ax.text(0.0, y1, cap1, color="#0F172A", fontsize=7.6, ha="center", va="center")
            ax.text(0.0, y2, cap2, color="#9A3412", fontsize=7.4, ha="center", va="center")

    pdf_path = os.path.join(OUT_DIR, "fig0_2to3_flip_geometry.pdf")
    png_path = os.path.join(OUT_DIR, "fig0_2to3_flip_geometry.png")
    fig.savefig(pdf_path, dpi=600)
    fig.savefig(png_path, dpi=600)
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
