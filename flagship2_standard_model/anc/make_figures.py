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


def main():
    res_alg = load_json("simplex_algebra_and_anomalies.json", "simplex_algebra_and_anomalies.py")
    res_split = load_json("causal_split_and_higgs.json", "causal_split_and_higgs.py")
    res_rg = load_json("gauge_running_and_obstructions.json", "gauge_running_and_obstructions.py")
    res_hodge = load_json("hodge_star_and_lattice_proca.json", "hodge_star_and_lattice_proca.py")
    res_connes = load_json("connes_geometry_and_causal_weights.json", "connes_geometry_and_causal_weights.py")
    res_spec = load_json("spectral_higgs_and_generations.json", "spectral_higgs_and_generations.py")
    make_fig1(res_alg, res_split, res_hodge, res_connes, res_spec)
    make_fig2(res_rg, res_hodge, res_connes, res_spec)


if __name__ == "__main__":
    main()
