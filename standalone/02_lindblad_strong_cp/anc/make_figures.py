#!/usr/bin/env python3
"""
make_figures.py
================================================================================
Generates the three publication-grade white-background vector PDF figures for:
  "Strong CP Protection with Order-One CKM Violation from Positive-Definite
   SU(2) Lindblad Yukawa Operators" (Dillon Berger)

Reads directly from anc/lindblad_strong_cp_results.json (zero hardcoded mock
data, zero external repository paths).
"""

import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

ANC_DIR = Path(__file__).resolve().parent
PROJ_DIR = ANC_DIR.parent
FIG_DIR = PROJ_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DATA = json.loads((ANC_DIR / "lindblad_strong_cp_results.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8.6,
    "axes.titlesize": 9.0,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42,
})

# Cohesive colorblind-friendly academic palette
C_NAVY = "#1B365D"
C_TEAL = "#008080"
C_BLUE = "#2B6CB0"
C_PURPLE = "#6B46C1"
C_AMBER = "#C05621"
C_CRIMSON = "#B91C1C"
C_SLATE = "#4A5568"


def _draw_s2_schematic(ax, b_main):
    """Panel (a): Crisp vector 2-sphere (S^2) geometric schematic at primary 9p angles."""
    params = b_main["params"]
    th1 = params["theta_1_rad"]
    th2 = params["theta_2_rad"]
    ph2 = params["phi_2_rad"]
    delta_val = b_main["ckm_MZ"]["delta_rad"]

    n_u = np.array([0.0, 0.0, 1.0])
    n_1 = np.array([math.sin(th1), 0.0, math.cos(th1)])
    n_2 = np.array([
        math.sin(th2) * math.cos(ph2),
        math.sin(th2) * math.sin(ph2),
        math.cos(th2),
    ])

    az = math.radians(-30.0)
    el = math.radians(21.0)
    v_cam = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    e_x = np.array([-math.sin(az), math.cos(az), 0.0])
    e_y = np.cross(v_cam, e_x)

    def proj(pts):
        pts = np.atleast_2d(pts)
        return pts @ e_x, pts @ e_y, pts @ v_cam

    def draw_curve_3d(pts, color, lw=0.85, ls_front="-", ls_back="--",
                      alpha_front=0.85, alpha_back=0.35, zf=2, zb=1):
        X, Y, Z = proj(pts)
        front = Z >= 0.0
        for mask, ls, al, zo in [(front, ls_front, alpha_front, zf),
                                 (~front, ls_back, alpha_back, zb)]:
            if ls is None:
                continue
            Xm = np.where(mask, X, np.nan)
            Ym = np.where(mask, Y, np.nan)
            ax.plot(Xm, Ym, color=color, lw=lw, ls=ls, alpha=al, zorder=zo,
                    solid_capstyle="round")

    def draw_heat_spot(axis_vec, radii_deg, color, z_base=3):
        axis_vec = axis_vec / np.linalg.norm(axis_vec)
        ref = np.array([1.0, 0.0, 0.0]) if abs(axis_vec[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
        u1 = np.cross(axis_vec, ref)
        u1 /= np.linalg.norm(u1)
        u2 = np.cross(axis_vec, u1)
        psi = np.linspace(0.0, 2.0 * math.pi, 160)
        alphas = np.linspace(0.07, 0.28, len(radii_deg))
        for k, (r_deg, al) in enumerate(zip(radii_deg[::-1], alphas)):
            r = math.radians(r_deg)
            pts = (math.cos(r) * axis_vec[None, :]
                   + math.sin(r) * (np.cos(psi)[:, None] * u1[None, :]
                                    + np.sin(psi)[:, None] * u2[None, :]))
            X, Y, Z = proj(pts)
            vis = Z >= -0.02
            if np.sum(vis) < 10:
                continue
            poly_xy = np.column_stack([X[vis], Y[vis]])
            ax.add_patch(Polygon(poly_xy, closed=True, facecolor=color, edgecolor="none",
                                 alpha=al, zorder=z_base + 0.05 * k))
        r_out = math.radians(radii_deg[-1])
        pts_out = (math.cos(r_out) * axis_vec[None, :]
                   + math.sin(r_out) * (np.cos(psi)[:, None] * u1[None, :]
                                        + np.sin(psi)[:, None] * u2[None, :]))
        draw_curve_3d(pts_out, color=color, lw=0.75, ls_front="--", ls_back=None,
                      alpha_front=0.72, zf=z_base + 0.5)

    def geodesic_pts(a, b, n=80):
        a = a / np.linalg.norm(a)
        b = b / np.linalg.norm(b)
        ang = math.acos(max(-1.0, min(1.0, float(np.dot(a, b)))))
        if ang < 1e-6:
            return np.vstack([a, b])
        s = np.linspace(0.0, 1.0, n)[:, None]
        return (np.sin((1.0 - s) * ang) * a[None, :] + np.sin(s * ang) * b[None, :]) / math.sin(ang)

    # 1. Clean vector sphere body and rim
    ax.add_patch(Circle((0.0, 0.0), 1.0, facecolor="#F8FAFC", edgecolor="none", zorder=0))
    for rad, col, al in [(0.96, "#EDF2F7", 0.35), (0.82, "#F8FAFC", 0.55), (0.58, "#FFFFFF", 0.65)]:
        ax.add_patch(Circle((-0.10, 0.12), rad * 0.85, facecolor=col, edgecolor="none",
                            alpha=al, zorder=0.2,
                            clip_path=Circle((0.0, 0.0), 1.0, transform=ax.transData)))
    ax.add_patch(Circle((0.0, 0.0), 1.0, facecolor="none", edgecolor="#334155", lw=1.1, zorder=5))

    # 2. Equator, meridians, and reference axes
    phi_grid = np.linspace(0.0, 2.0 * math.pi, 360)
    equator = np.column_stack([np.cos(phi_grid), np.sin(phi_grid), np.zeros_like(phi_grid)])
    draw_curve_3d(equator, color="#64748B", lw=0.9, ls_front="-", ls_back="--",
                  alpha_front=0.80, alpha_back=0.35, zf=2, zb=1)

    th_grid = np.linspace(0.0, math.pi, 180)
    for ph0 in (0.0, math.pi, -0.5 * math.pi, 0.5 * math.pi):
        mer = np.column_stack([np.sin(th_grid) * math.cos(ph0),
                               np.sin(th_grid) * math.sin(ph0),
                               np.cos(th_grid)])
        draw_curve_3d(mer, color="#94A3B8", lw=0.65, ls_front="-", ls_back=":",
                      alpha_front=0.45, alpha_back=0.25, zf=1.5, zb=1)

    for vec, lbl, off in [
        (np.array([1.0, 0.0, 0.0]), r"$+x$", (0.13, -0.06)),
        (np.array([0.0, -1.0, 0.0]), r"$-y$", (-0.23, -0.10)),
    ]:
        X, Y, _ = proj(np.vstack([np.zeros(3), vec]))
        ax.plot(X, Y, color="#94A3B8", lw=0.65, ls=":", alpha=0.75, zorder=1.6)
        ax.text(X[1] + off[0], Y[1] + off[1], lbl, fontsize=7.0, color="#64748B",
                ha="center", va="center", zorder=7)
    ax.scatter([0.0], [0.0], s=10, color="#64748B", zorder=4)

    # 3. Translucent vector heat-kernel spots
    draw_heat_spot(n_1, [5.5, 9.5, 13.5, 17.5, 21.0], C_PURPLE, z_base=2.8)
    draw_heat_spot(n_u, [3.2, 5.4, 7.6, 9.8, 11.5], C_BLUE, z_base=3.4)
    draw_heat_spot(n_2, [5.5, 9.5, 13.5, 17.5, 21.0], C_TEAL, z_base=3.0)

    # 4. Non-coplanar geodesic arcs & azimuthal angle phi_2
    arc_u2 = geodesic_pts(n_u, n_2)
    arc_12 = geodesic_pts(n_1, n_2)
    draw_curve_3d(arc_u2, color=C_AMBER, lw=1.15, ls_front="-", ls_back=None, alpha_front=0.88, zf=5.2)
    draw_curve_3d(arc_12, color=C_PURPLE, lw=0.85, ls_front=":", ls_back=None, alpha_front=0.75, zf=5.1)

    th_drop = np.linspace(th2, 0.5 * math.pi, 60)
    drop_pts = np.column_stack([np.sin(th_drop) * math.cos(ph2),
                                np.sin(th_drop) * math.sin(ph2),
                                np.cos(th_drop)])
    draw_curve_3d(drop_pts, color=C_TEAL, lw=0.85, ls_front="--", ls_back=None, alpha_front=0.75, zf=4.8)

    ph_arc = np.linspace(ph2, 0.0, 90)
    eq_arc = np.column_stack([np.cos(ph_arc), np.sin(ph_arc), np.zeros_like(ph_arc)])
    draw_curve_3d(eq_arc, color=C_AMBER, lw=1.6, ls_front="-", ls_back=None, alpha_front=0.92, zf=5.5)

    mid_u2 = geodesic_pts(n_u, n_2, 3)[1]
    X_m2, Y_m2, _ = proj(mid_u2)
    ax.text(X_m2[0] - 0.24, Y_m2[0] + 0.14, rf"$\theta_2={math.degrees(th2):.1f}^\circ$",
            fontsize=6.9, color=C_AMBER, ha="right", va="center", zorder=8)

    mid_ph = np.array([math.cos(0.5 * ph2), math.sin(0.5 * ph2), 0.0])
    X_mp, Y_mp, _ = proj(mid_ph)
    ax.text(X_mp[0] + 0.02, Y_mp[0] - 0.16, rf"$\phi_2={math.degrees(ph2):.1f}^\circ$",
            fontsize=6.9, color=C_AMBER, ha="center", va="top", zorder=8)

    # 5. Three axis arrows from origin to sphere surface
    for vec, col, lw_a, ms_dot in [
        (n_u, C_BLUE, 1.45, 22),
        (n_1, C_PURPLE, 1.25, 18),
        (n_2, C_TEAL, 1.45, 24),
    ]:
        X, Y, _ = proj(np.vstack([np.zeros(3), vec]))
        ax.annotate(
            "", xy=(X[1], Y[1]), xytext=(0.0, 0.0),
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22",
                            color=col, lw=lw_a, shrinkA=0, shrinkB=2.0),
            zorder=6,
        )
        ax.scatter([X[1]], [Y[1]], s=ms_dot, color=col, edgecolor="white", lw=0.6, zorder=7)

    Xu, Yu, _ = proj(n_u)
    X2, Y2, _ = proj(n_2)
    ax.text(Xu[0] - 0.15, Yu[0] + 0.13, r"$\hat{n}_u=\hat{z}$", fontsize=7.6,
            color=C_BLUE, ha="right", va="bottom", zorder=8)
    ax.annotate(
        r"$\hat{n}_2$" "\n" r"$(Y_d,\, w_d)$",
        xy=(X2[0] - 0.03, Y2[0] + 0.02), xytext=(-1.12, 0.25),
        fontsize=7.2, color=C_TEAL, ha="right", va="center",
        linespacing=1.15,
        arrowprops=dict(arrowstyle="-", color=C_TEAL, lw=0.75, alpha=0.85, shrinkA=2, shrinkB=3),
        zorder=8,
    )
    ax.text(0.0, -1.07, r"Unit sphere $S^2$ (9p benchmark angles)", fontsize=6.7, color="#475569",
            ha="center", va="top", zorder=8)

    # 6. North-Pole Zoom Inset
    cx, cy, r_in = 1.94, 0.45, 0.52
    r_max_deg = 7.5

    ax.add_patch(Circle((Xu[0] + 0.02, Yu[0] - 0.01), 0.13, facecolor="none",
                        edgecolor="#475569", lw=0.8, ls=":", zorder=7.5))
    ax.plot([Xu[0] + 0.11, cx - r_in * 0.68], [Yu[0] + 0.09, cy + r_in * 0.72],
            color="#64748B", lw=0.7, ls=":", zorder=4)
    ax.plot([Xu[0] + 0.13, cx - r_in * 0.80], [Yu[0] - 0.08, cy - r_in * 0.58],
            color="#64748B", lw=0.7, ls=":", zorder=4)

    inset_clip = Circle((cx, cy), r_in, transform=ax.transData)
    ax.add_patch(Circle((cx, cy), r_in, facecolor="#FFFFFF", edgecolor="#334155", lw=0.95, zorder=5))

    r_4deg = (4.0 / r_max_deg) * r_in
    ax.add_patch(Circle((cx, cy), r_4deg, facecolor="none", edgecolor="#CBD5E0",
                        lw=0.6, ls=":", zorder=5.2))
    ax.plot([cx - r_in * 0.90, cx + r_in * 0.90], [cy, cy], color="#CBD5E0", lw=0.65, ls="--", zorder=5.2)

    dx1 = (math.degrees(th1) / r_max_deg) * r_in
    for k, (r_deg, al) in enumerate(zip([3.2, 2.4, 1.6, 0.9], [0.09, 0.14, 0.21, 0.30])):
        c = Circle((cx + dx1, cy), (r_deg / r_max_deg) * r_in, facecolor=C_PURPLE,
                   edgecolor="none", alpha=al, zorder=5.4 + 0.02 * k)
        c.set_clip_path(inset_clip)
        ax.add_patch(c)
    for k, (r_deg, al) in enumerate(zip([1.8, 1.3, 0.85, 0.45], [0.10, 0.16, 0.24, 0.34])):
        c = Circle((cx, cy), (r_deg / r_max_deg) * r_in, facecolor=C_BLUE,
                   edgecolor="none", alpha=al, zorder=5.6 + 0.02 * k)
        c.set_clip_path(inset_clip)
        ax.add_patch(c)

    r_ray = r_in * 0.80
    ax.annotate(
        "", xy=(cx + r_ray * math.cos(ph2), cy + r_ray * math.sin(ph2)), xytext=(cx, cy),
        arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.19",
                        color=C_TEAL, lw=1.15, ls="--", shrinkA=2.0, shrinkB=1.0),
        zorder=6.2,
    )
    ang_in = np.linspace(ph2, 0.0, 50)
    r_arc_in = dx1 * 0.56
    ax.plot(cx + r_arc_in * np.cos(ang_in), cy + r_arc_in * np.sin(ang_in),
            color=C_AMBER, lw=1.2, zorder=6.3)

    ax.plot([cx, cx + dx1], [cy, cy], color=C_PURPLE, lw=1.25, zorder=6.4)
    ax.scatter([cx], [cy], s=22, color=C_BLUE, edgecolor="white", lw=0.6, zorder=7)
    ax.scatter([cx + dx1], [cy], s=22, color=C_PURPLE, edgecolor="white", lw=0.6, zorder=7)

    ax.text(cx, cy + r_in + 0.07, r"North-pole zoom ($\theta \leq 7.5^\circ$)",
            fontsize=6.9, color="#334155", ha="center", va="bottom", zorder=8)
    ax.text(cx - 0.11, cy + 0.08, r"$\hat{n}_u$", fontsize=7.1, color=C_BLUE,
            ha="right", va="bottom", zorder=8)
    ax.text(cx + dx1 + 0.07, cy + 0.09, r"$\hat{n}_1$", fontsize=7.1, color=C_PURPLE,
            ha="left", va="bottom", zorder=8)
    ax.text(cx + dx1 * 0.50, cy + 0.25, rf"$\theta_1={math.degrees(th1):.1f}^\circ$",
            fontsize=6.5, color=C_PURPLE, ha="center", va="bottom", zorder=8)
    ax.text(cx + 0.16, cy - 0.14, r"$\phi_2$", fontsize=6.5, color=C_AMBER,
            ha="left", va="top", zorder=8)
    ax.text(cx - 0.03, cy - r_ray * 0.80,
            r"to $\hat{n}_2$", fontsize=6.4, color=C_TEAL, ha="right", va="center", zorder=8)

    # 7. Physics Mechanism Callout Card (lower right)
    card = FancyBboxPatch(
        (1.12, -1.08), 1.66, 0.86,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#FFFFFF", edgecolor="#CBD5E0", lw=0.95, zorder=6,
    )
    ax.add_patch(card)
    ax.plot([1.16, 1.16], [-0.57, -0.26], color=C_BLUE, lw=2.5, solid_capstyle="round", zorder=7)
    ax.plot([1.16, 1.16], [-1.01, -0.68], color=C_AMBER, lw=2.5, solid_capstyle="round", zorder=7)

    ax.text(1.23, -0.27, r"GKSL flow $e^{x(-\Pi_1-\alpha\Pi_2)}$:",
            fontsize=6.8, color=C_NAVY, ha="left", va="top", zorder=8)
    ax.text(1.23, -0.44, r"$Y_u, Y_d > 0 \Rightarrow \arg\det(Y_u Y_d) = 0$",
            fontsize=6.7, color=C_BLUE, ha="left", va="top", zorder=8)

    ax.text(1.23, -0.69, r"Non-coplanar $\{\hat{z},\hat{n}_1,\hat{n}_2\}$:",
            fontsize=6.8, color=C_NAVY, ha="left", va="top", zorder=8)
    ax.text(1.23, -0.86, rf"$\|[Y_u, Y_d]\| > 0 \Rightarrow \delta_{{\mathrm{{CKM}}}} \approx {delta_val:.2f}\,\mathrm{{rad}}$",
            fontsize=6.7, color=C_AMBER, ha="left", va="top", zorder=8)

    ax.set_xlim(-1.60, 2.86)
    ax.set_ylim(-1.22, 1.24)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title(r"(a) Flavor geometry on $S^2$ & GKSL diffusion", pad=6)


def make_fig1():
    """Fig. 1: 2x2 -- S^2 geometry, 3x3 GKSL flow, single-axis floors vs SM, and (m1, m2) GKSL cone."""
    p2 = DATA["part2_universal_gksl_cone"]
    p3 = DATA["part3_floors_and_quark_fit"]
    b_main = p3["benchmark_9p_minimax"]

    fig = plt.figure(figsize=(11.4, 6.45))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.12, 1.0], height_ratios=[1.02, 1.0],
                  wspace=0.28, hspace=0.36)

    # --- Panel (a): Vector 2-sphere geometric schematic ---
    ax_a = fig.add_subplot(gs[0, 0])
    _draw_s2_schematic(ax_a, b_main)

    # --- Panel (b): 3x3 GKSL eigenvalue flow vs x = gamma_1 t ---
    ax = fig.add_subplot(gs[0, 1])
    fc = p2["flow_curve"]
    xv = np.array(fc["x"])
    ax.loglog(xv, fc["y3"], color=C_NAVY, lw=1.8, label=r"$y_{+1}(x)$ ($\alpha{=}3$)")
    ax.loglog(xv, fc["y2"], color=C_TEAL, lw=1.8, label=r"$y_0(x)\approx 3x$")
    ax.loglog(xv, fc["y1"], color=C_AMBER, lw=1.8, label=r"$y_{-1}(x)\approx \frac{3}{2}x^2 > 0$")
    ax.loglog(xv, fc["y1_alpha2"], color=C_CRIMSON, lw=1.35, ls="--",
              label=r"$y_{-1}(x;\,\alpha{=}2)\approx \frac{1}{2}x$")

    xu = b_main["params"]["x_u"]
    xd = b_main["params"]["x_d"]
    ax.axvline(xu, color=C_BLUE, ls="--", lw=1.0, alpha=0.85)
    ax.axvline(xd, color=C_PURPLE, ls=":", lw=1.15, alpha=0.85)
    ax.text(xu * 0.80, 1.8e-7, r"$x_u$", color=C_BLUE, ha="right", va="bottom", fontsize=8.2)
    ax.text(xd * 1.18, 1.8e-7, r"$x_d$", color=C_PURPLE, ha="left", va="bottom", fontsize=8.2)

    ax.annotate(r"Quadrupole $\Delta m{=}\pm 2$" "\n" r"$\Rightarrow \alpha \geq 2.9881$",
                xy=(1.4e-3, 7.0e-4), xytext=(2.6e-4, 3.2e-2),
                fontsize=6.4, color=C_CRIMSON, ha="left",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.85))

    ax.set_xlim(2e-4, 4.0)
    ax.set_ylim(4e-8, 6.0)
    ax.set_xlabel(r"Dimensionless diffusion time $x = \gamma_1 t$")
    ax.set_ylabel(r"Eigenvalues of $Y_\alpha(x,\hat{n})$ ($\mathrm{Tr}\,Y = 3$)")
    ax.set_title(r"(b) Spin-$1$ GKSL hierarchy & dipole selection", pad=5)
    ax.grid(True, which="major", ls=":", lw=0.45, alpha=0.6)
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, framealpha=0.95, edgecolor="#CBD5E0")

    # --- Panel (c): Single-axis floors vs SM ---
    gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[3.6, 1.1], wspace=0.05)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1], sharey=ax_c1)

    x_r = np.array(p3["R_lind_curve_x"])
    R_r = np.array(p3["R_lind_curve_val"])
    R_mp = p3["R_obs_MP"]
    R_mz = p3["R_obs_MZ"]

    for a in (ax_c1, ax_c2):
        a.axhspan(0.04, 0.25, color="#FEE2E2", alpha=0.55, zorder=0)
        a.axhspan(0.25, 1.0 / 3.0, color="#FFEDD5", alpha=0.55, zorder=0)
        a.axhspan(1.0 / 3.0, 0.5, color="#FEF9C3", alpha=0.55, zorder=0)
        a.axhspan(0.5, 1.0, color="#CCFBF1", alpha=0.45, zorder=0)
        a.axhline(1.0, color=C_TEAL, ls="--", lw=0.85, alpha=0.8)
        a.axhline(0.5, color=C_TEAL, ls="-", lw=0.9, alpha=0.9)
        a.axhline(1.0 / 3.0, color=C_AMBER, ls="--", lw=0.95)
        a.axhline(0.25, color=C_CRIMSON, ls=":", lw=0.95)
        a.grid(True, which="major", ls=":", lw=0.45, alpha=0.55)

    ax_c1.semilogx(x_r, R_r, color=C_TEAL, lw=2.0, label=r"Dipole $R_{\mathrm{Lind}}(x)\in(\frac{1}{2},1)$", zorder=4)
    ax_c1.text(3.0e-4, 0.289, r"Single hemisphere $\geq 1/4$", color=C_CRIMSON, fontsize=6.6, va="center")
    ax_c1.text(3.0e-4, 0.408, r"Monotone polar-peaked $\geq 1/3$", color=C_AMBER, fontsize=6.7, va="center")
    ax_c1.text(3.0e-4, 0.560, r"Universal GKSL cone $> 1/2$", color=C_TEAL, fontsize=6.8, va="bottom")
    ax_c1.set_yscale("log")
    ax_c1.set_xlim(2e-4, 8.0)
    ax_c1.set_ylim(0.05, 4.3)
    ax_c1.set_xlabel(r"Diffusion time $x = \gamma_1 t$")
    ax_c1.set_ylabel(r"Hierarchy ratio $R = y_1 y_3 / y_2^2$")
    ax_c1.set_title(r"(c) Single-axis floors vs. SM", pad=5)
    ax_c1.legend(loc="upper left", fontsize=6.9, frameon=True, framealpha=0.94, edgecolor="#CBD5E0")

    ax_c2.plot([0, 1], [R_mz["d"], R_mp["d"]], "-", color=C_PURPLE, lw=1.2, alpha=0.78, zorder=4)
    ax_c2.scatter([0], [R_mz["d"]], marker="D", s=28, facecolors="white", edgecolors=C_PURPLE, lw=1.25, zorder=6)
    ax_c2.scatter([1], [R_mp["d"]], marker="D", s=32, color=C_PURPLE, zorder=6)
    ax_c2.text(0.5, 3.05, r"$R_d$", color=C_PURPLE, ha="center", va="bottom", fontsize=7.8)

    ax_c2.plot([0, 1], [R_mz["u"], R_mp["u"]], "-", color=C_BLUE, lw=1.2, alpha=0.78, zorder=4)
    ax_c2.scatter([0], [R_mz["u"]], marker="s", s=28, facecolors="white", edgecolors=C_BLUE, lw=1.25, zorder=6)
    ax_c2.scatter([1], [R_mp["u"]], marker="s", s=32, color=C_BLUE, zorder=6)
    ax_c2.text(0.5, 0.72, r"$R_u$", color=C_BLUE, ha="center", va="bottom", fontsize=7.8)

    ax_c2.plot([0, 1], [R_mz["e"], R_mp["e"]], "-", color=C_CRIMSON, lw=1.2, alpha=0.78, zorder=4)
    ax_c2.scatter([0], [R_mz["e"]], marker="o", s=28, facecolors="white", edgecolors=C_CRIMSON, lw=1.25, zorder=6)
    ax_c2.scatter([1], [R_mp["e"]], marker="o", s=32, color=C_CRIMSON, zorder=6)
    ax_c2.text(0.5, 0.098, r"$R_e$", color=C_CRIMSON, ha="center", va="bottom", fontsize=7.8)

    ax_c2.set_xlim(-0.45, 1.45)
    ax_c2.set_xticks([0, 1])
    ax_c2.set_xticklabels([r"$M_Z$", r"$M_P$"], fontsize=7.6)
    ax_c2.set_xlabel(r"SM obs.")
    ax_c2.set_title(r"SM", pad=5)
    plt.setp(ax_c2.get_yticklabels(), visible=False)

    # --- Panel (d): Universal SU(2)/A_5 GKSL CPTP cone in (m_1, m_2) moment plane ---
    ax = fig.add_subplot(gs[1, 1])
    m1 = np.linspace(0.0, 1.0, 300)
    m2_quad = m1 ** 0.6
    m2_dip = m1 ** 3
    m2_mono = 2.0 * m1 ** 2 - m1
    m2_var = 1.5 * m1 ** 2 - 0.5

    ax.fill_between(m1, m2_dip, m2_quad, color="#CCFBF1", alpha=0.68, zorder=1)
    ax.plot(m1, m2_quad, color=C_PURPLE, lw=1.75, label=r"Quadrupole $\alpha{=}3/5$ ($m_2{=}m_1^{3/5}$)", zorder=4)
    ax.plot(m1, m1, color=C_SLATE, lw=0.95, ls="--", label=r"Normal / inverted ($m_2{=}m_1$)", zorder=3)
    ax.plot(m1, m2_dip, color=C_NAVY, lw=1.85, label=r"Dipole $\alpha{=}3$ ($m_2{=}m_1^3$, $R{>}\frac{1}{2}$)", zorder=5)
    ax.plot(m1, m2_mono, color=C_AMBER, lw=1.35, ls="-.", label=r"Monotone ($2m_1^2{-}m_1$, $R{\geq}\frac{1}{3}$)", zorder=3)
    ax.plot(m1, m2_var, color=C_CRIMSON, lw=1.25, ls=":", label=r"$\mathrm{Var}(x){=}0$ ($\frac{3}{2}m_1^2{-}\frac{1}{2}$, $R{\geq}\frac{1}{4}$)", zorder=3)

    # Non-Markovian CPTP corner (c1, c2) = (1/2, -1/2)
    ax.scatter([0.5], [-0.5], marker="D", s=34, facecolors="white", edgecolors=C_CRIMSON, lw=1.3, zorder=6)
    ax.annotate(r"Non-Markovian CPTP" "\n" r"corner ($R{=}0$)",
                xy=(0.505, -0.49), xytext=(0.64, -0.41),
                fontsize=6.4, color=C_CRIMSON, va="center",
                arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.85))

    ax.text(0.46, 0.32, r"GKSL cone" "\n" r"$R > 1/2$", fontsize=7.0, color=C_NAVY,
            ha="center", va="center", zorder=6)
    ax.text(0.97, 0.04, r"North pole: $R \to m_2''(1)/12$", fontsize=6.5, color=C_SLATE,
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E0", alpha=0.92), zorder=6)

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(-0.56, 1.05)
    ax.set_xlabel(r"Dipole moment $m_1 = \langle x \rangle$")
    ax.set_ylabel(r"Quadrupole moment $m_2 = \langle P_2(x) \rangle$")
    ax.set_title(r"(d) Universal $\mathrm{SU}(2)/A_5$ GKSL cone & floors", pad=5)
    ax.grid(True, which="major", ls=":", lw=0.45, alpha=0.55)
    ax.legend(loc="upper left", fontsize=6.15, labelspacing=0.22, borderpad=0.28,
              frameon=True, framealpha=0.95, edgecolor="#CBD5E0")

    out_pdf = FIG_DIR / "fig1_lindblad_cone_and_floor.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def make_fig2():
    """Fig. 2: Primary 9p single-axis-Y_u shared-alpha fit accuracy and breaking thresholds."""
    p3 = DATA["part3_floors_and_quark_fit"]
    p4 = DATA["part4_breaking_thresholds"]
    b_mm = p3["benchmark_9p_minimax"]
    b_l2 = p3["benchmark_9p_l2"]

    fig = plt.figure(figsize=(10.6, 3.95))
    gs = GridSpec(1, 2, figure=fig, wspace=0.28, width_ratios=[1.05, 1.15])

    # --- Panel (a): 10-observable quark & CKM percent residuals at M_Z ---
    ax = fig.add_subplot(gs[0, 0])
    keys = ["u", "c", "t", "d", "s", "b", "Vus", "Vcb", "Vub", "delta_rad", "Vtd"]
    labels = [r"$m_u$", r"$m_c$", r"$m_t$", r"$m_d$", r"$m_s$", r"$m_b$",
              r"$|V_{us}|$", r"$|V_{cb}|$", r"$|V_{ub}|$", r"$\delta_{\mathrm{CKM}}$", r"$|V_{td}|$"]
    mm_err = [b_mm["rel_err_pct"][k] for k in keys]
    l2_err = [b_l2["rel_err_pct"][k] for k in keys]

    x = np.arange(len(keys))
    w = 0.36
    ax.axhspan(-2.0, 2.0, color="#CCFBF1", alpha=0.48, zorder=0, label=r"$\pm 2\%$ accuracy band")
    ax.axhline(0.0, color=C_SLATE, lw=0.75, zorder=1)
    ax.bar(x - w / 2, mm_err, width=w, color=C_NAVY, alpha=0.92, edgecolor="black", lw=0.45,
           label=rf"Minimax ($\alpha={b_mm['params']['alpha']:.4f}$): max ${b_mm['max_abs_rel_err_10obs_pct']:.2f}\%$", zorder=4)
    ax.bar(x + w / 2, l2_err, width=w, color=C_TEAL, alpha=0.82, edgecolor=C_NAVY, lw=0.45,
           label=rf"L2 ($\alpha={b_l2['params']['alpha']:.4f}$): max ${b_l2['max_abs_rel_err_10obs_pct']:.2f}\%$", zorder=3)

    th_mp = abs(b_mm["theta_MP_rad"]) * 1e20
    th_mz = abs(b_mm["theta_MZ_rad"]) * 1e16
    J_mm = b_mm["ckm_MZ"]["J"] * 1e5
    del_mm = b_mm["ckm_MZ"]["delta_rad"]
    ax.text(0.98, 0.04,
            rf"Single-axis $Y_u$ ($c_u=0$): $|J_{{\mathrm{{CKM}}}}|={J_mm:.2f}\times 10^{{-5}}$, $\delta_{{\mathrm{{CKM}}}}={del_mm:.3f}\,\mathrm{{rad}}$"
            "\n"
            rf"$|\bar{{\theta}}_q(M_P)|={th_mp:.2f}\times 10^{{-20}}$, $|\bar{{\theta}}_q(M_Z)|={th_mz:.2f}\times 10^{{-16}}\,\mathrm{{rad}}$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CBD5E0", alpha=0.95))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(-2.85, 3.05)
    ax.set_ylabel(r"Residual at $M_Z$ vs. PDG 2024 / $\overline{\mathrm{MS}}$ (%)")
    ax.set_title(r"(a) Primary 9p single-axis-$Y_u$ shared-$\alpha$ fit", pad=5)
    ax.grid(True, axis="y", ls=":", lw=0.45, alpha=0.55)
    ax.legend(loc="upper right", fontsize=6.55, frameon=True, framealpha=0.95, edgecolor="#CBD5E0")

    # --- Panel (b): Adversarial perturbation breaking thresholds ---
    ax = fig.add_subplot(gs[0, 1])
    eps_main = [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1]
    eps_ah = [1e-16, 1e-14, 1e-12, 1e-10, 1e-8]

    ax.axhspan(1e-10, 25.0, color="#FEE2E2", alpha=0.50, zorder=0)
    ax.axhline(1e-10, color=C_CRIMSON, ls="--", lw=1.2, zorder=2)
    ax.text(2.0e-16, 3.0e-1, r"nEDM excluded ($|\bar{\theta}| > 10^{-10}\,\mathrm{rad}$)",
            color=C_CRIMSON, fontsize=7.2)

    ah_b = p4["additive_antiherm_eps_bound"] * 1e15
    ax.loglog(eps_ah, [p4["additive_antiherm_3x3_rows"][str(e)] for e in eps_ah], "v-", ms=4.0, color=C_CRIMSON, lw=1.6,
              label=rf"$3{{\times}}3$ anti-Herm. ($\epsilon_{{\mathrm{{ah}}}} < {ah_b:.2f}\times 10^{{-15}}$)")
    ax.loglog(eps_main, [p4["bare_relative_phase_rows"][str(e)] for e in eps_main], "o-", ms=3.6, color=C_AMBER, lw=1.5,
              label=r"Bare / 2HDM $3\delta$ ($\delta < 3.3\times 10^{-11}$)")
    ax.loglog(eps_main, [p4["bimodule_by_jL"]["64"]["magnetic_twist"][str(e)] for e in eps_main], "s-", ms=3.6, color=C_NAVY, lw=1.5,
              label=r"Magnetic twist $j_L^{0}$ ($\epsilon_{\mathrm{mag}} < 8.9\times 10^{-11}$)")
    ax.loglog(eps_main, [p4["bimodule_by_jL"]["8"]["bleed_uR_to_L"][str(e)] for e in eps_main], "^--", ms=3.5, color=C_BLUE, lw=1.3,
              label=r"$L{\otimes}R$ bleed ($j_L=8$, $\propto \epsilon j_L^{-1}$)")
    ax.loglog(eps_main, [p4["bimodule_by_jL"]["64"]["bleed_uR_to_L"][str(e)] for e in eps_main], "^-", ms=3.5, color=C_TEAL, lw=1.4,
              label=r"$L{\otimes}R$ bleed ($j_L=64$, $\epsilon/j_L < 3.0\times 10^{-11}$)")
    ax.loglog(eps_main, [p4["asymmetric_potential_j4_rows"][str(e)]["abs_arg_det"] for e in eps_main], "d:", ms=3.5, color=C_PURPLE, lw=1.3,
              label=r"Asym. potential $\frac{1\pm\epsilon}{2}V\Phi$ ($j=4$)")

    ax.hlines(p4["single_higgs_phase_sweep_max_rad"], 1e-16, 0.1, colors=C_SLATE, linestyles="-.", lw=1.15,
              label=r"Protected: 1-Higgs / $\mathrm{SU}(2)$ / real $\ell{=}2,3$")

    ax.set_xlim(5e-17, 0.35)
    ax.set_ylim(2e-18, 25.0)
    ax.set_xlabel(r"Perturbation strength $\epsilon$")
    ax.set_ylabel(r"Induced Strong CP angle $|\bar{\theta}_q|$ (rad)")
    ax.set_title(r"(b) Symmetry-breaking thresholds & scaling laws", pad=5)
    ax.grid(True, which="major", ls=":", lw=0.45, alpha=0.55)
    ax.legend(loc="lower right", fontsize=6.0, labelspacing=0.24, borderpad=0.32, handlelength=1.6,
              frameon=True, framealpha=0.95, edgecolor="#CBD5E0")

    out_pdf = FIG_DIR / "fig2_quark_fit_and_bleed_bounds.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def make_fig3():
    """Fig. 3: 2x2 -- 2-loop RGE running, radiative Strong CP budget, and NDA seesaw scan."""
    p3 = DATA["part3_floors_and_quark_fit"]
    p4 = DATA["part4_breaking_thresholds"]
    p5 = DATA["part5_two_loop_rge_and_seesaw"]
    b_main = p3["benchmark_9p_minimax"]
    sb = p5["seesaw_benchmark"]
    ss = p5["stress_scan"]

    fig = plt.figure(figsize=(11.2, 5.70))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.12], height_ratios=[1.05, 0.95], wspace=0.45, hspace=0.42)

    # --- Panel (a): Two-loop coupling evolution (M_P -> M_Z) ---
    ax_a = fig.add_subplot(gs[0, 0])
    st = p5["seesaw_traj"]
    lmu = np.array(st["log10_mu"])
    M_eigs = sb["M_eigs_GeV"]

    ax_a.plot(lmu, st["yt"], color=C_NAVY, lw=1.7, label=r"$y_t(\mu)$")
    ax_a.plot(lmu, 20.0 * np.array(st["yb"]), color=C_TEAL, lw=1.6, label=r"$20\,y_b(\mu)$")
    ax_a.plot(lmu, 1e4 * np.array(st["J_CKM"]), color=C_AMBER, lw=1.5, ls="--", label=r"$10^4 |J_{\mathrm{CKM}}(\mu)|$")
    ax_a.plot(lmu, st["ynu_max"], color=C_PURPLE, lw=1.3, ls="-.", label=r"$\max\sigma(Y_\nu^{\mathrm{act}})$")

    for idx_m, m_val in enumerate(M_eigs):
        lm = math.log10(m_val)
        ax_a.axvline(lm, color=C_SLATE, ls=":", lw=0.75, alpha=0.65)
        ax_a.text(lm, 1.15, rf"$M_{idx_m+1}$", ha="center", va="bottom", fontsize=7.0, color=C_SLATE)

    ax_a.set_xlim(1.8, 19.3)
    ax_a.set_ylim(-0.04, 1.30)
    ax_a.set_xlabel(r"Renormalization scale $\log_{10}(\mu / \mathrm{GeV})$")
    ax_a.set_ylabel(r"Couplings & $|J|$")
    ax_a.set_title(r"(a) Two-loop Yukawa & CKM running ($M_P \to M_Z$)", pad=5)
    ax_a.grid(True, ls=":", lw=0.45, alpha=0.55)
    ax_a.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), ncol=2, fontsize=6.7,
                frameon=True, framealpha=0.94, edgecolor="#CBD5E0")

    # --- Panel (b): |theta_q(mu)| stays at numerical floor ---
    ax_b = fig.add_subplot(gs[1, 0])
    sm_tr = b_main["traj"]
    ax_b.axhspan(1e-10, 1e-8, color="#FEE2E2", alpha=0.50, zorder=0)
    ax_b.axhline(1e-10, color=C_CRIMSON, ls="--", lw=1.15, label=r"nEDM bound ($10^{-10}\,\mathrm{rad}$)")
    ax_b.semilogy(sm_tr["log10_mu"], np.maximum(sm_tr["abs_theta_q"], 1e-18), color=C_TEAL, lw=1.6,
                  label=r"Pure 2-loop SM (9p benchmark)")
    ax_b.semilogy(lmu, np.maximum(st["abs_theta_q"], 1e-18), color=C_NAVY, lw=1.4, ls="--",
                  label=r"2-loop SM + complex Type-I seesaw")
    for m_val in M_eigs:
        ax_b.axvline(math.log10(m_val), color=C_SLATE, ls=":", lw=0.75, alpha=0.65)

    ax_b.text(18.8, 1.4e-11, r"Analytic $d\bar{\theta}_q/d\ln\mu = 0$",
              fontsize=6.6, color=C_NAVY, ha="right", va="center")
    ax_b.set_xlim(1.8, 19.3)
    ax_b.set_ylim(1e-18, 1e-8)
    ax_b.set_xlabel(r"Renormalization scale $\log_{10}(\mu / \mathrm{GeV})$")
    ax_b.set_ylabel(r"$|\bar{\theta}_q(\mu)|$ (rad)")
    ax_b.set_title(r"(b) Two-loop Strong CP invariance", pad=7)
    ax_b.grid(True, which="major", ls=":", lw=0.45, alpha=0.55)
    ax_b.legend(loc="center left", bbox_to_anchor=(0.015, 0.56), fontsize=6.4,
                labelspacing=0.25, borderpad=0.30, frameon=True, framealpha=0.95, edgecolor="#CBD5E0")

    # --- Panel (c): Complete radiative Strong CP budget ---
    ax_c = fig.add_subplot(gs[0, 1])

    items = [
        ("2HDM complex VEV", p4["two_hdm_xi086_theta_rad"], C_CRIMSON, None),
        ("Comp. seesaw (3L NDA)", ss["large_mix_ynu045_mix050"]["ceil_3loop_at_r_peak"], C_CRIMSON, "//"),
        ("Hier. seesaw (3L NDA)", sb["ceil_3loop_raw_rad"], C_AMBER, None),
        ("Hier. seesaw (3L $\\times y_t^2$)", sb["ceil_3loop_yt2_rad"], C_BLUE, None),
        ("Hier. seesaw (4L $g'^2$)", sb["est_4loop_gp2_rad"], C_TEAL, None),
        ("2-loop ODE floor", abs(b_main["theta_MZ_rad"]), C_SLATE, ".."),
        ("SM CKM finite (Khrip.)", 1.0e-18, C_PURPLE, None),
        ("Dim-6 seesaw ($v^2/M_1^2$)", sb["dim6_theta_equiv_rad"], C_NAVY, None),
        ("Ellis-Gaillard (7L)", b_main["ellis_gaillard_7loop_rad"], "#2D3748", None),
    ]

    y_pos = np.arange(len(items))[::-1]
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    hatches = [it[3] for it in items]
    lbls = [it[0] for it in items]

    ax_c.axvspan(1e-10, 2e2, color="#FEE2E2", alpha=0.48, zorder=0)
    ax_c.axvline(1e-10, color=C_CRIMSON, ls="--", lw=1.2, zorder=3)
    ax_c.axvline(4.2e-13, color=C_BLUE, ls=":", lw=0.95, zorder=2)

    bars = ax_c.barh(y_pos, vals, height=0.64, color=cols, alpha=0.88, edgecolor="black", lw=0.45, zorder=4)
    for bar, h in zip(bars, hatches):
        if h:
            bar.set_hatch(h)

    ax_c.set_xscale("log")
    ax_c.set_xlim(1e-39, 1e2)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(lbls, fontsize=6.7)
    ax_c.set_xlabel(r"Magnitude $|\Delta\bar{\theta}_q|$ (rad)")
    ax_c.set_title(r"(c) Complete radiative Strong CP budget", pad=5)
    ax_c.grid(True, axis="x", ls=":", lw=0.45, alpha=0.55)

    ax_c.text(5.0e-10, 0.35, r"nEDM $<10^{-10}$", color=C_CRIMSON, fontsize=6.8, ha="left", va="bottom")
    ax_c.text(1.0e-13, 0.35, r"$10^{-28}\,e\,\mathrm{cm}$", color=C_BLUE, fontsize=6.5, ha="right", va="bottom")

    # --- Panel (d): Seesaw 3- & 4-loop NDA estimates ---
    ax_d = fig.add_subplot(gs[1, 1])
    r_g = np.array(p5["r_grid"])
    ax_d.axhspan(1e-10, 5e-8, color="#FEE2E2", alpha=0.48, zorder=0)
    ax_d.axhline(1e-10, color=C_CRIMSON, ls="--", lw=1.15, zorder=2)
    ax_d.axvline(p5["r_peak"], color=C_SLATE, ls=":", lw=0.95, zorder=2)

    ax_d.loglog(r_g, ss["large_mix_ynu045_mix050"]["ceil_3loop_curve"], color=C_CRIMSON, lw=1.55,
                label=r"3L NDA: $y_{\nu 3}{=}0.45$, mix $0.50$")
    ax_d.loglog(r_g, ss["large_mix_ynu150_mix050"]["est_4loop_curve"], color=C_AMBER, lw=1.45, ls="--",
                label=r"4L $g'^2$ NDA: $y_{\nu 3}{=}1.5$, mix $0.50$")
    ax_d.loglog(r_g, ss["hier_ynu045_mix007"]["ceil_3loop_curve"], color=C_BLUE, lw=1.55,
                label=r"3L NDA: $y_{\nu 3}{=}0.45$, mix $0.07$")
    ax_d.loglog(r_g, ss["hier_ynu045_mix007"]["est_4loop_curve"], color=C_TEAL, lw=1.50, ls="-.",
                label=r"4L $g'^2$ NDA: $y_{\nu 3}{=}0.45$, mix $0.07$")

    r_bench = sb["M_eigs_GeV"][1] / sb["M_eigs_GeV"][2]
    ax_d.scatter([r_bench], [sb["ceil_3loop_raw_rad"]], marker="*", s=68, color=C_NAVY, zorder=6,
                 label=r"Benchmark ($r{=}0.019$, $3.8\times 10^{-12}$)")

    ax_d.text(p5["r_peak"] * 0.85, 8.0e-13, rf"Peak $r_*={p5['r_peak']:.4f}$", color=C_SLATE, fontsize=6.7, ha="right")
    ax_d.set_xlim(1e-3, 1.0)
    ax_d.set_ylim(2e-18, 2e-8)
    ax_d.set_xlabel(r"Heavy-neutrino mass ratio $r = M_2 / M_3$")
    ax_d.set_ylabel(r"Seesaw NDA $|\Delta\bar{\theta}_q|$ (rad)")
    ax_d.set_title(r"(d) Seesaw 3- & 4-loop NDA estimates vs. $r$", pad=7)
    ax_d.grid(True, which="major", ls=":", lw=0.45, alpha=0.55)
    ax_d.legend(loc="lower center", ncol=2, fontsize=5.8, labelspacing=0.22, columnspacing=0.75,
                borderpad=0.3, handlelength=1.55, frameon=True, framealpha=0.95, edgecolor="#CBD5E0")

    out_pdf = FIG_DIR / "fig3_two_loop_rge_budget.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    print("All three vector PDF figures generated cleanly.")


if __name__ == "__main__":
    main()
