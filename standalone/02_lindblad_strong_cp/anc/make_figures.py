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


def _draw_s2_schematic(ax, p4):
    """Panel (a): Crisp vector 2-sphere (S^2) geometric schematic at exact Q9 angles."""
    params = p4["benchmark_Q9_9p"]["params"]
    th1 = params["theta_1_rad"]
    th2 = params["theta_2_rad"]
    ph2 = params["phi_2_rad"]
    delta_val = p4["benchmark_Q9_9p"]["ckm_MZ"]["delta_rad"]

    # Exact Q9 unit flavor axes on S^2
    n_u = np.array([0.0, 0.0, 1.0])
    n_1 = np.array([math.sin(th1), 0.0, math.cos(th1)])
    n_2 = np.array([
        math.sin(th2) * math.cos(ph2),
        math.sin(th2) * math.sin(ph2),
        math.cos(th2),
    ])

    # Orthographic camera from (+x, -y, +z) octant: +x front-right, -y front-left, +z up
    az = math.radians(-30.0)
    el = math.radians(21.0)
    v_cam = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    e_x = np.array([-math.sin(az), math.cos(az), 0.0])
    e_y = np.cross(v_cam, e_x)

    def proj(pts):
        pts = np.atleast_2d(pts)
        X = pts @ e_x
        Y = pts @ e_y
        Z = pts @ v_cam
        return X, Y, Z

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
        """Layered concentric geodesic caps representing e^{-t Delta_SU(2)} diffusion."""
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
            # Clip any tiny back-side portion smoothly onto the horizon
            vis = Z >= -0.02
            if np.sum(vis) < 10:
                continue
            poly_xy = np.column_stack([X[vis], Y[vis]])
            ax.add_patch(Polygon(poly_xy, closed=True, facecolor=color, edgecolor="none",
                                 alpha=al, zorder=z_base + 0.05 * k))
        # Crisp dashed outer diffusion ring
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
    # Subtle concentric shading rings (pure vector, zero raster)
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
    # Prime xz-meridian (phi = 0, pi) and yz-meridian (phi = +/- pi/2)
    for ph0 in (0.0, math.pi, -0.5 * math.pi, 0.5 * math.pi):
        mer = np.column_stack([np.sin(th_grid) * math.cos(ph0),
                               np.sin(th_grid) * math.sin(ph0),
                               np.cos(th_grid)])
        draw_curve_3d(mer, color="#94A3B8", lw=0.65, ls_front="-", ls_back=":",
                      alpha_front=0.45, alpha_back=0.25, zf=1.5, zb=1)

    # Subtle internal +x, -y reference spokes from center
    for vec, lbl, off in [
        (np.array([1.0, 0.0, 0.0]), r"$+x$", (0.13, -0.06)),
        (np.array([0.0, -1.0, 0.0]), r"$-y$", (-0.23, -0.10)),
    ]:
        X, Y, _ = proj(np.vstack([np.zeros(3), vec]))
        ax.plot(X, Y, color="#94A3B8", lw=0.65, ls=":", alpha=0.75, zorder=1.6)
        ax.text(X[1] + off[0], Y[1] + off[1], lbl, fontsize=7.0, color="#64748B",
                ha="center", va="center", zorder=7)
    ax.scatter([0.0], [0.0], s=10, color="#64748B", zorder=4)

    # 3. Translucent vector heat-kernel spots e^{-t Delta_SU(2)} (t_d / t_u ~ 3.39 => sqrt ratio ~ 1.84)
    # Drawn at schematic angular scale preserving the exact sqrt(t_d / t_u) width ratio
    draw_heat_spot(n_1, [5.5, 9.5, 13.5, 17.5, 21.0], C_PURPLE, z_base=2.8)
    draw_heat_spot(n_u, [3.2, 5.4, 7.6, 9.8, 11.5], C_BLUE, z_base=3.4)
    draw_heat_spot(n_2, [5.5, 9.5, 13.5, 17.5, 21.0], C_TEAL, z_base=3.0)

    # 4. Non-coplanar geodesic arcs & azimuthal angle phi_2 on the equator
    arc_u2 = geodesic_pts(n_u, n_2)
    arc_12 = geodesic_pts(n_1, n_2)
    draw_curve_3d(arc_u2, color=C_AMBER, lw=1.15, ls_front="-", ls_back=None, alpha_front=0.88, zf=5.2)
    draw_curve_3d(arc_12, color=C_PURPLE, lw=0.85, ls_front=":", ls_back=None, alpha_front=0.75, zf=5.1)

    # Meridian drop from n_2 down to equator and equatorial arc phi in [phi_2, 0]
    th_drop = np.linspace(th2, 0.5 * math.pi, 60)
    drop_pts = np.column_stack([np.sin(th_drop) * math.cos(ph2),
                                np.sin(th_drop) * math.sin(ph2),
                                np.cos(th_drop)])
    draw_curve_3d(drop_pts, color=C_TEAL, lw=0.85, ls_front="--", ls_back=None, alpha_front=0.75, zf=4.8)

    ph_arc = np.linspace(ph2, 0.0, 90)
    eq_arc = np.column_stack([np.cos(ph_arc), np.sin(ph_arc), np.zeros_like(ph_arc)])
    draw_curve_3d(eq_arc, color=C_AMBER, lw=1.6, ls_front="-", ls_back=None, alpha_front=0.92, zf=5.5)

    # Label theta_2 and phi_2 cleanly outside the rim / clear of lines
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

    # Clean surface axis labels outside rim (zero overlap with circle or -y)
    Xu, Yu, _ = proj(n_u)
    X2, Y2, _ = proj(n_2)
    ax.text(Xu[0] - 0.15, Yu[0] + 0.13, r"$\hat{n}_u=\hat{z}$", fontsize=7.6,
            color=C_BLUE, ha="right", va="bottom", zorder=8)
    ax.annotate(
        r"$\hat{n}_2$" "\n" r"$(Y_d, c_u)$",
        xy=(X2[0] - 0.03, Y2[0] + 0.02), xytext=(-1.12, 0.25),
        fontsize=7.2, color=C_TEAL, ha="right", va="center",
        linespacing=1.15,
        arrowprops=dict(arrowstyle="-", color=C_TEAL, lw=0.75, alpha=0.85, shrinkA=2, shrinkB=3),
        zorder=8,
    )
    ax.text(0.0, -1.07, r"Unit sphere $S^2$ (Q9 exact angles)", fontsize=6.7, color="#475569",
            ha="center", va="top", zorder=8)

    # 6. Crisp North-Pole Zoom Inset (top-down tangent plane, exact theta_1 = 3.56 deg & phi_2)
    cx, cy, r_in = 1.94, 0.45, 0.52
    r_max_deg = 7.5  # inset radius corresponds to 7.5 deg polar cap

    # Highlight ring on main sphere + dotted zoom leader lines
    ax.add_patch(Circle((Xu[0] + 0.02, Yu[0] - 0.01), 0.13, facecolor="none",
                        edgecolor="#475569", lw=0.8, ls=":", zorder=7.5))
    ax.plot([Xu[0] + 0.11, cx - r_in * 0.68], [Yu[0] + 0.09, cy + r_in * 0.72],
            color="#64748B", lw=0.7, ls=":", zorder=4)
    ax.plot([Xu[0] + 0.13, cx - r_in * 0.80], [Yu[0] - 0.08, cy - r_in * 0.58],
            color="#64748B", lw=0.7, ls=":", zorder=4)

    # Inset circle background and frame
    inset_clip = Circle((cx, cy), r_in, transform=ax.transData)
    ax.add_patch(Circle((cx, cy), r_in, facecolor="#FFFFFF", edgecolor="#334155", lw=0.95, zorder=5))

    # Tangent-plane concentric angle ticks (4 deg ring)
    r_4deg = (4.0 / r_max_deg) * r_in
    ax.add_patch(Circle((cx, cy), r_4deg, facecolor="none", edgecolor="#CBD5E0",
                        lw=0.6, ls=":", zorder=5.2))
    # Horizontal (+x) axis line inside inset
    ax.plot([cx - r_in * 0.90, cx + r_in * 0.90], [cy, cy], color="#CBD5E0", lw=0.65, ls="--", zorder=5.2)

    # Exact positions in tangent plane (deg -> inset units): n_u at (0,0), n_1 at (+3.555 deg, 0)
    dx1 = (math.degrees(th1) / r_max_deg) * r_in
    # Layered diffusion spots inside inset (exact sqrt(t_d / t_u) ratio, clipped to inset)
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

    # Azimuthal ray toward n_2 at exact phi_2 = -78.65 deg
    r_ray = r_in * 0.80
    ax.annotate(
        "", xy=(cx + r_ray * math.cos(ph2), cy + r_ray * math.sin(ph2)), xytext=(cx, cy),
        arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.19",
                        color=C_TEAL, lw=1.15, ls="--", shrinkA=2.0, shrinkB=1.0),
        zorder=6.2,
    )
    # Azimuthal arc inside inset from phi=0 to phi_2
    ang_in = np.linspace(ph2, 0.0, 50)
    r_arc_in = dx1 * 0.56
    ax.plot(cx + r_arc_in * np.cos(ang_in), cy + r_arc_in * np.sin(ang_in),
            color=C_AMBER, lw=1.2, zorder=6.3)

    # Segment between n_u and n_1 + dots
    ax.plot([cx, cx + dx1], [cy, cy], color=C_PURPLE, lw=1.25, zorder=6.4)
    ax.scatter([cx], [cy], s=22, color=C_BLUE, edgecolor="white", lw=0.6, zorder=7)
    ax.scatter([cx + dx1], [cy], s=22, color=C_PURPLE, edgecolor="white", lw=0.6, zorder=7)

    # Crisp inset labels (all strictly inside the frame with breathing room)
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

    # 7. Crisp Physics Mechanism Callout Card (lower right)
    card = FancyBboxPatch(
        (1.12, -1.08), 1.66, 0.86,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#FFFFFF", edgecolor="#CBD5E0", lw=0.95, zorder=6,
    )
    ax.add_patch(card)
    # Left color accents for the two physical implications
    ax.plot([1.16, 1.16], [-0.57, -0.26], color=C_BLUE, lw=2.5, solid_capstyle="round", zorder=7)
    ax.plot([1.16, 1.16], [-1.01, -0.68], color=C_AMBER, lw=2.5, solid_capstyle="round", zorder=7)

    ax.text(1.23, -0.27, r"Heat diffusion $e^{-t\Delta_{\mathrm{SU}(2)}}$:",
            fontsize=6.8, color=C_NAVY, ha="left", va="top", zorder=8)
    ax.text(1.23, -0.44, r"$Y_u, Y_d > 0 \Rightarrow \arg\det(Y_u Y_d) = 0$",
            fontsize=6.7, color=C_BLUE, ha="left", va="top", zorder=8)

    ax.text(1.23, -0.69, r"Non-coplanar $\{\hat{z},\hat{n}_1,\hat{n}_2\}$:",
            fontsize=6.8, color=C_NAVY, ha="left", va="top", zorder=8)
    ax.text(1.23, -0.86, rf"$[Y_u, Y_d] \neq 0 \Rightarrow \delta_{{\mathrm{{CKM}}}} \approx {delta_val:.2f}\,\mathrm{{rad}}$",
            fontsize=6.7, color=C_AMBER, ha="left", va="top", zorder=8)

    ax.set_xlim(-1.60, 2.86)
    ax.set_ylim(-1.22, 1.24)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title(r"(a) Flavor geometry on $S^2$ & Lindblad diffusion", pad=6)


def make_fig1():
    """Fig. 1: 2x2 layout -- vector S^2 schematic, 3x3 flow, R floors + SM strip, and bath Lamb cancellation."""
    p2 = DATA["part2_prop1_3x3_collapse"]
    p3 = DATA["part3_prop2_unitary_bath"]
    p4 = DATA["part4_theorem2_floor_and_quark_fit"]

    fig = plt.figure(figsize=(11.4, 6.45))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.12, 1.0], height_ratios=[1.02, 1.0],
                  wspace=0.28, hspace=0.36)

    # --- Panel (a): Vector 2-sphere geometric schematic ---
    ax_a = fig.add_subplot(gs[0, 0])
    _draw_s2_schematic(ax_a, p4)

    # --- Panel (b): 3x3 Lindblad eigenvalue flow ---
    ax = fig.add_subplot(gs[0, 1])
    fc = p2["flow_curve"]
    t = np.array(fc["t"])
    ax.loglog(t, fc["y3"], color=C_NAVY, lw=1.8, label=r"$y_3(t)$ (heavy)")
    ax.loglog(t, fc["y2"], color=C_TEAL, lw=1.8, label=r"$y_2(t)\approx 6t$")
    ax.loglog(t, fc["y1"], color=C_AMBER, lw=1.8, label=r"$y_1(t)\approx 6t^2 > 0$")

    tu = p4["benchmark_Q9_9p"]["params"]["t_u"]
    td = p4["benchmark_Q9_9p"]["params"]["t_d"]
    ax.axvline(tu, color=C_BLUE, ls="--", lw=1.0, alpha=0.85)
    ax.axvline(td, color=C_PURPLE, ls=":", lw=1.15, alpha=0.85)
    ax.text(tu * 0.78, 2.0e-7, r"$t_u$", color=C_BLUE, ha="right", va="bottom", fontsize=8.2)
    ax.text(td * 1.18, 2.0e-7, r"$t_d$", color=C_PURPLE, ha="left", va="bottom", fontsize=8.2)

    ax.set_xlim(1e-4, 2.0)
    ax.set_ylim(4e-8, 6.0)
    ax.set_xlabel(r"Lindblad diffusion time $t$")
    ax.set_ylabel(r"Eigenvalues of $Y(t,\hat{n})$ ($\mathrm{Tr}\,Y = 3$)")
    ax.set_title(r"(b) Exact $3\times 3$ $\mathrm{SU}(2)$ Lindblad flow", pad=5)
    ax.grid(True, which="major", ls=":", lw=0.45, alpha=0.6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CBD5E0")

    # --- Panel (c): Split into single-axis curve vs. t AND dedicated right-hand SM obs. strip ---
    gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[3.6, 1.1], wspace=0.05)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1], sharey=ax_c1)

    t_r = np.array(p4["R_lind_curve_t"])
    R_r = np.array(p4["R_lind_curve_val"])
    R_mp = p4["R_obs_MP"]
    R_mz = p4["R_obs_MZ"]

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

    ax_c1.semilogx(t_r, R_r, color=C_TEAL, lw=2.0, label=r"$R_{\mathrm{Lind}}(t)\in(\frac{1}{2},1)$", zorder=4)
    ax_c1.text(1.6e-4, 0.289, r"Single hemisphere $\geq 1/4$", color=C_CRIMSON, fontsize=6.6, va="center")
    ax_c1.text(1.6e-4, 0.408, r"Monotone polar-peaked $\geq 1/3$", color=C_AMBER, fontsize=6.7, va="center")
    ax_c1.text(1.6e-4, 0.560, r"Single-axis Lindblad $> 1/2$", color=C_TEAL, fontsize=6.8, va="bottom")
    ax_c1.set_yscale("log")
    ax_c1.set_xlim(1e-4, 4.0)
    ax_c1.set_ylim(0.05, 4.3)
    ax_c1.set_xlabel(r"Diffusion time $t$")
    ax_c1.set_ylabel(r"Hierarchy ratio $R = y_1 y_3 / y_2^2$")
    ax_c1.set_title(r"(c) Single-axis floors vs. SM", pad=5)
    ax_c1.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.94, edgecolor="#CBD5E0")

    # Dedicated SM empirical strip: x=0 -> M_Z, x=1 -> M_P (no fake t values!)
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

    # --- Panel (d): 768D unitary spin-1/2 bath Lamb-shift cancellation ---
    ax = fig.add_subplot(gs[1, 1])
    tr_inf = p3["traj_lam005_inf"]
    tr_th = p3["traj_lam005_beta1"]
    tr_01 = p3["traj_lam001_inf"]

    taus = [r["tau"] for r in tr_inf]
    ax.loglog(taus, [r["frob_err_vs_lind"] for r in tr_inf], "o-", ms=3.6, color=C_NAVY, lw=1.55,
              label=r"$\|\rho_S-\rho_{\mathrm{Lind}}\|_F$ ($\lambda{=}0.05$, $\beta{=}0$)")
    ax.loglog([r["tau"] for r in tr_th], [r["frob_err_vs_lind"] for r in tr_th], "s--", ms=3.1, color=C_BLUE, lw=1.25,
              label=r"$\|\rho_S-\rho_{\mathrm{Lind}}\|_F$ ($\lambda{=}0.05$, $\beta{=}1$)")
    ax.loglog([r["tau"] for r in tr_01], [r["frob_err_vs_lind"] for r in tr_01], "^:", ms=3.8, color=C_TEAL, lw=1.35,
              label=r"$\|\rho_S-\rho_{\mathrm{Lind}}\|_F$ ($\lambda{=}0.01$, $\beta{=}0$)")
    ax.loglog(taus, [r["comm_err_lamb"] for r in tr_inf], "d-", ms=3.6, color=C_CRIMSON, lw=1.45,
              label=r"Lamb shift $\|[\rho_S,\rho_{\mathrm{Lind}}]\|_F$")

    ax.axhline(1e-14, color=C_CRIMSON, ls=":", lw=0.85, alpha=0.7)
    ax.text(0.11, 3.0e-14, r"All-orders zero Lamb shift ($\leq 8.03\times 10^{-15}$)", color=C_CRIMSON, fontsize=6.9)
    ax.text(0.11, 1.4e-16, r"$\lambda_{\min}(Y) > 0\ \forall\,\tau > 0$", color=C_SLATE, fontsize=7.1)

    ax.set_xlim(0.08, 38.0)
    ax.set_ylim(8e-17, 1.5)
    ax.set_xlabel(r"Unitary evolution time $\tau$ ($768\mathrm{D}$ spin-$1/2$ bath)")
    ax.set_ylabel(r"Frobenius norm")
    ax.set_title(r"(d) Unitary bath match & Lamb cancellation", pad=5)
    ax.grid(True, which="major", ls=":", lw=0.45, alpha=0.55)
    ax.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.95, edgecolor="#CBD5E0")

    out_pdf = FIG_DIR / "fig1_lindblad_cone_and_floor.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def make_fig2():
    """Fig. 2: 10-observable quark/CKM fit accuracy and adversarial breaking thresholds."""
    p4 = DATA["part4_theorem2_floor_and_quark_fit"]
    p5 = DATA["part5_adversarial_thresholds"]
    q8 = p4["benchmark_Q8_8p"]
    q9 = p4["benchmark_Q9_9p"]

    fig = plt.figure(figsize=(10.6, 3.95))
    gs = GridSpec(1, 2, figure=fig, wspace=0.28, width_ratios=[1.05, 1.15])

    # --- Panel (a): 10-observable quark & CKM percent residuals at M_Z ---
    ax = fig.add_subplot(gs[0, 0])
    keys = ["u", "c", "t", "d", "s", "b", "Vus", "Vcb", "Vub", "J", "delta_rad"]
    labels = [r"$m_u$", r"$m_c$", r"$m_t$", r"$m_d$", r"$m_s$", r"$m_b$",
              r"$|V_{us}|$", r"$|V_{cb}|$", r"$|V_{ub}|$", r"$|J_{\mathrm{CKM}}|$", r"$\delta_{\mathrm{CKM}}$"]
    q8_err = [q8["rel_err_pct"][k] for k in keys]
    q9_err = [q9["rel_err_pct"][k] for k in keys]

    x = np.arange(len(keys))
    w = 0.36
    ax.axhspan(-3.0, 3.0, color="#CCFBF1", alpha=0.45, zorder=0, label=r"$\pm 3\%$ accuracy band")
    ax.axhline(0.0, color=C_SLATE, lw=0.75, zorder=1)
    ax.bar(x - w / 2, q8_err, width=w, color=C_AMBER, alpha=0.82, edgecolor=C_NAVY, lw=0.5,
           label=r"Q8 ($8\mathrm{p}$, $c_u=0$: single-axis $Y_u$)", zorder=3)
    cu_val = q9["params"]["c_u"]
    q9_max = q9["max_abs_rel_err_pct"]
    ax.bar(x + w / 2, q9_err, width=w, color=C_NAVY, alpha=0.92, edgecolor="black", lw=0.5,
           label=rf"Q9 ($9\mathrm{{p}}$, $c_u={cu_val*1e5:.2f}\times 10^{{-5}}$): max ${q9_max:.2f}\%$", zorder=4)

    ax.annotate(rf"Theorem 2" "\n" r"single-axis pull" "\n" rf"($R_u={q8['R_u_MP']:.3f}$)",
                xy=(1 - w / 2 + 0.14, q8_err[1] - 0.4),
                xytext=(2.15, 3.8), fontsize=6.9, color=C_AMBER,
                arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.95, connectionstyle="arc3,rad=-0.12"))

    J_q9 = q9["ckm_MZ"]["J"] * 1e5
    del_q9 = q9["ckm_MZ"]["delta_rad"]
    th_mp = abs(q9["theta_MP_rad"]) * 1e17
    th_mz = abs(q9["theta_MZ_rad"]) * 1e16
    ax.text(0.98, 0.05,
            rf"Q9 at $M_Z$: $|J_{{\mathrm{{CKM}}}}|={J_q9:.2f}\times 10^{{-5}}$, $\delta_{{\mathrm{{CKM}}}}={del_q9:.3f}\,\mathrm{{rad}}$"
            "\n"
            rf"$|\bar{{\theta}}_q(M_P)|={th_mp:.1f}\times 10^{{-17}}$, $|\bar{{\theta}}_q(M_Z)|={th_mz:.1f}\times 10^{{-16}}\,\mathrm{{rad}}$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CBD5E0", alpha=0.95))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(-6.2, 11.4)
    ax.set_ylabel(r"Residual at $M_Z$ vs. PDG 2024 / $\overline{\mathrm{MS}}$ (%)")
    ax.set_title(r"(a) Quark & CKM fit inside $3\times 3$ Lindblad cone", pad=5)
    ax.grid(True, axis="y", ls=":", lw=0.45, alpha=0.55)
    ax.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.95, edgecolor="#CBD5E0")

    # --- Panel (b): Adversarial perturbation breaking thresholds ---
    ax = fig.add_subplot(gs[0, 1])
    eps_main = [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1]
    eps_ah = [1e-16, 1e-14, 1e-12, 1e-10, 1e-8]

    ax.axhspan(1e-10, 25.0, color="#FEE2E2", alpha=0.50, zorder=0)
    ax.axhline(1e-10, color=C_CRIMSON, ls="--", lw=1.2, zorder=2)
    ax.text(2.0e-16, 3.0e-1, r"nEDM excluded ($|\bar{\theta}| > 10^{-10}\,\mathrm{rad}$)",
            color=C_CRIMSON, fontsize=7.2)

    ah_b = p5["additive_antiherm_eps_bound"] * 1e15
    ax.loglog(eps_ah, [p5["additive_antiherm_3x3_rows"][str(e)] for e in eps_ah], "v-", ms=4.0, color=C_CRIMSON, lw=1.6,
              label=rf"$3{{\times}}3$ anti-Herm. ($\epsilon_{{\mathrm{{ah}}}} < {ah_b:.2f}\times 10^{{-15}}$)")
    ax.loglog(eps_main, [p5["bare_relative_phase_rows"][str(e)] for e in eps_main], "o-", ms=3.6, color=C_AMBER, lw=1.5,
              label=r"Bare / 2HDM $3\delta$ ($\delta < 3.3\times 10^{-11}$)")
    ax.loglog(eps_main, [p5["bimodule_by_jL"]["64"]["magnetic_twist"][str(e)] for e in eps_main], "s-", ms=3.6, color=C_NAVY, lw=1.5,
              label=r"Magnetic twist $j_L^{0}$ ($\epsilon_{\mathrm{mag}} < 8.9\times 10^{-11}$)")
    ax.loglog(eps_main, [p5["bimodule_by_jL"]["8"]["bleed_uR_to_L"][str(e)] for e in eps_main], "^--", ms=3.5, color=C_BLUE, lw=1.3,
              label=r"$L{\otimes}R$ bleed ($j_L=8$, $\propto \epsilon j_L^{-1}$)")
    ax.loglog(eps_main, [p5["bimodule_by_jL"]["64"]["bleed_uR_to_L"][str(e)] for e in eps_main], "^-", ms=3.5, color=C_TEAL, lw=1.4,
              label=r"$L{\otimes}R$ bleed ($j_L=64$, $\epsilon/j_L < 3.0\times 10^{-11}$)")
    ax.loglog(eps_main, [p5["asymmetric_potential_j4_rows"][str(e)]["abs_arg_det"] for e in eps_main], "d:", ms=3.5, color=C_PURPLE, lw=1.3,
              label=r"Asym. potential $\frac{1\pm\epsilon}{2}V\Phi$ ($j=4$)")

    ax.hlines(p5["single_higgs_phase_sweep_max_rad"], 1e-16, 0.1, colors=C_SLATE, linestyles="-.", lw=1.15,
              label=r"Protected: 1-Higgs / $\mathrm{SU}(2)$ / real $\ell{=}2,3$")

    ax.set_xlim(5e-17, 0.35)
    ax.set_ylim(2e-18, 25.0)
    ax.set_xlabel(r"Perturbation strength $\epsilon$")
    ax.set_ylabel(r"Induced Strong CP angle $|\bar{\theta}_q|$ (rad)")
    ax.set_title(r"(b) Adversarial failure boundaries & scaling laws", pad=5)
    ax.grid(True, which="major", ls=":", lw=0.45, alpha=0.55)
    ax.legend(loc="lower right", fontsize=6.0, labelspacing=0.24, borderpad=0.32, handlelength=1.6,
              frameon=True, framealpha=0.95, edgecolor="#CBD5E0")

    out_pdf = FIG_DIR / "fig2_quark_fit_and_bleed_bounds.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def make_fig3():
    """Fig. 3: Clean 2x2 layout -- 2-loop RGE running, radiative Strong CP budget, and NDA seesaw scan."""
    p4 = DATA["part4_theorem2_floor_and_quark_fit"]
    p5 = DATA["part5_adversarial_thresholds"]
    p6 = DATA["part6_two_loop_rge_and_seesaw"]
    sb = p6["seesaw_benchmark"]
    ss = p6["stress_scan"]

    fig = plt.figure(figsize=(11.2, 5.70))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.12], height_ratios=[1.05, 0.95], wspace=0.45, hspace=0.42)

    # --- Panel (a): Two-loop coupling evolution (M_P -> M_Z) ---
    ax_a = fig.add_subplot(gs[0, 0])
    st = p6["seesaw_traj"]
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

    # --- Panel (b): |theta_q(mu)| stays at numerical floor (legend in clean middle white band) ---
    ax_b = fig.add_subplot(gs[1, 0])
    q9_tr = p4["benchmark_Q9_9p"]["traj"]
    ax_b.axhspan(1e-10, 1e-8, color="#FEE2E2", alpha=0.50, zorder=0)
    ax_b.axhline(1e-10, color=C_CRIMSON, ls="--", lw=1.15, label=r"nEDM bound ($10^{-10}\,\mathrm{rad}$)")
    ax_b.semilogy(q9_tr["log10_mu"], np.maximum(q9_tr["abs_theta_q"], 1e-18), color=C_TEAL, lw=1.6,
                  label=r"Pure 2-loop SM (Q9)")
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
    # Place legend cleanly in empty middle white band (10^{-14} to 10^{-10.8}) above ODE floor
    ax_b.legend(loc="center left", bbox_to_anchor=(0.015, 0.56), fontsize=6.4,
                labelspacing=0.25, borderpad=0.30, frameon=True, framealpha=0.95, edgecolor="#CBD5E0")

    # --- Panel (c): Complete radiative Strong CP budget (aligned 1-to-1 with text & NDA labels) ---
    ax_c = fig.add_subplot(gs[0, 1])

    items = [
        ("2HDM complex VEV", p5["two_hdm_xi086_theta_rad"], C_CRIMSON, None),
        ("Comp. seesaw (3L NDA)", ss["large_mix_ynu045_mix050"]["ceil_3loop_at_r_peak"], C_CRIMSON, "//"),
        ("Hier. seesaw (3L NDA)", sb["ceil_3loop_raw_rad"], C_AMBER, None),
        ("Hier. seesaw (3L $\\times y_t^2$)", sb["ceil_3loop_yt2_rad"], C_BLUE, None),
        ("Hier. seesaw (4L $g'^2$)", sb["est_4loop_gp2_rad"], C_TEAL, None),
        ("2-loop ODE floor", abs(p4["benchmark_Q9_9p"]["theta_MZ_rad"]), C_SLATE, ".."),
        ("SM CKM finite (Khrip.)", 1.0e-18, C_PURPLE, None),
        ("Dim-6 seesaw ($v^2/M_1^2$)", sb["dim6_theta_equiv_rad"], C_NAVY, None),
        ("Ellis-Gaillard (7L, Q9)", p4["benchmark_Q9_9p"]["ellis_gaillard_7loop_rad"], "#2D3748", None),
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

    # --- Panel (d): Seesaw 3- & 4-loop NDA estimates matched 1-to-1 with text ---
    ax_d = fig.add_subplot(gs[1, 1])
    r_g = np.array(p6["r_grid"])
    ax_d.axhspan(1e-10, 5e-8, color="#FEE2E2", alpha=0.48, zorder=0)
    ax_d.axhline(1e-10, color=C_CRIMSON, ls="--", lw=1.15, zorder=2)
    ax_d.axvline(p6["r_peak"], color=C_SLATE, ls=":", lw=0.95, zorder=2)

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

    ax_d.text(p6["r_peak"] * 0.85, 8.0e-13, rf"Peak $r_*={p6['r_peak']:.4f}$", color=C_SLATE, fontsize=6.7, ha="right")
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
