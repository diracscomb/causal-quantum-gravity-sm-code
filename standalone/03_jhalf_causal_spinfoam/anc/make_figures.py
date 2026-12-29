#!/usr/bin/env python3
"""
make_figures.py
================================================================================
Generates three publication-grade white-background vector PDF figures in
figures/ from anc/jhalf_spinfoam_results.json:
  1. figures/fig1_volume_alignment_transition.pdf
  2. figures/fig2_causal_projector_and_graviton_mass.pdf
  3. figures/fig3_continuum_4d_regge_convergence.pdf
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from matplotlib.patches import Circle, Arc, Polygon, FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(HERE, "jhalf_spinfoam_results.json")
FIG_DIR = os.path.join(os.path.dirname(HERE), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.5,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
})

NAVY = "#1B3A5C"
TEAL = "#1C7C74"
CRIMSON = "#B22234"
AMBER = "#C97A16"
SLATE = "#55606E"
PURPLE = "#6A3D9A"


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.35)


def _draw_quantum_sphere(
    ax,
    cx,
    cy,
    r,
    arrow_angle_deg,
    arrow_len,
    arrow_color,
    fc="#FFFFFF",
    ec=NAVY,
    lw=0.9,
    arrow_lw=1.1,
    mut_scale=7.0,
    zorder=4,
    draw_meridian=True,
):
    """Draw a crisp pure-vector minimal j=1/2 quantum 2-sphere with normal arrow."""
    circ = Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(circ)
    # Equatorial ellipse (back dotted, front solid) perpendicular to spin arrow
    tilt = arrow_angle_deg - 90.0
    eq_back = Arc(
        (cx, cy),
        2.0 * r,
        0.58 * r,
        angle=tilt,
        theta1=0,
        theta2=180,
        color=SLATE,
        linewidth=0.45,
        linestyle=":",
        alpha=0.65,
        zorder=zorder + 0.2,
    )
    eq_front = Arc(
        (cx, cy),
        2.0 * r,
        0.58 * r,
        angle=tilt,
        theta1=180,
        theta2=360,
        color=SLATE,
        linewidth=0.55,
        alpha=0.78,
        zorder=zorder + 0.3,
    )
    ax.add_patch(eq_back)
    ax.add_patch(eq_front)
    if draw_meridian:
        mer = Arc(
            (cx, cy),
            0.55 * r,
            2.0 * r,
            angle=tilt,
            theta1=-90,
            theta2=90,
            color=SLATE,
            linewidth=0.40,
            alpha=0.42,
            zorder=zorder + 0.15,
        )
        ax.add_patch(mer)
    # Center dot
    ax.plot(cx, cy, "o", color=arrow_color, ms=1.8, zorder=zorder + 0.5)
    # Unit normal arrow
    rad = np.deg2rad(arrow_angle_deg)
    ex = cx + arrow_len * np.cos(rad)
    ey = cy + arrow_len * np.sin(rad)
    arr = FancyArrowPatch(
        (cx, cy),
        (ex, ey),
        arrowstyle="-|>,head_length=3.6,head_width=2.1",
        color=arrow_color,
        linewidth=arrow_lw,
        mutation_scale=mut_scale / 6.0,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder + 1.0,
    )
    ax.add_patch(arr)


def _draw_schematic_panel(ax):
    """Panel (a): Vector geometric schematic of disordered j=1/2 spheres -> coherent tetrahedron."""
    ax.set_xlim(0.0, 10.34)
    ax.set_ylim(0.0, 6.0)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title(r"(a) Quantum 2-spheres $\to$ coherent tetrahedron", pad=6)

    # Left panel container: Disordered N-ribbon bundle
    left_box = FancyBboxPatch(
        (0.10, 0.14),
        3.72,
        5.68,
        boxstyle="round,pad=0.04,rounding_size=0.22",
        facecolor="#FCF7F7",
        edgecolor="#E2C4C4",
        linewidth=0.80,
        zorder=0,
    )
    ax.add_patch(left_box)
    ax.text(
        1.96, 5.42, "Disordered bundle",
        ha="center", va="center", fontsize=8.0, color=CRIMSON,
    )
    ax.text(
        1.96, 4.96, r"$N$ minimal $j = 1/2$ faces",
        ha="center", va="center", fontsize=7.1, color=SLATE,
    )

    # Dashed macroscopic patch boundary
    patch_ring = Circle(
        (1.96, 3.04),
        1.46,
        facecolor="#FFFFFF",
        edgecolor="#C8A8A8",
        linewidth=0.85,
        linestyle=(0, (3.2, 2.2)),
        zorder=1,
    )
    ax.add_patch(patch_ring)

    # 7 non-overlapping vector quantum 2-spheres with well-separated disordered normal angles
    spheres = [
        (1.96, 3.04, 132.0),
        (1.18, 3.68, 48.0),
        (2.74, 3.72, -16.0),
        (1.12, 2.52, -142.0),
        (2.82, 2.56, 28.0),
        (1.62, 2.04, -78.0),
        (2.42, 2.04, -28.0),
    ]
    for cx, cy, ang in spheres:
        _draw_quantum_sphere(
            ax, cx, cy, r=0.285, arrow_angle_deg=ang, arrow_len=0.54,
            arrow_color=CRIMSON, fc="#F8FAFC", ec=NAVY, lw=0.85, arrow_lw=1.1,
            mut_scale=6.5, zorder=4,
        )

    ax.text(
        1.96, 0.96, r"Random walk: $\langle\mathbf{J}\rangle = 0$",
        ha="center", va="center", fontsize=7.2, color=CRIMSON,
    )
    ax.text(
        1.96, 0.48, r"$A \propto N^{1/2},\;\;\sigma_\theta = \sqrt{2}\;\mathrm{rad}$",
        ha="center", va="center", fontsize=6.9, color=SLATE,
    )

    # Center transition arrow
    trans_arr = FancyArrowPatch(
        (3.96, 3.04),
        (5.68, 3.04),
        arrowstyle="-|>,head_length=5.8,head_width=3.6",
        color=NAVY,
        linewidth=1.85,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=6,
    )
    ax.add_patch(trans_arr)
    ax.text(
        4.82, 3.84, r"$-\lambda_V \hat{Q}^2$",
        ha="center", va="center", fontsize=8.8, color=NAVY,
    )
    ax.text(
        4.82, 3.36, r"$\tilde{\lambda} > 299.3$",
        ha="center", va="center", fontsize=7.3, color=TEAL,
    )
    ax.text(
        4.82, 2.58, r"$x_c = 0.9995$",
        ha="center", va="center", fontsize=7.1, color=CRIMSON,
    )
    ax.text(
        4.82, 2.12, r"$N_* = 99$",
        ha="center", va="center", fontsize=7.1, color=SLATE,
    )

    # Right panel container: Coherent aligned regular tetrahedron
    right_box = FancyBboxPatch(
        (5.82, 0.14),
        4.42,
        5.68,
        boxstyle="round,pad=0.04,rounding_size=0.22",
        facecolor="#F4F8FC",
        edgecolor="#C2D5E6",
        linewidth=0.80,
        zorder=0,
    )
    ax.add_patch(right_box)
    ax.text(
        8.03, 5.44, "Aligned regular tetrahedron",
        ha="center", va="center", fontsize=8.0, color=NAVY,
    )
    ax.text(
        8.03, 4.86, r"$\sum_{a=1}^{4}\mathbf{J}_a = 0,\;\;\sigma_\theta \propto N^{-1/2}$",
        ha="center", va="center", fontsize=6.9, color=TEAL,
    )

    # Exact 3D regular tetrahedron centered at origin (edge length = 2)
    V = np.array([
        [0.0, 0.0, np.sqrt(3.0 / 2.0)],          # V0: apex
        [-1.0, -1.0 / np.sqrt(3.0), -1.0 / np.sqrt(6.0)],  # V1: front-left
        [1.0, -1.0 / np.sqrt(3.0), -1.0 / np.sqrt(6.0)],   # V2: front-right
        [0.0, 2.0 / np.sqrt(3.0), -1.0 / np.sqrt(6.0)],    # V3: back
    ])
    # Orthographic camera rotation: open Face 1 (V0, V2, V3) cleanly toward viewer
    az = np.deg2rad(-52.0)
    el = np.deg2rad(15.0)
    Rz = np.array([
        [np.cos(az), -np.sin(az), 0.0],
        [np.sin(az),  np.cos(az), 0.0],
        [0.0,         0.0,        1.0],
    ])
    Rx = np.array([
        [1.0, 0.0,         0.0],
        [0.0, np.cos(el), -np.sin(el)],
        [0.0, np.sin(el),  np.cos(el)],
    ])
    R = Rx @ Rz
    Vr = (R @ V.T).T

    tet_cx, tet_cy, tet_sc = 7.80, 2.78, 1.00
    def proj(pt3):
        return np.array([tet_cx + tet_sc * pt3[0], tet_cy + tet_sc * pt3[2]])

    P = np.array([proj(v) for v in Vr])

    # Four faces opposite each vertex: outward normal of face opposite Vk is -Vk/||Vk||
    # Face 1 (opp V1): (V0, V2, V3) -> front-right highlighted coherent face!
    # Face 2 (opp V3): (V0, V1, V2) -> front-left visible face
    # Face 3 (opp V2): (V0, V3, V1) -> back-left face
    # Face 4 (opp V0): (V1, V2, V3) -> bottom face
    f1_poly = Polygon([P[0], P[2], P[3]], closed=True, facecolor="#D6EFEA", edgecolor="none", alpha=0.90, zorder=2)
    f2_poly = Polygon([P[0], P[1], P[2]], closed=True, facecolor="#E6EEF7", edgecolor="none", alpha=0.84, zorder=2)
    ax.add_patch(f2_poly)
    ax.add_patch(f1_poly)

    # Back hidden edge (V1, V3)
    ax.plot([P[1, 0], P[3, 0]], [P[1, 1], P[3, 1]], linestyle="--", color=SLATE, linewidth=0.85, alpha=0.72, zorder=2.5)
    # Visible edges
    for i, j in [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)]:
        ax.plot([P[i, 0], P[j, 0]], [P[i, 1], P[j, 1]], color=NAVY, linewidth=1.25, zorder=3.5)

    # Face centroids and outward 3D normals
    # Face 1 (opp V1): coherent aligned face
    c1_3d = (Vr[0] + Vr[2] + Vr[3]) / 3.0
    n1_3d = -Vr[1] / np.linalg.norm(Vr[1])
    p_c1 = proj(c1_3d)
    p_n1_dir = np.array([n1_3d[0], n1_3d[2]])
    n1_ang = np.rad2deg(np.arctan2(p_n1_dir[1], p_n1_dir[0]))

    # Tile 3 cleanly separated aligned minimal j=1/2 quantum 2-spheres on Face 1
    bary_pts = [
        (0.62, 0.21, 0.17),
        (0.21, 0.61, 0.18),
        (0.22, 0.20, 0.58),
    ]
    for w0, w2, w3 in bary_pts:
        pt = w0 * P[0] + w2 * P[2] + w3 * P[3]
        _draw_quantum_sphere(
            ax, pt[0], pt[1], r=0.132, arrow_angle_deg=n1_ang, arrow_len=0.29,
            arrow_color=TEAL, fc="#FFFFFF", ec=TEAL, lw=0.72, arrow_lw=0.85,
            mut_scale=4.8, zorder=4.2, draw_meridian=False,
        )
    ax.plot(p_c1[0], p_c1[1], "o", color=TEAL, ms=2.6, zorder=5.8)

    # Macroscopic coherent normal J_1 emerging from Face 1 + narrow uncertainty cone
    n1_unit = p_n1_dir / np.linalg.norm(p_n1_dir)
    n1_perp = np.array([-n1_unit[1], n1_unit[0]])
    j1_tip = p_c1 + 1.24 * n1_unit
    # Uncertainty cone around J_1
    cone_half = 0.14
    cone_pts = np.array([
        p_c1 + 0.18 * n1_unit,
        j1_tip + cone_half * n1_perp,
        j1_tip - cone_half * n1_perp,
    ])
    ax.add_patch(Polygon(cone_pts, closed=True, facecolor=TEAL, edgecolor="none", alpha=0.14, zorder=4.8))
    ax.plot([p_c1[0] + 0.18 * n1_unit[0], j1_tip[0] + cone_half * n1_perp[0]],
            [p_c1[1] + 0.18 * n1_unit[1], j1_tip[1] + cone_half * n1_perp[1]],
            color=TEAL, ls=":", lw=0.75, alpha=0.85, zorder=4.9)
    ax.plot([p_c1[0] + 0.18 * n1_unit[0], j1_tip[0] - cone_half * n1_perp[0]],
            [p_c1[1] + 0.18 * n1_unit[1], j1_tip[1] - cone_half * n1_perp[1]],
            color=TEAL, ls=":", lw=0.75, alpha=0.85, zorder=4.9)
    ax.add_patch(FancyArrowPatch(
        tuple(p_c1), tuple(j1_tip),
        arrowstyle="-|>,head_length=5.0,head_width=3.0",
        color=TEAL, linewidth=1.85, shrinkA=0.0, shrinkB=0.0, zorder=6.0,
    ))
    ax.text(j1_tip[0] + 0.10, j1_tip[1] + 0.14, r"$\mathbf{J}_1$", fontsize=8.0, color=TEAL, ha="left", va="center")

    # Other three outward normals J_2, J_3, J_4 showing closure sum J_a = 0
    other_faces = [
        # (centroid_3d, normal_3d, length, label, dx_lbl, dy_lbl, style_alpha)
        ((Vr[0] + Vr[1] + Vr[2]) / 3.0, -Vr[3] / np.linalg.norm(Vr[3]), 1.15, r"$\mathbf{J}_2$", -0.22, -0.04, 0.94),
        ((Vr[0] + Vr[3] + Vr[1]) / 3.0, -Vr[2] / np.linalg.norm(Vr[2]), 1.00, r"$\mathbf{J}_3$", -0.20, 0.14, 0.68),
        ((Vr[1] + Vr[2] + Vr[3]) / 3.0, -Vr[0] / np.linalg.norm(Vr[0]), 0.80, r"$\mathbf{J}_4$", 0.22, -0.02, 0.75),
    ]
    for c3, n3, length, lbl, dxl, dyl, alp in other_faces:
        pc = proj(c3)
        pt_end = proj(c3 + length * n3)
        ax.add_patch(FancyArrowPatch(
            tuple(pc), tuple(pt_end),
            arrowstyle="-|>,head_length=4.0,head_width=2.4",
            color=NAVY, linewidth=1.20, alpha=alp, shrinkA=0.0, shrinkB=0.0, zorder=5.2,
        ))
        ax.text(pt_end[0] + dxl, pt_end[1] + dyl, lbl, fontsize=7.4, color=NAVY, alpha=min(1.0, alp + 0.15), ha="center", va="center")

    ax.text(
        8.03, 0.90, r"Coherent face: $A \propto N,\;\;j = N/2$",
        ha="center", va="center", fontsize=7.2, color=NAVY,
    )
    ax.text(
        8.03, 0.45, r"Classical Regge onset at $N_* = 99$",
        ha="center", va="center", fontsize=6.9, color=SLATE,
    )


def make_fig1(data):
    p1 = data["part1_horizon_and_random_walk"]
    p2 = data["part2_volume_ferromagnetic_alignment"]

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.75))
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.082, top=0.935, wspace=0.25, hspace=0.34)

    # Panel (a): Vector geometric schematic (quantum 2-spheres -> aligned tetrahedron)
    _draw_schematic_panel(axes[0, 0])

    # Panel (b): Random-walk collapse vs coherent area additivity
    ax = axes[0, 1]
    _style_ax(ax)
    rw = p1["random_walk_rows"]
    ns = np.array([r["N"] for r in rw], dtype=float)
    a_coh = np.array([r["A_coh"] for r in rw])
    a_unb = np.array([r["unbiased_mean_A"] for r in rw])
    a_sgl = np.array([r["singlet_mean_A"] for r in rw])

    ax.loglog(ns, a_coh, "-o", color=NAVY, ms=4.2, label=r"Coherent aligned ($\propto N^{1.00}$)")
    ax.loglog(ns, a_unb, "-s", color=AMBER, ms=4.0, label=rf"Unbiased $\beta=0$ ($\propto N^{{{p1['unbiased_area_exponent']:.2f}}}$)")
    ax.loglog(ns, a_sgl, "-^", color=CRIMSON, ms=4.2, label=rf"Singlet-glued ($\propto N^{{{p1['singlet_area_exponent']:.2f}}}$)")
    ax.annotate(
        r"$A/A_{\mathrm{coh}} = 0.139$",
        xy=(64, a_sgl[-1]), xytext=(11.5, 1.05),
        fontsize=7.4, color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=CRIMSON, lw=0.55, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.90, connectionstyle="arc3,rad=0.14"),
    )
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Face ribbon count $N$")
    ax.set_ylabel(r"Effective area $\langle\sqrt{j(j+1)}\rangle$")
    ax.set_title("(b) Random-walk collapse vs. coherence", pad=6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.2)

    # Panel (c): First-order Q^2 ferromagnetic alignment transition
    ax = axes[1, 0]
    _style_ax(ax)
    curves = p2["exact_order_curves"]
    mf = p2["mean_field"]
    for N_str, col, ls in [("8", SLATE, ":"), ("16", TEAL, "--"), ("32", NAVY, "-")]:
        ax.plot(curves[N_str]["lam_tilde"], curves[N_str]["mean_x"], ls, color=col, lw=1.7, label=rf"Exact SW $N={N_str}$")
    lt_mf = np.array([50.0, mf["lam_tilde_c"], mf["lam_tilde_c"], 385.0])
    x_mf = np.array([0.0, 0.0, mf["x_c"], mf["x_c"]])
    ax.plot(lt_mf, x_mf, "-", color=CRIMSON, lw=1.9, label=r"Large-$N$ MF ($\tilde{\lambda}_c=299.3$)")
    ax.axvline(mf["lam_tilde_spinodal"], color=AMBER, ls="-.", lw=1.05, alpha=0.85)
    ax.text(
        mf["lam_tilde_spinodal"] - 5, 0.11,
        r"$\tilde{\lambda}_{\mathrm{spin}} = 170.3$",
        ha="right", va="center", fontsize=7.1, color=AMBER,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=AMBER, lw=0.55, alpha=0.95),
    )
    ax.annotate(
        r"$x_c = 0.9995$" + "\n" + r"$K_{\mathrm{eff}}^{\mathrm{MF}} = 8.30$",
        xy=(mf["lam_tilde_c"] + 1.0, 0.44), xytext=(310.0, 0.44),
        ha="left", va="center", fontsize=7.0, color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=CRIMSON, lw=0.55, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.85),
    )
    ax.set_xlim(50, 385)
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel(r"Rescaled volume coupling $\tilde{\lambda} = \beta\lambda_V N^5$")
    ax.set_ylabel(r"Mean face alignment $\langle x \rangle$")
    ax.set_title(r"(c) First-order $\hat{Q}^2$ alignment transition", pad=6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.0)

    # Panel (d): Coherent 1/sqrt(N) angular sharpening & first-principles dihedral crossover
    ax = axes[1, 1]
    _style_ax(ax)
    lsr = p2["coherent_ls_bundling"]
    sl64 = p2["ls_local_slopes_64_128"]
    cs = p2["crossover_scales"]
    n_ls = np.array([r["N"] for r in lsr], dtype=float)
    s_face = np.array([r["sigma_theta_face"] for r in lsr])
    s_tw = np.array([r["sigma_twist"] for r in lsr])
    s_tet = np.array([r["sigma_theta_tet"] for r in lsr])
    n_vol = np.array([r["N"] for r in lsr if r["rel_sigma_vol"] > 1e-6], dtype=float)
    s_vol = np.array([r["rel_sigma_vol"] for r in lsr if r["rel_sigma_vol"] > 1e-6])

    n_on = cs["N_onset_0p25rad"]
    n_cl = cs["N_classical_0p10rad"]
    ax.loglog(n_ls, s_face, "-o", color=NAVY, ms=3.8, label=r"Face normal $\sqrt{2/N}$")
    ax.loglog(n_ls, s_tw, "-s", color=TEAL, ms=3.7, label=rf"Twist $\sigma_{{\mathrm{{twist}}}}$ ($N^{{{sl64['sigma_twist']:.2f}}}$)")
    ax.loglog(n_ls, s_tet, "-^", color=AMBER, ms=4.0, label=rf"Dihedral $\sigma_\theta^{{\mathrm{{tet}}}}$ ($N^{{{sl64['sigma_theta_tet']:.2f}}}$)")
    ax.loglog(n_vol, s_vol, "-d", color=PURPLE, ms=3.7, label=rf"Volume $\sigma_V/\langle V\rangle$ ($N^{{{sl64['rel_sigma_vol']:.2f}}}$)")
    ax.axvspan(n_on, n_cl, color=AMBER, alpha=0.11, label=rf"$\sigma_\theta^{{\mathrm{{tet}}}}\!\in\![0.10,0.25]$ ($N\!\in\![{n_on},{n_cl}]$)")
    ax.axhline(0.10, color=SLATE, ls=":", lw=0.95)
    ax.plot([n_on, n_cl], [cs["sigma_tet_at_N15"], cs["sigma_tet_at_N99"]], "o", color=CRIMSON, ms=4.5, zorder=5)
    ax.text(1.12, 0.116, r"$0.10\;\mathrm{rad}$", fontsize=7.0, color=SLATE)
    ax.set_xlim(0.9, 155)
    ax.set_ylim(1.5e-4, 2.8)
    ax.set_xticks([1, 4, 16, 64, 128])
    ax.set_xticklabels(["1", "4", "16", "64", "128"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Aligned ribbon count $N$ ($j = N/2$)")
    ax.set_ylabel(r"Quantum uncertainty (rad or rel.)")
    ax.set_title(r"(d) Coherent $N^{-1/2}$ sharpening to Regge", pad=6)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC",
              fontsize=6.5, handlelength=1.45, labelspacing=0.24, borderpad=0.28)

    out_pdf = os.path.join(FIG_DIR, "fig1_volume_alignment_transition.pdf")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def make_fig2(data):
    p3 = data["part3_causal_projector_and_graviton"]

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.35))
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.17, top=0.87, wspace=0.31)

    # Panel (a): Causal 21D boost amplitude modulus vs cosine interference nodes (gamma = 0.5)
    ax = axes[0]
    _style_ax(ax)
    g05 = [g for g in p3["proper_vertex_by_gamma"] if abs(g["gamma"] - 0.5) < 1e-9][0]
    lams = np.array(g05["lams_sample"], dtype=float)
    abs_unproj = np.abs(np.array(g05["Re_y_unproj"], dtype=float))
    ax.plot(lams, g05["Abs_y_proper"], "-", color=NAVY, lw=2.0, label=r"$|A_{\mathrm{proper}}|/|C_{21}|$ ($\to 1$)")
    ax.plot(lams, abs_unproj, "-", color=CRIMSON, lw=1.45, alpha=0.90, label=r"$|A_{\mathrm{unproj}}|/(2|C_{21}|)$ ($|\cos|$)")
    ax.fill_between(lams, 0.0, abs_unproj, color=CRIMSON, alpha=0.08)
    ax.plot(lams, g05["Im_y_proper"], "--", color=TEAL, lw=1.25, label=r"$\mathrm{Im}\,A_{\mathrm{proper}}/|C_{21}|$")
    ax.axhline(0.0, color=SLATE, ls=":", lw=0.75, alpha=0.7)
    sb_res = p3["parameter_free_hard_Pi_Q"]["single_branch_convergence"][-1]["pure_one_branch_rel_resid"]
    sb_exp = int(np.floor(np.log10(sb_res)))
    sb_man = sb_res / (10.0 ** sb_exp)
    ax.text(
        30.6, -1.32,
        rf"Ord-6 1-branch: ${sb_man:.1f}\times 10^{{{sb_exp}}}$",
        ha="right", va="bottom", fontsize=6.7, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=NAVY, lw=0.55, alpha=0.94),
    )
    ax.set_xlim(2, 31)
    ax.set_ylim(-1.42, 1.82)
    ax.set_xlabel(r"Spin scale $\lambda$ ($\gamma = 0.5$, 21D sector)")
    ax.set_ylabel(r"Normalized amplitude $\sqrt{\lambda}\,A / |C_{21}|$")
    ax.set_title(r"(a) Causal $e^{+iS}$ saddle vs. cosine", pad=6)
    ax.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.94, edgecolor="#CCCCCC",
              fontsize=6.2, handlelength=1.45, labelspacing=0.22, borderpad=0.26)

    # Panel (b): 13-order graviton mass suppression under dynamical intertwiners
    ax = axes[1]
    _style_ax(ax)
    p42 = p3["pachner_42"]
    p51 = p3["pachner_51"]
    cats = [
        r"$4\!\to\!2$" + "\nMetric",
        r"$4\!\to\!2$" + "\nNon-met\n(min)",
        r"$5\!\to\!1$" + "\nDiffeo\n(max)",
        r"$5\!\to\!1$" + "\nMetric",
        r"$5\!\to\!1$" + "\nNon-met\n(min)",
    ]
    x_pos = np.arange(len(cats))
    frz_vals = [
        abs(p42["frozen_Re"]),
        min(p42["non_metric_frz_Re"]),
        max(p51["diff_4D_frz_Re"]),
        abs(p51["metric_1D_frz_Re"]),
        min(p51["non_metric_5D_frz_Re"]),
    ]
    dyn_vals = [
        abs(p42["dynamic_Re"]),
        min(p42["non_metric_dyn_Re"]),
        max(abs(v) for v in p51["diff_4D_dyn_Re"]),
        abs(p51["metric_1D_dyn_Re"]),
        min(p51["non_metric_5D_dyn_Re"]),
    ]
    w = 0.34
    ax.bar(x_pos - w / 2, frz_vals, width=w, color=CRIMSON, alpha=0.86, edgecolor="black", lw=0.5, label="Frozen intertwiners")
    ax.bar(x_pos + w / 2, dyn_vals, width=w, color=TEAL, alpha=0.92, edgecolor="black", lw=0.5, label="Dynamic intertwiners")
    ax.set_yscale("log")
    ax.set_ylim(1e-14, 2e6)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats, fontsize=6.6)
    ax.set_ylabel(r"Real damping mass $|\mathrm{Re}\,M_{II}|$")
    ax.set_title(r"(b) $10^{13}\times$ spurious mass suppression", pad=6)
    ax.annotate(
        r"$5.6\!\times\!10^{13}\times$",
        xy=(0 + w / 2, dyn_vals[0] * 1.6), xytext=(0.24, 2.2e3),
        ha="center", fontsize=6.4, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=NAVY, lw=0.5, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.85, connectionstyle="arc3,rad=0.0"),
    )
    ax.annotate(
        r"$9.9\!\times\!10^{13}\times$",
        xy=(3 + w / 2, dyn_vals[3] * 1.8), xytext=(3.24, 2.2e3),
        ha="center", fontsize=6.4, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=NAVY, lw=0.5, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.85, connectionstyle="arc3,rad=0.0"),
    )
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, edgecolor="#CCCCCC",
              fontsize=6.4, columnspacing=0.85, borderpad=0.25)

    # Panel (c): 1D Gaussian chain block-doubling RG flow (first-principles parameters only)
    ax = axes[2]
    _style_ax(ax)
    rg = p3["rg_chain_1D"]
    Ls = np.array([r["L"] for r in rg["dynamic_pure"]], dtype=float)
    ax.loglog(Ls, [r["G_ratio"] for r in rg["dynamic_pure"]], "-o", color=NAVY, ms=4.2, label=r"Dynamic massless ($m=0$, $\xi=\infty$)")
    ax.loglog(Ls, [max(1e-12, r["G_ratio"]) for r in rg["frozen_scaled"]], "-^", color=AMBER, ms=4.0, label=rf"Frozen scaled ($\xi={rg['xi_scaled']:.2f}$)")
    raw_L = [r["L"] for r in rg["frozen_raw"] if r["G_ratio"] > 1e-12]
    raw_G = [r["G_ratio"] for r in rg["frozen_raw"] if r["G_ratio"] > 1e-12]
    ax.loglog(raw_L, raw_G, "-d", color=CRIMSON, ms=4.0, label=rf"Frozen raw ($\xi={rg['xi_raw']:.2f}$)")
    ax.set_xlim(0.9, 75)
    ax.set_ylim(1e-7, 3.2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Block-doubling length $L$ (simplices)")
    ax.set_ylabel(r"Normalized coupling $|G_{\mathrm{eff}}(L)/G_0|$")
    ax.set_title("(c) Screening vs. shift-symmetric flow", pad=6)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC",
              fontsize=6.3, handlelength=1.45, labelspacing=0.24, borderpad=0.28)

    out_pdf = os.path.join(FIG_DIR, "fig2_causal_projector_and_graviton_mass.pdf")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def make_fig3(data):
    p3 = data["part3_causal_projector_and_graviton"]
    p4 = data["part4_continuum_regge_and_schlafli"]

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.35))
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.17, top=0.87, wspace=0.31)

    # Panel (a): Exact 1/L^2 tensor graviton propagator + Schlafli residual box
    ax = axes[0]
    _style_ax(ax)
    pr = p3["propagator_1overL2"]
    L_eff = np.array(pr["L_eff"], dtype=float)
    s2 = np.array(pr["spin2_abs_rc"])
    f_rc = np.array(pr["frob_rc"])
    f_nf = np.array(pr["frob_nf"])
    ax.loglog(L_eff, s2, "-o", color=NAVY, ms=4.2, label=r"Spin-2 EPRL (Regge-coh.)")
    ax.loglog(L_eff, f_rc, "--s", color=TEAL, ms=3.6, label=r"$\|G_{\mathrm{EPRL}}\|_F$ (Regge-coh.)")
    ax.loglog(L_eff, f_nf, ":^", color=CRIMSON, ms=3.8, label=r"$\|G_{\mathrm{EPRL}}\|_F$ (fixed normals)")
    L_ref = np.array([2.4, 13.5])
    ax.loglog(L_ref, s2[0] * (L_ref / 2.0) ** (-2.0) * 0.58, "-", color=SLATE, lw=0.95, alpha=0.80)
    ax.text(3.3, 0.0085, r"$\propto L^{-2.000}$", fontsize=7.2, color=SLATE, rotation=-27)
    ax.text(
        0.04, 0.055,
        r"4D Schl$\ddot{\mathrm{a}}$fli $\|A^T J_{\Theta,\ell}\|/(\|A\|\|J_{\Theta,\ell}\|)$:" + "\n"
        + r"Lor. $\leq 1.4\times 10^{-16}$, $K\!=\!4$: $1.2\times 10^{-15}$",
        transform=ax.transAxes, fontsize=5.8, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=NAVY, lw=0.55, alpha=0.95),
    )
    ax.set_xticks([2, 4, 8, 16])
    ax.set_xticklabels(["2", "4", "8", "16"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(9e-4, 0.90)
    ax.set_xlabel(r"Simplex length scale $L = \sqrt{\lambda}$ ($\gamma_0$)")
    ax.set_ylabel(r"Graviton propagator amplitude")
    ax.set_title(r"(a) $1/L^2$ propagator & Schl$\ddot{\mathrm{a}}$fli check", pad=6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.4)

    # Panel (b): Nonlinear 4D Schwarzschild Regge O(a^2) radial mesh refinement
    ax = axes[1]
    _style_ax(ax)
    sw = p4["schwarzschild_regge"]
    ar = sw["asymptotic_rows"]
    Ns = np.array([r["N_ext"] for r in ar], dtype=float)
    ax.loglog(Ns, [r["c1_rel_err"] for r in ar], "-o", color=NAVY, ms=4.2, label=rf"1PN $c_1\!\to\!4$ (slope {sw['slope_c1']:.3f})")
    ax.loglog(Ns, [r["c2_rel_err"] for r in ar], "-s", color=CRIMSON, ms=4.0, label=rf"2PN $c_2\!\to\!15\pi/4$ (slope {sw['slope_c2']:.3f})")
    ax.loglog(Ns, [r["perih_rel_err"] for r in ar], "--^", color=TEAL, ms=4.0, label=rf"Perihelion (slope {sw['slope_perih']:.3f})")
    N_ref = np.array([75.0, 440.0])
    ax.loglog(N_ref, 45.0 * (N_ref ** (-2.0)), ":", color=SLATE, lw=1.0, label=r"$O(N_{\mathrm{ext}}^{-2})$ reference")
    ax.set_xticks([64, 128, 256, 512])
    ax.set_xticklabels(["64", "128", "256", "512"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Radial shell count $N_{\mathrm{ext}}$")
    ax.set_ylabel(r"Relative error vs. exact GR")
    ax.set_title(r"(b) Nonlinear 4D Schwarzschild $O(a^2)$", pad=6)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.4)

    # Panel (c): Euclidean Kuhn T^4 cubic 3-graviton vertex convergence
    ax = axes[2]
    _style_ax(ax)
    cub = p4["kuhn_T4_cubic_graviton"]
    for key, lbl, col, mk in [
        ("Triple_I_DiagTT", "Triple I (Diag. TT)", NAVY, "o"),
        ("Triple_II_ShearTT", "Triple II (Shear TT)", TEAL, "s"),
        ("Triple_III_Full3D", "Triple III (3D TT)", CRIMSON, "^"),
    ]:
        rows = cub[key]["rows"]
        a_v = np.array([r["a"] for r in rows])
        e_v = np.array([r["rel_err"] for r in rows])
        ax.loglog(a_v, e_v, f"-{mk}", color=col, ms=4.0, label=rf"{lbl} (sl. {cub[key]['slope_V3']:.2f})")
    a_ref = np.array([0.28, 1.4])
    ax.loglog(a_ref, 0.14 * (a_ref ** 2), ":", color=SLATE, lw=1.0, label=r"$O(a^2)$ reference")
    ax.set_xticks([0.25, 0.5, 1.0, 1.5])
    ax.set_xticklabels(["0.25", "0.5", "1.0", "1.5"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(8e-3, 2.8)
    ax.set_xlabel(r"Kuhn lattice spacing $a = 2\pi / N_{\mathrm{side}}$")
    ax.set_ylabel(r"Relative error $|V_3^{\mathrm{Regge}} - V_3^{\mathrm{EH}}| / |V_3^{\mathrm{EH}}|$")
    ax.set_title(r"(c) Euclidean Kuhn $T^4$ cubic 3-graviton", pad=6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC",
              fontsize=6.3, handlelength=1.45, labelspacing=0.24)

    out_pdf = os.path.join(FIG_DIR, "fig3_continuum_4d_regge_convergence.pdf")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def main():
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)


if __name__ == "__main__":
    main()
