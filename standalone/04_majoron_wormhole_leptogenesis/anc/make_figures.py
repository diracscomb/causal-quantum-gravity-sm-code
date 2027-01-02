#!/usr/bin/env python3
"""
make_figures.py
================================================================================
Generates the three publication-grade white-background vector PDF figures for:
  "Majoron Dark Matter and Leptogenesis from Higgs Vacuum Stability"
  (Dillon Berger)

Reads directly from anc/majoron_results.json (zero hardcoded mock data, zero
external repository dependencies, 100% native Computer Modern typography).
"""

import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import ListedColormap
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ANC_DIR = Path(__file__).resolve().parent
PROJ_DIR = ANC_DIR.parent
FIG_DIR = PROJ_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DATA = json.loads((ANC_DIR / "majoron_results.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8.6,
    "axes.titlesize": 9.0,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 6.6,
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


def _kappa_quartic(n, ls_val):
    if ls_val <= 1.0e-14:
        return float(n)
    n2_4pi4 = (n * n) / (4.0 * (math.pi ** 4))
    lo, hi = 0.0, math.sqrt(n2_4pi4) * 1.1 + 1e-10
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if ls_val * (mid ** 3) + mid * mid > n2_4pi4:
            hi = mid
        else:
            lo = mid
    x = ls_val * 0.5 * (lo + hi)
    return float(n * (1.0 + 0.75 * x) / math.sqrt(1.0 + x))


def _S_master(n, f_sig_GeV, ls_eff):
    L_eff = math.log((math.sqrt(3.0 * math.pi) / 4.0) * (1.22089e19 / f_sig_GeV))
    return _kappa_quartic(n, ls_eff) * L_eff


def make_fig1():
    """Fig. 1: Two-loop Higgs stability running (SM, TZ, MPP, HP, all-scales) and TZ-slice phase plane."""
    p1 = DATA["part1_rge"]
    sm = p1["sm_plot"]
    tz = p1["bench_TZ"]
    tz_s = p1["bench_TZ_allpos_1711"]
    mpp = p1["bench_MPP"]
    hp = p1["bench_HP"]
    pd = p1["phase_diagram"]

    fig = plt.figure(figsize=(11.0, 4.35))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.0], wspace=0.27)

    # --- Panel (a): Two-loop running of lambda_H(mu) at PDG 2024 m_H = 125.20 GeV ---
    ax = fig.add_subplot(gs[0, 0])
    lmu_sm = np.array(sm["log10_mu"])
    ax.axhspan(-0.025, 0.0, color="#FEE2E2", alpha=0.52, zorder=0)
    ax.axhline(0.0, color=C_SLATE, ls="-", lw=0.85, zorder=1)

    ax.fill_between(lmu_sm, sm["lam_mt_hi"], sm["lam_mt_lo"], color=C_CRIMSON, alpha=0.18, zorder=1,
                    label=r"Pure SM ($m_t \pm 1\sigma$)")
    ax.plot(lmu_sm, sm["lam_cent"], color=C_CRIMSON, ls="--", lw=1.45, zorder=3,
            label=r"Pure SM (PDG 2024 central)")

    ax.plot(tz["traj"]["log10_mu"], tz["traj"]["lam_H"], color=C_NAVY, lw=1.85, zorder=4,
            label=r"TZ ($\lambda_i(M_P)=0^+$, $y_{M3}=1$)")
    ax.plot(mpp["traj"]["log10_mu"], mpp["traj"]["lam_H"], color=C_PURPLE, lw=1.60, zorder=4,
            label=r"MPP (Higgs-MPP, $\lambda_\sigma(M_P)=0$)")
    ax.plot(hp["traj"]["log10_mu"], hp["traj"]["lam_H"], color=C_TEAL, lw=1.60, zorder=4,
            label=r"HP ($\lambda_\sigma=0.45$, $\lambda_p=0.25$)")
    ax.plot(tz_s["traj"]["log10_mu"], tz_s["traj"]["lam_H"], color=C_BLUE, ls="-.", lw=1.35, zorder=4,
            label=r"TZ all-scales ($m_t=171.10\,\mathrm{GeV}$)")

    lm_inst = p1["pure_sm"]["central"]["log10_Lambda_inst"]
    lm_rho_mpp = math.log10(mpp["m_rho_GeV"])
    lm_rho_tz = math.log10(tz["m_rho_GeV"])
    ax.axvline(lm_inst, color=C_CRIMSON, ls=":", lw=0.9, alpha=0.75)
    ax.axvline(lm_rho_mpp, color=C_PURPLE, ls=":", lw=0.85, alpha=0.70)
    ax.axvline(lm_rho_tz, color=C_NAVY, ls=":", lw=0.90, alpha=0.75)
    ax.text(lm_inst - 0.16, 0.045, r"$\Lambda_{\mathrm{inst}}$", color=C_CRIMSON, ha="right", va="center", fontsize=7.1)
    ax.text(lm_rho_mpp - 0.15, 0.045, r"$m_{\rho_\sigma}^{\mathrm{MPP}}$", color=C_PURPLE, ha="right", va="center", fontsize=6.8)
    ax.text(lm_rho_tz + 0.15, 0.045, r"$m_{\rho_\sigma}^{\mathrm{TZ}}$", color=C_NAVY, ha="left", va="center", fontsize=6.9)

    ax_in = inset_axes(ax, width="46%", height="40%", loc="upper right",
                       bbox_to_anchor=(-0.02, -0.07, 1.0, 1.0), bbox_transform=ax.transAxes)
    ax_in.axhspan(-0.02, 0.0, color="#FEE2E2", alpha=0.55, zorder=0)
    ax_in.axhline(0.0, color=C_SLATE, lw=0.7)
    ax_in.plot(lmu_sm, sm["lam_cent"], color=C_CRIMSON, ls="--", lw=1.10)
    ax_in.plot(tz["traj"]["log10_mu"], tz["traj"]["lam_H"], color=C_NAVY, lw=1.40)
    ax_in.plot(mpp["traj"]["log10_mu"], mpp["traj"]["lam_H"], color=C_PURPLE, lw=1.20)
    ax_in.plot(hp["traj"]["log10_mu"], hp["traj"]["lam_H"], color=C_TEAL, lw=1.25)
    ax_in.plot(tz_s["traj"]["log10_mu"], tz_s["traj"]["lam_H"], color=C_BLUE, ls="-.", lw=1.05)
    ax_in.set_xlim(9.5, 19.2)
    ax_in.set_ylim(-0.016, 0.032)
    ax_in.set_xticks([10, 14, 18])
    ax_in.set_yticks([-0.01, 0.0, 0.02])
    ax_in.tick_params(labelsize=6.4)
    ax_in.set_title(r"Threshold jump $\Delta\lambda_{\mathrm{th}}$", fontsize=6.5, pad=2.5)
    ax_in.grid(True, ls=":", lw=0.35, alpha=0.5)

    ax.set_xlim(2.2, 19.3)
    ax.set_ylim(-0.022, 0.132)
    ax.set_xlabel(r"Renormalization scale $\log_{10}(\mu / \mathrm{GeV})$")
    ax.set_ylabel(r"Higgs quartic coupling $\lambda_H(\mu)$")
    ax.set_title(r"(a) Two-loop Higgs stability (seesaw-consistent)", pad=5)
    ax.grid(True, ls=":", lw=0.45, alpha=0.55)
    ax.legend(loc="lower left", fontsize=5.95, labelspacing=0.22, frameon=True, framealpha=0.95, edgecolor="#CBD5E0")

    # --- Panel (b): Unified 2D (lambda_p, lambda_sigma) phase plane on the TZ seesaw slice ---
    ax = fig.add_subplot(gs[0, 1])
    lp_g = np.array(pd["lp_grid"])
    ls_g = np.array(pd["ls_grid"])
    Z = np.array(pd["status_grid"])
    cmap = ListedColormap(["#D1FAE5", "#FEE2E2", "#FEF3C7", "#E2E8F0"])
    ax.pcolormesh(lp_g, ls_g, Z, cmap=cmap, vmin=-0.5, vmax=3.5, shading="nearest", zorder=0)

    ls_b = np.array(pd["ls_bnd"])
    lp_c = np.array(pd["lp_bnd_cent"])
    lp_lo = np.array(pd["lp_bnd_lo"])
    lp_hi = np.array(pd["lp_bnd_hi"])
    mask_c = np.isfinite(lp_c)
    ax.plot(lp_c[mask_c], ls_b[mask_c], color=C_NAVY, lw=1.6, zorder=4, label=r"$\lambda_H(M_P)=0$ ($m_t=172.57$)")
    mask_lh = np.isfinite(lp_lo) & np.isfinite(lp_hi)
    ax.fill_betweenx(ls_b[mask_lh], lp_lo[mask_lh], lp_hi[mask_lh], color=C_NAVY, alpha=0.18, zorder=3,
                     label=r"$m_t \pm 1\sigma$ ($\pm 0.29\,\mathrm{GeV}$)")

    lp_ls = np.array(pd["lp_ls_bnd"])
    ls_z = np.array(pd["ls_zero_bnd"])
    mask_ls = np.isfinite(ls_z)
    ax.plot(lp_ls[mask_ls], ls_z[mask_ls], color=C_AMBER, ls="--", lw=1.25, zorder=4, label=r"$\lambda_\sigma(M_P)=0$")

    ax.scatter([tz["lam_p_mrho"]], [tz["lam_s_mrho"]], marker="*", s=115, color=C_NAVY,
               edgecolor="white", lw=0.6, zorder=6, label=r"TZ ($\lambda_i(M_P)=0^+$)")
    ax.scatter([hp["lam_p_mrho"]], [hp["lam_s_mrho"]], marker="s", s=48, color=C_TEAL,
               edgecolor="white", lw=0.6, zorder=6, label=r"HP ($\lambda_\sigma=0.45$, $\lambda_p=0.25$)")

    ax.text(0.072, 0.39, r"$\lambda_H(M_P)<0$" "\n" "(UV unstable)", color=C_CRIMSON, fontsize=7.0, ha="center", va="center", rotation=78)
    ax.text(0.26, 0.088, r"$\lambda_\sigma(\mu)<0$ ($y_{M3}$ box)", color=C_AMBER, fontsize=7.0, ha="center", va="center")
    ax.annotate(r"Landau pole ($\lambda_i > 4\pi$)", xy=(0.69, 0.625), xytext=(0.48, 0.590),
                color=C_SLATE, fontsize=6.9, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.85))
    ax.text(0.46, 0.36, "UV-stable\n& perturbative\n" + r"($\mu \leq M_P$)", color="#065F46", fontsize=7.4, ha="center", va="center")

    ax.set_xlim(0.02, 0.74)
    ax.set_ylim(0.05, 0.66)
    ax.set_xlabel(r"Higgs portal coupling $\lambda_p(m_{\rho_\sigma})$")
    ax.set_ylabel(r"Singlet quartic coupling $\lambda_\sigma(m_{\rho_\sigma})$")
    ax.set_title(r"(b) TZ seesaw slice ($f_\sigma = 2.01 \times 10^{14}\,\mathrm{GeV}$)", pad=5)
    ax.grid(True, ls=":", lw=0.4, alpha=0.45)
    ax.legend(loc="lower right", fontsize=6.0, labelspacing=0.24, frameon=True, framealpha=0.95, edgecolor="#CBD5E0")

    out_pdf = FIG_DIR / "fig1_higgs_stability_f_sigma.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def make_fig2():
    """Fig. 2: RG-improved wormholes vs master formula & DM band, smooth profiles, wakeup, and bounds."""
    p2_rg = DATA["part2_wormholes"]["rg"]
    p3 = DATA["part3_majoron"]

    fig = plt.figure(figsize=(11.2, 6.85))
    gs = GridSpec(2, 2, figure=fig, wspace=0.38, hspace=0.38)

    # --- Panel (a): RG-improved S_half(n) vs zero-parameter master formula, DM band, and curvatures ---
    ax = fig.add_subplot(gs[0, 0])
    ax_r = ax.twinx()

    n_vals = np.array([r["n"] for r in p2_rg["TZ"]["rows"]])
    S_tz = np.array([r["S_half"] for r in p2_rg["TZ"]["rows"]])
    S_mpp = np.array([r["S_half"] for r in p2_rg["MPP"]["rows"]])
    S_hp = np.array([r["S_half"] for r in p2_rg["HP"]["rows"]])
    R_hp = np.array([r["abs_R0_MP2"] for r in p2_rg["HP"]["rows"]])
    K_hp = np.array([r["sqrtK0_MP2"] for r in p2_rg["HP"]["rows"]])
    R_tz = np.array([r["abs_R0_MP2"] for r in p2_rg["TZ"]["rows"]])

    S_dm_tz_MP = np.array([r["S_inst_MP"] for r in p3["bench_TZ"]["charge_scan"]])
    S_dm_tz_MPl = np.array([r["S_inst_MPl"] for r in p3["bench_TZ"]["charge_scan"]])
    S_dm_mpp_MP = np.array([r["S_inst_MP"] for r in p3["bench_MPP"]["charge_scan"]])

    # Zero-parameter master formula evaluated at sparse marker points to show <= 0.38% match
    n_sp = np.array([1, 5, 10, 14, 17, 21, 25])
    Sm_tz = np.array([_S_master(int(n), p2_rg["TZ"]["f_sigma_GeV"], p2_rg["TZ"]["ls_avg"]) for n in n_sp])
    Sm_mpp = np.array([_S_master(int(n), p2_rg["MPP"]["f_sigma_GeV"], p2_rg["MPP"]["ls_avg"]) for n in n_sp])
    Sm_hp = np.array([_S_master(int(n), p2_rg["HP"]["f_sigma_GeV"], p2_rg["HP"]["ls_avg"]) for n in n_sp])

    ax.fill_between(n_vals, S_dm_tz_MPl, S_dm_tz_MP, color=C_AMBER, alpha=0.22, zorder=1,
                    label=r"DM $S_{\mathrm{inst}}$ TZ ($\bar{M}_{\mathrm{Pl}}^4$ to $M_P^4$)")
    ax.plot(n_vals, S_dm_tz_MP, color=C_AMBER, ls="--", lw=1.25, zorder=2)
    ax.plot(n_vals, S_dm_mpp_MP, color=C_PURPLE, ls=":", lw=1.15, alpha=0.85, zorder=2,
            label=r"DM $S_{\mathrm{inst}}$ MPP ($M_P^4$)")

    ax.plot(n_vals, S_mpp, "-", color=C_PURPLE, lw=1.55, zorder=4, label=r"$S_{\mathrm{half}}^{\mathrm{RG}}$ (MPP)")
    ax.plot(n_vals, S_hp, "-", color=C_TEAL, lw=1.55, zorder=4, label=r"$S_{\mathrm{half}}^{\mathrm{RG}}$ (HP)")
    ax.plot(n_vals, S_tz, "-", color=C_NAVY, lw=1.65, zorder=4, label=r"$S_{\mathrm{half}}^{\mathrm{RG}}$ (TZ)")
    ax.scatter(n_sp, Sm_mpp, marker="o", s=16, facecolors="white", edgecolors=C_PURPLE, lw=0.9, zorder=5)
    ax.scatter(n_sp, Sm_hp, marker="s", s=15, facecolors="white", edgecolors=C_TEAL, lw=0.9, zorder=5)
    ax.scatter(n_sp, Sm_tz, marker="^", s=18, facecolors="white", edgecolors=C_NAVY, lw=0.9, zorder=5,
               label=r"Master formula (zero-param)")

    ax_r.semilogy(n_vals, R_hp, color=C_CRIMSON, ls="-", lw=1.25, alpha=0.85, zorder=3,
                  label=r"$|R(0)|/M_P^2$ (HP)")
    ax_r.semilogy(n_vals, K_hp, color=C_CRIMSON, ls="--", lw=1.05, alpha=0.72, zorder=3,
                  label=r"$\sqrt{K(0)}/M_P^2$ (HP)")
    ax_r.semilogy(n_vals, R_tz, color=C_SLATE, ls="-.", lw=1.10, alpha=0.82, zorder=3,
                  label=r"$|R(0)|/M_P^2$ (TZ/MPP)")
    ax_r.axhline(1.0, color=C_CRIMSON, ls=":", lw=0.95, zorder=2)

    ax.axvspan(1, 12.5, color="#FEE2E2", alpha=0.28, zorder=0)
    ax.annotate(r"$n_* = 14$ (MPP), $15$ (HP), $17$ (TZ)",
                xy=(15.5, 180.0), xytext=(15.2, 290.0), color=C_NAVY, fontsize=6.1, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.23", fc="white", ec="#CBD5E0", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.82, shrinkA=2, shrinkB=4), zorder=6)

    ax.set_xlim(1, 25)
    ax.set_ylim(0, 345)
    ax_r.set_ylim(0.25, 85.0)
    ax.set_xlabel(r"Wormhole flux charge $n$ ($\Delta(B-L) = 2n$)")
    ax.set_ylabel(r"RG-improved half-action $S_{\mathrm{half}}^{\mathrm{RG}}$")
    ax_r.set_ylabel(r"Throat curvature ($M_P^2$ units)", color=C_CRIMSON)
    ax_r.tick_params(axis="y", colors=C_CRIMSON)
    ax.set_title(r"(a) RG-improved wormholes vs. master formula & DM", pad=5)
    ax.grid(True, ls=":", lw=0.45, alpha=0.55)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    leg_a = ax_r.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=4.95, labelspacing=0.15,
                        frameon=True, framealpha=0.96, edgecolor="#CBD5E0")
    leg_a.set_zorder(10)

    # --- Panel (b): Dense smooth RG-improved radial profiles rho(tau) and a(tau) (HP, n=1 & n_*=15) ---
    ax = fig.add_subplot(gs[0, 1])
    ax_r = ax.twinx()
    pr1 = p2_rg["HP"]["rows"][0]["profile"]
    pr15 = p2_rg["HP"]["rows"][14]["profile"]
    f_hat_hp = p2_rg["HP"]["f_sigma_GeV"] / 2.43532e18

    tau1 = np.array(pr1["tau_lP"])
    tau15 = np.array(pr15["tau_lP"])

    ax.loglog(tau1, pr1["rho_MPl"], color=C_CRIMSON, lw=1.6, label=r"$\rho(\tau)/\bar{M}_{\mathrm{Pl}}$ ($n=1$)")
    ax.loglog(tau15, pr15["rho_MPl"], color=C_NAVY, lw=1.75, label=r"$\rho(\tau)/\bar{M}_{\mathrm{Pl}}$ ($n_*=15$)")
    ax.axhline(f_hat_hp, color=C_SLATE, ls=":", lw=0.95, label=r"Vacuum $f_\sigma/\bar{M}_{\mathrm{Pl}}$ (TZ/HP)")

    ax_r.loglog(tau1, pr1["a_lP"], color=C_CRIMSON, ls="--", lw=1.2, alpha=0.8, label=r"$a(\tau)/\ell_P$ ($n=1$)")
    ax_r.loglog(tau15, pr15["a_lP"], color=C_TEAL, ls="--", lw=1.35, alpha=0.9, label=r"$a(\tau)/\ell_P$ ($n_*=15$)")

    ax.text(2.0e-2, 2.35, r"Throat $\rho_0 \simeq 1.63$ to $1.90\,\bar{M}_{\mathrm{Pl}}$", fontsize=6.6, color=C_NAVY)
    ax.text(3.4e5, 6.2e-5, r"Asymptotic $\rho \to f_\sigma$", fontsize=6.5, color=C_SLATE, ha="right", va="top")

    ax.set_xlim(1.0e-2, 4.0e5)
    ax.set_ylim(3.0e-5, 5.0)
    ax_r.set_ylim(0.05, 1.0e6)
    ax.set_xlabel(r"Euclidean proper distance $\tau / \ell_P$")
    ax.set_ylabel(r"Radial field $\rho(\tau) / \bar{M}_{\mathrm{Pl}}$")
    ax_r.set_ylabel(r"Scale factor $a(\tau) / \ell_P$", color=C_TEAL)
    ax_r.tick_params(axis="y", colors=C_TEAL)
    ax.set_title(r"(b) RG-improved wormhole profiles (Bench. HP)", pad=5)
    ax.grid(True, which="major", ls=":", lw=0.45, alpha=0.55)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax_r.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=5.6, labelspacing=0.19,
                frameon=True, framealpha=0.96, edgecolor="#CBD5E0")

    # --- Panel (c): Smooth Klein-Gordon wakeup w_theta: -1 -> 0 + anharmonic inset ---
    ax = fig.add_subplot(gs[1, 0])
    ax_r = ax.twinx()
    pend = p3["pendulum"]
    u_c = np.array(pend["curve_u"])
    w_c = np.array(pend["curve_w"])
    inv_c = np.array(pend["curve_a3rho"])

    ax.axhline(0.0, color=C_SLATE, ls="--", lw=0.85, zorder=1)
    ax.semilogx(u_c, w_c, color=C_NAVY, lw=1.2, alpha=0.85, zorder=3)
    ax_r.semilogx(u_c, inv_c, color=C_TEAL, lw=1.6, zorder=4)

    ax.axvline(0.5, color=C_AMBER, ls=":", lw=0.95)
    ax.text(0.42, -0.35, r"$3H \approx m_\theta$", color=C_AMBER, fontsize=6.7, ha="right")
    ax.text(0.008, -0.78, r"Frozen $w_\theta \approx -1$", color=C_NAVY, fontsize=6.6)
    ax.text(16.0, -0.82, rf"$\langle w_\theta \rangle = {pend['w_avg']:+.4f}$", color=C_NAVY, fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E0", alpha=0.92))

    ax_in = inset_axes(ax, width="39%", height="34%", loc="upper left",
                       bbox_to_anchor=(0.05, 0.01, 1.0, 1.0), bbox_transform=ax.transAxes)
    th_s = [r["theta_0"] for r in p3["theta_scan"]]
    fa_s = [r["f_anh"] for r in p3["theta_scan"]]
    ax_in.plot(th_s, fa_s, "o-", ms=2.4, color=C_PURPLE, lw=1.35)
    ax_in.set_xlim(0.0, 3.1)
    ax_in.set_ylim(0.8, 4.6)
    ax_in.set_xticks([0, 1, 2, 3])
    ax_in.set_yticks([1, 2, 4])
    ax_in.tick_params(labelsize=6.0, pad=1.5)
    ax_in.set_xlabel(r"$\tilde{\theta}_0$ (rad)", fontsize=6.1, labelpad=1.5)
    ax_in.set_ylabel(r"$f_{\mathrm{anh}}$", fontsize=6.2, labelpad=1.5)
    ax_in.grid(True, ls=":", lw=0.35, alpha=0.5)

    ax.set_xlim(0.005, 160.0)
    ax.set_ylim(-1.12, 1.15)
    ax_r.set_ylim(0.0, 0.60)
    ax.set_xlabel(r"Dimensionless time $u = m_\theta t$ (radiation domination)")
    ax.set_ylabel(r"Equation of state $w_\theta = P_\theta / \rho_\theta$", color=C_NAVY)
    ax_r.set_ylabel(r"Comoving density $u^{3/2} \rho_\theta / (m_\theta^2 f_{\mathrm{eff}}^2)$", color=C_TEAL)
    ax_r.tick_params(axis="y", colors=C_TEAL)
    ax.set_title(r"(c) Nonlinear Klein-Gordon wakeup ($w_\theta: -1 \to 0$)", pad=5)
    ax.grid(True, which="major", ls=":", lw=0.45, alpha=0.5)

    # --- Panel (d): Global Majoron (m_theta, f_eff) & CMB r_max map ---
    ax = fig.add_subplot(gs[1, 1])
    ax_r = ax.twinx()
    gs_d = p3["global_scan"]
    m_sc = np.array(gs_d["m_eV"])
    f_10 = np.array(gs_d["f_th10_GeV"])
    f_03 = np.array(gs_d["f_th03_GeV"])
    f_25 = np.array(gs_d["f_th25_GeV"])
    r_10 = np.array(gs_d["r_th10"])

    ax.axvspan(1.0e-22, 2.0e-20, color="#FEE2E2", alpha=0.60, zorder=0)
    ax.axvspan(2.5e-13, 2.0e-11, color="#EDE9FE", alpha=0.68, zorder=0)
    ax.axvspan(1.0e-19, 3.0e-17, color="#EDE9FE", alpha=0.45, zorder=0)

    ax.fill_between(m_sc, f_25, f_03, color=C_BLUE, alpha=0.20, zorder=1,
                    label=r"$\Omega_\theta h^2 = 0.12$ ($\tilde{\theta}_0 \in [0.3, 2.5]$)")
    ax.loglog(m_sc, f_10, color=C_NAVY, lw=1.75, zorder=4, label=r"$f_{\mathrm{eff}}(m_\theta)$ ($\tilde{\theta}_0 = 1.0$)")
    ax_r.loglog(m_sc, r_10, color=C_AMBER, ls="--", lw=1.5, zorder=3, label=r"Isocurvature ceiling $r_{\max}$")
    ax_r.axhline(1.0e-3, color=C_AMBER, ls=":", lw=1.0, zorder=2)

    ns_tz = p3["bench_TZ"]["n_star"]
    ns_mpp = p3["bench_MPP"]["n_star"]
    ns_hp = p3["bench_HP"]["n_star"]
    n1_tz = p3["bench_TZ"]["n1_ref"]

    ax.scatter([ns_tz["m_theta_eV"]], [ns_tz["f_eff_GeV"]], marker="*", s=125, color=C_NAVY,
               edgecolor="white", lw=0.6, zorder=7, label=r"TZ ($n_*=17$, $5.6\,\mu\mathrm{eV}$)")
    ax.scatter([ns_hp["m_theta_eV"]], [ns_hp["f_eff_GeV"]], marker="s", s=44, color=C_TEAL,
               edgecolor="white", lw=0.6, zorder=6, label=r"HP ($n_*=15$, $3.4\,\mu\mathrm{eV}$)")
    ax.scatter([ns_mpp["m_theta_eV"]], [ns_mpp["f_eff_GeV"]], marker="^", s=58, color=C_PURPLE,
               edgecolor="white", lw=0.6, zorder=7, label=r"MPP ($n_*=14$, $662\,\mu\mathrm{eV}$)")
    ax.scatter([n1_tz["m_theta_eV"]], [n1_tz["f_eff_GeV"]], marker="o", s=38, color="white",
               edgecolor=C_NAVY, lw=1.2, zorder=6, label=r"$n=1$ ref. ($f_\sigma = 2.01\times 10^{14}\,\mathrm{GeV}$)")

    ax.text(2.8e-21, 5.0e11, r"Ly-$\alpha$", color=C_CRIMSON, fontsize=6.5, rotation=90, ha="center", va="bottom")
    ax.text(2.2e-12, 3.5e11, r"Stellar BH SR", color=C_PURPLE, fontsize=6.3, rotation=90, ha="center", va="bottom")
    ax.text(1.8e-18, 3.5e11, r"SMBH SR", color=C_PURPLE, fontsize=6.1, rotation=90, ha="center", va="bottom")
    ax_r.text(2.5e-19, 2.5e-3, r"CMB-S4 / LiteBIRD ($r \sim 10^{-3}$)", color=C_AMBER, fontsize=6.2, ha="left", va="bottom")

    ax.set_xlim(1.0e-22, 1.0e-3)
    ax.set_ylim(1.0e11, 1.0e19)
    ax_r.set_ylim(1.0e-15, 2.0e1)
    ax.set_xlabel(r"Majoron mass $m_\theta$ (eV)")
    ax.set_ylabel(r"Effective decay constant $f_{\mathrm{eff}}$ (GeV)", color=C_NAVY)
    ax_r.set_ylabel(r"Tensor-to-scalar ceiling $r_{\max}$", color=C_AMBER)
    ax_r.tick_params(axis="y", colors=C_AMBER)
    ax.set_title(r"(d) Astrophysical bounds & CMB tensor ceiling", pad=5)
    ax.grid(True, which="major", ls=":", lw=0.45, alpha=0.5)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    leg = ax_r.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=5.15, labelspacing=0.17,
                      frameon=True, framealpha=0.96, edgecolor="#CBD5E0")
    leg.set_zorder(10)

    out_pdf = FIG_DIR / "fig2_wormhole_and_cosmology_bounds.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def make_fig3():
    """Fig. 3: Pure real-R two-flavor leptogenesis (B1, B2), BW radial-mass boundary, viability, and DUNE/DESI/LEGEND."""
    p3 = DATA["part3_majoron"]
    p4 = DATA["part4_leptogenesis"]
    B1 = p4["bench_B1"]
    B2 = p4["bench_B2"]

    fig = plt.figure(figsize=(11.2, 6.85))
    gs = GridSpec(2, 2, figure=fig, wspace=0.33, hspace=0.38)

    # --- Panel (a): Coupled two-flavor Boltzmann evolution for pure real-R B1 & B2 ---
    ax = fig.add_subplot(gs[0, 0])
    tr1 = B1["boltzmann"]["traj"]
    tr1_no = B1["boltzmann_no_dL1"]["traj"]
    tr2 = B2["boltzmann"]["traj"]
    z = np.array(tr1["z"])

    ax.axhspan(5.7e-10, 6.6e-10, color="#CCFBF1", alpha=0.65, zorder=0)
    ax.axhline(6.12e-10, color=C_TEAL, ls=":", lw=1.1, zorder=2)

    ax.loglog(z, tr1["N1_eq"], color=C_SLATE, ls=":", lw=1.05, label=r"$N_{N_1}^{\mathrm{eq}}(z)$")
    ax.loglog(z, np.maximum(tr1["N1_zero"], 1e-16), color=C_BLUE, ls="--", lw=1.25, label=r"$N_{N_1}(z)$ (zero init., B1)")
    ax.loglog(z, np.maximum(tr1["etaB_2f_zero"], 1e-16), color=C_NAVY, lw=1.85, label=r"$|\eta_B^{(2\mathrm{f})}|$ B1 (Dirac-270, zero)")
    ax.loglog(z, np.maximum(tr1["etaB_2f_thermal"], 1e-16), color=C_TEAL, ls="-.", lw=1.30, label=r"$|\eta_B^{(2\mathrm{f})}|$ B1 (thermal init.)")
    ax.loglog(z, np.maximum(tr1_no["etaB_2f_zero"], 1e-16), color=C_AMBER, ls="--", lw=1.15, label=r"$|\eta_B^{(2\mathrm{f})}|$ B1 (no $\Delta L=1$)")
    ax.loglog(z, np.maximum(tr2["etaB_2f_zero"], 1e-16), color=C_PURPLE, lw=1.50, label=r"$|\eta_B^{(2\mathrm{f})}|$ B2 (PMNS-212, zero)")

    ax.text(46.0, 2.4e-9, r"Planck $\eta_B = 6.12\times 10^{-10}$", color=C_TEAL, fontsize=6.3, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(0.05, 50.0)
    ax.set_ylim(2.0e-12, 4.0)
    ax.set_xlabel(r"Inverse temperature $z = M_1 / T$")
    ax.set_ylabel(r"Abundance $N_{N_1}$ and $|\eta_B(z)|$")
    ax.set_title(r"(a) Pure real-$R$ Boltzmann evolution ($C^\ell + C^H$, $\Delta L=1,2$)", pad=5)
    ax.grid(True, which="major", ls=":", lw=0.45, alpha=0.55)
    ax.legend(loc="upper right", fontsize=5.2, labelspacing=0.18, frameon=True, framealpha=0.96, edgecolor="#CBD5E0")

    # --- Panel (b): Full Breit-Wigner HH* <-> rho_sigma <-> JJ thermalization across MPP, TZ, HP ---
    ax = fig.add_subplot(gs[0, 1])
    tz3 = p3["bench_TZ"]
    mpp3 = p3["bench_MPP"]
    hp3 = p3["bench_HP"]
    T_g = np.array(tz3["bw_curve"]["T_GeV"])

    ax.axhline(1.0, color=C_SLATE, ls="-", lw=0.95, zorder=2)
    ax.axvspan(mpp3["T_dec_BW_2g_GeV"], mpp3["n_star"]["T_RH_max_GeV"], color="#EDE9FE", alpha=0.65, zorder=0,
               label=r"MPP $\Delta N_{\mathrm{eff}}=0.027$ ($3.3\times$)")
    ax.axvspan(tz3["T_dec_BW_2g_GeV"], tz3["n_star"]["T_RH_max_GeV"], color="#CCFBF1", alpha=0.60, zorder=0,
               label=r"TZ $\Delta N_{\mathrm{eff}}=0.027$ ($1.4\times$)")

    ax.loglog(T_g, mpp3["bw_curve"]["ratio_2g_BW"], color=C_PURPLE, lw=1.70, zorder=4, label=r"Full BW (MPP, $m_{\rho_\sigma}=2.9\times 10^{13}$)")
    ax.loglog(T_g, tz3["bw_curve"]["ratio_2g_BW"], color=C_NAVY, lw=1.80, zorder=4, label=r"Full BW (TZ, $m_{\rho_\sigma}=1.10\times 10^{14}$)")
    ax.loglog(T_g, hp3["bw_curve"]["ratio_2g_BW"], color=C_TEAL, lw=1.65, zorder=4, label=r"Full BW (HP, $1.91\times 10^{14}$, closed)")
    ax.loglog(T_g, tz3["bw_curve"]["ratio_2g_EFT"], color=C_NAVY, ls=":", lw=1.1, alpha=0.8, zorder=3, label=r"Low-$T$ EFT limit (TZ)")

    ax.axvline(mpp3["n_star"]["T_RH_max_GeV"], color=C_PURPLE, ls="--", lw=1.05, alpha=0.85, zorder=3)
    ax.axvline(tz3["n_star"]["T_RH_max_GeV"], color=C_AMBER, ls="--", lw=1.25, zorder=3)
    ax.axvline(tz3["T_rest_full_GeV"], color=C_CRIMSON, ls="-.", lw=1.15, zorder=3)
    ax.text(mpp3["n_star"]["T_RH_max_GeV"] * 0.88, 2.2e3, r"$T_{\mathrm{RH}}^{\max}(\mathrm{MPP})$", color=C_PURPLE, fontsize=6.0, ha="right", va="top", rotation=90)
    ax.text(tz3["n_star"]["T_RH_max_GeV"] * 1.12, 2.2e3, r"$T_{\mathrm{RH}}^{\max}(\mathrm{TZ})$", color=C_AMBER, fontsize=6.1, ha="left", va="top", rotation=90)
    ax.text(tz3["T_rest_full_GeV"] * 0.88, 2.2e3, r"$T_{\mathrm{rest}}(\mathrm{TZ})$", color=C_CRIMSON, fontsize=6.1, ha="right", va="top", rotation=90)
    ax.text(6.0e11, 1.45, r"Equilibrium $\Gamma = H$", color=C_SLATE, fontsize=6.2, va="bottom")

    ax.set_xlim(5.5e11, 3.3e14)
    ax.set_ylim(2.0e-5, 3.5e3)
    ax.set_xlabel(r"Plasma temperature $T$ (GeV)")
    ax.set_ylabel(r"Thermalization ratio $2\gamma(HH^* \to JJ) / (n_J^{\mathrm{eq}} H)$")
    ax.set_title(r"(b) Breit-Wigner thermalization & $m_{\rho_\sigma}$ boundary", pad=5)
    ax.grid(True, which="major", ls=":", lw=0.45, alpha=0.55)
    ax.legend(loc="lower right", fontsize=5.15, labelspacing=0.17, frameon=True, framealpha=0.95, edgecolor="#CBD5E0")

    # --- Panel (c): Pure real-R two-flavor viability map inside M_1 in [1e10, 1e12] GeV ---
    ax = fig.add_subplot(gs[1, 0])
    sc = p4["scan_2d_realR"]
    M1_g = np.array(sc["M1_GeV"])
    sm_g = np.array(sc["sum_m_nu_eV"])
    E_g = np.array(sc["eta_2f_zero"])

    ax.contourf(M1_g, sm_g, np.log10(np.maximum(E_g, 1e-13)),
                levels=[-13.0, math.log10(6.12e-10), -7.0],
                colors=["#F8FAFC", "#D1FAE5"], alpha=0.84, zorder=0)
    ax.contour(M1_g, sm_g, E_g, levels=[6.12e-10, 1.2e-9],
               colors=[C_TEAL, C_NAVY], linewidths=[1.75, 1.15], linestyles=["-", "--"], zorder=3)
    ax.text(9.0e10, 0.145, r"$\eta_B = 6.12\times 10^{-10}$", color=C_TEAL, fontsize=6.2, ha="right", va="bottom")
    ax.text(1.75e11, 0.098, r"$1.2\times 10^{-9}$", color=C_NAVY, fontsize=6.1, ha="left", va="bottom")

    ax.axhspan(0.120, 0.21, color="#FEE2E2", alpha=0.50, zorder=1)
    ax.axhline(0.120, color=C_CRIMSON, ls="--", lw=1.1, zorder=2)
    ax.axhline(0.072, color=C_AMBER, ls=":", lw=1.1, zorder=2)

    ax.scatter([B1["M_eigs_GeV"][0]], [B1["sum_m_nu_eV"]], marker="*", s=115, color=C_NAVY,
               edgecolor="white", lw=0.6, zorder=6)
    ax.annotate(r"B1 (Dirac-$270^\circ$)", xy=(B1["M_eigs_GeV"][0], B1["sum_m_nu_eV"]),
                xytext=(5.2e11, 0.094), color=C_NAVY, fontsize=6.3, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.75, shrinkA=2, shrinkB=5))

    ax.scatter([B2["M_eigs_GeV"][0]], [B2["sum_m_nu_eV"]], marker="D", s=52, color=C_PURPLE,
               edgecolor="white", lw=0.6, zorder=6)
    ax.annotate(r"B2 (PMNS-$212^\circ$)", xy=(B2["M_eigs_GeV"][0], B2["sum_m_nu_eV"]),
                xytext=(1.15e10, 0.095), color=C_PURPLE, fontsize=6.3, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.75, shrinkA=1, shrinkB=4))

    ax.text(1.15e10, 0.126, r"Planck $\sum m_\nu < 0.12\,\mathrm{eV}$", color=C_CRIMSON, fontsize=6.4, va="bottom")
    ax.text(1.15e10, 0.0745, r"DESI 2024 ($0.072\,\mathrm{eV}$)", color=C_AMBER, fontsize=6.2, va="bottom")
    r_lo = int(round(min(B1["TRH_over_M1"], B2["TRH_over_M1"])))
    r_hi = int(round(max(B1["TRH_over_M1"], B2["TRH_over_M1"])))
    ax.text(8.9e11, 0.162, r"$T_{\mathrm{RH}}^{\max}(\mathrm{B1,B2}) \simeq 1.8\times 10^{13}\,\mathrm{GeV}$" "\n"
            + rf"(${r_lo}\text{{ to }}{r_hi}\times$ above $M_1$)",
            color=C_NAVY, fontsize=5.8, ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E0", alpha=0.94))

    ax.set_xscale("log")
    ax.set_xlim(1.0e10, 1.0e12)
    ax.set_ylim(0.055, 0.195)
    ax.set_xlabel(r"Lightest right-handed neutrino mass $M_1$ (GeV)")
    ax.set_ylabel(r"Sum of neutrino masses $\sum m_\nu$ (eV)")
    ax.set_title(r"(c) Pure real-$R$ two-flavor viability ($M_1 \leq 10^{12}\,\mathrm{GeV}$)", pad=5)
    ax.grid(True, which="major", ls=":", lw=0.45, alpha=0.5)

    # --- Panel (d): Normal Ordering (sum m_nu, m_beta_beta) forecasts + pure real-R DUNE inset ---
    ax = fig.add_subplot(gs[1, 1])
    env = p4["mbb_envelope_NO"]
    se = np.array(env["sum_m_nu_eV"])
    mmin = np.maximum(np.array(env["mbb_min_meV"]), 0.15)
    mmax = np.array(env["mbb_max_meV"])

    ax.fill_between(se, mmin, mmax, color=C_BLUE, alpha=0.22, zorder=1, label=r"NuFIT 6.0 Normal Ordering")
    ax.plot(se, mmax, color=C_BLUE, lw=1.2, zorder=2)
    ax.plot(se, mmin, color=C_BLUE, lw=1.0, ls="--", zorder=2)

    ax.axhspan(9.0, 21.0, color="#CCFBF1", alpha=0.48, zorder=0, label=r"LEGEND-1000 ($9$ to $21\,\mathrm{meV}$)")
    ax.axvline(0.120, color=C_CRIMSON, ls="--", lw=1.1, label=r"Planck ($0.12\,\mathrm{eV}$)")
    ax.axvline(0.072, color=C_AMBER, ls=":", lw=1.1, label=r"DESI 2024 ($0.072\,\mathrm{eV}$)")

    ax.scatter([B1["sum_m_nu_eV"]], [B1["m_beta_beta_meV"]], marker="*", s=115, color=C_NAVY, edgecolor="white", lw=0.6, zorder=6)
    ax.annotate(r"B1 (Dirac-$270^\circ$)", xy=(B1["sum_m_nu_eV"], B1["m_beta_beta_meV"]),
                xytext=(0.078, 6.2), color=C_NAVY, fontsize=6.3, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.75, shrinkA=1, shrinkB=4))

    ax.scatter([B2["sum_m_nu_eV"]], [B2["m_beta_beta_meV"]], marker="D", s=50, color=C_PURPLE, edgecolor="white", lw=0.6, zorder=6)
    ax.annotate(r"B2 (PMNS-$212^\circ$)", xy=(B2["sum_m_nu_eV"], B2["m_beta_beta_meV"]),
                xytext=(0.078, 1.65), color=C_PURPLE, fontsize=6.4, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.75, shrinkA=1, shrinkB=4))

    # DUNE-testable pure real-R signed eta_B(delta_CP) inset: B1 (pure Dirac CP) + B2 (alpha_21=90)
    ax_in = inset_axes(ax, width="43%", height="35%", loc="lower right",
                       bbox_to_anchor=(-0.02, 0.13, 1.0, 1.0), bbox_transform=ax.transAxes)
    rs = p4["realR_dcp_scan"]
    dcp = rs["delta_CP_deg"]
    ax_in.axhline(0.0, color=C_SLATE, lw=0.6)
    ax_in.axhline(6.12, color=C_TEAL, ls=":", lw=0.75)
    ax_in.plot(dcp, [v * 1e10 for v in rs["eta_B1_dirac_signed"]], color=C_NAVY, lw=1.35, label=r"B1 ($\alpha=0$)")
    ax_in.plot(dcp, [v * 1e10 for v in rs["eta_B2_pmns_signed"]], color=C_PURPLE, ls="--", lw=1.15, label=r"B2 ($\alpha_{21}=90^\circ$)")
    ax_in.scatter([270.0], [B1["boltzmann"]["eta_2f_zero"] * 1e10], marker="*", s=34, color=C_NAVY, edgecolor="white", lw=0.4, zorder=5)
    ax_in.scatter([212.0], [B2["boltzmann"]["eta_2f_zero"] * 1e10], marker="D", s=18, color=C_PURPLE, edgecolor="white", lw=0.4, zorder=5)
    ax_in.set_xlim(0, 360)
    ax_in.set_ylim(-7.5, 9.6)
    ax_in.set_xticks([0, 90, 180, 270, 360])
    ax_in.set_yticks([-6, 0, 6])
    ax_in.tick_params(labelsize=5.6, pad=1.5)
    ax_in.set_xlabel(r"$\delta_{\mathrm{CP}}$ (deg, pure real $R$)", fontsize=5.6, labelpad=1.5)
    ax_in.set_ylabel(r"$10^{10}\,\eta_B$", fontsize=5.8, labelpad=1.2)
    ax_in.grid(True, ls=":", lw=0.35, alpha=0.5)
    ax_in.legend(loc="lower left", fontsize=4.8, labelspacing=0.12, handlelength=1.4, frameon=True, framealpha=0.92, edgecolor="#CBD5E0")

    ax.set_yscale("log")
    ax.set_xlim(0.056, 0.165)
    ax.set_ylim(0.25, 80.0)
    ax.set_xlabel(r"Sum of light neutrino masses $\sum m_\nu$ (eV)")
    ax.set_ylabel(r"Effective Majorana mass $m_{\beta\beta}$ (meV)")
    ax.set_title(r"(d) Neutrino mass, $m_{\beta\beta}$ & DUNE/DESI/LEGEND reach", pad=5)
    ax.grid(True, which="major", ls=":", lw=0.45, alpha=0.5)
    ax.legend(loc="upper left", fontsize=5.7, labelspacing=0.20, frameon=True, framealpha=0.94, edgecolor="#CBD5E0")

    out_pdf = FIG_DIR / "fig3_leptogenesis_and_forecasts.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    print("All three vector PDF figures generated.")


if __name__ == "__main__":
    main()
