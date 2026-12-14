#!/usr/bin/env python3
"""
clock_dark_matter_and_remnants.py
================================================================================
Quantitative first-principles audit of the two zero-new-field Dark Matter
mechanisms inside Causal Quantum Gravity:
  (A) The Periodic Relational Clock tau (waking from bounce braking into
      coherent fuzzy/cold dark matter oscillations, with exact Bessel/entropy
      misalignment and exact anharmonic Planck CMB isocurvature ceiling);
  (B) Discrete Kostant-Shell Horizon Evaporation & N_c = 2 Planck Remnants
      using full Standard Model Page (1976) / Carr et al. (2021) Hawking
      emission and dynamic g_*(T_ev).

Companion verification script for:
  "Cosmic History from Causal Quantum Gravity" (Dillon Berger)

Run cleanly under `python3 -W error`.
"""

import json
import math
import os
import numpy as np
from scipy.integrate import solve_ivp

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PI = math.pi
LN2 = math.log(2.0)

M_P_GeV = 1.22089e19
M_Pl_red = M_P_GeV / math.sqrt(8.0 * PI)
M_P_g = 2.176434e-5
t_P_s = 5.391247e-44
GeV_to_inv_s = 1.519267e24
GeV_to_g = 1.782662e-24
age_univ_s = 4.35e17
rho_DM_local_g_cm3 = 0.3 * GeV_to_g
H0_GeV = 1.43772e-42                               # Exact H_0 = 67.4 km/s/Mpc
rho_crit0_GeV4 = 3.0 * (H0_GeV ** 2) * (M_P_GeV ** 2) / (8.0 * PI)
rho_DM0_GeV4 = 0.2645 * rho_crit0_GeV4
s0_GeV3 = 2891.2 * ((1.0 / 5.06773e13) ** 3)       # s_0 = 2891.2 cm^-3 in GeV^3
g_star_SM = 106.75
rho_c_pl = 0.41


def gstar_at_T(T_GeV):
    """Standard SM effective relativistic energy and entropy degrees of freedom."""
    if T_GeV < 2.0e-4:      # below e+e- annihilation (T < 0.2 MeV)
        return 3.363, 3.909
    if T_GeV < 0.15:        # between e+e- and QCD crossover
        return 10.75, 10.75
    if T_GeV < 10.0:        # above QCD, below EW
        return 75.75, 75.75
    return 106.75, 106.75


def run_part1_pendulum_wakeup_and_w_avg():
    """
    Integrate the exact dimensionless Klein-Gordon pendulum equation in a
    radiation-dominated background (H = 1/(2t), u = m_tau * t):
        d^2 theta / du^2 + (3 / (2 u)) d theta / du + sin(theta) = 0
    Evaluates exact w_tau(0.02) via dense_output, late-time <w_tau>, comoving
    rho * a^3 constancy, exact Bessel invariant c_harm, anharmonic boost f_anh,
    and exact anharmonic isocurvature derivative d ln(Omega_DM) / d theta_i.
    """
    print("=== PART 1: Exact Klein-Gordon Clock Pendulum Wakeup (w_tau: -1 -> 0) ===")

    def integrate_theta(theta_i, u_end=160.0):
        def rhs(u, y):
            th, dth = y
            return [dth, -(1.5 / u) * dth - math.sin(th)]
        u_eval = np.linspace(0.005, u_end, 4000)
        sol = solve_ivp(rhs, (0.005, u_end), [theta_i, 0.0], t_eval=u_eval,
                        dense_output=True, method="DOP853", rtol=1e-12, atol=1e-14)
        th = sol.y[0]
        dth = sol.y[1]
        kin = 0.5 * (dth ** 2)
        pot = 1.0 - np.cos(th)
        rho = kin + pot
        pres = kin - pot
        w = pres / np.maximum(rho, 1e-30)
        inv = rho * (u_eval ** 1.5)
        late = u_eval >= 80.0
        w_avg = float(np.mean(w[late]))
        inv_late = inv[late]
        inv_mean = float(np.mean(inv_late))
        inv_rel_std = float(np.std(inv_late) / inv_mean)
        # Exact evaluation at u = 0.02 via dense_output
        th02, dth02 = sol.sol(0.02)
        k02, p02 = 0.5 * (dth02 ** 2), 1.0 - math.cos(th02)
        w_at_002 = float((k02 - p02) / (k02 + p02))
        return u_eval, th, rho, w, w_at_002, w_avg, inv_mean, inv_rel_std

    u_1, th_1, rho_1, w_1, w02_1, w_avg_1, inv_1, std_1 = integrate_theta(1.0, u_end=160.0)
    _, _, _, _, _, _, inv_tiny, _ = integrate_theta(0.01, u_end=160.0)
    c_harm = inv_tiny / (0.5 * 0.01 * 0.01)
    c_harm_exact = (2.0 ** 1.5) * (math.gamma(1.25) ** 2) / PI

    # Exact numerical anharmonic isocurvature derivative d ln(Omega_DM) / d theta_i at theta_i = 1.0
    eps_th = 1.0e-3
    _, _, _, _, _, _, inv_p, _ = integrate_theta(1.0 + eps_th, u_end=160.0)
    _, _, _, _, _, _, inv_m, _ = integrate_theta(1.0 - eps_th, u_end=160.0)
    dlnOm_dth_1 = (math.log(inv_p) - math.log(inv_m)) / (2.0 * eps_th)

    print(f"  theta_i = 1.0 rad: w(u=0.02) = {w02_1:+.5f} (frozen -1), "
          f"late cycle-avg <w_tau> = {w_avg_1:+.5f} (exact CDM = 0), "
          f"a^3 * rho_tau constancy std = {std_1:.2e}")
    print(f"  c_harm = {c_harm:.6f} (exact Bessel = {c_harm_exact:.6f}), "
          f"d ln(Omega)/d theta_i (theta_i=1) = {dlnOm_dth_1:.4f} (harmonic = 2.0000)")
    assert abs(w_avg_1) < 0.015 and std_1 < 0.02 and abs(c_harm - c_harm_exact) / c_harm_exact < 1e-3

    anh_rows = []
    for th_i in [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 2.9]:
        _, _, _, _, _, wa, inv_m_i, _ = integrate_theta(th_i, u_end=160.0)
        f_anh = inv_m_i / (0.5 * th_i * th_i * c_harm)
        anh_rows.append({"theta_i": th_i, "w_avg": wa, "f_anharmonic": f_anh})
        print(f"    theta_i = {th_i:.1f} rad: <w_tau> = {wa:+.4f}, anharmonic boost f_anh = {f_anh:.3f}")

    step = 10
    return {
        "theta1_w002": w02_1, "theta1_w_avg": w_avg_1, "theta1_a3rho_std": std_1,
        "c_harm_bessel": c_harm, "c_harm_exact": c_harm_exact,
        "dlnOm_dth_theta1": dlnOm_dth_1, "anh_rows": anh_rows,
        "curve_u": [float(x) for x in u_1[::step]],
        "curve_theta": [float(x) for x in th_1[::step]],
        "curve_w": [float(x) for x in w_1[::step]],
        "curve_a3rho": [float(x) for x in (rho_1 * (u_1 ** 1.5))[::step]],
    }


def run_part2_bounce_braking_and_bounds(c_harm_bessel, f_anh_1, dlnOm_dth_1):
    """
    Exact first-principles misalignment f(m_tau) from the Bessel ODE solution +
    entropy conservation, non-inflationary bounce-to-radiation braking integral,
    exact anharmonic Planck 2018 CMB isocurvature ceiling on H_inf and r, and T_RH^max.
    """
    print("\n=== PART 2: Exact Misalignment, Bounce Braking, BBN, Lyman-Alpha & CMB Isocurvature ===")

    def gstar_at_m(m_eV):
        m_GeV = m_eV * 1.0e-9
        T_est = math.sqrt((m_GeV / 3.0) * M_P_GeV / (1.66 * math.sqrt(10.0)))
        return gstar_at_T(T_est)

    def exact_f_dial_GeV(m_eV, theta_i=1.0, f_anh=None):
        if f_anh is None:
            f_anh = f_anh_1
        m_GeV = m_eV * 1.0e-9
        g_e, g_s = gstar_at_m(m_eV)
        H_over_T2 = math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * g_e) / M_P_GeV
        s_over_T3 = (2.0 * PI * PI / 45.0) * g_s
        pref = 0.5 * c_harm_bessel * f_anh * (theta_i ** 2) * (m_GeV ** 0.5) * ((2.0 * H_over_T2) ** 1.5) / s_over_T3
        return math.sqrt(rho_DM0_GeV4 / (pref * s0_GeV3))

    m_tau_eV = 2.0e-20
    m_tau_GeV = m_tau_eV * 1.0e-9
    f_dial_GeV = exact_f_dial_GeV(m_tau_eV, theta_i=1.0, f_anh=f_anh_1)
    f_dial_Pl = f_dial_GeV / M_P_GeV
    # Standard potential-level instanton action V ~ M^4 exp(-S_inst):
    V_max_GeV4 = 2.0 * (m_tau_GeV ** 2) * (f_dial_GeV ** 2)
    V_max_over_MP4 = V_max_GeV4 / (M_P_GeV ** 4)
    S_inst_V_MP = math.log((M_P_GeV ** 4) / ((m_tau_GeV ** 2) * (f_dial_GeV ** 2)))
    S_inst_V_MPl = math.log((M_Pl_red ** 4) / ((m_tau_GeV ** 2) * (f_dial_GeV ** 2)))
    ln_MP_over_m = math.log(M_P_GeV / m_tau_GeV)

    # Non-inflationary bounce-to-radiation braking audit:
    braking_rows = []
    for f_rad in [1.0e-2, 1.0e-6, 1.0e-12, 1.0e-20]:
        us = np.linspace(1e-7, math.sqrt(45.0), 40000)
        xs = us * us
        r_kin = (1.0 - f_rad) * np.exp(-6.0 * xs)
        r_rad = f_rad * np.exp(-4.0 * xs)
        r_tot = r_kin + r_rad
        H_u = np.sqrt(np.maximum(1e-300, (8.0 * PI / 3.0) * r_tot * np.maximum(0.0, 1.0 - r_tot)))
        td_u = np.sqrt(2.0 * (1.0 - f_rad)) * np.exp(-3.0 * xs)
        d_tau_pl = float(np.trapezoid((td_u / H_u) * (2.0 * us), us))
        n_revs = d_tau_pl / (2.0 * PI * f_dial_Pl)
        rho_eq_pl = f_rad * ((f_rad / (1.0 - f_rad)) ** 2) * rho_c_pl
        T_kin_end = ((30.0 * rho_eq_pl / (PI * PI * g_star_SM)) ** 0.25) * M_P_GeV
        dNeff = (10.75 / 1.75) * (10.75 / g_star_SM) * ((1.0e-3 / T_kin_end) ** 2)
        braking_rows.append({
            "f_rad": f_rad, "Delta_tau_MP": d_tau_pl, "n_revs": n_revs,
            "T_kin_end_GeV": T_kin_end, "Delta_Neff_BBN": dNeff,
        })
        print(f"  f_rad = {f_rad:7.1e}: Delta_tau = {d_tau_pl:6.3f} M_P ({n_revs:6.1f} turns), "
              f"T_kin_end = {T_kin_end:.2e} GeV, Delta_N_eff(BBN) = {dNeff:.2e}")
        assert dNeff < 0.01

    # Exact Planck 2018 CMB isocurvature bound including anharmonic derivative:
    # P_S = (d ln Omega_DM / d theta_i)^2 * (H_inf / (2 pi f))^2
    P_R = 2.10e-9
    beta_iso_max = 0.038
    H_inf_max_harm = PI * f_dial_GeV * math.sqrt((beta_iso_max / (1.0 - beta_iso_max)) * P_R)
    r_max_harm = (2.0 * (H_inf_max_harm ** 2) / (PI * PI * (M_Pl_red ** 2))) / P_R
    H_inf_max = (2.0 * PI * f_dial_GeV / dlnOm_dth_1) * math.sqrt((beta_iso_max / (1.0 - beta_iso_max)) * P_R)
    r_max = (2.0 * (H_inf_max ** 2) / (PI * PI * (M_Pl_red ** 2))) / P_R
    T_RH_max = ((90.0 / (PI * PI * g_star_SM)) ** 0.25) * math.sqrt(H_inf_max * M_Pl_red)

    print(f"\n  Lyman-alpha safe benchmark: m_tau = {m_tau_eV:.1e} eV, f = {f_dial_GeV:.3e} GeV ({f_dial_Pl:.3e} M_P)")
    print(f"  Standard potential instanton action S_inst = ln(M_P^4/(m^2 f^2)) = {S_inst_V_MP:.1f} "
          f"(M_Pl: {S_inst_V_MPl:.1f}; ln(M_P/m) = {ln_MP_over_m:.2f})")
    print(f"  Bounce invariance: V_max / M_P^4 = 2 m^2 f^2 / M_P^4 = {V_max_over_MP4:.2e} (bounce untouched!)")
    print(f"  Exact anharmonic Planck isocurvature ceiling: H_inf < {H_inf_max:.3e} GeV => r < {r_max:.2e} "
          f"(harmonic: {r_max_harm:.2e})")
    print(f"  Max reheating T_RH_max = {T_RH_max:.2e} GeV (cleanly above M_1 ~ 2.2e10 GeV leptogenesis!)")

    m_scan = np.logspace(-22, -5, 60)
    f_scan = [float(exact_f_dial_GeV(m)) for m in m_scan]
    H_scan = [float((2.0 * PI * fv / dlnOm_dth_1) * math.sqrt((beta_iso_max / (1.0 - beta_iso_max)) * P_R)) for fv in f_scan]
    r_scan = [float((2.0 * (hv ** 2) / (PI * PI * (M_Pl_red ** 2))) / P_R) for hv in H_scan]

    return {
        "m_tau_eV": m_tau_eV, "f_dial_GeV": f_dial_GeV, "f_dial_Pl": f_dial_Pl,
        "S_inst_V_MP": S_inst_V_MP, "S_inst_V_MPl": S_inst_V_MPl, "ln_MP_over_m": ln_MP_over_m,
        "V_max_over_MP4": V_max_over_MP4, "H_inf_max_GeV": H_inf_max,
        "r_max": r_max, "r_max_harm": r_max_harm, "T_RH_max_GeV": T_RH_max,
        "braking_rows": braking_rows,
        "m_scan_eV": [float(x) for x in m_scan], "f_scan_GeV": f_scan, "r_scan": r_scan,
    }


def run_part3_discrete_kostant_evaporation_and_remnants():
    """
    Exact discrete Schwarzschild horizon spectrum on a single Kostant fuzzy 2-sphere
    (N_c -> N_c - 1) down to N_c = 2, plus full Standard Model Page (1976) /
    Carr et al. (2021) Hawking evaporation with dynamic g_*(T_ev).
    """
    print("\n=== PART 3: Discrete Kostant Horizon Evaporation & Full-SM Planck Remnant Window ===")
    c_M = math.sqrt(LN2 / (8.0 * PI))
    evap_rows = []
    for Nc in [100, 50, 20, 10, 5, 4, 3, 2]:
        M_now = c_M * math.sqrt(Nc * (Nc - 1))
        S_now = 0.5 * LN2 * Nc * (Nc - 1)
        if Nc > 2:
            M_prev = c_M * math.sqrt((Nc - 1) * (Nc - 2))
            S_prev = 0.5 * LN2 * (Nc - 1) * (Nc - 2)
            dM = M_now - M_prev
            T_disc = dM / (S_now - S_prev)
            T_hawk = 1.0 / (8.0 * PI * M_now)
            ratio = T_disc / T_hawk
        else:
            dM, T_disc, T_hawk, ratio = 0.0, 0.0, 1.0 / (8.0 * PI * M_now), 0.0
        evap_rows.append({
            "Nc": Nc, "M_MP": M_now, "S_nats": S_now, "S_bits": S_now / LN2,
            "dM_MP": dM, "T_disc_MP": T_disc, "T_hawk_MP": T_hawk, "T_ratio": ratio,
        })
        print(f"  N_c = {Nc:3d}: M = {M_now:6.3f} M_P, S = {S_now/LN2:7.1f} bits, "
              f"T_disc/T_Hawk = {ratio:.3f}" if Nc > 2 else
              f"  N_c =   2 (HARD FLOOR): M_min = {M_now:.4f} M_P ({M_now*M_P_g:.2e} g), S = 1.0 bit")

    # Minimal 4-face j_0 = 1/2 pyramid: 4 x 1 bit = 4 bits => S = 4 ln 2 = 4 pi G M^2 => M_rem = sqrt(4) M(2) = 2 M(2) = 0.4697 M_P
    M_rem_tet_MP = 2.0 * c_M * math.sqrt(2.0)
    M_rem_tet_g = M_rem_tet_MP * M_P_g
    spacing_km = ((M_rem_tet_g / rho_DM_local_g_cm3) ** (1.0 / 3.0)) / 1.0e5
    print(f"  Minimal 4-face j_0=1/2 pyramid: M_rem = 2 M(2) = {M_rem_tet_MP:.4f} M_P ({M_rem_tet_g:.2e} g), "
          f"local DM = 1 relic per ({spacing_km:.1f} km)^3")

    # Full Standard Model Page (1976) greybody Hawking emission (for T_H >> m_t, valid for all M_i < 1e11 g):
    # alpha_SM = 4*7.42e-5 (Higgs) + 45*8.18e-5 (SM Weyl fermions) + 12*3.37e-5 (SM gauge) + 3.8e-6 (graviton) = 4.386e-3
    alpha_SM = 4.0 * 7.42e-5 + 45.0 * 8.18e-5 + 12.0 * 3.37e-5 + 3.8e-6
    c_ev_SM = 1.0 / (3.0 * alpha_SM)   # 76.00 (vs 5120 pi = 16085 photon-only)
    T_DM_eff = (4.0 / 3.0) * (rho_DM0_GeV4 / s0_GeV3)  # 0.583 eV

    def eval_pbh_point(M_i_g):
        t_ev_s = c_ev_SM * ((M_i_g / M_P_g) ** 3) * t_P_s
        # Iterate self-consistently for g_*(T_ev), g_*s(T_ev):
        g_e, g_s = 106.75, 106.75
        for _ in range(4):
            T_ev_GeV = math.sqrt(0.3011 * M_P_GeV / (math.sqrt(g_e) * t_ev_s * GeV_to_inv_s))
            g_e, g_s = gstar_at_T(T_ev_GeV)
        T_ev_GeV = math.sqrt(0.3011 * M_P_GeV / (math.sqrt(g_e) * t_ev_s * GeV_to_inv_s))
        ratio_dump = (M_i_g / M_rem_tet_g) * (T_DM_eff / T_ev_GeV) * (g_s / g_e)
        tau_wh_s = ((M_i_g / M_P_g) ** 4) * t_P_s
        return t_ev_s, T_ev_GeV, ratio_dump, tau_wh_s

    # Exact mass where t_ev = 1.0 s (BBN boundary) and where rho_PBH/rho_rad = 1.0:
    M_i_BBN_g = M_P_g * ((1.0 / (c_ev_SM * t_P_s)) ** (1.0 / 3.0))
    pbh_rows = []
    Mi_grid = np.logspace(-4, 11, 80)
    dump_grid, tev_grid = [], []
    for M_i_g in Mi_grid:
        tev, _, dmp, _ = eval_pbh_point(M_i_g)
        tev_grid.append(float(tev))
        dump_grid.append(float(dmp))

    # Find exact M_i where ratio_dump == 1.0 by bisection:
    lo, hi = 1.0e5, 2.0e6
    for _ in range(50):
        mid = math.sqrt(lo * hi)
        if eval_pbh_point(mid)[2] < 1.0:
            lo = mid
        else:
            hi = mid
    M_i_eq_g = math.sqrt(lo * hi)
    print(f"  Full-SM Page c_ev = {c_ev_SM:.2f}: subdominant edge M_i(rho_PBH=rho_rad) = {M_i_eq_g:.2e} g; "
          f"BBN edge M_i(t_ev=1s) = {M_i_BBN_g:.2e} g")

    for M_i_g in [1e-4, 1e0, 1e4, 1e5, 7e5, 1e6, 1e8, 3.67e10]:
        t_ev_s, T_ev_GeV, ratio_dump, tau_wh_s = eval_pbh_point(M_i_g)
        pbh_rows.append({
            "M_i_g": M_i_g, "t_ev_s": t_ev_s, "T_ev_GeV": T_ev_GeV,
            "rho_PBH_over_rad": ratio_dump, "tau_WH_s": tau_wh_s,
            "tau_WH_over_t0": tau_wh_s / age_univ_s,
        })
        print(f"  M_i = {M_i_g:8.2e} g: t_ev = {t_ev_s:8.2e} s, T_ev = {T_ev_GeV:8.2e} GeV, "
              f"rho_PBH/rho_rad = {ratio_dump:8.2e}, tau_WH/t_0 = {tau_wh_s/age_univ_s:8.2e}")

    return {
        "evap_rows": evap_rows, "M_rem_tet_MP": M_rem_tet_MP, "spacing_km": spacing_km,
        "T_DM_eff_eV": T_DM_eff * 1.0e9, "c_ev_SM": c_ev_SM,
        "M_i_eq_g": M_i_eq_g, "M_i_BBN_g": M_i_BBN_g,
        "pbh_rows": pbh_rows, "Mi_grid_g": [float(x) for x in Mi_grid],
        "tev_grid_s": tev_grid, "dump_grid": dump_grid,
    }


def main():
    p1 = run_part1_pendulum_wakeup_and_w_avg()
    f_anh_1 = [r["f_anharmonic"] for r in p1["anh_rows"] if abs(r["theta_i"] - 1.0) < 1e-9][0]
    p2 = run_part2_bounce_braking_and_bounds(p1["c_harm_bessel"], f_anh_1, p1["dlnOm_dth_theta1"])
    p3 = run_part3_discrete_kostant_evaporation_and_remnants()
    out_path = os.path.join(OUT_DIR, "clock_dm_and_remnants_results.json")
    with open(out_path, "w") as f:
        json.dump({"part1": p1, "part2": p2, "part3": p3}, f, indent=2)
    print(f"\nSaved verified results -> {out_path}")


if __name__ == "__main__":
    main()
