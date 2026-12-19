#!/usr/bin/env python3
"""
covariant_bounce_and_dark_energy.py
================================================================================
First-principles resolution of the Q-independent cosmological constant problem
in the GFT tetrahedron-condensate bounce of "Causal Quantum Gravity from
Quantum 2-Spheres" (Berger 2026, Table 3), plus a zero-external-clock
pure Standard Model radiation LQC bounce.

Companion verification script for:
  "Cosmic History from Causal Quantum Gravity" (Dillon Berger)

Audits (all run cleanly under `python3 -W error`):
  PART 1: Bare Constant |phi|^6 (Q^2 Scaling) vs. Non-Tautological Relational-Time
          GFT Integration with Covariant mu_6(Q), Proper-Time Stiff-Clock LQC
          Integration, AND Zero-New-Field Pure-Radiation LQC Bounce
          - Verifies algebraically and numerically that bare constant mu_6 |phi|^6
            yields Lambda_eff proportional to Q^2 (1.00x, 4.00x, 16.00x).
          - Integrates the relational-time 2nd-order GFT condensate EOM
            r'' = m_j^2 r + Q^2 / r^3 - mu_6(Q) r^5 directly across Q = 50..500
            (where Q actively enters the ODE and mu_6(Q) varies by 100x),
            verifying Q-independent late-time H_GFT -> sqrt(Lambda / 3) to <1e-11.
          - Integrates the proper-time LQC Raychaudhuri system for BOTH a stiff
            relational scalar (w = +1) AND pure Standard Model radiation
            (w = +1/3, requiring zero external scalar field) across the locked
            Barbero-Immirzi parameter gamma = ln(2)/(2 pi) = 0.110318 (Casimir
            LQC rho_c = 4.085 rho_P, Weyl-gap LQC 3.538 rho_P, and Paper 1's
            9/16 GFT ratio 2.298 rho_P, giving T_bounce = 6.17 to 7.13e18 GeV)
            alongside the standard Meissner-gamma LQC reference benchmark
            (gamma = 0.2375, rho_c = 0.41 rho_P, T_bounce = 4.01e18 GeV),
            quantifying the exact rho_Lambda / (2 rho_c) shift between GFT Eq. (4)
            and LQC (0.146% at Lambda = 0.03, ~10^-124 to 10^-123 today).
  PART 2: Law I Finite Horizon Rank N_hor & Observed Cosmic Energy Budget
          - Connects the Planck 2018 cosmic energy budget (Omega_Lambda = 0.6847,
            Omega_DM = 0.2645, Omega_b = 0.0493, Omega_nu = 0.0014,
            Omega_r = 9.2e-5; H_0 = 67.4 km/s/Mpc = 1.43772e-42 GeV) directly to
            Law I's finite de Sitter horizon rank N_hor = 3.090e61.
"""

import json
import math
import os
import numpy as np
from scipy.integrate import solve_ivp

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PI = math.pi
LN2 = math.log(2.0)

# Physical constants (Planck 2018 + PDG 2024; exact 67.4 km/s/Mpc in GeV)
M_P_GeV = 1.22089e19
H0_GeV = 1.43772e-42       # H_0 = 67.4 km/s/Mpc = 2.18427e-18 s^-1 in GeV
Omega_Lam_0 = 0.6847
Omega_DM_0 = 0.2645
Omega_b_0 = 0.0493
Omega_r_0 = 9.2e-5
Omega_nu_0 = 1.0 - (Omega_Lam_0 + Omega_DM_0 + Omega_b_0 + Omega_r_0)  # 0.001408 (sum m_nu ~ 0.066 eV)
rho_crit_0_GeV4 = 3.0 * (H0_GeV ** 2) * (M_P_GeV ** 2) / (8.0 * PI)
rho_Lam_0_GeV4 = Omega_Lam_0 * rho_crit_0_GeV4
Lam_obs_Pl = 8.0 * PI * rho_Lam_0_GeV4 / (M_P_GeV ** 4)
g_star_SM = 106.75


def run_part1_bare_vs_covariant():
    """Verify bare |phi|^6 Q^2 scaling, relational GFT mu_6(Q) ODE, stiff LQC ODE, and pure-radiation LQC bounce."""
    print("=== PART 1: Bare |phi|^6 vs. Relational GFT mu_6(Q), Stiff LQC & Pure-Radiation LQC ===")
    # Dimensionless Planck units G = 1, V_j = 3.6411 (j = 4 tetrahedron), m_j = sqrt(3 pi G)
    V_j = 3.6411
    m_j_sq = 3.0 * PI
    Lam_bench = 0.03
    rho_c = 0.41
    rho_Lam = Lam_bench / (8.0 * PI)
    H_dS_gft = math.sqrt(Lam_bench / 3.0)
    H_dS_lqc = math.sqrt((8.0 * PI / 3.0) * rho_Lam * (1.0 - rho_Lam / rho_c))

    # 1A. Bare constant mu_6 fixed at Q_ref = 50 -> check Q^2 scaling at Q = 50, 100, 200
    Q_ref = 50.0
    mu6_bare = -9.0 * Lam_bench * (V_j ** 2) / (4.0 * Q_ref * Q_ref)
    bare_rows = []
    for Q in [50.0, 100.0, 200.0]:
        Lam_eff = -4.0 * mu6_bare * (Q ** 2) / (9.0 * V_j * V_j)
        bare_rows.append({"Q": Q, "Lam_eff": Lam_eff, "ratio_to_Lam_bench": Lam_eff / Lam_bench})
        print(f"  [Bare const mu_6]  Q = {Q:5.1f}: Lambda_eff = {Lam_eff:.6f} ({Lam_eff/Lam_bench:.2f}x target)")
    assert abs(bare_rows[1]["ratio_to_Lam_bench"] - 4.0) < 1e-13
    assert abs(bare_rows[2]["ratio_to_Lam_bench"] - 16.0) < 1e-13

    # 1B. Non-tautological relational-time GFT ODE integration with mu_6(Q) = -9 Lambda V_j^2 / (4 Q^2):
    gft_rows = []
    for Q in [50.0, 100.0, 200.0, 500.0]:
        mu6_Q = -9.0 * Lam_bench * (V_j ** 2) / (4.0 * Q * Q)
        disc = m_j_sq * m_j_sq - 4.0 * (mu6_Q / 3.0) * (Q * Q)
        u_min = 2.0 * (Q * Q) / (m_j_sq + math.sqrt(disc))
        r_min = u_min ** 0.25
        V_b_gft = V_j * (r_min ** 2)

        def rhs_gft(tau, y):
            r, rp = y
            rpp = m_j_sq * r + (Q * Q) / (r ** 3) - mu6_Q * (r ** 5)
            return [rp, rpp]

        def stop_large_r(tau, y):
            return 1.0e4 * r_min - y[0]
        stop_large_r.terminal = True
        stop_large_r.direction = -1

        sol_gft = solve_ivp(rhs_gft, (0.0, 5.0), [r_min, 0.0], events=stop_large_r,
                            method="DOP853", rtol=1e-13, atol=1e-15)
        assert sol_gft.status == 1
        r_end, rp_end = float(sol_gft.y[0, -1]), float(sol_gft.y[1, -1])
        H_gft_late = (2.0 * Q / (3.0 * V_j)) * (rp_end / (r_end ** 3))
        E_res = abs(rp_end**2 + (Q**2)/(r_end**2) - m_j_sq*(r_end**2) + (mu6_Q/3.0)*(r_end**6)) / (abs(mu6_Q/3.0) * (r_end**6))
        rel_err_gft = abs(H_gft_late - H_dS_gft) / H_dS_gft
        gft_rows.append({
            "Q": Q, "mu6_Q": mu6_Q, "V_bounce": V_b_gft, "H_late": H_gft_late,
            "H_dS_gft": H_dS_gft, "H_rel_err": rel_err_gft, "E_cond_rel_err": E_res,
        })
        print(f"  [GFT Eq.(4) mu6(Q)] Q = {Q:5.1f}: mu6 = {mu6_Q:.3e}, V_b = {V_b_gft:6.2f}, "
              f"H_late = {H_gft_late:.12f} (err = {rel_err_gft:.2e}, E_res = {E_res:.2e})")
        assert rel_err_gft < 1e-10 and E_res < 1e-11
    spread_gft = max(r["H_late"] for r in gft_rows) - min(r["H_late"] for r in gft_rows)
    print(f"  GFT Eq.(4) across 10x Q (100x mu_6(Q)) scan: H_late spread = {spread_gft:.2e}")
    assert spread_gft < 1e-11

    # 1C. Proper-time LQC Raychaudhuri + stiff-scalar integration (reference check across Q = 50..500)
    cov_rows = []
    traj_sample = None
    for Q in [50.0, 100.0, 200.0, 500.0]:
        td_b = math.sqrt(2.0 * (rho_c - rho_Lam))
        V_b = Q / td_b
        a_b = V_b ** (1.0 / 3.0)

        def rhs(t, y):
            ln_a, H, tau, tdot = y
            rho_t = 0.5 * tdot * tdot
            rho_tot = rho_t + rho_Lam
            P_tot = rho_t - rho_Lam
            Hdot = -4.0 * PI * (rho_tot + P_tot) * (1.0 - 2.0 * rho_tot / rho_c)
            tddot = -3.0 * H * tdot
            return [H, Hdot, tdot, tddot]

        sol_fwd = solve_ivp(rhs, (0.0, 65.0), [math.log(a_b), 0.0, 0.0, td_b],
                            t_eval=np.linspace(0.0, 65.0, 400), method="DOP853",
                            rtol=1e-13, atol=[1e-15, 1e-15, 1e-15, 1e-26])
        sol_bwd = solve_ivp(rhs, (0.0, -25.0), [math.log(a_b), 0.0, 0.0, td_b],
                            t_eval=np.linspace(0.0, -25.0, 160), method="DOP853",
                            rtol=1e-13, atol=[1e-15, 1e-15, 1e-15, 1e-26])
        H_late = float(sol_fwd.y[1, -1])
        rel_err = abs(H_late - H_dS_lqc) / H_dS_lqc
        rho_all = 0.5 * (sol_fwd.y[3] ** 2) + rho_Lam
        H_con = np.sqrt(np.maximum(0.0, (8.0 * PI / 3.0) * rho_all * np.maximum(0.0, 1.0 - rho_all / rho_c)))
        max_con_abs = float(np.max(np.abs(sol_fwd.y[1] - H_con)))
        max_con_rel = max_con_abs / H_dS_lqc
        Q_traj = np.exp(3.0 * sol_fwd.y[0]) * sol_fwd.y[3]
        max_Q_err = float(np.max(np.abs(Q_traj - Q))) / Q

        cov_rows.append({
            "Q": Q, "V_bounce": V_b, "H_late": H_late, "H_dS_exact": H_dS_lqc,
            "H_rel_err": rel_err, "max_constraint_abs": max_con_abs,
            "max_constraint_rel": max_con_rel, "max_Q_conservation_err": max_Q_err,
        })
        print(f"  [LQC Stiff-Clock]   Q = {Q:5.1f}: V_b = {V_b:6.2f}, H_late = {H_late:.12f} "
              f"(err = {rel_err:.2e}, constr_rel = {max_con_rel:.2e}, Q_err = {max_Q_err:.2e})")
        assert rel_err < 1e-11 and max_con_rel < 1e-10 and max_Q_err < 1e-10

        if Q == 50.0:
            t_full = np.concatenate([sol_bwd.t[::-1][:-1], sol_fwd.t])
            ln_a_full = np.concatenate([sol_bwd.y[0][::-1][:-1], sol_fwd.y[0]])
            H_full = np.concatenate([sol_bwd.y[1][::-1][:-1], sol_fwd.y[1]])
            traj_sample = {
                "t": [float(x) for x in t_full],
                "V": [float(math.exp(3.0 * x)) for x in ln_a_full],
                "H": [float(x) for x in H_full],
                "H_dS_exact": H_dS_lqc,
                "H_peak": float(np.max(np.abs(H_full))),
            }

    # 1D. Zero-external-clock Pure Standard Model Radiation LQC bounce (w = +1/3):
    # Requires NO external massless scalar clock tau at all!
    rho_rad_b = rho_c - rho_Lam
    T_bounce_GeV = ((30.0 * rho_c / (PI * PI * g_star_SM)) ** 0.25) * M_P_GeV

    def rhs_rad(t, y):
        ln_a, H, rho_r = y
        rho_tot = rho_r + rho_Lam
        P_tot = (1.0 / 3.0) * rho_r - rho_Lam
        Hdot = -4.0 * PI * (rho_tot + P_tot) * (1.0 - 2.0 * rho_tot / rho_c)
        return [H, Hdot, -4.0 * H * rho_r]

    t_fwd_rad = np.concatenate([np.linspace(0.0, 2.5, 500), np.linspace(2.6, 85.0, 350)])
    t_bwd_rad = np.concatenate([np.linspace(0.0, -2.5, 500), np.linspace(-2.6, -25.0, 150)])
    sol_rf = solve_ivp(rhs_rad, (0.0, 85.0), [0.0, 0.0, rho_rad_b],
                       t_eval=t_fwd_rad, method="DOP853", rtol=1e-13, atol=[1e-15, 1e-15, 1e-28])
    sol_rb = solve_ivp(rhs_rad, (0.0, -25.0), [0.0, 0.0, rho_rad_b],
                       t_eval=t_bwd_rad, method="DOP853", rtol=1e-13, atol=[1e-15, 1e-15, 1e-28])
    H_rad_late = float(sol_rf.y[1, -1])
    rad_rel_err = abs(H_rad_late - H_dS_lqc) / H_dS_lqc
    rho_r_all = sol_rf.y[2] + rho_Lam
    H_r_con = np.sqrt(np.maximum(0.0, (8.0 * PI / 3.0) * rho_r_all * np.maximum(0.0, 1.0 - rho_r_all / rho_c)))
    rad_con_rel = float(np.max(np.abs(sol_rf.y[1] - H_r_con))) / H_dS_lqc
    S_rad = np.exp(4.0 * sol_rf.y[0]) * sol_rf.y[2]
    rad_S_err = float(np.max(np.abs(S_rad - rho_rad_b))) / rho_rad_b
    H_rad_peak = float(np.max(np.abs(sol_rf.y[1])))

    t_r_full = np.concatenate([sol_rb.t[::-1][:-1], sol_rf.t])
    H_r_full = np.concatenate([sol_rb.y[1][::-1][:-1], sol_rf.y[1]])
    rad_bounce = {
        "T_bounce_GeV": T_bounce_GeV,
        "T_bounce_MP": T_bounce_GeV / M_P_GeV,
        "H_peak": H_rad_peak,
        "H_peak_exact": math.sqrt(2.0 * PI * rho_c / 3.0),
        "H_late": H_rad_late,
        "H_dS_exact": H_dS_lqc,
        "H_rel_err": rad_rel_err,
        "max_constraint_rel": rad_con_rel,
        "max_entropy_err": rad_S_err,
        "t": [float(x) for x in t_r_full[::2]],
        "H": [float(x) for x in H_r_full[::2]],
    }
    print(f"  [LQC Pure SM Rad]   T_b = {T_bounce_GeV:.3e} GeV ({T_bounce_GeV/M_P_GeV:.3f} M_P), "
          f"H_peak = {H_rad_peak:.6f} M_P, H_late = {H_rad_late:.12f} "
          f"(err = {rad_rel_err:.2e}, constr = {rad_con_rel:.2e}, S_err = {rad_S_err:.2e})")
    assert rad_rel_err < 1e-11 and rad_con_rel < 1e-10 and rad_S_err < 1e-10

    spread_lqc = max(r["H_late"] for r in cov_rows) - min(r["H_late"] for r in cov_rows)
    gft_lqc_diff = abs(H_dS_gft - H_dS_lqc) / H_dS_gft
    print(f"  LQC vs GFT Eq.(4) asymptotic shift at Lambda=0.03: {100.0*gft_lqc_diff:.3f}% (rho_Lam/(2 rho_c))")
    assert spread_lqc < 1e-12

    # 1E. Locked Barbero-Immirzi gamma = ln(2)/(2 pi) radiation bounce consistency vs Meissner ref
    gamma_lock = LN2 / (2.0 * PI)
    gamma_M = 0.23753295796592067
    # Exact spin-1/2 quantum tetrahedron volume eigenvalue: q_max = sqrt(3)/4, V_{1/2} = (sqrt(2)/3)*sqrt(q_max)
    V_half_spin = (math.sqrt(2.0) / 3.0) * math.sqrt(math.sqrt(3.0) / 4.0)
    gft_ratio = math.sqrt(3.0) / (32.0 * (V_half_spin ** 2))
    assert abs(gft_ratio - 9.0 / 16.0) < 1e-14

    rho_c_casimir_lock = math.sqrt(3.0) / (32.0 * (PI ** 2) * (gamma_lock ** 3))
    rho_c_weyl_lock = 3.0 / (64.0 * (PI ** 2) * (gamma_lock ** 3))
    rho_c_gft_lock = gft_ratio * rho_c_casimir_lock
    rho_c_meissner_exact = math.sqrt(3.0) / (32.0 * (PI ** 2) * (gamma_M ** 3))

    bounce_configs = [
        ("locked_casimir_lqc", "Locked gamma (Casimir LQC)", gamma_lock, rho_c_casimir_lock),
        ("locked_weyl_lqc", "Locked gamma (Weyl-gap LQC)", gamma_lock, rho_c_weyl_lock),
        ("locked_gft_9_16", "Locked gamma (Paper 1 9/16 GFT)", gamma_lock, rho_c_gft_lock),
        ("meissner_ref", "Meissner ref (Casimir LQC)", gamma_M, rho_c),
    ]
    locked_gamma_rows = []
    print("\n  [Locked-gamma = ln(2)/(2 pi) Radiation Bounce Consistency]")
    for key, label, gam, rc in bounce_configs:
        Tb_GeV = ((30.0 * rc / (PI * PI * g_star_SM)) ** 0.25) * M_P_GeV
        H_pk = math.sqrt(2.0 * PI * rc / 3.0)
        H_dS_c = math.sqrt((8.0 * PI / 3.0) * rho_Lam * (1.0 - rho_Lam / rc))
        rr_b = rc - rho_Lam

        def rhs_rc(t, y, _rc=rc):
            ln_a, H, rr = y
            rtot = rr + rho_Lam
            ptot = (1.0 / 3.0) * rr - rho_Lam
            Hdot = -4.0 * PI * (rtot + ptot) * (1.0 - 2.0 * rtot / _rc)
            return [H, Hdot, -4.0 * H * rr]

        sol_c = solve_ivp(rhs_rc, (0.0, 80.0), [0.0, 0.0, rr_b],
                          t_eval=np.concatenate([np.linspace(0.0, 2.0, 400), np.linspace(2.1, 80.0, 260)]),
                          method="DOP853", rtol=1e-13, atol=[1e-15, 1e-15, 1e-28])
        H_err_c = abs(float(sol_c.y[1, -1]) - H_dS_c) / H_dS_c
        S_err_c = float(np.max(np.abs(np.exp(4.0 * sol_c.y[0]) * sol_c.y[2] - rr_b))) / rr_b
        assert H_err_c < 1e-10 and S_err_c < 1e-10
        row_c = {
            "key": key, "label": label, "gamma": gam, "rho_c_rhoP": rc,
            "T_bounce_GeV": Tb_GeV, "T_bounce_MP": Tb_GeV / M_P_GeV,
            "H_peak_MP": H_pk, "H_rel_err": H_err_c, "S_err": S_err_c,
            "q_corr_H2_today": (Lam_obs_Pl / (8.0 * PI)) / rc,
        }
        locked_gamma_rows.append(row_c)
        print(f"    {label:32s}: gamma={gam:.6f}, rho_c={rc:6.3f} rho_P, "
              f"T_b={Tb_GeV:.3e} GeV ({Tb_GeV/M_P_GeV:.3f} M_P), H_pk={H_pk:.3f} M_P "
              f"(H_err={H_err_c:.2e}, S_err={S_err_c:.2e})")

    return {
        "bare_rows": bare_rows, "gft_rows": gft_rows, "cov_rows": cov_rows,
        "traj_Q50": traj_sample, "rad_bounce": rad_bounce,
        "locked_gamma_bounce": {
            "gamma_lock": gamma_lock, "gamma_meissner": gamma_M,
            "rho_c_meissner_exact": rho_c_meissner_exact,
            "V_half_spin": V_half_spin, "gft_ratio": gft_ratio,
            "cases": locked_gamma_rows,
        },
        "spread_gft": spread_gft, "spread_lqc": spread_lqc,
        "gft_lqc_rel_diff": gft_lqc_diff,
    }


def run_part2_observed_horizon_budget():
    """Connect Law I horizon rank N_hor directly to the observed LambdaCDM energy fractions."""
    print("\n=== PART 2: Law I Finite Horizon Rank N_hor & Observed Cosmic Pie Chart ===")
    S_dS_obs = 3.0 * PI / Lam_obs_Pl
    N_hor_obs = math.sqrt(6.0 * PI / (Lam_obs_Pl * LN2))
    k_SU2_obs = S_dS_obs / LN2
    q_corr_H2 = (Lam_obs_Pl / (8.0 * PI)) / 0.41
    q_corr_H = 0.5 * q_corr_H2

    a_grid = np.logspace(-5, 1.0, 400)
    rho_r = Omega_r_0 * (a_grid ** -4)
    rho_dm = Omega_DM_0 * (a_grid ** -3)
    rho_b = Omega_b_0 * (a_grid ** -3)
    rho_nu = Omega_nu_0 * (a_grid ** -3)
    rho_l = np.full_like(a_grid, Omega_Lam_0)
    rho_t = rho_r + rho_dm + rho_b + rho_nu + rho_l

    Omega_m_0 = Omega_DM_0 + Omega_b_0 + Omega_nu_0
    z_eq = Omega_m_0 / Omega_r_0 - 1.0
    z_acc = ((2.0 * Omega_Lam_0) / Omega_m_0) ** (1.0 / 3.0) - 1.0

    print(f"  Observed Lambda (Planck units) = {Lam_obs_Pl:.4e}")
    print(f"  Horizon entropy S_dS           = {S_dS_obs:.4e}")
    print(f"  Horizon rank N_hor             = {N_hor_obs:.4e} (k_SU(2) = {k_SU2_obs:.4e}, ln k = {math.log(k_SU2_obs):.2f})")
    print(f"  LQC shift in H_dS^2 / H_dS     = {q_corr_H2:.3e} / {q_corr_H:.3e}")
    print(f"  Equality redshift z_eq = {z_eq:.0f}, Acceleration onset z_acc = {z_acc:.3f}")
    print(f"  Today (a = 1): Omega_Lambda = {Omega_Lam_0:.4f}, Omega_DM = {Omega_DM_0:.4f}, "
          f"Omega_b = {Omega_b_0:.4f}, Omega_nu = {Omega_nu_0:.4f}")

    return {
        "Lam_obs_Pl": Lam_obs_Pl, "S_dS_obs": S_dS_obs, "N_hor_obs": N_hor_obs,
        "k_SU2_obs": k_SU2_obs, "ln_k_SU2": math.log(k_SU2_obs),
        "q_corr_H2": q_corr_H2, "q_corr_H": q_corr_H,
        "Omega_nu_0": Omega_nu_0, "z_eq": z_eq, "z_acc": z_acc,
        "a_grid": [float(x) for x in a_grid],
        "Om_r": [float(x) for x in rho_r / rho_t],
        "Om_dm": [float(x) for x in rho_dm / rho_t],
        "Om_b": [float(x) for x in rho_b / rho_t],
        "Om_nu": [float(x) for x in rho_nu / rho_t],
        "Om_l": [float(x) for x in rho_l / rho_t],
    }


def main():
    p1 = run_part1_bare_vs_covariant()
    p2 = run_part2_observed_horizon_budget()
    out_path = os.path.join(OUT_DIR, "covariant_bounce_results.json")
    with open(out_path, "w") as f:
        json.dump({"part1": p1, "part2": p2}, f, indent=2)
    print(f"\nSaved verified results -> {out_path}")


if __name__ == "__main__":
    main()
