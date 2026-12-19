#!/usr/bin/env python3
"""
clock_dark_matter_and_remnants.py
================================================================================
Quantitative first-principles audit of zero-new-field Dark Matter inside
Causal Quantum Gravity:
  PART 1: Exact Klein-Gordon Pendulum Misalignment (w: -1 -> 0, Bessel invariant
          c_harm, anharmonic boost f_anh, exact isocurvature slope d ln Omega / d theta_i).
  PART 2: Zero-New-Field Complex-Sigma Majoron Audit (promoting Paper 2's
          Majorana seesaw scalar sigma from real to complex, with zero external
          clock scalar tau needed):
          - Self-contained 32D Lambda*(C^5) KO-dim 6, Connes first-order,
            exact U(1)_{B-L} covariance, Tr(D^2)/Tr(D^4) spectral invariants,
            and all 7 U(1)_{B-L} gauge/gravitational anomaly cancellations;
          - Exact 2-loop SM + 1-loop complex-sigma BSM RGEs fixing the Majoron
            decay constant f_sigma = v_sigma = M_3 / y_M(M_R) = 1.225e14 GeV
            alongside locked Higgs vacuum stability (m_H = 129.2 GeV, y_nu = 0.443);
          - Smooth lattice-QCD g_*(T)/g_*s(T) misalignment mass m_theta(f_sigma),
            potential instanton action S_inst, anharmonic CMB isocurvature ceiling
            H_inf^max & r_max, reheating headroom T_RH^max >> M_1, thermal
            U(1)_{B-L} restoration T_rest >> T_RH^max (zero cosmic strings),
            Higgs-portal decoupling T_dec(HH* -> JJ) & Delta N_eff = 0.0268,
            decays (J -> nu nu, 2-loop J -> gamma gamma), stellar cooling g_Jee,
            black-hole superradiance clearance, gravitational quality bound, and
            exact quantitative elimination of dynamical Barbero-Immirzi gamma(x).
  PART 3: Discrete Kostant-Shell Horizon Evaporation & N_c = 2 Planck Remnants
          using full Standard Model Page (1976) / Carr et al. (2021) Hawking
          emission and smooth SM g_*(T_ev).

Companion verification script for:
  "Cosmic History from Causal Quantum Gravity" (Dillon Berger)

Run cleanly under `python3 -W error`.
"""

import json
import math
import os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize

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
v_ew = 246.22
m_e_GeV = 0.51099895e-3
alpha_em = 1.0 / 137.035999
rho_c_pl = 0.41


# Smooth Standard Model g_*(T) and g_*s(T) table across e+e-, QCD crossover,
# charm/tau, bottom, and electroweak thresholds (Borsanyi et al. 2016 / Husdal 2016).
_T_GRID_GEV = np.array([
    1.0e-6, 3.0e-5, 1.0e-4, 2.0e-4, 5.0e-4, 1.0e-3, 1.0e-2, 5.0e-2,
    1.0e-1, 1.5e-1, 2.0e-1, 3.0e-1, 5.0e-1, 1.0e0, 2.0e0, 5.0e0,
    1.0e1, 3.0e1, 1.0e2, 2.0e2, 1.0e3, 1.0e19,
])
_GE_GRID = np.array([
    3.363, 3.363, 3.45, 4.50, 7.60, 10.75, 10.76, 13.0,
    17.5, 25.0, 42.0, 56.0, 62.5, 71.0, 77.5, 84.5,
    87.5, 93.0, 102.0, 106.2, 106.75, 106.75,
])
_GS_GRID = np.array([
    3.909, 3.909, 3.98, 4.95, 7.90, 10.75, 10.76, 13.0,
    17.5, 26.0, 44.0, 58.0, 63.5, 71.5, 77.5, 84.5,
    87.5, 93.0, 102.0, 106.2, 106.75, 106.75,
])
_LOGT_GRID = np.log10(_T_GRID_GEV)


def gstar_at_T(T_GeV):
    """Smooth Standard Model effective relativistic energy and entropy degrees of freedom."""
    lt = math.log10(max(T_GeV, 1.0e-6))
    ge = float(np.interp(lt, _LOGT_GRID, _GE_GRID))
    gs = float(np.interp(lt, _LOGT_GRID, _GS_GRID))
    return ge, gs


def _comm(A, B):
    return A @ B - B @ A


def _fermionic_ops_5():
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    c_s = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    cd_s = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    cs, cds = [], []
    for k in range(5):
        oc, ocd = np.array([[1.0]], dtype=complex), np.array([[1.0]], dtype=complex)
        for j in range(5):
            if j < k:
                oc, ocd = np.kron(oc, sz), np.kron(ocd, sz)
            elif j == k:
                oc, ocd = np.kron(oc, c_s), np.kron(ocd, cd_s)
            else:
                oc, ocd = np.kron(oc, I2), np.kron(ocd, I2)
        cs.append(oc)
        cds.append(ocd)
    return cs, cds


def run_part1_pendulum_wakeup_and_w_avg():
    """
    Integrate the exact dimensionless Klein-Gordon pendulum equation in a
    radiation-dominated background (H = 1/(2t), u = m * t):
        d^2 theta / du^2 + (3 / (2 u)) d theta / du + sin(theta) = 0
    Evaluates exact w(0.02) via dense_output, late-time <w>, comoving
    rho * a^3 constancy, exact Bessel invariant c_harm, anharmonic boost f_anh,
    and exact anharmonic isocurvature derivative d ln(Omega_DM) / d theta_i.
    """
    print("=== PART 1: Exact Klein-Gordon Pendulum Wakeup (w_theta: -1 -> 0) ===")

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
        th02, dth02 = sol.sol(0.02)
        k02, p02 = 0.5 * (dth02 ** 2), 1.0 - math.cos(th02)
        w_at_002 = float((k02 - p02) / (k02 + p02))
        return u_eval, th, rho, w, w_at_002, w_avg, inv_mean, inv_rel_std

    u_1, th_1, rho_1, w_1, w02_1, w_avg_1, inv_1, std_1 = integrate_theta(1.0, u_end=160.0)
    _, _, _, _, _, _, inv_tiny, _ = integrate_theta(0.01, u_end=160.0)
    c_harm = inv_tiny / (0.5 * 0.01 * 0.01)
    c_harm_exact = (2.0 ** 1.5) * (math.gamma(1.25) ** 2) / PI

    eps_th = 1.0e-3
    _, _, _, _, _, _, inv_p, _ = integrate_theta(1.0 + eps_th, u_end=160.0)
    _, _, _, _, _, _, inv_m, _ = integrate_theta(1.0 - eps_th, u_end=160.0)
    dlnOm_dth_1 = (math.log(inv_p) - math.log(inv_m)) / (2.0 * eps_th)

    print(f"  theta_i = 1.0 rad: w(u=0.02) = {w02_1:+.5f} (frozen -1), "
          f"late cycle-avg <w_theta> = {w_avg_1:+.5f} (exact CDM = 0), "
          f"a^3 * rho_theta constancy std = {std_1:.2e}")
    print(f"  c_harm = {c_harm:.6f} (exact Bessel = {c_harm_exact:.6f}), "
          f"d ln(Omega)/d theta_i (theta_i=1) = {dlnOm_dth_1:.4f} (harmonic = 2.0000)")
    assert abs(w_avg_1) < 0.015 and std_1 < 0.02 and abs(c_harm - c_harm_exact) / c_harm_exact < 1e-3

    anh_rows = []
    for th_i in [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 2.9]:
        _, _, _, _, _, wa, inv_m_i, _ = integrate_theta(th_i, u_end=160.0)
        f_anh = inv_m_i / (0.5 * th_i * th_i * c_harm)
        anh_rows.append({"theta_i": th_i, "w_avg": wa, "f_anharmonic": f_anh})
        print(f"    theta_i = {th_i:.1f} rad: <w_theta> = {wa:+.4f}, anharmonic boost f_anh = {f_anh:.3f}")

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


def _audit_ko6_and_anomalies_complex_sigma():
    """Self-contained 32D KO-dim 6, spectral trace, U(1)_{B-L} covariance, and anomaly check."""
    c5, cd5 = _fermionic_ops_5()
    I32 = np.eye(32, dtype=complex)
    gamma_F = np.diag([1.0 if bin(b).count("1") % 2 == 0 else -1.0 for b in range(32)]).astype(complex)
    x_ops = [c5[k] + cd5[k] for k in range(5)]
    C = x_ops[0] @ x_ops[1] @ x_ops[2] @ x_ops[3] @ x_ops[4]
    O_minus = c5[0] @ c5[1] @ c5[2] @ c5[3] @ c5[4]
    O_plus = cd5[4] @ cd5[3] @ cd5[2] @ cd5[1] @ cd5[0]

    def lift_u5(M):
        out = np.zeros((32, 32), dtype=complex)
        for i in range(5):
            for j in range(5):
                if abs(M[i, j]) > 1e-15:
                    out += M[i, j] * (cd5[i] @ c5[j])
        return out

    Y_sm = lift_u5(np.diag([-1/3, -1/3, -1/3, 0.5, 0.5]).astype(complex))
    N_F = sum(cd5[k] @ c5[k] for k in range(5))
    B_minus_L = (4.0 / 5.0) * Y_sm - (1.0 / 5.0) * (2.0 * N_F - 5.0 * I32)

    c_2_bits = [0b011, 0b101, 0b110]
    s_c = [1.0, -1.0, 1.0]
    w_1_bits = [0b10, 0b01]

    def rep_AF(lam, q_mat, m_mat):
        M = np.zeros((32, 32), dtype=complex)
        for cb in [0b100, 0b010, 0b001, 0b111]:
            M[(cb << 2) | 0b11, (cb << 2) | 0b11] = lam
            M[(cb << 2) | 0b00, (cb << 2) | 0b00] = np.conj(lam)
            i0, i1 = (cb << 2) | w_1_bits[0], (cb << 2) | w_1_bits[1]
            M[i0, i0], M[i0, i1] = q_mat[0, 0], q_mat[0, 1]
            M[i1, i0], M[i1, i1] = q_mat[1, 0], q_mat[1, 1]
        for wb in [0b00, 0b01, 0b10, 0b11]:
            M[(0b000 << 2) | wb, (0b000 << 2) | wb] = lam
            idxs = [(cb << 2) | wb for cb in c_2_bits]
            for r in range(3):
                for c in range(3):
                    M[idxs[r], idxs[c]] = s_c[r] * s_c[c] * m_mat[r, c]
        return M

    rng = np.random.default_rng(2026)

    def rand_AF():
        lam = complex(rng.standard_normal(), rng.standard_normal())
        q0, q1, q2, q3 = rng.standard_normal(4)
        q_mat = np.array([[q0 + 1j * q3, q2 + 1j * q1], [-q2 + 1j * q1, q0 - 1j * q3]], dtype=complex)
        m_mat = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        return rep_AF(lam, q_mat, m_mat)

    max_herm = max_JD = max_gam = max_ord1 = max_bl_cov = max_tr2 = max_tr4 = 0.0
    for _ in range(12):
        H = rng.standard_normal(2) + 1j * rng.standard_normal(2)
        sig = complex(rng.standard_normal(), rng.standard_normal())
        D_H = H[0] * cd5[3] + np.conj(H[0]) * c5[3] + H[1] * cd5[4] + np.conj(H[1]) * c5[4]
        D_M = sig * O_minus + np.conj(sig) * O_plus
        D_tot = D_H + D_M
        pi_a, pi_b = rand_AF(), rand_AF()
        b_opp = C @ pi_b.T @ C

        max_herm = max(max_herm, float(np.max(np.abs(D_tot - D_tot.conj().T))))
        max_JD = max(max_JD, float(np.max(np.abs(C @ D_tot.conj() @ C - D_tot))))
        max_gam = max(max_gam, float(np.max(np.abs(D_tot @ gamma_F + gamma_F @ D_tot))))
        max_ord1 = max(max_ord1, float(np.max(np.abs(_comm(_comm(D_tot, pi_a), b_opp)))))

        alpha = float(rng.uniform(0, 2 * PI))
        U_bl = np.diag(np.exp(1j * alpha * np.diag(B_minus_L)))
        D_rot = U_bl @ D_tot @ U_bl.conj().T
        D_exp = D_H + (sig * np.exp(2j * alpha)) * O_minus + (np.conj(sig) * np.exp(-2j * alpha)) * O_plus
        max_bl_cov = max(max_bl_cov, float(np.max(np.abs(D_rot - D_exp))))

        H2, s2 = float(np.vdot(H, H).real), float(abs(sig) ** 2)
        D2 = D_tot @ D_tot
        tr2 = float(np.real(np.trace(D2)))
        tr4 = float(np.real(np.trace(D2 @ D2)))
        max_tr2 = max(max_tr2, abs(tr2 - (32.0 * H2 + 2.0 * s2)) / (32.0 * H2 + 2.0 * s2))
        max_tr4 = max(max_tr4, abs(tr4 - (32.0 * H2 * H2 + 8.0 * H2 * s2 + 2.0 * s2 * s2)) / (32.0 * H2 * H2 + 8.0 * H2 * s2 + 2.0 * s2 * s2))

    # All 7 U(1)_{B-L} anomaly coefficients on one SM + nu_R generation
    weyl_reps = [
        (6, 1.0, 1.5,  1.0/6.0,  1.0/3.0),
        (3, 0.5, 0.0, -2.0/3.0, -1.0/3.0),
        (3, 0.5, 0.0,  1.0/3.0, -1.0/3.0),
        (2, 0.0, 0.5, -1.0/2.0, -1.0),
        (1, 0.0, 0.0,  1.0,      1.0),
        (1, 0.0, 0.0,  0.0,      1.0),
    ]
    anom = {
        "SU3_sq_BL": sum(t3 * bl for _, t3, _, _, bl in weyl_reps),
        "SU2_sq_BL": sum(t2 * bl for _, _, t2, _, bl in weyl_reps),
        "Y_sq_BL": sum(d * (y ** 2) * bl for d, _, _, y, bl in weyl_reps),
        "Y_BL_sq": sum(d * y * (bl ** 2) for d, _, _, y, bl in weyl_reps),
        "BL_cube": sum(d * (bl ** 3) for d, _, _, _, bl in weyl_reps),
        "grav_BL": sum(d * bl for d, _, _, _, bl in weyl_reps),
    }
    anom["EM_sq_BL"] = anom["SU2_sq_BL"] + anom["Y_sq_BL"]
    max_anom = max(abs(v) for v in anom.values())
    assert max(max_herm, max_JD, max_gam, max_ord1, max_bl_cov, max_tr2, max_tr4, max_anom) < 1e-13
    return {
        "herm_err": max_herm, "JD_err": max_JD, "anticomm_gamma_err": max_gam,
        "order1_err": max_ord1, "U1_BL_cov_err": max_bl_cov,
        "Tr_D2_rel_err": max_tr2, "Tr_D4_rel_err": max_tr4, "max_anomaly_err": max_anom,
    }


def _audit_complex_sigma_rges():
    """Exact 2-loop SM + 1-loop complex-sigma BSM RGEs from M_P to M_R = 1e14 GeV and M_t."""
    M_t, M_P, M_R = 172.69, 1.2209e19, 1.0e14
    t_P, t_R = math.log(M_P / M_t), math.log(M_R / M_t)
    gp_Mt, g2_Mt, g3_Mt, yt_Mt, lam_Mt = 0.35830, 0.64779, 1.1666, 0.9355, 0.12604
    g1_Mt = math.sqrt(5.0 / 3.0) * gp_Mt
    l1 = 1.0 / (16.0 * PI * PI)
    l2 = l1 * l1
    b_sm = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
    B_sm = np.array([[199 / 50, 27 / 10, 44 / 5], [9 / 10, 35 / 6, 12.0], [11 / 10, 9 / 2, -26.0]])
    c_yt = np.array([17 / 10, 3 / 2, 2.0])

    def rhs_sm(t, y):
        g1, g2, g3, yt, lam = y
        gp2, g22, g32, yt2 = 0.6 * g1 * g1, g2 * g2, g3 * g3, yt * yt
        g = np.array([g1, g2, g3])
        dg = l1 * b_sm * g ** 3 + l2 * g ** 3 * (B_sm @ (g * g) - c_yt * yt2)
        dyt_1 = yt * (4.5 * yt2 - 8.0 * g32 - 2.25 * g22 - (17.0 / 12.0) * gp2)
        dyt_2 = yt * (
            -12.0 * yt2 ** 2 + 6.0 * lam ** 2 - 12.0 * lam * yt2
            + yt2 * ((131.0 / 16.0) * gp2 + (225.0 / 16.0) * g22 + 36.0 * g32)
            + (1187.0 / 216.0) * gp2 ** 2 - 0.75 * gp2 * g22 + (19.0 / 9.0) * gp2 * g32
            - (23.0 / 4.0) * g22 ** 2 + 9.0 * g22 * g32 - 108.0 * g32 ** 2
        )
        dlam_1 = 24 * lam ** 2 + 12 * lam * yt2 - 6 * yt2 ** 2 - 3 * lam * (3 * g22 + gp2) + (3 / 8) * (2 * g22 ** 2 + (g22 + gp2) ** 2)
        dlam_2 = (
            -312 * lam ** 3 - 144 * lam ** 2 * yt2 - 3 * lam * yt2 ** 2 + 30 * yt2 ** 3 + 36 * lam ** 2 * (3 * g22 + gp2)
            + lam * ((629 / 24) * gp2 ** 2 + (39 / 4) * gp2 * g22 - (73 / 8) * g22 ** 2)
            + lam * yt2 * ((85 / 6) * gp2 + (45 / 2) * g22 + 80 * g32) - yt2 ** 2 * ((8 / 3) * gp2 + 32 * g32)
            + yt2 * (-(19 / 4) * gp2 ** 2 + (21 / 2) * gp2 * g22 - (9 / 4) * g22 ** 2)
            - (379 / 48) * gp2 ** 3 - (559 / 48) * gp2 ** 2 * g22 - (289 / 48) * gp2 * g22 ** 2 + (305 / 16) * g22 ** 3
        )
        return [dg[0], dg[1], dg[2], l1 * dyt_1 + l2 * dyt_2, l1 * dlam_1 + l2 * dlam_2]

    def rhs_complex_sigma(t, y):
        # Complex singlet Phi = (v_sigma + rho_sigma) / sqrt(2) * exp(i theta)
        # V = lam_H |H|^4 + lam_p |H|^2 |Phi|^2 + lam_sig |Phi|^4
        # L_Maj = -(1/2) (sqrt(2) y_M) Phi nu_R^c nu_R^c + h.c.  (so M_R = y_M v_sigma)
        g1, g2, g3, yt, lam, lp, ls, ynu, yM = y
        base = rhs_sm(t, [g1, g2, g3, yt, lam])
        gp2, g22, yt2, ynu2, yM2 = 0.6 * g1 * g1, g2 * g2, yt * yt, ynu * ynu, yM * yM
        return [
            base[0], base[1], base[2], base[3] + l1 * yt * ynu2,
            base[4] + l1 * (4.0 * lam * ynu2 - 2.0 * ynu2 ** 2 + 1.0 * lp * lp),
            l1 * (lp * (12 * lam + 8 * ls + 4 * lp + 6 * yt2 + 2 * ynu2 + 2 * yM2 - 4.5 * g22 - 1.5 * gp2) - 8.0 * ynu2 * yM2),
            l1 * (20 * ls * ls + 2 * lp * lp + 4 * ls * yM2 - 4 * yM2 ** 2),
            l1 * ynu * (2.5 * ynu2 + 3.0 * yt2 + 1.0 * yM2 - 2.25 * g22 - 0.75 * gp2),
            l1 * yM * (3.0 * yM2 + 2.0 * ynu2),
        ]

    sol_up = solve_ivp(rhs_sm, (0.0, t_P), [g1_Mt, g2_Mt, g3_Mt, yt_Mt, lam_Mt], method="DOP853", rtol=1e-11)
    g1P, g2P, g3P, _, _ = sol_up.y[:, -1]
    g2P_sq = g2P * g2P
    pole_fac = 125.20 / (math.sqrt(2.0 * 0.12604) * v_ew)

    rge_rows = []
    for rho in [1.0, 1.1, 1.2, 1.24, 1.245, 1.3]:
        a_r, b_r = 3.0 + rho * rho, 3.0 + rho ** 4
        lamH_P = 4.0 * (b_r / (a_r * a_r)) * g2P_sq
        lamp_P = 16.0 * (rho * rho / a_r) * g2P_sq
        lams_P = 8.0 * g2P_sq
        yM_P = 2.0 * g2P
        lo, hi = 0.25, 0.70
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            s1 = solve_ivp(rhs_complex_sigma, (t_P, t_R),
                           [g1P, g2P, g3P, mid, lamH_P, lamp_P, lams_P, rho * mid, yM_P],
                           method="DOP853", rtol=1e-9)
            yd = s1.y[:, -1]
            lam_eff = yd[4] - (yd[5] ** 2) / (4.0 * yd[6])
            s2 = solve_ivp(rhs_sm, (t_R, 0.0), [yd[0], yd[1], yd[2], yd[3], lam_eff],
                           method="DOP853", rtol=1e-9)
            if s2.y[3, -1] < yt_Mt:
                lo = mid
            else:
                hi = mid
        ytP_sc = 0.5 * (lo + hi)
        s1 = solve_ivp(rhs_complex_sigma, (t_P, t_R),
                       [g1P, g2P, g3P, ytP_sc, lamH_P, lamp_P, lams_P, rho * ytP_sc, yM_P],
                       method="DOP853", rtol=1e-10)
        yd = s1.y[:, -1]
        lam_eff = yd[4] - (yd[5] ** 2) / (4.0 * yd[6])
        s2 = solve_ivp(rhs_sm, (t_R, 0.0), [yd[0], yd[1], yd[2], yd[3], lam_eff],
                       method="DOP853", rtol=1e-10)
        mH = math.sqrt(max(2.0 * float(s2.y[4, -1]), 0.0)) * v_ew * pole_fac
        stable = bool(np.min(s1.y[4]) > 0.0 and np.min(s1.y[6]) > 0.0 and np.min(s2.y[4]) > 0.0 and lam_eff > 0.0)
        lam_p_R, lam_s_R, ynu_R, yM_R = float(yd[5]), float(yd[6]), float(yd[7]), float(yd[8])
        v_sig = M_R / yM_R
        m_rho = math.sqrt(max(2.0 * lam_s_R, 0.0)) * v_sig
        rge_rows.append({
            "rho": rho, "mH_GeV": mH, "lam_eff_MR": float(lam_eff), "stable": stable,
            "lam_p_MR": lam_p_R, "lam_s_MR": lam_s_R, "y_nu_MR": ynu_R, "y_M_MR": yM_R,
            "v_sigma_GeV": v_sig, "m_rho_GeV": m_rho,
        })
    return rge_rows


def run_part2_complex_sigma_majoron_and_bounds(c_harm_bessel, f_anh_1, dlnOm_dth_1):
    """
    Full first-principles audit of Complex-Sigma Majoron DM (zero new fields
    beyond Paper 2), smooth-g_* misalignment curve f(m_theta), anharmonic
    Planck CMB isocurvature ceiling, thermalization / symmetry restoration,
    decays / cooling, BH superradiance, and elimination of dynamical gamma(x).
    """
    print("\n=== PART 2: Complex-Sigma Majoron DM (Zero New Fields), Bounds & Immirzi Elimination ===")
    ko6 = _audit_ko6_and_anomalies_complex_sigma()
    print(f"  32D Complex-sigma KO-dim 6: herm={ko6['herm_err']:.1e}, JD={ko6['JD_err']:.1e}, "
          f"{{D,gam}}={ko6['anticomm_gamma_err']:.1e}, ord1={ko6['order1_err']:.1e}, "
          f"U(1)_BL cov={ko6['U1_BL_cov_err']:.1e}, Tr(D^4)={ko6['Tr_D4_rel_err']:.1e}, max anom={ko6['max_anomaly_err']:.1e}")

    rge_rows = _audit_complex_sigma_rges()
    for r in rge_rows:
        print(f"  [Complex-sigma RGE] rho={r['rho']:5.3f}: m_H={r['mH_GeV']:6.2f} GeV, "
              f"lam_eff={r['lam_eff_MR']:+.5f}, stable={str(r['stable']):5s}, "
              f"y_nu={r['y_nu_MR']:.4f}, y_M={r['y_M_MR']:.4f}, v_sigma={r['v_sigma_GeV']:.3e} GeV")
    bench_rge = [r for r in rge_rows if abs(r["rho"] - 1.24) < 1e-9][0]
    assert bench_rge["stable"]
    f_sigma_GeV = bench_rge["v_sigma_GeV"]
    lam_p_R = bench_rge["lam_p_MR"]
    lam_s_R = bench_rge["lam_s_MR"]
    m_rho_GeV = bench_rge["m_rho_GeV"]
    ynu_R = bench_rge["y_nu_MR"]
    yM_R = bench_rge["y_M_MR"]

    def solve_T_osc(m_eV):
        m_GeV = m_eV * 1.0e-9
        T_osc = 1.0
        for _ in range(8):
            g_e, g_s = gstar_at_T(T_osc)
            H_over_T2 = math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * g_e) / M_P_GeV
            T_osc = math.sqrt(m_GeV / (3.0 * H_over_T2))
        g_e, g_s = gstar_at_T(T_osc)
        return T_osc, g_e, g_s

    def exact_f_dial_GeV(m_eV, theta_i=1.0, f_anh=None):
        if f_anh is None:
            f_anh = f_anh_1
        m_GeV = m_eV * 1.0e-9
        _, g_e, g_s = solve_T_osc(m_eV)
        H_over_T2 = math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * g_e) / M_P_GeV
        s_over_T3 = (2.0 * PI * PI / 45.0) * g_s
        pref = 0.5 * c_harm_bessel * f_anh * (theta_i ** 2) * (m_GeV ** 0.5) * ((2.0 * H_over_T2) ** 1.5) / s_over_T3
        return math.sqrt(rho_DM0_GeV4 / (pref * s0_GeV3))

    def solve_m_for_f(f_GeV, theta_i=1.0):
        lo, hi = 1.0e-30, 1.0e2
        for _ in range(90):
            mid = math.sqrt(lo * hi)
            if exact_f_dial_GeV(mid, theta_i=theta_i) > f_GeV:
                lo = mid
            else:
                hi = mid
        return math.sqrt(lo * hi)

    P_R = 2.10e-9
    beta_iso_max = 0.038

    def isocurvature_bounds(f_GeV):
        H_inf_harm = PI * f_GeV * math.sqrt((beta_iso_max / (1.0 - beta_iso_max)) * P_R)
        r_harm = (2.0 * (H_inf_harm ** 2) / (PI * PI * (M_Pl_red ** 2))) / P_R
        H_inf = (2.0 * PI * f_GeV / dlnOm_dth_1) * math.sqrt((beta_iso_max / (1.0 - beta_iso_max)) * P_R)
        r_max = (2.0 * (H_inf ** 2) / (PI * PI * (M_Pl_red ** 2))) / P_R
        T_RH = ((90.0 / (PI * PI * g_star_SM)) ** 0.25) * math.sqrt(H_inf * M_Pl_red)
        return H_inf, r_max, r_harm, T_RH

    # Primary Zero-New-Field Benchmark: Complex-Sigma Majoron (f_sigma = v_sigma = 1.225e14 GeV)
    m_maj_eV = solve_m_for_f(f_sigma_GeV, theta_i=1.0)
    m_maj_GeV = m_maj_eV * 1.0e-9
    T_osc_maj, ge_maj, gs_maj = solve_T_osc(m_maj_eV)
    S_inst_maj_MP = math.log((M_P_GeV ** 4) / ((m_maj_GeV ** 2) * (f_sigma_GeV ** 2)))
    S_inst_maj_MPl = math.log((M_Pl_red ** 4) / ((m_maj_GeV ** 2) * (f_sigma_GeV ** 2)))
    V_max_maj_MP4 = 2.0 * (m_maj_GeV ** 2) * (f_sigma_GeV ** 2) / (M_P_GeV ** 4)
    H_inf_maj, r_max_maj, r_harm_maj, T_RH_maj = isocurvature_bounds(f_sigma_GeV)

    # Symmetry restoration, Higgs-portal decoupling, Delta N_eff, decays & stellar cooling:
    T_rest_H = math.sqrt(6.0 * lam_s_R / lam_p_R) * f_sigma_GeV
    T_rest_full = math.sqrt(lam_s_R / (lam_p_R / 6.0 + lam_s_R / 3.0 + (yM_R ** 2) / 6.0)) * f_sigma_GeV

    def gamma_HH_JJ(T):
        c_eff = lam_p_R / (2.0 * lam_s_R)
        return (2.0 / (32.0 * PI)) * (c_eff ** 2) * (12.0 * (T ** 2) / (f_sigma_GeV ** 4)) * (1.202 / (PI * PI)) * (T ** 3)

    def H_rad(T):
        return 1.66 * math.sqrt(g_star_SM) * (T ** 2) / M_P_GeV

    lo, hi = 1.0e10, 1.0e16
    for _ in range(70):
        mid = math.sqrt(lo * hi)
        if gamma_HH_JJ(mid) < H_rad(mid):
            lo = mid
        else:
            hi = mid
    T_dec_HH = math.sqrt(lo * hi)
    gamma_over_H_M1 = gamma_HH_JJ(1.87e10) / H_rad(1.87e10)
    dNeff_therm = (4.0 / 7.0) * ((43.0 / (4.0 * g_star_SM)) ** (4.0 / 3.0))

    m_nu_heavy = 0.0538e-9
    tau_nu_hyp_over_t0 = (1.0 / (((m_maj_GeV * (m_nu_heavy ** 2)) / (16.0 * PI * (f_sigma_GeV ** 2))) * GeV_to_inv_s)) / age_univ_s
    g_Jgg = (alpha_em / (4.0 * PI)) * (1.0 / (16.0 * PI * PI)) * ((ynu_R ** 2) / f_sigma_GeV) * ((m_maj_GeV / m_e_GeV) ** 2)
    tau_gg_over_t0 = (1.0 / (((g_Jgg ** 2) * (m_maj_GeV ** 3) / (64.0 * PI)) * GeV_to_inv_s)) / age_univ_s
    g_Jee_max = (m_e_GeV / (16.0 * PI * PI * f_sigma_GeV)) * (ynu_R ** 2)

    print(f"\n  [COMPLEX-SIGMA MAJORON BENCHMARK] f_sigma = v_sigma = {f_sigma_GeV:.3e} GeV (m_rho = {m_rho_GeV:.3e} GeV):")
    print(f"    m_theta = {m_maj_eV:.3e} eV (T_osc = {T_osc_maj*1e3:.1f} MeV, g_* = {ge_maj:.1f}, g_*s = {gs_maj:.1f})")
    print(f"    Lyman-alpha margin = {m_maj_eV/2e-20:.2e}x | Above stellar BH SR (2e-11 eV) by {m_maj_eV/2e-11:.1f}x")
    print(f"    S_inst(M_P) = {S_inst_maj_MP:.1f} (M_Pl: {S_inst_maj_MPl:.1f}), V_max/M_P^4 = {V_max_maj_MP4:.2e}")
    print(f"    Anharmonic isocurvature: H_inf < {H_inf_maj:.3e} GeV => r < {r_max_maj:.2e} (harm: {r_harm_maj:.2e})")
    print(f"    T_RH^max = {T_RH_maj:.3e} GeV ({T_RH_maj/7.928e10:.0f}x above M_1 = 7.93e10 GeV)")
    print(f"    Symmetry restoration T_rest = {T_rest_H:.3e} GeV ({T_rest_H/T_RH_maj:.2f}x T_RH^max; full bath {T_rest_full:.3e} GeV)")
    print(f"    Higgs-portal decoupling T_dec(HH->JJ) = {T_dec_HH:.3e} GeV (at M_1: Gamma/H = {gamma_over_H_M1:.2e}); thermal Delta N_eff = {dNeff_therm:.4f}")
    print(f"    Decays/Cooling: J->nu nu forbidden (hyp tau/t0 = {tau_nu_hyp_over_t0:.2e}); J->gg tau/t0 = {tau_gg_over_t0:.2e}; g_Jee <= {g_Jee_max:.2e}")

    # Reference Lyman-alpha floor benchmark (generic high-f periodic dial, for comparison):
    m_ly_eV = 2.0e-20
    f_ly_GeV = exact_f_dial_GeV(m_ly_eV, theta_i=1.0)
    H_inf_ly, r_max_ly, r_harm_ly, T_RH_ly = isocurvature_bounds(f_ly_GeV)
    S_inst_ly_MP = math.log((M_P_GeV ** 4) / (((m_ly_eV * 1e-9) ** 2) * (f_ly_GeV ** 2)))
    print(f"\n  [Lyman-alpha floor ref] m = {m_ly_eV:.1e} eV => f = {f_ly_GeV:.3e} GeV, "
          f"S_inst = {S_inst_ly_MP:.1f}, H_inf < {H_inf_ly:.3e} GeV, r < {r_max_ly:.2e}, T_RH^max = {T_RH_ly:.2e} GeV")

    # Quantitative elimination of dynamical Barbero-Immirzi gamma(x):
    f_imm_holst = math.sqrt(1.5) * M_Pl_red
    f_imm_ny = math.sqrt(3.0) * M_Pl_red
    m_imm_holst = solve_m_for_f(f_imm_holst, theta_i=1.0)
    m_imm_ny = solve_m_for_f(f_imm_ny, theta_i=1.0)
    _, g_e_ly, g_s_ly = solve_T_osc(m_ly_eV)
    H_over_T2_ly = math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * g_e_ly) / M_P_GeV
    s_over_T3_ly = (2.0 * PI * PI / 45.0) * g_s_ly
    pref_ly = 0.5 * c_harm_bessel * ((m_ly_eV * 1e-9) ** 0.5) * ((2.0 * H_over_T2_ly) ** 1.5) / s_over_T3_ly
    theta_imm_holst = math.sqrt(rho_DM0_GeV4 / (pref_ly * (f_imm_holst ** 2) * s0_GeV3))
    theta_imm_ny = math.sqrt(rho_DM0_GeV4 / (pref_ly * (f_imm_ny ** 2) * s0_GeV3))
    print(f"\n  [Eliminated Dynamical Immirzi gamma(x)]")
    print(f"    Holst f = sqrt(3/2) M_Pl = {f_imm_holst:.3e} GeV => m = {m_imm_holst:.2e} eV (or theta_i = {theta_imm_holst:.4f}, {1/theta_imm_holst:.0f}x tuning)")
    print(f"    Nieh-Yan f = sqrt(3) M_Pl = {f_imm_ny:.3e} GeV => m = {m_imm_ny:.2e} eV (or theta_i = {theta_imm_ny:.4f}, {1/theta_imm_ny:.0f}x tuning)")

    m_scan = np.logspace(-22, -5, 90)
    f_scan = [float(exact_f_dial_GeV(m)) for m in m_scan]
    r_scan = [float(isocurvature_bounds(fv)[1]) for fv in f_scan]

    return {
        "ko6_complex_sigma": ko6,
        "rge_rows": rge_rows,
        "c_harm_bessel": c_harm_bessel,
        "f_anh_1": f_anh_1,
        "dlnOm_dth_1": dlnOm_dth_1,
        "majoron": {
            "rho_bench": bench_rge["rho"], "mH_GeV": bench_rge["mH_GeV"],
            "lam_eff_MR": bench_rge["lam_eff_MR"], "y_nu_MR": ynu_R, "y_M_MR": yM_R,
            "lam_p_MR": lam_p_R, "lam_s_MR": lam_s_R, "m_rho_GeV": m_rho_GeV,
            "f_sigma_GeV": f_sigma_GeV, "f_sigma_Pl": f_sigma_GeV / M_P_GeV,
            "m_theta_eV": m_maj_eV, "T_osc_MeV": T_osc_maj * 1.0e3,
            "g_star_osc": ge_maj, "g_stars_osc": gs_maj,
            "S_inst_MP": S_inst_maj_MP, "S_inst_MPl": S_inst_maj_MPl,
            "V_max_over_MP4": V_max_maj_MP4,
            "H_inf_max_GeV": H_inf_maj, "r_max": r_max_maj, "r_max_harm": r_harm_maj,
            "T_RH_max_GeV": T_RH_maj, "T_rest_H_GeV": T_rest_H, "T_rest_full_GeV": T_rest_full,
            "T_dec_HH_GeV": T_dec_HH, "gamma_HH_over_H_at_M1": gamma_over_H_M1,
            "dNeff_thermal_majoron": dNeff_therm,
            "tau_nu_hyp_over_t0": tau_nu_hyp_over_t0, "tau_gg_over_t0": tau_gg_over_t0,
            "g_Jee_max": g_Jee_max,
        },
        "lyman_alpha_ref": {
            "m_eV": m_ly_eV, "f_GeV": f_ly_GeV, "S_inst_MP": S_inst_ly_MP,
            "H_inf_max_GeV": H_inf_ly, "r_max": r_max_ly, "T_RH_max_GeV": T_RH_ly,
        },
        "immirzi_eliminated": {
            "f_holst_GeV": f_imm_holst, "m_holst_eV": m_imm_holst, "theta_holst_ly": theta_imm_holst,
            "f_ny_GeV": f_imm_ny, "m_ny_eV": m_imm_ny, "theta_ny_ly": theta_imm_ny,
        },
        "m_scan_eV": [float(x) for x in m_scan], "f_scan_GeV": f_scan, "r_scan": r_scan,
    }


def run_part3_discrete_kostant_evaporation_and_remnants():
    """
    Exact discrete Schwarzschild horizon spectrum on a single Kostant fuzzy 2-sphere
    (N_c -> N_c - 1) down to N_c = 2, plus full Standard Model Page (1976) /
    Carr et al. (2021) Hawking evaporation with smooth SM g_*(T_ev).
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

    M_rem_tet_MP = 2.0 * c_M * math.sqrt(2.0)
    M_rem_tet_g = M_rem_tet_MP * M_P_g
    spacing_km = ((M_rem_tet_g / rho_DM_local_g_cm3) ** (1.0 / 3.0)) / 1.0e5
    print(f"  Minimal 4-face j_0=1/2 pyramid: M_rem = 2 M(2) = {M_rem_tet_MP:.4f} M_P ({M_rem_tet_g:.2e} g), "
          f"local DM = 1 relic per ({spacing_km:.1f} km)^3")

    alpha_SM = 4.0 * 7.42e-5 + 45.0 * 8.18e-5 + 12.0 * 3.37e-5 + 3.8e-6
    c_ev_SM = 1.0 / (3.0 * alpha_SM)   # 76.00
    T_DM_eff = (4.0 / 3.0) * (rho_DM0_GeV4 / s0_GeV3)  # 0.583 eV

    def eval_pbh_point(M_i_g):
        t_ev_s = c_ev_SM * ((M_i_g / M_P_g) ** 3) * t_P_s
        g_e, g_s = 106.75, 106.75
        for _ in range(6):
            T_ev_GeV = math.sqrt(0.3011 * M_P_GeV / (math.sqrt(g_e) * t_ev_s * GeV_to_inv_s))
            g_e, g_s = gstar_at_T(T_ev_GeV)
        T_ev_GeV = math.sqrt(0.3011 * M_P_GeV / (math.sqrt(g_e) * t_ev_s * GeV_to_inv_s))
        ratio_dump = (M_i_g / M_rem_tet_g) * (T_DM_eff / T_ev_GeV) * (g_s / g_e)
        tau_wh_s = ((M_i_g / M_P_g) ** 4) * t_P_s
        return t_ev_s, T_ev_GeV, ratio_dump, tau_wh_s

    M_i_BBN_g = M_P_g * ((1.0 / (c_ev_SM * t_P_s)) ** (1.0 / 3.0))
    pbh_rows = []
    Mi_grid = np.logspace(-4, 11, 80)
    dump_grid, tev_grid = [], []
    for M_i_g in Mi_grid:
        tev, _, dmp, _ = eval_pbh_point(M_i_g)
        tev_grid.append(float(tev))
        dump_grid.append(float(dmp))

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


def run_part2b_majoron_quality_and_couplings(part2_res):
    """
    PART 2B: All-orders perturbative U(1)_{B-L} spectral protection, radial-mode-
    backreacted Euclidean wormhole ODE quality audit at the locked (f_sigma, lambda_sigma),
    and 98 kHz laboratory coupling comparison (DMRadio, CASPEr-Wind).
    """
    print("\n=== PART 2B: Majoron Quality (Spectral Protection + Backreacted Wormhole ODE) & 98 kHz Couplings ===")
    maj = part2_res["majoron"]
    f_sigma_GeV = maj["f_sigma_GeV"]
    lam_s_MR = maj["lam_s_MR"]
    m_maj_eV = maj["m_theta_eV"]
    m_maj_GeV = m_maj_eV * 1.0e-9
    y_nu_MR = maj["y_nu_MR"]

    # 1. All-orders perturbative U(1)_{B-L} spectral protection (D^2 .. D^20) & 2D SM-invariant Order-One nullspace
    c5, cd5 = _fermionic_ops_5()
    I32 = np.eye(32, dtype=complex)
    gamma_F = np.diag([1.0 if bin(b).count("1") % 2 == 0 else -1.0 for b in range(32)]).astype(complex)
    x_ops = [c5[k] + cd5[k] for k in range(5)]
    C = x_ops[0] @ x_ops[1] @ x_ops[2] @ x_ops[3] @ x_ops[4]
    Cinv = C.conj().T
    O_minus = c5[0] @ c5[1] @ c5[2] @ c5[3] @ c5[4]
    O_plus = O_minus.conj().T

    def lift_u5(M):
        out = np.zeros((32, 32), dtype=complex)
        for i in range(5):
            for j in range(5):
                if abs(M[i, j]) > 1e-15:
                    out += M[i, j] * (cd5[i] @ c5[j])
        return out

    # Fourier harmonics of Tr(D_tot(H, |sigma| e^{i phi})^{2k}) for k = 1..10
    Hu = np.array([0.42 + 0.18j, 0.71 - 0.33j], dtype=complex)
    D_H = Hu[0] * cd5[3] + np.conj(Hu[0]) * c5[3] + Hu[1] * cd5[4] + np.conj(Hu[1]) * c5[4]
    n_phi = 32
    phis = np.linspace(0.0, 2.0 * PI, n_phi, endpoint=False)
    tr_vals = np.zeros((10, n_phi), dtype=complex)
    for ip, phi in enumerate(phis):
        sig = 0.85 * np.exp(1j * phi)
        D = D_H + sig * O_minus + np.conj(sig) * O_plus
        D2 = D @ D
        cur = D2.copy()
        for k in range(10):
            tr_vals[k, ip] = np.trace(cur)
            if k < 9:
                cur = cur @ D2
    max_fourier_ratio = 0.0
    for k in range(10):
        fft = np.fft.fft(tr_vals[k]) / n_phi
        c0 = abs(fft[0])
        rmax = float(np.max(np.abs(fft[1:16])) / max(c0, 1e-30))
        max_fourier_ratio = max(max_fourier_ratio, rmax)
    assert max_fourier_ratio < 1e-13

    # Exact SM-invariant, Hermitian, J-even, gamma_F-odd, Connes Order-One subspace on 32D
    c_2_bits = [0b011, 0b101, 0b110]
    s_c = [1.0, -1.0, 1.0]
    w_1_bits = [0b10, 0b01]

    def rep_AF(lam, q_mat, m_mat):
        M = np.zeros((32, 32), dtype=complex)
        for cb in [0b100, 0b010, 0b001, 0b111]:
            M[(cb << 2) | 0b11, (cb << 2) | 0b11] = lam
            M[(cb << 2) | 0b00, (cb << 2) | 0b00] = np.conj(lam)
            i0, i1 = (cb << 2) | w_1_bits[0], (cb << 2) | w_1_bits[1]
            M[i0, i0], M[i0, i1] = q_mat[0, 0], q_mat[0, 1]
            M[i1, i0], M[i1, i1] = q_mat[1, 0], q_mat[1, 1]
        for wb in [0b00, 0b01, 0b10, 0b11]:
            M[(0b000 << 2) | wb, (0b000 << 2) | wb] = lam
            idxs = [(cb << 2) | wb for cb in c_2_bits]
            for r in range(3):
                for c in range(3):
                    M[idxs[r], idxs[c]] = s_c[r] * s_c[c] * m_mat[r, c]
        return M

    Z2, Z3 = np.zeros((2, 2), dtype=complex), np.zeros((3, 3), dtype=complex)
    af_basis = [rep_AF(1.0, Z2, Z3), rep_AF(1j, Z2, Z3)]
    for q in [
        np.array([[1, 0], [0, 1]], dtype=complex),
        np.array([[1j, 0], [0, -1j]], dtype=complex),
        np.array([[0, 1], [-1, 0]], dtype=complex),
        np.array([[0, 1j], [1j, 0]], dtype=complex),
    ]:
        af_basis.append(rep_AF(0.0, q, Z3))
    for r in range(3):
        for c in range(3):
            m1 = np.zeros((3, 3), dtype=complex); m1[r, c] = 1.0
            m2 = np.zeros((3, 3), dtype=complex); m2[r, c] = 1j
            af_basis.append(rep_AF(0.0, Z2, m1))
            af_basis.append(rep_AF(0.0, Z2, m2))

    # Build SM generators (8 SU(3) + 3 SU(2) + 1 U(1)_Y)
    sm_5 = []
    for lam in [
        [[0, 1, 0], [1, 0, 0], [0, 0, 0]], [[0, -1j, 0], [1j, 0, 0], [0, 0, 0]],
        [[1, 0, 0], [0, -1, 0], [0, 0, 0]], [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
        [[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
        [[0, 0, 0], [0, 0, -1j], [0, 1j, 0]],
        [[1 / math.sqrt(3), 0, 0], [0, 1 / math.sqrt(3), 0], [0, 0, -2 / math.sqrt(3)]],
    ]:
        M5 = np.zeros((5, 5), dtype=complex); M5[:3, :3] = 0.5 * np.array(lam, dtype=complex)
        sm_5.append(M5)
    for sig in [[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]:
        M5 = np.zeros((5, 5), dtype=complex); M5[3:, 3:] = 0.5 * np.array(sig, dtype=complex)
        sm_5.append(M5)
    sm_5.append(math.sqrt(3.0 / 5.0) * np.diag([-1 / 3, -1 / 3, -1 / 3, 0.5, 0.5]).astype(complex))
    T_SM_32 = [lift_u5(T) for T in sm_5]

    # Parameterize Hermitian gamma_F-odd matrices (16x16 complex block = 512 real vars)
    even_idx = [i for i in range(32) if gamma_F[i, i].real > 0]
    odd_idx = [i for i in range(32) if gamma_F[i, i].real < 0]
    basis_512 = []
    for r in range(16):
        for c in range(16):
            for val in (1.0, 1j):
                M = np.zeros((32, 32), dtype=complex)
                M[even_idx[r], odd_idx[c]] = val
                M[odd_idx[c], even_idx[r]] = np.conj(val)
                basis_512.append(M)
    # Impose J-even AND SM-gauge invariance first (fast reduction from 512 -> tiny subspace)
    G_jsm = np.zeros((512, 512), dtype=float)
    M_j = np.zeros((2048, 512), dtype=float)
    for k, Dk in enumerate(basis_512):
        res = C @ Dk.conj() @ Cinv - Dk
        M_j[:1024, k] = res.real.ravel()
        M_j[1024:, k] = res.imag.ravel()
    G_jsm += M_j.T @ M_j
    for T in T_SM_32:
        Mt = np.zeros((2048, 512), dtype=float)
        for k, Dk in enumerate(basis_512):
            res = _comm(Dk, T)
            Mt[:1024, k] = res.real.ravel()
            Mt[1024:, k] = res.imag.ravel()
        G_jsm += Mt.T @ Mt
    ev_j, V_j = np.linalg.eigh(G_jsm)
    ker_jsm = V_j[:, ev_j < 1e-10]
    jsm_mats = [sum(ker_jsm[j, k] * basis_512[j] for j in range(512)) for k in range(ker_jsm.shape[1])]
    # Now impose Connes Order-One on the small SM-invariant J-even subspace
    d_sub = len(jsm_mats)
    af_opp = [C @ b.T @ Cinv for b in af_basis]
    G_o1 = np.zeros((d_sub, d_sub), dtype=float)
    for a in af_basis:
        for bo in af_opp:
            Mo = np.zeros((2048, d_sub), dtype=float)
            for k, Dk in enumerate(jsm_mats):
                res = _comm(_comm(Dk, a), bo)
                Mo[:1024, k] = res.real.ravel()
                Mo[1024:, k] = res.imag.ravel()
            G_o1 += Mo.T @ Mo
    ev_o1, V_o1 = np.linalg.eigh(G_o1)
    ker_o1 = V_o1[:, ev_o1 < 1e-10]
    dim_sm_o1 = int(ker_o1.shape[1])
    assert dim_sm_o1 == 2, f"Expected unique 2D (complex sigma) SM-invariant Order-One nullspace, got {dim_sm_o1}"
    print(f"  All-orders U(1)_{{B-L}} protection (D^2..D^20): max |c_m|/c_0 = {max_fourier_ratio:.2e}")
    print(f"  SM-invariant KO-dim 6 Order-One Dirac nullspace dim = {dim_sm_o1} (uniquely sigma O_- + sigma* O_+)")

    # 2. Exact radial-mode-backreacted Euclidean wormhole ODE at locked (f_sigma, lam_s_MR)
    #    plus Paper 5 FRG sensitivity check (lambda_i(M_P) = 0+, m_H = 125.2 GeV, rho = 1.423)
    #    and locked-gamma = ln(2)/(2 pi) throat-density comparison.
    sqrt_8pi = math.sqrt(8.0 * PI)
    S_GS_half = (math.sqrt(6.0) * PI / 4.0) * (M_Pl_red / f_sigma_GeV)
    c_harm_b = part2_res["c_harm_bessel"]
    f_anh_1 = part2_res["f_anh_1"]
    dlnOm_1 = part2_res["dlnOm_dth_1"]

    def omega_DM_from_m_f(m_eV, f_GeV, theta_i=1.0):
        m_GeV = m_eV * 1.0e-9
        T_osc = 1.0
        for _ in range(12):
            g_e, g_s = gstar_at_T(T_osc)
            H_over_T2 = math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * g_e) / M_P_GeV
            T_osc = math.sqrt(m_GeV / (3.0 * H_over_T2))
        g_e, g_s = gstar_at_T(T_osc)
        H_over_T2 = math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * g_e) / M_P_GeV
        s_over_T3 = (2.0 * PI * PI / 45.0) * g_s
        pref = 0.5 * c_harm_b * f_anh_1 * (theta_i ** 2) * (m_GeV ** 0.5) * ((2.0 * H_over_T2) ** 1.5) / s_over_T3
        return (pref * (f_GeV ** 2) * s0_GeV3) / rho_crit0_GeV4

    def solve_wormhole(lam, n, f_sig_GeV=f_sigma_GeV):
        f_hat = f_sig_GeV / M_Pl_red

        def throat_a0(rho0):
            V0 = 0.25 * lam * ((rho0 * rho0 - f_hat * f_hat) ** 2)
            C_flux = (n * n) / (8.0 * (PI ** 4) * (rho0 * rho0))
            if V0 == 0.0:
                return (C_flux / 3.0) ** 0.25
            if C_flux >= 4.0 / (V0 * V0):
                return None
            lo_a, hi_a = 0.0, 2.0 / V0
            for _ in range(100):
                mid_a = 0.5 * (lo_a + hi_a)
                if V0 * (mid_a ** 3) - 3.0 * (mid_a ** 2) + C_flux > 0.0:
                    lo_a = mid_a
                else:
                    hi_a = mid_a
            return math.sqrt(0.5 * (lo_a + hi_a))

        m_rho = math.sqrt(2.0 * lam) * f_hat
        tau_end = min(25.0 / max(m_rho, 1e-12), 1.0e8)
        n2_4pi4 = (n * n) / (4.0 * (PI ** 4))

        def rhs_s(tau, y):
            a, adot, rho, rhodot = y
            if a <= 0.0 or rho <= 0.0:
                return [0.0, 0.0, 0.0, 0.0]
            V = 0.25 * lam * ((rho * rho - f_hat * f_hat) ** 2)
            Vp = lam * rho * (rho * rho - f_hat * f_hat)
            flux = n2_4pi4 / ((a ** 6) * (rho ** 2))
            return [adot, (a / 3.0) * (-(rhodot ** 2) - V + flux),
                    rhodot, -(3.0 * adot / a) * rhodot + Vp - flux / rho]

        def ev_under(tau, y):
            return y[2] - f_hat
        ev_under.terminal = True
        ev_under.direction = -1

        def ev_over(tau, y):
            return y[3] - 1.0e-12
        ev_over.terminal = True
        ev_over.direction = 1

        rho0_cur = [f_hat]

        def ev_blow(tau, y):
            return 1.05 * rho0_cur[0] - y[2]
        ev_blow.terminal = True
        ev_blow.direction = -1

        lo_r, hi_r = f_hat, max(10.0, (512.0 * (PI ** 4) / max(lam * lam * n * n, 1e-30)) ** (1.0 / 6.0) * 2.0)
        while throat_a0(hi_r) is not None:
            hi_r *= 2.0
        for _ in range(90):
            mid = 0.5 * (lo_r + hi_r)
            if throat_a0(mid) is not None:
                lo_r = mid
            else:
                hi_r = mid
        rho_max = lo_r

        lo = f_hat * (1.0 + 1e-12)
        hi = rho_max * (1.0 - 1e-11)
        best_rho0, best_t = lo, 0.0
        for _ in range(62):
            mid = math.sqrt(lo * hi) if (hi / lo > 1.05) else 0.5 * (lo + hi)
            a0 = throat_a0(mid)
            if a0 is None:
                hi = mid
                continue
            rho0_cur[0] = mid
            sol = solve_ivp(rhs_s, (0.0, tau_end), [a0, 0.0, mid, 0.0],
                            method="RK45", first_step=1e-5, rtol=1e-11, atol=1e-14,
                            events=[ev_under, ev_over, ev_blow])
            tend = float(sol.t[-1])
            if tend >= best_t:
                best_t, best_rho0 = tend, mid
            if (len(sol.t_events[1]) > 0 or len(sol.t_events[2]) > 0
                    or (len(sol.t_events[0]) == 0 and sol.y[2, -1] > f_hat * (1.0 + 1e-6))):
                hi = mid
            else:
                lo = mid
            if (hi - lo) <= 1e-15 * max(mid, 1e-30):
                break

        rho0 = best_rho0
        rho0_cur[0] = rho0
        a0 = throat_a0(rho0)

        def rhs_f(tau, y):
            a, adot, rho, rhodot, S1, S2 = y
            if a <= 0.0 or rho <= 0.0:
                return [0.0] * 6
            V = 0.25 * lam * ((rho * rho - f_hat * f_hat) ** 2)
            Vp = lam * rho * (rho * rho - f_hat * f_hat)
            LH = 0.5 * n2_4pi4 / ((a ** 6) * (rho ** 2))
            addot = (a / 3.0) * (-(rhodot ** 2) - V + 2.0 * LH)
            rhoddot = -(3.0 * adot / a) * rhodot + Vp - (2.0 * LH) / rho
            R = 6.0 * ((1.0 - adot * adot) / (a * a) - addot / a)
            vol = 2.0 * (PI ** 2) * (a ** 3)
            return [adot, addot, rhodot, rhoddot, vol * (2.0 * LH - V), vol * (-0.5 * R + 0.5 * rhodot * rhodot + V + LH)]

        sol = solve_ivp(rhs_f, (0.0, tau_end), [a0, 0.0, rho0, 0.0, 0.0, 0.0],
                        method="RK45", first_step=1e-5, rtol=1e-12, atol=1e-15,
                        events=[ev_under, ev_over, ev_blow])
        valid = np.where((sol.y[2] >= f_hat) & (sol.y[3] <= 1e-12))[0]
        k_end = int(valid[-1]) if len(valid) > 2 else len(sol.t) - 1
        a_end, rho_end = float(sol.y[0, k_end]), float(sol.y[2, k_end])
        S_tail = (n * n) / (4.0 * (PI ** 2) * (rho_end ** 2) * (a_end ** 2))
        S1 = float(sol.y[4, k_end]) + S_tail
        S2 = float(sol.y[5, k_end]) + S_tail
        V0 = 0.25 * lam * ((rho0 * rho0 - f_hat * f_hat) ** 2)
        LH0 = (n * n) / (8.0 * (PI ** 4) * (a0 ** 6) * (rho0 ** 2))
        addot0 = (a0 / 3.0) * (-V0 + 2.0 * LH0)
        R0_MP2 = 6.0 * (1.0 / (a0 * a0) - addot0 / a0) / (8.0 * PI)
        rho_th_rhoP = (V0 + LH0) / ((8.0 * PI) ** 2)
        a_tr, ad_tr, r_tr, rd_tr = sol.y[0, :k_end + 1], sol.y[1, :k_end + 1], sol.y[2, :k_end + 1], sol.y[3, :k_end + 1]
        V_tr = 0.25 * lam * ((r_tr ** 2 - f_hat ** 2) ** 2)
        LH_tr = (n * n) / (8.0 * (PI ** 4) * (a_tr ** 6) * (r_tr ** 2))
        C_tr = ad_tr ** 2 - 1.0 - (a_tr ** 2 / 3.0) * (0.5 * rd_tr ** 2 - V_tr - LH_tr)
        m_imp_eV = ((M_P_GeV ** 2) / f_sig_GeV) * math.exp(-0.5 * S1) * 1.0e9
        Om_imp = omega_DM_from_m_f(m_imp_eV, f_sig_GeV) if (1e-35 < m_imp_eV < 1e10) else None
        return {
            "n": n, "a0_lP": a0 * sqrt_8pi, "S_half": S1,
            "rel_S1_S2": abs(S1 - S2) / max(abs(S1), 1e-30),
            "max_C_err": float(np.max(np.abs(C_tr))),
            "abs_R0_MP2": abs(R0_MP2), "rho_throat_rhoP": rho_th_rhoP,
            "m_theta_implied_eV": m_imp_eV, "Omega_DM_implied": Om_imp,
        }

    A_min = 4.0 * LN2
    L_edge_lP = math.sqrt((4.0 / math.sqrt(3.0)) * A_min)
    V_5tet_lP3 = 5.0 * (math.sqrt(2.0) / 12.0) * (L_edge_lP ** 3)
    wormhole_rows = []
    print(f"  Frozen Giddings-Strominger S_half(n=1) = {S_GS_half:.1f} | Discrete floors: L_edge = {L_edge_lP:.2f} l_P, V_5tet = {V_5tet_lP3:.2f} l_P^3")
    for n in [1, 2, 3, 15, 16, 17]:
        rw = solve_wormhole(lam_s_MR, n, f_sigma_GeV)
        rw["V_S3_over_V_5tet"] = (2.0 * (PI ** 2) * (rw["a0_lP"] ** 3)) / V_5tet_lP3
        assert rw["max_C_err"] < 1e-8 and rw["rel_S1_S2"] < 5e-3, f"Wormhole n={n} err: {rw}"
        wormhole_rows.append(rw)
        print(f"    [Bare lam_s=0.479] n={n:2d}: a0={rw['a0_lP']:.3f} l_P, V_S3/V_5tet={rw['V_S3_over_V_5tet']:5.2f}, "
              f"|R(0)|/M_P^2={rw['abs_R0_MP2']:5.2f}, rho/rho_P={rw['rho_throat_rhoP']:.3f}, S_half={rw['S_half']:6.2f} (|C|<={rw['max_C_err']:.1e})")

    # Locked-gamma = ln(2)/(2 pi) vs Meissner n = 1 wormhole throat density check
    gamma_lock = LN2 / (2.0 * PI)
    rc_lock_casimir = math.sqrt(3.0) / (32.0 * (PI ** 2) * (gamma_lock ** 3))
    rc_lock_weyl = 3.0 / (64.0 * (PI ** 2) * (gamma_lock ** 3))
    rc_lock_gft = (9.0 / 16.0) * rc_lock_casimir
    rho_n1 = wormhole_rows[0]["rho_throat_rhoP"]
    throat_ratios = {
        "rho_wh_n1_rhoP": rho_n1,
        "over_rc_meissner_0p41": rho_n1 / rho_c_pl,
        "over_rc_lock_casimir": rho_n1 / rc_lock_casimir,
        "over_rc_lock_weyl": rho_n1 / rc_lock_weyl,
        "over_rc_lock_gft_9_16": rho_n1 / rc_lock_gft,
    }
    assert rho_n1 < rc_lock_gft < rc_lock_weyl < rc_lock_casimir
    print(f"  n=1 throat density rho_wh={rho_n1:.3f} rho_P: {throat_ratios['over_rc_lock_casimir']:.3f}x Casimir, "
          f"{throat_ratios['over_rc_lock_weyl']:.3f}x Weyl, {throat_ratios['over_rc_lock_gft_9_16']:.3f}x 9/16 GFT "
          f"(all < locked rho_c; vs {throat_ratios['over_rc_meissner_0p41']:.2f}x Meissner 0.41)")

    # Paper 5 FRG boundary sensitivity check (lambda_i(M_P) = 0+, m_t = 172.57 GeV -> m_H = 125.20 GeV)
    M_t_ref, M_P_rge, M_R_rge = 172.69, 1.2209e19, 1.0e14
    t_P_rge, t_R_rge = math.log(M_P_rge / M_t_ref), math.log(M_R_rge / M_t_ref)
    gp_0, g2_0, g3_0, lam_0 = 0.35830, 0.64779, 1.1666, 0.12604
    g1_0 = math.sqrt(5.0 / 3.0) * gp_0
    yt_pdg = 0.9355 + 0.00556 * (172.57 - 173.10)
    l1_r = 1.0 / (16.0 * PI * PI)
    l2_r = l1_r * l1_r
    b1_r = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
    B2_r = np.array([[199 / 50, 27 / 10, 44 / 5], [9 / 10, 35 / 6, 12.0], [11 / 10, 9 / 2, -26.0]])
    cyt_r = np.array([17 / 10, 3 / 2, 2.0])
    pole_fac = 125.20 / (math.sqrt(2.0 * lam_0) * v_ew)

    def _rhs_sm2(t, y):
        g1, g2, g3, yt, lam = y
        gp2, g22, g32, yt2 = 0.6 * g1 * g1, g2 * g2, g3 * g3, yt * yt
        gv = np.array([g1, g2, g3])
        dg = l1_r * b1_r * gv ** 3 + l2_r * gv ** 3 * (B2_r @ (gv * gv) - cyt_r * yt2)
        dyt1 = yt * (4.5 * yt2 - 8.0 * g32 - 2.25 * g22 - (17.0 / 12.0) * gp2)
        dyt2 = yt * (
            -12.0 * yt2 ** 2 + 6.0 * lam ** 2 - 12.0 * lam * yt2
            + yt2 * ((131.0 / 16.0) * gp2 + (225.0 / 16.0) * g22 + 36.0 * g32)
            + (1187.0 / 216.0) * gp2 ** 2 - 0.75 * gp2 * g22 + (19.0 / 9.0) * gp2 * g32
            - (23.0 / 4.0) * g22 ** 2 + 9.0 * g22 * g32 - 108.0 * g32 ** 2
        )
        dlam1 = 24 * lam ** 2 + 12 * lam * yt2 - 6 * yt2 ** 2 - 3 * lam * (3 * g22 + gp2) + (3 / 8) * (2 * g22 ** 2 + (g22 + gp2) ** 2)
        dlam2 = (
            -312 * lam ** 3 - 144 * lam ** 2 * yt2 - 3 * lam * yt2 ** 2 + 30 * yt2 ** 3 + 36 * lam ** 2 * (3 * g22 + gp2)
            + lam * ((629 / 24) * gp2 ** 2 + (39 / 4) * gp2 * g22 - (73 / 8) * g22 ** 2)
            + lam * yt2 * ((85 / 6) * gp2 + (45 / 2) * g22 + 80 * g32) - yt2 ** 2 * ((8 / 3) * gp2 + 32 * g32)
            + yt2 * (-(19 / 4) * gp2 ** 2 + (21 / 2) * gp2 * g22 - (9 / 4) * g22 ** 2)
            - (379 / 48) * gp2 ** 3 - (559 / 48) * gp2 ** 2 * g22 - (289 / 48) * gp2 * g22 ** 2 + (305 / 16) * g22 ** 3
        )
        return [dg[0], dg[1], dg[2], l1_r * dyt1 + l2_r * dyt2, l1_r * dlam1 + l2_r * dlam2]

    def _rhs_cs2(t, y):
        g1, g2, g3, yt, lam, lp, ls, ynu, yM = y
        base = _rhs_sm2(t, [g1, g2, g3, yt, lam])
        gp2, g22, yt2, ynu2, yM2 = 0.6 * g1 * g1, g2 * g2, yt * yt, ynu * ynu, yM * yM
        return [
            base[0], base[1], base[2], base[3] + l1_r * yt * ynu2,
            base[4] + l1_r * (4.0 * lam * ynu2 - 2.0 * ynu2 ** 2 + 1.0 * lp * lp),
            l1_r * (lp * (12 * lam + 8 * ls + 4 * lp + 6 * yt2 + 2 * ynu2 + 2 * yM2 - 4.5 * g22 - 1.5 * gp2) - 8.0 * ynu2 * yM2),
            l1_r * (20 * ls * ls + 2 * lp * lp + 4 * ls * yM2 - 4 * yM2 ** 2),
            l1_r * ynu * (2.5 * ynu2 + 3.0 * yt2 + 1.0 * yM2 - 2.25 * g22 - 0.75 * gp2),
            l1_r * yM * (3.0 * yM2 + 2.0 * ynu2),
        ]

    s_up_frg = solve_ivp(_rhs_sm2, (0.0, t_P_rge), [g1_0, g2_0, g3_0, yt_pdg, lam_0], method="DOP853", rtol=1e-11)
    g1P_f, g2P_f, g3P_f = [float(s_up_frg.y[k, -1]) for k in range(3)]

    def _eval_frg_rho(rho_val):
        lo_y, hi_y = 0.25, 0.70
        for _ in range(38):
            mid_y = 0.5 * (lo_y + hi_y)
            s1 = solve_ivp(_rhs_cs2, (t_P_rge, t_R_rge),
                           [g1P_f, g2P_f, g3P_f, mid_y, 0.0, 0.0, 0.0, rho_val * mid_y, 2.0 * g2P_f],
                           method="DOP853", rtol=1e-10)
            yd = s1.y[:, -1]
            le = yd[4] - (yd[5] ** 2) / (4.0 * yd[6])
            s2 = solve_ivp(_rhs_sm2, (t_R_rge, 0.0), [yd[0], yd[1], yd[2], yd[3], le], method="DOP853", rtol=1e-10)
            if s2.y[3, -1] < yt_pdg:
                lo_y = mid_y
            else:
                hi_y = mid_y
        ytP_f = 0.5 * (lo_y + hi_y)
        s1 = solve_ivp(_rhs_cs2, (t_P_rge, t_R_rge),
                       [g1P_f, g2P_f, g3P_f, ytP_f, 0.0, 0.0, 0.0, rho_val * ytP_f, 2.0 * g2P_f],
                       method="DOP853", rtol=1e-11)
        yd = s1.y[:, -1]
        le = float(yd[4] - (yd[5] ** 2) / (4.0 * yd[6]))
        s2 = solve_ivp(_rhs_sm2, (t_R_rge, 0.0), [yd[0], yd[1], yd[2], yd[3], le], method="DOP853", rtol=1e-11)
        mH_f = math.sqrt(max(2.0 * float(s2.y[4, -1]), 0.0)) * v_ew * pole_fac
        return {
            "rho": rho_val, "mH_GeV": mH_f, "lam_s_MR": float(yd[6]), "lam_p_MR": float(yd[5]),
            "y_nu_MR": float(yd[7]), "y_M_MR": float(yd[8]), "f_sigma_GeV": M_R_rge / float(yd[8]),
        }

    rho_frg = float(brentq(lambda r: _eval_frg_rho(r)["mH_GeV"] - 125.20, 1.0, 1.7, xtol=1e-6))
    frg_rge = _eval_frg_rho(rho_frg)
    assert abs(frg_rge["rho"] - 1.4231) < 2e-3 and abs(frg_rge["lam_s_MR"] - 0.1581) < 2e-3
    print(f"  [Paper 5 FRG boundary] lambda_i(M_P)=0+, m_t=172.57 GeV -> rho={frg_rge['rho']:.4f}, "
          f"m_H={frg_rge['mH_GeV']:.2f} GeV, lam_s(M_R)={frg_rge['lam_s_MR']:.4f}, f_sigma={frg_rge['f_sigma_GeV']:.4e} GeV")

    frg_wormhole_rows = []
    for n in [1, 2, 16, 17, 18, 19]:
        rw = solve_wormhole(frg_rge["lam_s_MR"], n, frg_rge["f_sigma_GeV"])
        rw["V_S3_over_V_5tet"] = (2.0 * (PI ** 2) * (rw["a0_lP"] ** 3)) / V_5tet_lP3
        assert rw["max_C_err"] < 1e-8 and rw["rel_S1_S2"] < 5e-3
        frg_wormhole_rows.append(rw)
        om_str = f"{rw['Omega_DM_implied']:.2e}" if rw["Omega_DM_implied"] is not None else "n/a"
        print(f"    [FRG lam_s={frg_rge['lam_s_MR']:.4f}] n={n:2d}: |R(0)|/M_P^2={rw['abs_R0_MP2']:5.2f}, "
              f"S_half={rw['S_half']:6.2f}, Omega_DM={om_str} (|C|<={rw['max_C_err']:.1e})")
    frg_0160_n17 = solve_wormhole(0.1600, 17, frg_rge["f_sigma_GeV"])
    frg_0160_n19 = solve_wormhole(0.1600, 19, frg_rge["f_sigma_GeV"])
    print(f"    [FRG ref lam_s=0.1600] n=17: S_half={frg_0160_n17['S_half']:.2f}, Om={frg_0160_n17['Omega_DM_implied']:.2f}, "
          f"|R|={frg_0160_n17['abs_R0_MP2']:.2f} | n=19: S_half={frg_0160_n19['S_half']:.2f}, Om={frg_0160_n19['Omega_DM_implied']:.2e}")

    # 2C. Zero-new-field (H, sigma) post-bounce inflaton obstruction check
    eta_sigma_hilltop = -4.0 * ((M_Pl_red / f_sigma_GeV) ** 2)
    eta_sigma_hilltop_frg = -4.0 * ((M_Pl_red / frg_rge["f_sigma_GeV"]) ** 2)

    # Exact 2-loop SM critical-Higgs inflection point V'(h_0) = V''(h_0) = 0
    def _crit_higgs_slope(mt_val):
        yt_v = 0.9355 + 0.00556 * (mt_val - 173.10)
        t_max = math.log(2.0e19 / M_t_ref)
        sol_c = solve_ivp(_rhs_sm2, (0.0, t_max), [g1_0, g2_0, g3_0, yt_v, lam_0],
                          method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
        hs = np.geomspace(1e16, 1.2e19, 240)
        vals = [float(sol_c.sol(math.log(hv / M_t_ref))[4]) + 0.25 * float(_rhs_sm2(math.log(hv / M_t_ref), sol_c.sol(math.log(hv / M_t_ref)))[4]) for hv in hs]
        i0 = int(np.argmin(vals))
        res_m = minimize(lambda lh: float(sol_c.sol(lh[0] - math.log(M_t_ref))[4])
                         + 0.25 * float(_rhs_sm2(lh[0] - math.log(M_t_ref), sol_c.sol(lh[0] - math.log(M_t_ref)))[4]),
                         [math.log(hs[i0])],
                         bounds=[(math.log(hs[max(0, i0 - 2)]), math.log(hs[min(len(hs) - 1, i0 + 2)]))],
                         method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-14})
        h_star = math.exp(float(res_m.x[0]))
        t_star = math.log(h_star / M_t_ref)
        y_star = sol_c.sol(t_star)
        lam_s = float(y_star[4])
        bl_s = float(_rhs_sm2(t_star, y_star)[4])
        dt_fd = 1e-5
        dbl_s = (float(_rhs_sm2(t_star + dt_fd, sol_c.sol(t_star + dt_fd))[4])
                 - float(_rhs_sm2(t_star - dt_fd, sol_c.sol(t_star - dt_fd))[4])) / (2.0 * dt_fd)
        return lam_s + 0.25 * bl_s, h_star, lam_s, dbl_s

    mt_crit = float(brentq(lambda m: _crit_higgs_slope(m)[0], 170.5, 171.5, xtol=1e-10))
    _, h0_crit, lam0_crit, b_2l = _crit_higgs_slope(mt_crit)
    H0_crit = math.sqrt((0.25 * lam0_crit * (h0_crit ** 4)) / (3.0 * M_Pl_red ** 2))
    H_inf_max_frg = (2.0 * PI * frg_rge["f_sigma_GeV"] / dlnOm_1) * math.sqrt((0.038 / 0.962) * 2.10e-9)
    H_crit_over_Hiso = H0_crit / H_inf_max_frg
    # Cubic inflection-point A_s overshoot at h_0 = 1e14 GeV (n_s = 0.9649, N_* = 55)
    N_st = 55.0
    th_ns = float(brentq(lambda th: 1.0 - (4.0 * th / N_st) / math.tan(th) - 0.9649, 0.2, 1.5))
    h0_14 = 1.0e14
    V0_14 = (b_2l / 64.0) * (h0_14 ** 4)
    eps_14 = ((th_ns ** 4) / (2048.0 * (N_st ** 4) * (math.sin(th_ns) ** 4))) * ((h0_14 / M_Pl_red) ** 6)
    As_over_obs_14 = (V0_14 / (24.0 * PI * PI * (M_Pl_red ** 4) * eps_14)) / 2.10e-9
    inflaton_scope = {
        "sigma_hilltop_eta_V_bare": eta_sigma_hilltop,
        "sigma_hilltop_eta_V_frg": eta_sigma_hilltop_frg,
        "crit_higgs_mt_GeV": mt_crit,
        "crit_higgs_h0_GeV": h0_crit,
        "crit_higgs_H0_GeV": H0_crit,
        "crit_higgs_H0_over_Hiso_frg": H_crit_over_Hiso,
        "crit_higgs_b_2loop": b_2l,
        "inflection_1e14_As_over_obs": As_over_obs_14,
    }
    assert abs(eta_sigma_hilltop) > 1.0e9 and As_over_obs_14 > 1.0e18 and H_crit_over_Hiso > 7000.0
    print(f"  [(H, sigma) inflaton scope] sigma hilltop eta_V = {eta_sigma_hilltop:.2e} (restores U(1)_BL strings); "
          f"Higgs inflection: A_s/A_s^obs(10^14 GeV) = {As_over_obs_14:.2e}, "
          f"H_0(3.5e17 GeV) = {H_crit_over_Hiso:.0f}x H_inf^max")

    # 3. 98 kHz laboratory coupling audit (Garcia-Cely & Heeck 2017)
    h_eV_s = 4.135667696e-15
    nu_kHz = (m_maj_eV / h_eV_s) * 1.0e-3
    tr_H = y_nu_MR ** 2
    g_Jee_align = (m_e_GeV / (32.0 * PI * PI * f_sigma_GeV)) * tr_H
    g_Jgg_2loop = (alpha_em / (12.0 * PI)) * (g_Jee_align / m_e_GeV) * ((m_maj_GeV / m_e_GeV) ** 2)
    c0_q = tr_H / (32.0 * PI * PI)
    cp_N = c0_q * (0.842 - (-0.427) - (-0.085))
    cn_N = c0_q * (-0.427 - 0.842 - (-0.085))
    g_Jpp_wind = abs(cp_N) / (2.0 * f_sigma_GeV)
    g_Jnn_wind = abs(cn_N) / (2.0 * f_sigma_GeV)
    print(f"  98 kHz lab audit (nu = {nu_kHz:.2f} kHz): g_Jgg = {g_Jgg_2loop:.2e} GeV^-1 (~32 OOM below DMRadio-GUT); "
          f"g_Jpp^wind = {g_Jpp_wind:.2e} GeV^-1, g_Jnn^wind = {g_Jnn_wind:.2e} GeV^-1 (~4.5 OOM below CASPEr-Wind II)")

    return {
        "max_fourier_ratio_D20": max_fourier_ratio,
        "sm_order1_nullspace_dim": dim_sm_o1,
        "S_GS_half_n1": S_GS_half,
        "L_edge_lP": L_edge_lP,
        "V_5tet_lP3": V_5tet_lP3,
        "wormhole_rows": wormhole_rows,
        "throat_density_vs_locked_gamma": throat_ratios,
        "paper5_frg_rge": frg_rge,
        "paper5_frg_wormhole_rows": frg_wormhole_rows,
        "paper5_frg_0160_ref": {"n17": frg_0160_n17, "n19": frg_0160_n19},
        "inflaton_scope": inflaton_scope,
        "nu_kHz": nu_kHz,
        "g_Jgg_2loop_GeVinv": g_Jgg_2loop,
        "g_Jpp_wind_GeVinv": g_Jpp_wind,
        "g_Jnn_wind_GeVinv": g_Jnn_wind,
    }


def main():
    p1 = run_part1_pendulum_wakeup_and_w_avg()
    f_anh_1 = [r["f_anharmonic"] for r in p1["anh_rows"] if abs(r["theta_i"] - 1.0) < 1e-9][0]
    p2 = run_part2_complex_sigma_majoron_and_bounds(p1["c_harm_bessel"], f_anh_1, p1["dlnOm_dth_theta1"])
    p2b = run_part2b_majoron_quality_and_couplings(p2)
    p3 = run_part3_discrete_kostant_evaporation_and_remnants()
    out_path = os.path.join(OUT_DIR, "clock_dm_and_remnants_results.json")
    with open(out_path, "w") as f:
        json.dump({"part1": p1, "part2": p2, "part2b": p2b, "part3": p3}, f, indent=2)
    print(f"\nSaved results -> {out_path}")


if __name__ == "__main__":
    main()
