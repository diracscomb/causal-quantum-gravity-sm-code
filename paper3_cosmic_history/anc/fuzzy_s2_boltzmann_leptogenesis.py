#!/usr/bin/env python3
"""
fuzzy_s2_boltzmann_leptogenesis.py
================================================================================
Exact K_z-block Wigner D^(1) construction of the q = 3 fuzzy 2-sphere three-
generation fiber (Berger 2026, Law V) coupled to full stiff Radau Boltzmann
thermal leptogenesis equations including:
  - Exact Nardi et al. (2006) 2x2 spectator coupling matrix A^(2f);
  - Smoothly regulated Delta L = 2 scattering washout (finite at z << 1);
  - Physically locked charged-lepton hierarchy eta_e = 55.0 (m_e/m_tau = 2.5e-4);
  - Strong-washout N_1 benchmarks at eta_u = 18.0 (m_1/m_3 = 1.75e-3),
    eta_u = 35.0 (m_1/m_3 = 4.87e-4), and genuine top-to-up steep hierarchy
    eta_u = 400.0 (m_1/m_3 = 1.46e-5, m_2/m_3 = 5.40e-3);
  - Physically valid N_2-dominated flavored leptogenesis restricted strictly to
    M_1 < 10^9 GeV (muon Yukawa equilibrated; Engelhard et al. 2007).

Companion verification script for:
  "Cosmic History from Causal Quantum Gravity" (Dillon Berger)

Run cleanly under `python3 -W error`.
"""

import json
import math
import os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import kn

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PI = math.pi
v_h = 246.22 / math.sqrt(2.0)   # 174.10 GeV (electroweak VEV v = 246.22 GeV)
Y_NU3_STABLE = 0.445            # Exact y_nu3 at rho = 1.2, M_R = 1e14 GeV (Berger 2026 SM companion)
ETA_E_LOCK = 55.0               # Realistic charged-lepton hierarchy on j_L = 220 (m_e/m_tau = 2.49e-4)
ETA_B_PLANCK = 6.12e-10

# Exact Nardi et al. (2006) 2-flavor spectator coupling matrix A^(2f) for (2 = e+mu, tau):
# d N_{B-L}^{alpha} / dz = -eps_alpha D (N_1 - N_eq) - W_ID^{alpha} sum_beta (-A_{alpha beta}) N_{B-L}^{beta} - W_dL2 N_{B-L}^{alpha}
# In Nardi, Nir, Roulet & Racker (JHEP 01 (2006) 164): C_ell = -A with
#   A_2f = [[-417/589, +120/589], [+30/589, -390/589]] -> washout matrix M_w = -A_2f
M_NARDI_2F = np.array([
    [417.0 / 589.0, -120.0 / 589.0],
    [-30.0 / 589.0,  390.0 / 589.0],
], dtype=float)


def build_exact_fuzzy_s2(j_L, q_flux=3):
    """Exact K_z-block solver + Wigner D^(1) verification to < 1e-14."""
    j_R = j_L + 0.5 * q_flux
    mL_vals = np.arange(j_L, -j_L - 0.5, -1.0)
    nL = len(mL_vals)
    nR = int(round(2 * j_R + 1))
    mRt_vals = np.arange(j_R, -j_R - 0.5, -1.0)
    mRt_to_idx = {int(round(2 * v)): i for i, v in enumerate(mRt_vals)}
    mL_to_idx = {int(round(2 * v)): i for i, v in enumerate(mL_vals)}

    P_mL = np.zeros((3, nL), dtype=float)
    M_modes = []
    for kz_i, Kz in enumerate([-1.0, 0.0, +1.0]):
        basis, b_map = [], {}
        for iL, mL in enumerate(mL_vals):
            for s_idx, s_val in enumerate([+0.5, -0.5]):
                mRt = Kz - mL - s_val
                k_mRt = int(round(2 * mRt))
                if k_mRt in mRt_to_idx:
                    b_map[(iL, mRt_to_idx[k_mRt], s_idx)] = len(basis)
                    basis.append((iL, mRt_to_idx[k_mRt], s_idx, mL, mRt, s_val))
        nb = len(basis)
        GL = np.zeros((nb, nb), dtype=complex)
        GR = np.zeros((nb, nb), dtype=complex)
        for row, (iL, iR, s_idx, mL, mRt, s_val) in enumerate(basis):
            sgn_s = +1.0 if s_idx == 0 else -1.0
            GL[row, row] = (mL * sgn_s + 0.5) / (j_L + 0.5)
            GR[row, row] = (mRt * sgn_s + 0.5) / (j_R + 0.5)
            if s_idx == 1:
                kmL_new = int(round(2 * (mL - 1.0)))
                if kmL_new in mL_to_idx:
                    col = b_map.get((mL_to_idx[kmL_new], iR, 0))
                    if col is not None:
                        GL[col, row] = math.sqrt(max(0.0, j_L * (j_L + 1.0) - mL * (mL - 1.0))) / (j_L + 0.5)
                kmR_new = int(round(2 * (mRt - 1.0)))
                if kmR_new in mRt_to_idx:
                    col = b_map.get((iL, mRt_to_idx[kmR_new], 0))
                    if col is not None:
                        GR[col, row] = -math.sqrt(max(0.0, j_R * (j_R + 1.0) - mRt * (mRt - 1.0))) / (j_R + 0.5)
            else:
                kmL_new = int(round(2 * (mL + 1.0)))
                if kmL_new in mL_to_idx:
                    col = b_map.get((mL_to_idx[kmL_new], iR, 1))
                    if col is not None:
                        GL[col, row] = math.sqrt(max(0.0, j_L * (j_L + 1.0) - mL * (mL + 1.0))) / (j_L + 0.5)
                kmR_new = int(round(2 * (mRt + 1.0)))
                if kmR_new in mRt_to_idx:
                    col = b_map.get((iL, mRt_to_idx[kmR_new], 1))
                    if col is not None:
                        GR[col, row] = -math.sqrt(max(0.0, j_R * (j_R + 1.0) - mRt * (mRt + 1.0))) / (j_R + 0.5)

        D_blk = (j_L + 0.5) * (GL + GR)
        ev, ec = np.linalg.eigh(D_blk)
        z_i = int(np.argmin(np.abs(ev)))
        assert abs(ev[z_i]) < 1e-12
        v0 = ec[:, z_i]
        v0 = v0 * np.exp(-1j * np.angle(v0[int(np.argmax(np.abs(v0)))]))
        M_kz = np.zeros((nL, nR * 2), dtype=complex)
        for row, (iL, iR, s_idx, _, _, _) in enumerate(basis):
            P_mL[kz_i, iL] += abs(v0[row]) ** 2
            M_kz[iL, iR * 2 + s_idx] = v0[row]
        M_modes.append(M_kz)

    Jp_L = np.zeros((nL, nL), dtype=complex)
    for idx in range(nL - 1):
        m = mL_vals[idx + 1]
        Jp_L[idx, idx + 1] = math.sqrt(j_L * (j_L + 1.0) - m * (m + 1.0))
    Lx_L = 0.5 * (Jp_L + Jp_L.conj().T)
    Ly_L = -0.5j * (Jp_L - Jp_L.conj().T)
    Lz_L = np.diag(mL_vals).astype(complex)

    def proj3(O_L):
        OM = [O_L @ M_modes[b] for b in range(3)]
        return np.array([[np.sum(M_modes[a].conj() * OM[b]) for b in range(3)] for a in range(3)], dtype=complex)

    L3x, L3y, L3z = proj3(Lx_L), proj3(Ly_L), proj3(Lz_L)
    c_we = float(np.real(L3z[2, 2]))
    K3x, K3y, K3z = L3x / c_we, L3y / c_we, L3z / c_we
    assert np.max(np.abs((K3x @ K3y - K3y @ K3x) - 1j * K3z)) < 1e-13

    x_grid = mL_vals / j_L

    def yuk_mat(eta, th=0.0, ph=0.0):
        ex = np.exp(eta * (x_grid - 1.0))
        d = P_mL @ ex
        if abs(th) < 1e-14 and abs(ph) < 1e-14:
            Y = np.diag(d).astype(complex)
        else:
            U = expm(-1j * ph * K3z) @ expm(-1j * th * K3y)
            Y = U @ np.diag(d) @ U.conj().T
        Y = 0.5 * (Y + Y.conj().T)
        return Y / np.max(np.abs(np.linalg.eigvalsh(Y)))

    th_t, ph_t, eta_t = 0.73, 1.19, 9.5
    A_t = (math.sin(th_t)*math.cos(ph_t)*Lx_L + math.sin(th_t)*math.sin(ph_t)*Ly_L + math.cos(th_t)*Lz_L) / j_L
    Y_dense = proj3(expm(eta_t * A_t))
    Y_dense = 0.5 * (Y_dense + Y_dense.conj().T)
    Y_dense /= np.max(np.abs(np.linalg.eigvalsh(Y_dense)))
    wigner_err = float(np.max(np.abs(yuk_mat(eta_t, th_t, ph_t) - Y_dense)))
    assert wigner_err < 1e-13
    return yuk_mat, wigner_err


def f_crv(x):
    return math.sqrt(x) * (1.0 - (1.0 + x) * math.log((1.0 + x) / x) + 1.0 / (1.0 - x))


def takagi_3x3(M):
    B = np.block([[M.real, M.imag], [M.imag, -M.real]])
    ev, vec = np.linalg.eigh(B)
    pos = np.argsort(ev)[3:]
    s = ev[pos]
    U = vec[:3, pos] + 1j * vec[3:, pos]
    return s, U


def kappa_bdp_fast(K, M_GeV, mbar2_eV2):
    if K <= 1e-6:
        return 0.0
    z_B = 2.0 + 4.0 * (K ** 0.13) * math.exp(-2.5 / K)
    kap0 = (2.0 / (K * z_B)) * (1.0 - math.exp(-0.5 * K * z_B))
    w_exp = 0.186 * (M_GeV / 1.0e10) * (mbar2_eV2 / (0.05 ** 2)) / max(z_B, 1.0)
    return kap0 * math.exp(-w_exp)


def solve_boltzmann_N1_and_N2(M_eigs, Y_hat, Ue, m_bar_sq, return_traj=False):
    """
    Exact stiff Radau Boltzmann integration for:
      - 1-flavor N_1 with smoothly regulated W_{Delta L=2}(z) = 0.186/(1+z^2) * ...
      - Coupled 2-flavor N_1 WITH exact Nardi et al. (2006) spectator matrix A^(2f)
        (both zero and thermal initial N_1(0));
      - Physically valid N_2-dominated flavored leptogenesis:
        * At T ~ M_2 (10^10 to 10^12 GeV): coupled 2-flavor Nardi A^(2f) production;
        * If M_1 < 10^9 GeV (muon equilibrated): exact Engelhard et al. (2007)
          projection of N_{B-L}^{(2)} onto (e, mu) plus tau washout exp(-3 pi K_{1 alpha}/8);
        * If M_1 >= 10^9 GeV: valid 2-flavor (tau vs e+mu) survival only.
    """
    Y_fl = Ue.conj().T @ Y_hat  # rows = (e, mu, tau), cols = (N_1, N_2, N_3)
    H = Y_fl.conj().T @ Y_fl

    def flavored_eps(i_idx, alpha_rows):
        eps = 0.0
        for j in [0, 1, 2]:
            if j == i_idx:
                continue
            x = (M_eigs[j] / M_eigs[i_idx]) ** 2
            c_a = sum(Y_fl[a, i_idx].conjugate() * Y_fl[a, j] for a in alpha_rows)
            eps += (1.0 / (8.0 * PI * H[i_idx, i_idx].real)) * (
                (c_a * H[i_idx, j]).imag * f_crv(x) + (c_a * H[j, i_idx]).imag / (1.0 - x)
            )
        return eps

    M1 = M_eigs[0]
    K1 = ((v_h ** 2) / M1) * H[0, 0].real * 1.0e9 / 1.08e-3
    K1_fl = [((v_h ** 2) / M1) * (abs(Y_fl[a, 0]) ** 2) * 1.0e9 / 1.08e-3 for a in range(3)]
    K1_tau = K1_fl[2]
    K1_2 = max(1e-12, K1_fl[0] + K1_fl[1])
    eps1_tot = flavored_eps(0, [0, 1, 2])
    eps1_tau = flavored_eps(0, [2])
    eps1_2 = flavored_eps(0, [0, 1])

    z_eval = np.geomspace(0.05, 45.0, 220) if return_traj else None

    def run_1f(M_i, K_tot, eps_tot, N_init, keep_traj=False):
        w_pref = 0.186 * (M_i / 1.0e10) * (m_bar_sq / (0.05 ** 2))
        def rhs(z, y):
            Ni, NBL = y
            k1, k2 = float(kn(1, z)), float(kn(2, z))
            Neq = 0.5 * z * z * k2
            D = K_tot * z * (k1 / max(k2, 1e-300))
            W_ID = 0.25 * K_tot * (z ** 3) * k1
            # Smoothly regulated Delta L = 2 washout: finite plateau at z << 1, 1/z^2 at z >> 1
            W_dL2 = w_pref / (1.0 + z * z)
            return [-D * (Ni - Neq), -eps_tot * D * (Ni - Neq) - (W_ID + W_dL2) * NBL]
        sol = solve_ivp(rhs, (0.02, 50.0), [N_init, 0.0],
                        t_eval=z_eval if keep_traj else None,
                        method="Radau", rtol=1e-9, atol=1e-18)
        if keep_traj:
            return float(sol.y[1, -1]), sol.y[0], sol.y[1]
        return float(sol.y[1, -1])

    def run_2f_nardi(M_i, K_tot, eps_2, eps_tau, K_2, K_tau, N_init, keep_traj=False):
        """Coupled 2-flavor (2 = e+mu, tau) Boltzmann ODE with exact Nardi A^(2f) matrix."""
        w_pref = 0.186 * (M_i / 1.0e10) * (m_bar_sq / (0.05 ** 2))
        def rhs(z, y):
            Ni, N2, Ntau = y
            k1, k2 = float(kn(1, z)), float(kn(2, z))
            Neq = 0.5 * z * z * k2
            D = K_tot * z * (k1 / max(k2, 1e-300))
            W2 = 0.25 * K_2 * (z ** 3) * k1
            Wtau = 0.25 * K_tau * (z ** 3) * k1
            W_dL2 = w_pref / (1.0 + z * z)
            dNi = -D * (Ni - Neq)
            dN2 = -eps_2 * D * (Ni - Neq) - W2 * (M_NARDI_2F[0, 0] * N2 + M_NARDI_2F[0, 1] * Ntau) - W_dL2 * N2
            dNt = -eps_tau * D * (Ni - Neq) - Wtau * (M_NARDI_2F[1, 0] * N2 + M_NARDI_2F[1, 1] * Ntau) - W_dL2 * Ntau
            return [dNi, dN2, dNt]
        sol = solve_ivp(rhs, (0.02, 50.0), [N_init, 0.0, 0.0],
                        t_eval=z_eval if keep_traj else None,
                        method="Radau", rtol=1e-9, atol=1e-18)
        if keep_traj:
            return float(sol.y[1, -1]), float(sol.y[2, -1]), sol.y[0], sol.y[1] + sol.y[2]
        return float(sol.y[1, -1]), float(sol.y[2, -1])

    nbl_1f_z, N1_tr_z, NBL1_tr_z = run_1f(M1, K1, eps1_tot, 0.0, keep_traj=return_traj) if return_traj else (run_1f(M1, K1, eps1_tot, 0.0), None, None)
    nbl_1f_t, N1_tr_t, NBL1_tr_t = run_1f(M1, K1, eps1_tot, 1.0, keep_traj=return_traj) if return_traj else (run_1f(M1, K1, eps1_tot, 1.0), None, None)

    if return_traj:
        n2_z, nt_z, _, NBL2_tr_z = run_2f_nardi(M1, K1, eps1_2, eps1_tau, K1_2, K1_tau, 0.0, keep_traj=True)
        n2_t, nt_t, _, NBL2_tr_t = run_2f_nardi(M1, K1, eps1_2, eps1_tau, K1_2, K1_tau, 1.0, keep_traj=True)
    else:
        n2_z, nt_z = run_2f_nardi(M1, K1, eps1_2, eps1_tau, K1_2, K1_tau, 0.0)
        n2_t, nt_t = run_2f_nardi(M1, K1, eps1_2, eps1_tau, K1_2, K1_tau, 1.0)
        NBL2_tr_z, NBL2_tr_t = None, None

    # N_2-dominated leptogenesis (coupled 2-flavor Nardi at M_2 era):
    M2 = M_eigs[1]
    K2 = ((v_h ** 2) / M2) * H[1, 1].real * 1.0e9 / 1.08e-3
    K2_fl = [((v_h ** 2) / M2) * (abs(Y_fl[a, 1]) ** 2) * 1.0e9 / 1.08e-3 for a in range(3)]
    K2_tau = K2_fl[2]
    K2_2 = max(1e-12, K2_fl[0] + K2_fl[1])
    eps2_tau = flavored_eps(1, [2])
    eps2_2 = flavored_eps(1, [0, 1])
    n2_M2, nt_M2 = run_2f_nardi(M2, K2, eps2_2, eps2_tau, K2_2, K2_tau, 0.0)

    # Valid 2-flavor N_1 washout survival (applicable when M_1 >= 10^9 GeV):
    surv_N2_2f = n2_M2 * math.exp(-3.0 * PI * K1_2 / 8.0) + nt_M2 * math.exp(-3.0 * PI * K1_tau / 8.0)

    # Valid 3-flavor N_1 washout projection ONLY when M_1 < 10^9 GeV (muon Yukawa equilibrated; Engelhard et al. 2007):
    # The coherent (e, mu) asymmetry n2_M2 produced by N_2 projects onto (e, mu) with fractions p_e, p_mu = |Y_{a,2}|^2 / (|Y_{e,2}|^2+|Y_{mu,2}|^2)
    # and then each flavor experiences independent N_1 washout exp(-3 pi K_{1,a}/8):
    if M1 < 1.0e9:
        p_e = K2_fl[0] / K2_2
        p_mu = K2_fl[1] / K2_2
        surv_N2_3f = (
            n2_M2 * (p_e * math.exp(-3.0 * PI * K1_fl[0] / 8.0) + p_mu * math.exp(-3.0 * PI * K1_fl[1] / 8.0))
            + nt_M2 * math.exp(-3.0 * PI * K1_tau / 8.0)
        )
        eta_N2_3f_valid = 0.96e-2 * abs(surv_N2_3f)
    else:
        eta_N2_3f_valid = None

    # Exact signed sum |sum_alpha N_{B-L}^{(alpha)}| (NOT sum |.|):
    eta_1f_z = 0.96e-2 * abs(nbl_1f_z)
    eta_1f_t = 0.96e-2 * abs(nbl_1f_t)
    eta_2f_z = 0.96e-2 * abs(n2_z + nt_z)
    eta_2f_t = 0.96e-2 * abs(n2_t + nt_t)

    res = {
        "eta_1f_zero": eta_1f_z,
        "eta_1f_thermal": eta_1f_t,
        "spread_1f": abs(eta_1f_z - eta_1f_t) / max(eta_1f_z, 1e-30),
        "eta_2f_zero": eta_2f_z,
        "eta_2f_thermal": eta_2f_t,
        "spread_2f": abs(eta_2f_z - eta_2f_t) / max(eta_2f_z, 1e-30),
        "NBL_2f_components_zero": [n2_z, nt_z],
        "eta_N2_2f_surv": 0.96e-2 * abs(surv_N2_2f),
        "eta_N2_3f_surv_valid": eta_N2_3f_valid,
        "eps1_tot": eps1_tot, "eps1_tau": eps1_tau, "eps1_2": eps1_2,
        "eps2_tau": eps2_tau, "eps2_2": eps2_2,
        "K1": K1, "K1_fl": K1_fl, "K2": K2, "K2_fl": K2_fl,
    }
    if return_traj:
        res["traj"] = {
            "z": [float(x) for x in z_eval],
            "N1_zero": [float(x) for x in N1_tr_z],
            "N1_thermal": [float(x) for x in N1_tr_t],
            "N1_eq": [float(0.5 * z * z * kn(2, z)) for z in z_eval],
            "etaB_1f_zero": [float(0.96e-2 * abs(x)) for x in NBL1_tr_z],
            "etaB_1f_thermal": [float(0.96e-2 * abs(x)) for x in NBL1_tr_t],
            "etaB_2f_zero": [float(0.96e-2 * abs(x)) for x in NBL2_tr_z],
            "etaB_2f_thermal": [float(0.96e-2 * abs(x)) for x in NBL2_tr_t],
        }
    return res


def eval_fuzzy_point(ym, p, M3_scale=1.0e14):
    # Locked eta_e = ETA_E_LOCK = 55.0 (realistic charged-lepton mass hierarchy; U_e invariant)
    eta_u, th_e, ph_e, th_M1, eta_M1, th_M2, eta_M2, ph_M2, c_im, c_iso = p
    Y_nu = Y_NU3_STABLE * ym(eta_u, 0.0, 0.0)
    Y_e = ym(ETA_E_LOCK, th_e, ph_e)
    ee, Ue = np.linalg.eigh(Y_e)
    idx_e = np.argsort(np.abs(ee))
    Ue = Ue[:, idx_e]
    ye_ratios = [float(abs(ee[idx_e[0]]) / abs(ee[idx_e[2]])), float(abs(ee[idx_e[1]]) / abs(ee[idx_e[2]]))]
    yu_ev = np.sort(np.abs(np.linalg.eigvalsh(Y_nu)))
    yu_ratios = [float(yu_ev[0] / yu_ev[2]), float(yu_ev[1] / yu_ev[2])]

    M1a = ym(eta_M1, th_M1, 0.0) + c_iso * np.eye(3)
    M2a = ym(eta_M2, th_M2, ph_M2)
    M_R_unit = 0.5 * (M1a + M1a.T) + (1j * c_im) * 0.5 * (M2a + M2a.T)
    M_R_unit /= np.max(np.linalg.svd(M_R_unit, compute_uv=False))
    M_R = M3_scale * M_R_unit
    M_eigs, U_R = takagi_3x3(M_R)
    if M_eigs[0] < 1e7 or M_eigs[1] / M_eigs[0] < 1.25:
        return None
    M_nu = (v_h ** 2) * (Y_nu.T @ np.linalg.inv(M_R) @ Y_nu) * 1.0e9
    m_nu, U_nu = takagi_3x3(M_nu)
    U_pmns = Ue.conj().T @ U_nu
    Ue2, Umu3, Ue3 = abs(U_pmns[0, 1]), abs(U_pmns[1, 2]), abs(U_pmns[0, 2])
    Y_hat = Y_nu @ U_R.conj()
    mbar2 = float(np.sum(m_nu ** 2))

    # Fast 2-flavor estimate for optimization (matching coupled Nardi order of magnitude)
    Y_fl = Ue.conj().T @ Y_hat
    Hf = Y_fl.conj().T @ Y_fl
    M1 = M_eigs[0]
    K1 = ((v_h ** 2) / M1) * Hf[0, 0].real * 1.0e9 / 1.08e-3
    K1_tau = ((v_h ** 2) / M1) * (abs(Y_fl[2, 0]) ** 2) * 1.0e9 / 1.08e-3
    K1_2 = max(1e-12, K1 - K1_tau)
    eps1_t, eps1_2 = 0.0, 0.0
    for j in [1, 2]:
        x = (M_eigs[j] / M1) ** 2
        ct = Y_fl[2, 0].conjugate() * Y_fl[2, j]
        eps1_t += (1.0 / (8.0 * PI * Hf[0, 0].real)) * ((ct * Hf[0, j]).imag * f_crv(x) + (ct * Hf[j, 0]).imag / (1.0 - x))
        c2 = Y_fl[0, 0].conjugate() * Y_fl[0, j] + Y_fl[1, 0].conjugate() * Y_fl[1, j]
        eps1_2 += (1.0 / (8.0 * PI * Hf[0, 0].real)) * ((c2 * Hf[0, j]).imag * f_crv(x) + (c2 * Hf[j, 0]).imag / (1.0 - x))
    eta2f_est = 0.96e-2 * abs(
        eps1_t * kappa_bdp_fast(0.66 * K1_tau, M1, mbar2) + eps1_2 * kappa_bdp_fast(0.71 * K1_2, M1, mbar2)
    )

    # Fast N_2 3-flavor estimate (only valid when M_1 < 10^9 GeV)
    M2 = M_eigs[1]
    K1_fl = [((v_h ** 2) / M1) * (abs(Y_fl[a, 0]) ** 2) * 1.0e9 / 1.08e-3 for a in range(3)]
    K2_fl = [((v_h ** 2) / M2) * (abs(Y_fl[a, 1]) ** 2) * 1.0e9 / 1.08e-3 for a in range(3)]
    K2_tau = K2_fl[2]
    K2_2 = max(1e-12, K2_fl[0] + K2_fl[1])
    eps2_t, eps2_2 = 0.0, 0.0
    for j in [0, 2]:
        x = (M_eigs[j] / M2) ** 2
        ct = Y_fl[2, 1].conjugate() * Y_fl[2, j]
        eps2_t += (1.0 / (8.0 * PI * Hf[1, 1].real)) * ((ct * Hf[1, j]).imag * f_crv(x) + (ct * Hf[j, 1]).imag / (1.0 - x))
        c2 = Y_fl[0, 1].conjugate() * Y_fl[0, j] + Y_fl[1, 1].conjugate() * Y_fl[1, j]
        eps2_2 += (1.0 / (8.0 * PI * Hf[1, 1].real)) * ((c2 * Hf[1, j]).imag * f_crv(x) + (c2 * Hf[j, 1]).imag / (1.0 - x))
    p_e, p_mu = K2_fl[0] / K2_2, K2_fl[1] / K2_2
    etaN2_3f_est = 0.96e-2 * abs(
        eps2_2 * kappa_bdp_fast(0.71 * K2_2, M2, mbar2)
        * (p_e * math.exp(-3.0 * PI * K1_fl[0] / 8.0) + p_mu * math.exp(-3.0 * PI * K1_fl[1] / 8.0))
        + eps2_t * kappa_bdp_fast(0.66 * K2_tau, M2, mbar2) * math.exp(-3.0 * PI * K1_tau / 8.0)
    )
    return M_eigs, m_nu, Ue2, Umu3, Ue3, Y_hat, Ue, mbar2, eta2f_est, etaN2_3f_est, K1, K1_2, K1_tau, yu_ratios, ye_ratios


def find_benchmark(ym, eta_lock, mode_lepto="N1", seed=7, min_K1_each=2.5, max_M1=5.0e11, keep_traj=False):
    rng = np.random.default_rng(seed)
    best_p, best_l = None, 1e99
    eta_m_hi = 450.0 if eta_lock >= 100.0 else 65.0
    for _ in range(10000):
        p = [
            eta_lock,
            rng.uniform(0.15, 1.45), rng.uniform(0.0, 3.14),
            rng.uniform(0.02, 0.95), 10.0 ** rng.uniform(math.log10(4.0), math.log10(eta_m_hi)),
            rng.uniform(0.02, 1.35), 10.0 ** rng.uniform(math.log10(4.0), math.log10(eta_m_hi)),
            rng.uniform(0.15, 2.95), rng.uniform(0.15, 1.6),
            10.0 ** rng.uniform(-7.0, -1.0),
        ]
        res = eval_fuzzy_point(ym, p)
        if res is None:
            continue
        Me, mnu, ue2, umu3, ue3, _, _, _, e1_2f, eN2_3f, K1, K1_2, K1_tau, _, _ = res
        if min(K1_2, K1_tau) < min_K1_each or Me[0] > max_M1:
            continue
        e_target = e1_2f if mode_lepto == "N1" else eN2_3f
        loss = (
            12.0 * ((mnu[2] - 0.0501) / 0.0025) ** 2
            + 12.0 * ((mnu[1] - 0.0086) / 0.0007) ** 2
            + 6.0 * ((ue2 - 0.548) / 0.04) ** 2
            + 8.0 * ((umu3 - 0.730) / 0.04) ** 2
            + 6.0 * ((ue3 - 0.148) / 0.02) ** 2
            + 14.0 * (math.log10(max(e_target, 1e-30) / ETA_B_PLANCK)) ** 2
        )
        if loss < best_l:
            best_l, best_p = loss, p

    def obj(x):
        p = [eta_lock] + list(x)
        if p[4] < 2.0 or p[4] > 600.0 or p[6] < 2.0 or p[6] > 600.0 or p[8] < 0.05 or p[9] < 1e-8 or p[9] > 0.5:
            return 1e9
        res = eval_fuzzy_point(ym, p)
        if res is None:
            return 1e9
        Me, mnu, ue2, umu3, ue3, _, _, _, e1_2f, eN2_3f, K1, K1_2, K1_tau, _, _ = res
        pen = 80.0 * (max(0.0, min_K1_each - K1_2) ** 2 + max(0.0, min_K1_each - K1_tau) ** 2)
        if Me[0] > max_M1:
            pen += 200.0 * (math.log10(Me[0] / max_M1)) ** 2
        e_target = e1_2f if mode_lepto == "N1" else eN2_3f
        return (
            12.0 * ((mnu[2] - 0.0501) / 0.0025) ** 2
            + 12.0 * ((mnu[1] - 0.0086) / 0.0007) ** 2
            + 6.0 * ((ue2 - 0.548) / 0.04) ** 2
            + 8.0 * ((umu3 - 0.730) / 0.04) ** 2
            + 6.0 * ((ue3 - 0.148) / 0.02) ** 2
            + 14.0 * (math.log10(max(e_target, 1e-30) / ETA_B_PLANCK)) ** 2
            + pen
        )

    opt = minimize(obj, best_p[1:], method="Nelder-Mead", options={"maxiter": 1200})
    pf = [eta_lock] + list(opt.x)
    Me, mnu, ue2, umu3, ue3, Yh, Ue, mbar2, _, _, _, _, _, yu_r, ye_r = eval_fuzzy_point(ym, pf)
    boltz = solve_boltzmann_N1_and_N2(Me, Yh, Ue, mbar2, return_traj=keep_traj)
    return {
        "eta_u": eta_lock, "eta_e": ETA_E_LOCK, "mode": mode_lepto,
        "yu_ratios": yu_r, "ye_ratios": ye_r,
        "M_eigs": [float(x) for x in Me],
        "m_nu_eV": [float(x) for x in mnu],
        "sum_m_nu_eV": float(np.sum(mnu)),
        "dm21_sq_eV2": float(mnu[1]**2 - mnu[0]**2),
        "dm31_sq_eV2": float(mnu[2]**2 - mnu[0]**2),
        "PMNS": {"Ue2": float(ue2), "Umu3": float(umu3), "Ue3": float(ue3)},
        "boltzmann": boltz,
        "params": [float(x) for x in pf],
    }


def main():
    print("=== PART 1: Exact Wigner D^(1) Fuzzy 2-Sphere Verification ===")
    ym_8, err8 = build_exact_fuzzy_s2(8.0, 3)
    ym_220, err220 = build_exact_fuzzy_s2(220.0, 3)
    print(f"  j_L =   8 Wigner D^(1) max err = {err8:.2e}")
    print(f"  j_L = 220 Wigner D^(1) max err = {err220:.2e}")

    print("\n=== PART 2: Coupled Nardi A^(2f) Strong-Washout Benchmarks (j_L = 220, Locked y_nu3 = 0.445, eta_e = 55) ===")
    b_18 = find_benchmark(ym_220, eta_lock=18.0, mode_lepto="N1", seed=7, min_K1_each=3.0, max_M1=5.0e11, keep_traj=True)
    b_35 = find_benchmark(ym_220, eta_lock=35.0, mode_lepto="N1", seed=11, min_K1_each=3.0, max_M1=5.0e11, keep_traj=False)
    b_400 = find_benchmark(ym_220, eta_lock=400.0, mode_lepto="N1", seed=13, min_K1_each=1.5, max_M1=5.0e11, keep_traj=False)

    for tag, r in [
        ("eta_u =  18 (N1 strong)", b_18),
        ("eta_u =  35 (N1 strong)", b_35),
        ("eta_u = 400 (top-to-up N1)", b_400),
    ]:
        b = r["boltzmann"]
        print(f"\n  [{tag}] Y_u ratios = ({r['yu_ratios'][0]:.2e}, {r['yu_ratios'][1]:.2e}) | "
              f"Y_e ratios = ({r['ye_ratios'][0]:.2e}, {r['ye_ratios'][1]:.2e})")
        print(f"    M_R  = ({r['M_eigs'][0]:.2e}, {r['M_eigs'][1]:.2e}, {r['M_eigs'][2]:.2e}) GeV | K_1 = {b['K1']:.2f} "
              f"(K1_2={b['K1_fl'][0]+b['K1_fl'][1]:.2f}, K1_tau={b['K1_fl'][2]:.2f})")
        print(f"    m_nu = ({r['m_nu_eV'][0]:.5f}, {r['m_nu_eV'][1]:.4f}, {r['m_nu_eV'][2]:.4f}) eV | "
              f"sum = {r['sum_m_nu_eV']:.4f} eV | dm21^2 = {r['dm21_sq_eV2']:.2e}, dm31^2 = {r['dm31_sq_eV2']:.2e}")
        print(f"    PMNS: |U_e2| = {r['PMNS']['Ue2']:.3f}, |U_mu3| = {r['PMNS']['Umu3']:.3f}, |U_e3| = {r['PMNS']['Ue3']:.3f}")
        print(f"    1-fl eta_B = {b['eta_1f_zero']:.2e} (zero) / {b['eta_1f_thermal']:.2e} (therm) [spread {100*b['spread_1f']:.2f}%]")
        print(f"    2-fl Nardi = {b['eta_2f_zero']:.2e} (zero) / {b['eta_2f_thermal']:.2e} (therm) [spread {100*b['spread_2f']:.1f}%]")
        print(f"    Valid 2-fl N_2 surv = {b['eta_N2_2f_surv']:.2e}")

    assert b_18["boltzmann"]["spread_1f"] < 0.02

    out_path = os.path.join(OUT_DIR, "fuzzy_s2_leptogenesis_results.json")
    with open(out_path, "w") as f:
        json.dump({
            "wigner_err_j8": err8, "wigner_err_j220": err220,
            "bench_N1_j220_eta18": b_18,
            "bench_N1_j220_eta35": b_35,
            "bench_N1_j220_eta400": b_400,
        }, f, indent=2)
    print(f"\nSaved verified results -> {out_path}")


if __name__ == "__main__":
    main()
