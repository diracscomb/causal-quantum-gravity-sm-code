#!/usr/bin/env python3
"""
fuzzy_s2_boltzmann_leptogenesis.py
================================================================================
Exact K_z-block Wigner D^(1) construction of the q = 3 fuzzy 2-sphere three-
generation fiber coupled to full stiff Radau Boltzmann thermal leptogenesis:

  PART 1: Exact K_z-block Wigner D^(1) verification at j_L = 8, 220, and 400.
  PART 2: Universal single-peak q = 3 mass-ratio floor R_q3 = (y_1 y_3)/y_2^2 >= 1/3
          (explaining why a single-peak Y_e cannot match e, mu, tau simultaneously),
          32D KO-dim 6 verification of the traceless B-L quark-lepton operator
          T_ql = (3/2)(I_32 - 3 Q_{B-L}^2) = diag(+1 on quarks, -3 on leptons),
          and exact charged-lepton matrix Y_e proportional to A - 3 c B + c_iso I
          at j_L = 400 matching 2-loop Planck-scale (y_e/y_tau, y_mu/y_tau) to <0.1%.
  PART 3: Exact stiff Radau 2-flavor Nardi Boltzmann leptogenesis benchmarks
          (locked y_nu3 = 0.4432 and M_3 = f_sigma = 1.225e14 GeV from complex-sigma
          Higgs stability) with exact CP-conjugation sign unit test:
          - Primary minimal 8-parameter coplanar M_R benchmark (delta_CP = 270 deg,
            Normal Ordering, sum m_nu = 0.0592 eV, m_bb = 2.97 meV, eta_B = +6.12e-10);
          - Non-coplanar 9-parameter comparison at NuFIT 6.0 delta_CP = 195 deg
            (Normal Ordering, sum m_nu = 0.1004 eV, m_bb = 21.68 meV, eta_B = +6.12e-10,
            0.00% initial-condition spread);
          - Steep up-quark hierarchy boundary audit (eta_nu = 400).

Companion verification script for:
  "Cosmic History from Causal Quantum Gravity" (Dillon Berger)

Runs cleanly under `python3 -W error`.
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
V_H = 246.22 / math.sqrt(2.0)        # 174.10 GeV (electroweak VEV v = 246.22 GeV)
Y_NU3_LOCK = 0.4432                  # Complex-sigma rho = 1.24 benchmark (m_H = 129.2 GeV)
M3_FSIGMA = 1.225382668e14           # Locked f_sigma = v_sigma = 1.225e14 GeV
ETA_B_PLANCK = 6.12e-10

# 2-loop SM + seesaw (y_nu3 = 0.4432) charged-lepton mass ratios at M_P:
YE_RATIO_MP_OBS = (2.8466e-4, 6.0093e-2)

# Exact Nardi et al. (2006) 2-flavor spectator matrix M_w = -A^(2f) for (2 = e+mu, tau):
M_NARDI_2F = np.array([
    [417.0 / 589.0, -120.0 / 589.0],
    [-30.0 / 589.0,  390.0 / 589.0],
], dtype=float)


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


def verify_32d_tql_casimir():
    """Verify exact 32D KO-dim 6, gauge, and Order-One axioms for T_ql = (3/2)(I - 3 Q_{B-L}^2)."""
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

    Y_sm = lift_u5(np.diag([-1/3, -1/3, -1/3, 0.5, 0.5]).astype(complex))
    N_F = sum(cd5[k] @ c5[k] for k in range(5))
    Q_BL = (4.0 / 5.0) * Y_sm - (1.0 / 5.0) * (2.0 * N_F - 5.0 * I32)
    T_ql = 1.5 * (I32 - 3.0 * (Q_BL @ Q_BL))

    P_nc = {
        nc: np.diag([1.0 if sum((b >> (4 - k)) & 1 for k in range(3)) == nc else 0.0 for b in range(32)]).astype(complex)
        for nc in range(4)
    }
    P_q = P_nc[1] + P_nc[2]
    P_l = P_nc[0] + P_nc[3]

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
    af_b = [rep_AF(1.0, Z2, Z3), rep_AF(1j, Z2, Z3)]
    for q in [
        np.array([[1, 0], [0, 1]], dtype=complex),
        np.array([[1j, 0], [0, -1j]], dtype=complex),
        np.array([[0, 1], [-1, 0]], dtype=complex),
        np.array([[0, 1j], [1j, 0]], dtype=complex),
    ]:
        af_b.append(rep_AF(0.0, q, Z3))
    for r in range(3):
        for c in range(3):
            m1 = np.zeros((3, 3), dtype=complex); m1[r, c] = 1.0
            m2 = np.zeros((3, 3), dtype=complex); m2[r, c] = 1j
            af_b.append(rep_AF(0.0, Z2, m1))
            af_b.append(rep_AF(0.0, Z2, m2))
    af_opp = [C @ b.T @ Cinv for b in af_b]

    err_id = float(np.max(np.abs(T_ql - (P_q - 3.0 * P_l))))
    tr_tql = float(np.real(np.trace(T_ql)))
    err_herm = float(np.max(np.abs(T_ql - T_ql.conj().T)))
    err_J = float(np.max(np.abs(C @ T_ql.conj() @ Cinv - T_ql)))
    err_gam = float(np.max(np.abs(_comm(T_ql, gamma_F))))
    err_AF = max(float(np.max(np.abs(_comm(T_ql, a)))) for a in af_b)

    h = np.array([0.37 - 0.19j, 0.61 + 0.28j], dtype=complex)
    D_H = h[0] * cd5[3] + np.conj(h[0]) * c5[3] + h[1] * cd5[4] + np.conj(h[1]) * c5[4]
    D_H = 0.5 * (D_H + C @ D_H.conj() @ Cinv)
    D_mod = (I32 + 0.35 * T_ql) @ D_H + (0.8 + 0.4j) * O_minus + (0.8 - 0.4j) * O_plus
    err_o1 = max(float(np.max(np.abs(_comm(_comm(D_mod, a), bo)))) for a in af_b for bo in af_opp)
    assert max(err_id, abs(tr_tql), err_herm, err_J, err_gam, err_AF, err_o1) < 1e-13
    return {
        "id_err": err_id, "trace": tr_tql, "herm_err": err_herm,
        "J_err": err_J, "gamma_err": err_gam, "AF_comm_err": err_AF, "order1_err": err_o1,
    }


def build_exact_fuzzy_s2(j_L, q_flux=3, verify_dense=True):
    """Exact K_z-block solver + Wigner D^(1) rotational covariance check."""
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
        GL = np.zeros((nb, nb), dtype=float)
        GR = np.zeros((nb, nb), dtype=float)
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
        if v0[int(np.argmax(np.abs(v0)))] < 0.0:
            v0 = -v0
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

    def rot_s1(th, ph, psi=0.0):
        return expm(-1j * ph * K3z) @ expm(-1j * th * K3y) @ expm(-1j * psi * K3z)

    def yuk_mat(eta, th=0.0, ph=0.0):
        ex = np.exp(eta * (x_grid - 1.0))
        d = P_mL @ ex
        if abs(th) < 1e-14 and abs(ph) < 1e-14:
            Y = np.diag(d).astype(complex)
        else:
            U = rot_s1(th, ph, 0.0)
            Y = U @ np.diag(d) @ U.conj().T
        Y = 0.5 * (Y + Y.conj().T)
        return Y / np.max(np.abs(np.linalg.eigvalsh(Y)))

    wigner_err = 0.0
    if verify_dense:
        th_t, ph_t, eta_t = 0.73, 1.19, 9.5
        A_t = (math.sin(th_t) * math.cos(ph_t) * Lx_L + math.sin(th_t) * math.sin(ph_t) * Ly_L + math.cos(th_t) * Lz_L) / j_L
        Y_dense = proj3(expm(eta_t * A_t))
        Y_dense = 0.5 * (Y_dense + Y_dense.conj().T)
        Y_dense /= np.max(np.abs(np.linalg.eigvalsh(Y_dense)))
        wigner_err = float(np.max(np.abs(yuk_mat(eta_t, th_t, ph_t) - Y_dense)))
        assert wigner_err < 1e-13
    return yuk_mat, rot_s1, wigner_err


def f_crv(x):
    return math.sqrt(x) * (1.0 - (1.0 + x) * math.log((1.0 + x) / x) + 1.0 / (1.0 - x))


def takagi_3x3(M):
    B = np.block([[M.real, M.imag], [M.imag, -M.real]])
    ev, vec = np.linalg.eigh(B)
    pos = np.argsort(ev)[3:]
    s = ev[pos]
    U = vec[:3, pos] + 1j * vec[3:, pos]
    return s, U


def extract_pmns_observables(Ue, M_nu_eV):
    """Exact rephasing-invariant PMNS angles, delta_CP in [0, 360) deg, sum m_nu, and m_beta_beta (NO)."""
    m, U_tak = takagi_3x3(M_nu_eV)
    U = Ue.conj().T @ U_tak
    s13_2 = float(abs(U[0, 2]) ** 2)
    c13_2 = max(1.0 - s13_2, 1e-15)
    s12_2 = float((abs(U[0, 1]) ** 2) / c13_2)
    s23_2 = float((abs(U[1, 2]) ** 2) / c13_2)

    q_prod = U[0, 1] * U[1, 2] * np.conj(U[0, 2]) * np.conj(U[1, 1])
    J = float(np.imag(q_prod))
    X = float(np.real(q_prod)) + (abs(U[0, 1]) ** 2) * (abs(U[1, 2]) ** 2) * s13_2 / c13_2
    delta_deg = math.degrees(math.atan2(J, X) % (2.0 * PI))

    m_bb = float(abs(np.sum((U[0, :] ** 2) * m)))
    m_bb_dir = float(abs((Ue.conj().T @ M_nu_eV @ Ue.conj())[0, 0]))
    assert abs(m_bb - m_bb_dir) < 1e-10 * max(1.0, float(np.max(m)))
    return {
        "m_nu_eV": [float(x) for x in m],
        "sum_m_nu_eV": float(np.sum(m)),
        "dm21_sq_eV2": float(m[1] ** 2 - m[0] ** 2),
        "dm31_sq_eV2": float(m[2] ** 2 - m[0] ** 2),
        "s12_2": s12_2, "s23_2": s23_2, "s13_2": s13_2,
        "Ue2": float(abs(U[0, 1])), "Umu3": float(abs(U[1, 2])), "Ue3": float(abs(U[0, 2])),
        "J_PMNS": J, "delta_CP_deg": delta_deg, "m_beta_beta_meV": 1.0e3 * m_bb,
    }


def solve_boltzmann_radau_signed(M_eigs, Y_hat, Ue, m_bar_sq, return_traj=False):
    """Exact stiff Radau 1-flavor and coupled 2-flavor Nardi Boltzmann solver returning SIGNED eta_B."""
    Y_fl = Ue.conj().T @ Y_hat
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
    K1 = ((V_H ** 2) / M1) * H[0, 0].real * 1.0e9 / 1.08e-3
    K1_fl = [((V_H ** 2) / M1) * (abs(Y_fl[a, 0]) ** 2) * 1.0e9 / 1.08e-3 for a in range(3)]
    K1_tau = K1_fl[2]
    K1_2 = max(1e-12, K1_fl[0] + K1_fl[1])
    eps1_tot = flavored_eps(0, [0, 1, 2])
    eps1_tau = flavored_eps(0, [2])
    eps1_2 = flavored_eps(0, [0, 1])

    z_eval = np.geomspace(0.05, 50.0, 220) if return_traj else None

    def run_1f(M_i, K_tot, eps_tot, N_init, keep_traj=False):
        w_pref = 0.186 * (M_i / 1.0e10) * (m_bar_sq / (0.05 ** 2))
        def rhs(z, y):
            Ni, NBL = y
            k1, k2 = float(kn(1, z)), float(kn(2, z))
            Neq = 0.5 * z * z * k2
            D = K_tot * z * (k1 / max(k2, 1e-300))
            W_ID = 0.25 * K_tot * (z ** 3) * k1
            W_dL2 = w_pref / (1.0 + z * z)
            return [-D * (Ni - Neq), -eps_tot * D * (Ni - Neq) - (W_ID + W_dL2) * NBL]
        sol = solve_ivp(rhs, (0.02, 50.0), [N_init, 0.0],
                        t_eval=z_eval if keep_traj else None, method="Radau", rtol=1e-9, atol=1e-18)
        if keep_traj:
            return float(sol.y[1, -1]), sol.y[0], sol.y[1]
        return float(sol.y[1, -1])

    def run_2f_nardi(M_i, K_tot, eps_2, eps_tau, K_2, K_tau, N_init, keep_traj=False):
        w_pref = 0.186 * (M_i / 1.0e10) * (m_bar_sq / (0.05 ** 2))
        def rhs(z, y):
            Ni, N2, Ntau = y
            k1, k2 = float(kn(1, z)), float(kn(2, z))
            Neq = 0.5 * z * z * k2
            D = K_tot * z * (k1 / max(k2, 1e-300))
            W2 = 0.25 * K_2 * (z ** 3) * k1
            Wtau = 0.25 * K_tau * (z ** 3) * k1
            W_dL2 = w_pref / (1.0 + z * z)
            return [
                -D * (Ni - Neq),
                -eps_2 * D * (Ni - Neq) - W2 * (M_NARDI_2F[0, 0] * N2 + M_NARDI_2F[0, 1] * Ntau) - W_dL2 * N2,
                -eps_tau * D * (Ni - Neq) - Wtau * (M_NARDI_2F[1, 0] * N2 + M_NARDI_2F[1, 1] * Ntau) - W_dL2 * Ntau,
            ]
        sol = solve_ivp(rhs, (0.02, 50.0), [N_init, 0.0, 0.0],
                        t_eval=z_eval if keep_traj else None, method="Radau", rtol=1e-9, atol=1e-18)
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

    # N_2 survival check
    M2 = M_eigs[1]
    K2 = ((V_H ** 2) / M2) * H[1, 1].real * 1.0e9 / 1.08e-3
    K2_fl = [((V_H ** 2) / M2) * (abs(Y_fl[a, 1]) ** 2) * 1.0e9 / 1.08e-3 for a in range(3)]
    K2_tau, K2_2 = K2_fl[2], max(1e-12, K2_fl[0] + K2_fl[1])
    n2_M2, nt_M2 = run_2f_nardi(M2, K2, flavored_eps(1, [0, 1]), flavored_eps(1, [2]), K2_2, K2_tau, 0.0)
    surv_N2_2f = n2_M2 * math.exp(-3.0 * PI * K1_2 / 8.0) + nt_M2 * math.exp(-3.0 * PI * K1_tau / 8.0)

    eta_1f_z_s, eta_1f_t_s = 0.96e-2 * nbl_1f_z, 0.96e-2 * nbl_1f_t
    eta_2f_z_s, eta_2f_t_s = 0.96e-2 * (n2_z + nt_z), 0.96e-2 * (n2_t + nt_t)
    res = {
        "eta_1f_signed_zero": eta_1f_z_s,
        "eta_1f_signed_thermal": eta_1f_t_s,
        "eta_1f_zero": abs(eta_1f_z_s),
        "eta_1f_thermal": abs(eta_1f_t_s),
        "spread_1f": abs(eta_1f_z_s - eta_1f_t_s) / max(abs(eta_1f_z_s), 1e-30),
        "eta_2f_signed_zero": eta_2f_z_s,
        "eta_2f_signed_thermal": eta_2f_t_s,
        "eta_2f_zero": abs(eta_2f_z_s),
        "eta_2f_thermal": abs(eta_2f_t_s),
        "spread_2f": abs(eta_2f_z_s - eta_2f_t_s) / max(abs(eta_2f_z_s), 1e-30),
        "eta_N2_2f_surv": 0.96e-2 * abs(surv_N2_2f),
        "K1": K1, "K1_fl": K1_fl, "K1_2": K1_2, "K1_tau": K1_tau,
        "eps1_tot": eps1_tot, "eps1_2": eps1_2, "eps1_tau": eps1_tau,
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


def eval_casimir_benchmark(ym, rot_s1, U0_e, x, coplanar=True, return_traj=False):
    """Evaluate a minimal Casimir-U_e seesaw + Radau 2-flavor Nardi Boltzmann point."""
    if coplanar:
        log_en, th_e, ph_e, psi_e, log_em, th1, th2, c_im = x
        ph2 = 0.0
    else:
        log_en, th_e, ph_e, psi_e, log_em, th1, th2, ph2, c_im = x
    eta_nu = 10.0 ** log_en
    eta_M = 10.0 ** log_em
    Y_nu = Y_NU3_LOCK * ym(eta_nu, 0.0, 0.0)
    Ue = rot_s1(th_e, ph_e, psi_e) @ U0_e
    M1a = ym(eta_M, th1, 0.0)
    M2a = ym(eta_M, th2, ph2)
    MR_unit = 0.5 * (M1a + M1a.T) + (1j * c_im) * 0.5 * (M2a + M2a.T)
    MR_unit /= float(np.max(np.linalg.svd(MR_unit, compute_uv=False)))
    M_R = M3_FSIGMA * MR_unit
    M_eigs, U_R = takagi_3x3(M_R)
    M_nu = -(V_H ** 2) * (Y_nu @ np.linalg.inv(M_R) @ Y_nu.T) * 1.0e9
    obs = extract_pmns_observables(Ue, M_nu)
    Y_hat = Y_nu @ U_R.conj()
    mbar2 = float(np.sum(np.array(obs["m_nu_eV"]) ** 2))
    boltz = solve_boltzmann_radau_signed(M_eigs, Y_hat, Ue, mbar2, return_traj=return_traj)
    ynu_ev = np.sort(np.abs(np.linalg.eigvalsh(Y_nu)))
    return {
        "eta_nu": eta_nu, "eta_M": eta_M, "coplanar_MR": coplanar,
        "n_params_nu_lepto": 8 if coplanar else 9,
        "ynu_ratios": [float(ynu_ev[0] / ynu_ev[2]), float(ynu_ev[1] / ynu_ev[2])],
        "M_eigs": [float(v) for v in M_eigs],
        "obs": obs,
        "boltzmann": boltz,
        "params": [float(v) for v in x],
    }


def eval_steep_hierarchy_boundary(ym, rot_s1, U0_e, eta_nu=400.0):
    """Audit the steep up-quark-like Y_nu hierarchy boundary at M_3 = f_sigma."""
    Y_nu = Y_NU3_LOCK * ym(eta_nu, 0.0, 0.0)
    ynu_ev = np.sort(np.abs(np.linalg.eigvalsh(Y_nu)))
    rng = np.random.default_rng(13)
    best = (1e99, None)
    for _ in range(3500):
        x = [rng.uniform(0.1, 3.0), rng.uniform(-PI, PI), rng.uniform(-PI, PI),
             rng.uniform(1.0, 2.8), rng.uniform(0.05, 1.5), rng.uniform(0.05, 1.5),
             rng.uniform(0.1, 2.5), rng.uniform(-6.0, -1.5)]
        Ue = rot_s1(x[0], x[1], x[2]) @ U0_e
        em = 10.0 ** x[3]
        M1a = ym(em, x[4], 0.0) + (10.0 ** x[7]) * np.eye(3)
        M2a = ym(em, x[5], 0.0)
        MRu = 0.5 * (M1a + M1a.T) + (1j * x[6]) * 0.5 * (M2a + M2a.T)
        MRu /= float(np.max(np.linalg.svd(MRu, compute_uv=False)))
        M_R = M3_FSIGMA * MRu
        Me, UR = takagi_3x3(M_R)
        if Me[0] < 1e9 or Me[0] > 5e11 or Me[1] / Me[0] < 1.3:
            continue
        M_nu = -(V_H ** 2) * (Y_nu @ np.linalg.inv(M_R) @ Y_nu.T) * 1.0e9
        obs = extract_pmns_observables(Ue, M_nu)
        l = ((obs["m_nu_eV"][2] - 0.050) / 0.005) ** 2 + ((obs["m_nu_eV"][1] - 0.0086) / 0.001) ** 2
        if l < best[0]:
            best = (l, (Me, obs))
    Me, obs = best[1]
    return {
        "eta_nu": eta_nu,
        "ynu_ratios": [float(ynu_ev[0] / ynu_ev[2]), float(ynu_ev[1] / ynu_ev[2])],
        "M_eigs": [float(v) for v in Me],
        "m_nu_eV": obs["m_nu_eV"],
        "sum_m_nu_eV": obs["sum_m_nu_eV"],
    }


def main():
    print("=== PART 1: Exact K_z-Block Wigner D^(1) Verification (j_L = 8, 220, 400) ===")
    _, _, err8 = build_exact_fuzzy_s2(8.0, 3, verify_dense=True)
    ym_220, _, err220 = build_exact_fuzzy_s2(220.0, 3, verify_dense=True)
    ym_400, rot_400, err400 = build_exact_fuzzy_s2(400.0, 3, verify_dense=True)
    print(f"  j_L =   8 Wigner D^(1) max err = {err8:.2e}")
    print(f"  j_L = 220 Wigner D^(1) max err = {err220:.2e}")
    print(f"  j_L = 400 Wigner D^(1) max err = {err400:.2e}")

    print("\n=== PART 2: Single-Peak q = 3 Floor & 32D B-L Casimir Charged-Lepton Matrix ===")
    R_vals = []
    for eta in np.geomspace(0.05, 800.0, 60):
        ev = np.sort(np.linalg.eigvalsh(ym_400(float(eta), 0.0, 0.0)))
        R_vals.append(float(ev[0] * ev[2] / (ev[1] ** 2)))
    R_min_single = min(R_vals)
    ev_55 = np.sort(np.linalg.eigvalsh(ym_220(55.0, 0.0, 0.0)))
    r55_e, r55_mu = float(ev_55[0] / ev_55[2]), float(ev_55[1] / ev_55[2])
    assert R_min_single > 1.0 / 3.0 - 1e-6
    print(f"  Single-peak q = 3 invariant floor: min R_q3 = {R_min_single:.4f} >= 1/3 (observed R_e(M_P) = 0.0788)")
    print(f"  Single-peak eta_e = 55 check: (y_e/y_tau, y_mu/y_tau) = ({r55_e:.2e}, {r55_mu:.4f}) [m_mu/m_tau 2.9x low]")

    tql_axioms = verify_32d_tql_casimir()
    print(f"  32D T_ql = (3/2)(I - 3 Q_{{B-L}}^2): id_err={tql_axioms['id_err']:.1e}, Tr={tql_axioms['trace']:.1e}, "
          f"J_err={tql_axioms['J_err']:.1e}, AF_comm={tql_axioms['AF_comm_err']:.1e}, Order-One={tql_axioms['order1_err']:.1e}")

    # Exact Casimir charged-lepton matrix at j_L = 400: Y_e proportional to A - 3 c B + c_iso I
    A_400 = ym_400(221.4, 0.0, 0.0)
    B_400 = ym_400(14.5, math.radians(39.58), 0.0)
    Ye_cas = A_400 - 3.0 * 0.06339 * B_400 + 3.53e-4 * np.eye(3)
    ev_e, Ue_raw = np.linalg.eigh(0.5 * (Ye_cas + Ye_cas.conj().T))
    idx_e = np.argsort(np.abs(ev_e))
    se_cas = np.abs(ev_e[idx_e])
    ye_cas_ratios = [float(se_cas[0] / se_cas[2]), float(se_cas[1] / se_cas[2])]
    U0_e = Ue_raw[:, idx_e].real.astype(complex)
    assert np.max(np.abs(Ue_raw.imag)) < 1e-13
    th12_e_deg = math.degrees(math.asin(abs(U0_e[1, 0])))
    print(f"  Casimir Y_e = A - 3 c B + c_iso I (j_L=400): ratios = ({ye_cas_ratios[0]:.4e}, {ye_cas_ratios[1]:.4f}) "
          f"vs 2-loop M_P ({YE_RATIO_MP_OBS[0]:.4e}, {YE_RATIO_MP_OBS[1]:.4f}); intrinsic twist = {th12_e_deg:.2f} deg")

    print("\n=== PART 3: Coupled 2-Flavor Nardi Radau Boltzmann Benchmarks (Casimir U_e, Locked y_nu3 & M_3=f_sigma) ===")
    # Primary minimal 8-parameter coplanar M_R benchmark (delta_CP = 270 deg, minimal sum m_nu = 0.0592 eV)
    x_270 = [1.13330106, 1.16798796, -7.25298166, -2.68741948, 1.79465044, -0.06868456, 0.36470248, -0.43394375]
    b_270 = eval_casimir_benchmark(ym_400, rot_400, U0_e, x_270, coplanar=True, return_traj=True)

    # Exact CP-conjugation sign unit test on primary benchmark (flipping CP phases flips sgn(eta_B) and delta_CP -> 360 - delta_CP)
    x_270_cp = [x_270[0], x_270[1], -x_270[2], -x_270[3], x_270[4], x_270[5], x_270[6], -x_270[7]]
    b_270_cp = eval_casimir_benchmark(ym_400, rot_400, U0_e, x_270_cp, coplanar=True, return_traj=False)
    cp_dcp_sum = (b_270["obs"]["delta_CP_deg"] + b_270_cp["obs"]["delta_CP_deg"]) % 360.0
    cp_eta_err = abs(b_270["boltzmann"]["eta_2f_signed_zero"] + b_270_cp["boltzmann"]["eta_2f_signed_zero"]) / abs(b_270["boltzmann"]["eta_2f_signed_zero"])
    assert min(cp_dcp_sum, 360.0 - cp_dcp_sum) < 1e-7 and cp_eta_err < 1e-6
    print(f"  [CP-conjugation unit test PASSED] dCP+dCP_bar = {b_270['obs']['delta_CP_deg'] + b_270_cp['obs']['delta_CP_deg']:.6f} deg, "
          f"eta_B sign-flip rel err = {cp_eta_err:.2e}")

    # Non-coplanar 9-parameter comparison at NuFIT 6.0 best fit delta_CP = 195 deg (elevated sum m_nu = 0.1004 eV)
    x_195 = [0.65245122, 0.48769079, -0.17566865, 6.08381211, 2.76556025, 0.30251175, 0.42373932, 2.30916438, 0.72254035]
    b_195 = eval_casimir_benchmark(ym_400, rot_400, U0_e, x_195, coplanar=False, return_traj=False)

    # Steep up-quark-like hierarchy boundary check
    b_400_bnd = eval_steep_hierarchy_boundary(ym_400, rot_400, U0_e, eta_nu=400.0)

    for tag, r in [
        ("Minimal 8p coplanar M_R (delta_CP = 270 deg)", b_270),
        ("Non-coplanar 9p M_R     (delta_CP = 195 deg)", b_195),
    ]:
        o, bz = r["obs"], r["boltzmann"]
        print(f"\n  [{tag}] eta_nu = {r['eta_nu']:.2f}, eta_M = {r['eta_M']:.1f}")
        print(f"    M_R  = ({r['M_eigs'][0]:.3e}, {r['M_eigs'][1]:.3e}, {r['M_eigs'][2]:.3e}) GeV | K_1 = {bz['K1']:.2f} "
              f"(K1_2={bz['K1_2']:.2f}, K1_tau={bz['K1_tau']:.2f})")
        print(f"    m_nu = ({o['m_nu_eV'][0]:.5f}, {o['m_nu_eV'][1]:.5f}, {o['m_nu_eV'][2]:.5f}) eV | "
              f"sum = {o['sum_m_nu_eV']:.4f} eV | m_bb = {o['m_beta_beta_meV']:.2f} meV")
        print(f"    dm21^2 = {o['dm21_sq_eV2']:.4e}, dm31^2 = {o['dm31_sq_eV2']:.4e} eV^2")
        print(f"    sin^2(th12, th23, th13) = ({o['s12_2']:.4f}, {o['s23_2']:.4f}, {o['s13_2']:.5f}) | delta_CP = {o['delta_CP_deg']:.2f} deg")
        print(f"    2-fl Nardi eta_B = {bz['eta_2f_signed_zero']:+.3e} (zero) / {bz['eta_2f_signed_thermal']:+.3e} (therm) "
              f"[spread {100*bz['spread_2f']:.2f}%] | 1-fl = {bz['eta_1f_zero']:.2e} | N_2 surv = {bz['eta_N2_2f_surv']:.2e}")

    print(f"\n  [Steep up-quark boundary eta_nu = 400] y_nu ratios = ({b_400_bnd['ynu_ratios'][0]:.2e}, {b_400_bnd['ynu_ratios'][1]:.2e}) -> "
          f"m_nu2 drops to {b_400_bnd['m_nu_eV'][1]:.2e} eV at M_3 = f_sigma")

    assert b_270["boltzmann"]["eta_2f_signed_zero"] > 5.8e-10
    assert b_195["boltzmann"]["eta_2f_signed_zero"] > 5.8e-10
    assert b_270["boltzmann"]["spread_2f"] < 0.06
    assert b_195["boltzmann"]["spread_2f"] < 0.01

    out_path = os.path.join(OUT_DIR, "fuzzy_s2_leptogenesis_results.json")
    with open(out_path, "w") as f:
        json.dump({
            "wigner_err_j8": err8, "wigner_err_j220": err220, "wigner_err_j400": err400,
            "single_peak_R_min": R_min_single,
            "single_peak_eta55_ratios": [r55_e, r55_mu],
            "tql_32d_axioms": tql_axioms,
            "casimir_ye_ratios_MP": ye_cas_ratios,
            "casimir_ye_ratios_obs_MP": list(YE_RATIO_MP_OBS),
            "casimir_intrinsic_twist_deg": th12_e_deg,
            "cp_conj_eta_rel_err": cp_eta_err,
            "bench_casimir_8p_dcp270": b_270,
            "bench_casimir_9p_dcp195": b_195,
            "boundary_steep_eta400": b_400_bnd,
        }, f, indent=2)
    print(f"\nSaved results -> {out_path}")


if __name__ == "__main__":
    main()
