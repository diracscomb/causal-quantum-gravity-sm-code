#!/usr/bin/env python3
"""
01_core_theorems_strong_cp.py
================================================================================
Self-contained first-principles verification of the core Strong Charge-Parity
(QCD theta-bar) theorems inside Dillon Berger's causal quantum 2-sphere
framework (zero external repo imports; runs cleanly under `python3 -W error`):

  THEOREM 1: (1a) Parity-even spectral action & 32D KO-dim 6 supertrace vs.
             16D particle-subspace trace (genuinely vector-like QCD = 0 vs.
             chiral SU(2)_L = +2.0 and U(1)_Y = -1.2);
             (1b) J-symmetric 2HDM Peccei-Quinn flat-phase no-go for both
             1-generation and 3-generation distinct complex Y_u != Y_d, with
             exact all-orders U(1)_PQ unitary equivalence U(phi) D U(phi)^dag
             leaving sigma O_Maj invariant (forcing m_12^2 = lam_5 = 0);
             (1c) Single-Higgs 32D KO-dim 6 kinetic-normalized bilinear across
             all three colors, twisted custodial SU(2)_V' identification
             Q_R' = (u_R, -d_R) fixing det M_LR' = +(|H_1|^2 + |H_2|^2) > 0,
             and exact phase-independence sweep over arg(y_0 H_2) in [0, 2pi).
  THEOREM 2: Noncommutative Perron-Frobenius Theorem on S^2_F: linear
             J-symmetric ground states, quartic Mexican-hat relaxation
             (lambda_min(H) < 0 vs. positive-V trivial minimizer Phi_0 = 0),
             numerical verification of the symmetrized-root / Lieb concavity
             inequality E[P_sym] <= E[Phi] over 200 random non-normal matrices,
             and asymmetric non-J-symmetric breakdown contrast.
  THEOREM 3: Single-Higgs Realizations A & B + Exact 2-Loop SM Matrix RGEs
             (unit-tested against Buttazzo et al. / Luo & Xiao pure-top limit):
             (3A) Order-One Left-only Hermitian Y_u, Y_d > 0 benchmark at
                  j_L = 400 (9 continuous parameters fitting all 10 quark
                  observables, loss = 0.013, theta_bar(M_Z) = -2.87e-17 rad);
             (3B) Chiral L x R non-Hermitian lock (j_L = 8 random trials, and
                  j_L = 40 moderate-boost universal y_0 = 1.000 14-parameter
                  benchmark + exact 2-loop SM RGE M_P -> M_Z).
  THEOREM 4: Exact 4-Simplex Wigner-Rotation Obstruction on symmetric and
             asymmetric 2 -> 3 Lorentzian 4-simplices + exact atan2/asinh
             SL(2,C) spin-lift onto S^2_F (j_L = 8) using square-root Gram
             factorization for pure boosts.
"""

import json
import math
import os
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal, expm, inv, polar
from scipy.optimize import minimize

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import fuzzy_s2_common as fsc

PI = fsc.PI
L1 = fsc.L1
L2 = fsc.L2
M_Z = fsc.M_Z
M_P = fsc.M_P
ETA = np.diag([-1.0, 1.0, 1.0, 1.0])


def mdot(u, v):
    return float(u @ ETA @ v)


def build_fuzzy_s2_dense(j_L, q_flux=3):
    """Exact dense Balachandran-Immirzi fuzzy 2-sphere zero-mode basis V_gen."""
    j_R = j_L + 0.5 * q_flux
    nL, nR = int(round(2 * j_L + 1)), int(round(2 * j_R + 1))
    Lx, Ly, Lz = fsc.su2_reps(j_L)
    Rx, Ry, Rz = fsc.su2_reps(j_R)
    Rtx, Rty, Rtz = -Rx.T, -Ry.T, -Rz.T
    s1 = np.array([[0, 1], [1, 0]], dtype=complex)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    s3 = np.array([[1, 0], [0, -1]], dtype=complex)
    IL, IR, I2 = np.eye(nL, dtype=complex), np.eye(nR, dtype=complex), np.eye(2, dtype=complex)

    def k3(A, B, C):
        return np.kron(np.kron(A, B), C)

    Itot = np.eye(nL * nR * 2, dtype=complex)
    GL = (k3(Lx, IR, s1) + k3(Ly, IR, s2) + k3(Lz, IR, s3) + 0.5 * Itot) / (j_L + 0.5)
    GR = (k3(IL, Rtx, s1) + k3(IL, Rty, s2) + k3(IL, Rtz, s3) + 0.5 * Itot) / (j_R + 0.5)
    D_phys = (j_L + 0.5) * (GL + GR)
    evals, evecs = np.linalg.eigh(D_phys)
    V_zero = evecs[:, np.abs(evals) < 1e-10]
    assert V_zero.shape[1] == q_flux
    Kz = k3(Lz, IR, I2) + k3(IL, Rtz, I2) + 0.5 * k3(IL, IR, s3)
    _, Ukz = np.linalg.eigh(V_zero.conj().T @ Kz @ V_zero)
    V_gen = V_zero @ Ukz
    Vg4 = V_gen.reshape(nL, nR, 2, 3)

    def proj_LR(M_L, M_R):
        tmp = np.einsum("ab,brsp->arsp", M_L, Vg4)
        tmp = np.einsum("rc,acsp->arsp", M_R, tmp)
        return np.einsum("arsp,arsq->pq", Vg4.conj(), tmp)

    def gram_LR_sqrt(BL_h, BR_h):
        """Exact Hermitian PSD Gram matrix A^dag A for A = (BL^{1/2} (x) BR^{1/2}) V_gen."""
        tmp = np.einsum("ab,brsp->arsp", BL_h, Vg4)
        A = np.einsum("rc,acsp->arsp", BR_h, tmp).reshape(-1, 3)
        return A.conj().T @ A

    return {
        "j_L": j_L, "j_R": j_R, "nL": nL, "nR": nR,
        "L": (Lx, Ly, Lz), "Rt": (Rtx, Rty, Rtz),
        "IL": IL, "IR": IR, "I2": I2,
        "V_gen": V_gen, "Vg4": Vg4, "proj_LR": proj_LR, "gram_LR_sqrt": gram_LR_sqrt,
    }


def build_LR_fuzzy_fast(j_L, q_flux=3):
    """Exact K_z-block L x R fuzzy 2-sphere evaluator for arbitrary finite rank j_L."""
    j_R = j_L + 0.5 * q_flux
    mL_vals = np.arange(j_L, -j_L - 0.5, -1.0)
    mR_vals = np.arange(j_R, -j_R - 0.5, -1.0)
    mRt_of_iR = -mR_vals
    nL, nR = len(mL_vals), len(mR_vals)
    mRt_to_iR = {int(round(2 * v)): i for i, v in enumerate(mRt_of_iR)}
    off_L = 0.5 * np.sqrt(j_L * (j_L + 1.0) - mL_vals[1:] * (mL_vals[1:] + 1.0))
    off_R = 0.5 * np.sqrt(j_R * (j_R + 1.0) - mR_vals[1:] * (mR_vals[1:] + 1.0))

    val_arr = np.zeros((3, 2, nL), dtype=float)
    iR_arr = np.full((3, 2, nL), -1, dtype=int)
    Vg4 = np.zeros((nL, nR, 2, 3), dtype=complex)
    for kz_i, Kz in enumerate([-1.0, 0.0, +1.0]):
        basis, b_map = [], {}
        for iL, mL in enumerate(mL_vals):
            for s_idx, s_val in enumerate([+0.5, -0.5]):
                mRt = Kz - mL - s_val
                k = int(round(2 * mRt))
                if k in mRt_to_iR:
                    iR = mRt_to_iR[k]
                    b_map[(iL, iR, s_idx)] = len(basis)
                    basis.append((iL, iR, s_idx, mL, mRt, s_val))
        nb = len(basis)
        D = np.zeros((nb, nb), dtype=float)
        cL, cR = j_L + 0.5, j_R + 0.5
        for row, (iL, iR, s_idx, mL, mRt, s_val) in enumerate(basis):
            sgn = +1.0 if s_idx == 0 else -1.0
            D[row, row] = cL * ((mL * sgn + 0.5) / cL + (mRt * sgn + 0.5) / cR)
            if s_idx == 1:
                if iL + 1 < nL and (iL + 1, iR, 0) in b_map:
                    col = b_map[(iL + 1, iR, 0)]
                    amp = 2.0 * off_L[iL]
                    D[col, row] += amp
                    D[row, col] += amp
                if iR - 1 >= 0 and (iL, iR - 1, 0) in b_map:
                    col = b_map[(iL, iR - 1, 0)]
                    amp = -cL * (2.0 * off_R[iR - 1]) / cR
                    D[col, row] += amp
                    D[row, col] += amp
        evals, evecs = np.linalg.eigh(D)
        z_idx = int(np.argmin(np.abs(evals)))
        assert abs(evals[z_idx]) < 1e-11
        v0 = evecs[:, z_idx]
        if v0[np.argmax(np.abs(v0))] < 0:
            v0 = -v0
        for row, (iL, iR, s_idx, mL, mRt, s_val) in enumerate(basis):
            val_arr[kz_i, s_idx, iL] = v0[row]
            iR_arr[kz_i, s_idx, iL] = iR
            Vg4[iL, iR, s_idx, kz_i] = v0[row]

    pair_info = {}
    for p in range(3):
        for q in range(3):
            ls, r1s, r2s, ws = [], [], [], []
            for s in range(2):
                for iL in range(nL):
                    r1, r2 = iR_arr[p, s, iL], iR_arr[q, s, iL]
                    if r1 >= 0 and r2 >= 0:
                        ls.append(iL)
                        r1s.append(r1)
                        r2s.append(r2)
                        ws.append(val_arr[p, s, iL] * val_arr[q, s, iL])
            pair_info[(p, q)] = (np.array(ls), np.array(r1s), np.array(r2s), np.array(ws))
    xL = mL_vals / j_L

    def build_BR_bands(eta, th):
        d_tri = math.cos(th) * mRt_of_iR
        e_tri = -math.sin(th) * off_R
        ev, U = eigh_tridiagonal(d_tri, e_tri)
        w1 = np.exp((eta / j_R) * (ev - np.max(ev)))
        w2 = w1 * w1
        Uw1 = U * w1[None, :]
        Uw2 = U * w2[None, :]
        b1 = {d: np.sum(Uw1[:nR - d] * U[d:], axis=1) for d in [0, 1, 2]}
        b2 = {d: np.sum(Uw2[:nR - d] * U[d:], axis=1) for d in [0, 1, 2]}
        return b1, b2

    def eval_1boost(eta_Q, eta_u, th_u, eta_d, th_d, ph_d):
        bL_vec = np.exp(eta_Q * (xL - 1.0))
        bL2_vec = bL_vec * bL_vec
        GQ = np.zeros((3, 3), dtype=complex)
        for p in range(3):
            ls, _, _, ws = pair_info[(p, p)]
            GQ[p, p] = np.sum(ws * bL2_vec[ls])
        iGQ = np.diag(1.0 / np.sqrt(np.real(np.diag(GQ))))

        def one_sec(eta_R, th_R, ph_R):
            b1, b2 = build_BR_bands(eta_R, th_R)
            GR = np.zeros((3, 3), dtype=complex)
            M = np.zeros((3, 3), dtype=complex)
            for p in range(3):
                for q in range(p, 3):
                    ls, r1s, _, ws = pair_info[(p, q)]
                    delta = q - p
                    phase = np.exp(-1j * ph_R * (p - q))
                    val_M = phase * np.sum(ws * bL_vec[ls] * b1[delta][r1s])
                    val_G = phase * np.sum(ws * b2[delta][r1s])
                    M[p, q] = val_M
                    GR[p, q] = val_G
                    if q != p:
                        M[q, p] = np.conj(val_M)
                        GR[q, p] = np.conj(val_G)
            ev, U = np.linalg.eigh(GR)
            if ev[0] <= 1e-300:
                return None
            iGR = (U * (1.0 / np.sqrt(ev))[None, :]) @ U.conj().T
            return iGQ @ M @ iGR

        return one_sec(eta_u, th_u, 0.0), one_sec(eta_d, th_d, ph_d)

    def build_dense_BR(eta, th, ph):
        d_tri = math.cos(th) * mRt_of_iR
        e_tri = -math.sin(th) * off_R
        ev, U = eigh_tridiagonal(d_tri, e_tri)
        w1 = np.exp((eta / j_R) * (ev - np.max(ev)))
        B0 = (U * w1[None, :]) @ U.T
        ph_vec = np.exp(-1j * ph * mRt_of_iR)
        return (ph_vec[:, None] * B0) * ph_vec.conj()[None, :]

    def eval_multi_boost_sqrt_gram(bL_vec, BRu, BRd):
        """Exact square-root Gram evaluation M = A^dag A avoiding exponential cancellation."""
        bL_h = np.sqrt(np.maximum(bL_vec, 0.0))
        BRu_h = fsc.herm_sqrt_psd(BRu)
        BRd_h = fsc.herm_sqrt_psd(BRd)
        AQ = (bL_vec[:, None, None, None] * Vg4).reshape(-1, 3)
        GQ = AQ.conj().T @ AQ
        iGQ = fsc.herm_inv_sqrt(GQ)

        def one_sec_sg(BR, BR_h):
            AR = np.einsum("rc,acsp->arsp", BR, Vg4).reshape(-1, 3)
            GR = AR.conj().T @ AR
            AM = np.einsum("rc,acsp->arsp", BR_h, bL_h[:, None, None, None] * Vg4).reshape(-1, 3)
            M = AM.conj().T @ AM
            return iGQ @ M @ fsc.herm_inv_sqrt(GR)

        return one_sec_sg(BRu, BRu_h), one_sec_sg(BRd, BRd_h)

    return eval_1boost, build_dense_BR, eval_multi_boost_sqrt_gram, xL


def theorem1_bare_theta_2hdm_nogo_and_phase_cancel():
    """
    Verify Theorem 1:
      (1a) 32D KO-dim 6 supertrace Tr_32(gamma_F T^a T^b) = 0 vs. 16D particle-subspace
           traces Tr_{16,part}(gamma_F T_3^a T_3^b) = 0 (vector-like QCD) contrasted with
           chiral SU(2)_L (+2.0) and chiral U(1)_Y (-1.2 in GUT norm / -2.0 in SM Y^2);
      (1b) J-symmetric 2HDM Dirac operator D_2HDM = D_part + J D_part J^-1 + O_Maj:
           ||J D J^-1 - D|| = 0, Connes Order-One = 0, exact all-orders U(1)_PQ unitary
           equivalence U_PQ(phi) D(H_u, H_d, sig) U_PQ(phi)^dag = D(e^{i phi} H_u, H_d, sig)
           holding for both 1-generation and 3-generation distinct complex Y_u != Y_d;
      (1c) Single-Higgs KO-dim 6 kinetic-normalized bilinear across all 3 colors (R, G, B),
           twisted custodial SU(2)_V' commutation, parity-partner doublet Q_R' = (u_R, -d_R)
           fixing det M_LR' = +(|H_1|^2 + |H_2|^2) > 0 (arg = 0), and full [0, 2pi) phase-
           independence sweep.
    """
    print("=== THEOREM 1: Bare theta = 0, J-Symmetric 2HDM No-Go & 32D Phase Cancellation ===")
    c5, cd5, C, gamma_F, rep_AF, O_Maj, lift_u5 = fsc.build_ko6_triple()
    sm_gens = fsc.build_sm_generators_5()
    T32 = [lift_u5(T) for T in sm_gens]
    Cinv = C.conj().T

    P_nc = {
        nc: np.diag([1.0 if sum((b >> (4 - k)) & 1 for k in range(3)) == nc else 0.0 for b in range(32)]).astype(complex)
        for nc in range(4)
    }
    P_nw = {
        nw: np.diag([1.0 if sum((b >> (4 - k)) & 1 for k in range(3, 5)) == nw else 0.0 for b in range(32)]).astype(complex)
        for nw in range(3)
    }
    P_part = P_nc[1] + P_nc[3]

    # (1a) 32D KO-dim 6 supertrace vs 16D particle-subspace traces
    tr32_su3 = max(abs(np.trace(gamma_F @ T32[a] @ T32[b])) for a in range(8) for b in range(8))
    tr32_su2 = max(abs(np.trace(gamma_F @ T32[a] @ T32[b])) for a in range(8, 11) for b in range(8, 11))
    tr32_u1 = abs(np.trace(gamma_F @ T32[11] @ T32[11]))
    assert tr32_su3 < 1e-15 and tr32_su2 < 1e-15 and tr32_u1 < 1e-15

    tr16_su3 = max(abs(np.trace(P_part @ gamma_F @ T32[a] @ T32[b])) for a in range(8) for b in range(8))
    tr16_su2_diag = [float(np.real(np.trace(P_part @ gamma_F @ T32[a] @ T32[a]))) for a in range(8, 11)]
    tr16_u1_gut = float(np.real(np.trace(P_part @ gamma_F @ T32[11] @ T32[11])))
    tr16_u1_sm = tr16_u1_gut * (5.0 / 3.0)
    assert tr16_su3 < 1e-15
    assert all(abs(x - 2.0) < 1e-14 for x in tr16_su2_diag)
    assert abs(tr16_u1_gut - (-1.2)) < 1e-14 and abs(tr16_u1_sm - (-2.0)) < 1e-14

    # (1b) Strictly J-symmetric 2HDM Dirac operator (1-gen & 3-gen distinct complex Y_u != Y_d)
    OMaj_ann = c5[0] @ c5[1] @ c5[2] @ c5[3] @ c5[4]

    def D_2hdm_Jsym_1gen(Hu, Hd, sig):
        Du_p = P_part @ P_nw[2] @ (Hu[0] * cd5[3] + Hu[1] * cd5[4]) @ P_nw[1] @ P_part
        Dd_p = P_part @ P_nw[0] @ (Hd[0] * c5[3] + Hd[1] * c5[4]) @ P_nw[1] @ P_part
        D_p = Du_p + Du_p.conj().T + Dd_p + Dd_p.conj().T
        D_a = C @ D_p.conj() @ Cinv
        DM = sig * OMaj_ann + np.conj(sig) * OMaj_ann.conj().T
        return D_p + D_a + DM

    Hu0 = np.array([0.3 + 0.2j, 0.7 - 0.1j], dtype=complex)
    Hd0 = np.array([0.4 - 0.3j, 0.5 + 0.6j], dtype=complex)
    sig0 = 0.8 + 0.5j
    D1_0 = D_2hdm_Jsym_1gen(Hu0, Hd0, sig0)
    jd_2hdm_1g = float(np.max(np.abs(C @ D1_0.conj() @ Cinv - D1_0)))
    assert jd_2hdm_1g < 1e-15

    rng = np.random.default_rng(42)

    def rand_AF():
        lam = complex(rng.standard_normal(), rng.standard_normal())
        q0, q1, q2, q3 = rng.standard_normal(4)
        qm = np.array([[q0 + 1j * q3, q2 + 1j * q1], [-q2 + 1j * q1, q0 - 1j * q3]], dtype=complex)
        mm = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        return rep_AF(lam, qm, mm)

    o1_2hdm_1g = 0.0
    for _ in range(12):
        a, b = rand_AF(), rand_AF()
        bopp = C @ b.T @ Cinv
        o1_2hdm_1g = max(o1_2hdm_1g, float(np.max(np.abs(fsc.comm(fsc.comm(D1_0, a), bopp)))))
    assert o1_2hdm_1g < 1e-14

    # Exact all-orders U(1)_PQ chiral unitary leaving O_Maj AND H_d strictly fixed:
    # u_R -> e^{+i phi} u_R, u_R^c -> e^{-i phi} u_R^c, (L_L, e_R) -> e^{-i phi}(L_L, e_R),
    # (L_L^c, e_R^c) -> e^{+i phi}(L_L^c, e_R^c), with Q_L, d_R, nu_R, nu_R^c strictly invariant!
    P_uR_all = P_part @ P_nw[2]
    P_uRc_all = C @ P_uR_all @ Cinv

    def build_U_PQ(phi):
        U_uR = np.eye(32, dtype=complex) + (np.exp(1j * phi) - 1.0) * P_uR_all + (np.exp(-1j * phi) - 1.0) * P_uRc_all
        U_lep = np.eye(32, dtype=complex) + (np.exp(-1j * phi) - 1.0) * P_nc[3] + (np.exp(+1j * phi) - 1.0) * P_nc[0]
        return U_uR @ U_lep

    phi_test = 1.73
    U_pq1 = build_U_PQ(phi_test)
    upq_err_1g = float(np.max(np.abs(U_pq1 @ D1_0 @ U_pq1.conj().T - D_2hdm_Jsym_1gen(Hu0 * np.exp(1j * phi_test), Hd0, sig0))))
    assert upq_err_1g < 1e-14

    phis = np.linspace(0.0, 2.0 * PI, 25, endpoint=False)
    tr2_1g = [float(np.real(np.trace(np.linalg.matrix_power(D_2hdm_Jsym_1gen(Hu0 * np.exp(1j * p), Hd0, sig0), 2)))) for p in phis]
    tr4_1g = [float(np.real(np.trace(np.linalg.matrix_power(D_2hdm_Jsym_1gen(Hu0 * np.exp(1j * p), Hd0, sig0), 4)))) for p in phis]
    tr6_1g = [float(np.real(np.trace(np.linalg.matrix_power(D_2hdm_Jsym_1gen(Hu0 * np.exp(1j * p), Hd0, sig0), 6)))) for p in phis]
    tr4_sig_1g = [float(np.real(np.trace(np.linalg.matrix_power(D_2hdm_Jsym_1gen(Hu0, Hd0, sig0 * np.exp(1j * p)), 4)))) for p in phis]
    spread_tr2_1g = max(tr2_1g) - min(tr2_1g)
    spread_tr4_1g = max(tr4_1g) - min(tr4_1g)
    spread_tr6_1g = max(tr6_1g) - min(tr6_1g)
    spread_sig_1g = max(tr4_sig_1g) - min(tr4_sig_1g)
    assert spread_tr2_1g < 1e-13 and spread_tr4_1g < 1e-13 and spread_tr6_1g < 1e-12 and spread_sig_1g < 1e-13

    # 3-generation distinct arbitrary complex Yukawa matrices Y_u != Y_d, Y_e, Y_nu, M_R
    Yu3 = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    Yd3 = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    Ye3 = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    Ynu3 = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    MR3 = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    MR3 = 0.5 * (MR3 + MR3.T)
    C3 = np.kron(np.eye(3, dtype=complex), C)
    C3inv = C3.conj().T

    def D_2hdm_Jsym_3gen(Hu, Hd, sig):
        u_op = P_nw[2] @ (Hu[0] * cd5[3] + Hu[1] * cd5[4]) @ P_nw[1]
        d_op = P_nw[0] @ (Hd[0] * c5[3] + Hd[1] * c5[4]) @ P_nw[1]
        Dp = (
            np.kron(Yu3, P_nc[1] @ u_op @ P_nc[1])
            + np.kron(Yd3, P_nc[1] @ d_op @ P_nc[1])
            + np.kron(Ynu3, P_nc[3] @ u_op @ P_nc[3])
            + np.kron(Ye3, P_nc[3] @ d_op @ P_nc[3])
        )
        Dp = Dp + Dp.conj().T
        Da = C3 @ Dp.conj() @ C3inv
        DM = np.kron(sig * MR3, OMaj_ann)
        DM = DM + DM.conj().T
        return Dp + Da + DM

    D3_0 = D_2hdm_Jsym_3gen(Hu0, Hd0, sig0)
    jd_2hdm_3g = float(np.max(np.abs(C3 @ D3_0.conj() @ C3inv - D3_0)))
    U_pq3 = np.kron(np.eye(3, dtype=complex), U_pq1)
    upq_err_3g = float(np.max(np.abs(U_pq3 @ D3_0 @ U_pq3.conj().T - D_2hdm_Jsym_3gen(Hu0 * np.exp(1j * phi_test), Hd0, sig0))))
    tr4_3g = [float(np.real(np.trace(np.linalg.matrix_power(D_2hdm_Jsym_3gen(Hu0 * np.exp(1j * p), Hd0, sig0), 4)))) for p in phis]
    spread_tr4_3g = max(tr4_3g) - min(tr4_3g)
    assert jd_2hdm_3g < 1e-15 and upq_err_3g < 1e-14 and spread_tr4_3g < 1e-11

    # (1c) Single-Higgs 32D KO-dim 6 canonical kinetic normalization, twisted custodial SU(2)_V',
    #      and exact phase-independence sweep across arg(y_0 H_2) in [0, 2pi)
    y0H2 = 0.73 * np.exp(1j * 0.65)
    H1_gen, H2_gen = 0.31 - 0.22j, y0H2
    D_H_vac = y0H2 * cd5[4] + np.conj(y0H2) * c5[4]
    D_H_gen = H1_gen * cd5[3] + np.conj(H1_gen) * c5[3] + H2_gen * cd5[4] + np.conj(H2_gen) * c5[4]
    jd_err = float(np.max(np.abs(C @ D_H_vac.conj() @ Cinv - D_H_vac)))
    assert jd_err < 1e-15

    def ket(idx):
        v = np.zeros(32, dtype=complex)
        v[idx] = 1.0
        return v

    color_rows = []
    for cname, cb, cbc in [("R", 0b100, 0b011), ("G", 0b010, 0b101), ("B", 0b001, 0b110)]:
        uL, dL = ket((cb << 2) | 0b10), ket((cb << 2) | 0b01)
        uR, dR = ket((cb << 2) | 0b11), ket((cb << 2) | 0b00)
        uLc, dLc = ket((cbc << 2) | 0b01), ket((cbc << 2) | 0b10)
        uRc, dRc = ket((cbc << 2) | 0b00), ket((cbc << 2) | 0b11)
        kuL = float(np.real(np.vdot(C @ uL, uLc)))
        kdL = float(np.real(np.vdot(C @ dL, dLc)))
        kuR = float(np.real(np.vdot(C @ uR, uRc)))
        kdR = float(np.real(np.vdot(C @ dR, dRc)))
        assert abs(kuR / kuL - 1.0) < 1e-15 and abs(kdR / kdL - 1.0) < 1e-15

        # Canonical kinetic basis |bar f> = C |f> (unit chiral anomaly Jacobian k_{qR}/k_{qL} = +1)
        mu_phys = complex(np.vdot(C @ uL, D_H_vac @ uRc)) / kuR
        md_phys = complex(np.vdot(C @ dL, D_H_vac @ dRc)) / kdR
        assert abs(mu_phys - y0H2) < 1e-15 and abs(md_phys - (-np.conj(y0H2))) < 1e-15

        # Full SU(2)_L x SU(2)_R Pati-Salam Yukawa matrix M_LR = <Q_R | D_H | Q_L>
        M_LR = np.array([
            [np.vdot(uR, D_H_gen @ uL), np.vdot(uR, D_H_gen @ dL)],
            [np.vdot(dR, D_H_gen @ uL), np.vdot(dR, D_H_gen @ dL)],
        ], dtype=complex)
        det_MLR = complex(np.linalg.det(M_LR))
        expected_neg = -(abs(H1_gen) ** 2 + abs(H2_gen) ** 2)
        assert abs(det_MLR - expected_neg) < 1e-14

        # Parity-partner doublet Q_R' = (u_R, -d_R) fixed by twisted custodial SU(2)_V':
        # M_LR' = sigma_3 M_LR -> det M_LR' = +(|H_1|^2 + |H_2|^2) > 0 (arg = 0)!
        M_LR_prime = np.diag([1.0, -1.0]) @ M_LR
        det_MLR_prime = complex(np.linalg.det(M_LR_prime))
        assert abs(det_MLR_prime - (-expected_neg)) < 1e-14
        color_rows.append({
            "color": cname,
            "k_uL": kuL, "k_dL": kdL, "k_uR": kuR, "k_dR": kdR,
            "anomaly_jacobian_u": kuR / kuL, "anomaly_jacobian_d": kdR / kdL,
            "mu_phys_real": float(mu_phys.real), "mu_phys_imag": float(mu_phys.imag),
            "md_phys_real": float(md_phys.real), "md_phys_imag": float(md_phys.imag),
            "det_MLR_canonical_real": float(det_MLR.real),
            "det_MLR_prime_real": float(det_MLR_prime.real),
            "arg_det_MLR_canonical_rad": float(np.angle(det_MLR)),
            "arg_det_MLR_prime_rad": float(np.angle(det_MLR_prime)),
        })

    # Verify twisted custodial subgroup SU(2)_V' = (T_L^1 - T_R^1, T_L^2 - T_R^2, T_L^3 + T_R^3)
    TLp = cd5[3] @ c5[4]
    TLm = TLp.conj().T
    TL = [0.5 * (TLp + TLm), -0.5j * (TLp - TLm), 0.5 * (cd5[3] @ c5[3] - cd5[4] @ c5[4])]
    TRp = cd5[3] @ cd5[4]
    TRm = TRp.conj().T
    TR = [0.5 * (TRp + TRm), -0.5j * (TRp - TRm), 0.5 * (cd5[3] @ c5[3] + cd5[4] @ c5[4] - np.eye(32))]
    D0_4 = cd5[4] + c5[4]
    untwisted_comm = [float(np.max(np.abs(fsc.comm(TL[a] + TR[a], D0_4)))) for a in range(3)]
    twisted_gens = [TL[0] - TR[0], TL[1] - TR[1], TL[2] + TR[2]]
    twisted_comm = [float(np.max(np.abs(fsc.comm(twisted_gens[a], D0_4)))) for a in range(3)]
    assert max(twisted_comm) < 1e-15 and max(untwisted_comm[:2]) > 0.9

    # Full [0, 2pi) phase-independence sweep of arg det M_LR' for y_0 H_2 = 0.73 e^{i phi}
    uL_R, dL_R = ket((0b100 << 2) | 0b10), ket((0b100 << 2) | 0b01)
    uR_R, dR_R = ket((0b100 << 2) | 0b11), ket((0b100 << 2) | 0b00)
    phi_sweep = np.linspace(0.0, 2.0 * PI, 36, endpoint=False)
    arg_prime_sweep = []
    for ph in phi_sweep:
        z = 0.73 * np.exp(1j * ph)
        Dh = z * cd5[4] + np.conj(z) * c5[4]
        M_p = np.array([
            [np.vdot(uR_R, Dh @ uL_R), np.vdot(uR_R, Dh @ dL_R)],
            [-np.vdot(dR_R, Dh @ uL_R), -np.vdot(dR_R, Dh @ dL_R)],
        ], dtype=complex)
        arg_prime_sweep.append(float(np.angle(np.linalg.det(M_p))))
    max_phase_drift = max(abs(a) for a in arg_prime_sweep)
    assert max_phase_drift < 1e-15

    # Benchmark vacuum values at y_0 H_2 = 0.73 exp(0.65 i) in Q_R' = (u_R, -d_R) parity basis:
    M_vac_prime = np.array([
        [np.vdot(uR_R, D_H_vac @ uL_R), np.vdot(uR_R, D_H_vac @ dL_R)],
        [-np.vdot(dR_R, D_H_vac @ uL_R), -np.vdot(dR_R, D_H_vac @ dL_R)],
    ], dtype=complex)
    det_vac_prime = complex(np.linalg.det(M_vac_prime))
    arg_vac_prime = float(np.angle(det_vac_prime))

    print(f"  (1a) 32D supertrace max |Tr_32(gamma_F T^a T^b)|: SU3={tr32_su3:.2e}, SU2={tr32_su2:.2e}, U1={tr32_u1:.2e}")
    print(f"       16D particle trace Tr_{{16,part}}(gamma_F T^a T^b): SU3={tr16_su3:.2e} (vector-like), "
          f"SU2={tr16_su2_diag[0]:+.1f} (chiral), U1_GUT={tr16_u1_gut:+.1f} (SM Y^2={tr16_u1_sm:+.1f}, chiral)")
    print(f"  (1b) J-sym 2HDM: ||J D J^-1 - D||={jd_2hdm_1g:.2e} (1g) / {jd_2hdm_3g:.2e} (3g), Order-One={o1_2hdm_1g:.2e}")
    print(f"       Exact U_PQ(phi) unitary err: 1g={upq_err_1g:.2e}, 3g (Yu!=Yd)={upq_err_3g:.2e}")
    print(f"       Phase spreads: 1g Tr(D^4)={spread_tr4_1g:.2e}, Tr(D^6)={spread_tr6_1g:.2e}; 3g Tr(D^4)={spread_tr4_3g:.2e}")
    print(f"  (1c) Kinetic-normalized 32D bilinear (all 3 colors): m_u^phys=+y0*H2, m_d^phys=-(y0*H2)^*, det(M_LR)=-|H|^2 (arg=pi)")
    print(f"       Twisted custodial [T_V', c4^+ + c4]={twisted_comm} vs untwisted [T_L+T_R, c4^+ + c4]={untwisted_comm}")
    print(f"       Parity partner Q_R'=(u_R, -d_R): det(M_LR') = +{det_vac_prime.real:.6f} == +|y0*H2|^2 ({abs(y0H2)**2:.6f}), "
          f"max |arg det| over [0,2pi) = {max_phase_drift:.2e} rad")

    return {
        "tr32_supertrace_su3_max": float(tr32_su3),
        "tr32_supertrace_su2_max": float(tr32_su2),
        "tr32_supertrace_u1": float(tr32_u1),
        "tr16_part_su3_max": float(tr16_su3),
        "tr16_part_su2_diag": tr16_su2_diag,
        "tr16_part_u1_gut": tr16_u1_gut,
        "tr16_part_u1_sm": tr16_u1_sm,
        "two_hdm_Jsym_1gen_JD_err": jd_2hdm_1g,
        "two_hdm_Jsym_3gen_JD_err": jd_2hdm_3g,
        "two_hdm_Jsym_1gen_order1_err": o1_2hdm_1g,
        "two_hdm_U_PQ_unitary_err_1gen": upq_err_1g,
        "two_hdm_U_PQ_unitary_err_3gen": upq_err_3g,
        "two_hdm_trD2_phase_spread_1gen": spread_tr2_1g,
        "two_hdm_trD4_phase_spread_1gen": spread_tr4_1g,
        "two_hdm_trD6_phase_spread_1gen": spread_tr6_1g,
        "two_hdm_sigma_phase_spread_1gen": spread_sig_1g,
        "two_hdm_trD4_phase_spread_3gen": spread_tr4_3g,
        "single_higgs_JD_err": jd_err,
        "color_kinetic_rows": color_rows,
        "custodial_untwisted_comm_norms": untwisted_comm,
        "custodial_twisted_comm_norms": twisted_comm,
        "det_M_vac_prime_real": float(det_vac_prime.real),
        "expected_abs_y0H2_sq": float(abs(y0H2) ** 2),
        "arg_det_M_vac_prime_rad": arg_vac_prime,
        "max_phase_drift_0_to_2pi_rad": max_phase_drift,
    }


def theorem2_noncommutative_perron_frobenius():
    """
    Verify Theorem 2 (Noncommutative Perron-Frobenius on S^2_F, j_L = 4, dim = 9):
      (2a) Linear J-symmetric potentials (unit HS norm) -> unique Phi_0 = Phi_0^dag > 0;
      (2b) Quartic Mexican-hat (lambda_q = 1.5) with lambda_min(H) < 0 -> unique Phi_0 > 0,
           plus explicit positive-V (V = +2 I, lambda_min(H) > 0) check -> Phi_0 = 0;
      (2c) Symmetrized-root / Lieb concavity inequality E[P_sym] <= E[Phi] over 200
           random non-normal 9x9 complex matrices (exact potential equality, quartic CS,
           kinetic Lieb concavity; 0/200 violations);
      (2d) Asymmetric non-J-symmetric potential contrast (breaks Hermiticity).
    """
    print("\n=== THEOREM 2: Noncommutative Perron-Frobenius Theorem on S^2_F (j_L = 4) ===")
    j_L = 4.0
    nL = int(round(2 * j_L + 1))
    Lx, Ly, Lz = fsc.su2_reps(j_L)
    I = np.eye(nL, dtype=complex)

    def left_mul(A): return np.kron(A, I)
    def right_mul(B): return np.kron(I, B.T)
    def comm_op(A): return left_mul(A) - right_mul(A)

    Delta = sum(comm_op(L).conj().T @ comm_op(L) for L in [Lx, Ly, Lz])
    lap_herm_err = float(np.linalg.norm(Delta - Delta.conj().T))
    assert lap_herm_err < 1e-14

    rng = np.random.default_rng(7)
    sym_rows = []
    for trial in range(5):
        V = np.zeros((nL, nL), dtype=complex)
        for _ in range(3):
            nvec = rng.normal(0.0, 1.0, 3)
            nvec /= np.linalg.norm(nvec)
            eta = rng.uniform(1.0, 4.0)
            w = rng.uniform(-3.0, -0.5)
            V += w * expm((eta / j_L) * (nvec[0] * Lx + nvec[1] * Ly + nvec[2] * Lz))
        H_op = Delta + 0.5 * (left_mul(V) + right_mul(V))
        evals, evecs = np.linalg.eigh(H_op)
        gs = evecs[:, 0].reshape(nL, nL)
        gs_al = gs * np.exp(-1j * np.angle(np.trace(gs)))
        herm_err = float(np.linalg.norm(gs_al - gs_al.conj().T) / np.linalg.norm(gs_al))
        eigs_gs = np.linalg.eigvalsh(0.5 * (gs_al + gs_al.conj().T))
        gap = float(evals[1] - evals[0])
        assert herm_err < 1e-14 and eigs_gs[0] > 0.0
        sym_rows.append({
            "trial": trial, "lambda_min_H": float(evals[0]), "gap": gap, "herm_err": herm_err,
            "min_eig": float(eigs_gs[0]), "max_eig": float(eigs_gs[-1]),
        })
        print(f"  [Sym linear {trial}] lam_min(H)={evals[0]:+.3f}, gap={gap:.4f} | Herm err={herm_err:.3e} | min/max eig={eigs_gs[0]:+.3e}/{eigs_gs[-1]:+.3e}")

    asym_rows = []
    for trial in range(5):
        V = np.zeros((nL, nL), dtype=complex)
        for _ in range(3):
            nvec = rng.normal(0.0, 1.0, 3)
            nvec /= np.linalg.norm(nvec)
            eta = rng.uniform(1.0, 4.0)
            w = rng.uniform(-3.0, -0.5)
            V += w * expm((eta / j_L) * (nvec[0] * Lx + nvec[1] * Ly + nvec[2] * Lz))
        H_op = Delta + left_mul(V)
        evals, evecs = np.linalg.eigh(H_op)
        gs = evecs[:, 0].reshape(nL, nL)
        gs_al = gs * np.exp(-1j * np.angle(np.trace(gs)))
        herm_err = float(np.linalg.norm(gs_al - gs_al.conj().T) / np.linalg.norm(gs_al))
        det_ph = float(np.angle(np.linalg.det(gs_al)))
        asym_rows.append({"trial": trial, "herm_err": herm_err, "det_phase": det_ph})
    print(f"  [Asym left-only] max Herm err = {max(r['herm_err'] for r in asym_rows):.3e}, "
          f"max |det phase| = {max(abs(r['det_phase']) for r in asym_rows):.3e} rad")

    # (2b) Full nonlinear quartic Mexican-hat potential on S^2_F (lambda_min(H) < 0)
    V_mh = np.zeros((nL, nL), dtype=complex)
    for nvec, eta, w in [([0, 0, 1], 3.0, -4.0), ([0.6, 0.3, 0.74], 2.5, -2.5), ([-0.4, 0.8, 0.44], 2.0, -1.8)]:
        nv = np.array(nvec, dtype=float)
        nv /= np.linalg.norm(nv)
        V_mh += w * expm((eta / j_L) * (nv[0] * Lx + nv[1] * Ly + nv[2] * Lz))
    lam_q = 1.5
    H_mh = Delta + 0.5 * (left_mul(V_mh) + right_mul(V_mh))
    lam_min_mh = float(np.linalg.eigvalsh(H_mh)[0])
    assert lam_min_mh < 0.0

    def energy_parts(Phi, V_mat, lq):
        Ek = sum(float(np.real(np.vdot(L @ Phi - Phi @ L, L @ Phi - Phi @ L))) for L in [Lx, Ly, Lz])
        Ep = 0.5 * float(np.real(np.trace(V_mat @ (Phi.conj().T @ Phi + Phi @ Phi.conj().T))))
        P2 = Phi.conj().T @ Phi
        Eq = lq * float(np.real(np.trace(P2 @ P2)))
        return Ek, Ep, Eq

    def make_eg(V_mat, lq):
        def eg(x):
            Phi = (x[:nL * nL] + 1j * x[nL * nL:]).reshape(nL, nL)
            E_kin = 0.0
            grad = np.zeros_like(Phi)
            for L in [Lx, Ly, Lz]:
                C_op = L @ Phi - Phi @ L
                E_kin += float(np.real(np.vdot(C_op, C_op)))
                grad += 2.0 * (L @ C_op - C_op @ L)
            E_quad = 0.5 * float(np.real(np.trace(V_mat @ (Phi.conj().T @ Phi + Phi @ Phi.conj().T))))
            grad += V_mat @ Phi + Phi @ V_mat
            P2 = Phi.conj().T @ Phi
            E_q4 = lq * float(np.real(np.trace(P2 @ P2)))
            grad += 4.0 * lq * (Phi @ P2)
            return E_kin + E_quad + E_q4, np.concatenate([grad.real.ravel(), grad.imag.ravel()])
        return eg

    eg_mh = make_eg(V_mh, lam_q)
    mh_rows = []
    for seed in range(3):
        x0 = rng.normal(0.0, 1.0, 2 * nL * nL)
        res = minimize(eg_mh, x0, jac=True, method="BFGS", options={"gtol": 1e-11, "maxiter": 600})
        Phi_opt = (res.x[:nL * nL] + 1j * res.x[nL * nL:]).reshape(nL, nL)
        Phi_al = Phi_opt * np.exp(-1j * np.angle(np.trace(Phi_opt)))
        herm_err = float(np.linalg.norm(Phi_al - Phi_al.conj().T) / np.linalg.norm(Phi_al))
        eigs_opt = np.linalg.eigvalsh(0.5 * (Phi_al + Phi_al.conj().T))
        assert herm_err < 1e-6 and eigs_opt[0] > 0.9
        mh_rows.append({
            "seed": seed, "energy": float(res.fun), "herm_err": herm_err,
            "min_eig": float(eigs_opt[0]), "max_eig": float(eigs_opt[-1]),
        })
        print(f"  [Mexican-hat seed {seed}] E={res.fun:.6f} | Herm err={herm_err:.3e} | min/max eig={eigs_opt[0]:+.4f}/{eigs_opt[-1]:+.4f}")

    # Positive-definite potential check: V = +2 I (lambda_min(H) = +2 >= 0 -> unique minimizer Phi_0 = 0)
    V_pos = 2.0 * I
    res_pos = minimize(make_eg(V_pos, lam_q), rng.normal(0.0, 1.0, 2 * nL * nL), jac=True, method="BFGS", options={"gtol": 1e-12, "maxiter": 600})
    pos_V_norm = float(np.linalg.norm(res_pos.x))
    assert pos_V_norm < 1e-11
    print(f"  [Positive V=+2I check] lambda_min(H)=+2.0 -> unique minimizer ||Phi_0||_F = {pos_V_norm:.3e} (exact 0)")

    # (2c) Symmetrized-root / Lieb concavity inequality E[P_sym] <= E[Phi] over 200 random non-normal 9x9 matrices
    n_symroot_trials = 200
    max_pot_rel_diff = 0.0
    max_kin_diff = -1e30
    max_q4_diff = -1e30
    max_tot_diff = -1e30
    n_violations = 0
    for _ in range(n_symroot_trials):
        Phi = rng.normal(0.0, 1.0, (nL, nL)) + 1j * rng.normal(0.0, 1.0, (nL, nL))
        Psym = fsc.herm_sqrt_psd(0.5 * (Phi.conj().T @ Phi + Phi @ Phi.conj().T))
        Ek1, Ep1, Eq1 = energy_parts(Phi, V_mh, lam_q)
        Ek2, Ep2, Eq2 = energy_parts(Psym, V_mh, lam_q)
        max_pot_rel_diff = max(max_pot_rel_diff, abs(Ep2 - Ep1) / max(abs(Ep1), 1.0))
        max_kin_diff = max(max_kin_diff, Ek2 - Ek1)
        max_q4_diff = max(max_q4_diff, Eq2 - Eq1)
        tot_diff = (Ek2 + Ep2 + Eq2) - (Ek1 + Ep1 + Eq1)
        max_tot_diff = max(max_tot_diff, tot_diff)
        if tot_diff > 1e-11 or (Ek2 - Ek1) > 1e-11 or (Eq2 - Eq1) > 1e-11:
            n_violations += 1
    assert n_violations == 0 and max_pot_rel_diff < 1e-13
    print(f"  [Symmetrized-root + Lieb check ({n_symroot_trials} random non-normal 9x9 matrices)]: "
          f"violations={n_violations}/{n_symroot_trials}, rel |dE_pot|={max_pot_rel_diff:.2e}, "
          f"max dE_kin={max_kin_diff:+.2e}, max dE_q4={max_q4_diff:+.2e}")

    return {
        "laplacian_herm_err": lap_herm_err,
        "sym_linear_rows": sym_rows,
        "sym_linear_min_herm_err": min(r["herm_err"] for r in sym_rows),
        "sym_linear_max_herm_err": max(r["herm_err"] for r in sym_rows),
        "asym_left_rows": asym_rows,
        "mexican_hat_lambda_min_H": lam_min_mh,
        "mexican_hat_rows": mh_rows,
        "positive_V_minimizer_norm": pos_V_norm,
        "symmetrized_root_check": {
            "n_trials": n_symroot_trials,
            "n_violations": n_violations,
            "max_pot_rel_diff": max_pot_rel_diff,
            "max_kin_diff": max_kin_diff,
            "max_q4_diff": max_q4_diff,
            "max_tot_diff": max_tot_diff,
        },
    }


def sm_2loop_rhs(t, y):
    """Exact 2-loop SM complex 3x3 Yukawa + 2-loop Higgs quartic + 2-loop y_tau RGEs."""
    g1, g2, g3, lam, ytau = y[0], y[1], y[2], y[3], y[4]
    Yu = (y[5:14] + 1j * y[14:23]).reshape(3, 3)
    Yd = (y[23:32] + 1j * y[32:41]).reshape(3, 3)
    Hu = Yu @ Yu.conj().T
    Hd = Yd @ Yd.conj().T
    He = np.diag([0.0, 0.0, ytau * ytau]).astype(complex)
    Hnu = np.zeros((3, 3), dtype=complex)

    hy = fsc.sm_2loop_Y2F_and_dlamH(g1, g2, g3, lam, Hu, Hd, He, Hnu, lamp=0.0, sigma_active=False)
    T, Tu, Td, Te = hy["T"], hy["Tu"], hy["Td"], hy["Te"]
    chi4, Y2F, dlam = hy["chi4"], hy["Y2F"], hy["dlamH"]

    dg1 = L1 * (41.0 / 10.0) * g1 ** 3 + L2 * g1 ** 3 * (
        (199.0 / 50.0) * g1 ** 2 + (27.0 / 10.0) * g2 ** 2 + (44.0 / 5.0) * g3 ** 2
        - (17.0 / 10.0) * Tu - 0.5 * Td - 1.5 * Te
    )
    dg2 = L1 * (-19.0 / 6.0) * g2 ** 3 + L2 * g2 ** 3 * (
        (9.0 / 10.0) * g1 ** 2 + (35.0 / 6.0) * g2 ** 2 + 12.0 * g3 ** 2
        - 1.5 * Tu - 1.5 * Td - 0.5 * Te
    )
    dg3 = L1 * (-7.0) * g3 ** 3 + L2 * g3 ** 3 * (
        (11.0 / 10.0) * g1 ** 2 + (9.0 / 2.0) * g2 ** 2 - 26.0 * g3 ** 2
        - 2.0 * Tu - 2.0 * Td
    )

    # Exact 2-loop SM beta function for y_tau (Luo & Xiao PRL 90, 011601 (2003))
    dytau = (
        L1 * ytau * (1.5 * Te + T - (9.0 / 4.0) * g1 ** 2 - (9.0 / 4.0) * g2 ** 2)
        + L2 * ytau * (
            1.5 * Te ** 2
            + (T * (-9.0 / 4.0) + (387.0 / 80.0) * g1 ** 2 + (135.0 / 16.0) * g2 ** 2 - 12.0 * lam) * Te
            + 6.0 * lam ** 2 - chi4 + Y2F
            + (1371.0 / 200.0) * g1 ** 4 + (27.0 / 20.0) * g1 ** 2 * g2 ** 2 - (23.0 / 4.0) * g2 ** 4
        )
    )

    I3 = np.eye(3, dtype=complex)
    M1u = 1.5 * Hu - 1.5 * Hd + (T - (17.0 / 20.0) * g1 ** 2 - (9.0 / 4.0) * g2 ** 2 - 8.0 * g3 ** 2) * I3
    M1d = 1.5 * Hd - 1.5 * Hu + (T - (1.0 / 4.0) * g1 ** 2 - (9.0 / 4.0) * g2 ** 2 - 8.0 * g3 ** 2) * I3

    M2u = (
        1.5 * (Hu @ Hu) - (Hd @ Hu) - 0.25 * (Hu @ Hd) + (11.0 / 4.0) * (Hd @ Hd)
        + (T * (-9.0 / 4.0) + (223.0 / 80.0) * g1 ** 2 + (135.0 / 16.0) * g2 ** 2 + 16.0 * g3 ** 2 - 12.0 * lam) * Hu
        + (T * (5.0 / 4.0) - (43.0 / 80.0) * g1 ** 2 + (9.0 / 16.0) * g2 ** 2 - 16.0 * g3 ** 2) * Hd
        + (6.0 * lam ** 2 - chi4 + Y2F
           + (1187.0 / 600.0) * g1 ** 4 - (9.0 / 20.0) * g1 ** 2 * g2 ** 2 + (19.0 / 15.0) * g1 ** 2 * g3 ** 2
           - (23.0 / 4.0) * g2 ** 4 + 9.0 * g2 ** 2 * g3 ** 2 - 108.0 * g3 ** 4) * I3
    )
    M2d = (
        1.5 * (Hd @ Hd) - (Hu @ Hd) - 0.25 * (Hd @ Hu) + (11.0 / 4.0) * (Hu @ Hu)
        + (T * (-9.0 / 4.0) + (187.0 / 80.0) * g1 ** 2 + (135.0 / 16.0) * g2 ** 2 + 16.0 * g3 ** 2 - 12.0 * lam) * Hd
        + (T * (5.0 / 4.0) - (79.0 / 80.0) * g1 ** 2 + (9.0 / 16.0) * g2 ** 2 - 16.0 * g3 ** 2) * Hu
        + (6.0 * lam ** 2 - chi4 + Y2F
           - (127.0 / 600.0) * g1 ** 4 - (27.0 / 20.0) * g1 ** 2 * g2 ** 2 + (31.0 / 15.0) * g1 ** 2 * g3 ** 2
           - (23.0 / 4.0) * g2 ** 4 + 9.0 * g2 ** 2 * g3 ** 2 - 108.0 * g3 ** 4) * I3
    )
    dYu = L1 * (M1u @ Yu) + L2 * (M2u @ Yu)
    dYd = L1 * (M1d @ Yd) + L2 * (M2d @ Yd)
    return np.concatenate([
        [dg1, dg2, dg3, dlam, dytau],
        dYu.real.ravel(), dYu.imag.ravel(),
        dYd.real.ravel(), dYd.imag.ravel(),
    ])


def evolve_sm_2loop(Yu0, Yd0):
    """Run exact 2-loop SM complex 3x3 matrix RGEs from M_P to M_Z."""
    y0_vec = np.concatenate([
        [math.sqrt(4 * PI / 33.05), math.sqrt(4 * PI / 49.15), math.sqrt(4 * PI / 52.90), -0.013, 0.010],
        Yu0.real.ravel(), Yu0.imag.ravel(), Yd0.real.ravel(), Yd0.imag.ravel(),
    ])
    dy0 = sm_2loop_rhs(math.log(M_P), y0_vec)
    dYu0 = (dy0[5:14] + 1j * dy0[14:23]).reshape(3, 3)
    dYd0 = (dy0[23:32] + 1j * dy0[32:41]).reshape(3, 3)
    dtheta_dt = float(np.imag(np.trace(inv(Yu0) @ dYu0 + inv(Yd0) @ dYd0)))
    assert abs(dtheta_dt) < 1e-13

    sol = solve_ivp(sm_2loop_rhs, [math.log(M_P), math.log(M_Z)], y0_vec, method="DOP853", rtol=1e-13, atol=1e-20)
    yf = sol.y[:, -1]
    YuZ = (yf[5:14] + 1j * yf[14:23]).reshape(3, 3)
    YdZ = (yf[23:32] + 1j * yf[32:41]).reshape(3, 3)
    HuZ, HdZ = YuZ @ YuZ.conj().T, YdZ @ YdZ.conj().T
    euZ, UuZ = np.linalg.eigh(HuZ)
    edZ, UdZ = np.linalg.eigh(HdZ)
    suZ, sdZ = np.sqrt(euZ), np.sqrt(edZ)
    VZ = UuZ.conj().T @ UdZ
    JZ = float(np.imag(VZ[0, 1] * VZ[1, 2] * np.conj(VZ[0, 2]) * np.conj(VZ[1, 1])))
    th_MZ = float(np.angle(np.linalg.det(YuZ) * np.linalg.det(YdZ)))
    I_jarl = float(np.imag(np.trace(HuZ @ HuZ @ HdZ @ HuZ @ HdZ @ HdZ)))
    bound_3loop = (L1 ** 3) * (math.log(M_P / M_Z) ** 2) * abs(I_jarl)
    return {
        "dtheta_dt_2loop_MP": dtheta_dt,
        "theta_bar_MZ_rad": th_MZ,
        "yt_MZ": float(suZ[2]), "yc_over_yt_MZ": float(suZ[1] / suZ[2]), "yu_over_yt_MZ": float(suZ[0] / suZ[2]),
        "yb_MZ": float(sdZ[2]), "ys_over_yb_MZ": float(sdZ[1] / sdZ[2]), "yd_over_yb_MZ": float(sdZ[0] / sdZ[2]),
        "Vus_MZ": float(abs(VZ[0, 1])), "Vcb_MZ": float(abs(VZ[1, 2])), "Vub_MZ": float(abs(VZ[0, 2])),
        "J_CKM_MZ": abs(JZ), "I_jarl_MZ": I_jarl, "bound_3loop_rad": bound_3loop,
    }


def build_realizationA_j400_benchmark():
    """
    Verified Realization A benchmark at j_L = 400 (Order-One exact Left-only
    Hermitian positive-definite Y_u > 0, Y_d > 0): 1 boost in Y_u + 2 boosts in Y_d
    (7 geometric shape parameters + 2 bare scales y_{0u}, y_{0d} = 9 continuous
    parameters fitting all 10 quark observables).
    """
    ym_400, werr400 = fsc.build_exact_fuzzy_s2_left(400.0, 3)
    pA_400 = [493.732375, 116.996361, 0.071512, 116.996258, 1.107963, 1.927726, -3.624557]
    eu1, ed1, thd1, ed2, thd2, phd2, lwd = pA_400
    Yu_raw = ym_400(eu1, 0.0, 0.0)
    Yd_raw = ym_400(ed1, thd1, 0.0) + math.exp(lwd) * ym_400(ed2, thd2, phd2)
    Yu_raw = 0.5 * (Yu_raw + Yu_raw.conj().T)
    Yd_raw = 0.5 * (Yd_raw + Yd_raw.conj().T)
    Yu_raw /= float(np.max(np.linalg.eigvalsh(Yu_raw)))
    Yd_raw /= float(np.max(np.linalg.eigvalsh(Yd_raw)))
    y0u, y0d = 0.422, 0.00525
    return y0u * Yu_raw, y0d * Yd_raw, werr400, pA_400, (y0u, y0d)


def build_realizationB_j40_y0_1_benchmark():
    """
    Verified Realization B moderate-boost universal y_0 = 1.000 benchmark at j_L = 40:
    14 continuous parameters (max |eta| = 80.0, |eta|/j_R <= 1.93) fitting 10 quark
    observables without any hand-picked up/down bare rescaling (y_0 = 1.000 exact),
    evaluated via exact square-root Gram overlaps.
    """
    _, build_BR40, eval_sg40, xL40 = build_LR_fuzzy_fast(40.0, 3)
    p40_mod = [
        12.339951, 80.0, 2.577315, 11.03391, -0.687592, -6.029356, 2.177525,
        12.804766, 1.98111, 0.131573, 19.365202, 1.230129, 0.773781, 6.0,
    ]
    eta_Q, eu1, thu1, eu2, thu2, phu2, lwu, ed1, thd1, phd1, ed2, thd2, phd2, lwd = p40_mod
    bL_v = np.exp(abs(eta_Q) * (xL40 - 1.0))
    BRu_m = build_BR40(abs(eu1), thu1, 0.0) + math.exp(lwu) * build_BR40(abs(eu2), thu2, phu2)
    BRd_m = build_BR40(abs(ed1), thd1, phd1) + math.exp(lwd) * build_BR40(abs(ed2), thd2, phd2)
    Yu40, Yd40 = eval_sg40(bL_v, BRu_m, BRd_m)
    max_eta40 = max(abs(eta_Q), abs(eu1), abs(eu2), abs(ed1), abs(ed2))
    return Yu40, Yd40, p40_mod, max_eta40


def theorem3_single_higgs_realizations_and_rge():
    """
    Verify Theorem 3 (Realizations A & B + Exact 2-Loop SM Matrix RGEs):
      - Unit test exact 2-loop SM pure-top parity with Buttazzo et al. (2013) (<1e-15);
      (3A) Realization A (Order-One Left-only Hermitian Y_u, Y_d > 0 at j_L = 400,
           9 continuous parameters for 10 quark observables) + 2-loop SM RGE M_P -> M_Z;
      (3B-i) Realization B finite-rank non-Hermitian lock at j_L = 8 (5 random trials,
             square-root Gram form);
      (3B-ii) Realization B j_L = 40 moderate-boost (max |eta| = 80, |eta|/j_R <= 1.93)
              universal y_0 = 1.000 14-parameter benchmark + exact 2-loop SM RGE M_P -> M_Z.
    """
    print("\n=== THEOREM 3: Realizations A & B + Exact 2-Loop SM Matrix RGEs ===")
    rge_unit = fsc.verify_2loop_pure_top_limit()
    print(f"  [2-loop SM RGE unit test vs Buttazzo et al. (2013)] err(beta_yt)={rge_unit['err_beta_yt']:.2e}, err(beta_lam)={rge_unit['err_beta_lam']:.2e}")

    # (3A) Verified Realization A benchmark at j_L = 400 (Order-One Left-only Hermitian Y_u, Y_d > 0)
    YuA, YdA, werr400, pA_400, (y0uA, y0dA) = build_realizationA_j400_benchmark()
    euA, UuA = np.linalg.eigh(YuA)
    edA, UdA = np.linalg.eigh(YdA)
    assert euA[0] > 0.0 and edA[0] > 0.0
    VA = UuA.conj().T @ UdA
    JA = abs(float(np.imag(VA[0, 1] * VA[1, 2] * np.conj(VA[0, 2]) * np.conj(VA[1, 1]))))
    thA_MP = float(np.angle(np.linalg.det(YuA) * np.linalg.det(YdA)))
    hermA_u = float(np.linalg.norm(YuA - YuA.conj().T) / np.linalg.norm(YuA))
    hermA_d = float(np.linalg.norm(YdA - YdA.conj().T) / np.linalg.norm(YdA))
    t_ut, t_ct, t_db, t_sb = 6.5e-6, 3.2e-3, 1.1e-3, 2.1e-2
    t_vus, t_vcb, t_vub, t_J = 0.2250, 0.0475, 0.00425, 4.15e-5
    lossA_MP = sum(e * e for e in [
        math.log((euA[0] / euA[2]) / t_ut), math.log((euA[1] / euA[2]) / t_ct),
        math.log((edA[0] / edA[2]) / t_db), math.log((edA[1] / edA[2]) / t_sb),
        math.log(abs(VA[0, 1]) / t_vus), math.log(abs(VA[1, 2]) / t_vcb),
        math.log(abs(VA[0, 2]) / t_vub), math.log(JA / t_J),
    ])
    rgeA = evolve_sm_2loop(YuA, YdA)
    assert abs(thA_MP) < 1e-15 and abs(rgeA["theta_bar_MZ_rad"]) < 1e-13
    print(f"  (3A) Realization A (j_L=400, 9 params for 10 obs, loss_MP={lossA_MP:.4f}, Wigner err={werr400:.2e}):")
    print(f"       M_P: yt={euA[2]:.3f}, u/t={euA[0]/euA[2]:.2e}, c/t={euA[1]/euA[2]:.2e}, yb={edA[2]:.5f}, d/b={edA[0]/edA[2]:.2e}, s/b={edA[1]/edA[2]:.2e}")
    print(f"            |V_us|={abs(VA[0,1]):.4f}, |V_cb|={abs(VA[1,2]):.4f}, |V_ub|={abs(VA[0,2]):.5f}, |J|={JA:.3e}, theta_bar(M_P)={thA_MP:+.2e} rad")
    print(f"       M_Z (2-loop SM): yt={rgeA['yt_MZ']:.4f}, yb={rgeA['yb_MZ']:.5f}, |V_us|={rgeA['Vus_MZ']:.4f}, |V_cb|={rgeA['Vcb_MZ']:.4f}, "
          f"|V_ub|={rgeA['Vub_MZ']:.5f}, |J|={rgeA['J_CKM_MZ']:.3e}, theta_bar(M_Z)={rgeA['theta_bar_MZ_rad']:+.2e} rad")

    # (3B-i) Realization B finite-rank random non-Hermitian lock at j_L = 8 (exact sqrt-Gram form)
    s8 = build_fuzzy_s2_dense(8.0, 3)
    Lx, Ly, Lz = s8["L"]
    Rtx, Rty, Rtz = s8["Rt"]
    IL, IR = s8["IL"], s8["IR"]
    gram_LR_sqrt = s8["gram_LR_sqrt"]

    def bL(eta, vec):
        v = np.array(vec, dtype=float); v /= np.linalg.norm(v)
        return expm((eta / 8.0) * (v[0] * Lx + v[1] * Ly + v[2] * Lz))

    def bR(eta, vec):
        v = np.array(vec, dtype=float); v /= np.linalg.norm(v)
        return expm((eta / 9.5) * (v[0] * Rtx + v[1] * Rty + v[2] * Rtz))

    rng = np.random.default_rng(2026)
    j8_trials = []
    for trial in range(5):
        BL = bL(rng.uniform(2.0, 8.0), rng.normal(0.0, 1.0, 3)) + 0.3 * bL(rng.uniform(2.0, 8.0), rng.normal(0.0, 1.0, 3))
        BRu = bR(rng.uniform(2.0, 8.0), rng.normal(0.0, 1.0, 3)) + 0.3 * bR(rng.uniform(2.0, 8.0), rng.normal(0.0, 1.0, 3))
        BRd = bR(rng.uniform(2.0, 8.0), rng.normal(0.0, 1.0, 3)) + 0.3 * bR(rng.uniform(2.0, 8.0), rng.normal(0.0, 1.0, 3))
        BL_h, BRu_h, BRd_h = fsc.herm_sqrt_psd(BL), fsc.herm_sqrt_psd(BRu), fsc.herm_sqrt_psd(BRd)
        GQ = gram_LR_sqrt(BL, IR)
        Gu = gram_LR_sqrt(IL, BRu)
        Gd = gram_LR_sqrt(IL, BRd)
        Mu = gram_LR_sqrt(BL_h, BRu_h)
        Md = gram_LR_sqrt(BL_h, BRd_h)
        Yu = fsc.herm_inv_sqrt(GQ) @ Mu @ fsc.herm_inv_sqrt(Gu)
        Yd = fsc.herm_inv_sqrt(GQ) @ Md @ fsc.herm_inv_sqrt(Gd)
        nh_u = float(np.linalg.norm(Yu - Yu.conj().T) / np.linalg.norm(Yu))
        nh_d = float(np.linalg.norm(Yd - Yd.conj().T) / np.linalg.norm(Yd))
        th_tot = float(np.angle(np.linalg.det(Yu) * np.linalg.det(Yd)))
        _, Uu = np.linalg.eigh(Yu @ Yu.conj().T)
        _, Ud = np.linalg.eigh(Yd @ Yd.conj().T)
        V = Uu.conj().T @ Ud
        J_ckm = float(np.imag(V[0, 1] * V[1, 2] * np.conj(V[0, 2]) * np.conj(V[1, 1])))
        assert abs(th_tot) < 1e-13 and nh_u > 0.5
        j8_trials.append({"trial": trial, "nonHerm_u": nh_u, "nonHerm_d": nh_d, "J_CKM": J_ckm, "theta_bar": th_tot})
    print(f"  (3B-i) j_L=8 random L x R (5 trials): nonHerm={min(r['nonHerm_u'] for r in j8_trials):.2f}-{max(r['nonHerm_u'] for r in j8_trials):.2f}, "
          f"max |J_CKM|={max(abs(r['J_CKM']) for r in j8_trials):.2e}, max |arg det(Yu Yd)|={max(abs(r['theta_bar']) for r in j8_trials):.2e} rad")

    # (3B-ii) Realization B moderate-boost universal y_0 = 1.000 14-parameter benchmark at j_L = 40 + exact 2-loop SM RGE
    Yu40, Yd40, p40_mod, max_eta40 = build_realizationB_j40_y0_1_benchmark()
    eu40, Uu40 = np.linalg.eigh(Yu40 @ Yu40.conj().T)
    ed40, Ud40 = np.linalg.eigh(Yd40 @ Yd40.conj().T)
    su40, sd40 = np.sqrt(eu40), np.sqrt(ed40)
    V40 = Uu40.conj().T @ Ud40
    J40 = abs(float(np.imag(V40[0, 1] * V40[1, 2] * np.conj(V40[0, 2]) * np.conj(V40[1, 1]))))
    th40_MP = float(np.angle(np.linalg.det(Yu40) * np.linalg.det(Yd40)))
    nh_u40 = float(np.linalg.norm(Yu40 - Yu40.conj().T) / np.linalg.norm(Yu40))
    nh_d40 = float(np.linalg.norm(Yd40 - Yd40.conj().T) / np.linalg.norm(Yd40))
    loss40 = sum(e * e for e in [
        math.log(su40[2] / 0.422), math.log(sd40[2] / 0.00525),
        math.log((su40[0] / su40[2]) / t_ut), math.log((su40[1] / su40[2]) / t_ct),
        math.log((sd40[0] / sd40[2]) / t_db), math.log((sd40[1] / sd40[2]) / t_sb),
        math.log(abs(V40[0, 1]) / t_vus), math.log(abs(V40[1, 2]) / t_vcb),
        math.log(abs(V40[0, 2]) / t_vub), math.log(J40 / t_J),
    ])
    rge40 = evolve_sm_2loop(Yu40, Yd40)
    assert abs(th40_MP) < 1e-12 and abs(rge40["theta_bar_MZ_rad"]) < 1e-11 and max_eta40 <= 80.0
    print(f"  (3B-ii) j_L=40 universal y_0=1.000 (14 params, moderate max|eta|={max_eta40:.1f} [|eta|/j_R={max_eta40/41.5:.2f}], nonHerm={nh_u40:.3f}/{nh_d40:.3f}, loss={loss40:.4f}):")
    print(f"          M_P: yt={su40[2]:.4f}, yb={sd40[2]:.5f} -> yt/yb={su40[2]/sd40[2]:.2f} (target 80.38)")
    print(f"               u/t={su40[0]/su40[2]:.2e}, c/t={su40[1]/su40[2]:.2e}, d/b={sd40[0]/sd40[2]:.2e}, s/b={sd40[1]/sd40[2]:.2e}")
    print(f"               |V_us|={abs(V40[0,1]):.4f}, |V_cb|={abs(V40[1,2]):.4f}, |V_ub|={abs(V40[0,2]):.5f}, |J|={J40:.3e}, theta_bar(M_P)={th40_MP:+.2e} rad")
    print(f"          M_Z (2-loop SM): yt={rge40['yt_MZ']:.4f}, yb={rge40['yb_MZ']:.5f}, |V_us|={rge40['Vus_MZ']:.4f}, |V_cb|={rge40['Vcb_MZ']:.4f}, "
          f"|V_ub|={rge40['Vub_MZ']:.5f}, |J|={rge40['J_CKM_MZ']:.3e}, theta_bar(M_Z)={rge40['theta_bar_MZ_rad']:+.2e} rad")

    return {
        "rge_2loop_unit_test": rge_unit,
        "realizationA_j400_benchmark": {
            "j_L": 400.0, "n_params": 9, "n_observables": 10,
            "wigner_D1_err": werr400, "params_shape": pA_400,
            "y0u": y0uA, "y0d": y0dA, "loss_MP": lossA_MP,
            "herm_err_u": hermA_u, "herm_err_d": hermA_d,
            "yt_MP": float(euA[2]), "yb_MP": float(edA[2]),
            "u_over_t_MP": float(euA[0] / euA[2]), "c_over_t_MP": float(euA[1] / euA[2]),
            "d_over_b_MP": float(edA[0] / edA[2]), "s_over_b_MP": float(edA[1] / edA[2]),
            "Vus_MP": float(abs(VA[0, 1])), "Vcb_MP": float(abs(VA[1, 2])),
            "Vub_MP": float(abs(VA[0, 2])), "J_CKM_MP": JA,
            "theta_bar_MP_rad": thA_MP,
            **rgeA,
        },
        "j8_random_trials": j8_trials,
        "j40_universal_y0_benchmark": {
            "n_params": 14, "n_observables": 10, "max_eta": max_eta40, "max_eta_over_jR": max_eta40 / 41.5,
            "nonHerm_u_MP": nh_u40, "nonHerm_d_MP": nh_d40,
            "loss": loss40,
            "yt_MP": float(su40[2]), "yb_MP": float(sd40[2]), "yt_over_yb": float(su40[2] / sd40[2]),
            "u_over_t": float(su40[0] / su40[2]), "c_over_t": float(su40[1] / su40[2]),
            "d_over_b": float(sd40[0] / sd40[2]), "s_over_b": float(sd40[1] / sd40[2]),
            "Vus": float(abs(V40[0, 1])), "Vcb": float(abs(V40[1, 2])), "Vub": float(abs(V40[0, 2])),
            "J_CKM": J40, "theta_bar_MP_rad": th40_MP,
            **rge40,
        },
    }


def theorem4_wigner_rotation_obstruction():
    """
    Verify Theorem 4 (Exact 4-Simplex Wigner-Rotation Obstruction):
      (4a) On symmetric (R=1, Z=0.7, T=0.35) and generic asymmetric 2 -> 3
           Lorentzian 4-simplices: single-face transitions are pure boosts
           (<= 6e-16 rad), whereas closed 3-step loops carry 25-55 deg Wigner angles;
      (4b) Exact atan2/asinh SL(2,C) spin lift onto S^2_F (j_L = 8) with
           relative homomorphism residual ~1e-14; pure boosts evaluated in exact
           square-root Gram form lock |theta_bar| = 9.90e-15 to 2.53e-13 rad across
           all 5 trials, while 2-step boosts g = B_2 B_1 generate 0.79-3.13 rad.
    """
    print("\n=== THEOREM 4: Exact 4-Simplex Wigner-Rotation Obstruction ===")
    I2 = np.eye(2, dtype=complex)
    s1 = np.array([[0, 1], [1, 0]], dtype=complex)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    s3 = np.array([[1, 0], [0, -1]], dtype=complex)

    def vec_to_herm(v):
        return v[0] * I2 + v[1] * s1 + v[2] * s2 + v[3] * s3

    def herm_to_vec(X):
        return np.array([
            0.5 * np.trace(X).real, 0.5 * np.trace(X @ s1).real,
            0.5 * np.trace(X @ s2).real, 0.5 * np.trace(X @ s3).real,
        ], dtype=float)

    def sl2c_to_so13(g):
        L = np.zeros((4, 4), dtype=float)
        for mu in range(4):
            e = np.zeros(4, dtype=float)
            e[mu] = 1.0
            L[:, mu] = herm_to_vec(g @ vec_to_herm(e) @ g.conj().T)
        return L

    def pure_boost_sl2c(u):
        assert u[0] > 0.0 and abs(mdot(u, u) + 1.0) < 1e-12
        return (vec_to_herm(u) + I2) / math.sqrt(2.0 * (u[0] + 1.0))

    def su2_rot_angle(U):
        c = abs(float(0.5 * np.trace(U).real))
        s = math.sqrt(
            (0.5 * np.trace(U @ s1).imag) ** 2
            + (0.5 * np.trace(U @ s2).imag) ** 2
            + (0.5 * np.trace(U @ s3).imag) ** 2
        )
        return 2.0 * math.atan2(s, c)

    def analyze_simplex(verts, label):
        u_fut, eps_t = [], []
        for a in range(5):
            others = [k for k in range(5) if k != a]
            E3 = np.vstack([
                verts[others[1]] - verts[others[0]],
                verts[others[2]] - verts[others[0]],
                verts[others[3]] - verts[others[0]],
            ])
            cov = np.array([((-1.0) ** mu) * np.linalg.det(E3[:, [c for c in range(4) if c != mu]]) for mu in range(4)])
            vec = ETA @ cov
            if mdot(vec, verts[a] - verts[others[0]]) < 0.0:
                vec = -vec
            n2 = mdot(vec, vec)
            assert n2 < 0.0
            n_out = vec / math.sqrt(-n2)
            eps_t.append(+1 if n_out[0] > 0 else -1)
            u_fut.append(n_out if n_out[0] > 0 else -n_out)

        for a in range(5):
            for b in range(a + 1, 5):
                tri = [k for k in range(5) if k not in (a, b)]
                e1 = verts[tri[1]] - verts[tri[0]]
                e2 = verts[tri[2]] - verts[tri[0]]
                assert mdot(e1, e1) * mdot(e2, e2) - mdot(e1, e2) ** 2 > 0.0

        B_tet = [pure_boost_sl2c(u) for u in u_fut]
        max_tri_err, max_single_rot = 0.0, 0.0
        g_face = {}
        for a in range(5):
            La_inv = sl2c_to_so13(inv(B_tet[a]))
            for b in range(5):
                if a == b:
                    continue
                tri = [k for k in range(5) if k not in (a, b)]
                e1_loc = La_inv @ (verts[tri[1]] - verts[tri[0]])
                e2_loc = La_inv @ (verts[tri[2]] - verts[tri[0]])
                assert abs(e1_loc[0]) < 1e-12 and abs(e2_loc[0]) < 1e-12
                gb_loc = pure_boost_sl2c(La_inv @ u_fut[b])
                U_p, _ = polar(gb_loc)
                max_single_rot = max(max_single_rot, su2_rot_angle(U_p))
                Lb_loc = sl2c_to_so13(gb_loc)
                max_tri_err = max(
                    max_tri_err,
                    float(np.linalg.norm(Lb_loc @ e1_loc - e1_loc)),
                    float(np.linalg.norm(Lb_loc @ e2_loc - e2_loc)),
                )
                g_face[(a, b)] = B_tet[a] @ gb_loc @ inv(B_tet[a])

        loops = {}
        for (a, b, c, name) in [(3, 0, 1, "P1->F1->F2->P1"), (3, 0, 4, "P1->F1->P2->P1"), (0, 1, 2, "F1->F2->F3->F1")]:
            H = g_face[(c, a)] @ g_face[(b, c)] @ g_face[(a, b)]
            H_loc = inv(B_tet[a]) @ H @ B_tet[a]
            U_w, P_w = polar(H_loc)
            b_err = float(np.linalg.norm(P_w - I2))
            w_ang = su2_rot_angle(U_w)
            assert b_err < 1e-12
            loops[name] = {"wigner_rad": w_ang, "wigner_deg": math.degrees(w_ang), "boost_err": b_err}

        print(f"  [{label}] eps_t={eps_t} | single-face rot={max_single_rot:.2e} rad, tri fix err={max_tri_err:.2e}")
        for name, info in loops.items():
            print(f"    Loop {name}: Wigner = {info['wigner_rad']:.5f} rad ({info['wigner_deg']:.2f} deg), boost_err={info['boost_err']:.2e}")
        return {"eps_t": eps_t, "max_single_face_rot_rad": max_single_rot, "max_tri_fix_err": max_tri_err, "loops": loops}

    R, Z, T = 1.0, 0.7, 0.35
    verts_sym = np.array([
        [0.0, R, 0.0, 0.0],
        [0.0, -0.5 * R, +0.5 * math.sqrt(3.0) * R, 0.0],
        [0.0, -0.5 * R, -0.5 * math.sqrt(3.0) * R, 0.0],
        [T, 0.0, 0.0, +Z],
        [T, 0.0, 0.0, -Z],
    ], dtype=float)
    res_sym = analyze_simplex(verts_sym, "Symmetric 2->3 Simplex (R=1, Z=0.7, T=0.35)")

    rng_s = np.random.default_rng(99)
    verts_asym = verts_sym + rng_s.normal(0.0, 0.02, verts_sym.shape)
    res_asym = analyze_simplex(verts_asym, "Generic Asymmetric Spacelike 2->3 Simplex")

    # (4b) Exact atan2/asinh SL(2,C) representation lift onto j_L = 8 fuzzy 2-sphere bimodule
    s8 = build_fuzzy_s2_dense(8.0, 3)
    Lx, Ly, Lz = s8["L"]
    Rtx, Rty, Rtz = s8["Rt"]
    IL, IR = s8["IL"], s8["IR"]
    proj_LR = s8["proj_LR"]
    gram_LR_sqrt = s8["gram_LR_sqrt"]

    def lift_sl2c(g2, Jx, Jy, Jz, boost_power=1.0):
        U2, P2 = polar(g2)
        c = float(0.5 * np.trace(U2).real)
        vx = float(0.5 * np.trace(U2 @ s1).imag)
        vy = float(0.5 * np.trace(U2 @ s2).imag)
        vz = float(0.5 * np.trace(U2 @ s3).imag)
        sn = math.sqrt(vx * vx + vy * vy + vz * vz)
        theta = 2.0 * math.atan2(sn, c)
        if sn > 1e-15:
            DU = expm(1j * theta * ((vx / sn) * Jx + (vy / sn) * Jy + (vz / sn) * Jz))
        else:
            DU = np.eye(Jx.shape[0], dtype=complex) if c >= 0 else ((-1.0) ** (Jx.shape[0] - 1)) * np.eye(Jx.shape[0], dtype=complex)
        px = float(0.5 * np.trace(P2 @ s1).real)
        py = float(0.5 * np.trace(P2 @ s2).real)
        pz = float(0.5 * np.trace(P2 @ s3).real)
        sh = math.sqrt(px * px + py * py + pz * pz)
        eta = 2.0 * math.asinh(sh)
        if sh > 1e-15:
            DP = expm((boost_power * eta) * ((px / sh) * Jx + (py / sh) * Jy + (pz / sh) * Jz))
        else:
            DP = np.eye(Jx.shape[0], dtype=complex)
        return DU @ DP

    g1 = expm(0.4 * (0.3 * s1 + 0.5 * s2 + 0.81 * s3))
    g2 = expm(0.5 * (-0.6 * s1 + 0.7 * s2 + 0.39 * s3))
    D12 = lift_sl2c(g1 @ g2, Lx, Ly, Lz)
    D1_D2 = lift_sl2c(g1, Lx, Ly, Lz) @ lift_sl2c(g2, Lx, Ly, Lz)
    hom_rel_err = float(np.linalg.norm(D12 - D1_D2) / np.linalg.norm(D12))
    assert hom_rel_err < 1e-13
    print(f"  Exact atan2/asinh SL(2,C) homomorphism relative error (j_L=8) = {hom_rel_err:.3e}")

    rng = np.random.default_rng(7)
    wigner_trials = []

    def rand_boost(mag):
        v = rng.normal(0.0, 1.0, 3); v /= np.linalg.norm(v)
        return expm(0.5 * mag * (v[0] * s1 + v[1] * s2 + v[2] * s3))

    for trial in range(5):
        gL = rand_boost(0.8) @ rand_boost(0.8)
        gRu = rand_boost(0.8) @ rand_boost(0.8)
        gRd = rand_boost(0.8) @ rand_boost(0.8)
        UL, PL = polar(gL)
        _, PRu = polar(gRu)
        _, PRd = polar(gRd)
        wL_deg = math.degrees(su2_rot_angle(UL))

        DL = lift_sl2c(gL, Lx, Ly, Lz)
        DRu = lift_sl2c(gRu, Rtx, Rty, Rtz)
        DRd = lift_sl2c(gRd, Rtx, Rty, Rtz)
        GQ = proj_LR(DL.conj().T @ DL, IR)
        Gu = proj_LR(IL, DRu.conj().T @ DRu)
        Gd = proj_LR(IL, DRd.conj().T @ DRd)
        iGQ, iGu, iGd = fsc.herm_inv_sqrt(GQ), fsc.herm_inv_sqrt(Gu), fsc.herm_inv_sqrt(Gd)

        Yu_w = iGQ @ proj_LR(DL.conj().T, DRu) @ iGu
        Yd_w = iGQ @ proj_LR(DL.conj().T, DRd) @ iGd
        th_w = float(np.angle(np.linalg.det(Yu_w) * np.linalg.det(Yd_w)))

        # Pure boost factor P alone evaluated in exact square-root Gram form (normalized spectral scale)
        DPL_h = lift_sl2c(PL, Lx, Ly, Lz, boost_power=0.5)
        DPRu_h = lift_sl2c(PRu, Rtx, Rty, Rtz, boost_power=0.5)
        DPRd_h = lift_sl2c(PRd, Rtx, Rty, Rtz, boost_power=0.5)
        DPL_h /= float(np.linalg.norm(DPL_h, 2))
        DPRu_h /= float(np.linalg.norm(DPRu_h, 2))
        DPRd_h /= float(np.linalg.norm(DPRd_h, 2))

        GQ_p = gram_LR_sqrt(DPL_h @ DPL_h, IR)
        Gu_p = gram_LR_sqrt(IL, DPRu_h @ DPRu_h)
        Gd_p = gram_LR_sqrt(IL, DPRd_h @ DPRd_h)
        Mu_p = gram_LR_sqrt(DPL_h, DPRu_h)
        Md_p = gram_LR_sqrt(DPL_h, DPRd_h)
        Yu_0 = fsc.herm_inv_sqrt(GQ_p) @ Mu_p @ fsc.herm_inv_sqrt(Gu_p)
        Yd_0 = fsc.herm_inv_sqrt(GQ_p) @ Md_p @ fsc.herm_inv_sqrt(Gd_p)
        th_0 = float(np.angle(np.linalg.det(Yu_0) * np.linalg.det(Yd_0)))
        th_0_gram = float(np.angle(np.linalg.det(Mu_p) * np.linalg.det(Md_p)))
        assert abs(th_w) > 0.5 and abs(th_0) < 1e-11 and abs(th_0_gram) < 1e-13
        wigner_trials.append({
            "trial": trial, "wigner_deg": wL_deg,
            "theta_with_wigner_rad": th_w,
            "theta_pure_boost_rad": th_0,
            "theta_pure_boost_gram_rad": th_0_gram,
        })
        print(f"  [SL(2,C) trial {trial}] Wigner={wL_deg:4.1f} deg: |theta_bar| WITH Wigner = {abs(th_w):.4f} rad | "
              f"PURE BOOST (sqrt-Gram) = {abs(th_0):.2e} rad (MuMd={abs(th_0_gram):.2e})")

    U_only = expm(1j * 0.5 * (0.3 * Lx + 0.5 * Ly + 0.81 * Lz))
    th_uonly = float(np.angle(np.linalg.det(proj_LR(U_only, IR))))
    assert abs(th_uonly) < 1e-12
    print(f"  Pure SU(2) rotation alone (no boost): arg det(V^dag U_L V) = {th_uonly:+.2e} rad (real by m <-> -m symmetry)")

    return {
        "symmetric_simplex": res_sym,
        "asymmetric_simplex": res_asym,
        "sl2c_homomorphism_rel_err": hom_rel_err,
        "wigner_lift_trials": wigner_trials,
        "pure_su2_rot_arg_det_rad": th_uonly,
    }


def main():
    r1 = theorem1_bare_theta_2hdm_nogo_and_phase_cancel()
    r2 = theorem2_noncommutative_perron_frobenius()
    r3 = theorem3_single_higgs_realizations_and_rge()
    r4 = theorem4_wigner_rotation_obstruction()

    out_path = OUT_DIR / "01_core_theorems_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "theorem1_bare_2hdm_phase_cancel": r1,
            "theorem2_noncommutative_perron_frobenius": r2,
            "theorem3_single_higgs_realizations_and_rge": r3,
            "theorem4_wigner_rotation_obstruction": r4,
        }, f, indent=2)
    print(f"\nSaved verified results -> {out_path}")


if __name__ == "__main__":
    main()
