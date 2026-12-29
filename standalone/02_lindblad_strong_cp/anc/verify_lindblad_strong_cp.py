#!/usr/bin/env python3
"""
verify_lindblad_strong_cp.py
================================================================================
Self-contained pure-NumPy first-principles verification suite for:
  "Strong CP Protection with Order-One CKM Violation from Positive-Definite
   SU(2) Lindblad Yukawa Operators" (Dillon Berger)

Verifies positivity-improving SU(2) adjoint Lindblad dynamics, the universal
SU(2)- and finite A_5-covariant spin-1 GKSL CPTP cone (3/5 <= alpha <= 3),
unified spherical-variance mass-ratio floors, the primary 9-parameter
single-axis-Y_u shared-alpha quark/CKM benchmark and k = 6..9 Pareto frontier,
symmetry-breaking thresholds, and two-loop SM (+ complex Type-I seesaw) RGE
stability from M_P to M_Z.

Dependencies: NumPy only (zero SciPy or external repository dependencies).
Runs cleanly and exits 0 under:
    python3 -W error anc/verify_lindblad_strong_cp.py
"""

import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

T0 = time.perf_counter()
OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "lindblad_strong_cp_results.json"

PI = math.pi
L1 = 1.0 / (16.0 * PI * PI)
L2 = L1 * L1

# Standard Model reference scales and PDG 2024 / Huang-Zhou MS-bar targets at M_Z
M_Z = 91.1876
M_P = 1.2209e19
V_EW = 246.22
V_H = V_EW / math.sqrt(2.0)  # 174.1038 GeV
I3 = np.eye(3, dtype=np.complex128)

# MS-bar fermion masses at mu = M_Z (GeV) [Huang & Zhou, PRD 103, 016010 (2021), Table II]
MASSES_MZ_OBS = {
    "u": 1.23e-3, "c": 0.620, "t": 168.26,
    "d": 2.67e-3, "s": 53.16e-3, "b": 2.839,
    "e": 0.486576e-3, "mu": 102.7181e-3, "tau": 1.74617,
}
# PDG 2024 CKM observables [Navas et al., PRD 110, 030001 (2024)]:
# |V_us|, |V_cb|, |V_ub|, |J_CKM|, delta_CKM (rad), |V_td| (check)
CKM_MZ_OBS = {
    "Vus": 0.22501,
    "Vcb": 0.04183,
    "Vub": 0.003732,
    "J": 3.12e-5,
    "delta_rad": 1.147,
    "Vtd": 0.00858,
}


# ==============================================================================
# PURE-NUMPY LINEAR ALGEBRA, ODE INTEGRATOR & OPTIMIZER
# ==============================================================================

def mm(*mats):
    out = mats[0]
    for m in mats[1:]:
        out = np.dot(out, m)
    return out


def comm(A, B):
    return np.dot(A, B) - np.dot(B, A)


def anticomm(A, B):
    return np.dot(A, B) + np.dot(B, A)


def expm_herm(H):
    """Exact matrix exponential exp(H) for Hermitian H."""
    Hh = 0.5 * (H + H.conj().T)
    ev, U = np.linalg.eigh(Hh)
    return np.dot(U * np.exp(ev)[None, :], U.conj().T)


def expm_antiherm_from_herm(H, coeff=1.0):
    """Exact unitary matrix exponential exp(i * coeff * H) for Hermitian H."""
    Hh = 0.5 * (H + H.conj().T)
    ev, U = np.linalg.eigh(Hh)
    return np.dot(U * np.exp(1.0j * coeff * ev)[None, :], U.conj().T)


def herm_inv_sqrt(G):
    Gh = 0.5 * (G + G.conj().T)
    ev, U = np.linalg.eigh(Gh)
    assert ev[0] > 0.0, f"Non-positive eigenvalue {ev[0]}"
    return np.dot(U * (1.0 / np.sqrt(ev))[None, :], U.conj().T)


def rk4_integrate_grid(rhs, t0, t1, y0, n_steps=2400, sample_every=30):
    """Classic 4th-order Runge-Kutta integrator with sampled trajectory."""
    h = (t1 - t0) / n_steps
    t = t0
    y = np.asarray(y0, dtype=np.float64).copy()
    ts_out = [float(t)]
    ys_out = [y.copy()]
    for step in range(1, n_steps + 1):
        k1 = rhs(t, y)
        k2 = rhs(t + 0.5 * h, y + 0.5 * h * k1)
        k3 = rhs(t + 0.5 * h, y + 0.5 * h * k2)
        k4 = rhs(t + h, y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t = t0 + step * h
        if step % sample_every == 0 or step == n_steps:
            ts_out.append(float(t))
            ys_out.append(y.copy())
    return np.array(ts_out, dtype=np.float64), np.column_stack(ys_out)


def nelder_mead(f, x0, step=0.1, maxiter=4000, xtol=1e-11, ftol=1e-14):
    """Pure-NumPy Nelder-Mead simplex optimizer."""
    x0 = np.asarray(x0, dtype=np.float64)
    n = len(x0)
    s = np.zeros((n + 1, n), dtype=np.float64)
    s[0] = x0
    for i in range(n):
        v = x0.copy()
        v[i] += step[i] if np.ndim(step) > 0 else step
        s[i + 1] = v
    fv = np.array([f(s[i]) for i in range(n + 1)], dtype=np.float64)
    for _ in range(maxiter):
        o = np.argsort(fv)
        s, fv = s[o], fv[o]
        if (fv[-1] - fv[0]) < ftol and float(np.max(np.abs(s[1:] - s[0]))) < xtol:
            break
        c = np.mean(s[:-1], axis=0)
        xr = c + (c - s[-1])
        fr = f(xr)
        if fv[0] <= fr < fv[-2]:
            s[-1], fv[-1] = xr, fr
        elif fr < fv[0]:
            xe = c + 2.0 * (xr - c)
            fe = f(xe)
            s[-1], fv[-1] = (xe, fe) if fe < fr else (xr, fr)
        else:
            xc = c + 0.5 * ((xr if fr < fv[-1] else s[-1]) - c)
            fc = f(xc)
            if fc < min(fr, fv[-1]):
                s[-1], fv[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    s[i] = s[0] + 0.5 * (s[i] - s[0])
                    fv[i] = f(s[i])
    o = np.argsort(fv)
    return s[o[0]], float(fv[o[0]])


def su2_reps(j):
    """Exact spin-j Hermitian generators (Jx, Jy, Jz) in descending m = j, ..., -j basis."""
    dim = int(round(2 * j + 1))
    ms = np.arange(j, -j - 0.5, -1.0)
    Jz = np.diag(ms).astype(np.complex128)
    Jp = np.zeros((dim, dim), dtype=np.complex128)
    for idx in range(dim - 1):
        m = ms[idx + 1]
        Jp[idx, idx + 1] = math.sqrt(j * (j + 1.0) - m * (m + 1.0))
    Jm = Jp.conj().T
    Jx = 0.5 * (Jp + Jm)
    Jy = -0.5j * (Jp - Jm)
    return Jx, Jy, Jz


# Exact spin-1 generators in standard descending m = +1, 0, -1 basis
K1X, K1Y, K1Z = su2_reps(1.0)
_EY_S1, _UY_S1 = np.linalg.eigh(0.5 * (K1Y + K1Y.conj().T))
_UY_S1_H = _UY_S1.conj().T
_EZ_S1 = np.real(np.diag(K1Z))


def rot_spin1(theta, phi):
    """Exact spin-1 Wigner rotation D^(1)(phi, theta, 0) = exp(-i phi K_z) exp(-i theta K_y)."""
    Ry = np.dot(_UY_S1 * np.exp(-1.0j * theta * _EY_S1)[None, :], _UY_S1_H)
    return np.exp(-1.0j * phi * _EZ_S1)[:, None] * Ry


def gksl_3x3_alpha(x, alpha=3.0, theta=0.0, phi=0.0, unit_max=False):
    """
    Universal SU(2)- and A_5-covariant spin-1 GKSL kernel:
        Y_alpha(x, n_hat) = 3 * exp(x * (-Pi_1 - alpha * Pi_2))(|n_hat><n_hat|)
    with x = gamma_1 * t > 0 and CPTP cone alpha = gamma_2 / gamma_1 in [3/5, 3].
    On the dipole ray (alpha = 3, Delta_{SU(2)}), gamma_1 = 2 so x = 2t.
    """
    u = math.exp(-x)
    ua = math.exp(-alpha * x)
    om_u = -math.expm1(-x)
    om_ua = -math.expm1(-alpha * x)
    if abs(alpha - 3.0) < 1e-14:
        d = np.array([
            0.5 * (2.0 + 3.0 * u + u ** 3),
            om_u * (1.0 + u + u * u),
            0.5 * (om_u ** 2) * (2.0 + u),
        ], dtype=np.float64)
    else:
        d = np.array([
            1.0 + 1.5 * u + 0.5 * ua,
            om_ua,
            1.5 * om_u - 0.5 * om_ua,
        ], dtype=np.float64)
    if unit_max:
        d = d / float(np.max(d))
    if abs(theta) < 1e-15 and abs(phi) < 1e-15:
        return np.diag(d).astype(np.complex128)
    U = rot_spin1(theta, phi)
    Y = np.dot(U * d[None, :], U.conj().T)
    return 0.5 * (Y + Y.conj().T)


def lindblad_3x3_closed(t, theta=0.0, phi=0.0, unit_max=False):
    """Dipole-edge (alpha = 3) closed-form 3x3 SU(2) Lindblad kernel (x = 2t)."""
    return gksl_3x3_alpha(2.0 * t, alpha=3.0, theta=theta, phi=phi, unit_max=unit_max)


def extract_ckm_and_masses(Yu, Yd):
    """Extract ordered singular values, |V_ij|, |J_CKM|, and rephasing-invariant delta_CKM."""
    Uu, su, _ = np.linalg.svd(Yu)
    iu = np.argsort(su)
    su, Uu = su[iu], Uu[:, iu]
    Ud, sd, _ = np.linalg.svd(Yd)
    idd = np.argsort(sd)
    sd, Ud = sd[idd], Ud[:, idd]
    V = np.dot(Uu.conj().T, Ud)
    Vus = float(abs(V[0, 1]))
    Vcb = float(abs(V[1, 2]))
    Vub = float(abs(V[0, 2]))
    Vtd = float(abs(V[2, 0]))
    q = V[0, 1] * V[1, 2] * np.conj(V[0, 2]) * np.conj(V[1, 1])
    J_signed = float(np.imag(q))
    J = abs(J_signed)
    s13_2 = Vub * Vub
    c13_2 = max(1.0 - s13_2, 1e-15)
    X = float(np.real(q)) + (Vus * Vus) * (Vcb * Vcb) * s13_2 / c13_2
    delta_rad = math.atan2(J_signed, X) % (2.0 * PI)
    return {
        "su": su, "sd": sd, "V": V,
        "Vus": Vus, "Vcb": Vcb, "Vub": Vub, "Vtd": Vtd,
        "J": J, "J_signed": J_signed, "delta_rad": delta_rad,
    }


def takagi_3x3(M):
    """Autonne-Takagi factorization M = U diag(s) U^T for complex symmetric 3x3 M."""
    Ms = 0.5 * (M + M.T)
    B = np.block([[Ms.real, Ms.imag], [Ms.imag, -Ms.real]])
    ev, vec = np.linalg.eigh(B)
    pos = np.argsort(ev)[3:]
    s = np.maximum(ev[pos], 0.0)
    U = vec[:3, pos] + 1.0j * vec[3:, pos]
    return s, U


# ==============================================================================
# PART 1: ADJOINT LINDBLAD DYNAMICS & PERRON-FROBENIUS GROUND-STATE POSITIVITY
# ==============================================================================

def verify_part1_gksl_positivity_pf():
    print("\n=== PART 1: Adjoint Lindblad Semigroup & Ground-State Positivity (j = 4) ===")
    j_val = 4.0
    n = int(round(2 * j_val + 1))  # 9
    Lx, Ly, Lz = su2_reps(j_val)
    L_ops = [Lx, Ly, Lz]
    I_n = np.eye(n, dtype=np.complex128)

    def lmul(A): return np.kron(A, I_n)
    def rmul(B): return np.kron(I_n, B.T)
    def cop(A): return lmul(A) - rmul(A)

    Delta = sum(np.dot(cop(L).conj().T, cop(L)) for L in L_ops)
    lap_herm_err = float(np.linalg.norm(Delta - Delta.conj().T))
    assert lap_herm_err < 1e-14

    rng = np.random.default_rng(7)

    # (1a) Exact GKSL identity -H(Phi) = 2 sum_a L_a Phi L_a - G Phi - Phi G
    V_gksl = rng.normal(0.0, 1.0, (n, n)) + 1.0j * rng.normal(0.0, 1.0, (n, n))
    V_gksl = 0.5 * (V_gksl + V_gksl.conj().T)
    G_mat = j_val * (j_val + 1.0) * I_n + 0.5 * V_gksl
    H_gksl = Delta + 0.5 * (lmul(V_gksl) + rmul(V_gksl))
    gksl_err = 0.0
    gksl_frob_err = 0.0
    for _ in range(20):
        Phi = rng.normal(0.0, 1.0, (n, n)) + 1.0j * rng.normal(0.0, 1.0, (n, n))
        lhs = -np.dot(H_gksl, Phi.ravel()).reshape(n, n)
        rhs = 2.0 * sum(mm(L, Phi, L) for L in L_ops) - np.dot(G_mat, Phi) - np.dot(Phi, G_mat)
        gksl_err = max(gksl_err, float(np.max(np.abs(lhs - rhs))))
        gksl_frob_err = max(gksl_frob_err, float(np.linalg.norm(lhs - rhs, "fro")))
    assert gksl_err < 1e-13 and gksl_frob_err < 1e-12

    # (1b) Positivity-improving check on random rank-1 projectors at j = 4
    ev_H, U_H = np.linalg.eigh(0.5 * (H_gksl + H_gksl.conj().T))
    pos_imp_min_eig = {}
    pos_imp_max_argdet = 0.0
    for t_val in [1e-3, 1e-2, 0.1, 0.5]:
        exp_vec = np.exp(-t_val * ev_H)
        min_ev = 1e99
        for _ in range(25):
            v = rng.normal(0.0, 1.0, n) + 1.0j * rng.normal(0.0, 1.0, n)
            v /= np.linalg.norm(v)
            P_rank1 = np.outer(v, v.conj())
            out = np.dot(U_H, exp_vec * np.dot(U_H.conj().T, P_rank1.ravel())).reshape(n, n)
            out_h = 0.5 * (out + out.conj().T)
            eigs = np.linalg.eigvalsh(out_h)
            min_ev = min(min_ev, float(eigs[0]))
            pos_imp_max_argdet = max(pos_imp_max_argdet, abs(float(np.angle(np.linalg.det(out)))))
        assert min_ev > 0.0
        pos_imp_min_eig[str(t_val)] = min_ev

    # (1c) Linear Perron-Frobenius ground states across 5 random Hermitian potentials at j = 4
    sym_rows = []
    for trial in range(5):
        V = np.zeros((n, n), dtype=np.complex128)
        for _ in range(3):
            nv = rng.normal(0.0, 1.0, 3)
            nv /= np.linalg.norm(nv)
            eta = rng.uniform(1.0, 4.0)
            w = rng.uniform(-3.0, -0.5)
            V += w * expm_herm((eta / j_val) * (nv[0] * Lx + nv[1] * Ly + nv[2] * Lz))
        H_op = Delta + 0.5 * (lmul(V) + rmul(V))
        evals, evecs = np.linalg.eigh(0.5 * (H_op + H_op.conj().T))
        gs = evecs[:, 0].reshape(n, n)
        gs_al = gs * np.exp(-1.0j * np.angle(np.trace(gs)))
        herm_err = float(np.linalg.norm(gs_al - gs_al.conj().T) / np.linalg.norm(gs_al))
        eigs_gs = np.linalg.eigvalsh(0.5 * (gs_al + gs_al.conj().T))
        arg_det = abs(float(np.angle(np.linalg.det(gs_al))))
        gap = float(evals[1] - evals[0])
        assert herm_err < 1e-14 and eigs_gs[0] > 0.0 and arg_det < 1e-8
        sym_rows.append({
            "trial": trial, "lambda_min_H": float(evals[0]), "gap": gap,
            "herm_err": herm_err, "min_eig": float(eigs_gs[0]),
            "max_eig": float(eigs_gs[-1]), "abs_arg_det": arg_det,
        })

    print(f"  GKSL identity err: max-entry={gksl_err:.2e}, frob={gksl_frob_err:.2e}; "
          f"pos-imp min eig (t=1e-3) = {pos_imp_min_eig['0.001']:.3e}, max |arg det| = {pos_imp_max_argdet:.2e}")
    print(f"  Linear PF (j=4, 5/5): max Herm err = {max(r['herm_err'] for r in sym_rows):.2e}, "
          f"gaps = {min(r['gap'] for r in sym_rows):.2f}-{max(r['gap'] for r in sym_rows):.2f}")

    return {
        "j_val": j_val, "matrix_dim": n,
        "laplacian_herm_err": lap_herm_err,
        "gksl_identity_err": gksl_err,
        "gksl_identity_frob_err": gksl_frob_err,
        "positivity_improving_min_eig": pos_imp_min_eig,
        "positivity_improving_max_argdet": pos_imp_max_argdet,
        "linear_pf_rows": sym_rows,
    }


# ==============================================================================
# PART 2: UNIVERSAL SU(2)- AND A_5-COVARIANT SPIN-1 GKSL CONE & MULTIPOLE CUTOFF
# ==============================================================================

def build_fuzzy_s2_monopole_zero_modes(j_L, q_flux=3):
    """Exact K_z-block q = 3 monopole zero modes on S^2_F aligned with R^T = (-Rx^T, -Ry^T, -Rz^T)."""
    j_R = j_L + 0.5 * q_flux
    mL_vals = np.arange(j_L, -j_L - 0.5, -1.0)
    mR_vals = np.arange(j_R, -j_R - 0.5, -1.0)
    mRt_of_iR = -mR_vals
    nL, nR = len(mL_vals), len(mR_vals)
    mRt_to_idx = {int(round(2 * v)): i for i, v in enumerate(mRt_of_iR)}
    mL_to_idx = {int(round(2 * v)): i for i, v in enumerate(mL_vals)}

    P_mL = np.zeros((3, nL), dtype=np.float64)
    M_modes = []
    Vg4 = np.zeros((nL, nR, 2, 3), dtype=np.complex128)
    for kz_i, Kz in enumerate([+1.0, 0.0, -1.0]):
        basis, b_map = [], {}
        for iL, mL in enumerate(mL_vals):
            for s_idx, s_val in enumerate([+0.5, -0.5]):
                mRt = Kz - mL - s_val
                k_mRt = int(round(2 * mRt))
                if k_mRt in mRt_to_idx:
                    b_map[(iL, mRt_to_idx[k_mRt], s_idx)] = len(basis)
                    basis.append((iL, mRt_to_idx[k_mRt], s_idx, mL, mRt, s_val))
        nb = len(basis)
        GL = np.zeros((nb, nb), dtype=np.float64)
        GR = np.zeros((nb, nb), dtype=np.float64)
        for row, (iL, iR, s_idx, mL, mRt, s_val) in enumerate(basis):
            sgn_s = +1.0 if s_idx == 0 else -1.0
            GL[row, row] = (mL * sgn_s + 0.5) / (j_L + 0.5)
            GR[row, row] = (mRt * sgn_s + 0.5) / (j_R + 0.5)
            if s_idx == 1:
                kmL = int(round(2 * (mL - 1.0)))
                if kmL in mL_to_idx and (mL_to_idx[kmL], iR, 0) in b_map:
                    GL[b_map[(mL_to_idx[kmL], iR, 0)], row] = math.sqrt(max(0.0, j_L * (j_L + 1.0) - mL * (mL - 1.0))) / (j_L + 0.5)
                kmR = int(round(2 * (mRt - 1.0)))
                if kmR in mRt_to_idx and (iL, mRt_to_idx[kmR], 0) in b_map:
                    GR[b_map[(iL, mRt_to_idx[kmR], 0)], row] = -math.sqrt(max(0.0, j_R * (j_R + 1.0) - mRt * (mRt - 1.0))) / (j_R + 0.5)
            else:
                kmL = int(round(2 * (mL + 1.0)))
                if kmL in mL_to_idx and (mL_to_idx[kmL], iR, 1) in b_map:
                    GL[b_map[(mL_to_idx[kmL], iR, 1)], row] = math.sqrt(max(0.0, j_L * (j_L + 1.0) - mL * (mL + 1.0))) / (j_L + 0.5)
                kmR = int(round(2 * (mRt + 1.0)))
                if kmR in mRt_to_idx and (iL, mRt_to_idx[kmR], 1) in b_map:
                    GR[b_map[(iL, mRt_to_idx[kmR], 1)], row] = -math.sqrt(max(0.0, j_R * (j_R + 1.0) - mRt * (mRt + 1.0))) / (j_R + 0.5)
        ev, ec = np.linalg.eigh((j_L + 0.5) * (GL + GR))
        z_i = int(np.argmin(np.abs(ev)))
        assert abs(ev[z_i]) < 1e-11
        v0 = ec[:, z_i]
        if v0[int(np.argmax(np.abs(v0)))] < 0.0:
            v0 = -v0
        M_kz = np.zeros((nL, nR * 2), dtype=np.complex128)
        for row, (iL, iR, s_idx, _, _, _) in enumerate(basis):
            P_mL[kz_i, iL] += v0[row] ** 2
            M_kz[iL, iR * 2 + s_idx] = v0[row]
            Vg4[iL, iR, s_idx, kz_i] = v0[row]
        M_modes.append(M_kz)
    return P_mL, mL_vals / j_L, M_modes, Vg4


def verify_part2_universal_gksl_cone():
    print("\n=== PART 2: Universal SU(2)- & A_5-Covariant Spin-1 GKSL Cone ===")
    D_su2 = np.zeros((9, 9), dtype=np.complex128)
    for col in range(9):
        E = np.zeros((3, 3), dtype=np.complex128)
        E[col // 3, col % 3] = 1.0
        out = sum(comm(K, comm(K, E)) for K in (K1X, K1Y, K1Z))
        D_su2[:, col] = out.ravel()
    assert float(np.max(np.abs(D_su2 - D_su2.conj().T))) < 1e-14
    ev_D, U_D = np.linalg.eigh(0.5 * (D_su2 + D_su2.conj().T))
    spec_target = np.array([0.0, 2.0, 2.0, 2.0, 6.0, 6.0, 6.0, 6.0, 6.0])
    spec_err = float(np.max(np.abs(np.sort(ev_D) - spec_target)))
    assert spec_err < 1e-14

    rng = np.random.default_rng(19)
    gksl_3x3_err = 0.0
    for _ in range(20):
        R = rng.normal(0.0, 1.0, (3, 3)) + 1.0j * rng.normal(0.0, 1.0, (3, 3))
        rho = 0.5 * (R + R.conj().T)
        lhs = -np.dot(D_su2, rho.ravel()).reshape(3, 3)
        rhs = sum(2.0 * mm(K, rho, K.conj().T) - anticomm(np.dot(K.conj().T, K), rho) for K in (K1X, K1Y, K1Z))
        gksl_3x3_err = max(gksl_3x3_err, float(np.max(np.abs(lhs - rhs))))
    assert gksl_3x3_err < 1e-14

    e0 = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    grid_raw_err = 0.0
    grid_tr_err = 0.0
    grid_argdet_err = 0.0
    grid_min_eig = 1e99
    for t_val in [1e-4, 5e-4, 1.5e-3, 1e-2, 5e-2, 0.2, 1.0, 2.0]:
        for th in [0.0, 0.35, 1.15, 2.4]:
            for ph in [0.0, 0.8, 1.57, 4.1]:
                ket_n = np.dot(rot_spin1(th, ph), e0)
                rho0 = np.outer(ket_n, ket_n.conj())
                vt = np.dot(U_D, np.exp(-t_val * ev_D) * np.dot(U_D.conj().T, rho0.ravel()))
                Y_dense = 3.0 * vt.reshape(3, 3)
                Y_dense = 0.5 * (Y_dense + Y_dense.conj().T)
                Y_closed = lindblad_3x3_closed(t_val, th, ph, unit_max=False)
                grid_raw_err = max(grid_raw_err, float(np.max(np.abs(Y_dense - Y_closed))))
                grid_tr_err = max(grid_tr_err, abs(float(np.real(np.trace(Y_dense))) - 3.0))
                grid_argdet_err = max(grid_argdet_err, abs(float(np.angle(np.linalg.det(Y_dense)))))
                grid_min_eig = min(grid_min_eig, float(np.min(np.linalg.eigvalsh(Y_dense))))
    assert grid_raw_err < 1e-14 and grid_tr_err < 1e-14 and grid_argdet_err < 1e-8 and grid_min_eig > 0.0

    # Small-t Taylor check on dipole ray
    t_tay = 1e-4
    ev_tay = np.sort(np.real(np.linalg.eigvalsh(lindblad_3x3_closed(t_tay))))
    assert abs(ev_tay[0] - (6.0 * t_tay**2 - 16.0 * t_tay**3)) < 1e-13
    assert abs(ev_tay[1] - (6.0 * t_tay - 18.0 * t_tay**2 + 36.0 * t_tay**3)) < 1e-12
    assert abs(ev_tay[2] - (3.0 - 6.0 * t_tay + 12.0 * t_tay**2 - 20.0 * t_tay**3)) < 1e-12

    # Exact l >= 3 multipole annihilation on fuzzy S^2 (j_L = 6)
    j_m = 6
    Nm = 2 * j_m + 1
    _, _, Lzm = su2_reps(j_m)
    Im = np.eye(Nm, dtype=np.complex128)
    _, _, M_modes6, _ = build_fuzzy_s2_monopole_zero_modes(j_m, 3)
    T_basis = []
    multipole_j6 = {}
    for ell in range(6):
        M = np.linalg.matrix_power(Lzm, ell) if ell > 0 else Im.copy()
        for prev in T_basis:
            M = M - np.trace(np.dot(prev.conj().T, M)) * prev
        M = M / np.linalg.norm(M, "fro")
        T_basis.append(M)
        Y_M = np.array([[np.sum(M_modes6[a].conj() * np.dot(M, M_modes6[b])) for b in range(3)] for a in range(3)], dtype=np.complex128)
        yn2 = float(np.linalg.norm(Y_M, "fro") ** 2)
        multipole_j6[f"l={ell}"] = yn2 / (3.0 / Nm)
    assert multipole_j6["l=3"] < 1e-30 and multipole_j6["l=4"] < 1e-30 and multipole_j6["l=5"] < 1e-30

    # Finite-j = 12 dense fuzzy-sphere heat kernel vs closed l=0,1,2 formula
    j_t = 12
    Nt = 2 * j_t + 1
    Lxt, Lyt, _ = su2_reps(j_t)
    diag_lap = np.zeros((Nt, Nt), dtype=np.float64)
    for k in range(Nt):
        Ek = np.zeros((Nt, Nt), dtype=np.complex128)
        Ek[k, k] = 1.0
        L_Ek = comm(Lxt, comm(Lxt, Ek)) + comm(Lyt, comm(Lyt, Ek))
        diag_lap[:, k] = np.real(np.diag(L_Ek))
    ev_lap, U_lap = np.linalg.eigh(diag_lap)
    P_mL12, _, _, _ = build_fuzzy_s2_monopole_zero_modes(j_t, 3)
    e0_t = np.zeros(Nt)
    e0_t[0] = 1.0
    s0 = 1.0 + (2.0 * j_t + 1.0) + (j_t + 1.0) * (2.0 * j_t + 1.0)
    d_init = np.array([3.0 * (j_t + 1.0) * (2.0 * j_t + 1.0) / s0, 3.0 * (2.0 * j_t + 1.0) / s0, 3.0 / s0])
    mu1_0 = (d_init[0] - d_init[2]) / 3.0
    mu2_0 = 1.0 - d_init[1]
    finite_j12_err = 0.0
    for t_val in [0.0, 0.01, 0.05, 0.2, 0.5]:
        phi_t = np.dot(U_lap, np.exp(-t_val * ev_lap) * np.dot(U_lap.T, e0_t))
        d_dense = np.sort(np.dot(P_mL12, phi_t))[::-1]
        d_dense /= d_dense[0]
        m1, m2 = mu1_0 * math.exp(-2.0 * t_val), mu2_0 * math.exp(-6.0 * t_val)
        d_closed = np.array([1.0 + 1.5 * m1 + 0.5 * m2, 1.0 - m2, 1.0 - 1.5 * m1 + 0.5 * m2])
        d_closed /= d_closed[0]
        finite_j12_err = max(finite_j12_err, float(np.max(np.abs(d_dense - d_closed))))
    assert finite_j12_err < 1e-13

    # Eigenvalue flow curves vs x = gamma_1 t (dipole alpha=3 & interior alpha=2 comparison)
    x_curve = np.geomspace(2e-4, 4.0, 140)
    flow_curve = {
        "x": [float(x) for x in x_curve],
        "t": [float(0.5 * x) for x in x_curve],
        "y3": [float(1.0 + 1.5 * math.exp(-x) + 0.5 * math.exp(-3.0 * x)) for x in x_curve],
        "y2": [float(-math.expm1(-3.0 * x)) for x in x_curve],
        "y1": [float(0.5 * ((-math.expm1(-x)) ** 2) * (2.0 + math.exp(-x))) for x in x_curve],
        "y1_alpha2": [float(1.5 * (-math.expm1(-x)) - 0.5 * (-math.expm1(-2.0 * x))) for x in x_curve],
    }

    # --- Universal SU(2)- and finite-A_5-covariant GKSL CPTP cone (3/5 <= alpha <= 3) ---
    B0 = [I3 / math.sqrt(3.0)]
    B1 = [K1X / math.sqrt(2.0), K1Y / math.sqrt(2.0), K1Z / math.sqrt(2.0)]
    raw_Q = [
        3.0 * np.dot(K1Z, K1Z) - 2.0 * I3,
        np.dot(K1X, K1X) - np.dot(K1Y, K1Y),
        anticomm(K1X, K1Y),
        anticomm(K1X, K1Z),
        anticomm(K1Y, K1Z),
    ]
    B2 = []
    for M in raw_Q:
        M = 0.5 * (M + M.conj().T)
        for prev in B0 + B1 + B2:
            M = M - np.trace(np.dot(prev.conj().T, M)) * prev
        M = M / np.linalg.norm(M, "fro")
        B2.append(M)
    assert len(B2) == 5

    def make_proj(basis):
        P = np.zeros((9, 9), dtype=np.complex128)
        for M in basis:
            v = M.ravel()
            P += np.outer(v, v.conj())
        return P

    Pi0, Pi1, Pi2 = make_proj(B0), make_proj(B1), make_proj(B2)
    assert float(np.max(np.abs(Pi0 + Pi1 + Pi2 - np.eye(9)))) < 1e-14

    def gksl_superop(jump_ops):
        L_mat = np.zeros((9, 9), dtype=np.complex128)
        for col in range(9):
            E = np.zeros((3, 3), dtype=np.complex128)
            E[col // 3, col % 3] = 1.0
            out = np.zeros((3, 3), dtype=np.complex128)
            for F in jump_ops:
                out += mm(F, E, F.conj().T) - 0.5 * anticomm(np.dot(F.conj().T, F), E)
            L_mat[:, col] = out.ravel()
        return L_mat

    def sector_rates(L_mat):
        r0 = float(np.real(np.trace(np.dot(Pi0, L_mat)))) / 1.0
        r1 = float(np.real(np.trace(np.dot(Pi1, L_mat)))) / 3.0
        r2 = float(np.real(np.trace(np.dot(Pi2, L_mat)))) / 5.0
        assert float(np.max(np.abs(L_mat - (r0 * Pi0 + r1 * Pi1 + r2 * Pi2)))) < 1e-14
        return -r0, -r1, -r2

    dip_g0, dip_g1, dip_g2 = sector_rates(gksl_superop([K1X, K1Y, K1Z]))
    quad_g0, quad_g1, quad_g2 = sector_rates(gksl_superop(B2))
    assert abs(dip_g0) < 1e-14 and abs(quad_g0) < 1e-14
    assert abs(dip_g2 / dip_g1 - 3.0) < 1e-14 and abs(quad_g2 / quad_g1 - 0.6) < 1e-14

    def choi_matrix(c1, c2):
        Phi = Pi0 + c1 * Pi1 + c2 * Pi2
        C = np.zeros((9, 9), dtype=np.complex128)
        for i in range(3):
            for j in range(3):
                Eij = np.zeros((3, 3), dtype=np.complex128)
                Eij[i, j] = 1.0
                C[3 * i:3 * (i + 1), 3 * j:3 * (j + 1)] = np.dot(Phi, Eij.ravel()).reshape(3, 3)
        return 0.5 * (C + C.conj().T)

    rng_c = np.random.default_rng(42)
    max_choi_err = 0.0
    for _ in range(50):
        c1, c2 = float(rng_c.uniform(-1.0, 1.5)), float(rng_c.uniform(-1.0, 1.5))
        ev_num = np.sort(np.linalg.eigvalsh(choi_matrix(c1, c2)))
        lam0 = 1.0 / 3.0 + c1 + (5.0 / 3.0) * c2
        lam1 = 1.0 / 3.0 + 0.5 * c1 - (5.0 / 6.0) * c2
        lam2 = 1.0 / 3.0 - 0.5 * c1 + (1.0 / 6.0) * c2
        ev_ana = np.sort([lam0] + [lam1] * 3 + [lam2] * 5)
        max_choi_err = max(max_choi_err, float(np.max(np.abs(ev_num - ev_ana))))
    assert max_choi_err < 1e-14

    cptp_boundary = {}
    for a_t in [0.59, 0.599, 0.6, 1.0, 2.0, 3.0, 3.001, 3.01]:
        cptp_boundary[str(a_t)] = min(
            float(np.min(np.linalg.eigvalsh(choi_matrix(math.exp(-x), math.exp(-a_t * x)))))
            for x in [1e-6, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 5.0]
        )
    assert cptp_boundary["0.599"] < -1e-8 and cptp_boundary["3.001"] < -1e-8
    assert all(cptp_boundary[k] >= -1e-15 for k in ("0.6", "1.0", "2.0", "3.0"))

    # Non-Markovian CP corner (c1, c2) = (1/2, -1/2) -> y_{-1} = 0, R = 0
    ev_corner = np.linalg.eigvalsh(choi_matrix(0.5, -0.5))
    assert float(ev_corner[0]) > -1e-15

    # Irreducibility (commutant dim = 1) for both dipole and quadrupole jump sets
    def commutant_dim(ops):
        M_stack = np.vstack([np.kron(F, I3) - np.kron(I3, F.T) for F in ops])
        return int(np.sum(np.linalg.svd(M_stack, compute_uv=False) < 1e-12))

    comm_dim_dip = commutant_dim([K1X, K1Y, K1Z])
    comm_dim_quad = commutant_dim(B2)
    assert comm_dim_dip == 1 and comm_dim_quad == 1

    # Positivity improvement across entire cone alpha in [0.6, 3.0]
    ket_m0 = np.array([0.0, 1.0, 0.0], dtype=np.complex128)
    pure_states = [np.outer(ket_m0, ket_m0.conj())]
    for _ in range(199):
        v = rng_c.normal(0.0, 1.0, 3) + 1.0j * rng_c.normal(0.0, 1.0, 3)
        v /= np.linalg.norm(v)
        pure_states.append(np.outer(v, v.conj()))
    cone_pos_min_eig = 1e99
    cone_pos_max_argdet = 0.0
    for a_v in [0.6, 0.75, 1.0, 1.5, 2.0, 2.5, 2.9, 3.0]:
        for x_v in [1e-4, 1e-2, 0.1, 1.0]:
            Phi_ax = Pi0 + math.exp(-x_v) * Pi1 + math.exp(-a_v * x_v) * Pi2
            for rho0 in pure_states:
                out_r = np.dot(Phi_ax, rho0.ravel()).reshape(3, 3)
                out_h = 0.5 * (out_r + out_r.conj().T)
                cone_pos_min_eig = min(cone_pos_min_eig, float(np.linalg.eigvalsh(out_h)[0]))
                cone_pos_max_argdet = max(cone_pos_max_argdet, abs(float(np.angle(np.linalg.det(out_h)))))
    assert cone_pos_min_eig > 0.0 and cone_pos_max_argdet < 1e-10

    # Finite subgroup reduction: icosahedral A_5 (order 60) vs octahedral S_4 (order 24)
    S4_mats = []
    for perm in itertools.permutations([0, 1, 2]):
        for signs in itertools.product([-1.0, 1.0], repeat=3):
            M = np.zeros((3, 3), dtype=np.float64)
            for i in range(3):
                M[i, perm[i]] = signs[i]
            if np.linalg.det(M) > 0.5:
                S4_mats.append(M.astype(np.complex128))
    assert len(S4_mats) == 24

    phi_g = 0.5 * (1.0 + math.sqrt(5.0))
    g2 = np.diag([-1.0, -1.0, 1.0])
    g3 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    g5 = 0.5 * np.array([
        [1.0 / phi_g, -phi_g, 1.0],
        [phi_g, 1.0, 1.0 / phi_g],
        [-1.0, 1.0 / phi_g, phi_g],
    ])
    A5_mats = [np.eye(3)]
    queue = [np.eye(3)]
    while queue:
        cur = queue.pop()
        for gen in (g2, g3, g5):
            cand = np.dot(cur, gen)
            if not any(float(np.max(np.abs(cand - ex))) < 1e-9 for ex in A5_mats):
                A5_mats.append(cand)
                queue.append(cand)
    assert len(A5_mats) == 60
    A5_mats = [M.astype(np.complex128) for M in A5_mats]

    def group_commutant_dims(G_mats):
        avg_H = sum(np.kron(G, G.conj()) for G in G_mats) / len(G_mats)
        dim_H = int(round(float(np.real(np.trace(avg_H)))))
        dim_super = int(round(float(np.mean([(abs(np.trace(G)) ** 2) ** 2 for G in G_mats]))))
        return dim_H, dim_super

    a5_H, a5_super = group_commutant_dims(A5_mats)
    s4_H, s4_super = group_commutant_dims(S4_mats)
    assert (a5_H, a5_super) == (1, 3) and (s4_H, s4_super) == (1, 4)

    # Universal single-axis GKSL floor R > 1/2 across alpha in [3/5, 3] and 20,000 cross-alpha mixtures
    def eval_R_alpha(x_v, a_v):
        ev = np.sort(np.real(np.linalg.eigvalsh(gksl_3x3_alpha(x_v, a_v))))
        return float(ev[0] * ev[2] / (ev[1] ** 2))

    x_best06, R_min_alpha06 = nelder_mead(lambda z: eval_R_alpha(math.exp(float(z[0])), 0.6), [math.log(3.69)], step=0.1, maxiter=2000)
    R_min_alpha3 = eval_R_alpha(1e-8, 3.0)
    assert abs(R_min_alpha06 - 0.940194716) < 1e-6 and abs(R_min_alpha3 - 0.5) < 1e-7

    max_dlnR_inv = -1e99
    for m1_v in np.linspace(1e-4, 0.999, 120):
        for m2_v in np.linspace(m1_v + 1e-6, m1_v ** 0.6, 25):
            yp_v = 1.0 + 1.5 * m1_v + 0.5 * m2_v
            y0_v = 1.0 - m2_v
            ym_v = 1.0 - 1.5 * m1_v + 0.5 * m2_v
            dln = -1.0 / y0_v + 0.5 / yp_v - 1.0 / ym_v
            max_dlnR_inv = max(max_dlnR_inv, dln)
    assert max_dlnR_inv < -1.0

    min_R_cross_alpha_20k = 1e99
    for _ in range(20000):
        k = int(rng_c.integers(2, 7))
        xs = 10.0 ** rng_c.uniform(-5.0, 1.0, size=k)
        alphas = rng_c.uniform(0.6, 3.0, size=k)
        ws = 10.0 ** rng_c.uniform(-4.0, 2.0, size=k)
        us = np.exp(-xs)
        uas = np.exp(-alphas * xs)
        yp = float(np.sum(ws * (1.0 + 1.5 * us + 0.5 * uas)))
        y0 = float(np.sum(ws * (1.0 - uas)))
        ym = float(np.sum(ws * (1.0 - 1.5 * us + 0.5 * uas)))
        es = np.sort([yp, y0, ym])
        min_R_cross_alpha_20k = min(min_R_cross_alpha_20k, float(es[0] * es[2] / (es[1] ** 2)))
    assert min_R_cross_alpha_20k > 0.5

    print(f"  Delta_SU(2) spectrum err = {spec_err:.2e}, GKSL err = {gksl_3x3_err:.2e}")
    print(f"  Closed-form 3x3 grid err = {grid_raw_err:.2e}, tr err = {grid_tr_err:.2e}, |arg det| = {grid_argdet_err:.2e}")
    print(f"  Fuzzy S^2 l>=3 multipole cutoff (j=6): l=3 -> {multipole_j6['l=3']:.2e}; j=12 match err = {finite_j12_err:.2e}")
    print(f"  Universal GKSL cone [3/5, 3]: Choi err={max_choi_err:.2e}, A5=(H:{a5_H}, sup:{a5_super}), S4=(H:{s4_H}, sup:{s4_super}), "
          f"R_min(0.6)={R_min_alpha06:.4f}, 20k cross-alpha mix min R={min_R_cross_alpha_20k:.4f}")

    return {
        "spectrum_err": spec_err,
        "gksl_identity_err": gksl_3x3_err,
        "grid_max_raw_err": grid_raw_err,
        "grid_max_trace_err": grid_tr_err,
        "grid_max_argdet_err": grid_argdet_err,
        "grid_min_eig_positive": grid_min_eig,
        "multipole_ratios_j6": multipole_j6,
        "finite_j12_heat_match_err": finite_j12_err,
        "flow_curve": flow_curve,
        "universal_gksl_cone": {
            "dipole_rates": {"gamma_1": dip_g1, "gamma_2": dip_g2, "alpha": dip_g2 / dip_g1},
            "quadrupole_rates": {"gamma_1": quad_g1, "gamma_2": quad_g2, "alpha": quad_g2 / quad_g1},
            "choi_analytic_err": max_choi_err,
            "cptp_boundary_min_choi": cptp_boundary,
            "commutant_dim": {"dipole": comm_dim_dip, "quadrupole": comm_dim_quad},
            "cone_pos_imp_min_eig": cone_pos_min_eig,
            "cone_pos_imp_max_argdet": cone_pos_max_argdet,
            "finite_subgroups": {
                "A5": {"order": 60, "dim_inv_H": a5_H, "dim_cov_superops": a5_super},
                "S4": {"order": 24, "dim_inv_H": s4_H, "dim_cov_superops": s4_super},
            },
            "R_min_alpha_0p6": float(R_min_alpha06),
            "x_at_R_min_alpha_0p6": float(math.exp(float(x_best06[0]))),
            "R_min_alpha_3": float(R_min_alpha3),
            "inverted_branch_max_dlnR_dm2": float(max_dlnR_inv),
            "min_R_cross_alpha_20k_mix": float(min_R_cross_alpha_20k),
        },
    }


# ==============================================================================
# TWO-LOOP SM (+ OPTIONAL TYPE-I SEESAW) MATRIX RGE ENGINE
# ==============================================================================

def sm_2loop_Y2F_and_dlamH(g1, g2, g3, lamH, Hu, Hd, He, Hnu):
    """Exact 2-loop SM (+ Type-I seesaw) Y2F and Higgs quartic beta function (Luo-Xiao, Antusch, Buttazzo)."""
    gp2 = 0.6 * g1 * g1
    g22 = g2 * g2
    g32 = g3 * g3

    Tu = float(np.real(np.trace(Hu)))
    Td = float(np.real(np.trace(Hd)))
    Te = float(np.real(np.trace(He)))
    Tnu = float(np.real(np.trace(Hnu)))
    T = 3.0 * Tu + 3.0 * Td + Te + Tnu

    Hu2, Hd2, He2, Hnu2 = np.dot(Hu, Hu), np.dot(Hd, Hd), np.dot(He, He), np.dot(Hnu, Hnu)
    Tu2 = float(np.real(np.trace(Hu2)))
    Td2 = float(np.real(np.trace(Hd2)))
    Te2 = float(np.real(np.trace(He2)))
    Tnu2 = float(np.real(np.trace(Hnu2)))
    Tud = float(np.real(np.trace(np.dot(Hu, Hd))))
    Tenu = float(np.real(np.trace(np.dot(He, Hnu))))
    Y4 = 3.0 * Tu2 + 3.0 * Td2 + Te2 + Tnu2

    Tu3 = float(np.real(np.trace(np.dot(Hu2, Hu))))
    Td3 = float(np.real(np.trace(np.dot(Hd2, Hd))))
    Te3 = float(np.real(np.trace(np.dot(He2, He))))
    Tnu3 = float(np.real(np.trace(np.dot(Hnu2, Hnu))))
    Tu2d = float(np.real(np.trace(np.dot(Hu2, Hd))))
    Tud2 = float(np.real(np.trace(np.dot(Hu, Hd2))))
    Te2nu = float(np.real(np.trace(np.dot(He2, Hnu))))
    Tenu2 = float(np.real(np.trace(np.dot(He, Hnu2))))

    Y2F = (
        (17.0 / 8.0) * g1 * g1 * Tu + (5.0 / 8.0) * g1 * g1 * Td
        + (15.0 / 8.0) * g1 * g1 * Te + (3.0 / 8.0) * g1 * g1 * Tnu
        + (45.0 / 8.0) * g22 * (Tu + Td) + (15.0 / 8.0) * g22 * (Te + Tnu)
        + 20.0 * g32 * (Tu + Td)
    )
    chi4 = (9.0 / 4.0) * Y4 - 4.5 * Tud - 1.5 * Tenu

    dlam_1 = (
        24.0 * lamH * lamH - 3.0 * lamH * (3.0 * g22 + gp2)
        + (3.0 / 8.0) * (2.0 * g22 * g22 + (g22 + gp2) ** 2)
        + 4.0 * lamH * T - 2.0 * Y4
    )
    dlam_2 = (
        -312.0 * (lamH ** 3) - 48.0 * (lamH ** 2) * T + 36.0 * (lamH ** 2) * (3.0 * g22 + gp2)
        + lamH * ((629.0 / 24.0) * gp2 * gp2 + (39.0 / 4.0) * gp2 * g22 - (73.0 / 8.0) * g22 * g22)
        + 4.0 * lamH * Y2F - lamH * (Y4 - 42.0 * Tud - 14.0 * Tenu)
        + 30.0 * Tu3 + 30.0 * Td3 + 10.0 * Te3 + 10.0 * Tnu3
        - 6.0 * Tu2d - 6.0 * Tud2 - 2.0 * Te2nu - 2.0 * Tenu2
        - (8.0 / 3.0) * gp2 * Tu2 + (4.0 / 3.0) * gp2 * Td2 - 4.0 * gp2 * Te2 - 32.0 * g32 * (Tu2 + Td2)
        + Tu * (-(19.0 / 4.0) * gp2 * gp2 + (21.0 / 2.0) * gp2 * g22 - (9.0 / 4.0) * g22 * g22)
        + Td * (+(5.0 / 4.0) * gp2 * gp2 + (9.0 / 2.0) * gp2 * g22 - (9.0 / 4.0) * g22 * g22)
        + Te * (-(25.0 / 4.0) * gp2 * gp2 + (11.0 / 2.0) * gp2 * g22 - (3.0 / 4.0) * g22 * g22)
        + Tnu * (-(1.0 / 4.0) * gp2 * gp2 - (1.0 / 2.0) * gp2 * g22 - (3.0 / 4.0) * g22 * g22)
        - (379.0 / 48.0) * (gp2 ** 3) - (559.0 / 48.0) * (gp2 ** 2) * g22
        - (289.0 / 48.0) * gp2 * (g22 ** 2) + (305.0 / 16.0) * (g22 ** 3)
    )
    return {
        "T": T, "Tu": Tu, "Td": Td, "Te": Te, "Tnu": Tnu,
        "chi4": chi4, "Y2F": Y2F, "dlamH": L1 * dlam_1 + L2 * dlam_2,
    }


def verify_2loop_pure_top_unit_test():
    """Unit test: verify exact parity (<1e-15) with Buttazzo et al. (JHEP 12 (2013) 089)."""
    g1, g2, g3, yt, lam = 0.462, 0.648, 1.167, 0.9355, 0.12604
    gp2, g22, g32, yt2 = 0.6 * g1 * g1, g2 * g2, g3 * g3, yt * yt
    Z3 = np.zeros((3, 3), dtype=np.complex128)
    Hu = np.diag([0.0, 0.0, yt2]).astype(np.complex128)
    res = sm_2loop_Y2F_and_dlamH(g1, g2, g3, lam, Hu, Z3, Z3, Z3)

    dyt_1_ref = yt * (4.5 * yt2 - 8.0 * g32 - 2.25 * g22 - (17.0 / 12.0) * gp2)
    dyt_2_ref = yt * (
        -12.0 * yt2 ** 2 + 6.0 * lam ** 2 - 12.0 * lam * yt2
        + yt2 * ((131.0 / 16.0) * gp2 + (225.0 / 16.0) * g22 + 36.0 * g32)
        + (1187.0 / 216.0) * gp2 ** 2 - 0.75 * gp2 * g22 + (19.0 / 9.0) * gp2 * g32
        - (23.0 / 4.0) * g22 ** 2 + 9.0 * g22 * g32 - 108.0 * g32 ** 2
    )
    dyt_mat_1 = yt * (1.5 * yt2 + res["T"] - (17.0 / 20.0) * g1 * g1 - (9.0 / 4.0) * g22 - 8.0 * g32)
    dyt_mat_2 = yt * (
        1.5 * yt2 ** 2
        + (res["T"] * (-9.0 / 4.0) + (223.0 / 80.0) * g1 * g1 + (135.0 / 16.0) * g22 + 16.0 * g32 - 12.0 * lam) * yt2
        + 6.0 * lam ** 2 - res["chi4"] + res["Y2F"]
        + (1187.0 / 600.0) * g1 ** 4 - (9.0 / 20.0) * g1 ** 2 * g22 + (19.0 / 15.0) * g1 ** 2 * g32
        - (23.0 / 4.0) * g22 ** 2 + 9.0 * g22 * g32 - 108.0 * g32 ** 2
    )
    dlam_1_ref = (
        24.0 * lam ** 2 + 12.0 * lam * yt2 - 6.0 * yt2 ** 2
        - 3.0 * lam * (3.0 * g22 + gp2) + (3.0 / 8.0) * (2.0 * g22 ** 2 + (g22 + gp2) ** 2)
    )
    dlam_2_ref = (
        -312.0 * lam ** 3 - 144.0 * lam ** 2 * yt2 - 3.0 * lam * yt2 ** 2 + 30.0 * yt2 ** 3
        + 36.0 * lam ** 2 * (3.0 * g22 + gp2)
        + lam * ((629.0 / 24.0) * gp2 ** 2 + (39.0 / 4.0) * gp2 * g22 - (73.0 / 8.0) * g22 ** 2)
        + lam * yt2 * ((85.0 / 6.0) * gp2 + (45.0 / 2.0) * g22 + 80.0 * g32)
        - yt2 ** 2 * ((8.0 / 3.0) * gp2 + 32.0 * g32)
        + yt2 * (-(19.0 / 4.0) * gp2 ** 2 + (21.0 / 2.0) * gp2 * g22 - (9.0 / 4.0) * g22 ** 2)
        - (379.0 / 48.0) * gp2 ** 3 - (559.0 / 48.0) * gp2 ** 2 * g22
        - (289.0 / 48.0) * gp2 * g22 ** 2 + (305.0 / 16.0) * g22 ** 3
    )
    err_yt = abs((L1 * dyt_mat_1 + L2 * dyt_mat_2) - (L1 * dyt_1_ref + L2 * dyt_2_ref))
    err_lam = abs(res["dlamH"] - (L1 * dlam_1_ref + L2 * dlam_2_ref))
    assert err_yt < 1e-15 and err_lam < 1e-15
    return {"err_beta_yt": float(err_yt), "err_beta_lam": float(err_lam)}


def sm_seesaw_2loop_rhs(t, state, n_nu_active=0):
    """Exact 2-loop SM (+ optional n_nu_active in {0,1,2,3} Type-I seesaw) complex matrix RGEs."""
    g1, g2, g3, lam = state[0], state[1], state[2], state[3]
    Yu = (state[4:13] + 1.0j * state[13:22]).reshape(3, 3)
    Yd = (state[22:31] + 1.0j * state[31:40]).reshape(3, 3)
    Ye = (state[40:49] + 1.0j * state[49:58]).reshape(3, 3)
    Ynu_full = (state[58:67] + 1.0j * state[67:76]).reshape(3, 3)

    Ynu = np.zeros((3, 3), dtype=np.complex128)
    if n_nu_active > 0:
        Ynu[:, :n_nu_active] = Ynu_full[:, :n_nu_active]

    Hu = np.dot(Yu, Yu.conj().T)
    Hd = np.dot(Yd, Yd.conj().T)
    He = np.dot(Ye, Ye.conj().T)
    Hnu = np.dot(Ynu, Ynu.conj().T)
    hy = sm_2loop_Y2F_and_dlamH(g1, g2, g3, lam, Hu, Hd, He, Hnu)
    T, Tu, Td, Te, Tnu = hy["T"], hy["Tu"], hy["Td"], hy["Te"], hy["Tnu"]
    chi4, Y2F, dlam = hy["chi4"], hy["Y2F"], hy["dlamH"]

    dg1 = L1 * (41.0 / 10.0) * g1 ** 3 + L2 * g1 ** 3 * (
        (199.0 / 50.0) * g1 ** 2 + (27.0 / 10.0) * g2 ** 2 + (44.0 / 5.0) * g3 ** 2
        - (17.0 / 10.0) * Tu - 0.5 * Td - 1.5 * Te - 0.3 * Tnu
    )
    dg2 = L1 * (-19.0 / 6.0) * g2 ** 3 + L2 * g2 ** 3 * (
        (9.0 / 10.0) * g1 ** 2 + (35.0 / 6.0) * g2 ** 2 + 12.0 * g3 ** 2
        - 1.5 * Tu - 1.5 * Td - 0.5 * Te - 0.5 * Tnu
    )
    dg3 = L1 * (-7.0) * g3 ** 3 + L2 * g3 ** 3 * (
        (11.0 / 10.0) * g1 ** 2 + (9.0 / 2.0) * g2 ** 2 - 26.0 * g3 ** 2
        - 2.0 * Tu - 2.0 * Td
    )

    M1u = 1.5 * Hu - 1.5 * Hd + (T - (17.0 / 20.0) * g1 ** 2 - (9.0 / 4.0) * g2 ** 2 - 8.0 * g3 ** 2) * I3
    M1d = 1.5 * Hd - 1.5 * Hu + (T - (1.0 / 4.0) * g1 ** 2 - (9.0 / 4.0) * g2 ** 2 - 8.0 * g3 ** 2) * I3
    M1e = 1.5 * He - 1.5 * Hnu + (T - (9.0 / 4.0) * g1 ** 2 - (9.0 / 4.0) * g2 ** 2) * I3

    HuHu, HdHd, HuHd, HdHu = np.dot(Hu, Hu), np.dot(Hd, Hd), np.dot(Hu, Hd), np.dot(Hd, Hu)
    HeHe, HnuHnu, HeHnu, HnuHe = np.dot(He, He), np.dot(Hnu, Hnu), np.dot(He, Hnu), np.dot(Hnu, He)

    M2u = (
        1.5 * HuHu - HdHu - 0.25 * HuHd + 2.75 * HdHd
        + (T * (-9.0 / 4.0) + (223.0 / 80.0) * g1 ** 2 + (135.0 / 16.0) * g2 ** 2 + 16.0 * g3 ** 2 - 12.0 * lam) * Hu
        + (T * (5.0 / 4.0) - (43.0 / 80.0) * g1 ** 2 + (9.0 / 16.0) * g2 ** 2 - 16.0 * g3 ** 2) * Hd
        + (6.0 * lam ** 2 - chi4 + Y2F
           + (1187.0 / 600.0) * g1 ** 4 - (9.0 / 20.0) * g1 ** 2 * g2 ** 2 + (19.0 / 15.0) * g1 ** 2 * g3 ** 2
           - (23.0 / 4.0) * g2 ** 4 + 9.0 * g2 ** 2 * g3 ** 2 - 108.0 * g3 ** 4) * I3
    )
    M2d = (
        1.5 * HdHd - HuHd - 0.25 * HdHu + 2.75 * HuHu
        + (T * (-9.0 / 4.0) + (187.0 / 80.0) * g1 ** 2 + (135.0 / 16.0) * g2 ** 2 + 16.0 * g3 ** 2 - 12.0 * lam) * Hd
        + (T * (5.0 / 4.0) - (79.0 / 80.0) * g1 ** 2 + (9.0 / 16.0) * g2 ** 2 - 16.0 * g3 ** 2) * Hu
        + (6.0 * lam ** 2 - chi4 + Y2F
           - (127.0 / 600.0) * g1 ** 4 - (27.0 / 20.0) * g1 ** 2 * g2 ** 2 + (31.0 / 15.0) * g1 ** 2 * g3 ** 2
           - (23.0 / 4.0) * g2 ** 4 + 9.0 * g2 ** 2 * g3 ** 2 - 108.0 * g3 ** 4) * I3
    )
    M2e = (
        1.5 * HeHe - HnuHe - 0.25 * HeHnu + 2.75 * HnuHnu
        + (T * (-9.0 / 4.0) + (387.0 / 80.0) * g1 ** 2 + (135.0 / 16.0) * g2 ** 2 - 12.0 * lam) * He
        + (T * (5.0 / 4.0) - (27.0 / 16.0) * g1 ** 2 + (9.0 / 16.0) * g2 ** 2) * Hnu
        + (6.0 * lam ** 2 - chi4 + Y2F
           + (1371.0 / 200.0) * g1 ** 4 + (27.0 / 20.0) * g1 ** 2 * g2 ** 2 - (23.0 / 4.0) * g2 ** 4) * I3
    )
    dYu = L1 * np.dot(M1u, Yu) + L2 * np.dot(M2u, Yu)
    dYd = L1 * np.dot(M1d, Yd) + L2 * np.dot(M2d, Yd)
    dYe = L1 * np.dot(M1e, Ye) + L2 * np.dot(M2e, Ye)

    if n_nu_active > 0:
        M1nu = 1.5 * Hnu - 1.5 * He + (T - (9.0 / 20.0) * g1 ** 2 - (9.0 / 4.0) * g2 ** 2) * I3
        M2nu = (
            1.5 * HnuHnu - HeHnu - 0.25 * HnuHe + 2.75 * HeHe
            + (T * (-9.0 / 4.0) + (279.0 / 80.0) * g1 ** 2 + (135.0 / 16.0) * g2 ** 2 - 12.0 * lam) * Hnu
            + (T * (5.0 / 4.0) - (243.0 / 80.0) * g1 ** 2 + (9.0 / 16.0) * g2 ** 2) * He
            + (6.0 * lam ** 2 - chi4 + Y2F
               + (21.0 / 40.0) * g1 ** 4 - (27.0 / 20.0) * g1 ** 2 * g2 ** 2 - (23.0 / 4.0) * g2 ** 4) * I3
        )
        dYnu = L1 * np.dot(M1nu, Ynu) + L2 * np.dot(M2nu, Ynu)
        dYnu[:, n_nu_active:] = 0.0
    else:
        dYnu = np.zeros((3, 3), dtype=np.complex128)

    return np.concatenate([
        [dg1, dg2, dg3, dlam],
        dYu.real.ravel(), dYu.imag.ravel(),
        dYd.real.ravel(), dYd.imag.ravel(),
        dYe.real.ravel(), dYe.imag.ravel(),
        dYnu.real.ravel(), dYnu.imag.ravel(),
    ])


def pack_sm_state(scal, Yu, Yd, Ye, Ynu):
    return np.concatenate([
        scal,
        Yu.real.ravel(), Yu.imag.ravel(),
        Yd.real.ravel(), Yd.imag.ravel(),
        Ye.real.ravel(), Ye.imag.ravel(),
        Ynu.real.ravel(), Ynu.imag.ravel(),
    ])


def unpack_sm_state(s):
    Yu = (s[4:13] + 1.0j * s[13:22]).reshape(3, 3)
    Yd = (s[22:31] + 1.0j * s[31:40]).reshape(3, 3)
    Ye = (s[40:49] + 1.0j * s[49:58]).reshape(3, 3)
    Ynu = (s[58:67] + 1.0j * s[67:76]).reshape(3, 3)
    return s[:4].copy(), Yu, Yd, Ye, Ynu


def run_sm_2loop_up_MZ_to_MP():
    """Evolve PDG/Huang-Zhou MS-bar SM couplings from M_Z to M_P at exact 2-loop order."""
    aem_inv, s2w = 127.951, 0.23122
    g2_MZ = math.sqrt(4.0 * PI / (aem_inv * s2w))
    g1_MZ = math.sqrt(5.0 / 3.0) * math.sqrt(4.0 * PI / (aem_inv * (1.0 - s2w)))
    g3_MZ = math.sqrt(4.0 * PI * 0.1180)
    lam_MZ = 0.1292
    s12, s23, s13, d_ckm = CKM_MZ_OBS["Vus"], CKM_MZ_OBS["Vcb"], CKM_MZ_OBS["Vub"], CKM_MZ_OBS["delta_rad"]
    c12, c23, c13 = math.sqrt(1 - s12 ** 2), math.sqrt(1 - s23 ** 2), math.sqrt(1 - s13 ** 2)
    Vc = np.array([
        [c12 * c13, s12 * c13, s13 * np.exp(-1.0j * d_ckm)],
        [-s12 * c23 - c12 * s23 * s13 * np.exp(1.0j * d_ckm), c12 * c23 - s12 * s23 * s13 * np.exp(1.0j * d_ckm), s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * np.exp(1.0j * d_ckm), -c12 * s23 - s12 * c23 * s13 * np.exp(1.0j * d_ckm), c23 * c13],
    ], dtype=np.complex128)
    Yu_MZ = np.diag([MASSES_MZ_OBS["u"], MASSES_MZ_OBS["c"], MASSES_MZ_OBS["t"]]).astype(np.complex128) / V_H
    Yd_MZ = np.dot(Vc, np.diag([MASSES_MZ_OBS["d"], MASSES_MZ_OBS["s"], MASSES_MZ_OBS["b"]]).astype(np.complex128) / V_H)
    Ye_MZ = np.diag([MASSES_MZ_OBS["e"], MASSES_MZ_OBS["mu"], MASSES_MZ_OBS["tau"]]).astype(np.complex128) / V_H
    Z3 = np.zeros((3, 3), dtype=np.complex128)
    y0 = pack_sm_state([g1_MZ, g2_MZ, g3_MZ, lam_MZ], Yu_MZ, Yd_MZ, Ye_MZ, Z3)
    _, ys = rk4_integrate_grid(lambda t, y: sm_seesaw_2loop_rhs(t, y, 0), math.log(M_Z), math.log(M_P), y0, n_steps=2400, sample_every=600)
    scal_P, Yu_P, Yd_P, Ye_P, _ = unpack_sm_state(ys[:, -1])
    ckm_P = extract_ckm_and_masses(Yu_P, Yd_P)
    _, se_P, _ = np.linalg.svd(Ye_P)
    se_P = np.sort(se_P)
    return scal_P, ckm_P["su"], ckm_P["sd"], se_P, ckm_P, Ye_P


def run_sm_2loop_down_MP_to_MZ(scal_P, Yu_P, Yd_P, Ye_P, n_steps=2000, sample_every=25):
    """Exact 2-loop pure-SM evolution from M_P to M_Z with dense trajectory output."""
    Z3 = np.zeros((3, 3), dtype=np.complex128)
    y0 = pack_sm_state(scal_P, Yu_P, Yd_P, Ye_P, Z3)
    dy0 = sm_seesaw_2loop_rhs(math.log(M_P), y0, 0)
    _, dYu0, dYd0, _, _ = unpack_sm_state(dy0)
    dtheta_dt_MP = float(np.imag(np.trace(np.dot(np.linalg.inv(Yu_P), dYu0) + np.dot(np.linalg.inv(Yd_P), dYd0))))
    assert abs(dtheta_dt_MP) < 1e-14

    ts, ys = rk4_integrate_grid(lambda t, y: sm_seesaw_2loop_rhs(t, y, 0), math.log(M_P), math.log(M_Z), y0, n_steps=n_steps, sample_every=sample_every)
    traj = {"log10_mu": [], "yt": [], "yb": [], "J_CKM": [], "abs_theta_q": []}
    for k in range(ys.shape[1]):
        _, Yuk, Ydk, _, _ = unpack_sm_state(ys[:, k])
        info_k = extract_ckm_and_masses(Yuk, Ydk)
        th_k = float(np.angle(np.linalg.det(Yuk) * np.linalg.det(Ydk)))
        traj["log10_mu"].append(float(ts[k] / math.log(10.0)))
        traj["yt"].append(float(info_k["su"][2]))
        traj["yb"].append(float(info_k["sd"][2]))
        traj["J_CKM"].append(float(info_k["J"]))
        traj["abs_theta_q"].append(abs(th_k))

    _, Yu_Z, Yd_Z, _, _ = unpack_sm_state(ys[:, -1])
    info_Z = extract_ckm_and_masses(Yu_Z, Yd_Z)
    th_MP = float(np.angle(np.linalg.det(Yu_P) * np.linalg.det(Yd_P)))
    th_MZ = float(np.angle(np.linalg.det(Yu_Z) * np.linalg.det(Yd_Z)))
    HuZ, HdZ = np.dot(Yu_Z, Yu_Z.conj().T), np.dot(Yd_Z, Yd_Z.conj().T)
    I_jarl = float(np.imag(np.trace(mm(HuZ, HuZ, HdZ, HuZ, HdZ, HdZ))))
    eg_7loop = (0.118 / PI) * (L1 ** 6) * abs(I_jarl) * math.log(M_P / M_Z)
    m_Z = {
        "u": float(info_Z["su"][0] * V_H), "c": float(info_Z["su"][1] * V_H), "t": float(info_Z["su"][2] * V_H),
        "d": float(info_Z["sd"][0] * V_H), "s": float(info_Z["sd"][1] * V_H), "b": float(info_Z["sd"][2] * V_H),
    }
    rel_pct = {
        **{k: (m_Z[k] / MASSES_MZ_OBS[k] - 1.0) * 100.0 for k in ("u", "c", "t", "d", "s", "b")},
        "Vus": (info_Z["Vus"] / CKM_MZ_OBS["Vus"] - 1.0) * 100.0,
        "Vcb": (info_Z["Vcb"] / CKM_MZ_OBS["Vcb"] - 1.0) * 100.0,
        "Vub": (info_Z["Vub"] / CKM_MZ_OBS["Vub"] - 1.0) * 100.0,
        "J": (info_Z["J"] / CKM_MZ_OBS["J"] - 1.0) * 100.0,
        "delta_rad": (info_Z["delta_rad"] / CKM_MZ_OBS["delta_rad"] - 1.0) * 100.0,
        "Vtd": (info_Z["Vtd"] / CKM_MZ_OBS["Vtd"] - 1.0) * 100.0,
    }
    obs10 = ("u", "c", "t", "d", "s", "b", "Vus", "Vcb", "Vub", "delta_rad")
    return {
        "dtheta_dt_2loop_MP": dtheta_dt_MP,
        "theta_MP_rad": th_MP, "theta_MZ_rad": th_MZ,
        "delta_theta_rad": th_MZ - th_MP,
        "masses_MZ_GeV": m_Z,
        "ckm_MZ": {
            "Vus": info_Z["Vus"], "Vcb": info_Z["Vcb"], "Vub": info_Z["Vub"],
            "J": info_Z["J"], "delta_rad": info_Z["delta_rad"], "Vtd": info_Z["Vtd"],
        },
        "rel_err_pct": rel_pct,
        "max_abs_rel_err_10obs_pct": float(max(abs(rel_pct[k]) for k in obs10)),
        "I_jarl_MZ": I_jarl, "ellis_gaillard_7loop_rad": eg_7loop,
        "traj": traj, "Yu_Z": Yu_Z, "Yd_Z": Yd_Z,
    }


# ==============================================================================
# PART 3: UNIFIED SPHERICAL-VARIANCE FLOORS & PRIMARY 9P SHARED-ALPHA QUARK FIT
# ==============================================================================

def verify_part3_floors_and_quark_fit():
    print("\n=== PART 3: Unified Spherical-Variance Floors & Primary 9p Shared-Alpha Fit ===")
    scal_P, su_P, sd_P, se_P, ckm_P, Ye_P = run_sm_2loop_up_MZ_to_MP()

    R_obs_MZ = {
        "u": MASSES_MZ_OBS["u"] * MASSES_MZ_OBS["t"] / (MASSES_MZ_OBS["c"] ** 2),
        "d": MASSES_MZ_OBS["d"] * MASSES_MZ_OBS["b"] / (MASSES_MZ_OBS["s"] ** 2),
        "e": MASSES_MZ_OBS["e"] * MASSES_MZ_OBS["tau"] / (MASSES_MZ_OBS["mu"] ** 2),
    }
    R_obs_MP = {
        "u": float(su_P[0] * su_P[2] / (su_P[1] ** 2)),
        "d": float(sd_P[0] * sd_P[2] / (sd_P[1] ** 2)),
        "e": float(se_P[0] * se_P[2] / (se_P[1] ** 2)),
    }

    t_scan = np.geomspace(1e-4, 4.0, 120)
    R_lind_vals = []
    max_id_err = 0.0
    for t_val in t_scan:
        u = math.exp(-2.0 * float(t_val))
        Y = lindblad_3x3_closed(float(t_val))
        ev = np.sort(np.real(np.linalg.eigvalsh(Y)))
        R_num = float(ev[0] * ev[2] / (ev[1] ** 2))
        R_id = 0.5 + (1.0 - u) * (u ** 3 + 3.0 * u * u + 6.0 * u + 2.0) / (4.0 * ((1.0 + u + u * u) ** 2))
        R_ceil_diff = -3.0 * u * u * (u * u + 2.0 * u + 3.0) / (4.0 * ((1.0 + u + u * u) ** 2))
        max_id_err = max(max_id_err, abs(R_num - R_id), abs((R_num - 1.0) - R_ceil_diff))
        assert 0.5 < R_num < 1.0
        R_lind_vals.append(R_num)
    assert max_id_err < 1e-13

    rng = np.random.default_rng(2026)
    min_R_lind_mix = 1e9
    for _ in range(5000):
        k = int(rng.integers(2, 7))
        ts = 10.0 ** rng.uniform(-4.0, 0.5, size=k)
        ws = 10.0 ** rng.uniform(-3.0, 2.0, size=k)
        us = np.exp(-2.0 * ts)
        y1 = float(np.sum(ws * 0.5 * ((1.0 - us) ** 2) * (2.0 + us)))
        y2 = float(np.sum(ws * (1.0 - us ** 3)))
        y3 = float(np.sum(ws * 0.5 * (2.0 + 3.0 * us + us ** 3)))
        min_R_lind_mix = min(min_R_lind_mix, y1 * y3 / (y2 * y2))
    assert min_R_lind_mix >= 0.5 - 1e-12

    min_R_monotone = 1e9
    for _ in range(10000):
        k = int(rng.integers(1, 7))
        s = 10.0 ** rng.uniform(-4.0, math.log10(2.0), size=k)
        w = 10.0 ** rng.uniform(-4.0, 2.0, size=k)
        y1 = float(np.sum(w * (s ** 3 / 3.0)))
        y2 = float(np.sum(w * 2.0 * (s ** 2 - s ** 3 / 3.0)))
        y3 = float(np.sum(w * (4.0 * s - 2.0 * s ** 2 + s ** 3 / 3.0)))
        d = np.sort([y1, y2, y3])
        min_R_monotone = min(min_R_monotone, float(d[0] * d[2] / (d[1] ** 2)))
    assert min_R_monotone >= 1.0 / 3.0 - 1e-9

    xs_u, ws_u = np.polynomial.legendre.leggauss(64)
    xs_h, ws_h = 0.5 * (xs_u + 1.0), 0.5 * ws_u
    w_q3_h = np.array([0.375 * (1.0 - xs_h) ** 2, 0.75 * (1.0 - xs_h ** 2), 0.375 * (1.0 + xs_h) ** 2])
    min_R_hemi = 1e9
    for _ in range(2000):
        n_pk = int(rng.integers(1, 5))
        phi = np.zeros_like(xs_h)
        for _p in range(n_pk):
            x0 = rng.uniform(0.0, 1.0)
            sig = 10.0 ** rng.uniform(-1.8, 0.2)
            amp = 10.0 ** rng.uniform(-2.0, 1.0)
            phi += amp * np.exp(-0.5 * ((xs_h - x0) / sig) ** 2)
        d = np.sort(np.dot(w_q3_h, ws_h * phi))
        if d[1] > 1e-14:
            min_R_hemi = min(min_R_hemi, float(d[0] * d[2] / (d[1] ** 2)))
    assert min_R_hemi >= 0.25 - 1e-9

    xs_f, ws_f = np.polynomial.legendre.leggauss(128)
    w_q3_f = np.array([0.375 * (1.0 - xs_f) ** 2, 0.75 * (1.0 - xs_f ** 2), 0.375 * (1.0 + xs_f) ** 2])
    d_x24 = np.sort(np.dot(w_q3_f, ws_f * (xs_f ** 24)))
    R_x24 = float(d_x24[0] * d_x24[2] / (d_x24[1] ** 2))
    assert abs(R_x24 - 1.0 / 13.0) < 1e-12

    # --- Unified variance & Legendre-moment identities + North-pole curvature law ---
    rng_m = np.random.default_rng(12345)
    P2_leg = 0.5 * (3.0 * xs_f ** 2 - 1.0)
    max_eig_mom_err = 0.0
    max_var_id_err = 0.0
    max_quad_id_err = 0.0
    for _ in range(500):
        p_d = np.exp(rng_m.normal(0.0, 2.0) * xs_f + rng_m.normal(0.0, 1.5) * (xs_f ** 2) + rng_m.normal(0.0, 1.0) * (xs_f ** 3))
        pw = (ws_f * p_d) / float(np.sum(ws_f * p_d))
        ym_v, y0_v, yp_v = [float(2.0 * np.sum(pw * w_q3_f[i])) for i in range(3)]
        m1_v = float(np.sum(pw * xs_f))
        mu2_v = float(np.sum(pw * (xs_f ** 2)))
        m2_v = float(np.sum(pw * P2_leg))
        var_x = mu2_v - m1_v * m1_v
        max_eig_mom_err = max(max_eig_mom_err, abs(yp_v - (1.0 + 1.5 * m1_v + 0.5 * m2_v)),
                              abs(y0_v - (1.0 - m2_v)), abs(ym_v - (1.0 - 1.5 * m1_v + 0.5 * m2_v)))
        r_dir = (ym_v * yp_v) / (y0_v * y0_v)
        r_var = 0.25 + var_x / ((1.0 - mu2_v) ** 2)
        r_leg = 0.25 + 0.75 * (1.0 + 2.0 * m2_v - 3.0 * m1_v * m1_v) / ((1.0 - m2_v) ** 2)
        max_var_id_err = max(max_var_id_err, abs(r_dir - r_var), abs(r_dir - r_leg))
        s_v = 1.0 - m2_v
        max_quad_id_err = max(max_quad_id_err, abs((4.0 * r_dir - 1.0) * s_v * s_v + 6.0 * s_v - 9.0 * (1.0 - m1_v * m1_v)))
    assert max_eig_mom_err < 1e-14 and max_var_id_err < 1e-12 and max_quad_id_err < 1e-12

    m1_g = np.linspace(0.0, 1.0, 1001)
    mono_e = 2.0 * m1_g ** 2 - m1_g
    mono_fac_err = float(np.max(np.abs(
        (9.0 * (1.0 - m1_g ** 2) - 6.0 * (1.0 - mono_e) - (1.0 / 3.0) * ((1.0 - mono_e) ** 2))
        - (4.0 / 3.0) * ((1.0 - m1_g) ** 3) * (2.0 + m1_g)
    )))
    lind_e = m1_g ** 3
    lind_fac_err = float(np.max(np.abs(
        (9.0 * (1.0 - m1_g ** 2) - 6.0 * (1.0 - lind_e) - ((1.0 - lind_e) ** 2))
        - ((1.0 - m1_g) ** 3) * (2.0 + 6.0 * m1_g + 3.0 * m1_g ** 2 + m1_g ** 3)
    )))
    assert mono_fac_err < 1e-14 and lind_fac_err < 1e-14

    max_khin_err = 0.0
    for _ in range(2000):
        k_s = int(rng_m.integers(1, 8))
        S_vals = rng_m.uniform(1e-4, 2.0, size=k_s)
        w_S = rng_m.dirichlet(np.ones(k_s))
        ES = float(np.sum(w_S * S_vals))
        ES2 = float(np.sum(w_S * (S_vals ** 2)))
        m1_k, m2_k = 1.0 - 0.5 * ES, 1.0 - 1.5 * ES + 0.5 * ES2
        max_khin_err = max(
            max_khin_err,
            abs((m2_k - (2.0 * m1_k ** 2 - m1_k)) - 0.5 * (ES2 - ES * ES)),
            abs((m1_k + m2_k) - 0.5 * float(np.sum(w_S * ((2.0 - S_vals) ** 2)))),
            abs((m1_k - m2_k) - 0.5 * float(np.sum(w_S * S_vals * (2.0 - S_vals)))),
        )
    assert max_khin_err < 1e-14

    m1_wh = 0.85 * 0.5 + 0.15 * (-0.8)
    m2_wh = 0.85 * 0.5 * (3 * 0.25 - 1.0) + 0.15 * 0.5 * (3 * 0.64 - 1.0)
    ev_wh = np.sort([1.0 + 1.5 * m1_wh + 0.5 * m2_wh, 1.0 - m2_wh, 1.0 - 1.5 * m1_wh + 0.5 * m2_wh])
    R_wh = float(ev_wh[0] * ev_wh[2] / (ev_wh[1] ** 2))
    assert m1_wh >= 0.0 and m2_wh <= m1_wh and R_wh >= 0.25

    eps_c = 1e-5
    curv_law = {}
    for lbl_c, d2_c in [("hemisphere", 3.0), ("monotone", 4.0), ("lindblad", 6.0), ("geometric", 12.0)]:
        m1_c = 1.0 - eps_c
        m2_c = 1.0 - 3.0 * eps_c + 0.5 * d2_c * (eps_c ** 2)
        R_c = ((1.0 - 1.5 * m1_c + 0.5 * m2_c) * (1.0 + 1.5 * m1_c + 0.5 * m2_c)) / ((1.0 - m2_c) ** 2)
        assert abs(R_c - d2_c / 12.0) < 1e-4
        curv_law[lbl_c] = {"m2_d2": d2_c, "R_limit": d2_c / 12.0, "R_eps1e-5": float(R_c)}

    # --- Dipole edge selection (alpha >= 2.9881) & single-axis interior hits ---
    ru1_t, ru2_t = float(su_P[0] / su_P[2]), float(su_P[1] / su_P[2])
    rd1_t, rd2_t = float(sd_P[0] / sd_P[2]), float(sd_P[1] / sd_P[2])
    yu_over_yc_MP = float(su_P[0] / su_P[1])
    alpha_min_up = 3.0 / (1.0 + 2.0 * yu_over_yc_MP)
    f_quad_max_up = (3.0 - alpha_min_up) / 2.4

    def fit_single_axis_alpha(r1_t, r2_t, x0_init, a0_init):
        def loss_sa(z):
            xv = math.exp(float(z[0]))
            av = 0.6 + 2.4 / (1.0 + math.exp(-float(z[1])))
            ev = np.sort(np.real(np.linalg.eigvalsh(gksl_3x3_alpha(xv, av))))
            return (math.log((ev[0] / ev[2]) / r1_t)) ** 2 + (math.log((ev[1] / ev[2]) / r2_t)) ** 2
        z0 = [math.log(x0_init), math.log((a0_init - 0.6) / (3.0 - a0_init))]
        zo, fo = nelder_mead(loss_sa, z0, step=[0.1, 0.3], maxiter=5000)
        zo, fo = nelder_mead(loss_sa, zo, step=[0.005, 0.02], maxiter=5000)
        xf = math.exp(float(zo[0]))
        af = 0.6 + 2.4 / (1.0 + math.exp(-float(zo[1])))
        ev = np.sort(np.real(np.linalg.eigvalsh(gksl_3x3_alpha(xf, af))))
        assert fo < 1e-18
        return {"x": xf, "alpha": af, "f_quad_rate": (3.0 - af) / 2.4, "R": float(ev[0] * ev[2] / (ev[1] ** 2)), "loss": fo}

    single_u_alpha = fit_single_axis_alpha(ru1_t, ru2_t, 0.00324, 2.9978)
    single_d_alpha = fit_single_axis_alpha(rd1_t, rd2_t, 0.02319, 2.7826)

    # ==========================================================================
    # PRIMARY 9-PARAMETER BENCHMARK: PURE SINGLE-AXIS Y_u (c_u = 0) + SHARED alpha
    #   Y_u(M_P) ~ exp(x_u (-Pi_1 - alpha Pi_2))(|z><z|)
    #   Y_d(M_P) ~ exp(x_d (-Pi_1 - alpha Pi_2))(|n_1><n_1| + w_d |n_2><n_2|)
    # ==========================================================================
    ru_t = np.array([ru1_t, ru2_t])
    rd_t = np.array([rd1_t, rd2_t])
    Vus_t, Vcb_t, Vub_t, J_t, delta_t = (
        ckm_P["Vus"], ckm_P["Vcb"], ckm_P["Vub"], ckm_P["J"], ckm_P["delta_rad"]
    )

    def build_shared_alpha(tu, td, th1, th2, ph2, wd, alpha, su_s=1.0, sd_s=1.0):
        Yu_r = gksl_3x3_alpha(2.0 * tu, alpha, 0.0, 0.0)
        Yd_r = gksl_3x3_alpha(2.0 * td, alpha, th1, 0.0) + wd * gksl_3x3_alpha(2.0 * td, alpha, th2, ph2)
        Yu_r = 0.5 * (Yu_r + Yu_r.conj().T)
        Yd_r = 0.5 * (Yd_r + Yd_r.conj().T)
        Yu = (float(su_P[2]) * su_s / float(np.max(np.linalg.eigvalsh(Yu_r)))) * Yu_r
        Yd = (float(sd_P[2]) * sd_s / float(np.max(np.linalg.eigvalsh(Yd_r)))) * Yd_r
        params_dict = {
            "y_0u": float(su_P[2] * su_s), "y_0d": float(sd_P[2] * sd_s),
            "x_u": float(2.0 * tu), "x_d": float(2.0 * td),
            "t_u": float(tu), "t_d": float(td),
            "alpha": float(alpha), "f_quad": float((3.0 - alpha) / 2.4),
            "theta_1_rad": float(th1), "theta_2_rad": float(th2), "phi_2_rad": float(ph2),
            "w_d": float(wd),
        }
        return Yu, Yd, params_dict

    def l2_loss_shared_alpha(p):
        log_tu, log_td, th1, th2, ph2, log_wd, log_da = p
        if not (-4.5 < log_tu < -1.5 and -4.0 < log_td < -0.5
                and 0.005 < th1 < 1.5 and 0.05 < th2 < 2.8
                and -5.0 < log_wd < 1.0 and -5.0 < log_da < -0.5):
            return 1e6
        Yu, Yd, _ = build_shared_alpha(10.0 ** log_tu, 10.0 ** log_td, th1, th2, ph2, 10.0 ** log_wd, 3.0 - 10.0 ** log_da)
        eu, ed = np.linalg.eigvalsh(Yu), np.linalg.eigvalsh(Yd)
        if eu[0] <= 0.0 or ed[0] <= 0.0:
            return 1e6
        info = extract_ckm_and_masses(Yu, Yd)
        if info["J_signed"] <= 0.0:
            return 1e6
        errs = [
            math.log((eu[0] / eu[2]) / ru_t[0]), math.log((eu[1] / eu[2]) / ru_t[1]),
            math.log((ed[0] / ed[2]) / rd_t[0]), math.log((ed[1] / ed[2]) / rd_t[1]),
            math.log(max(info["Vus"], 1e-12) / Vus_t),
            math.log(max(info["Vcb"], 1e-12) / Vcb_t),
            math.log(max(info["Vub"], 1e-12) / Vub_t),
            math.log(max(info["J"], 1e-15) / J_t),
            (info["delta_rad"] - delta_t) / 0.1,
        ]
        return float(sum(e * e for e in errs))

    # (a) First-principles L2 optimization (single-axis Y_u, shared alpha)
    step7 = np.array([0.05, 0.08, 0.015, 0.08, 0.20, 0.10, 0.20])
    st7 = np.array([-2.80, -2.25, 0.062, 1.11, -1.37, -1.59, -2.65])
    x_l2, f_l2 = nelder_mead(l2_loss_shared_alpha, st7, step=step7, maxiter=5000)
    for sc in (0.15, 0.02, 0.003):
        x_l2, f_l2 = nelder_mead(l2_loss_shared_alpha, x_l2, step=step7 * sc, maxiter=5000)

    Yu_l2, Yd_l2, par_l2 = build_shared_alpha(
        10.0 ** x_l2[0], 10.0 ** x_l2[1], x_l2[2], x_l2[3], x_l2[4], 10.0 ** x_l2[5], 3.0 - 10.0 ** x_l2[6]
    )
    assert extract_ckm_and_masses(Yu_l2, Yd_l2)["J_signed"] > 0.0
    rge_l2 = run_sm_2loop_down_MP_to_MZ(scal_P, Yu_l2, Yd_l2, Ye_P, n_steps=2000, sample_every=25)

    # (b) Primary minimax-balanced optimum (single-axis Y_u, shared alpha = 2.99744, 1.22% minimax)
    Yu_mm, Yd_mm, par_mm = build_shared_alpha(
        0.0015929364705111, 0.0055254973345319, 0.0616569979071411,
        1.1134721769739220, -1.3708011854747580, 0.0254082600614317,
        2.99744234330693, 1.0079107525064275, 0.9905753132139072,
    )
    assert extract_ckm_and_masses(Yu_mm, Yd_mm)["J_signed"] > 0.0
    rge_mm = run_sm_2loop_down_MP_to_MZ(scal_P, Yu_mm, Yd_mm, Ye_P, n_steps=2000, sample_every=25)

    def summarize_bench(Yu_b, Yd_b, par_b, rge_b):
        eu_b, ed_b = np.linalg.eigvalsh(Yu_b), np.linalg.eigvalsh(Yd_b)
        assert eu_b[0] > 0.0 and ed_b[0] > 0.0
        assert abs(rge_b["theta_MP_rad"]) < 1e-15 and abs(rge_b["theta_MZ_rad"]) < 1e-15
        rel_comm = float(np.linalg.norm(comm(Yu_b, Yd_b), "fro") / (np.linalg.norm(Yu_b, "fro") * np.linalg.norm(Yd_b, "fro")))
        stripped = {k: v for k, v in rge_b.items() if k not in ("Yu_Z", "Yd_Z")}
        return {
            "n_params": 9, "n_observables": 10, "params": par_b,
            "min_eig_Yu_MP": float(eu_b[0]), "min_eig_Yd_MP": float(ed_b[0]),
            "R_u_MP": float(eu_b[0] * eu_b[2] / (eu_b[1] ** 2)),
            "R_d_MP": float(ed_b[0] * ed_b[2] / (ed_b[1] ** 2)),
            "rel_comm_Yu_Yd": rel_comm,
            **stripped,
        }

    bench_mm = summarize_bench(Yu_mm, Yd_mm, par_mm, rge_mm)
    bench_l2 = summarize_bench(Yu_l2, Yd_l2, par_l2, rge_l2)
    assert bench_mm["max_abs_rel_err_10obs_pct"] < 1.23
    assert bench_l2["max_abs_rel_err_10obs_pct"] < 1.89

    print(f"  [Primary 9p Minimax] alpha={par_mm['alpha']:.6f} (f_quad={par_mm['f_quad']:.3%}), "
          f"max10={bench_mm['max_abs_rel_err_10obs_pct']:.2f}%, |J|={bench_mm['ckm_MZ']['J']:.3e}, "
          f"delta={bench_mm['ckm_MZ']['delta_rad']:.4f} rad, |V_td|={bench_mm['ckm_MZ']['Vtd']:.5f}, "
          f"theta(M_P)={bench_mm['theta_MP_rad']:+.2e}, theta(M_Z)={bench_mm['theta_MZ_rad']:+.2e}")
    print(f"  [Primary 9p L2]      alpha={par_l2['alpha']:.6f} (f_quad={par_l2['f_quad']:.3%}), "
          f"max10={bench_l2['max_abs_rel_err_10obs_pct']:.2f}%, |J|={bench_l2['ckm_MZ']['J']:.3e}, "
          f"delta={bench_l2['ckm_MZ']['delta_rad']:.4f} rad, |V_td|={bench_l2['ckm_MZ']['Vtd']:.5f}, "
          f"theta(M_P)={bench_l2['theta_MP_rad']:+.2e}, theta(M_Z)={bench_l2['theta_MZ_rad']:+.2e}")

    # --- Compact Pareto minimality verification (k = 6 to 9, 2-loop M_P -> M_Z) ---
    def eval_pareto_point(tu, td, th1, th2, ph2, wd, cu, alpha=3.0, su_s=1.0, sd_s=1.0):
        Yu_r = gksl_3x3_alpha(2.0 * tu, alpha, 0.0, 0.0)
        if cu > 0.0:
            Yu_r = Yu_r + cu * gksl_3x3_alpha(2.0 * tu, alpha, th2, ph2)
        Yd_r = gksl_3x3_alpha(2.0 * td, alpha, th1, 0.0) + wd * gksl_3x3_alpha(2.0 * td, alpha, th2, ph2)
        Yu_r = 0.5 * (Yu_r + Yu_r.conj().T)
        Yd_r = 0.5 * (Yd_r + Yd_r.conj().T)
        Yu_p = (float(su_P[2]) * su_s / float(np.max(np.linalg.eigvalsh(Yu_r)))) * Yu_r
        Yd_p = (float(sd_P[2]) * sd_s / float(np.max(np.linalg.eigvalsh(Yd_r)))) * Yd_r
        assert float(np.min(np.linalg.eigvalsh(Yu_p))) > 0.0 and float(np.min(np.linalg.eigvalsh(Yd_p))) > 0.0
        assert extract_ckm_and_masses(Yu_p, Yd_p)["J_signed"] > 0.0
        rge_p = run_sm_2loop_down_MP_to_MZ(scal_P, Yu_p, Yd_p, Ye_P, n_steps=3000, sample_every=3000)
        assert abs(rge_p["theta_MP_rad"]) < 1e-14 and abs(rge_p["theta_MZ_rad"]) < 1e-13
        return {
            "max_err_10obs_pct": rge_p["max_abs_rel_err_10obs_pct"],
            "theta_MP_rad": rge_p["theta_MP_rad"],
            "theta_MZ_rad": rge_p["theta_MZ_rad"],
            "alpha": alpha, "c_u": cu,
        }

    pareto_summary = {
        "9p_dipole_Q9_l2": eval_pareto_point(0.001615703094839109, 0.005481874694935149, 0.06204752741765316,
                                             1.1123991673261602, -1.3727454583979846, 0.02564112943843565,
                                             1.5178705653671237e-05, 3.0),
        "9p_dipole_Q9_minimax": eval_pareto_point(0.0016155283225186, 0.0054440782566224, 0.0614246903791450,
                                                  1.1138213232098155, -1.3695607119806485, 0.0254101677716047,
                                                  1.4802523702608714e-05, 3.0, 1.0, 0.9999999963383301),
        "8p_theta2_pi3_minimax": eval_pareto_point(0.0016461578328241, 0.0057911296062090, 0.0629516674779745,
                                                   PI / 3.0, -1.4343621303519025, 0.0288683156316919,
                                                   2.230561556371509e-05, 3.0, 1.0, 0.9999992792502915),
        "8p_cu0_dipole_minimax": eval_pareto_point(0.0017293836497784, 0.0054481893642005, 0.0605856837898061,
                                                   1.1001598086235620, -1.4182600658893043, 0.0255811668106091,
                                                   0.0, 3.0, 1.0, 1.0),
        "8p_theta2_icosa_minimax": eval_pareto_point(0.0016325248431991, 0.0054941365968271, 0.0613671880716948,
                                                     math.acos(1.0 / math.sqrt(5.0)), -1.3876098180456125,
                                                     0.0255824106473153, 1.4223658263999859e-05, 3.0, 1.0, 1.0),
        "7p_cu0_theta2_pi3_minimax": eval_pareto_point(0.0017293836497784, 0.0058311679581398, 0.0595379210828883,
                                                       PI / 3.0, -1.4045324355511117, 0.0286740558615983,
                                                       0.0, 3.0, 1.0, 1.0),
        "6p_cu0_phi2_pi2_theta2_pi3_minimax": eval_pareto_point(0.0016574529483058, 0.0047641960050798, 0.0558173111347328,
                                                                PI / 3.0, -0.5 * PI, 0.0306620760730080,
                                                                0.0, 3.0, 1.0639509590596588, 1.069218891832094),
    }
    assert pareto_summary["9p_dipole_Q9_l2"]["max_err_10obs_pct"] < 1.98
    assert pareto_summary["9p_dipole_Q9_minimax"]["max_err_10obs_pct"] < 1.26
    assert abs(pareto_summary["8p_theta2_pi3_minimax"]["max_err_10obs_pct"] - 6.55) < 0.02
    assert abs(pareto_summary["8p_cu0_dipole_minimax"]["max_err_10obs_pct"] - 6.82) < 0.02
    assert abs(pareto_summary["7p_cu0_theta2_pi3_minimax"]["max_err_10obs_pct"] - 6.82) < 0.02
    assert abs(pareto_summary["6p_cu0_phi2_pi2_theta2_pi3_minimax"]["max_err_10obs_pct"] - 14.41) < 0.05

    print(f"  Floors: Lindblad in (1/2, 1) (id err={max_id_err:.2e}, 5k mix min={min_R_lind_mix:.5f}); "
          f"monotone >= 1/3 (min={min_R_monotone:.5f}); hemi >= 1/4 (min={min_R_hemi:.5f}); x^24={R_x24:.5f}")
    print(f"  Unified moments: Var err={max_var_id_err:.2e}, Khintchine err={max_khin_err:.2e}, "
          f"mono/Lind fac errs={mono_fac_err:.2e}/{lind_fac_err:.2e}, weakened hemi R={R_wh:.4f}")
    print(f"  Dipole selection: y_u/y_c(M_P)={yu_over_yc_MP:.5f} -> alpha >= {alpha_min_up:.4f} (f_quad <= {f_quad_max_up:.3%}); "
          f"single-axis down hit alpha={single_d_alpha['alpha']:.4f}")
    print(f"  Pareto (2L M_Z): 9p-dipole(L2/mm)={pareto_summary['9p_dipole_Q9_l2']['max_err_10obs_pct']:.2f}%/"
          f"{pareto_summary['9p_dipole_Q9_minimax']['max_err_10obs_pct']:.2f}%, "
          f"8p(th2=pi/3)={pareto_summary['8p_theta2_pi3_minimax']['max_err_10obs_pct']:.2f}%, "
          f"7p={pareto_summary['7p_cu0_theta2_pi3_minimax']['max_err_10obs_pct']:.2f}%, "
          f"6p={pareto_summary['6p_cu0_phi2_pi2_theta2_pi3_minimax']['max_err_10obs_pct']:.2f}%")

    return {
        "R_obs_MZ": R_obs_MZ, "R_obs_MP": R_obs_MP,
        "R_lind_identity_max_err": max_id_err,
        "R_lind_curve_t": [float(t) for t in t_scan],
        "R_lind_curve_x": [float(2.0 * t) for t in t_scan],
        "R_lind_curve_val": R_lind_vals,
        "min_R_5000_lindblad_mixtures": min_R_lind_mix,
        "min_R_10000_monotone_polar": min_R_monotone,
        "min_R_2000_hemisphere": min_R_hemi,
        "antipodal_x24_R": R_x24,
        "unified_legendre_moments": {
            "max_eig_moment_err": max_eig_mom_err,
            "max_variance_identity_err": max_var_id_err,
            "max_quadratic_identity_err": max_quad_id_err,
            "monotone_factorization_err": mono_fac_err,
            "lindblad_factorization_err": lind_fac_err,
            "khintchine_identity_err": max_khin_err,
            "weakened_hemisphere_example": {"m1": m1_wh, "m2": m2_wh, "R": R_wh},
            "north_pole_curvature_law": curv_law,
        },
        "dipole_edge_selection": {
            "yu_over_yc_MP": yu_over_yc_MP,
            "alpha_lower_bound_up": alpha_min_up,
            "f_quad_rate_max_up": f_quad_max_up,
            "single_axis_up_fit": single_u_alpha,
            "single_axis_down_fit": single_d_alpha,
        },
        "benchmark_9p_minimax": bench_mm,
        "benchmark_9p_l2": bench_l2,
        "pareto_summary": pareto_summary,
        "scal_MP": [float(x) for x in scal_P],
        "_internal": {
            "scal_P": scal_P, "Yu_main": Yu_mm, "Yd_main": Yd_mm, "Ye_P": Ye_P,
        },
    }


# ==============================================================================
# PART 4: ADVERSARIAL FAILURE BOUNDARIES & EXACT BREAKING THRESHOLDS
# ==============================================================================

def verify_part4_breaking_thresholds(Yu_bench, Yd_bench):
    print("\n=== PART 4: Symmetry-Breaking Thresholds & Scaling Laws ===")
    eps_grid = [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1]

    # (4a) Single-Higgs VEV phase cancellation vs 2HDM relative phase bleed
    phi_sweep = np.linspace(0.0, 2.0 * PI, 36, endpoint=False)
    single_higgs_drift = 0.0
    for phi_H in phi_sweep:
        Mu_H = (V_H * np.exp(-1.0j * phi_H)) * Yu_bench
        Md_H = (V_H * np.exp(+1.0j * phi_H)) * Yd_bench
        single_higgs_drift = max(single_higgs_drift, abs(float(np.angle(np.linalg.det(Mu_H) * np.linalg.det(Md_H)))))
    assert single_higgs_drift < 1e-15

    bare_phase_rows = {}
    for eps in eps_grid:
        th = abs(float(np.angle(np.linalg.det(np.exp(1.0j * eps) * Yu_bench) * np.linalg.det(Yd_bench))))
        assert abs(th - 3.0 * eps) < 1e-14
        bare_phase_rows[str(eps)] = th

    # H3 conjugation audit: arg(y_0u y_0d) = 0 (mod 2pi/3)
    h3_audit_rows = {}
    for alpha_p in [0.1, 0.25, 0.4]:
        th_eq = float(np.angle(np.linalg.det(np.exp(1.0j * alpha_p) * Yu_bench) * np.linalg.det(np.exp(1.0j * alpha_p) * Yd_bench)))
        th_op = float(np.angle(np.linalg.det(np.exp(1.0j * alpha_p) * Yu_bench) * np.linalg.det(np.exp(-1.0j * alpha_p) * Yd_bench)))
        assert abs(th_eq - 6.0 * alpha_p) < 1e-13
        assert abs(th_op) < 1e-13
        h3_audit_rows[str(alpha_p)] = {"equal_phase_theta_rad": th_eq, "opposite_phase_theta_rad": th_op}
    th_z3 = abs(float(np.angle(np.linalg.det(np.exp(2.0j * PI / 3.0) * Yu_bench) * np.linalg.det(Yd_bench))))
    th_neg_sign = abs(float(np.angle(np.linalg.det(-1.0 * Yu_bench) * np.linalg.det(Yd_bench))))
    assert th_z3 < 1e-13 and abs(th_neg_sign - PI) < 1e-13

    xi_demo = 0.86
    theta_2hdm_demo = abs(float(np.angle(np.linalg.det(np.exp(1.0j * xi_demo) * Yu_bench) * np.linalg.det(Yd_bench))))
    assert abs(theta_2hdm_demo - 3.0 * xi_demo) < 1e-14

    # (4b) Direct 3x3 perturbations: unitary SU(2) twist vs additive anti-Hermitian smudge
    m_vec = np.array([0.61, -0.53, 0.58906706])
    m_vec /= np.linalg.norm(m_vec)
    M_su2 = m_vec[0] * K1X + m_vec[1] * K1Y + m_vec[2] * K1Z
    su2_unitary_twist_max = max(
        abs(float(np.angle(np.linalg.det(np.dot(expm_antiherm_from_herm(M_su2, e), Yu_bench)) * np.linalg.det(Yd_bench))))
        for e in eps_grid
    )
    assert su2_unitary_twist_max < 1e-14

    y0u = float(np.max(np.linalg.eigvalsh(Yu_bench)))
    ah_3x3_rows = {}
    for e in [1e-16, 1e-14, 1e-12, 1e-10, 1e-8]:
        Yu_p = Yu_bench + 1.0j * e * y0u * M_su2
        ah_3x3_rows[str(e)] = abs(float(np.angle(np.linalg.det(Yu_p) * np.linalg.det(Yd_bench))))
    amp_factor_ah = ah_3x3_rows["1e-12"] / 1e-12
    eps_ah_bound = 1e-10 / amp_factor_ah
    ah_z_amp = abs(float(np.angle(np.linalg.det(Yu_bench + 1.0j * 1e-12 * y0u * K1Z) * np.linalg.det(Yd_bench)))) / 1e-12
    eps_ah_z_bound = 1e-10 / ah_z_amp

    # Asymmetric left-vs-right potential at j = 4
    j4 = 4.0
    n4 = 9
    L4x, L4y, L4z = su2_reps(j4)
    I4 = np.eye(n4, dtype=np.complex128)
    Delta4 = sum(np.dot((np.kron(L, I4) - np.kron(I4, L.T)).conj().T, (np.kron(L, I4) - np.kron(I4, L.T))) for L in (L4x, L4y, L4z))
    rng_a = np.random.default_rng(7)
    V4 = np.zeros((n4, n4), dtype=np.complex128)
    for _ in range(3):
        nv = rng_a.normal(0.0, 1.0, 3); nv /= np.linalg.norm(nv)
        V4 += rng_a.uniform(-3.0, -0.5) * expm_herm((rng_a.uniform(1.0, 4.0) / j4) * (nv[0] * L4x + nv[1] * L4y + nv[2] * L4z))
    V4 = 0.5 * (V4 + V4.conj().T)
    lmul4 = np.kron(V4, I4)
    rmul4 = np.kron(I4, V4.T)
    asym_pot_rows = {}
    for e in eps_grid + [1.0]:
        H_a = Delta4 + 0.5 * (1.0 + e) * lmul4 + 0.5 * (1.0 - e) * rmul4
        _, evecs_a = np.linalg.eigh(0.5 * (H_a + H_a.conj().T))
        gs_a = evecs_a[:, 0].reshape(n4, n4)
        gs_a *= np.exp(-1.0j * np.angle(np.trace(gs_a)))
        asym_pot_rows[str(e)] = {
            "herm_err": float(np.linalg.norm(gs_a - gs_a.conj().T) / np.linalg.norm(gs_a)),
            "abs_arg_det": abs(float(np.angle(np.linalg.det(gs_a)))),
        }

    # (4c) Pre-projected magnetic twist & L x R bleed across j_L in {8, 16, 32, 64}
    n_Q = np.array([0.0, 0.0, 1.0])
    n_u = np.array([0.45, 0.25, -0.85732141]); n_u /= np.linalg.norm(n_u)
    n_d = np.array([-0.55, 0.62, -0.55955339]); n_d /= np.linalg.norm(n_d)
    n_bleed_u = np.array([0.72, -0.48, 0.50119856]); n_bleed_u /= np.linalg.norm(n_bleed_u)
    n_bleed_Q = np.array([-0.38, -0.76, 0.52725705]); n_bleed_Q /= np.linalg.norm(n_bleed_Q)

    by_jL = {}
    for j_L in [8.0, 16.0, 32.0, 64.0]:
        _, _, _, Vg4 = build_fuzzy_s2_monopole_zero_modes(j_L, 3)
        j_R = j_L + 1.5
        nL, nR = int(round(2 * j_L + 1)), int(round(2 * j_R + 1))
        Lx, Ly, Lz = su2_reps(j_L)
        Rx, Ry, Rz = su2_reps(j_R)
        Rtx, Rty, Rtz = -Rx.T, -Ry.T, -Rz.T
        IL, IR = np.eye(nL, dtype=np.complex128), np.eye(nR, dtype=np.complex128)

        def apply_LR(ML, MR, psi4):
            return np.einsum("rc,acsp->arsp", MR, np.einsum("ab,brsp->arsp", ML, psi4))

        def inner3(pA, pB):
            return np.einsum("arsp,arsq->pq", pA.conj(), pB)

        def eval_theta(pQ, pu, pd):
            GQ, Gu, Gd = inner3(pQ, pQ), inner3(pu, pu), inner3(pd, pd)
            Mu, Md = inner3(pQ, pu), inner3(pQ, pd)
            Yu = mm(herm_inv_sqrt(GQ), Mu, herm_inv_sqrt(Gu))
            Yd = mm(herm_inv_sqrt(GQ), Md, herm_inv_sqrt(Gd))
            return abs(float(np.angle(np.linalg.det(Yu) * np.linalg.det(Yd))))

        def boost_op(eta, nv, gens, j_spin):
            M = expm_herm((eta / j_spin) * (nv[0] * gens[0] + nv[1] * gens[1] + nv[2] * gens[2]))
            return M / float(np.max(np.linalg.eigvalsh(0.5 * (M + M.conj().T))))

        BL = boost_op(4.0, n_Q, (Lx, Ly, Lz), j_L)
        BRu = boost_op(4.0, n_u, (Rtx, Rty, Rtz), j_R)
        BRd = boost_op(4.0, n_d, (Rtx, Rty, Rtz), j_R)
        BL_bleed = boost_op(3.5, n_bleed_u, (Lx, Ly, Lz), j_L)
        BR_bleed = boost_op(3.5, n_bleed_Q, (Rtx, Rty, Rtz), j_R)

        pQ0 = apply_LR(BL, IR, Vg4)
        pu0 = apply_LR(IL, BRu, Vg4)
        pd0 = apply_LR(IL, BRd, Vg4)
        if abs(j_L - 8.0) < 1e-9:
            s1_c = np.array([[0, 1], [1, 0]], dtype=np.complex128)
            s2_c = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
            s3_c = np.array([[1, 0], [0, -1]], dtype=np.complex128)
            GL_v = 0.5 * Vg4.copy()
            GR_v = 0.5 * Vg4.copy()
            for La, Rta, sa in [(Lx, Rtx, s1_c), (Ly, Rty, s2_c), (Lz, Rtz, s3_c)]:
                GL_v += np.einsum("st,ab,brtp->arsp", sa, La, Vg4)
                GR_v += np.einsum("st,rc,actp->arsp", sa, Rta, Vg4)
            D_vg4 = (j_L + 0.5) * (GL_v / (j_L + 0.5) + GR_v / (j_R + 0.5))
            assert float(np.max(np.abs(D_vg4))) < 1e-12
        th_base = eval_theta(pQ0, pu0, pd0)
        assert th_base < 1e-13

        Q2_R = np.dot(0.7 * Rtx - 0.7 * Rtz, 0.7 * Rtx - 0.7 * Rtz) / (j_R ** 2)
        O3_R = (mm(Rtx, Rty, Rtz) + mm(Rtz, Rty, Rtx)) / (j_R ** 3)
        BRu_mp = expm_herm((4.0 / j_R) * (n_u[0] * Rtx + n_u[1] * Rty + n_u[2] * Rtz) + 0.8 * Q2_R + 0.6 * O3_R)
        BRu_mp /= float(np.max(np.linalg.eigvalsh(0.5 * (BRu_mp + BRu_mp.conj().T))))
        th_mp = eval_theta(pQ0, apply_LR(IL, BRu_mp, Vg4), pd0)
        assert th_mp < 1e-13

        mag_gen = (m_vec[0] * Rtx + m_vec[1] * Rty + m_vec[2] * Rtz) / j_R
        mag_vals = {str(e): eval_theta(pQ0, apply_LR(IL, np.dot(expm_antiherm_from_herm(mag_gen, e), BRu), Vg4), pd0) for e in eps_grid}

        pu_bleed = apply_LR(BL_bleed, IR, Vg4)
        pQ_bleed = apply_LR(IL, BR_bleed, Vg4)
        bleed_u = {str(e): eval_theta(pQ0, pu0 + e * pu_bleed, pd0) for e in eps_grid}
        bleed_Q = {str(e): eval_theta(pQ0 + e * pQ_bleed, pu0, pd0) for e in eps_grid}

        by_jL[str(int(j_L))] = {
            "baseline_theta": th_base,
            "higher_multipole_hermitian": th_mp,
            "magnetic_twist": mag_vals,
            "bleed_uR_to_L": bleed_u,
            "bleed_QL_to_R": bleed_Q,
        }

    scaling = {}
    for key in ("magnetic_twist", "bleed_uR_to_L", "bleed_QL_to_R"):
        p_eps = math.log(by_jL["32"][key]["0.0001"] / by_jL["32"][key]["1e-06"]) / math.log(100.0)
        q_jL = -math.log(by_jL["64"][key]["0.0001"] / by_jL["16"][key]["0.0001"]) / math.log(4.0)
        c64 = by_jL["64"][key]["0.0001"] / (1e-4 ** p_eps)
        A_prefactor = by_jL["64"][key]["0.0001"] / ((1e-4 ** p_eps) * (64.0 ** (-q_jL)))
        assert abs(A_prefactor * (1e-4 ** p_eps) * (64.0 ** (-q_jL)) - by_jL["64"][key]["0.0001"]) < 1e-15
        eps_bound_64 = (1e-10 / c64) ** (1.0 / p_eps)
        scaling[key] = {
            "A_prefactor": A_prefactor,
            "p_eps": p_eps, "q_jL": q_jL,
            "theta_j8_eps1e-4": by_jL["8"][key]["0.0001"],
            "theta_j64_eps1e-4": by_jL["64"][key]["0.0001"],
            "eps_max_j64": eps_bound_64,
            "eps_over_jL_bound": eps_bound_64 / 64.0,
        }

    print(f"  Single-Higgs VEV phase sweep [0,2pi): max |theta_q| = {single_higgs_drift:.2e} rad (2HDM xi=0.86 -> {theta_2hdm_demo:.3f} rad)")
    print(f"  H3 audit (alpha=0.25): eq -> {h3_audit_rows['0.25']['equal_phase_theta_rad']:+.6f} rad; "
          f"opp -> {h3_audit_rows['0.25']['opposite_phase_theta_rad']:+.2e} rad; Z_3 -> {th_z3:.2e}; opp sign -> {th_neg_sign:.6f} rad")
    print(f"  3x3 SU(2) twist max |theta_q| = {su2_unitary_twist_max:.2e}; anti-Herm amp = {amp_factor_ah:.2e} "
          f"(bound < {eps_ah_bound:.2e}; z-axis amp = {ah_z_amp:.2e}, bound < {eps_ah_z_bound:.2e})")
    print(f"  Bimodule: mag {scaling['magnetic_twist']['A_prefactor']:.2f} eps^{scaling['magnetic_twist']['p_eps']:.2f} j_L^-{scaling['magnetic_twist']['q_jL']:.2f} (< {scaling['magnetic_twist']['eps_max_j64']:.2e}); "
          f"u_R->L < {scaling['bleed_uR_to_L']['eps_over_jL_bound']:.2e}; Q_L->R < {scaling['bleed_QL_to_R']['eps_over_jL_bound']:.2e}")

    return {
        "single_higgs_phase_sweep_max_rad": single_higgs_drift,
        "bare_relative_phase_rows": bare_phase_rows,
        "bare_relative_phase_bound_rad": 1e-10 / 3.0,
        "h3_conjugation_audit": {
            "by_alpha": h3_audit_rows,
            "z3_shift_theta_rad": th_z3,
            "real_opposite_sign_theta_rad": th_neg_sign,
            "correct_condition": "arg(y_{0u} y_{0d}) = 0 (mod 2pi/3)",
        },
        "two_hdm_xi086_theta_rad": theta_2hdm_demo,
        "su2_3x3_unitary_twist_max_rad": su2_unitary_twist_max,
        "additive_antiherm_3x3_rows": ah_3x3_rows,
        "additive_antiherm_amp_factor": amp_factor_ah,
        "additive_antiherm_eps_bound": eps_ah_bound,
        "additive_antiherm_z_amp_factor": ah_z_amp,
        "additive_antiherm_z_eps_bound": eps_ah_z_bound,
        "asymmetric_potential_j4_rows": asym_pot_rows,
        "bimodule_by_jL": by_jL,
        "bimodule_scaling": scaling,
    }


# ==============================================================================
# PART 5: TWO-LOOP SM + TYPE-I SEESAW RGE STABILITY & RADIATIVE CEILINGS
# ==============================================================================

def compute_I4_inv(HN, MR):
    """U(3)_{N_R} and S_3 basis-invariant CP-odd logarithmic seesaw trace."""
    M_eigs, U_R = takagi_3x3(MR)
    H_hat = mm(U_R.T, HN, U_R.conj())
    val = 0.0
    for i in range(3):
        for j in range(3):
            if i == j or M_eigs[i] <= 0.0 or M_eigs[j] <= 0.0:
                continue
            val += (
                float(np.imag(H_hat[i, j] ** 2))
                * (M_eigs[i] * M_eigs[j] / (M_eigs[i] ** 2 + M_eigs[j] ** 2))
                * math.log((M_eigs[j] / M_eigs[i]) ** 2)
            )
    return 0.5 * val


def verify_part5_two_loop_rge_and_seesaw(internal_q):
    print("\n=== PART 5: Two-Loop SM + Type-I Seesaw RGE Stability & Higher-Loop Budget ===")
    rge_unit = verify_2loop_pure_top_unit_test()
    print(f"  Buttazzo et al. 2-loop pure-top unit test: err(beta_yt)={rge_unit['err_beta_yt']:.2e}, err(beta_lam)={rge_unit['err_beta_lam']:.2e}")

    scal_P = internal_q["scal_P"]
    Yu_P = internal_q["Yu_main"]
    Yd_P = internal_q["Yd_main"]
    Ye_P = internal_q["Ye_P"]

    # Generic hierarchical complex Type-I seesaw benchmark with O(1) CP phases & oscillation-scale m_nu
    Y_nu_fl = 0.45 * lindblad_3x3_closed(0.034, 0.0, 0.0, unit_max=True)
    M1_sym = lindblad_3x3_closed(0.006, 0.08, 0.0, unit_max=True)
    M2_sym = lindblad_3x3_closed(0.008, 0.30, 1.50, unit_max=True)
    M_R_raw = 0.5 * (M1_sym + M1_sym.T) + 0.25j * 0.5 * (M2_sym + M2_sym.T)
    M_R_raw /= float(np.max(np.linalg.svd(M_R_raw, compute_uv=False)))
    M_R = 1.4e14 * M_R_raw
    M_eigs, U_R = takagi_3x3(M_R)
    M1, M2, M3 = [float(m) for m in M_eigs]
    Y_nu_mass = np.dot(Y_nu_fl, U_R.conj())
    M_nu_eV = 1.0e9 * (V_H ** 2) * mm(Y_nu_mass, np.diag(1.0 / M_eigs), Y_nu_mass.T)
    m_nu_eV, _ = takagi_3x3(M_nu_eV)

    y_init = pack_sm_state(scal_P, Yu_P, Yd_P, Ye_P, Y_nu_mass)
    dy_init = sm_seesaw_2loop_rhs(math.log(M_P), y_init, n_nu_active=3)
    _, dYu0, dYd0, _, _ = unpack_sm_state(dy_init)
    dtheta_dt_seesaw_MP = float(np.imag(np.trace(np.dot(np.linalg.inv(Yu_P), dYu0) + np.dot(np.linalg.inv(Yd_P), dYd0))))
    assert abs(dtheta_dt_seesaw_MP) < 1e-14

    t1, Y1 = rk4_integrate_grid(lambda t, y: sm_seesaw_2loop_rhs(t, y, 3), math.log(M_P), math.log(M3), y_init, n_steps=800, sample_every=40)
    sc1, Yu1, Yd1, Ye1, Yn1 = unpack_sm_state(Y1[:, -1])
    dZH3 = -0.5 * L1 * float(np.real(np.vdot(Yn1[:, 2], Yn1[:, 2])))
    f3 = 1.0 - 0.5 * dZH3
    Yu1, Yd1, Ye1, Yn1 = f3 * Yu1, f3 * Yd1, f3 * Ye1, f3 * Yn1
    Yn1[:, 2] = 0.0

    t2, Y2 = rk4_integrate_grid(lambda t, y: sm_seesaw_2loop_rhs(t, y, 2), math.log(M3), math.log(M2), pack_sm_state(sc1, Yu1, Yd1, Ye1, Yn1), n_steps=400, sample_every=40)
    sc2, Yu2, Yd2, Ye2, Yn2 = unpack_sm_state(Y2[:, -1])
    dZH2 = -0.5 * L1 * float(np.real(np.vdot(Yn2[:, 1], Yn2[:, 1])))
    f2 = 1.0 - 0.5 * dZH2
    Yu2, Yd2, Ye2, Yn2 = f2 * Yu2, f2 * Yd2, f2 * Ye2, f2 * Yn2
    Yn2[:, 1] = 0.0

    t3, Y3 = rk4_integrate_grid(lambda t, y: sm_seesaw_2loop_rhs(t, y, 1), math.log(M2), math.log(M1), pack_sm_state(sc2, Yu2, Yd2, Ye2, Yn2), n_steps=400, sample_every=40)
    sc3, Yu3, Yd3, Ye3, Yn3 = unpack_sm_state(Y3[:, -1])
    dZH1 = -0.5 * L1 * float(np.real(np.vdot(Yn3[:, 0], Yn3[:, 0])))
    f1 = 1.0 - 0.5 * dZH1
    Yu3, Yd3, Ye3 = f1 * Yu3, f1 * Yd3, f1 * Ye3
    Yn3[:, 0] = 0.0

    t4, Y4 = rk4_integrate_grid(lambda t, y: sm_seesaw_2loop_rhs(t, y, 0), math.log(M1), math.log(M_Z), pack_sm_state(sc3, Yu3, Yd3, Ye3, Yn3), n_steps=1600, sample_every=40)
    _, Yu_sZ, Yd_sZ, _, _ = unpack_sm_state(Y4[:, -1])
    th_sMP = float(np.angle(np.linalg.det(Yu_P) * np.linalg.det(Yd_P)))
    th_sMZ = float(np.angle(np.linalg.det(Yu_sZ) * np.linalg.det(Yd_sZ)))
    assert abs(th_sMZ) < 1e-14

    seesaw_traj = {"log10_mu": [], "abs_theta_q": [], "yt": [], "yb": [], "J_CKM": [], "ynu_max": []}
    for seg_t, seg_Y, n_act in [(t1, Y1, 3), (t2, Y2, 2), (t3, Y3, 1), (t4, Y4, 0)]:
        for k in range(seg_Y.shape[1]):
            _, Yuk, Ydk, _, Ynk = unpack_sm_state(seg_Y[:, k])
            inf_k = extract_ckm_and_masses(Yuk, Ydk)
            th_k = abs(float(np.angle(np.linalg.det(Yuk) * np.linalg.det(Ydk))))
            yn_m = float(np.max(np.linalg.svd(Ynk[:, :n_act], compute_uv=False))) if n_act > 0 else 0.0
            seesaw_traj["log10_mu"].append(float(seg_t[k] / math.log(10.0)))
            seesaw_traj["abs_theta_q"].append(th_k)
            seesaw_traj["yt"].append(float(inf_k["su"][2]))
            seesaw_traj["yb"].append(float(inf_k["sd"][2]))
            seesaw_traj["J_CKM"].append(float(inf_k["J"]))
            seesaw_traj["ynu_max"].append(yn_m)

    rng_u = np.random.default_rng(999)
    Yt = rng_u.normal(0.0, 1.0, (3, 3)) + 1.0j * rng_u.normal(0.0, 1.0, (3, 3))
    HN_t = np.dot(Yt.conj().T, Yt)
    MR_t = rng_u.normal(0.0, 1.0, (3, 3)) + 1.0j * rng_u.normal(0.0, 1.0, (3, 3))
    MR_t = 0.5 * (MR_t + MR_t.T)
    ref_I4 = compute_I4_inv(HN_t, MR_t)
    max_haar_err = 0.0
    for _ in range(50):
        Z = rng_u.normal(0.0, 1.0, (3, 3)) + 1.0j * rng_u.normal(0.0, 1.0, (3, 3))
        Q, R = np.linalg.qr(Z)
        Q = Q * (np.diag(R) / np.abs(np.diag(R)))[None, :]
        max_haar_err = max(max_haar_err, abs(compute_I4_inv(mm(Q.conj().T, HN_t, Q), mm(Q.T, MR_t, Q)) - ref_I4))
    max_s3_err = max(
        abs(compute_I4_inv(mm(np.eye(3)[:, list(p)].T, HN_t, np.eye(3)[:, list(p)]),
                           mm(np.eye(3)[:, list(p)].T, MR_t, np.eye(3)[:, list(p)])) - ref_I4)
        for p in itertools.permutations([0, 1, 2])
    )
    assert max_haar_err < 1e-12 and max_s3_err < 1e-12

    HN_fl = np.dot(Y_nu_fl.conj().T, Y_nu_fl)
    I4_bench = compute_I4_inv(HN_fl, M_R)
    g1_R = math.sqrt(4.0 * PI / 38.0)
    gp2_R = 0.6 * g1_R ** 2
    yt2_R = 0.48 ** 2

    ceil_3loop_raw = (L1 ** 3) * abs(I4_bench)
    ceil_3loop_yt2 = (L1 ** 3) * yt2_R * abs(I4_bench)
    est_4loop_gp2 = (L1 ** 4) * gp2_R * abs(I4_bench)
    dim6_equiv = (L1 ** 2) * abs(I4_bench) * ((V_EW / M1) ** 2)

    HuZ, HdZ = np.dot(Yu_sZ, Yu_sZ.conj().T), np.dot(Yd_sZ, Yd_sZ.conj().T)
    I_jarl_Z = float(np.imag(np.trace(mm(HuZ, HuZ, HdZ, HuZ, HdZ, HdZ))))
    eg_7loop_Z = (0.118 / PI) * (L1 ** 6) * abs(I_jarl_Z) * math.log(M_P / M_Z)

    assert ceil_3loop_raw < 1e-10 and est_4loop_gp2 < 1e-13

    r_grid = np.geomspace(1e-3, 0.99, 80)
    K_grid = [(float(r) / (1.0 + float(r) ** 2)) * math.log(1.0 / (float(r) ** 2)) for r in r_grid]
    r_peak = 0.3013
    for _ in range(15):
        f_r = (1.0 - r_peak ** 2) * (-math.log(r_peak)) - (1.0 + r_peak ** 2)
        df_r = -2.0 * r_peak * (-math.log(r_peak)) - (1.0 - r_peak ** 2) / r_peak - 2.0 * r_peak
        r_peak -= f_r / df_r
    K_peak = (r_peak / (1.0 + r_peak ** 2)) * math.log(1.0 / (r_peak ** 2))
    stress_scan = {}
    for label, ynu_v, mix_f in [
        ("hier_ynu045_mix007", 0.45, 0.07),
        ("large_mix_ynu045_mix050", 0.45, 0.50),
        ("large_mix_ynu100_mix050", 1.00, 0.50),
        ("large_mix_ynu150_mix050", 1.50, 0.50),
    ]:
        im_sq = ((ynu_v ** 2) * mix_f) ** 2
        stress_scan[label] = {
            "y_nu3": ynu_v, "mix_frac": mix_f,
            "ceil_3loop_at_r_peak": (L1 ** 3) * im_sq * K_peak,
            "est_4loop_at_r_peak": (L1 ** 4) * gp2_R * im_sq * K_peak,
            "ceil_3loop_curve": [(L1 ** 3) * im_sq * Kv for Kv in K_grid],
            "est_4loop_curve": [(L1 ** 4) * gp2_R * im_sq * Kv for Kv in K_grid],
        }

    dn_factor = 2.4e-16
    print(f"  Seesaw benchmark: M_N = ({M1:.2e}, {M2:.2e}, {M3:.2e}) GeV, m_nu = {[round(float(x), 4) for x in m_nu_eV]} eV")
    print(f"  2-loop d(theta)/dt|_MP = {dtheta_dt_seesaw_MP:+.2e}, theta(M_Z) = {th_sMZ:+.2e} rad, r_peak = {r_peak:.6f}, K_peak = {K_peak:.6f}")
    print(f"  I4_inv = {I4_bench:+.3e} (Haar err={max_haar_err:.2e}): 3-loop NDA = {ceil_3loop_raw:.2e} (yt2: {ceil_3loop_yt2:.2e}), "
          f"4-loop NDA = {est_4loop_gp2:.2e}, dim-6 = {dim6_equiv:.2e}, EG7 = {eg_7loop_Z:.2e} rad")

    return {
        "rge_2loop_unit_test": rge_unit,
        "seesaw_benchmark": {
            "M_eigs_GeV": [M1, M2, M3],
            "m_nu_eV": [float(x) for x in m_nu_eV],
            "y_nu3": 0.45,
            "dtheta_dt_2loop_MP": dtheta_dt_seesaw_MP,
            "theta_MP_rad": th_sMP,
            "theta_MZ_rad": th_sMZ,
            "delta_theta_2loop_rad": th_sMZ - th_sMP,
            "I4_inv": I4_bench,
            "haar_U3_err": max_haar_err,
            "S3_perm_err": max_s3_err,
            "ceil_3loop_raw_rad": ceil_3loop_raw,
            "ceil_3loop_yt2_rad": ceil_3loop_yt2,
            "est_4loop_gp2_rad": est_4loop_gp2,
            "dim6_theta_equiv_rad": dim6_equiv,
            "ellis_gaillard_7loop_rad": eg_7loop_Z,
            "dn_3loop_raw_ecm": dn_factor * ceil_3loop_raw,
            "dn_3loop_yt2_ecm": dn_factor * ceil_3loop_yt2,
            "dn_4loop_gp2_ecm": dn_factor * est_4loop_gp2,
        },
        "seesaw_traj": seesaw_traj,
        "r_peak": r_peak, "K_peak": K_peak,
        "r_grid": [float(r) for r in r_grid],
        "stress_scan": stress_scan,
    }


def main():
    r1 = verify_part1_gksl_positivity_pf()
    r2 = verify_part2_universal_gksl_cone()
    r3 = verify_part3_floors_and_quark_fit()
    internal_q = r3.pop("_internal")
    r4 = verify_part4_breaking_thresholds(internal_q["Yu_main"], internal_q["Yd_main"])
    r5 = verify_part5_two_loop_rge_and_seesaw(internal_q)

    out = {
        "part1_gksl_positivity_pf": r1,
        "part2_universal_gksl_cone": r2,
        "part3_floors_and_quark_fit": r3,
        "part4_breaking_thresholds": r4,
        "part5_two_loop_rge_and_seesaw": r5,
        "elapsed_sec": time.perf_counter() - T0,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nALL VERIFICATIONS PASSED in {out['elapsed_sec']:.2f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
