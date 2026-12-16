#!/usr/bin/env python3
"""
fuzzy_s2_common.py
================================================================================
Self-contained algebraic, spectral-triple, fuzzy 2-sphere, two-loop RGE, and
flavored leptogenesis building blocks shared across the ancillary verification
scripts for:
  "Strong Charge-Parity Protection Without an Axion from Fuzzy 2-Sphere
   Spectral Geometry" (Dillon Berger)

Zero external repository imports or hardcoded paths. Runs cleanly under
`python3 -W error`.
"""

import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.special import kn

PI = math.pi
L1 = 1.0 / (16.0 * PI * PI)
L2 = L1 * L1

# Electroweak / Planck / Paper 3 locked constants
M_Z = 91.1876
M_P = 1.2209e19
V_EW = 246.22
V_H = V_EW / math.sqrt(2.0)        # 174.1038 GeV
F_SIGMA = 1.225e14                 # Paper 3 locked complex-sigma VEV v_sigma (GeV)
M_RHO_SIG = 1.200e14               # Paper 3 locked radial mass m_rho = 1.1995e14 GeV (rho=1.24)
Y_NU3_LEPTO = 0.445                # Paper 3 Boltzmann leptogenesis benchmark y_nu3 (vs 0.4432 complex-sigma rho=1.24)
ETA_E_LOCK = 55.0                  # Paper 3 charged-lepton boost on j_L = 220

# Exact Nardi et al. (JHEP 01 (2006) 164) 2-flavor spectator washout matrix M_w = -A^(2f)
M_NARDI_2F = np.array([
    [417.0 / 589.0, -120.0 / 589.0],
    [-30.0 / 589.0,  390.0 / 589.0],
], dtype=float)

# Exact Paper 3 j_L = 220 thermal leptogenesis benchmark parameters (Berger 2026, Paper 3)
PAPER3_LEPTO_BENCHMARKS = {
    "bench_N1_j220_eta18": {
        "eta_u": 18.0,
        "params": [
            18.0, 0.9100364184587724, 2.9820524772068753,
            0.07435104481403418, 80.63626328853175,
            0.1705125052845698, 382.3470223305432, 3.125384670961454,
            0.5244736520731341, 8.343333525344342e-06,
        ],
        "m_nu_eV": [0.0011277145558685297, 0.008523441167986905, 0.05378586942976222],
    },
    "bench_N1_j220_eta35": {
        "eta_u": 35.0,
        "params": [
            35.0, 0.9915756429100213, 0.7985244258049776,
            -0.013117553952618308, 164.74087926141374,
            0.5889610933812857, 27.50042493532942, 3.1774225741047095,
            0.1469793576948457, 1.0216672841938321e-08,
        ],
        "m_nu_eV": [7.130874095922057e-06, 0.005925906046529708, 0.060686780460682876],
    },
    "bench_N1_j220_eta400": {
        "eta_u": 400.0,
        "params": [
            400.0, 0.923423020758736, 1.578648204068887,
            0.0766836741026759, 468.1844643501711,
            0.3427014978740879, 125.51802516170264, 1.949136116355818,
            0.3012929246204184, 0.00016144091285595275,
        ],
        "m_nu_eV": [2.748312977701985e-08, 8.548150888599465e-05, 0.04986298434077011],
    },
}


def comm(A, B):
    return A @ B - B @ A


def herm_inv_sqrt(G):
    """Exact Hermitian positive-definite inverse square root G^{-1/2}."""
    Gh = 0.5 * (G + G.conj().T)
    ev, U = np.linalg.eigh(Gh)
    assert ev[0] > 0.0, f"Non-positive metric eigenvalue {ev[0]}"
    return (U * (1.0 / np.sqrt(ev))[None, :]) @ U.conj().T


def herm_sqrt_psd(M):
    """Exact Hermitian positive-semidefinite square root M^{1/2}."""
    Mh = 0.5 * (M + M.conj().T)
    ev, U = np.linalg.eigh(Mh)
    return (U * np.sqrt(np.maximum(ev, 0.0))[None, :]) @ U.conj().T


def fermionic_ops(n_modes):
    """Jordan-Wigner annihilation/creation operators on Lambda*(C^{n_modes})."""
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    c_s = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    cd_s = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    cs, cds = [], []
    for k in range(n_modes):
        oc, ocd = np.array([[1.0]], dtype=complex), np.array([[1.0]], dtype=complex)
        for j in range(n_modes):
            if j < k:
                oc, ocd = np.kron(oc, sz), np.kron(ocd, sz)
            elif j == k:
                oc, ocd = np.kron(oc, c_s), np.kron(ocd, cd_s)
            else:
                oc, ocd = np.kron(oc, I2), np.kron(ocd, I2)
        cs.append(oc)
        cds.append(ocd)
    return cs, cds


def build_sm_generators_5():
    """Orthonormal basis of the 12 SM generators inside su(5), Tr(T_A T_B) = (1/2) delta_AB."""
    gens = []
    gell_mann = [
        np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=complex),
        np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=complex),
        np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=complex),
        np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=complex),
        np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], dtype=complex),
        np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=complex),
        np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=complex),
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=complex) / math.sqrt(3.0),
    ]
    for lam in gell_mann:
        M = np.zeros((5, 5), dtype=complex)
        M[:3, :3] = 0.5 * lam
        gens.append(M)
    paulis = [
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
        np.array([[1, 0], [0, -1]], dtype=complex),
    ]
    for sig in paulis:
        M = np.zeros((5, 5), dtype=complex)
        M[3:, 3:] = 0.5 * sig
        gens.append(M)
    T_Y = math.sqrt(3.0 / 5.0) * np.diag([-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, 0.5, 0.5]).astype(complex)
    gens.append(T_Y)
    return gens


def build_ko6_triple():
    """Paper 2's exact 32D KO-dimension 6 finite spectral triple on Lambda*(C^5)."""
    c5, cd5 = fermionic_ops(5)
    gamma_F = np.diag([1.0 if bin(b).count("1") % 2 == 0 else -1.0 for b in range(32)]).astype(complex)
    x_ops = [c5[k] + cd5[k] for k in range(5)]
    C = x_ops[0] @ x_ops[1] @ x_ops[2] @ x_ops[3] @ x_ops[4]
    O_Maj = (c5[0] @ c5[1] @ c5[2] @ c5[3] @ c5[4]) + (cd5[4] @ cd5[3] @ cd5[2] @ cd5[1] @ cd5[0])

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

    def lift_u5(M):
        out = np.zeros((32, 32), dtype=complex)
        for i in range(5):
            for j in range(5):
                if abs(M[i, j]) > 1e-15:
                    out += M[i, j] * (cd5[i] @ c5[j])
        return out

    return c5, cd5, C, gamma_F, rep_AF, O_Maj, lift_u5


def su2_reps(j):
    """Exact spin-j Hermitian generators (Jx, Jy, Jz) of su(2)."""
    dim = int(round(2 * j + 1))
    ms = np.arange(j, -j - 0.5, -1.0)
    Jz = np.diag(ms).astype(complex)
    Jp = np.zeros((dim, dim), dtype=complex)
    for idx in range(dim - 1):
        m = ms[idx + 1]
        Jp[idx, idx + 1] = math.sqrt(j * (j + 1) - m * (m + 1))
    Jm = Jp.conj().T
    return 0.5 * (Jp + Jm), -0.5j * (Jp - Jm), Jz


def takagi_3x3(M):
    """Exact Autonne-Takagi factorization M = U diag(s) U^T for complex symmetric 3x3 M."""
    Ms = 0.5 * (M + M.T)
    B = np.block([[Ms.real, Ms.imag], [Ms.imag, -Ms.real]])
    ev, vec = np.linalg.eigh(B)
    pos = np.argsort(ev)[3:]
    s = ev[pos]
    U = vec[:3, pos] + 1j * vec[3:, pos]
    return s, U


def build_exact_fuzzy_s2_left(j_L, q_flux=3):
    """Exact K_z-block solver + Wigner D^(1) Left-only Hermitian Yukawa evaluator on S^2_F."""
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

    Lx_L, Ly_L, Lz_L = su2_reps(j_L)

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

    # Verify Wigner D^(1) exactness against dense matrix exponential
    th_t, ph_t, eta_t = 0.73, 1.19, 9.5
    A_t = (math.sin(th_t) * math.cos(ph_t) * Lx_L + math.sin(th_t) * math.sin(ph_t) * Ly_L + math.cos(th_t) * Lz_L) / j_L
    Y_dense = proj3(expm(eta_t * A_t))
    Y_dense = 0.5 * (Y_dense + Y_dense.conj().T)
    Y_dense /= np.max(np.abs(np.linalg.eigvalsh(Y_dense)))
    wigner_err = float(np.max(np.abs(yuk_mat(eta_t, th_t, ph_t) - Y_dense)))
    assert wigner_err < 1e-12
    return yuk_mat, wigner_err


def f_crv(x):
    return math.sqrt(x) * (1.0 - (1.0 + x) * math.log((1.0 + x) / x) + 1.0 / (1.0 - x))


def solve_boltzmann_N1_and_N2(M_eigs, Y_hat, Ue, m_bar_sq):
    """Stiff Radau Boltzmann solver for 1-flavor and Nardi 2-flavor thermal leptogenesis."""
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

    def run_1f(M_i, K_tot, eps_tot, N_init):
        w_pref = 0.186 * (M_i / 1.0e10) * (m_bar_sq / (0.05 ** 2))
        def rhs(z, y):
            Ni, NBL = y
            k1, k2 = float(kn(1, z)), float(kn(2, z))
            Neq = 0.5 * z * z * k2
            D = K_tot * z * (k1 / max(k2, 1e-300))
            W_ID = 0.25 * K_tot * (z ** 3) * k1
            W_dL2 = w_pref / (1.0 + z * z)
            return [-D * (Ni - Neq), -eps_tot * D * (Ni - Neq) - (W_ID + W_dL2) * NBL]
        sol = solve_ivp(rhs, (0.02, 50.0), [N_init, 0.0], method="Radau", rtol=1e-9, atol=1e-18)
        return float(sol.y[1, -1])

    def run_2f_nardi(M_i, K_tot, eps_2, eps_tau, K_2, K_tau, N_init):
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
        sol = solve_ivp(rhs, (0.02, 50.0), [N_init, 0.0, 0.0], method="Radau", rtol=1e-9, atol=1e-18)
        return float(sol.y[1, -1]), float(sol.y[2, -1])

    nbl_1f_z = run_1f(M1, K1, eps1_tot, 0.0)
    n2_z, nt_z = run_2f_nardi(M1, K1, eps1_2, eps1_tau, K1_2, K1_tau, 0.0)
    return {
        "eta_1f_zero": 0.96e-2 * abs(nbl_1f_z),
        "eta_2f_zero": 0.96e-2 * abs(n2_z + nt_z),
        "eps1_tot": eps1_tot,
        "K1": K1,
    }


def sm_2loop_Y2F_and_dlamH(g1, g2, g3, lamH, Hu, Hd, He, Hnu, lamp=0.0, sigma_active=False):
    """
    Exact 2-loop SM (+ optional Type-I seesaw Hnu & 1-loop complex-sigma portal)
    Higgs anomalous-dimension gauge-Yukawa scalar Y2F and full 2-loop Higgs
    quartic beta function dlamH (V = lamH |H|^4, GUT-normalized g1 = sqrt(5/3) g').

    Exact coefficients from Luo & Xiao (PRL 90, 011601 (2003); PRD 67, 065019 (2003)),
    Antusch et al. (JHEP 03 (2005) 024), and Buttazzo et al. (JHEP 12 (2013) 089).
    """
    gp2 = 0.6 * g1 * g1
    g22 = g2 * g2
    g32 = g3 * g3

    Tu = float(np.real(np.trace(Hu)))
    Td = float(np.real(np.trace(Hd)))
    Te = float(np.real(np.trace(He)))
    Tnu = float(np.real(np.trace(Hnu)))
    T = 3.0 * Tu + 3.0 * Td + Te + Tnu

    Hu2, Hd2, He2, Hnu2 = Hu @ Hu, Hd @ Hd, He @ He, Hnu @ Hnu
    Tu2 = float(np.real(np.trace(Hu2)))
    Td2 = float(np.real(np.trace(Hd2)))
    Te2 = float(np.real(np.trace(He2)))
    Tnu2 = float(np.real(np.trace(Hnu2)))
    Tud = float(np.real(np.trace(Hu @ Hd)))
    Tenu = float(np.real(np.trace(He @ Hnu)))
    Y4 = 3.0 * Tu2 + 3.0 * Td2 + Te2 + Tnu2

    Tu3 = float(np.real(np.trace(Hu2 @ Hu)))
    Td3 = float(np.real(np.trace(Hd2 @ Hd)))
    Te3 = float(np.real(np.trace(He2 @ He)))
    Tnu3 = float(np.real(np.trace(Hnu2 @ Hnu)))
    Tu2d = float(np.real(np.trace(Hu2 @ Hd)))
    Tud2 = float(np.real(np.trace(Hu @ Hd2)))
    Te2nu = float(np.real(np.trace(He2 @ Hnu)))
    Tenu2 = float(np.real(np.trace(He @ Hnu2)))

    # Exact 2-loop gauge-Yukawa Higgs-wavefunction scalar Y2F (replaces buggy 2.5 * Y2H)
    Y2F = (
        (17.0 / 8.0) * g1 * g1 * Tu
        + (5.0 / 8.0) * g1 * g1 * Td
        + (15.0 / 8.0) * g1 * g1 * Te
        + (3.0 / 8.0) * g1 * g1 * Tnu
        + (45.0 / 8.0) * g22 * (Tu + Td)
        + (15.0 / 8.0) * g22 * (Te + Tnu)
        + 20.0 * g32 * (Tu + Td)
    )
    chi4 = (9.0 / 4.0) * (3.0 * Tu2 + 3.0 * Td2 + Te2 + Tnu2) - 4.5 * Tud - 1.5 * Tenu

    dlam_1 = (
        24.0 * lamH * lamH
        - 3.0 * lamH * (3.0 * g22 + gp2)
        + (3.0 / 8.0) * (2.0 * g22 * g22 + (g22 + gp2) ** 2)
        + 4.0 * lamH * T
        - 2.0 * Y4
        + (lamp * lamp if sigma_active else 0.0)
    )

    dlam_2 = (
        -312.0 * (lamH ** 3)
        - 48.0 * (lamH ** 2) * T
        + 36.0 * (lamH ** 2) * (3.0 * g22 + gp2)
        + lamH * ((629.0 / 24.0) * gp2 * gp2 + (39.0 / 4.0) * gp2 * g22 - (73.0 / 8.0) * g22 * g22)
        + 4.0 * lamH * Y2F
        - lamH * (3.0 * Tu2 + 3.0 * Td2 + Te2 + Tnu2 - 42.0 * Tud - 14.0 * Tenu)
        + 30.0 * Tu3 + 30.0 * Td3 + 10.0 * Te3 + 10.0 * Tnu3
        - 6.0 * Tu2d - 6.0 * Tud2 - 2.0 * Te2nu - 2.0 * Tenu2
        - (8.0 / 3.0) * gp2 * Tu2 + (4.0 / 3.0) * gp2 * Td2 - 4.0 * gp2 * Te2
        - 32.0 * g32 * (Tu2 + Td2)
        + Tu * (-(19.0 / 4.0) * gp2 * gp2 + (21.0 / 2.0) * gp2 * g22 - (9.0 / 4.0) * g22 * g22)
        + Td * (+(5.0 / 4.0) * gp2 * gp2 + (9.0 / 2.0) * gp2 * g22 - (9.0 / 4.0) * g22 * g22)
        + Te * (-(25.0 / 4.0) * gp2 * gp2 + (11.0 / 2.0) * gp2 * g22 - (3.0 / 4.0) * g22 * g22)
        + Tnu * (-(1.0 / 4.0) * gp2 * gp2 - (1.0 / 2.0) * gp2 * g22 - (3.0 / 4.0) * g22 * g22)
        - (379.0 / 48.0) * (gp2 ** 3)
        - (559.0 / 48.0) * (gp2 ** 2) * g22
        - (289.0 / 48.0) * gp2 * (g22 ** 2)
        + (305.0 / 16.0) * (g22 ** 3)
    )

    dlamH = L1 * dlam_1 + L2 * dlam_2
    return {
        "T": T, "Tu": Tu, "Td": Td, "Te": Te, "Tnu": Tnu,
        "Y4": Y4, "chi4": chi4, "Y2F": Y2F, "dlamH": dlamH,
    }


def verify_2loop_pure_top_limit():
    """Unit test: verify exact parity (<1e-14) of full matrix 2-loop SM RGEs with Buttazzo et al. (2013)."""
    g1, g2, g3, yt, lam = 0.462, 0.648, 1.167, 0.9355, 0.12604
    gp2, g22, g32, yt2 = 0.6 * g1 * g1, g2 * g2, g3 * g3, yt * yt
    Z3 = np.zeros((3, 3), dtype=complex)
    Hu = np.diag([0.0, 0.0, yt2]).astype(complex)
    res = sm_2loop_Y2F_and_dlamH(g1, g2, g3, lam, Hu, Z3, Z3, Z3, 0.0, False)

    # Exact Buttazzo et al. (2013) Appendix A pure-top 2-loop beta_yt and beta_lam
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
    assert err_yt < 1e-15 and err_lam < 1e-15, f"Pure-top 2-loop RGE parity failed: err_yt={err_yt}, err_lam={err_lam}"
    return {"err_beta_yt": err_yt, "err_beta_lam": err_lam}
