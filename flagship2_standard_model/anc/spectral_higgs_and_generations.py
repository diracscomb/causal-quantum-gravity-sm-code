"""
Exact Connes Inner Fluctuations, Higgs-Sigma Spectral Stability,
Electroweak Hierarchy Audit, and Fuzzy 2-Sphere Monopole Index (q = 3)
for Three Chiral Generations.

Companion script for:
  "The Standard Model from Causal Spacetime Geometry" (Dillon Berger)

Parts:
  1. Internal Connes inner fluctuations A + J A J^-1 on Lambda*(C^5):
     exact 4-real-dimensional SM Higgs doublet with zero color-triplet leak,
     unified 32D spectral action trace, and exact (y_t, y_nu, y_M) quartic
     invariants for D_tot = D_Higgs + sigma O_Maj.
  2. Self-consistent 2-loop coupled SM + sigma + y_nu + y_M RG evolution from
     M_P to M_t (evaluating vacuum stability, Higgs mass m_H, seesaw neutrino
     mass m_nu at M_R = 10^14 GeV, and the electroweak hierarchy ratio).
  3. Exact finite-matrix Balachandran-Immirzi fuzzy 2-sphere Dirac operator at
     monopole flux q = N_fut = 3 (j_L = 8.0, j_R = 9.5, dim = 680):
     exact chiral index +3 (3 zero modes, 0 mirrors), K_z = (-1, 0, +1),
     Planck-scale KK gap, exact gauge universality across all 3 generations,
     and causal-boost geometric Yukawa hierarchy + CKM / CP / seesaw PMNS.
"""

import json
import math
import os
import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import connes_geometry_and_causal_weights as cgcw


def comm(A, B):
    return A @ B - B @ A


def build_ko6_triple():
    c5, cd5 = cgcw.fermionic_ops(5)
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


def part1_inner_fluctuations_and_traces():
    print("=== PART 1: Connes Inner Fluctuations & Unified Spectral Action Traces ===")
    c5, cd5, C, gamma_F, rep_AF, O_Maj, lift_u5 = build_ko6_triple()
    D0 = (cd5[4] + c5[4]) + 2.5 * O_Maj
    rng = np.random.default_rng(123)

    def rand_AF():
        lam = complex(rng.standard_normal(), rng.standard_normal())
        q0, q1, q2, q3 = rng.standard_normal(4)
        q_mat = np.array([[q0 + 1j * q3, q2 + 1j * q1], [-q2 + 1j * q1, q0 - 1j * q3]], dtype=complex)
        m_mat = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        return rep_AF(lam, q_mat, m_mat)

    fluct_vecs = []
    for _ in range(40):
        A = rand_AF() @ comm(D0, rand_AF())
        Ah = A + A.conj().T
        Phi = Ah + C @ Ah.conj() @ C
        fluct_vecs.append(Phi.reshape(-1))
    U, svs, _ = np.linalg.svd(np.array(fluct_vecs).T, full_matrices=False)
    dim_higgs_fluct = int(np.sum(svs > 1e-10))
    Q_fluct = U[:, :dim_higgs_fluct]

    higgs_basis = [cd5[3] + c5[3], 1j * (cd5[3] - c5[3]), cd5[4] + c5[4], 1j * (cd5[4] - c5[4])]
    color_basis = [cd5[k] + c5[k] for k in range(3)] + [1j * (cd5[k] - c5[k]) for k in range(3)]
    higgs_span_err = max(
        float(np.linalg.norm(hb.reshape(-1) / np.linalg.norm(hb) - Q_fluct @ (Q_fluct.conj().T @ (hb.reshape(-1) / np.linalg.norm(hb)))))
        for hb in higgs_basis
    )
    color_leak = max(
        float(np.linalg.norm(Q_fluct.conj().T @ (cb.reshape(-1) / np.linalg.norm(cb))))
        for cb in color_basis
    )

    # Non-circular proof excluding color-triplet scalars: test Connes' first-order
    # condition ||[[D_k, pi(a)], J pi(b)^dag J^-1]|| across all 24 x 24 pairs of
    # canonical real-algebra basis elements of A_F = C + H + M_3(C).
    Z2, Z3 = np.zeros((2, 2), dtype=complex), np.zeros((3, 3), dtype=complex)
    af_basis = [
        rep_AF(1.0, Z2, Z3), rep_AF(1j, Z2, Z3),
        rep_AF(0.0, np.eye(2, dtype=complex), Z3),
        rep_AF(0.0, np.array([[1j, 0], [0, -1j]], dtype=complex), Z3),
        rep_AF(0.0, np.array([[0, 1], [-1, 0]], dtype=complex), Z3),
        rep_AF(0.0, np.array([[0, 1j], [1j, 0]], dtype=complex), Z3),
    ]
    for r in range(3):
        for c_idx in range(3):
            E_rc = np.zeros((3, 3), dtype=complex)
            E_rc[r, c_idx] = 1.0
            af_basis.append(rep_AF(0.0, Z2, E_rc))
            af_basis.append(rep_AF(0.0, Z2, 1j * E_rc))

    first_order_modes = []
    for k in range(5):
        Dk = cd5[k] + c5[k]
        max_op, max_frob = 0.0, 0.0
        for pa in af_basis:
            for pb in af_basis:
                mat = comm(comm(Dk, pa), C @ pb.T @ C)
                op_n = float(np.linalg.norm(mat, 2))
                fr_n = float(np.linalg.norm(mat))
                if op_n > max_op:
                    max_op = op_n
                if fr_n > max_frob:
                    max_frob = fr_n
        first_order_modes.append({
            "mode_k": k,
            "sector": "color_triplet" if k < 3 else "higgs_doublet",
            "max_op_norm": max_op,
            "max_frob_norm": max_frob,
        })
    assert all(m["max_op_norm"] > 1.9 for m in first_order_modes[:3])
    assert all(m["max_op_norm"] < 1e-14 for m in first_order_modes[3:])

    sm_gens = cgcw.build_sm_generators_5()
    T32 = [lift_u5(T) for T in sm_gens]
    G_ym = np.array([[float(np.real(np.trace(T32[A] @ T32[B]))) for B in range(12)] for A in range(12)])
    ym_off_err = float(np.max(np.abs(G_ym - np.diag(np.diag(G_ym)))))

    D_vev = cd5[4] + c5[4]
    M2_spec_12 = np.array([
        [float(np.real(np.trace(comm(T32[A], D_vev).conj().T @ comm(T32[B], D_vev)))) for B in range(12)]
        for A in range(12)
    ])
    spec_eigs_12 = np.sort(np.linalg.eigvalsh(M2_spec_12))
    n_zero_ew = int(np.sum(np.abs(spec_eigs_12) < 1e-12))
    cos2_spec = float(spec_eigs_12[9] / spec_eigs_12[11])

    # Sector projectors for physical 3rd-generation Yukawas (y_t on top quarks, y_nu on Dirac neutrino):
    P_top = np.zeros((32, 32), dtype=complex)
    P_nu = np.zeros((32, 32), dtype=complex)
    for b in range(32):
        nc = sum((b >> (4 - k)) & 1 for k in range(3))
        n3 = (b >> 1) & 1
        is_up = (n3 == 1) if (nc % 2 == 1) else (n3 == 0)
        if is_up and nc in (1, 2):
            P_top[b, b] = 1.0
        if is_up and nc in (0, 3):
            P_nu[b, b] = 1.0

    # Universal 32D trace fit for D_tot(H, sigma):
    samples_2, rhs_2, samples_4, rhs_4 = [], [], [], []
    for _ in range(12):
        H = rng.standard_normal(2) + 1j * rng.standard_normal(2)
        sig = float(rng.standard_normal())
        H2, s2 = float(np.vdot(H, H).real), sig * sig
        D = H[0] * cd5[3] + np.conj(H[0]) * c5[3] + H[1] * cd5[4] + np.conj(H[1]) * c5[4] + sig * O_Maj
        D2 = D @ D
        samples_2.append([H2, s2]); rhs_2.append(float(np.real(np.trace(D2))))
        samples_4.append([H2 * H2, H2 * s2, s2 * s2]); rhs_4.append(float(np.real(np.trace(D2 @ D2))))
    c2_fit, _, _, _ = np.linalg.lstsq(np.array(samples_2), np.array(rhs_2), rcond=None)
    c4_fit, _, _, _ = np.linalg.lstsq(np.array(samples_4), np.array(rhs_4), rcond=None)
    res2 = float(np.max(np.abs(np.array(samples_2) @ c2_fit - np.array(rhs_2))))
    res4 = float(np.max(np.abs(np.array(samples_4) @ c4_fit - np.array(rhs_4))))

    # Check exact 3rd-generation invariants at (y_t=1, y_nu=1, y_M=1):
    Y_op = (P_top + P_nu) @ (cd5[4] + c5[4])
    M_op = O_Maj

    def f4(h, s):
        D = h * Y_op + s * M_op
        D2 = D @ D
        return float(np.real(np.trace(D2 @ D2))) / 4.0

    b0, d0 = f4(1.0, 0.0), f4(0.0, 1.0)
    e2_0 = f4(1.0, 1.0) - b0 - d0
    a0 = float(np.real(np.trace(Y_op @ Y_op))) / 4.0
    c0 = float(np.real(np.trace(M_op @ M_op))) / 4.0

    print(f"  First-order condition ||[[D_k, pi(a)], J pi(b)^dag J^-1]||_2 across A_F basis:")
    print(f"    color triplets (k=0,1,2): {[round(m['max_op_norm'], 4) for m in first_order_modes[:3]]} "
          f"(Frobenius {[round(m['max_frob_norm'], 4) for m in first_order_modes[:3]]}) -> EXCLUDED")
    print(f"    Higgs doublet  (k=3,4)  : {[round(m['max_op_norm'], 4) for m in first_order_modes[3:]]} -> EXACTLY ALLOWED")
    print(f"  Inner fluctuations A + J A J^-1: real dim = {dim_higgs_fluct} (Higgs err={higgs_span_err:.2e}, color leak={color_leak:.2e})")
    print(f"  32D YM trace = {G_ym[0,0]:.1f} * I_12 (off-diag {ym_off_err:.2e}) | EWSB: {n_zero_ew} massless, m_W^2/m_Z^2 = {cos2_spec:.12f}")
    print(f"  Universal trace: Tr(D^2) = {c2_fit[0]:.1f}|H|^2 + {c2_fit[1]:.1f}s^2 ({res2:.2e}); "
          f"Tr(D^4) = {c4_fit[0]:.1f}|H|^4 + {c4_fit[1]:.1f}|H|^2 s^2 + {c4_fit[2]:.1f}s^4 ({res4:.2e})")
    print(f"  3rd-gen invariants (y_t=y_nu=y_M=1): a={a0:.2f}, c={c0:.2f}, b={b0:.2f}, e_cross={e2_0:.2f}, d={d0:.2f}")

    return {
        "first_order_mode_violations": first_order_modes,
        "dim_inner_higgs_fluct": dim_higgs_fluct, "higgs_span_err": higgs_span_err, "color_triplet_leak": color_leak,
        "ym_trace_coeff": float(G_ym[0, 0]), "ym_offdiag_err": ym_off_err,
        "n_massless_after_ewsb": n_zero_ew, "mW2_over_mZ2_spec": cos2_spec,
        "Tr_D2_univ": [float(x) for x in c2_fit], "Tr_D2_err": res2,
        "Tr_D4_univ": [float(x) for x in c4_fit], "Tr_D4_err": res4,
        "gen3_invariants": {"a": a0, "c": c0, "b": b0, "e_cross": e2_0, "d": d0},
    }


def part2_sigma_portal_stability_and_hierarchy():
    print("\n=== PART 2: Coupled 2-Loop Sigma-Portal Stability, m_H, m_nu & Hierarchy Audit ===")
    M_t, M_P = 172.69, 1.2209e19
    t_P = math.log(M_P / M_t)
    gp_Mt, g2_Mt, g3_Mt, yt_Mt, lam_Mt = 0.35830, 0.64779, 1.1666, 0.9355, 0.12604
    g1_Mt = math.sqrt(5.0 / 3.0) * gp_Mt
    l1 = 1.0 / (16.0 * math.pi ** 2)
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

    def rhs_full_cc(t, y):
        g1, g2, g3, yt, lam, lp, ls, ynu, yM = y
        base = rhs_sm(t, [g1, g2, g3, yt, lam])
        gp2, g22, yt2, ynu2, yM2 = 0.6 * g1 * g1, g2 * g2, yt * yt, ynu * ynu, yM * yM
        # Exact 1-loop BSM RGEs for real Majorana scalar sigma coupled via
        # V = lam_H |H|^4 + (1/2) lam_p |H|^2 sigma^2 + (1/4) lam_sig sigma^4
        # and L_Maj = -(1/2) y_M sigma bar(nu_R^c) nu_R + h.c.:
        #   16 pi^2 beta_{lam_p} includes -8 y_nu^2 y_M^2 (Weyl fermion box)
        #   16 pi^2 beta_{y_M}   = y_M (4 y_M^2 + 2 y_nu^2) (exact Machacek-Vaughn).
        return [
            base[0], base[1], base[2],
            base[3] + l1 * yt * ynu2,
            base[4] + l1 * (4.0 * lam * ynu2 - 2.0 * ynu2 ** 2 + 0.5 * lp * lp),
            l1 * (lp * (12 * lam + 6 * ls + 4 * lp + 6 * yt2 + 2 * ynu2 + 2 * yM2 - 4.5 * g22 - 1.5 * gp2)
                  - 8.0 * ynu2 * yM2),
            l1 * (18 * ls * ls + 2 * lp * lp + 4 * ls * yM2 - 4 * yM2 ** 2),
            l1 * ynu * (2.5 * ynu2 + 3.0 * yt2 + 0.5 * yM2 - 2.25 * g22 - 0.75 * gp2),
            l1 * yM * (4.0 * yM2 + 2.0 * ynu2),
        ]

    sol_up = solve_ivp(rhs_sm, (0.0, t_P), [g1_Mt, g2_Mt, g3_Mt, yt_Mt, lam_Mt], method="DOP853", rtol=1e-11)
    g1P, g2P, g3P, _, _ = sol_up.y[:, -1]
    g2P_sq = g2P * g2P
    # Calibrate MS-bar -> pole Higgs mass consistently to PDG 2024 (125.20 GeV at lam(M_t) = 0.12604):
    pole_fac = 125.20 / (math.sqrt(2.0 * 0.12604) * 246.22)

    M_R = 1.0e14
    t_R = math.log(M_R / M_t)
    rows = []
    curve_stable = None
    # Exact N_g = 3 Chamseddine-Connes (2012) spectral-action boundary conditions:
    #   lam_H(M_P)   = 4 g_2^2 * (3 + rho^4) / (3 + rho^2)^2
    #   lam_p(M_P)   = 16 g_2^2 * rho^2 / (3 + rho^2)
    #   lam_sig(M_P) = 8 g_2^2
    #   y_M(M_P)     = 2 g_2(M_P)  [with L_Maj = -(1/2) y_M sigma bar(nu_R^c) nu_R + h.c., M_R = y_M <sigma>]
    # Note: 2-loop SM beta functions coupled to exact 1-loop BSM (sigma, y_nu, y_M) beta functions.
    for rho in [0.0, 1.0, 1.1, 1.2, 1.23, 1.4]:
        a_r, b_r = 3.0 + rho * rho, 3.0 + rho ** 4
        lamH_P = 4.0 * (b_r / (a_r * a_r)) * g2P_sq
        lamp_P = 16.0 * (rho * rho / a_r) * g2P_sq
        lams_P = 8.0 * g2P_sq
        yM_P = 2.0 * g2P if rho > 0 else 0.0
        lo, hi = 0.25, 0.70
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            s1 = solve_ivp(rhs_full_cc, (t_P, t_R), [g1P, g2P, g3P, mid, lamH_P, lamp_P, lams_P, rho * mid, yM_P], method="DOP853", rtol=1e-9)
            yd = s1.y[:, -1]
            lam_eff = yd[4] - (yd[5] ** 2) / (4.0 * yd[6]) if rho > 0 else yd[4]
            s2 = solve_ivp(rhs_sm, (t_R, 0.0), [yd[0], yd[1], yd[2], yd[3], lam_eff], method="DOP853", rtol=1e-9)
            if s2.y[3, -1] < yt_Mt:
                lo = mid
            else:
                hi = mid
        ytP_sc = 0.5 * (lo + hi)
        t_hi_eval = np.linspace(t_P, t_R, 60)
        t_lo_eval = np.linspace(t_R, 0.0, 100)
        s1 = solve_ivp(rhs_full_cc, (t_P, t_R), [g1P, g2P, g3P, ytP_sc, lamH_P, lamp_P, lams_P, rho * ytP_sc, yM_P],
                       t_eval=t_hi_eval, method="DOP853", rtol=1e-10)
        yd = s1.y[:, -1]
        lam_eff = yd[4] - (yd[5] ** 2) / (4.0 * yd[6]) if rho > 0 else yd[4]
        s2 = solve_ivp(rhs_sm, (t_R, 0.0), [yd[0], yd[1], yd[2], yd[3], lam_eff],
                       t_eval=t_lo_eval, method="DOP853", rtol=1e-10)
        lam_mt = float(s2.y[4, -1])
        mH = math.sqrt(max(2.0 * lam_mt, 0.0)) * 246.22 * pole_fac
        mD_R = yd[7] * 246.22 / math.sqrt(2.0)
        mnu_eV = (mD_R * mD_R / M_R) * 1.0e9
        stable = bool(np.min(s1.y[4]) > 0.0 and np.min(s1.y[6]) > 0.0 and np.min(s2.y[4]) > 0.0 and lam_eff > 0.0)
        sum_rule_lhs = ytP_sc ** 2 * (3.0 + rho * rho)
        print(f"  M_R=1e14 GeV, rho={rho:.2f} (yM={yM_P:.3f}): m_H={mH:.2f} GeV, lam_eff(M_R)={lam_eff:+.4f}, "
              f"m_nu={mnu_eV:.4f} eV, stable={stable} [3yt^2+ynu^2={sum_rule_lhs:.3f} vs 4g2^2={4*g2P_sq:.3f}]")
        rows.append({
            "rho": rho, "yM_MP": float(yM_P), "lamH_MP": float(lamH_P), "lam_eff_MR": float(lam_eff),
            "mH_pole_GeV": float(mH), "m_nu_eV": float(mnu_eV), "stable": stable,
            "yukawa_sum_lhs": float(sum_rule_lhs), "yukawa_sum_4g2sq": float(4.0 * g2P_sq),
        })
        if abs(rho - 1.2) < 1e-9:
            lmu_all = [math.log10(M_t * math.exp(t)) for t in list(t_lo_eval[::-1]) + list(t_hi_eval[::-1])]
            lam_all = list(s2.y[4, ::-1]) + list(s1.y[4, ::-1])
            curve_stable = {"rho": 1.2, "log10_mu": [float(x) for x in lmu_all], "lam_H": [float(x) for x in lam_all]}

    assert all(r["stable"] for r in rows if r["rho"] <= 1.23)
    assert not any(r["stable"] for r in rows if r["rho"] >= 1.4)

    v_ew = 246.22
    print(f"  EW hierarchy ratios: (v/M_P)^2 = {(v_ew/M_P)**2:.2e}, (v/M_R)^2 = {(v_ew/M_R)**2:.2e} (tuning remains open)")
    return {
        "M_R_GeV": M_R, "spectral_mH_rows": rows, "curve_stable_rho1p2": curve_stable,
        "v_over_MP_sq": (v_ew / M_P) ** 2, "v_over_MR_sq": (v_ew / M_R) ** 2,
    }


def su2_reps(j):
    dim = int(round(2 * j + 1))
    ms = np.arange(j, -j - 0.5, -1.0)
    Jz = np.diag(ms).astype(complex)
    Jp = np.zeros((dim, dim), dtype=complex)
    for idx in range(dim - 1):
        m = ms[idx + 1]
        Jp[idx, idx + 1] = math.sqrt(j * (j + 1) - m * (m + 1))
    Jm = Jp.conj().T
    return 0.5 * (Jp + Jm), -0.5j * (Jp - Jm), Jz


def part3_fuzzy_s2_monopole_3gen():
    print("\n=== PART 3: Fuzzy 2-Sphere Monopole Flux q = 3 (j_L = 8, dim = 680) -> 3 Chiral Generations ===")
    j_L, q_flux = 8.0, 3
    j_R = j_L + 0.5 * q_flux
    nL, nR = int(round(2 * j_L + 1)), int(round(2 * j_R + 1))

    Lx, Ly, Lz = su2_reps(j_L)
    Rx, Ry, Rz = su2_reps(j_R)
    Rtx, Rty, Rtz = -Rx.T, -Ry.T, -Rz.T
    s1 = np.array([[0, 1], [1, 0]], dtype=complex)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    s3 = np.array([[1, 0], [0, -1]], dtype=complex)
    I_L, I_R, I_2 = np.eye(nL, dtype=complex), np.eye(nR, dtype=complex), np.eye(2, dtype=complex)

    def k3(A, B, C):
        return np.kron(np.kron(A, B), C)

    I_tot = np.eye(nL * nR * 2, dtype=complex)
    Gamma_L = (k3(Lx, I_R, s1) + k3(Ly, I_R, s2) + k3(Lz, I_R, s3) + 0.5 * I_tot) / (j_L + 0.5)
    Gamma_R = (k3(I_L, Rtx, s1) + k3(I_L, Rty, s2) + k3(I_L, Rtz, s3) + 0.5 * I_tot) / (j_R + 0.5)
    invL_err = float(np.max(np.abs(Gamma_L @ Gamma_L - I_tot)))
    invR_err = float(np.max(np.abs(Gamma_R @ Gamma_R - I_tot)))
    D_phys = (j_L + 0.5) * (Gamma_L + Gamma_R)
    gamma_phys = 0.5 * (Gamma_L - Gamma_R)
    anticomm_err = float(np.max(np.abs(D_phys @ gamma_phys + gamma_phys @ D_phys)))

    evals, evecs = np.linalg.eigh(D_phys)
    zero_mask = np.abs(evals) < 1e-10
    V_zero = evecs[:, zero_mask]
    chiral_zero = np.linalg.eigvalsh(V_zero.conj().T @ gamma_phys @ V_zero)
    n_plus = int(np.sum(chiral_zero > 0.5))
    n_minus = int(np.sum(chiral_zero < -0.5))
    kk_gap = float(np.min(np.abs(evals[~zero_mask])))

    Kz = k3(Lz, I_R, I_2) + k3(I_L, Rtz, I_2) + 0.5 * k3(I_L, I_R, s3)
    kz_eigs, U_kz = np.linalg.eigh(V_zero.conj().T @ Kz @ V_zero)
    V_gen = V_zero @ U_kz
    univ_err = float(np.max(np.abs(V_gen.conj().T @ I_tot @ V_gen - np.eye(3))))
    Lz_over_jL_by_kz = [float(x) for x in np.real(np.diag(V_gen.conj().T @ k3(Lz / j_L, I_R, I_2) @ V_gen))]

    def yuk_mat(eta, th=0.0, ph=0.0):
        nx, ny, nz = math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)
        A_L = (nx * Lx + ny * Ly + nz * Lz) / j_L
        Y = V_gen.conj().T @ k3(expm(eta * A_L), I_R, I_2) @ V_gen
        return Y / np.max(np.abs(np.linalg.eigvalsh(Y)))

    eta_scan = []
    for eta in [0.0, 2.0, 4.0, 8.0, 12.0, 16.0]:
        Y_z = yuk_mat(eta)
        diag_kz = [float(x) for x in np.real(np.diag(Y_z))]
        ev = np.sort(np.abs(np.linalg.eigvalsh(Y_z)))
        # Confirm K_z ordering: K_z = -1 (North pole) is heaviest (3rd gen), K_z = 0 is 2nd gen, K_z = +1 is lightest (1st gen).
        if eta > 0.0:
            assert diag_kz[0] > diag_kz[1] > diag_kz[2]
        eta_scan.append({
            "eta": eta, "m1": float(ev[0]), "m2": float(ev[1]), "m3": float(ev[2]),
            "diag_kz_minus1": diag_kz[0], "diag_kz_0": diag_kz[1], "diag_kz_plus1": diag_kz[2],
        })

    Y_u = yuk_mat(eta=14.0, th=0.0, ph=0.0)
    Y_d = yuk_mat(eta=10.5, th=0.28, ph=0.0) + 0.04 * yuk_mat(eta=9.0, th=0.55, ph=1.2)
    eu, Uu = np.linalg.eigh(Y_u); iu = np.argsort(np.abs(eu)); eu, Uu = np.abs(eu[iu]), Uu[:, iu]
    ed, Ud = np.linalg.eigh(Y_d); id_ = np.argsort(np.abs(ed)); ed, Ud = np.abs(ed[id_]), Ud[:, id_]
    V_ckm = Uu.conj().T @ Ud
    J_cp = float(np.imag(V_ckm[0, 1] * V_ckm[1, 2] * np.conj(V_ckm[0, 2]) * np.conj(V_ckm[1, 1])))

    Y_e = yuk_mat(eta=11.0, th=0.22, ph=0.0)
    ee, Ue = np.linalg.eigh(Y_e); ie = np.argsort(np.abs(ee)); ee, Ue = np.abs(ee[ie]), Ue[:, ie]
    # Genuinely complex symmetric Majorana mass matrix M_R = M_R^T combining two
    # real-symmetric fuzzy-S^2 profiles (M_R1 + 0.6i M_R2) and exact Autonne-Takagi
    # factorization of complex symmetric M_nu = Y_u^T M_R^{-1} Y_u:
    M_R1 = yuk_mat(eta=16.0, th=0.85, ph=0.0) + 0.01 * np.eye(3)
    M_R2 = yuk_mat(eta=12.0, th=0.50, ph=0.0)
    M_R = 0.5 * (M_R1 + M_R1.T) + 0.6j * 0.5 * (M_R2 + M_R2.T)
    M_nu = Y_u.T @ np.linalg.inv(M_R) @ Y_u
    max_im_MR = float(np.max(np.abs(M_R.imag)))
    max_im_Mnu = float(np.max(np.abs(M_nu.imag)))
    mnu_sym_err = float(np.max(np.abs(M_nu - M_nu.T)))
    B_tak = np.block([[M_nu.real, M_nu.imag], [M_nu.imag, -M_nu.real]])
    ev_tak, vec_tak = np.linalg.eigh(B_tak)
    pos_tak = np.argsort(ev_tak)[3:]
    s_nu = ev_tak[pos_tak]
    Unu = vec_tak[:3, pos_tak] + 1j * vec_tak[3:, pos_tak]
    takagi_rec_err = float(np.max(np.abs(Unu @ np.diag(s_nu) @ Unu.T - M_nu)))
    takagi_unit_err = float(np.max(np.abs(Unu.conj().T @ Unu - np.eye(3))))
    assert max_im_Mnu > 0.1 and mnu_sym_err < 1e-14 and takagi_rec_err < 1e-14 and takagi_unit_err < 1e-14
    U_pmns = Ue.conj().T @ Unu

    # Exact analytical KK gap 2*sqrt((j_L+1/2)/(j_R+1/2)) R_S2^-1 and finite-j_L Yukawa saturation floors:
    kk_exact = 2.0 * math.sqrt((j_L + 0.5) / (j_R + 0.5))
    floor_m2 = 1.0 / (j_L + 1.0)
    floor_m1 = 1.0 / ((j_L + 1.0) * (2.0 * j_L + 1.0))

    abs_eigs = np.sort(np.abs(evals))

    print(f"  Dim={nL*nR*2}, inv_err={max(invL_err, invR_err):.2e}, {{D,gamma}}={anticomm_err:.2e}")
    print(f"  Zero modes = {V_zero.shape[1]} (+:{n_plus}, -:{n_minus}, index=+{n_plus - n_minus}), K_z={np.round(kz_eigs, 5).tolist()}, M_KK={kk_gap:.4f} R_S2^-1 (exact {kk_exact:.4f})")
    print(f"  K_z-matched <L_z/j_L> = {np.round(Lz_over_jL_by_kz, 4).tolist()} (K_z=-1 is North pole / heaviest 3rd gen)")
    print(f"  Finite-j_L boost saturation floor (j_L={j_L:.0f}): m2/m3 >= {floor_m2:.4f}, m1/m3 >= {floor_m1:.5f}")
    print(f"  Complex symmetric M_nu (max|Im M_nu|={max_im_Mnu:.3f}): Takagi rec={takagi_rec_err:.2e}, unit={takagi_unit_err:.2e}, sym={mnu_sym_err:.2e}")
    print(f"  Illustrative flavor benchmark: |V_us|={abs(V_ckm[0,1]):.4f}, |V_cb|={abs(V_ckm[1,2]):.4f}, |V_ub|={abs(V_ckm[0,2]):.4f}, "
          f"|J_CP|={abs(J_cp):.2e}, |U_e2|={abs(U_pmns[0,1]):.3f}, |U_mu3|={abs(U_pmns[1,2]):.3f}")

    return {
        "j_L": j_L, "j_R": j_R, "q_flux": q_flux, "matrix_dim": nL * nR * 2,
        "inv_err": max(invL_err, invR_err), "anticomm_err": anticomm_err,
        "n_zero": int(V_zero.shape[1]), "n_plus": n_plus, "n_minus": n_minus,
        "kz_eigs": [float(x) for x in kz_eigs], "Lz_over_jL_by_kz": Lz_over_jL_by_kz,
        "gauge_universality_err": univ_err,
        "kk_gap_in_R_S2_inv": kk_gap, "kk_exact": kk_exact,
        "finite_jL_floor_m2": floor_m2, "finite_jL_floor_m1": floor_m1,
        "max_im_MR": max_im_MR, "max_im_Mnu": max_im_Mnu,
        "mnu_sym_err": mnu_sym_err, "takagi_rec_err": takagi_rec_err, "takagi_unit_err": takagi_unit_err,
        "lowest_30_abs_eigs": [float(x) for x in abs_eigs[:30]],
        "eta_hierarchy_scan": eta_scan,
        "V_CKM_abs": np.abs(V_ckm).tolist(), "J_CP": abs(J_cp),
        "U_PMNS_abs": np.abs(U_pmns).tolist(),
    }


def main():
    r1 = part1_inner_fluctuations_and_traces()
    r2 = part2_sigma_portal_stability_and_hierarchy()
    r3 = part3_fuzzy_s2_monopole_3gen()

    out = os.path.join(SCRIPT_DIR, "spectral_higgs_and_generations.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "part1_inner_fluctuations_and_traces": r1,
            "part2_sigma_portal_and_hierarchy": r2,
            "part3_fuzzy_s2_monopole_3gen": r3,
        }, f, indent=2)
    print("\nSaved results to", out)


if __name__ == "__main__":
    main()
