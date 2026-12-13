"""
Exact Gauge-Invariant Causal Half-Weight Theorem (8 : 7 : 5), Two-Loop Higgs
Criticality & 2HDM Thresholds, Full Associative KO-Dimension 6 Spectral Triple,
Exact B - L + Majorana Seesaw, and Causal Split Classification.

Companion script for:
  "The Standard Model from Causal Spacetime Geometry" (Dillon Berger)
"""

import json
import math
import os
import numpy as np
from scipy.integrate import solve_ivp


def comm(A, B):
    return A @ B - B @ A


def fermionic_ops(n_modes):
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


def part1_causal_directed_half_weight():
    print("=== PART 1: Exact Gauge-Invariant Adjoint Derivation of c_pf = 1/2 (8 : 7 : 5) ===")
    sm_gens = build_sm_generators_5()
    basis_causal = [math.sqrt(2.0) * T for T in sm_gens]
    for i in range(3):
        for j in (3, 4):
            E_pf = np.zeros((5, 5), dtype=complex)
            E_pf[i, j] = 1.0
            basis_causal.append(E_pf)

    ortho_err = 0.0
    for m in range(len(basis_causal)):
        for n in range(len(basis_causal)):
            ip = np.trace(basis_causal[m].conj().T @ basis_causal[n])
            ortho_err = max(ortho_err, float(abs(ip - (1.0 if m == n else 0.0))))

    K_mat = np.zeros((12, 12), dtype=float)
    for A in range(12):
        for B in range(12):
            val = 0.0j
            for Bm in basis_causal:
                val += 0.5 * np.trace(comm(sm_gens[A], Bm).conj().T @ comm(sm_gens[B], Bm))
            K_mat[A, B] = float(np.real(val))

    target_diag = np.array([2.0] * 8 + [1.75] * 3 + [1.25] * 1)
    gram_err = float(np.max(np.abs(K_mat - np.diag(target_diag))))

    c_ff_t, c_pp_t, c_pf_t = 26.453, 29.319, 13.220
    basis_full, weights_full = [], []
    for idx, T in enumerate(sm_gens):
        basis_full.append(math.sqrt(2.0) * T)
        weights_full.append(c_ff_t if idx < 8 else (c_pp_t if idx < 11 else 0.0))
    for i in range(3):
        for j in (3, 4):
            E_pf = np.zeros((5, 5), dtype=complex); E_pf[i, j] = 1.0
            E_fp = np.zeros((5, 5), dtype=complex); E_fp[j, i] = 1.0
            basis_full.extend([E_pf, E_fp])
            weights_full.extend([c_pf_t, c_pf_t])
    K_gen = np.zeros((12, 12), dtype=float)
    for A in range(12):
        for B in range(12):
            val = 0.0j
            for w, Bm in zip(weights_full, basis_full):
                val += 0.5 * w * np.trace(comm(sm_gens[A], Bm).conj().T @ comm(sm_gens[B], Bm))
            K_gen[A, B] = float(np.real(val))
    gen_target = np.array([1.5 * c_ff_t + c_pf_t] * 8 + [c_pp_t + 1.5 * c_pf_t] * 3 + [2.5 * c_pf_t])
    gen_err = float(np.max(np.abs(K_gen - np.diag(gen_target))))

    K3, K2, K1 = float(K_mat[0, 0]), float(K_mat[8, 8]), float(K_mat[11, 11])
    s2w_MP = K2 / (K2 + (5.0 / 3.0) * K1)

    print(f"  Causal subspace dim = {len(basis_causal)} / 24 (ortho err = {ortho_err:.2e})")
    print(f"  12x12 Killing Gram err (8:7:5) = {gram_err:.2e} | general theorem err = {gen_err:.2e}")
    print(f"  Bare sin^2(theta_W)(M_P) = {s2w_MP:.10f} (exact 21/46)")
    return {
        "causal_adjoint_dim": len(basis_causal),
        "basis_ortho_err": ortho_err,
        "gram_12x12_max_err": gram_err,
        "general_12x12_theorem_err": gen_err,
        "K3": K3, "K2": K2, "K1": K1,
        "sin2_thetaW_MP": s2w_MP, "exact_21_over_46": 21.0 / 46.0,
    }


def part2_thresholds_and_higgs_criticality():
    print("\n=== PART 2: Full 2-Loop Higgs Criticality & SM vs 2HDM Thresholds ===")
    M_Z, M_t, M_P = 91.1876, 172.69, 1.2209e19
    t_P_from_MZ = math.log(M_P / M_Z)
    t_P_from_Mt = math.log(M_P / M_t)

    alpha_em_inv, s2w_pdg, as_pdg = 127.951, 0.23122, 0.1180
    a1_0 = (5.0 / 3.0) / (alpha_em_inv * (1.0 - s2w_pdg))
    a2_0 = 1.0 / (alpha_em_inv * s2w_pdg)
    g1_0, g2_0, g3_0 = math.sqrt(4 * math.pi * a1_0), math.sqrt(4 * math.pi * a2_0), math.sqrt(4 * math.pi * as_pdg)

    l1 = 1.0 / (16.0 * math.pi ** 2)
    l2 = l1 * l1
    b_sm = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
    B_sm = np.array([[199 / 50, 27 / 10, 44 / 5], [9 / 10, 35 / 6, 12.0], [11 / 10, 9 / 2, -26.0]])
    c_yt = np.array([17 / 10, 3 / 2, 2.0])

    # Buttazzo et al. (2013) Table 3 MS-bar couplings at M_t (m_t=173.1, m_H=125.15 reference benchmark):
    gp_Mt, g2_Mt, g3_Mt, yt_Mt, lam_Mt = 0.35830, 0.64779, 1.1666, 0.9355, 0.12604
    g1_Mt = math.sqrt(5.0 / 3.0) * gp_Mt

    def rhs_sm_full2loop(t, y):
        g1, g2, g3, yt, lam = y
        gp2, g22, g32, yt2 = 0.6 * g1 * g1, g2 * g2, g3 * g3, yt * yt
        g = np.array([g1, g2, g3])
        dg = l1 * b_sm * g ** 3 + l2 * g ** 3 * (B_sm @ (g * g) - c_yt * yt2)
        dyt_1 = yt * (4.5 * yt2 - 8.0 * g32 - 2.25 * g22 - (17.0 / 12.0) * gp2)
        dyt_2 = yt * (
            -12.0 * yt2 * yt2 + 6.0 * lam * lam - 12.0 * lam * yt2
            + yt2 * ((131.0 / 16.0) * gp2 + (225.0 / 16.0) * g22 + 36.0 * g32)
            + (1187.0 / 216.0) * gp2 * gp2 - (3.0 / 4.0) * gp2 * g22 + (19.0 / 9.0) * gp2 * g32
            - (23.0 / 4.0) * g22 * g22 + 9.0 * g22 * g32 - 108.0 * g32 * g32
        )
        dlam_1 = (
            24.0 * lam * lam + 12.0 * lam * yt2 - 6.0 * yt2 * yt2
            - 3.0 * lam * (3.0 * g22 + gp2) + (3.0 / 8.0) * (2.0 * g22 * g22 + (g22 + gp2) ** 2)
        )
        dlam_2 = (
            -312.0 * lam ** 3 - 144.0 * lam * lam * yt2 - 3.0 * lam * yt2 * yt2 + 30.0 * yt2 ** 3
            + 36.0 * lam * lam * (3.0 * g22 + gp2)
            + lam * ((629.0 / 24.0) * gp2 * gp2 + (39.0 / 4.0) * gp2 * g22 - (73.0 / 8.0) * g22 * g22)
            + lam * yt2 * ((85.0 / 6.0) * gp2 + (45.0 / 2.0) * g22 + 80.0 * g32)
            - yt2 * yt2 * ((8.0 / 3.0) * gp2 + 32.0 * g32)
            + yt2 * (-(19.0 / 4.0) * gp2 * gp2 + (21.0 / 2.0) * gp2 * g22 - (9.0 / 4.0) * g22 * g22)
            - (379.0 / 48.0) * gp2 ** 3 - (559.0 / 48.0) * gp2 * gp2 * g22
            - (289.0 / 48.0) * gp2 * g22 * g22 + (305.0 / 16.0) * g22 ** 3
        )
        return [dg[0], dg[1], dg[2], l1 * dyt_1 + l2 * dyt_2, l1 * dlam_1 + l2 * dlam_2]

    t_grid = np.linspace(0.0, t_P_from_Mt, 300)
    def zero_event(t, y):
        return y[4]
    zero_event.direction = -1
    sol_h = solve_ivp(rhs_sm_full2loop, (0.0, t_P_from_Mt), [g1_Mt, g2_Mt, g3_Mt, yt_Mt, lam_Mt],
                      t_eval=t_grid, events=zero_event, method="DOP853", rtol=1e-11, atol=1e-13)
    _, _, _, ytP, lamP = sol_h.y[:, -1]
    beta_lam_P = rhs_sm_full2loop(t_P_from_Mt, sol_h.y[:, -1])[4]
    mu_zero = M_t * math.exp(float(sol_h.t_events[0][0])) if len(sol_h.t_events[0]) > 0 else float("nan")

    print(f"  2A) Full 2-loop Higgs quartic: lam(M_t)={lam_Mt:.5f} -> lam(M_P)={lamP:+.5f}, "
          f"beta_lam(M_P)={beta_lam_P:+.5f}, mu_0={mu_zero:.2e} GeV")

    def run_model_down(r3, r2, r1, b_vec, B_mat, t_end, label):
        def rhs_m(t, y):
            g1, g2, g3, yt = y
            g = np.array([g1, g2, g3])
            dg = l1 * b_vec * g ** 3 + l2 * g ** 3 * (B_mat @ (g * g) - c_yt * yt * yt)
            dyt = l1 * yt * (4.5 * yt * yt - 8.0 * g3 * g3 - 2.25 * g2 * g2 - 0.85 * g1 * g1)
            return [dg[0], dg[1], dg[2], dyt]

        def eval_K0(K0):
            y0 = [math.sqrt(4 * math.pi / (K0 * r1)), math.sqrt(4 * math.pi / (K0 * r2)),
                  math.sqrt(4 * math.pi / (K0 * r3)), ytP]
            s = solve_ivp(rhs_m, (t_end, 0.0), y0, method="DOP853", rtol=1e-10, atol=1e-12)
            g1, g2, g3, _ = s.y[:, -1]
            a1, a2, a3 = 4 * math.pi / g1 ** 2, 4 * math.pi / g2 ** 2, 4 * math.pi / g3 ** 2
            aem = (5.0 / 3.0) * a1 + a2
            return aem, a2 / aem, 1.0 / a3

        lo, hi = 1.0, 200.0
        for _ in range(44):
            mid = 0.5 * (lo + hi)
            if eval_K0(mid)[0] < alpha_em_inv:
                lo = mid
            else:
                hi = mid
        K0_star = 0.5 * (lo + hi)
        _, s2w, as_m = eval_K0(K0_star)
        print(f"    [{label:38s}] sin^2 tW={s2w:.5f} ({100*(s2w-s2w_pdg)/s2w_pdg:+.2f}%), "
              f"alpha_s={as_m:.4f} ({100*(as_m-as_pdg)/as_pdg:+.2f}%)")
        return {
            "model": label, "K0": float(K0_star),
            "sin2_tW": float(s2w), "sin2_tW_pct_err": float(100 * (s2w - s2w_pdg) / s2w_pdg),
            "alpha_s": float(as_m), "alpha_s_pct_err": float(100 * (as_m - as_pdg) / as_pdg),
        }

    b_2h = np.array([42.0 / 10.0, -3.0, -7.0])
    B_2h = np.array([[208 / 50, 36 / 10, 44 / 5], [12 / 10, 8.0, 12.0], [11 / 10, 9 / 2, -26.0]])

    m_1h = run_model_down(8, 7, 5, b_sm, B_sm, t_P_from_MZ, "SM (n_H=1) + causal 8:7:5 at M_P")
    m_2h = run_model_down(8, 7, 5, b_2h, B_2h, t_P_from_MZ, "2HDM (n_H=2) + causal 8:7:5 at M_P")

    sol_2h = solve_ivp(
        lambda t, y: [
            (l1 * b_2h[i] * y[i] ** 3 + l2 * y[i] ** 3 * (np.dot(B_2h[i], y[:3] ** 2) - c_yt[i] * y[3] ** 2))
            for i in range(3)
        ] + [l1 * y[3] * (4.5 * y[3] ** 2 - 8 * y[2] ** 2 - 2.25 * y[1] ** 2 - 0.85 * y[0] ** 2)],
        (0.0, t_P_from_MZ), [g1_0, g2_0, g3_0, 0.955], method="DOP853", rtol=1e-10, atol=1e-12,
    )
    a1_2h, a2_2h, a3_2h = [4 * math.pi / (sol_2h.y[i, -1] ** 2) for i in range(3)]
    cpf_2h = a1_2h / 2.5
    cpp_2h = a2_2h - 1.5 * cpf_2h
    cff_2h = (a3_2h - cpf_2h) / 1.5

    return {
        "lambda_H_Mt": float(lam_Mt),
        "lambda_H_MP": float(lamP),
        "beta_lam_MP": float(beta_lam_P),
        "mu_zero_GeV": float(mu_zero),
        "higgs_curve_log10_mu": [float(math.log10(M_t * math.exp(t))) for t in t_grid[::6]],
        "higgs_curve_lam": [float(v) for v in sol_h.y[4, ::6]],
        "SM_875_MZ": m_1h,
        "2HDM_875_MZ": m_2h,
        "2HDM_MP_weights": {
            "a1_inv": float(a1_2h), "a2_inv": float(a2_2h), "a3_inv": float(a3_2h),
            "c_ff": float(cff_2h), "c_pp": float(cpp_2h), "c_pf": float(cpf_2h),
            "c_pf_over_thick": float(cpf_2h / (0.5 * (cff_2h + cpp_2h))),
        },
    }


def part3_ko_dim6_and_ncg_axioms():
    print("\n=== PART 3: Exact Connes-Chamseddine Associative Spectral Triple (KO-dim 6) ===")
    c5, cd5 = fermionic_ops(5)
    I32 = np.eye(32, dtype=complex)
    gamma_F = np.diag([1.0 if bin(b).count("1") % 2 == 0 else -1.0 for b in range(32)]).astype(complex)
    x_ops = [c5[k] + cd5[k] for k in range(5)]
    C = x_ops[0] @ x_ops[1] @ x_ops[2] @ x_ops[3] @ x_ops[4]

    c_2_bits = [0b011, 0b101, 0b110]
    s_c = [1.0, -1.0, 1.0]  # Exact Hodge-dual signs matching C |10000>, |01000>, |00100>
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

    def rand_AF(rng):
        lam = complex(rng.standard_normal(), rng.standard_normal())
        q0, q1, q2, q3 = rng.standard_normal(4)
        q_mat = np.array([[q0 + 1j * q3, q2 + 1j * q1], [-q2 + 1j * q1, q0 - 1j * q3]], dtype=complex)
        m_mat = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        return lam, q_mat, m_mat

    rng = np.random.default_rng(7)
    a1, a2 = rand_AF(rng), rand_AF(rng)
    pi_a1, pi_a2 = rep_AF(*a1), rep_AF(*a2)
    pi_prod = rep_AF(a1[0] * a2[0], a1[1] @ a2[1], a1[2] @ a2[2])
    pi_star = rep_AF(np.conj(a1[0]), a1[1].conj().T, a1[2].conj().T)

    hom_err = float(np.max(np.abs(pi_a1 @ pi_a2 - pi_prod)))
    star_err = float(np.max(np.abs(pi_a1.conj().T - pi_star)))
    b_opp = C @ pi_a2.T @ C

    H_rand = rng.standard_normal(2) + 1j * rng.standard_normal(2)
    D_Higgs = H_rand[0] * cd5[3] + np.conj(H_rand[0]) * c5[3] + H_rand[1] * cd5[4] + np.conj(H_rand[1]) * c5[4]
    O_Maj = (c5[0] @ c5[1] @ c5[2] @ c5[3] @ c5[4]) + (cd5[4] @ cd5[3] @ cd5[2] @ cd5[1] @ cd5[0])
    D_tot = D_Higgs + 3.7 * O_Maj

    eps_J2_err = float(np.max(np.abs(C @ C.conj() - I32)))
    eps_JD_err = float(np.max(np.abs(C @ D_tot.conj() @ C - D_tot)))
    eps_Jgam_err = float(np.max(np.abs(C @ gamma_F.conj() + gamma_F @ C)))
    order0_err = float(np.max(np.abs(comm(pi_a1, b_opp))))
    order1_Higgs_err = float(np.max(np.abs(comm(comm(D_Higgs, pi_a1), b_opp))))
    order1_Maj_err = float(np.max(np.abs(comm(comm(O_Maj, pi_a1), b_opp))))
    order1_tot_err = float(np.max(np.abs(comm(comm(D_tot, pi_a1), b_opp))))

    # Explicit verification of Eq. (8) with distinct complex quark and lepton Yukawas (y_u != y_d != y_e != y_nu)
    # and complex Majorana mass M_R:
    P_nc = {nc: np.diag([1.0 if sum((b >> (4 - k)) & 1 for k in range(3)) == nc else 0.0 for b in range(32)]).astype(complex)
            for nc in range(4)}
    P_nw = {nw: np.diag([1.0 if sum((b >> (4 - k)) & 1 for k in range(3, 5)) == nw else 0.0 for b in range(32)]).astype(complex)
            for nw in range(3)}
    yu, yd, ye, ynu = 1.3 + 0.4j, 0.7 - 0.5j, 0.25 + 0.15j, 0.9 - 0.8j
    up_step = P_nw[2] @ (H_rand[0] * cd5[3] + H_rand[1] * cd5[4]) @ P_nw[1]
    dn_step = P_nw[0] @ (np.conj(H_rand[0]) * c5[3] + np.conj(H_rand[1]) * c5[4]) @ P_nw[1]
    D_part = P_nc[1] @ (yu * up_step + yd * dn_step) + P_nc[3] @ (ynu * up_step + ye * dn_step)
    D_part = D_part + D_part.conj().T
    M_R_c = 3.7 + 1.2j
    D_Maj_c = M_R_c * (c5[0] @ c5[1] @ c5[2] @ c5[3] @ c5[4]) + np.conj(M_R_c) * (cd5[4] @ cd5[3] @ cd5[2] @ cd5[1] @ cd5[0])
    D_distinct = D_part + (C @ D_part.conj() @ C) + D_Maj_c
    dist_herm_err = float(np.max(np.abs(D_distinct - D_distinct.conj().T)))
    dist_JD_err = float(np.max(np.abs(C @ D_distinct.conj() @ C - D_distinct)))
    dist_gam_err = float(np.max(np.abs(D_distinct @ gamma_F + gamma_F @ D_distinct)))
    dist_ord1_err = float(np.max(np.abs(comm(comm(D_distinct, pi_a1), b_opp))))
    assert max(dist_herm_err, dist_JD_err, dist_gam_err, dist_ord1_err) < 1e-14

    # Verify exact 12-generator identity between unimodular inner fluctuations u + J u J^-1
    # and the Fock-space SU(3)_c x SU(2)_L x U(1)_Y generators i * lift_u5(T_A)!
    def lift_u5(M):
        out = np.zeros((32, 32), dtype=complex)
        for i in range(5):
            for j in range(5):
                if abs(M[i, j]) > 1e-15:
                    out += M[i, j] * (cd5[i] @ c5[j])
        return out

    sm_gens = build_sm_generators_5()
    su3_match_err = 0.0
    for k in range(8):
        T = sm_gens[k]
        u = rep_AF(0.0, np.zeros((2, 2), dtype=complex), -1j * T[:3, :3].T)
        su3_match_err = max(su3_match_err, float(np.max(np.abs((u + C @ u.conj() @ C) - 1j * lift_u5(T)))))
    su2_match_err = 0.0
    for k in range(8, 11):
        T = sm_gens[k]
        u = rep_AF(0.0, 1j * T[3:, 3:], np.zeros((3, 3), dtype=complex))
        su2_match_err = max(su2_match_err, float(np.max(np.abs((u + C @ u.conj() @ C) - 1j * lift_u5(T)))))
    u_Y = rep_AF(1j, np.zeros((2, 2), dtype=complex), -(1j / 3.0) * np.eye(3, dtype=complex))
    Y_sm_op = lift_u5(np.diag([-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, 0.5, 0.5]).astype(complex))
    y_match_err = float(np.max(np.abs((u_Y + C @ u_Y.conj() @ C) - 2j * Y_sm_op)))

    print(f"  Homomorphism err = {hom_err:.2e}, *-compat err = {star_err:.2e}")
    print(f"  KO-dim 6: J^2=+1 ({eps_J2_err:.2e}), J D_tot=+D_tot J ({eps_JD_err:.2e}), J gam=-gam J ({eps_Jgam_err:.2e})")
    print(f"  NCG axioms: order-0 = {order0_err:.2e}, order-1(Higgs) = {order1_Higgs_err:.2e}, "
          f"order-1(Maj) = {order1_Maj_err:.2e}, order-1(tot) = {order1_tot_err:.2e}")
    print(f"  Distinct complex Yukawas (y_u!=y_d!=y_e!=y_nu, complex M_R): "
          f"herm={dist_herm_err:.2e}, JD={dist_JD_err:.2e}, {{D,gam}}={dist_gam_err:.2e}, order-1={dist_ord1_err:.2e}")
    print(f"  Exact 12-gen Fock vs NCG match: SU(3)={su3_match_err:.2e}, SU(2)={su2_match_err:.2e}, U(1)_Y={y_match_err:.2e}")

    return {
        "homomorphism_err": hom_err, "star_compat_err": star_err,
        "J2_plus1_err": eps_J2_err, "JD_tot_plus_err": eps_JD_err, "Jgamma_minus_err": eps_Jgam_err,
        "KO_dim_mod8": 6,
        "order0_err": order0_err, "order1_Higgs_err": order1_Higgs_err,
        "order1_Maj_err": order1_Maj_err, "order1_tot_err": order1_tot_err,
        "distinct_yukawa_axioms": {
            "herm_err": dist_herm_err, "JD_plus_err": dist_JD_err,
            "anticomm_gamma_err": dist_gam_err, "order1_err": dist_ord1_err,
        },
        "exact_12gen_match": {"SU3_err": su3_match_err, "SU2_err": su2_match_err, "U1Y_err": y_match_err},
    }


def part4_B_minus_L_and_seesaw():
    print("\n=== PART 4: Exact B - L Charge Operator & SU(5)-Singlet Majorana Seesaw ===")
    c5, cd5 = fermionic_ops(5)

    def lift_u5(M):
        out = np.zeros((32, 32), dtype=complex)
        for i in range(5):
            for j in range(5):
                if abs(M[i, j]) > 1e-15:
                    out += M[i, j] * (cd5[i] @ c5[j])
        return out

    Y_sm = lift_u5(np.diag([-1 / 3, -1 / 3, -1 / 3, 0.5, 0.5]).astype(complex))
    N_F = sum(cd5[k] @ c5[k] for k in range(5))
    B_minus_L = (4.0 / 5.0) * Y_sm - (1.0 / 5.0) * (2.0 * N_F - 5.0 * np.eye(32, dtype=complex))

    even_idx = [b for b in range(32) if bin(b).count("1") % 2 == 0]
    expected_BL = {
        (0, 0): ("nu_R^c", +1.0), (2, 0): ("u_R^c", -1.0 / 3.0), (1, 1): ("Q_L", +1.0 / 3.0),
        (0, 2): ("e_R^c", +1.0), (3, 1): ("L_L", -1.0), (2, 2): ("d_R^c", -1.0 / 3.0),
    }
    max_bl_err = 0.0
    bl_table = {}
    for b in even_idx:
        nc = sum((b >> (4 - k)) & 1 for k in range(3))
        nw = sum((b >> (4 - k)) & 1 for k in range(3, 5))
        lbl, tgt = expected_BL[(nc, nw)]
        val = float(np.real(B_minus_L[b, b]))
        max_bl_err = max(max_bl_err, abs(val - tgt))
        bl_table[lbl] = round(val, 6)

    O_Maj = (c5[0] @ c5[1] @ c5[2] @ c5[3] @ c5[4]) + (cd5[4] @ cd5[3] @ cd5[2] @ cd5[1] @ cd5[0])
    su5_err = 0.0
    for a in range(5):
        for b in range(a + 1, 5):
            S = np.zeros((5, 5), dtype=complex); S[a, b] = 0.5; S[b, a] = 0.5
            A = np.zeros((5, 5), dtype=complex); A[a, b] = -0.5j; A[b, a] = 0.5j
            su5_err = max(su5_err, float(np.max(np.abs(comm(O_Maj, lift_u5(S))))),
                          float(np.max(np.abs(comm(O_Maj, lift_u5(A))))))
    for k in range(1, 5):
        H = np.zeros((5, 5), dtype=complex)
        for j in range(k):
            H[j, j] = 1.0
        H[k, k] = -float(k)
        su5_err = max(su5_err, float(np.max(np.abs(comm(O_Maj, lift_u5(H))))))

    maj_create = cd5[4] @ cd5[3] @ cd5[2] @ cd5[1] @ cd5[0]
    delta_BL_err = float(np.max(np.abs(comm(B_minus_L, maj_create) + 2.0 * maj_create)))

    m_D, M_R = 1.0, 1.0e4
    D_tot = m_D * (cd5[4] + c5[4]) + M_R * O_Maj
    eigs_tot = np.sort(np.abs(np.linalg.eigvalsh(D_tot)))
    m_nu_light, m_dirac_min, m_dirac_max, m_nu_heavy = float(eigs_tot[0]), float(eigs_tot[2]), float(eigs_tot[29]), float(eigs_tot[-1])
    seesaw_err = abs(m_nu_light - m_D * m_D / M_R) / (m_D * m_D / M_R)

    print(f"  B - L max err = {max_bl_err:.2e} | |[O_Maj, SU(5)]| = {su5_err:.2e} | Delta(B-L)=+-2 err = {delta_BL_err:.2e}")
    print(f"  Seesaw (m_D=1, M_R=1e4): m_nu = {m_nu_light:.8e} (rel err {seesaw_err:.2e}), 28 Dirac = [{m_dirac_min:.8f}, {m_dirac_max:.8f}]")

    return {
        "B_minus_L_max_err": max_bl_err, "B_minus_L_table": bl_table,
        "O_Maj_SU5_singlet_err": su5_err, "O_Maj_delta_BL_2_err": delta_BL_err,
        "seesaw_m_nu": m_nu_light, "seesaw_rel_err": seesaw_err,
        "all_28_quarks_leptons_dirac_err": max(abs(m_dirac_min - 1.0), abs(m_dirac_max - 1.0)),
    }


def part5_causal_split_classification():
    print("\n=== PART 5: Complete Classification of Non-Trivial Causal 4-Simplex Splits ===")
    faces = [(a, b) for a in range(5) for b in range(a + 1, 5)]
    su5 = []
    for k in range(1, 5):
        H = np.zeros((5, 5), dtype=complex)
        for j in range(k):
            H[j, j] = 1.0
        H[k, k] = -float(k)
        H /= math.sqrt(2.0 * k * (k + 1.0))
        su5.append(H)
    for a, b in faces:
        S = np.zeros((5, 5), dtype=complex); S[a, b] = 0.5; S[b, a] = 0.5
        A = np.zeros((5, 5), dtype=complex); A[a, b] = -0.5j; A[b, a] = 0.5j
        su5.append(S); su5.append(A)

    def centralizer_dim(E_diag):
        E = np.diag(E_diag).astype(complex)
        M2 = np.array([[float(np.real(2 * np.trace(comm(E, X).conj().T @ comm(E, Y)))) for Y in su5] for X in su5])
        eigs = np.linalg.eigvalsh(M2)
        return int(np.sum(np.abs(eigs) < 1e-12)), int(np.sum(np.abs(eigs - 4.0) < 1e-12))

    d14_0, d14_4 = centralizer_dim([1, 1, 1, 1, -1])
    d23_0, d23_4 = centralizer_dim([1, 1, 1, -1, -1])
    print(f"  1 -> 4 split: {d14_0} massless [S(U(4) x U(1)), lacks SU(2)_L], {d14_4} heavy")
    print(f"  2 -> 3 split: {d23_0} massless [(SU(3)_c x SU(2)_L x U(1)_Y)/Z_6], {d23_4} heavy")
    return {
        "split_1to4": {"unbroken_dim": d14_0, "broken_dim": d14_4, "group": "S(U(4) x U(1))"},
        "split_2to3": {"unbroken_dim": d23_0, "broken_dim": d23_4, "group": "(SU(3)_c x SU(2)_L x U(1)_Y)/Z_6"},
    }


def main():
    r1 = part1_causal_directed_half_weight()
    r2 = part2_thresholds_and_higgs_criticality()
    r3 = part3_ko_dim6_and_ncg_axioms()
    r4 = part4_B_minus_L_and_seesaw()
    r5 = part5_causal_split_classification()

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "connes_geometry_and_causal_weights.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "part1_causal_half_weight": r1,
            "part2_thresholds_and_higgs": r2,
            "part3_ko_dim6_ncg": r3,
            "part4_B_minus_L_seesaw": r4,
            "part5_causal_splits": r5,
        }, f, indent=2)
    print("\nSaved results to", out)


if __name__ == "__main__":
    main()
