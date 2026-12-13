"""
Exact Algebraic Verification of Standard Model Quantum Numbers, Kostant Cl(24)
4-Simplex Algebra, and Twistor-Chirality Locking on Graded Quantum 2-Spheres.

Companion script for:
  "The Standard Model from Causal Spacetime Geometry" (Dillon Berger)

Parts:
  1. 32D exterior algebra Lambda*(C^5) -> exact SU(3)_c x SU(2)_L x U(1)_Y
     decomposition of even parity into one complete chiral generation (16 states),
     vanishing of all 6 gauge/gravitational anomalies, and sin^2(theta_W) = 3/8.
  2. Minimal 4-simplex Kostant cubic Dirac operator D_K for SU(5):
     (a) 10-face-only Cl(20) diagnostic (showing the 0.50 Lie-closure defect when
         the 4 Cartan generators are omitted);
     (b) Complete 24D Cl(24) sparse 4096D verification (10 faces + 4 independent
         boundary tetrahedra modulo 4D closure), confirming exact su(5) Lie closure,
         quadratic Casimir C_2 = 15.0 * I_4096, and D_K^2 / 2 = 10.0 = 5(5^2-1)/12.
  3. 128D twistor-chirality lock P_chiral = (1/2)(1 - sgn(h) (x) (-1)^{F_K}):
     exact commutation with SL(2,C) x G_SM, projection 128 -> 64 = 16_L + 16bar_R
     (zero mirror fermions), and Yukawa helicity-flip quantum numbers separating
     color-triplet modes (1..3) from the Higgs doublet (4..5).
"""

import json
import math
import os
from collections import Counter
import numpy as np
import scipy.sparse as sp


def fermionic_ops(n_modes):
    """Return dense 2^n x 2^n Jordan-Wigner operators c_k, c_k^dag."""
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    c_single = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    cd_single = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    c_ops, cd_ops = [], []
    for k in range(n_modes):
        op_c = np.array([[1.0]], dtype=complex)
        op_cd = np.array([[1.0]], dtype=complex)
        for j in range(n_modes):
            if j < k:
                op_c = np.kron(op_c, sz)
                op_cd = np.kron(op_cd, sz)
            elif j == k:
                op_c = np.kron(op_c, c_single)
                op_cd = np.kron(op_cd, cd_single)
            else:
                op_c = np.kron(op_c, I2)
                op_cd = np.kron(op_cd, I2)
        c_ops.append(op_c)
        cd_ops.append(op_cd)
    return c_ops, cd_ops


def sparse_gamma_cl(n_modes):
    """Build 2*n_modes sparse Hermitian Clifford generators gamma_m in 2^n_modes dim."""
    sz = sp.csc_matrix([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    sx = sp.csc_matrix([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sy = sp.csc_matrix([[0.0, -1j], [1j, 0.0]], dtype=complex)
    I2 = sp.eye(2, format="csc", dtype=complex)
    gam = []
    for k in range(n_modes):
        gx = sp.csc_matrix([[1.0]], dtype=complex)
        gy = sp.csc_matrix([[1.0]], dtype=complex)
        for j in range(n_modes):
            if j < k:
                gx = sp.kron(gx, sz, format="csc")
                gy = sp.kron(gy, sz, format="csc")
            elif j == k:
                gx = sp.kron(gx, sx, format="csc")
                gy = sp.kron(gy, sy, format="csc")
            else:
                gx = sp.kron(gx, I2, format="csc")
                gy = sp.kron(gy, I2, format="csc")
        gam.append(gx)
        gam.append(gy)
    return gam


def comm(A, B):
    return A @ B - B @ A


def anticomm(A, B):
    return A @ B + B @ A


def part1_exact_sm_generation_32d():
    print("=== PART 1: Exact 32D Exterior Algebra Lambda*(C^5) -> 1 Chiral SM Generation ===")
    c, cd = fermionic_ops(5)
    dim = 32
    I32 = np.eye(dim, dtype=complex)

    max_car_err = 0.0
    for i in range(5):
        for j in range(5):
            max_car_err = max(max_car_err, float(np.max(np.abs(anticomm(c[i], cd[j]) - (1.0 if i == j else 0.0) * I32))))
            max_car_err = max(max_car_err, float(np.max(np.abs(anticomm(c[i], c[j])))))

    def lift_u5(M):
        out = np.zeros((dim, dim), dtype=complex)
        for i in range(5):
            for j in range(5):
                if abs(M[i, j]) > 1e-15:
                    out += M[i, j] * (cd[i] @ c[j])
        return out

    gm_3 = [
        np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=complex) / 2,
        np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=complex) / 2,
        np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=complex) / 2,
        np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=complex) / 2,
        np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], dtype=complex) / 2,
        np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=complex) / 2,
        np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=complex) / 2,
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=complex) / (2 * math.sqrt(3)),
    ]
    T_su3 = []
    for g in gm_3:
        M5 = np.zeros((5, 5), dtype=complex)
        M5[:3, :3] = g
        T_su3.append(lift_u5(M5))

    pauli = [
        np.array([[0, 1], [1, 0]], dtype=complex) / 2,
        np.array([[0, -1j], [1j, 0]], dtype=complex) / 2,
        np.array([[1, 0], [0, -1]], dtype=complex) / 2,
    ]
    T_su2 = []
    for p in pauli:
        M5 = np.zeros((5, 5), dtype=complex)
        M5[3:, 3:] = p
        T_su2.append(lift_u5(M5))

    M_Y = np.diag([-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, +0.5, +0.5]).astype(complex)
    Y_op = lift_u5(M_Y)
    Q_em = T_su2[2] + Y_op

    max_comm_err = 0.0
    for Ta in T_su3:
        max_comm_err = max(max_comm_err, float(np.max(np.abs(comm(Ta, Y_op)))))
        for Ti in T_su2:
            max_comm_err = max(max_comm_err, float(np.max(np.abs(comm(Ta, Ti)))))
    for Ti in T_su2:
        max_comm_err = max(max_comm_err, float(np.max(np.abs(comm(Ti, Y_op)))))

    C2_su2 = sum(T @ T for T in T_su2)
    even_idx = [b for b in range(dim) if bin(b).count("1") % 2 == 0]
    odd_idx = [b for b in range(dim) if bin(b).count("1") % 2 == 1]

    def classify_sector(indices):
        mults = Counter()
        for b in indices:
            c2 = round(float(np.real(C2_su2[b, b])), 4)
            y = round(float(np.real(Y_op[b, b])), 4)
            nc = sum((b >> (4 - k)) & 1 for k in range(3))
            d3 = {0: "1", 3: "1", 1: "3", 2: "3bar"}[nc]
            d2 = "1" if abs(c2) < 1e-3 else "2"
            mults[(d3, d2, y)] += 1
        return dict(mults)

    even_mults = classify_sector(even_idx)
    odd_mults = classify_sector(odd_idx)

    P16 = np.zeros((dim, 16), dtype=complex)
    for k, b in enumerate(even_idx):
        P16[b, k] = 1.0
    Y16 = P16.conj().T @ Y_op @ P16
    T3_16 = P16.conj().T @ T_su2[2] @ P16
    Q16 = P16.conj().T @ Q_em @ P16
    Tsu3_16 = [P16.conj().T @ T @ P16 for T in T_su3]
    Tsu2_16 = [P16.conj().T @ T @ P16 for T in T_su2]

    anom_grav_Y = float(np.real(np.trace(Y16)))
    anom_Y3 = float(np.real(np.trace(Y16 @ Y16 @ Y16)))
    anom_su3_Y = max(abs(np.trace(Ta @ Tb @ Y16)) for Ta in Tsu3_16 for Tb in Tsu3_16)
    anom_su2_Y = max(abs(np.trace(Ti @ Tj @ Y16)) for Ti in Tsu2_16 for Tj in Tsu2_16)
    anom_su3_cube = max(abs(np.trace(Ta @ anticomm(Tb, Tc))) for Ta in Tsu3_16 for Tb in Tsu3_16 for Tc in Tsu3_16)
    n_su2_doublets = sum(cnt // 2 for (d3, d2, y), cnt in even_mults.items() if d2 == "2")
    sin2_thetaW = float(np.real(np.trace(T3_16 @ T3_16) / np.trace(Q16 @ Q16)))

    print(f"  CAR error = {max_car_err:.2e}, [SU3, SU2, Y] comm error = {max_comm_err:.2e}")
    for key, cnt in sorted(even_mults.items()):
        print(f"    {str(key):22s}: {cnt} states")
    print(f"  Anomalies on 16D: Tr(Y)={anom_grav_Y:.2e}, Tr(Y^3)={anom_Y3:.2e}, "
          f"SU3^2Y={anom_su3_Y:.2e}, SU2^2Y={anom_su2_Y:.2e}, SU3^3={anom_su3_cube:.2e}, N_dbl={n_su2_doublets}")
    print(f"  Unification Weinberg angle: sin^2(theta_W) = {sin2_thetaW:.12f} (exact 3/8)")

    return {
        "max_car_err": max_car_err,
        "max_comm_err": max_comm_err,
        "even_16_multiplets": {str(k): v for k, v in even_mults.items()},
        "odd_16bar_multiplets": {str(k): v for k, v in odd_mults.items()},
        "anomalies": {
            "Tr_Y": anom_grav_Y, "Tr_Y3": anom_Y3, "SU3_sq_Y": float(anom_su3_Y),
            "SU2_sq_Y": float(anom_su2_Y), "SU3_cube": float(anom_su3_cube),
            "n_SU2_doublets": n_su2_doublets,
        },
        "sin2_thetaW_unif": sin2_thetaW,
    }


def part2_4simplex_kostant_cl24():
    print("\n=== PART 2: Minimal 4-Simplex Kostant SU(5) Algebra: Cl(20) Defect vs Exact Cl(24) (4096D) ===")
    faces = [(a, b) for a in range(5) for b in range(a + 1, 5)]
    su5_fund = []
    for k in range(1, 5):
        H = np.zeros((5, 5), dtype=complex)
        for j in range(k):
            H[j, j] = 1.0
        H[k, k] = -float(k)
        H /= math.sqrt(2.0 * k * (k + 1.0))
        su5_fund.append(H)
    for a, b in faces:
        S = np.zeros((5, 5), dtype=complex); S[a, b] = 0.5; S[b, a] = 0.5
        A = np.zeros((5, 5), dtype=complex); A[a, b] = -0.5j; A[b, a] = 0.5j
        su5_fund.append(S)
        su5_fund.append(A)

    gram = np.array([[np.real(np.trace(X @ Y)) for Y in su5_fund] for X in su5_fund])
    gram_err = float(np.max(np.abs(gram - 0.5 * np.eye(24))))

    f_abc = np.zeros((24, 24, 24), dtype=float)
    for A in range(24):
        for B in range(24):
            C_mat = comm(su5_fund[A], su5_fund[B])
            for C in range(24):
                f_abc[A, B, C] = float(np.real(-2.0j * np.trace(C_mat @ su5_fund[C])))

    # 2A. 10-face-only Cl(20) diagnostic (omitting the 4 Cartan generators -> closure defect 0.50):
    gam20 = sparse_gamma_cl(10)
    T_20 = []
    for A in range(24):
        T = sp.csc_matrix((1024, 1024), dtype=complex)
        for m in range(20):
            for n in range(m + 1, 20):
                coeff = f_abc[A, 4 + m, 4 + n]
                if abs(coeff) > 1e-12:
                    T = T + (-0.5j * coeff) * (gam20[m] @ gam20[n])
        T_20.append(T)
    cl20_lie_defect = 0.0
    for A in [4, 5, 10]:
        for B in [5, 6, 11]:
            lhs = T_20[A] @ T_20[B] - T_20[B] @ T_20[A]
            rhs = sp.csc_matrix((1024, 1024), dtype=complex)
            for C in range(24):
                if abs(f_abc[A, B, C]) > 1e-12:
                    rhs = rhs + (1j * f_abc[A, B, C]) * T_20[C]
            diff = (lhs - rhs).data
            if diff.size:
                cl20_lie_defect = max(cl20_lie_defect, float(np.max(np.abs(diff))))

    # 2B. Complete 24D Cl(24) (10 triangular faces = 20 roots + 4 independent boundary tetrahedra = 4 Cartans):
    #     dim(Spin(24) spinor) = 2^12 = 4096 = 4 x 1024 (4 copies of irreducible self-conjugate R_rho(SU(5))).
    gam24 = sparse_gamma_cl(12)
    dim24 = 4096
    T_24 = []
    for A in range(24):
        T = sp.csc_matrix((dim24, dim24), dtype=complex)
        for m in range(24):
            for n in range(m + 1, 24):
                coeff = f_abc[A, m, n]
                if abs(coeff) > 1e-12:
                    T = T + (-0.5j * coeff) * (gam24[m] @ gam24[n])
        T_24.append(T.tocsc())

    # Verify exact su(5) Lie closure on Cl(24) across ALL 24 x 24 generator pairs:
    cl24_lie_err = 0.0
    for A in range(24):
        for B in range(A + 1, 24):
            lhs = T_24[A] @ T_24[B] - T_24[B] @ T_24[A]
            rhs = sp.csc_matrix((dim24, dim24), dtype=complex)
            for C in range(24):
                if abs(f_abc[A, B, C]) > 1e-12:
                    rhs = rhs + (1j * f_abc[A, B, C]) * T_24[C]
            diff = (lhs - rhs).data
            if diff.size:
                cl24_lie_err = max(cl24_lie_err, float(np.max(np.abs(diff))))

    # Verify exact Casimir C_2 = (1/8) N_c (N_c^2 - 1) = 15.0 * I_4096:
    C2_24 = sp.csc_matrix((dim24, dim24), dtype=complex)
    for T in T_24:
        C2_24 = C2_24 + (T @ T)
    c2_diff = (C2_24 - 15.0 * sp.eye(dim24, format="csc")).data
    cl24_c2_err = float(np.max(np.abs(c2_diff))) if c2_diff.size else 0.0

    # Kostant cubic Dirac operator D_K = (i / (6 sqrt(2))) sum_{A,B,C} f_{ABC} gamma_A gamma_B gamma_C
    # = (i / sqrt(2)) sum_{A<B<C} f_{ABC} gamma_A gamma_B gamma_C, normalized so that with Tr(X_A X_B) = 1/2
    # it obeys D_K^2 = (N (N^2 - 1) / 12) * I_4096 = 10.0 * I_4096 (N = 5).
    D_K = sp.csc_matrix((dim24, dim24), dtype=complex)
    n_triples = 0
    for A in range(24):
        for B in range(A + 1, 24):
            for C in range(B + 1, 24):
                val = f_abc[A, B, C]
                if abs(val) > 1e-12:
                    n_triples += 1
                    D_K = D_K + (1j * val / math.sqrt(2.0)) * (gam24[A] @ gam24[B] @ gam24[C])
    D_K = D_K.tocsc()
    DK_sq = (D_K @ D_K).tocsc()
    dk_diag = np.real(DK_sq.diagonal())
    dk_sq_val = float(np.mean(dk_diag))
    dk_sq_spread = float(np.max(dk_diag) - np.min(dk_diag))
    dk_off = (DK_sq - sp.diags(DK_sq.diagonal(), format="csc")).data
    dk_off_err = float(np.max(np.abs(dk_off))) if dk_off.size else 0.0

    dk_comm_err = 0.0
    for T in T_24:
        d = (D_K @ T - T @ D_K).data
        if d.size:
            dk_comm_err = max(dk_comm_err, float(np.max(np.abs(d))))

    # Check vector-like symmetry of hypercharge Y on 4096D (Cartan generators are diagonal!):
    M_Y = np.diag([-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, +0.5, +0.5]).astype(complex)
    y_coeffs = [2.0 * float(np.real(np.trace(M_Y @ su5_fund[k]))) for k in range(4)]
    Y_24 = sp.csc_matrix((dim24, dim24), dtype=complex)
    for k in range(4):
        Y_24 = Y_24 + y_coeffs[k] * T_24[k]
    y_eigs = np.round(np.real(Y_24.diagonal()), 5)
    y_counts = Counter(y_eigs.tolist())
    max_asym = max(abs(y_counts[y] - y_counts[-y]) for y in y_counts)

    print(f"  su(5) basis Gram err = {gram_err:.2e}")
    print(f"  10-face Cl(20) Lie-closure defect (missing 4 Cartans): {cl20_lie_defect:.2f}")
    print(f"  Complete Cl(24) (4096D = 4 x R_rho(SU(5))): Lie err = {cl24_lie_err:.2e}, C2(15.0) err = {cl24_c2_err:.2e}")
    print(f"  Kostant cubic Dirac D_K ({n_triples} nonzero triples): D_K^2 = {dk_sq_val:.12f} (exact 10.0), "
          f"spread = {dk_sq_spread:.2e}, off-diag = {dk_off_err:.2e}, |[D_K, T_A]| = {dk_comm_err:.2e}")
    print(f"  Hypercharge asymmetry on 4096D = {max_asym} (strictly self-conjugate / vector-like)")

    return {
        "gram_err": gram_err,
        "cl20_missing_cartan_lie_defect": cl20_lie_defect,
        "cl24_dim": dim24,
        "cl24_lie_err": cl24_lie_err,
        "cl24_c2_target": 15.0,
        "cl24_c2_err": cl24_c2_err,
        "cl24_n_triples": n_triples,
        "cl24_dk_sq_val": dk_sq_val,
        "cl24_dk_sq_spread": dk_sq_spread,
        "cl24_dk_offdiag_err": dk_off_err,
        "cl24_dk_comm_err": dk_comm_err,
        "hypercharge_asymmetry_4096D": int(max_asym),
    }


def part3_twistor_chirality_and_higgs():
    print("\n=== PART 3: Exact 128D Twistor-Chirality Lock & Yukawa Scalar Modes ===")
    s1 = np.array([[0, 1], [1, 0]], dtype=complex)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    s3 = np.array([[1, 0], [0, -1]], dtype=complex)
    I2, Z2 = np.eye(2, dtype=complex), np.zeros((2, 2), dtype=complex)

    def blk(A, B):
        return np.block([[A, Z2], [Z2, B]])

    L_weyl = [blk(0.5 * s, 0.5 * s) for s in (s1, s2, s3)]
    K_weyl = [blk(-0.5j * s, +0.5j * s) for s in (s1, s2, s3)]
    sgn_h = blk(-I2, +I2)

    sl2c_err = 0.0
    for i in range(3):
        sl2c_err = max(sl2c_err, float(np.max(np.abs(comm(sgn_h, L_weyl[i])))))
        sl2c_err = max(sl2c_err, float(np.max(np.abs(comm(sgn_h, K_weyl[i])))))
    sl2c_err = max(sl2c_err, float(np.max(np.abs(comm(K_weyl[0], K_weyl[1]) + 1j * L_weyl[2]))))

    c5, cd5 = fermionic_ops(5)
    I32 = np.eye(32, dtype=complex)
    gamma_F = np.diag([1.0 if bin(b).count("1") % 2 == 0 else -1.0 for b in range(32)]).astype(complex)
    I128 = np.eye(128, dtype=complex)
    P_chiral = 0.5 * (I128 - np.kron(sgn_h, gamma_F))
    proj_err = float(np.max(np.abs(P_chiral @ P_chiral - P_chiral)))
    dim_chiral = int(round(float(np.real(np.trace(P_chiral)))))

    def lift_u5(M):
        out = np.zeros((32, 32), dtype=complex)
        for i in range(5):
            for j in range(5):
                if abs(M[i, j]) > 1e-15:
                    out += M[i, j] * (cd5[i] @ c5[j])
        return out

    M_Y = np.diag([-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, +0.5, +0.5]).astype(complex)
    Y32 = lift_u5(M_Y)
    T3_32 = lift_u5(np.diag([0, 0, 0, 0.5, -0.5]).astype(complex))
    T1_32 = lift_u5(np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0.5], [0, 0, 0, 0.5, 0]], dtype=complex))

    comm_chiral_err = 0.0
    for G in L_weyl + K_weyl:
        comm_chiral_err = max(comm_chiral_err, float(np.max(np.abs(comm(P_chiral, np.kron(G, I32))))))
    for G_int in (Y32, T3_32, T1_32):
        comm_chiral_err = max(comm_chiral_err, float(np.max(np.abs(comm(P_chiral, np.kron(np.eye(4), G_int))))))

    M_tw = np.block([[Z2, I2], [I2, Z2]])
    scalar_qnums = []
    for k in range(5):
        yuk_op = np.kron(M_tw, cd5[k] + c5[k])
        yuk_comm = float(np.max(np.abs(comm(P_chiral, yuk_op))))
        cY = comm(Y32, cd5[k])
        y_k = float(np.real(np.vdot(cd5[k], cY) / np.vdot(cd5[k], cd5[k])))
        cT3 = comm(T3_32, cd5[k])
        t3_k = float(np.real(np.vdot(cd5[k], cT3) / np.vdot(cd5[k], cd5[k])))
        role = "Color-triplet scalar (3, 1)_{-1/3}" if k < 3 else "SM Higgs doublet (1, 2)_{+1/2}"
        scalar_qnums.append({"mode": k + 1, "Y": round(y_k, 4), "T3": round(t3_k, 4),
                             "comm_P_chiral": yuk_comm, "role": role})

    print(f"  SL(2,C) err = {sl2c_err:.2e}, P_chiral err = {proj_err:.2e}, dim = {dim_chiral} (16_L + 16bar_R)")
    print(f"  [P_chiral, SL(2,C) x G_SM] = {comm_chiral_err:.2e}")
    for row in scalar_qnums:
        print(f"    mode {row['mode']}: Y={row['Y']:+6.3f}, T3={row['T3']:+5.2f}, |[P, Yuk]|={row['comm_P_chiral']:.1e} -> {row['role']}")

    return {
        "sl2c_err": sl2c_err, "proj_err": proj_err, "dim_chiral": dim_chiral,
        "comm_chiral_err": comm_chiral_err, "yukawa_scalars": scalar_qnums,
    }


def main():
    r1 = part1_exact_sm_generation_32d()
    r2 = part2_4simplex_kostant_cl24()
    r3 = part3_twistor_chirality_and_higgs()

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "simplex_algebra_and_anomalies.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "part1_32D_sm_generation": r1,
            "part2_4simplex_kostant_cl24": r2,
            "part3_128D_chiral_higgs": r3,
        }, f, indent=2)
    print("\nSaved results to", out)


if __name__ == "__main__":
    main()
