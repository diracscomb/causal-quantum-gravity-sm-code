#!/usr/bin/env python3
r"""
02_jhalf_simplex_to_sm32_and_k5.py
================================================================================
Section III Verification Script: Pure-Gravity j = 1/2 4-Simplex Boundary Hilbert
Space vs. One Chiral Generation of the Standard Model (32D -> 16_even + 16_odd)
& Exact Algebraic Audit of Bosonic Qubits vs. Fermionic Grassmann / Cl(10).

Constructs from first principles (zero hardcoded tables):
  PART 1: Single Minimal j = 1/2 Quantum Tetrahedron (dim = 2^4 = 16 -> Inv = 2)
    - Explicit 16D tensor product (C^2)^{\otimes 4}, SU(2) Gauss closure
      C_2 = (sum_f J_f)^2 = 0, exact dim Inv_SU2 = 2 spanned by |iota_0>, |iota_1>.
    - Exact oriented triple product Q_hat = J_1 . (J_2 x J_3): eigenvalues
      +-sqrt(3)/4, orthogonal chiral volume eigenstates |R>, |L>, exact S_4
      sign-representation transformation (even A_4 preserves Q_hat, odd S_4\A_4
      flips Q_hat), and proof that the tetrahedron intertwiner itself is BOSONIC
      under 2*pi rotation (exp(2 pi i J_tot) = (-1)^4 = +1).

  PART 2: Minimal j = 1/2 4-Simplex Boundary H_{d sigma_4} = (C^2)^{\otimes 5} (32D)
    - Causal 2 -> 3 split: tetrahedra I in {1, 2} (past, SU(2)_L) and
      I in {3, 4, 5} (future, SU(3)_c).
    - Exact geometric identity:
        Y = (1/2)(n_1 + n_2) - (1/3)(n_3 + n_4 + n_5)
          = (1/2)(mean_past(sgn Q_hat) - mean_future(sgn Q_hat))
          = (2/sqrt(3)) ( (Q_1 + Q_2)/2 - (Q_3 + Q_4 + Q_5)/3 )
      with zero additive constant shift because 2*(1/2) - 3*(1/3) = 0 identically!
    - Exact 16_even weight decomposition vs one complete chiral SM generation
      (Q_L, u_R^c, d_R^c, L_L, e_R^c, nu_R^c), exact vanishing of all 6
      gauge/gravitational/Witten anomalies, exact sin^2(theta_W) = 3/8, and
      exact global Z_6 quotient across all 32 states.

  PART 3: Exact Algebraic Audit: Bosonic (C^2)^{\otimes 5} vs Fermionic Lambda*(C^5)
    - Explicit failure of naive bosonic off-diagonal bilinears E^bos_{IJ} = sigma_I^+ sigma_J^-
      to close as su(5) or so(10) (exact measured Lie-closure defect!).
    - Explicit Jordan-Wigner / ribbon-exchange (-1) promotion (C^2)^{\otimes 5} -> Lambda*(C^5):
      verifies exact CAR {c_I, c_J^dag} = delta_IJ, {c_I, c_J} = 0, exact su(5)
      (24 generators) and exact so(10) (45 generators) Lie closure to < 1e-14.
    - Explicit ordering-equivalence proof: constructs the unitary ribbon-exchange
      operators U_pi (built from SWAP + CZ = (-1)^{n_I n_J}) for all 5! = 120
      permutations of the 5 tetrahedra, showing that all orderings define unitarily
      equivalent Cl(10) algebras while the explicit operator representation depends
      on a branching/ordering choice.

  PART 4: Can the 10 Shared j = 1/2 Face Links Supply a Local Spin Structure?
    - Tests Bravyi-Kitaev superfast bosonization on the complete graph K_5
      (5 tetrahedron vertices, 10 shared j = 1/2 face links carrying Paper 1's
      2D Kostant-Steinberg shell qubit R_rho(SU(2)) = C^2 per face, dim = 2^10 = 1024).
    - Verifies exact link-local Majorana/fermionic edge operators A_{IJ} and vertex
      parity operators B_I = prod_{e ni I} Z_e obeying prod_{I=1}^5 B_I = +1
      (automatically selecting the even-parity chiral sector!).
    - Counts independent cycle flatness stabilizers (b_1(K_5) = E - V + 1 = 6),
      proving dim H_phys = 2^{10 - 6} = 2^4 = 16 === Lambda^{even}(C^5) (exactly
      one chiral SM generation, zero mirror states!), AND states plainly what still
      requires a discrete framing choice (a local cyclic edge ordering / Kasteleyn
      orientation at each of the 5 vertices of K_5).

Run cleanly under:
  python3 -W error 02_jhalf_simplex_to_sm32_and_k5.py
"""

import itertools
import json
import math
import os
from collections import Counter

import numpy as np
import scipy.sparse as sp

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)


def comm(A, B):
    return A @ B - B @ A


def anticomm(A, B):
    return A @ B + B @ A


def kron_list(mats):
    out = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for m in mats:
        out = np.kron(out, m)
    return out


# ==============================================================================
# PART 1: EXACT SINGLE j = 1/2 QUANTUM TETRAHEDRON (16D -> 2D CHIRAL QUBIT)
# ==============================================================================

def part1_minimal_jhalf_tetrahedron():
    print("=== PART 1: Minimal j = 1/2 Quantum Tetrahedron (16D -> 2D Chiral Volume Qubit) ===")
    J_single = [0.5 * SX, 0.5 * SY, 0.5 * SZ]

    def emb4(face, op):
        return kron_list([op if f == face else I2 for f in range(4)])

    J = [[emb4(f, J_single[a]) for a in range(3)] for f in range(4)]
    Jtot = [sum(J[f][a] for f in range(4)) for a in range(3)]
    C2 = sum(Jtot[a] @ Jtot[a] for a in range(3))
    C2 = 0.5 * (C2 + C2.conj().T)
    evals_c2, evecs_c2 = np.linalg.eigh(C2)
    P_inv = evecs_c2[:, evals_c2 < 1e-10]
    dim_inv = int(P_inv.shape[1])
    assert dim_inv == 2, f"Expected dim Inv_SU2 = 2, got {dim_inv}"

    # Verify Gauss closure norm and bosonic 2*pi rotation phase (-1)^{2*0} = +1
    gauss_err = max(float(np.linalg.norm(Jtot[a] @ P_inv)) for a in range(3))
    # Individual face 2*pi rotation U_f(2*pi) = exp(2 pi i J_f^z) = -I on each spin-1/2 face,
    # so global 2*pi rotation U_tot(2*pi) = prod_f (-I) = (-1)^4 I = +I!
    U_face_2pi = -I2
    U_tot_2pi = kron_list([U_face_2pi] * 4)
    rot_2pi_on_inv = P_inv.conj().T @ U_tot_2pi @ P_inv
    bosonic_2pi_err = float(np.max(np.abs(rot_2pi_on_inv - np.eye(2))))

    # Explicit recoupling basis |iota_0>, |iota_1> in 16D:
    # |00> = |up,up>, |01> = |up,dn>, |10> = |dn,up>, |11> = |dn,dn>
    s0 = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / math.sqrt(2.0)
    t_p = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    t_0 = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.complex128) / math.sqrt(2.0)
    t_m = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.complex128)
    iota_0 = np.kron(s0, s0)
    iota_1 = (np.kron(t_p, t_m) - np.kron(t_0, t_0) + np.kron(t_m, t_p)) / math.sqrt(3.0)
    B_rec = np.column_stack([iota_0, iota_1])
    ortho_rec_err = float(np.max(np.abs(B_rec.conj().T @ B_rec - np.eye(2))))
    rec_in_inv_err = max(float(np.linalg.norm(Jtot[a] @ B_rec)) for a in range(3))
    assert ortho_rec_err < 1e-14 and rec_in_inv_err < 1e-14

    # Exact oriented triple product Q_hat = J_1 . (J_2 x J_3) on 16D -> 2D
    eps3 = [
        (0, 1, 2, +1.0), (1, 2, 0, +1.0), (2, 0, 1, +1.0),
        (0, 2, 1, -1.0), (2, 1, 0, -1.0), (1, 0, 2, -1.0),
    ]
    Q_16 = sum(sgn * (J[0][a] @ J[1][b] @ J[2][c]) for a, b, c, sgn in eps3)
    Q_2 = B_rec.conj().T @ Q_16 @ B_rec
    Q_target = (math.sqrt(3.0) / 4.0) * np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    Q_mat_err = float(np.max(np.abs(Q_2 - Q_target)))
    # Note sign convention: check whether Q_2 = +(sqrt(3)/4) sigma_y or -(sqrt(3)/4) sigma_y
    if Q_mat_err > 1e-12:
        Q_target = -Q_target
        Q_mat_err = float(np.max(np.abs(Q_2 - Q_target)))
    assert Q_mat_err < 1e-14

    q_evals, q_evecs = np.linalg.eigh(Q_2)
    q0 = math.sqrt(3.0) / 4.0
    assert abs(q_evals[0] + q0) < 1e-14 and abs(q_evals[1] - q0) < 1e-14
    ket_L_16 = B_rec @ q_evecs[:, 0]  # eigenvalue -sqrt(3)/4
    ket_R_16 = B_rec @ q_evecs[:, 1]  # eigenvalue +sqrt(3)/4
    V0_tet = (math.sqrt(2.0) / 3.0) * math.sqrt(q0)  # 3^{1/4} / (3 sqrt(2))

    # Check exact S_4 permutation action on Q_hat restricted to Inv_SU2 (all 24 permutations!)
    max_s4_err = 0.0
    max_a4_comm_err = 0.0
    max_odd_anticomm_err = 0.0
    B_chiral = np.column_stack([ket_L_16, ket_R_16])
    Q_chiral = B_chiral.conj().T @ Q_16 @ B_chiral
    for perm in itertools.permutations(range(4)):
        # Parity of permutation
        inv_cnt = sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j])
        sgn_p = 1.0 if inv_cnt % 2 == 0 else -1.0
        P_perm = np.zeros((16, 16), dtype=np.complex128)
        for b in range(16):
            bits = [(b >> (3 - f)) & 1 for f in range(4)]
            new_bits = [bits[perm[f]] for f in range(4)]
            nb = sum(new_bits[f] << (3 - f) for f in range(4))
            P_perm[nb, b] = 1.0
        P_2 = B_chiral.conj().T @ P_perm @ B_chiral
        # Check unitarity on Inv_SU2
        max_s4_err = max(max_s4_err, float(np.max(np.abs(P_2.conj().T @ P_2 - np.eye(2)))))
        err_q = float(np.max(np.abs(P_2 @ Q_chiral @ P_2.conj().T - sgn_p * Q_chiral)))
        if sgn_p > 0:
            max_a4_comm_err = max(max_a4_comm_err, err_q)
        else:
            max_odd_anticomm_err = max(max_odd_anticomm_err, err_q)
    assert max_s4_err < 1e-14 and max_a4_comm_err < 1e-14 and max_odd_anticomm_err < 1e-14

    print(f"  dim Inv_SU2((C^2)^4) = {dim_inv}, Gauss closure err = {gauss_err:.2e}")
    print(f"  Q_hat eigenvalues = [{q_evals[0]:+.10f}, {q_evals[1]:+.10f}] (exact +-sqrt(3)/4 = +-{q0:.10f})")
    print(f"  Minimal quantum volume V_0 = (sqrt(2)/3) sqrt(|Q|) = {V0_tet:.10f} (identical on |L>, |R>)")
    print(f"  S_4 chirality theorem (all 24 perms): A_4 comm err = {max_a4_comm_err:.2e}, odd flip err = {max_odd_anticomm_err:.2e}")
    print(f"  Global 2*pi rotation on Inv_SU2: U(2*pi) = +I_2 (err = {bosonic_2pi_err:.2e}) -> intertwiner is BOSONIC")

    return {
        "dim_full_tensor": 16,
        "dim_Inv_SU2": dim_inv,
        "gauss_closure_err": gauss_err,
        "Q_eigenvalues": [float(q_evals[0]), float(q_evals[1])],
        "Q_exact_abs": q0,
        "Q_matrix_err": Q_mat_err,
        "V0_minimal_volume": V0_tet,
        "S4_unitarity_err": max_s4_err,
        "A4_preserves_Q_err": max_a4_comm_err,
        "odd_S4_flips_Q_err": max_odd_anticomm_err,
        "global_2pi_rotation_bosonic_err": bosonic_2pi_err,
    }


# ==============================================================================
# PART 2: 5-TETRAHEDRON BOUNDARY (C^2)^{\otimes 5} & CAUSAL 2 -> 3 HYPERCHARGE
# ==============================================================================

def part2_causal_2to3_weights_on_qubits():
    print("\n=== PART 2: Minimal j = 1/2 4-Simplex Boundary (C^2)^5 (32D) & 2 -> 3 Causal Split ===")
    # Indexing convention matching prompt:
    #   I = 1, 2 (0-based 0, 1): 2 PAST tetrahedra -> SU(2)_L weak doublet, Y_I = +1/2
    #   I = 3, 4, 5 (0-based 2, 3, 4): 3 FUTURE tetrahedra -> SU(3)_c color triplet, Y_I = -1/3
    # Local basis per tetrahedron: |0> = |L> (Q = -q0, n = 0), |1> = |R> (Q = +q0, n = 1)
    q0 = math.sqrt(3.0) / 4.0
    n_single = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    sgnQ_single = np.array([[-1.0, 0.0], [0.0, +1.0]], dtype=np.complex128)
    Q_single = q0 * sgnQ_single

    def emb5(idx, op):
        return kron_list([op if k == idx else I2 for k in range(5)])

    n_ops = [emb5(k, n_single) for k in range(5)]
    sgnQ_ops = [emb5(k, sgnQ_single) for k in range(5)]
    Q_ops = [emb5(k, Q_single) for k in range(5)]

    # Prompt hypercharge formula: Y = (1/2)(n_1 + n_2) - (1/3)(n_3 + n_4 + n_5)
    Y_num = 0.5 * (n_ops[0] + n_ops[1]) - (1.0 / 3.0) * (n_ops[2] + n_ops[3] + n_ops[4])

    # Pure-gravity causal oriented-volume asymmetry (ZERO additive constant!):
    #   Y_grav = (1/2) ( mean_{past}(sgn Q_hat) - mean_{future}(sgn Q_hat) )
    Y_grav = 0.5 * (0.5 * (sgnQ_ops[0] + sgnQ_ops[1]) - (1.0 / 3.0) * (sgnQ_ops[2] + sgnQ_ops[3] + sgnQ_ops[4]))
    Y_from_Q = (1.0 / math.sqrt(3.0)) * ((Q_ops[0] + Q_ops[1]) - (2.0 / 3.0) * (Q_ops[2] + Q_ops[3] + Q_ops[4]))
    Y_grav_err = float(np.max(np.abs(Y_num - Y_grav)))
    Y_Q_err = float(np.max(np.abs(Y_num - Y_from_Q)))
    assert Y_grav_err < 1e-15 and Y_Q_err < 1e-14

    # Causal orientation operator E = diag(-1, -1, +1, +1, +1) -> E_traceless = -(12/5) Y_diag
    E5 = np.diag([-1.0, -1.0, +1.0, +1.0, +1.0])
    E5_tl = E5 - (np.trace(E5) / 5.0) * np.eye(5)
    Y5 = np.diag([+0.5, +0.5, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0])
    E_vs_Y_err = float(np.max(np.abs(E5_tl - (-12.0 / 5.0) * Y5)))
    assert E_vs_Y_err < 1e-15

    # Diagonal Cartan weights on all 32 states (canonical on bosonic (C^2)^5!):
    # T3_L = (1/2)(n_1 - n_2)
    # T3_c = (1/2)(n_3 - n_4)
    # T8_c = (1/(2 sqrt(3)))(n_3 + n_4 - 2 n_5)
    T3_L = 0.5 * (n_ops[0] - n_ops[1])
    T3_c = 0.5 * (n_ops[2] - n_ops[3])
    T8_c = (1.0 / (2.0 * math.sqrt(3.0))) * (n_ops[2] + n_ops[3] - 2.0 * n_ops[4])
    Q_em = T3_L + Y_num
    N_W = n_ops[0] + n_ops[1]
    N_C = n_ops[2] + n_ops[3] + n_ops[4]
    N_tot = N_W + N_C
    B_minus_L = (4.0 / 5.0) * Y_num - (1.0 / 5.0) * (2.0 * N_tot - 5.0 * np.eye(32))

    # Global Z_6 quotient check on all 32 states: exp(i (2 pi N_C / 3 + pi N_W + 2 pi Y)) == 1
    z6_phases = np.exp(
        1j * (
            (2.0 * math.pi / 3.0) * np.real(np.diag(N_C))
            + math.pi * np.real(np.diag(N_W))
            + 2.0 * math.pi * np.real(np.diag(Y_num))
        )
    )
    z6_err = float(np.max(np.abs(z6_phases - 1.0)))
    assert z6_err < 1e-14

    even_idx = [b for b in range(32) if bin(b).count("1") % 2 == 0]
    odd_idx = [b for b in range(32) if bin(b).count("1") % 2 == 1]
    assert len(even_idx) == 16 and len(odd_idx) == 16

    # Classify 16_even and 16_odd multiplets directly from (n_W, n_C, Y)
    sm_names = {
        (1, 1): ("Q_L", "(3, 2)_{+1/6}"),
        (0, 2): ("u_R^c", "(3bar, 1)_{-2/3}"),
        (2, 2): ("d_R^c", "(3bar, 1)_{+1/3}"),
        (1, 3): ("L_L", "(1, 2)_{-1/2}"),
        (2, 0): ("e_R^c", "(1, 1)_{+1}"),
        (0, 0): ("nu_R^c", "(1, 1)_{0}"),
    }

    even_table = {}
    for b in even_idx:
        nw = int(round(float(np.real(N_W[b, b]))))
        nc = int(round(float(np.real(N_C[b, b]))))
        y = round(float(np.real(Y_num[b, b])), 6)
        q = round(float(np.real(Q_em[b, b])), 6)
        bl = round(float(np.real(B_minus_L[b, b])), 6)
        name, rep = sm_names[(nw, nc)]
        entry = even_table.setdefault(name, {"rep": rep, "n_W": nw, "n_C": nc, "Y": y, "B_minus_L": bl, "Q_em_vals": [], "count": 0})
        entry["Q_em_vals"].append(q)
        entry["count"] += 1
    for v in even_table.values():
        v["Q_em_vals"] = sorted(v["Q_em_vals"])

    # Compute exact anomalies on 16_even (using Cartan traces; full non-Abelian verified in Part 3 too)
    y16 = np.real(np.diag(Y_num)[even_idx])
    t3_16 = np.real(np.diag(T3_L)[even_idx])
    tc3_16 = np.real(np.diag(T3_c)[even_idx])
    tc8_16 = np.real(np.diag(T8_c)[even_idx])
    q16 = np.real(np.diag(Q_em)[even_idx])
    tr_Y = float(np.sum(y16))
    tr_Y3 = float(np.sum(y16 ** 3))
    tr_T3sq_Y = float(np.sum((t3_16 ** 2) * y16))
    tr_Tc3sq_Y = float(np.sum((tc3_16 ** 2) * y16))
    tr_Tc8sq_Y = float(np.sum((tc8_16 ** 2) * y16))
    tr_Tc8_cube = float(np.sum(tc8_16 ** 3))
    sin2_tW = float(np.sum(t3_16 ** 2) / np.sum(q16 ** 2))
    n_doublets = sum(v["count"] // 2 for v in even_table.values() if v["n_W"] == 1)

    assert abs(tr_Y) < 1e-14 and abs(tr_Y3) < 1e-14
    assert abs(tr_T3sq_Y) < 1e-14 and abs(tr_Tc3sq_Y) < 1e-14 and abs(tr_Tc8sq_Y) < 1e-14
    assert abs(tr_Tc8_cube) < 1e-14 and abs(sin2_tW - 0.375) < 1e-14
    assert n_doublets == 4  # even -> zero SU(2) Witten anomaly!

    print(f"  Y_num == (1/2)(mean_past(sgn Q) - mean_future(sgn Q)) max err = {Y_grav_err:.2e}")
    print(f"  E_traceless == -(12/5) Y_diag max err = {E_vs_Y_err:.2e}, Z_6 quotient err = {z6_err:.2e}")
    for name in ["Q_L", "u_R^c", "d_R^c", "L_L", "e_R^c", "nu_R^c"]:
        v = even_table[name]
        print(f"    {name:7s} {v['rep']:18s}: count={v['count']}, Y={v['Y']:+7.4f}, B-L={v['B_minus_L']:+7.4f}, Q_em={sorted(set(v['Q_em_vals']))}")
    print(f"  16_even Cartan anomalies: Tr(Y)={tr_Y:.2e}, Tr(Y^3)={tr_Y3:.2e}, Tr(T3^2 Y)={tr_T3sq_Y:.2e}, "
          f"Tr(Tc3^2 Y)={tr_Tc3sq_Y:.2e}, Tr(Tc8^3)={tr_Tc8_cube:.2e}, N_dbl={n_doublets} (even)")
    print(f"  sin^2(theta_W) = Tr(T3^2)/Tr(Q^2) = {sin2_tW:.12f} (exact 3/8)")

    return {
        "Y_equals_causal_Q_asymmetry_err": Y_grav_err,
        "Y_from_Q_err": Y_Q_err,
        "E_traceless_vs_Y_err": E_vs_Y_err,
        "Z6_quotient_32D_err": z6_err,
        "even_16_multiplets": even_table,
        "cartan_anomalies_16_even": {
            "Tr_Y": tr_Y,
            "Tr_Y3": tr_Y3,
            "Tr_T3sq_Y": tr_T3sq_Y,
            "Tr_Tc3sq_Y": tr_Tc3sq_Y,
            "Tr_Tc8sq_Y": tr_Tc8sq_Y,
            "Tr_Tc8_cube": tr_Tc8_cube,
            "n_SU2_doublets": n_doublets,
        },
        "sin2_thetaW_exact_3_8": sin2_tW,
    }


# ==============================================================================
# PART 3: HONEST ALGEBRAIC AUDIT: BOSONIC (C^2)^5 vs JORDAN-WIGNER Lambda*(C^5)
# ==============================================================================

def build_jw_ops(order):
    r"""
    Jordan-Wigner fermionic operators c_I, c_I^dag on (C^2)^{\otimes 5} for an
    arbitrary ordering `order` (permutation of [0, 1, 2, 3, 4]):
      c_{order[k]} = (prod_{m < k} Z_{order[m]}) sigma^-_{order[k]}
    where |0> = |L> (unoccupied, Z = +1) and |1> = |R> (occupied, Z = -1).
    """
    sig_minus = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)  # |0><1|
    sig_plus = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)   # |1><0|
    c_ops = [None] * 5
    cd_ops = [None] * 5
    pos = {site: idx for idx, site in enumerate(order)}
    for site in range(5):
        k = pos[site]
        factors_c = []
        factors_cd = []
        for s in range(5):
            if pos[s] < k:
                factors_c.append(SZ)
                factors_cd.append(SZ)
            elif s == site:
                factors_c.append(sig_minus)
                factors_cd.append(sig_plus)
            else:
                factors_c.append(I2)
                factors_cd.append(I2)
        c_ops[site] = kron_list(factors_c)
        cd_ops[site] = kron_list(factors_cd)
    return c_ops, cd_ops


def part3_bosonic_vs_fermionic_audit():
    print("\n=== PART 3: Exact Algebraic Audit: Bosonic Qubits vs Fermionic Cl(10) / SU(5) / SO(10) ===")
    sig_minus = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    sig_plus = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    b_ops = [kron_list([sig_minus if j == i else I2 for j in range(5)]) for i in range(5)]
    bd_ops = [kron_list([sig_plus if j == i else I2 for j in range(5)]) for i in range(5)]

    # 3A: Prove naive bosonic bilinears E^bos_{IJ} = bd_I b_J FAIL su(5) Lie closure!
    # In su(5): [E_{01}, E_{12}] must equal E_{02}.
    # For commuting qubits: [bd_0 b_1, bd_1 b_2] = bd_0 [b_1, bd_1] b_2 = bd_0 Z_1 b_2 != bd_0 b_2!
    Ebos_01 = bd_ops[0] @ b_ops[1]
    Ebos_12 = bd_ops[1] @ b_ops[2]
    Ebos_02 = bd_ops[0] @ b_ops[2]
    bos_su5_defect = float(np.max(np.abs(comm(Ebos_01, Ebos_12) - Ebos_02)))
    # Check full su(5) basis defect under naive bosonic lift M -> sum M_{ij} bd_i b_j
    su5_5 = []
    for k in range(1, 5):
        H = np.zeros((5, 5), dtype=np.complex128)
        for j in range(k):
            H[j, j] = 1.0
        H[k, k] = -float(k)
        H /= math.sqrt(2.0 * k * (k + 1.0))
        su5_5.append(H)
    for a in range(5):
        for b in range(a + 1, 5):
            S = np.zeros((5, 5), dtype=np.complex128); S[a, b] = 0.5; S[b, a] = 0.5
            A = np.zeros((5, 5), dtype=np.complex128); A[a, b] = -0.5j; A[b, a] = 0.5j
            su5_5.extend([S, A])

    f_su5 = np.zeros((24, 24, 24), dtype=np.float64)
    for A in range(24):
        for B in range(24):
            C = comm(su5_5[A], su5_5[B])
            for D in range(24):
                f_su5[A, B, D] = float(np.real(-2.0j * np.trace(C @ su5_5[D])))

    def lift_ops(M, cd_l, c_l):
        out = np.zeros((32, 32), dtype=np.complex128)
        for i in range(5):
            for j in range(5):
                if abs(M[i, j]) > 1e-15:
                    out += M[i, j] * (cd_l[i] @ c_l[j])
        return out

    T_su5_bos = [lift_ops(M, bd_ops, b_ops) for M in su5_5]
    bos_su5_max_err = 0.0
    for A in range(24):
        for B in range(A + 1, 24):
            lhs = comm(T_su5_bos[A], T_su5_bos[B])
            rhs = sum(1j * f_su5[A, B, C] * T_su5_bos[C] for C in range(24) if abs(f_su5[A, B, C]) > 1e-12)
            bos_su5_max_err = max(bos_su5_max_err, float(np.max(np.abs(lhs - rhs))))

    # Check whether the SU(2)_L (indices 0,1) and SU(3)_c (indices 2,3,4) subalgebras fail under bosonic lift:
    # SU(2)_L only involves 2 modes (0,1), so [bd_0 b_1, bd_1 b_0] = n_0 - n_1 DOES close as su(2)!
    # SU(3)_c involves 3 modes (2,3,4), so [bd_2 b_3, bd_3 b_4] = bd_2 Z_3 b_4 != bd_2 b_4 FAILS!
    bos_su2_defect = float(np.max(np.abs(comm(bd_ops[0] @ b_ops[1], bd_ops[1] @ b_ops[0]) - (bd_ops[0] @ b_ops[0] - bd_ops[1] @ b_ops[1]))))
    bos_su3_defect = float(np.max(np.abs(comm(bd_ops[2] @ b_ops[3], bd_ops[3] @ b_ops[4]) - bd_ops[2] @ b_ops[4])))

    # 3B: Jordan-Wigner promotion (C^2)^5 -> Lambda*(C^5) with canonical order [0, 1, 2, 3, 4]
    c_jw, cd_jw = build_jw_ops([0, 1, 2, 3, 4])
    I32 = np.eye(32, dtype=np.complex128)
    car_err = 0.0
    for i in range(5):
        for j in range(5):
            car_err = max(car_err, float(np.max(np.abs(anticomm(c_jw[i], cd_jw[j]) - (1.0 if i == j else 0.0) * I32))))
            car_err = max(car_err, float(np.max(np.abs(anticomm(c_jw[i], c_jw[j])))))
    assert car_err < 1e-15

    # Verify exact su(5) Lie closure (all 24 x 24 pairs)
    T_su5_jw = [lift_ops(M, cd_jw, c_jw) for M in su5_5]
    jw_su5_err = 0.0
    for A in range(24):
        for B in range(A + 1, 24):
            lhs = comm(T_su5_jw[A], T_su5_jw[B])
            rhs = sum(1j * f_su5[A, B, C] * T_su5_jw[C] for C in range(24) if abs(f_su5[A, B, C]) > 1e-12)
            jw_su5_err = max(jw_su5_err, float(np.max(np.abs(lhs - rhs))))
    assert jw_su5_err < 1e-14

    # Verify exact full SO(10) = Spin(10) Lie algebra (all 45 generators Sigma_{mu nu} = (i/4)[Gamma_mu, Gamma_nu])!
    # Build 10 Hermitian Cl(10) gamma matrices:
    #   Gamma_{2k} = c_k + c_k^dag,  Gamma_{2k+1} = -i (c_k - c_k^dag)
    gam10 = []
    for k in range(5):
        gam10.append(c_jw[k] + cd_jw[k])
        gam10.append(-1.0j * (c_jw[k] - cd_jw[k]))
    cl10_err = 0.0
    for mu in range(10):
        for nu in range(10):
            cl10_err = max(cl10_err, float(np.max(np.abs(anticomm(gam10[mu], gam10[nu]) - (2.0 if mu == nu else 0.0) * I32))))
    assert cl10_err < 1e-14

    # 45 Hermitian Spin(10) generators S_{mu,nu} = (1 / (2i)) * (1/2)[Gamma_mu, Gamma_nu] = (-i/2) Gamma_mu Gamma_nu (mu < nu)
    # Normalization: [S_{ab}, S_{cd}] = i (delta_{bc} S_{ad} - delta_{ac} S_{bd} - delta_{bd} S_{ac} + delta_{ad} S_{bc})
    # Check: S_{ab} = (-i/2) G_a G_b => [S_{01}, S_{12}] = (-1/4)[G_0 G_1, G_1 G_2] = (-1/4)(2 G_0 G_2) = -i S_{02}
    # Wait: let's define J_{ab} = (i/2) G_a G_b so [J_{ab}, J_{bc}] = (i/2)(i/2)(2 G_a G_c) = (-1/2) G_a G_c = +i J_{ac}!!
    so10_pairs = [(mu, nu) for mu in range(10) for nu in range(mu + 1, 10)]
    assert len(so10_pairs) == 45
    J_so10 = {(mu, nu): 0.5j * (gam10[mu] @ gam10[nu]) for (mu, nu) in so10_pairs}

    def get_J(a, b):
        if a == b:
            return np.zeros((32, 32), dtype=np.complex128)
        return J_so10[(a, b)] if a < b else -J_so10[(b, a)]

    so10_lie_err = 0.0
    for idx1, (a, b) in enumerate(so10_pairs):
        for (c, d) in so10_pairs[idx1 + 1:]:
            lhs = comm(J_so10[(a, b)], J_so10[(c, d)])
            rhs = 1j * (
                (1.0 if b == c else 0.0) * get_J(a, d)
                - (1.0 if a == c else 0.0) * get_J(b, d)
                - (1.0 if b == d else 0.0) * get_J(a, c)
                + (1.0 if a == d else 0.0) * get_J(b, c)
            )
            so10_lie_err = max(so10_lie_err, float(np.max(np.abs(lhs - rhs))))
    assert so10_lie_err < 1e-14

    # Verify Spin(10) chirality gamma_11 = (-i)^5 Gamma_0 ... Gamma_9 == (-1)^{N_tot} commutes with all 45 J_{ab}
    gam11 = I32.copy()
    for g in gam10:
        gam11 = gam11 @ g
    gam11 = ((-1j) ** 5) * gam11
    parity_op = np.diag([1.0 if bin(b).count("1") % 2 == 0 else -1.0 for b in range(32)]).astype(np.complex128)
    # Check sign: gam11 == +- parity_op
    sign_g11 = 1.0 if np.max(np.abs(gam11 - parity_op)) < 1e-12 else -1.0
    gam11_parity_err = float(np.max(np.abs(gam11 - sign_g11 * parity_op)))
    so10_chirality_comm_err = max(float(np.max(np.abs(comm(gam11, J)))) for J in J_so10.values())
    # Quadratic Casimir of Spin(10) on 16_even and 16_odd: C_2(16) = 45/4 = 11.25 (with our J_{ab} normalization)
    C2_so10 = sum(J @ J for J in J_so10.values())
    c2_so10_err = float(np.max(np.abs(C2_so10 - 11.25 * I32)))
    assert gam11_parity_err < 1e-14 and so10_chirality_comm_err < 1e-14 and c2_so10_err < 1e-13

    # Full non-Abelian SM anomaly check on 16_even using exact JW generators (0,1 = weak, 2,3,4 = color)
    even_idx = [b for b in range(32) if bin(b).count("1") % 2 == 0]
    P16 = np.zeros((32, 16), dtype=np.complex128)
    for col, b in enumerate(even_idx):
        P16[b, col] = 1.0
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
    T_su3_16 = []
    for g in gm_3:
        M5 = np.zeros((5, 5), dtype=complex)
        M5[2:, 2:] = g
        T_su3_16.append(P16.conj().T @ lift_ops(M5, cd_jw, c_jw) @ P16)
    T_su2_16 = []
    for p in (0.5 * SX, 0.5 * SY, 0.5 * SZ):
        M5 = np.zeros((5, 5), dtype=complex)
        M5[:2, :2] = p
        T_su2_16.append(P16.conj().T @ lift_ops(M5, cd_jw, c_jw) @ P16)
    Y_16 = P16.conj().T @ lift_ops(np.diag([0.5, 0.5, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0]), cd_jw, c_jw) @ P16

    anom_su3_cube = max(abs(np.trace(Ta @ anticomm(Tb, Tc))) for Ta in T_su3_16 for Tb in T_su3_16 for Tc in T_su3_16)
    anom_su3_sq_Y = max(abs(np.trace(Ta @ Tb @ Y_16)) for Ta in T_su3_16 for Tb in T_su3_16)
    anom_su2_sq_Y = max(abs(np.trace(Ti @ Tj @ Y_16)) for Ti in T_su2_16 for Tj in T_su2_16)
    assert max(anom_su3_cube, anom_su3_sq_Y, anom_su2_sq_Y) < 1e-14

    # 3C: Ordering-dependence vs unitary equivalence across ALL 5! = 120 orderings!
    # Notice: for two orderings order_0 = (0,1,2,3,4) and order_pi = pi,
    # the operators c_I^{(pi)} != c_I^{(0)} as matrices on (C^2)^5 (they differ by diagonal signs!),
    # BUT there is an exact DIAGONAL ribbon-exchange unitary D_pi = diag((-1)^{inv_occ(b, pi)})
    # (a product of CZ gates (-1)^{n_I n_J} on inverted pairs I < J with pos_pi(I) > pos_pi(J)!)
    # satisfying D_pi c_I^{(0)} D_pi^dag == c_I^{(pi)} for ALL I = 0..4!
    max_order_unitary_err = 0.0
    n_non_identical_orderings = 0
    for perm in itertools.permutations(range(5)):
        c_p, cd_p = build_jw_ops(perm)
        pos_p = {site: idx for idx, site in enumerate(perm)}
        # Build diagonal CZ unitary D_pi: phase (-1) for each occupied pair (i < j) whose order is inverted in perm
        inv_pairs = [(i, j) for i in range(5) for j in range(i + 1, 5) if pos_p[i] > pos_p[j]]
        diag_phases = np.ones(32, dtype=np.complex128)
        for b in range(32):
            bits = [(b >> (4 - s)) & 1 for s in range(5)]
            n_cross = sum(bits[i] * bits[j] for (i, j) in inv_pairs)
            if n_cross % 2 == 1:
                diag_phases[b] = -1.0
        D_pi = np.diag(diag_phases)
        diff_raw = max(float(np.max(np.abs(c_p[k] - c_jw[k]))) for k in range(5))
        if diff_raw > 1e-12:
            n_non_identical_orderings += 1
        err_u = max(float(np.max(np.abs(D_pi @ c_jw[k] @ D_pi.conj().T - c_p[k]))) for k in range(5))
        max_order_unitary_err = max(max_order_unitary_err, err_u)
    assert max_order_unitary_err < 1e-14 and n_non_identical_orderings == 119

    print(f"  Naive bosonic qubit lift: [E_01, E_12]-E_02 defect = {bos_su5_defect:.4f}, su(5) max defect = {bos_su5_max_err:.4f}")
    print(f"    (Bosonic SU(2)_L 2-mode defect = {bos_su2_defect:.2e}, BUT SU(3)_c 3-mode defect = {bos_su3_defect:.4f} -> FAILS!)")
    print(f"  Jordan-Wigner Cl(10): CAR err = {car_err:.2e}, Cl(10) err = {cl10_err:.2e}")
    print(f"  Exact Lie closure: su(5) (24 gens) err = {jw_su5_err:.2e}, so(10) (45 gens) err = {so10_lie_err:.2e}")
    print(f"  Spin(10) chirality gamma_11 == +-(-1)^N err = {gam11_parity_err:.2e}, [gamma_11, so(10)] = {so10_chirality_comm_err:.2e}, C_2(11.25) err = {c2_so10_err:.2e}")
    print(f"  Full non-Abelian 16_even anomalies: SU3^3={anom_su3_cube:.2e}, SU3^2Y={anom_su3_sq_Y:.2e}, SU2^2Y={anom_su2_sq_Y:.2e}")
    print(f"  All 120 tetrahedron orderings: {n_non_identical_orderings}/120 give distinct matrices, ALL 120 unitarily equivalent via CZ ribbon-exchange (max err = {max_order_unitary_err:.2e})")

    return {
        "bosonic_E01_E12_defect": bos_su5_defect,
        "bosonic_su5_max_lie_defect": bos_su5_max_err,
        "bosonic_su2_2mode_defect": bos_su2_defect,
        "bosonic_su3_3mode_defect": bos_su3_defect,
        "jw_car_err": car_err,
        "jw_cl10_err": cl10_err,
        "jw_su5_24gen_lie_err": jw_su5_err,
        "jw_so10_45gen_lie_err": so10_lie_err,
        "so10_gamma11_parity_err": gam11_parity_err,
        "so10_chirality_comm_err": so10_chirality_comm_err,
        "so10_casimir_11p25_err": c2_so10_err,
        "nonabelian_anomalies_16_even": {
            "SU3_cube": float(anom_su3_cube),
            "SU3_sq_Y": float(anom_su3_sq_Y),
            "SU2_sq_Y": float(anom_su2_sq_Y),
        },
        "orderings_total": 120,
        "orderings_distinct_matrices": n_non_identical_orderings,
        "orderings_cz_unitary_equiv_max_err": max_order_unitary_err,
    }


# ==============================================================================
# PART 4: 10 SHARED FACE LINKS OF K_5 -> BRAVYI-KITAEV SUPERFAST BOSONIZATION
# ==============================================================================

def part4_k5_ten_face_link_bosonization():
    print("\n=== PART 4: Can the 10 Shared j = 1/2 Faces Supply a Local Spin Structure? (Bravyi-Kitaev on K_5) ===")
    # Dual 1-skeleton of 4-simplex sigma_4 is the complete graph K_5:
    #   V = 5 tetrahedron vertices {0,1,2,3,4}
    #   E = 10 shared triangular faces (each carrying Paper 1's 2D Kostant shell qubit R_rho(SU(2)) = C^2!)
    #   Hilbert space of 10 face-link qubits: dim = 2^10 = 1024.
    edges = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    edge_idx = {e: k for k, e in enumerate(edges)}
    assert len(edges) == 10

    # Local cyclic edge ordering at each vertex v in {0..4} (the discrete spin-structure / framing choice!):
    # At vertex v, order the 4 incident edges by their opposite vertex index in ascending order.
    inc_order = {v: [e for e in edges if v in e] for v in range(5)}

    sp_I2 = sp.eye(2, format="csc", dtype=np.complex128)
    sp_X = sp.csc_matrix(SX)
    sp_Y = sp.csc_matrix(SY)
    sp_Z = sp.csc_matrix(SZ)

    def link_op(ops_by_edge):
        out = sp.csc_matrix([[1.0 + 0.0j]], dtype=np.complex128)
        for k in range(10):
            out = sp.kron(out, ops_by_edge.get(k, sp_I2), format="csc")
        return out

    # Vertex fermion-parity operators B_v = prod_{e ni v} Z_e
    B_ops = []
    for v in range(5):
        d = {edge_idx[e]: sp_Z for e in inc_order[v]}
        B_ops.append(link_op(d))

    # Identity: prod_{v=0}^4 B_v = I_1024 (every edge is hit twice, Z_e^2 = I) -> AUTOMATIC even total parity!
    prod_B = sp.eye(1024, format="csc", dtype=np.complex128)
    for B in B_ops:
        prod_B = prod_B @ B
    prod_B_err = float(np.max(np.abs((prod_B - sp.eye(1024, format="csc")).toarray())))
    assert prod_B_err < 1e-15

    # Bravyi-Kitaev superfast edge-local hopping operators A_e (representing -i gamma_u gamma_v) for e = (u < v):
    #   A_{u,v} = eps_{u,v} * X_e * (prod_{e' < e at u} Z_{e'}) * (prod_{e'' < e at v} Z_{e''})
    # Note: e' at u and e'' at v cannot equal e, and cannot overlap with each other since K_5 is simple!
    A_ops = {}
    for e in edges:
        u, v = e
        ku = inc_order[u].index(e)
        kv = inc_order[v].index(e)
        z_set = set(inc_order[u][:ku]) | set(inc_order[v][:kv])
        assert e not in z_set
        d = {edge_idx[e]: sp_X}
        for ez in z_set:
            d[edge_idx[ez]] = sp_Z
        A_ops[e] = link_op(d)

    # Verify exact Bravyi-Kitaev local fermion algebra on ALL 10 edges & 5 vertices:
    #   (1) A_e^dag = A_e, A_e^2 = I
    #   (2) {A_e, B_v} = 0 if v in e, [A_e, B_v] = 0 if v not in e
    #   (3) {A_e1, A_e2} = 0 if e1, e2 share 1 vertex; [A_e1, A_e2] = 0 if e1, e2 are disjoint!
    bk_alg_err = 0.0
    I1024 = sp.eye(1024, format="csc", dtype=np.complex128)
    for e in edges:
        Ae = A_ops[e]
        bk_alg_err = max(bk_alg_err, float(np.max(np.abs((Ae @ Ae - I1024).toarray()))))
        bk_alg_err = max(bk_alg_err, float(np.max(np.abs((Ae - Ae.conj().T).toarray()))))
        for v in range(5):
            if v in e:
                bk_alg_err = max(bk_alg_err, float(np.max(np.abs((Ae @ B_ops[v] + B_ops[v] @ Ae).toarray()))))
            else:
                bk_alg_err = max(bk_alg_err, float(np.max(np.abs((Ae @ B_ops[v] - B_ops[v] @ Ae).toarray()))))
    for i, e1 in enumerate(edges):
        for e2 in edges[i + 1:]:
            share = len(set(e1) & set(e2))
            if share == 1:
                bk_alg_err = max(bk_alg_err, float(np.max(np.abs((A_ops[e1] @ A_ops[e2] + A_ops[e2] @ A_ops[e1]).toarray()))))
            else:
                bk_alg_err = max(bk_alg_err, float(np.max(np.abs((A_ops[e1] @ A_ops[e2] - A_ops[e2] @ A_ops[e1]).toarray()))))
    assert bk_alg_err < 1e-14

    # Fundamental cycle loop stabilizers of K_5:
    # Spanning tree = star from vertex 0: edges (0,1), (0,2), (0,3), (0,4).
    # The remaining b_1(K_5) = E - V + 1 = 10 - 5 + 1 = 6 non-tree edges (i, j) with 1 <= i < j <= 4
    # define 6 independent triangle loops (0, i, j):
    #   With A_{u,v} = -i g_u g_v (u < v), we have g_u g_v = +i A_{u,v}.
    #   Zero Z_2 holonomy requires (g_a g_b)(g_b g_c) = g_a g_c, i.e.,
    #   (+i A_{a,b})(+i A_{b,c}) = +i A_{a,c}  <=>  L_{a,b,c} = (+i) A_{a,b} A_{b,c} A_{a,c} = +I!
    loops = [(0, i, j) for i in range(1, 5) for j in range(i + 1, 5)]
    assert len(loops) == 6
    L_ops = []
    for (a, b, c) in loops:
        L = (+1.0j) * (A_ops[(a, b)] @ A_ops[(b, c)] @ A_ops[(a, c)])
        # Verify Hermitian and L^2 = I
        assert float(np.max(np.abs((L - L.conj().T).toarray()))) < 1e-14
        assert float(np.max(np.abs((L @ L - I1024).toarray()))) < 1e-14
        L_ops.append(L)

    # Verify all 6 loop stabilizers commute with each other, with all 5 B_v, AND with all 10 A_e!
    stab_comm_err = 0.0
    for i, Li in enumerate(L_ops):
        for Lj in L_ops[i + 1:]:
            stab_comm_err = max(stab_comm_err, float(np.max(np.abs((Li @ Lj - Lj @ Li).toarray()))))
        for B in B_ops:
            stab_comm_err = max(stab_comm_err, float(np.max(np.abs((Li @ B - B @ Li).toarray()))))
        for Ae in A_ops.values():
            stab_comm_err = max(stab_comm_err, float(np.max(np.abs((Li @ Ae - Ae @ Li).toarray()))))
    assert stab_comm_err < 1e-14

    # Project 1024D link Hilbert space onto simultaneous +1 eigenspace of all 6 cycle stabilizers!
    P_phys = I1024.copy()
    for L in L_ops:
        P_phys = P_phys @ (0.5 * (I1024 + L))
    dim_phys = int(round(float(np.real(P_phys.diagonal().sum()))))
    assert dim_phys == 16, f"Expected 2^(10-6) = 16, got {dim_phys}"

    # Extract 16D orthonormal basis V16 of physical code space and verify exact 16_even SM weights!
    evals_p, evecs_p = np.linalg.eigh(P_phys.toarray())
    V16 = evecs_p[:, evals_p > 0.5]
    assert V16.shape == (1024, 16)

    # Verify exact causal hypercharge Y on V16 from vertex parity B_v = 1 - 2 n_v => n_v = (1 - B_v)/2!
    n_k5 = [0.5 * (np.eye(16) - V16.conj().T @ B_ops[v].toarray() @ V16) for v in range(5)]
    Y_k5 = 0.5 * (n_k5[0] + n_k5[1]) - (1.0 / 3.0) * (n_k5[2] + n_k5[3] + n_k5[4])
    y_eigs_k5 = np.sort(np.round(np.real(np.linalg.eigvalsh(Y_k5)), 6))

    # Compare against Part 2's 16_even Y spectrum!
    even_idx = [b for b in range(32) if bin(b).count("1") % 2 == 0]
    y_eigs_ref = np.sort(np.round([
        0.5 * (((b >> 4) & 1) + ((b >> 3) & 1)) - (1.0 / 3.0) * (((b >> 2) & 1) + ((b >> 1) & 1) + (b & 1))
        for b in even_idx
    ], 6))
    y_spec_match_err = float(np.max(np.abs(y_eigs_k5 - y_eigs_ref)))
    assert y_spec_match_err < 1e-12

    # Verify exact su(5) even-sector algebra generated locally on the 10 face links of K_5!
    # In Bravyi-Kitaev, the 10 anti-symmetric real hopping bilinears (c_u^dag c_v - c_v^dag c_u)
    # and 10 symmetric hopping bilinears (c_u^dag c_v + c_v^dag c_u) are purely local on edge (u, v):
    #   A_{u,v} = -i g_u g_v = -i (c_u + c_u^dag)(c_v + c_v^dag)
    #   -i B_u A_{u,v} = g'_u g_v  (where g'_u = -i(c_u - c_u^dag) = -i B_u g_u)
    # So c_u^dag c_v = (1/4)(g_u - i g'_u)(g_v + i g'_v)
    #                = (1/4)(i A_{uv} - B_u A_{uv} + A_{uv} B_v + i B_u A_{uv} B_v) ... check directly!
    # Wait: g_u = c_u + c_u^dag, g'_u = -i(c_u - c_u^dag) => g_u g'_u = i(2 c_u^dag c_u - 1) = -i B_u => g'_u = -i g_u B_u = +i B_u g_u!
    # Thus:
    #   g_u g_v = +i A_{uv}
    #   g'_u g_v = +i B_u g_u g_v = -B_u A_{uv}
    #   g_u g'_v = g_u (-i g_v B_v) = +A_{uv} B_v
    #   g'_u g'_v = (+i B_u g_u)(-i g_v B_v) = +i B_u A_{uv} B_v
    # Therefore c_u^dag c_v = (1/4)(g_u - i g'_u)(g_v + i g'_v)
    #                       = (1/4)(i A_{uv} + i B_u A_{uv} + i A_{uv} B_v + i B_u A_{uv} B_v)
    # Wait: check (-i)(-B_u A_{uv}) = +i B_u A_{uv}, (+i)(A_{uv} B_v) = +i A_{uv} B_v, (-i)(+i)(+i B_u A_{uv} B_v) = +i B_u A_{uv} B_v!
    # Let's test E_{uv} = (i/4)(I + B_u) A_{uv} (I + B_v) directly!
    # Wait: on unoccupied |0>, B = +1, so (I + B) projects onto n = 0! We want c_u^dag (needs n_u=0 -> B_u=+1 on right, B_u=-1 on left)
    # and c_v (needs n_v=1 -> B_v=-1 on right, B_v=+1 on left)!
    # Check signs: c_u^dag = (1/2)(g_u + i g'_u), c_v = (1/2)(g_v + i g'_v)!!
    # Let's check: g_u + i g'_u = (c_u + c_u^dag) + (c_u - c_u^dag)? NO: i(-i(c_u - c_u^dag)) = +(c_u - c_u^dag),
    # so c_u = (1/2)(g_u + i g'_u) and c_u^dag = (1/2)(g_u - i g'_u)!
    # Check c_u^dag c_v = (1/4)(g_u - i g'_u)(g_v + i g'_v)
    #   With B_u = 1 - 2 n_u = -i g_u g'_u => g_u g'_u = i B_u => g'_u = i g_u B_u = -i B_u g_u!
    #   Aha! Let's check: (c + c^d)(-i)(c - c^d) = -i(-c c^d + c^d c) = -i(2 n - 1) = +i (1 - 2 n) = +i B!
    #   So g_u g'_u = +i B_u => g'_u = +i g_u B_u = -i B_u g_u!
    #   Then:
    #     g_u g_v   = +i A_{uv}
    #     g'_u g_v  = (-i B_u g_u) g_v = +B_u A_{uv}
    #     g_u g'_v  = g_u (+i g_v B_v) = -A_{uv} B_v
    #     g'_u g'_v = (-i B_u g_u)(+i g_v B_v) = +i B_u A_{uv} B_v
    #   So c_u^dag c_v = (1/4)[ i A_{uv} - i B_u A_{uv} - i A_{uv} B_v + i B_u A_{uv} B_v ]
    #                  = (i/4) (I - B_u) A_{uv} (I - B_v)!!
    #   WAIT: check B_u on left: (I - B_u) projects onto B_u = -1 (n_u = 1, occupied after c_u^dag)!
    #   Check B_v on right: (I - B_v) projects onto B_v = -1 (n_v = 1, occupied before c_v)! EXACT!!
    B_16 = [V16.conj().T @ B_ops[v].toarray() @ V16 for v in range(5)]
    A_16 = {e: V16.conj().T @ A_ops[e].toarray() @ V16 for e in edges}
    I16 = np.eye(16, dtype=np.complex128)

    def E_k5(u, v):
        if u == v:
            return 0.5 * (I16 - B_16[u])
        if u < v:
            return 0.25j * ((I16 - B_16[u]) @ A_16[(u, v)] @ (I16 - B_16[v]))
        return E_k5(v, u).conj().T

    # Build ALL 24 su(5) generators purely from link-local K_5 operators on the 16D space!
    su5_5 = []
    for k in range(1, 5):
        H = np.zeros((5, 5), dtype=np.complex128)
        for j in range(k):
            H[j, j] = 1.0
        H[k, k] = -float(k)
        H /= math.sqrt(2.0 * k * (k + 1.0))
        su5_5.append(H)
    for a in range(5):
        for b in range(a + 1, 5):
            S = np.zeros((5, 5), dtype=np.complex128); S[a, b] = 0.5; S[b, a] = 0.5
            A = np.zeros((5, 5), dtype=np.complex128); A[a, b] = -0.5j; A[b, a] = 0.5j
            su5_5.extend([S, A])

    f_su5 = np.zeros((24, 24, 24), dtype=np.float64)
    for A in range(24):
        for B in range(24):
            C = comm(su5_5[A], su5_5[B])
            for D in range(24):
                f_su5[A, B, D] = float(np.real(-2.0j * np.trace(C @ su5_5[D])))

    T_su5_k5 = []
    for M in su5_5:
        op = np.zeros((16, 16), dtype=np.complex128)
        for u in range(5):
            for v in range(5):
                if abs(M[u, v]) > 1e-15:
                    op += M[u, v] * E_k5(u, v)
        T_su5_k5.append(op)

    k5_su5_err = 0.0
    for A in range(24):
        for B in range(A + 1, 24):
            lhs = comm(T_su5_k5[A], T_su5_k5[B])
            rhs = sum(1j * f_su5[A, B, C] * T_su5_k5[C] for C in range(24) if abs(f_su5[A, B, C]) > 1e-12)
            k5_su5_err = max(k5_su5_err, float(np.max(np.abs(lhs - rhs))))
    assert k5_su5_err < 1e-13

    # Build ALL 45 so(10) Majorana-bilinear generators purely from link-local K_5 operators on 16D!
    # Map 10 Majoranas: alpha = 2u -> g_u, alpha = 2u + 1 -> g'_u (u in 0..4).
    # For u < v:
    #   g_u g_v   = +i A_{uv}
    #   g'_u g_v  = +B_u A_{uv}
    #   g_u g'_v  = -A_{uv} B_v
    #   g'_u g'_v = +i B_u A_{uv} B_v
    # For u == v:
    #   g_u g'_u  = +i B_u
    # Generator M_{ab} = (-i/2) gamma_a gamma_b (Hermitian, obeying [M_{ab}, M_{cd}] = i(d_bc M_ad - ...)).
    M_k5 = {}
    for u in range(5):
        # (2u, 2u+1): (-i/2) g_u g'_u = (-i/2)(+i B_u) = +0.5 B_u
        M_k5[(2 * u, 2 * u + 1)] = 0.5 * B_16[u]
        for v in range(u + 1, 5):
            M_k5[(2 * u, 2 * v)] = (-0.5j) * (1.0j * A_16[(u, v)])           # +0.5 A_{uv}
            M_k5[(2 * u + 1, 2 * v)] = (-0.5j) * (B_16[u] @ A_16[(u, v)])
            M_k5[(2 * u, 2 * v + 1)] = (-0.5j) * (-A_16[(u, v)] @ B_16[v])
            M_k5[(2 * u + 1, 2 * v + 1)] = (-0.5j) * (1.0j * B_16[u] @ A_16[(u, v)] @ B_16[v])

    def get_M_k5(a, b):
        if a == b:
            return np.zeros((16, 16), dtype=np.complex128)
        return M_k5[(a, b)] if a < b else -M_k5[(b, a)]

    pairs10 = [(a, b) for a in range(10) for b in range(a + 1, 10)]
    assert len(pairs10) == 45
    k5_so10_err = 0.0
    for idx1, (a, b) in enumerate(pairs10):
        # Verify Hermitian
        k5_so10_err = max(k5_so10_err, float(np.max(np.abs(M_k5[(a, b)] - M_k5[(a, b)].conj().T))))
        for (c, d) in pairs10[idx1 + 1:]:
            lhs = comm(M_k5[(a, b)], M_k5[(c, d)])
            rhs = -1.0j * (
                (1.0 if b == c else 0.0) * get_M_k5(a, d)
                - (1.0 if a == c else 0.0) * get_M_k5(b, d)
                - (1.0 if b == d else 0.0) * get_M_k5(a, c)
                + (1.0 if a == d else 0.0) * get_M_k5(b, c)
            )
            k5_so10_err = max(k5_so10_err, float(np.max(np.abs(lhs - rhs))))
    assert k5_so10_err < 1e-13

    # Also verify quadratic Spin(10) Casimir on 16D code space = 45/4 = 11.25 * I_16!
    C2_k5 = sum(M_k5[p] @ M_k5[p] for p in pairs10)
    k5_c2_err = float(np.max(np.abs(C2_k5 - 11.25 * I16)))
    assert k5_c2_err < 1e-13

    # Verify explicitly that a non-flat Z_2 pi-flux (L_0 = -1) BREAKS su(5) closure!
    P_piflux = I1024.copy()
    for idx_L, L in enumerate(L_ops):
        sign = -1.0 if idx_L == 0 else +1.0
        P_piflux = P_piflux @ (0.5 * (I1024 + sign * L))
    ev_pf, evec_pf = np.linalg.eigh(P_piflux.toarray())
    V16_pf = evec_pf[:, ev_pf > 0.5]
    assert V16_pf.shape == (1024, 16)
    B_pf = [V16_pf.conj().T @ B_ops[v].toarray() @ V16_pf for v in range(5)]
    A_pf = {e: V16_pf.conj().T @ A_ops[e].toarray() @ V16_pf for e in edges}

    def E_pf(u, v):
        if u == v:
            return 0.5 * (I16 - B_pf[u])
        if u < v:
            return 0.25j * ((I16 - B_pf[u]) @ A_pf[(u, v)] @ (I16 - B_pf[v]))
        return E_pf(v, u).conj().T

    T_su5_pf = []
    for M in su5_5:
        op = np.zeros((16, 16), dtype=np.complex128)
        for u in range(5):
            for v in range(5):
                if abs(M[u, v]) > 1e-15:
                    op += M[u, v] * E_pf(u, v)
        T_su5_pf.append(op)
    piflux_su5_defect = 0.0
    for A in range(24):
        for B in range(A + 1, 24):
            lhs = comm(T_su5_pf[A], T_su5_pf[B])
            rhs = sum(1j * f_su5[A, B, C] * T_su5_pf[C] for C in range(24) if abs(f_su5[A, B, C]) > 1e-12)
            piflux_su5_defect = max(piflux_su5_defect, float(np.max(np.abs(lhs - rhs))))
    assert piflux_su5_defect > 0.4

    print(f"  K_5 dual graph: V=5 tetrahedra, E=10 shared j=1/2 faces, b_1 = E - V + 1 = 6 independent cycles")
    print(f"  10-face Kostant-shell Hilbert space: 2^10 = 1024 -> 6 flat-cycle stabilizers -> dim H_phys = {dim_phys}")
    print(f"  Automatic even parity prod_v B_v = +I err = {prod_B_err:.2e} (mirror 16_odd automatically excluded!)")
    print(f"  Bravyi-Kitaev edge-local algebra err = {bk_alg_err:.2e}, stabilizer comm err = {stab_comm_err:.2e}")
    print(f"  Exact link-local su(5) (24 gens) err = {k5_su5_err:.2e}, so(10) (45 gens) err = {k5_so10_err:.2e}, C_2(11.25) err = {k5_c2_err:.2e}")
    print(f"  Single Z_2 pi-flux loop obstruction on su(5) closure: defect = {piflux_su5_defect:.4f} (flat Z_2 holonomy required!)")
    print(f"  Exact 16D hypercharge spectrum match vs 16_even SM generation: max err = {y_spec_match_err:.2e}")

    return {
        "K5_vertices": 5,
        "K5_edges_shared_faces": 10,
        "K5_first_betti_independent_cycles": 6,
        "dim_10_face_link_space": 1024,
        "dim_flat_cycle_code_space": dim_phys,
        "auto_even_parity_err": prod_B_err,
        "bk_local_algebra_err": bk_alg_err,
        "cycle_stabilizer_comm_err": stab_comm_err,
        "link_local_su5_24gen_err": k5_su5_err,
        "link_local_so10_45gen_err": k5_so10_err,
        "link_local_so10_casimir_err": k5_c2_err,
        "single_piflux_loop_su5_defect": piflux_su5_defect,
        "Y_spectrum_match_16_even_err": y_spec_match_err,
        "framing_requirement": (
            "Pure bosonic spin-1/2 tetrahedron intertwiners (C^2)^5 canonically fix the 32D "
            "Hilbert space, causal Y = (mean_past(sgn Q) - mean_future(sgn Q))/2, and all 16_even "
            "SM weights/anomalies, but do NOT yield anticommuting fermions or off-diagonal su(3)/su(5)/so(10) "
            "closure without a Z_2 ribbon-exchange sign. Placing one Z_2 link qubit (Paper 1's 2D Kostant "
            "shell R_rho(SU(2))) on each of the 10 shared faces of K_5 eliminates non-local Jordan-Wigner "
            "strings via Bravyi-Kitaev superfast bosonization and yields dim = 2^(10-6) = 16 (one chiral SM "
            "generation, zero mirror states), while still requiring a local vertex edge-ordering (discrete spin structure)."
        ),
    }


def main():
    r1 = part1_minimal_jhalf_tetrahedron()
    r2 = part2_causal_2to3_weights_on_qubits()
    r3 = part3_bosonic_vs_fermionic_audit()
    r4 = part4_k5_ten_face_link_bosonization()

    out = {
        "script": "02_jhalf_simplex_to_sm32_and_k5",
        "part1_minimal_jhalf_tetrahedron": r1,
        "part2_causal_2to3_weights_32D": r2,
        "part3_bosonic_vs_fermionic_audit": r3,
        "part4_k5_10face_link_bosonization": r4,
    }
    out_path = os.path.join(OUT_DIR, "02_jhalf_simplex_to_sm32_and_k5_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
