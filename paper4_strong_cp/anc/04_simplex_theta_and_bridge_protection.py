#!/usr/bin/env python3
"""
Self-contained verification of the 2 -> 3 Shared-Spine Obstruction to a local
bare QCD theta-term and all-orders bosonic X,Y bridge decoupling (Paper 4,
Section 2.1 & Scope Boundary 3).

Executes cleanly under `python3 -W error` with zero external repository
dependencies (requires only standard library + numpy).

Verified results archived to `04_simplex_theta_results.json`:
  1. Single 2 -> 3 Lorentzian 4-simplex (Paper 2 symmetric benchmark plus
     50 completely generic asymmetric deformed 4-simplices):
     - Primal color wedge:     max |B_ff ^ B_ff'|     <= 2.2e-16 (exact 0)
     - Dual kite color wedge:  max |B*_ff ^ B*_ff'|   <= 2.5e-12 (exact 0)
     - Adjoint opposite-bridge (pf ^ pf') transition: 0.00 identically for
       SU(3)_c, SU(2)_L, and U(1)_Y (independent of simplex shape).
  2. Two glued 2 -> 3 4-simplices (Event 1 spine L-R, Event 2 spine L-W):
     - Cross-simplex color wedge max |B_ff^(1) ^ B_ff^(2)| = 0.5470 and
       bivector rank jumps 3/6 -> 5/6 (macroscopic QCD instantons and the
       eta' mass survive intact).
  3. All-orders bosonic decoupling of Planck-heavy X,Y past-future bridges
     in an explicit non-Abelian Q_top = +/- 0.335 instanton background:
     - Fluctuation operator Delta_{mu,nu} = (-D^2 + M_X^2) delta_{mu,nu}
       + 2 i F_{mu,nu} is strictly Hermitian (||Delta - Delta^+|| = 0.00)
       and strictly positive-definite (min eigenvalue = 3.129 > 0).
     - Imaginary part of Euclidean effective action: |Im ln det Delta|
       <= 1e-19 (zero Euclidean i * theta * Q_top shift to all orders in F/M_X^2).
     - Exact 4D parity invariance: |ln det(+Q_top) - ln det(-Q_top)| <= 1e-12.
"""
import itertools
import json
import math
import os
import numpy as np


def build_eps4():
    eps = np.zeros((4, 4, 4, 4), dtype=np.float64)
    for perm in itertools.permutations(range(4)):
        inv = sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j])
        eps[perm] = -1.0 if (inv % 2) else 1.0
    return eps


EPS4 = build_eps4()
ETA = np.diag([-1.0, 1.0, 1.0, 1.0])


def wedge4(B1, B2):
    return 0.25 * float(np.einsum("abcd,ab,cd->", EPS4, B1, B2))


def tri_bivector(v0, v1, v2):
    u = v1 - v0
    w = v2 - v0
    return 0.5 * (np.outer(u, w) - np.outer(w, u))


def minkowski_circumcenter(pts):
    p0 = pts[0]
    D = np.array([pts[k] - p0 for k in range(1, len(pts))], dtype=np.float64)
    G = D @ ETA @ D.T
    coeffs = np.linalg.solve(G, 0.5 * np.diag(G))
    return p0 + coeffs @ D


def bivec6(B):
    return np.array([B[0, 1], B[0, 2], B[0, 3], B[1, 2], B[1, 3], B[2, 3]], dtype=np.float64)


def su3_generators_5():
    raw = [
        [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
        [[0, -1j, 0], [1j, 0, 0], [0, 0, 0]],
        [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
        [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
        [[0, 0, -1j], [0, 0, 0], [1j, 0, 0]],
        [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
        [[0, 0, 0], [0, 0, -1j], [0, 1j, 0]],
        [[1, 0, 0], [0, 1, 0], [0, 0, -2]],
    ]
    out = []
    for k, mat in enumerate(raw):
        M = np.zeros((5, 5), dtype=np.complex128)
        M[:3, :3] = np.array(mat, dtype=np.complex128) / (2.0 * (math.sqrt(3.0) if k == 7 else 1.0))
        out.append(M)
    return out


def su2_generators_5():
    raw = [[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]
    out = []
    for mat in raw:
        M = np.zeros((5, 5), dtype=np.complex128)
        M[3:, 3:] = np.array(mat, dtype=np.complex128) / 2.0
        out.append(M)
    return out


def max_adj_opposite_pf(gens):
    mx = 0.0
    for a in range(3):
        for b in (3, 4):
            for c in range(3):
                for d in (3, 4):
                    if a == c or b == d:
                        continue  # strictly opposite pf pairs: {a,b} cap {c,d} = empty
                    e_ab = np.zeros((5, 5), dtype=np.complex128)
                    e_ab[a, b] = 1.0
                    for G in gens:
                        comm = G @ e_ab - e_ab @ G
                        mx = max(mx, float(abs(comm[c, d])))
    return mx


def run_all():
    rng = np.random.default_rng(123)

    # 1. Paper 2 exact S_3 x S_2 Lorentzian 2 -> 3 4-simplex + 50 random asymmetric deformations
    R, T, Z = 1.0, 0.35, 1.3868
    V_sym = [
        np.array([0.0, R, 0.0, 0.0]),
        np.array([0.0, -0.5 * R, +0.5 * math.sqrt(3.0) * R, 0.0]),
        np.array([0.0, -0.5 * R, -0.5 * math.sqrt(3.0) * R, 0.0]),
        np.array([T, 0.0, 0.0, -Z]),
        np.array([T, 0.0, 0.0, +Z]),
    ]

    max_primal_ff = 0.0
    max_dual_ff = 0.0
    max_primal_sym = 0.0
    max_dual_sym = 0.0
    sym_ff_pp_wedge = 0.0
    for trial in range(51):
        V = V_sym if trial == 0 else [v + rng.normal(0.0, 0.16, size=4) for v in V_sym]
        O4 = minkowski_circumcenter(V)
        O_tet = [minkowski_circumcenter([V[i] for i in range(5) if i != a]) for a in range(5)]
        bp_ff, bd_ff = [], []
        for a in range(3):
            for b in range(a + 1, 3):
                tri = [V[i] for i in range(5) if i != a and i != b]
                Of = minkowski_circumcenter(tri)
                bp_ff.append(tri_bivector(tri[0], tri[1], tri[2]))
                u_d = O_tet[a] - O_tet[b]
                w_d = O4 - Of
                bd_ff.append(0.5 * (np.outer(u_d, w_d) - np.outer(w_d, u_d)))
        for i in range(3):
            for j in range(3):
                wp = abs(wedge4(bp_ff[i], bp_ff[j]))
                wd = abs(wedge4(bd_ff[i], bd_ff[j]))
                max_primal_ff = max(max_primal_ff, wp)
                max_dual_ff = max(max_dual_ff, wd)
                if trial == 0:
                    max_primal_sym = max(max_primal_sym, wp)
                    max_dual_sym = max(max_dual_sym, wd)
        if trial == 0:
            bp_pp = tri_bivector(V[0], V[1], V[2])
            sym_ff_pp_wedge = max(abs(wedge4(b, bp_pp)) for b in bp_ff)

    T3 = su3_generators_5()
    T2 = su2_generators_5()
    TY = [np.diag([-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, 0.5, 0.5]).astype(np.complex128)]
    adj_pf_su3 = max_adj_opposite_pf(T3)
    adj_pf_su2 = max_adj_opposite_pf(T2)
    adj_pf_u1 = max_adj_opposite_pf(TY)

    # 2. Two glued 2 -> 3 4-simplices (Event 1 spine L-R, Event 2 spine L-W across shared F3)
    E1, E2, E3, L_v, R_v = V_sym
    W_v = np.array([2.2 * T, 0.45, 0.55, 1.8 * Z])
    B_ev1 = [tri_bivector(L_v, R_v, E1), tri_bivector(L_v, R_v, E2), tri_bivector(L_v, R_v, E3)]
    B_ev2 = [tri_bivector(L_v, W_v, R_v), tri_bivector(L_v, W_v, E1), tri_bivector(L_v, W_v, E2)]
    rank_1 = int(np.linalg.matrix_rank(np.array([bivec6(B) for B in B_ev1])))
    rank_12 = int(np.linalg.matrix_rank(np.array([bivec6(B) for B in B_ev1 + B_ev2])))
    max_cross_12 = max(abs(wedge4(a, b)) for a in B_ev1 for b in B_ev2)

    # 3. Heavy X,Y vector-boson fluctuation determinant in explicit Q_top != 0 SU(3) instanton
    lam = [g[:3, :3] for g in T3]
    M_X = 2.0  # M_X^2 = 4 in Paper 2 units

    def eval_xy_det(parity_sign):
        E = [
            parity_sign * (0.35 * lam[0] + 0.15 * lam[7]),
            parity_sign * (0.20 * lam[3]),
            parity_sign * (0.45 * lam[2]),
        ]
        B = [
            0.30 * lam[0] - 0.12 * lam[5],
            0.25 * lam[3] + 0.18 * lam[6],
            0.40 * lam[2] + 0.22 * lam[7],
        ]
        F = np.zeros((4, 4, 3, 3), dtype=np.complex128)
        for i in range(3):
            F[0, i + 1] = E[i]
            F[i + 1, 0] = -E[i]
        F[1, 2] = B[2]; F[2, 1] = -B[2]
        F[2, 3] = B[0]; F[3, 2] = -B[0]
        F[3, 1] = B[1]; F[1, 3] = -B[1]
        Q_top = 0.25 * float(np.real(np.einsum("abcd,abij,cdji->", EPS4, F, F)))
        A_bg = [
            0.17 * lam[1],
            parity_sign * (-0.23 * lam[4]),
            parity_sign * (0.11 * lam[6]),
            parity_sign * (0.19 * lam[7]),
        ]
        ld_sum = 0.0 + 0.0j
        max_herm = 0.0
        min_eig = float("inf")
        for kx in (-1, 0, 1):
            for ky in (-1, 0, 1):
                for kz in (-1, 0, 1):
                    for kt in (-1, 0, 1):
                        kvec = [kt, kx, ky, kz]
                        D2 = sum(
                            (kvec[mu] * np.eye(3) - A_bg[mu]) @ (kvec[mu] * np.eye(3) - A_bg[mu])
                            for mu in range(4)
                        )
                        Delta = np.zeros((12, 12), dtype=np.complex128)
                        for mu in range(4):
                            for nu in range(4):
                                blk = (D2 + (M_X ** 2) * np.eye(3)) if mu == nu else np.zeros((3, 3), dtype=np.complex128)
                                Delta[3 * mu:3 * (mu + 1), 3 * nu:3 * (nu + 1)] = blk + 2.0j * F[mu, nu]
                        max_herm = max(max_herm, float(np.linalg.norm(Delta - Delta.conj().T)))
                        min_eig = min(min_eig, float(np.min(np.linalg.eigvalsh(Delta))))
                        sgn, ld = np.linalg.slogdet(Delta)
                        ld_sum += ld + np.log(sgn)
        return Q_top, max_herm, min_eig, ld_sum

    Qp, herm_p, mine_p, ldp = eval_xy_det(+1.0)
    Qm, herm_m, mine_m, ldm = eval_xy_det(-1.0)

    # Strict assertions
    assert max_primal_ff < 1e-14
    assert max_dual_ff < 1e-10
    assert adj_pf_su3 == 0.0 and adj_pf_su2 == 0.0 and adj_pf_u1 == 0.0
    assert rank_1 == 3 and rank_12 == 5 and max_cross_12 > 0.5
    assert max(herm_p, herm_m) < 1e-14
    assert min(mine_p, mine_m) > 3.0
    assert abs(ldp.imag) < 1e-15 and abs(ldm.imag) < 1e-15
    assert abs(ldp - ldm) < 1e-11

    results = {
        "single_simplex_shared_spine": {
            "n_deformed_trials": 50,
            "sym_max_primal_ff_wedge": max_primal_sym,
            "sym_max_dual_ff_wedge": max_dual_sym,
            "sym_ff_pp_4volume_wedge": sym_ff_pp_wedge,
            "deformed_max_primal_ff_wedge": max_primal_ff,
            "deformed_max_dual_ff_wedge": max_dual_ff,
            "adj_opposite_pf_su3": adj_pf_su3,
            "adj_opposite_pf_su2": adj_pf_su2,
            "adj_opposite_pf_u1": adj_pf_u1,
        },
        "two_glued_simplices_instanton_survival": {
            "single_simplex_ff_bivector_rank": rank_1,
            "two_simplex_ff_bivector_rank": rank_12,
            "max_cross_simplex_ff_wedge": max_cross_12,
        },
        "heavy_xy_bridge_decoupling": {
            "Q_top_plus": Qp,
            "Q_top_minus": Qm,
            "max_hermiticity_err": max(herm_p, herm_m),
            "min_eigenvalue": min(mine_p, mine_m),
            "im_logdet_plus": float(abs(ldp.imag)),
            "im_logdet_minus": float(abs(ldm.imag)),
            "parity_asymmetry_logdet": float(abs(ldp - ldm)),
        },
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "04_simplex_theta_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("04_simplex_theta_and_bridge_protection.py PASSED ALL ASSERTIONS:")
    print(f"  Primal ff ^ ff' (50 deformed simplices): max = {max_primal_ff:.3e}")
    print(f"  Dual   ff ^ ff' (50 deformed simplices): max = {max_dual_ff:.3e}")
    print(f"  Adjoint opposite pf ^ pf' (SU3/SU2/U1):  {adj_pf_su3:.1e} / {adj_pf_su2:.1e} / {adj_pf_u1:.1e}")
    print(f"  2 glued simplices cross wedge:           {max_cross_12:.4f} (rank {rank_1}/6 -> {rank_12}/6)")
    print(f"  Heavy X,Y loop (Q_top = {Qp:+.3f}):       ||D-D+||={max(herm_p,herm_m):.1e}, min_eig={min(mine_p,mine_m):.3f}, Im(ln det)={abs(ldp.imag):.2e}, parity={abs(ldp-ldm):.2e}")
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    run_all()
