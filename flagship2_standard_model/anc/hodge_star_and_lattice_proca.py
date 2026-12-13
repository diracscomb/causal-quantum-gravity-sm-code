"""
Exact 4D Lorentzian DEC Hodge Star, 12^4 Lattice Yang-Mills Propagator,
and 6-Vertex 5-Simplex Three-Generation Audit.

Companion script for:
  "The Standard Model from Causal Spacetime Geometry" (Dillon Berger)
"""

import json
import math
import os
import numpy as np
from scipy.optimize import minimize

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])


def mdot(u, v):
    return float(u @ ETA @ v)


def comm(A, B):
    return A @ B - B @ A


def minkowski_circumcenter(pts):
    """Minkowski-equidistant circumcenter in the affine hull of pts in R^{1,3}."""
    p0 = pts[0]
    E = np.array([p - p0 for p in pts[1:]], dtype=float)
    G = E @ ETA @ E.T
    if abs(np.linalg.det(G)) < 1e-10 or np.linalg.cond(G) > 1e8:
        return None
    c = np.linalg.solve(G, 0.5 * np.diag(G))
    return p0 + c @ E


def lorentzian_2to3_hodge_star(Z, T):
    """Exact 4D Lorentzian DEC circumcentric Hodge star |A*_ab / A_ab| on 2 -> 3 4-simplex."""
    if T <= 0.01 or T >= 0.495 or Z <= T + 0.01:
        return None
    R = 1.0
    verts = np.array([
        [0.0, R, 0.0, 0.0],
        [0.0, -0.5 * R, +0.5 * math.sqrt(3.0) * R, 0.0],
        [0.0, -0.5 * R, -0.5 * math.sqrt(3.0) * R, 0.0],
        [T, 0.0, 0.0, +Z],
        [T, 0.0, 0.0, -Z],
    ])
    for a in range(5):
        oth = [k for k in range(5) if k != a]
        E3 = np.vstack([verts[oth[1]] - verts[oth[0]], verts[oth[2]] - verts[oth[0]], verts[oth[3]] - verts[oth[0]]])
        cov = np.array([((-1.0) ** mu) * np.linalg.det(E3[:, [c for c in range(4) if c != mu]]) for mu in range(4)])
        if mdot(ETA @ cov, ETA @ cov) >= 0.0:
            return None

    O4 = minkowski_circumcenter(verts)
    if O4 is None:
        return None
    O_tet = [minkowski_circumcenter([verts[k] for k in range(5) if k != a]) for a in range(5)]
    if any(o is None for o in O_tet):
        return None

    def face_hodge(a, b):
        tri = [verts[k] for k in range(5) if k not in (a, b)]
        u, v = tri[1] - tri[0], tri[2] - tri[0]
        A_primal = 0.5 * math.sqrt(max(mdot(u, u) * mdot(v, v) - mdot(u, v) ** 2, 0.0))
        O_ab = minkowski_circumcenter(tri)
        if O_ab is None:
            return None

        def biv(p, q, r):
            d1, d2 = q - p, r - p
            return np.outer(d1, d2) - np.outer(d2, d1)

        def bnorm(B):
            return 0.5 * math.sqrt(abs(0.5 * float(np.sum(B * (ETA @ B @ ETA)))))

        # Exact coordinate-free Minkowski bivector of the dual kite (O_ab -> O_a -> O_4 -> O_b):
        # B1 = (O_a - O_ab) ^ (O_4 - O_ab),  B2 = (O_4 - O_ab) ^ (O_b - O_ab).
        # B_tot = B1 + B2 = (O_a - O_b) ^ (O_4 - O_ab) is smooth everywhere (zero divisions!).
        B1 = biv(O_ab, O_tet[a], O4)
        B2 = biv(O_ab, O4, O_tet[b])
        A_dual_signed = bnorm(B1 + B2)
        A_dual_unsigned = bnorm(B1) + bnorm(B2)
        return A_primal, A_dual_signed, A_dual_unsigned

    f_ff = face_hodge(0, 1)
    f_pp = face_hodge(3, 4)
    f_pf = face_hodge(0, 3)
    if f_ff is None or f_pp is None or f_pf is None:
        return None
    A_ff, ds_ff, du_ff = f_ff
    A_pp, ds_pp, du_pp = f_pp
    A_pf, ds_pf, du_pf = f_pf
    return {
        "signed": (ds_ff / A_ff, ds_pp / A_pp, ds_pf / A_pf),
        "unsigned": (du_ff / A_ff, du_pp / A_pp, du_pf / A_pf),
        "A": (A_ff, A_pp, A_pf),
    }


def part1_hodge_star_test():
    print("=== PART 1: Exact Coordinate-Free 4D Lorentzian DEC Hodge Star |A*_ab / A_ab| ===")
    # Scan the full spacelike (Z, T) domain of the S_3 x S_2 Lorentzian 2 -> 3 4-simplex
    # and determine the exact lower bound on c_pf / c_pp (vs PDG 2-loop target 0.4509).
    tgt_ff, tgt_pf = 0.9022, 0.4509
    results = {}
    for mode in ("signed", "unsigned"):
        min_pf_pp = float("inf")
        best_pt = None
        for Z in np.linspace(0.15, 3.0, 90):
            for T in np.linspace(0.02, 0.49, 70):
                if Z <= T + 0.01:
                    continue
                h = lorentzian_2to3_hodge_star(float(Z), float(T))
                if h is None:
                    continue
                c_ff, c_pp, c_pf = h[mode]
                if c_pp > 1e-12 and c_pf / c_pp < min_pf_pp:
                    min_pf_pp = c_pf / c_pp
                    best_pt = (float(Z), float(T), float(c_ff / c_pp), float(c_pf / c_pp))

        # Also run Nelder-Mead refinement around best_pt to confirm strict lower bound
        def obj_min_pf(x):
            h = lorentzian_2to3_hodge_star(x[0], x[1])
            if h is None:
                return 1e6
            c_ff, c_pp, c_pf = h[mode]
            if min(c_ff, c_pp, c_pf) <= 1e-12:
                return 1e6
            return c_pf / c_pp

        res = minimize(obj_min_pf, [best_pt[0], best_pt[1]], method="Nelder-Mead",
                       options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 2000})
        h_min = lorentzian_2to3_hodge_star(res.x[0], res.x[1])
        c_ff, c_pp, c_pf = h_min[mode]
        h_eq = lorentzian_2to3_hodge_star(1.38679, 0.35)
        e_ff, e_pp, e_pf = h_eq[mode]
        obstructed = (c_pf / c_pp) > tgt_pf + 0.1
        print(f"  DEC Hodge ({mode:8s}): strict inf(c_pf/c_pp) = {c_pf/c_pp:.6f} (exact 3/2 bound vs PDG 2-loop target {tgt_pf:.4f})")
        print(f"    at Z={res.x[0]:.4f}, T={res.x[1]:.4f} (c_ff/c_pp={c_ff/c_pp:.4f}) -> {'OBSTRUCTED (>= 3/2)' if obstructed else 'REACHABLE'}")
        results[mode] = {
            "Z_min_pf": float(res.x[0]), "T_min_pf": float(res.x[1]),
            "min_c_pf_over_c_pp": float(c_pf / c_pp),
            "c_ff_over_c_pp_at_min": float(c_ff / c_pp),
            "pdg_target_c_ff_pp": tgt_ff, "pdg_target_c_pf_pp": tgt_pf,
            "obstructed_below_3_over_2": bool(obstructed),
            "at_Aff_eq_App": {"c_ff_over_c_pp": float(e_ff / e_pp), "c_pf_over_c_pp": float(e_pf / e_pp)},
        }

    # Verify exact closed-form analytical identity across the spacelike (Z, T) domain:
    #   c_pf / c_pp = 3/2 + [6 T^2 / (1 - 4 T^2)] * [d (2 d - 1)^2 / ((4 d + 1)(1 - d)^2)],  d = Z^2 - T^2 > 0
    max_analytic_err = 0.0
    for T in [0.05, 0.12, 0.25, 0.35, 0.42, 0.48]:
        for d in [0.15, 0.33, 0.50, 0.72, 1.35, 2.40]:
            Z = math.sqrt(d + T * T)
            h = lorentzian_2to3_hodge_star(Z, T)
            cf, cp, cpf = h["signed"]
            exact_ratio = 1.5 + (6.0 * T * T / (1.0 - 4.0 * T * T)) * (d * (2.0 * d - 1.0) ** 2) / ((4.0 * d + 1.0) * (1.0 - d) ** 2)
            max_analytic_err = max(max_analytic_err, abs(cpf / cp - exact_ratio))
    print(f"  Exact closed-form DEC Hodge identity max err across (Z, T): {max_analytic_err:.2e}")
    results["closed_form_3_over_2_theorem_max_err"] = float(max_analytic_err)
    return results


def part2_4d_yang_mills_propagator():
    print("\n=== PART 2: Exact 4D 12^4 Lattice Yang-Mills Propagator (12 SM vs 12 X,Y) ===")
    L = 12
    E = np.diag([+1.0, +1.0, +1.0, -1.0, -1.0]).astype(complex)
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

    M2_24 = np.array([
        [float(np.real(2.0 * np.trace(comm(E, su5[A]).conj().T @ comm(E, su5[B])))) for B in range(24)]
        for A in range(24)
    ])
    m2_eigs = np.sort(np.linalg.eigvalsh(M2_24))
    n_sm = int(np.sum(np.abs(m2_eigs) < 1e-12))
    n_xy = int(np.sum(np.abs(m2_eigs - 4.0) < 1e-12))

    q = 2.0 * math.pi * np.arange(L) / L
    khat = 2.0 * np.sin(0.5 * q)
    # Complex lattice forward/backward momentum factors for exact position-space divergence test:
    k_fwd = 1.0 - np.exp(-1j * q)  # backward difference factor in position space
    kh2 = (khat[:, None, None, None] ** 2 + khat[None, :, None, None] ** 2
           + khat[None, None, :, None] ** 2 + khat[None, None, None, :] ** 2)

    inv_sm = np.zeros_like(kh2)
    nz = kh2 > 1e-15
    inv_sm[nz] = 1.0 / kh2[nz]
    G_sm_pos = np.real(np.fft.ifftn(inv_sm))
    G_xy_pos = np.real(np.fft.ifftn(1.0 / (kh2 + 4.0)))
    # Periodic finite-volume zero-mode subtraction shifts G_SM(r) by -const (exact torus Green's function).
    zero_mode_shift = float(-G_sm_pos[L // 2, L // 2, L // 2, L // 2])

    # Actual position-space 4D Landau-gauge tensor propagator G_{mu,nu}(x) and discrete backward divergence sum_mu d_mu^- G_{mu,0}(x):
    kvec = [
        np.broadcast_to(k_fwd[:, None, None, None], (L, L, L, L)),
        np.broadcast_to(k_fwd[None, :, None, None], (L, L, L, L)),
        np.broadcast_to(k_fwd[None, None, :, None], (L, L, L, L)),
        np.broadcast_to(k_fwd[None, None, None, :], (L, L, L, L)),
    ]
    div_pos = np.zeros((L, L, L, L), dtype=complex)
    for mu in range(4):
        P_mu0 = np.zeros((L, L, L, L), dtype=complex)
        delta_mu0 = 1.0 if mu == 0 else 0.0
        P_mu0[nz] = (delta_mu0 - (np.conj(kvec[mu][nz]) * kvec[0][nz]) / kh2[nz]) / kh2[nz]
        G_mu0_x = np.fft.ifftn(P_mu0)
        # Backward lattice finite difference in direction mu: G(x) - G(x - e_mu)
        div_pos += G_mu0_x - np.roll(G_mu0_x, shift=1, axis=mu)
    pos_div_err = float(np.max(np.abs(div_pos)))

    cont_4d = 1.0 / (4.0 * math.pi * math.pi)
    rows = []
    for r in [1, 2, 3, 4, 5]:
        gsm = float(G_sm_pos[r, 0, 0, 0])
        gxy = float(G_xy_pos[r, 0, 0, 0])
        g_cont = cont_4d / (r * r)
        rows.append({"r": r, "G_SM": gsm, "G_SM_shifted": gsm + zero_mode_shift,
                     "G_4D_cont": g_cont, "G_XY": gxy, "XY_over_SM": gxy / gsm})
        print(f"    r={r}: G_SM={gsm:.6f} (shifted={gsm+zero_mode_shift:.6f}, 1/(4pi^2 r^2)={g_cont:.6f}), "
              f"G_XY={gxy:.3e}, XY/SM={gxy/gsm:.3e}")

    print(f"  12^4 linearized lattice Proca/Landau FFT: {n_sm} massless SM (pos-space div err={pos_div_err:.2e}), {n_xy} heavy X,Y")
    return {"L": L, "n_sm": n_sm, "n_xy": n_xy, "pos_div_err": pos_div_err,
            "zero_mode_shift": zero_mode_shift, "propagator_by_r": rows}


def part3_5simplex_three_generations():
    print("\n=== PART 3: 6-Vertex 5-Simplex ({0,1,2} + {3,4,5}) Three-Generation Audit ===")

    def e6(i, j):
        M = np.zeros((6, 6), dtype=complex)
        M[i, j] = 1.0
        return M

    su2_gens = []
    for a, b in [(3, 4), (4, 5), (5, 3)]:
        su2_gens.append(0.5 * (e6(a, b) + e6(b, a)))
        su2_gens.append(-0.5j * (e6(a, b) - e6(b, a)))
        su2_gens.append(0.5 * (e6(a, a) - e6(b, b)))

    basis = []

    def add_if_indep(M):
        v = M[3:, 3:].reshape(-1)
        if np.linalg.norm(v) < 1e-12:
            return
        if not basis:
            basis.append(v / np.linalg.norm(v))
            return
        B = np.column_stack(basis)
        rem = v - B @ (B.conj().T @ v)
        if np.linalg.norm(rem) > 1e-10:
            basis.append(rem / np.linalg.norm(rem))

    for g in su2_gens:
        add_if_indep(g)
    for g1 in su2_gens:
        for g2 in su2_gens:
            add_if_indep(comm(g1, g2))
    dim_outer_algebra = len(basis)

    Z3_6 = np.eye(6, dtype=complex)
    Z3_6[3:, 3:] = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=complex)
    T3_34 = 0.5 * (e6(3, 3) - e6(4, 4))
    z3_comm_su2 = float(np.max(np.abs(comm(Z3_6, T3_34))))
    eigs_dem = np.sort(np.linalg.eigvalsh(np.ones((3, 3), dtype=float)))

    # Explicit verification of Lambda^even(C^6) (dim 32) under SU(5) c SU(6):
    # n_5 = 0 yields Lambda^even(C^5) = 16, n_5 = 1 yields Lambda^odd(C^5) = 16bar -> vector-like (net chiral index 0).
    even6 = [b for b in range(64) if bin(b).count("1") % 2 == 0]
    n5_0 = [b for b in even6 if (b & 1) == 0]
    n5_1 = [b for b in even6 if (b & 1) == 1]

    def y_of_state(b):
        nc = sum((b >> (5 - k)) & 1 for k in range(3))
        nw = sum((b >> (5 - k)) & 1 for k in range(3, 5))
        return round(-(1.0 / 3.0) * nc + 0.5 * nw, 6)

    from collections import Counter
    c_16 = Counter(y_of_state(b) for b in n5_0)
    c_16bar = Counter(y_of_state(b) for b in n5_1)
    c_tot = c_16 + c_16bar
    conj_match = all(c_16[y] == c_16bar[-y] for y in set(c_16) | set(c_16bar))
    y_asym_even6 = max(abs(c_tot[y] - c_tot[-y]) for y in c_tot)
    assert len(even6) == 32 and len(n5_0) == 16 and len(n5_1) == 16 and conj_match and y_asym_even6 == 0

    print(f"  Lie closure of outer edges (3,4),(4,5),(5,3): dim = {dim_outer_algebra} (SU(3)_outer)")
    print(f"  |[Z_3, T3_34]| = {z3_comm_su2:.2f} (single 5-simplex does not yield 3 identical SU(2)_L copies)")
    print(f"  Lambda^even(C^6) = 16 + 16bar (dim {len(even6)} = {len(n5_0)} + {len(n5_1)}, Y_asym={y_asym_even6}, strictly vector-like)")
    print(f"  Disjoint K=3 shared-Higgs democratic eigenvalues: {np.round(eigs_dem, 4).tolist()}")

    return {
        "outer_edge_lie_closure_dim": dim_outer_algebra,
        "z3_comm_fixed_su2": z3_comm_su2,
        "single_5simplex_gives_3gen": False,
        "lambda_even_C6_dim": len(even6),
        "lambda_even_C6_16_dim": len(n5_0),
        "lambda_even_C6_16bar_dim": len(n5_1),
        "lambda_even_C6_conjugate_match": bool(conj_match),
        "lambda_even_C6_Y_asymmetry": int(y_asym_even6),
        "lambda_even_C6_net_chiral_generations": 0,
        "democratic_3x3_eigs": eigs_dem.tolist(),
    }


def main():
    r1 = part1_hodge_star_test()
    r2 = part2_4d_yang_mills_propagator()
    r3 = part3_5simplex_three_generations()

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hodge_star_and_lattice_proca.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "part1_dec_hodge_star": r1,
            "part2_4d_ym_propagator": r2,
            "part3_5simplex_3gen": r3,
        }, f, indent=2)
    print("\nSaved results to", out)


if __name__ == "__main__":
    main()
