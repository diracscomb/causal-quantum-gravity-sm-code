#!/usr/bin/env python3
"""
sphere_binding_and_3d_crystal.py
================================================================================
First-principles investigation of the dynamical binding
side of the "gravitating quantum 2-sphere bound state" hypothesis:

  PART 1A - Exact Unconstrained Dynamical Binding of 4 Quantum 2-Spheres into
            ONE Rigid Regular Quantum Pyramid
    - Full unconstrained Hilbert space H_4 = V_j^(x)4 for j = 1/2, 1, 3/2, 2
      (dims 16, 81, 256, 625) - ZERO Gauss closure imposed by hand!
    - Tests BOTH the single-triple Hamiltonian
        H_tet^(123) = (g_G^2 / 2) J_tot^2 + lambda_V [J_1.J_2, J_2.J_3]^2
                    = (g_G^2 / 2) J_tot^2 - lambda_V Q_123^2
      AND the 100% S_4-permutation-invariant Hamiltonian
        H_tet^(S4)  = (g_G^2 / 2) J_tot^2 - (lambda_V / 4) sum_{a<b<c} Q_abc^2
      explicitly verifying:
        * Exact identity [J_1.J_2, J_2.J_3] = -i Q_123 and Q_abc^2 === Q_123^2
          on J_tot = 0 (< 1e-14),
        * Exact critical closure coupling ratio (g_G^2 / lambda_V)_crit(j) above
          which J_tot = 0 beats every open J_tot > 0 state (and checking the
          Cauchy-Binet global-bound theorem for H_tet^(S4)!),
        * Exact chiral ground doublet {|R>, |L>}, exact 2j mod 3 S_4 Berry-phase
          classification (A_1 + A_2 vs symmetry-protected 2D irrep E!),
        * Splitting into a UNIQUE symmetric ground state |+> = (|R>+|L>)/sqrt(2)
          via S_4-invariant parity-even tunneling eps_T sum_{a<b} (J_a.J_b)^2
          when 2j == 0 (mod 3), vs chiral bias -eps_P Q for all j,
        * Exact spontaneous closure ||J_tot |gs>|| < 1e-14, exact <cos theta_ab>
          = 1/3 on all 6 edges, positive shape gap Delta E_shape (j >= 1) and
          closure gap Delta E_closure,
        * Stiffness under random symmetry-breaking perturbations eps * H_pert
          (both SU(2)-invariant and unconstrained random Hermitian matrices),
        * Exact large-j scaling in J_tot = 0 up to j = 16 (V_max/V_cl -> 1,
          overlap |<Psi_LS^reg | R>|^2, sigma(cos theta) ~ 1/sqrt(j), gap scaling).

  PART 1B - Exact Dynamical Face-to-Face Gluing of TWO Pyramids (8 Quantum 2-Spheres)
    - (1B-i) Naive 8-sphere antiferromagnetic bond:
        H_geom = H_A + H_B + g_glue (J_{4A} + J_{4B})^2
      EXACT dense diagonalization at j = 1/2 (dim 256) and EXACT sparse matrix-free
      Lanczos at j = 1 (dim 6,561, cross-checked against dense at j=1/2 to <1e-14)
      across g_glue / g_G^2 in {0.01 .. 100}. Proves & quantifies the EXACT
      FRUSTRATION no-go theorem [J_tot(A), J_{4A}.J_{4B}] != 0!
    - (1B-ii) Gauge-invariant shared-face (holonomy-eliminated) gluing on
      V_j^(x)3_A (x) V_j^(x)3_B (j = 1/2, 1, 3/2; dims 64, 729, 4096):
      ZERO frustration, exact closure of both pyramids, maximal volumes, exact
      S_EE(A:B) = ln(2j + 1) (plus audit of self-selection with vs without area lock).
    - (1B-iii) Graded Quantum 2-Sphere Face: Kostant-Steinberg shell
      R_rho(SU(N_c)) singlet gluing H_shell = g_shell sum_a (T_a^(4A) + T_a^(4B))^2
      for N_c = 2, 3, 4 (dims 4, 64, 4096) AND full coupled 1024-dim [V_{1/2}^4 x R_rho]^2:
      ZERO frustration, exact closure, exact maximal volume, exact gap, and exact
      area-law entanglement entropy S_shell = (ln 2 / 2) N_c(N_c - 1) (combining
      additively with shared-face geometric gluing to ln N_c + S_shell!).

  PART 2 - Solving the 3D Multi-Sphere 1D-Rod / Hollow-Shell Obstruction
    - Exact quintic spline tabulation of the matrix-eigenvalue potentials
      V_SUSY(d), V_QM-2body(d), E_B(d), ln det M_FP(d) for (3,3) spheres at both
      m = 0 (pure YM+Myers) and m = 0.345 (massive dS benchmark), verified to < 1e-10.
    - Exact 4th-order Richardson finite-difference gradient verification (< 1e-10)
      for EVERY multi-sphere model.
    - Systematic 4-sphere rigid-tetrahedron check + M = 32 and M = 64 3D packing
      + radial-uniformity / hollow-shell / sliver / void / Regge diagnostics:
        * (2A) Pairwise V_SUSY(d) + V_QM-2body(d) (~ -A/d + B/d^2) at m = 0:
          exposes non-extensive M^{-1/3} compression (shrinking toward d_tach!).
        * (2B-i) Hollow-shell controls: -c_m ln det M_FP(d) + harmonic trap
          (and one-loop boson + log control) - proves nabla^2(-ln r) = -1/r^2 < 0 hollows out
          the 3D interior into a 2D shell!
        * (2B-ii) Self-bound extensive H-stable 3D crystals (ZERO external trap!):
          Yukawa-screened exact V_SUSY(d) + B/d^4 AND Ruelle-stable -A/d^4 + B/d^8
          - constant d_min(M) > d_tach from M = 32 -> 64, uniform 3D bulk, < 5%
          slivers, 0 voids, flat Regge R^(3) ~ 1e-16!
        * (2C) Charged / U(1)-Flux Matrix Ensemble:
          V_flux = sum_{i<j} [V_SUSY(d_ij; m=0.345) + Q^2 / d_ij] + (m^2 n / 2) sum_i |x_i|^2
          (using the exact m = 0.345 mass-deformed harmonic term):
            - Exact Thomson/Berenstein uniform 3D bulk ball at M = 32 and M = 64
              (constant d_min/d_tach, rho_in/rho_out ~ 1.0, slivers < 5%, 0 voids,
              flat Regge curvature ~ 1e-16),
            - Exact finite-temperature Euclidean matrix ensemble exp(-beta V_flux)
              via Metropolis-Hastings MCMC across Gamma in {5, 50, 200, 1000}
              showing spontaneous Wigner crystallization into a uniform 3D mesh,
            - Exact ZERO-COORDINATE algebraic extraction via the self-energy-
              subtracted commutator distances d_alg + 5-point Cayley-Menger empty
              circumsphere (100% Delaunay match, 100% S^2 interior vertex links,
              flat Regge curvature, and P1 FEM spectral dimension d_s ~ 3!).

Run cleanly under:
  python3 -W error sphere_binding_and_3d_crystal.py
"""

import json
import math
import os
import time
from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.interpolate import make_interp_spline
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.spatial import ConvexHull, Delaunay

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
SIGMA = [SX, SY, SZ]

EPS3 = [
    (0, 1, 2, +1.0), (1, 2, 0, +1.0), (2, 0, 1, +1.0),
    (0, 2, 1, -1.0), (2, 1, 0, -1.0), (1, 0, 2, -1.0),
]

_SU2_CACHE = {}


# ==============================================================================
# SHARED EXACT SU(2), CLEBSCH-GORDAN, AND KOSTANT-STEINBERG UTILITIES
# ==============================================================================

def su2_generators_j(j):
    """Exact Hermitian spin-j SU(2) generators (J_x, J_y, J_z), dim = 2j + 1."""
    key = int(round(2.0 * j))
    if key in _SU2_CACHE:
        return _SU2_CACHE[key]
    n = key + 1
    ms = np.arange(j, -j - 0.5, -1.0)
    Jz = np.diag(ms).astype(np.complex128)
    Jp = np.zeros((n, n), dtype=np.complex128)
    for k in range(n - 1):
        mv = ms[k + 1]
        Jp[k, k + 1] = math.sqrt(max(0.0, j * (j + 1.0) - mv * (mv + 1.0)))
    Jx = 0.5 * (Jp + Jp.conj().T)
    Jy = -0.5j * (Jp - Jp.conj().T)
    res = (Jx, Jy, Jz)
    _SU2_CACHE[key] = res
    return res


def su2_generators_n(n):
    return su2_generators_j(0.5 * (n - 1))


def random_unitary(n, rng):
    """Haar-random n x n unitary matrix (Mezzadri 2007)."""
    Z = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / math.sqrt(2.0)
    Q, R = np.linalg.qr(Z)
    d = np.diag(R)
    ph = d / np.maximum(np.abs(d), 1e-15)
    return Q * ph[None, :]


def quantum_tetrahedron_Q_tridiag(j):
    """Exact tridiagonal Hermitian Q = J_1.(J_2 x J_3) on H_tet(j,j,j,j) in (12)-recoupling basis."""
    nk = int(round(2.0 * j)) + 1
    ks = [float(k) for k in range(nk)]
    Q = np.zeros((nk, nk), dtype=np.complex128)
    for i in range(1, nk):
        k = ks[i]
        num = (((2.0 * j + 1.0) ** 2 - k * k) * (k * k)) ** 2
        ak = math.sqrt(max(0.0, num)) / (4.0 * math.sqrt(4.0 * k * k - 1.0))
        Q[i, i - 1] = 1j * ak
        Q[i - 1, i] = -1j * ak
    return ks, Q


def cg_table_exact(j1, j2):
    """Exact 15-digit Condon-Shortley Clebsch-Gordan table <j1 m1; j2 m2 | k M>."""
    kmin, kmax = abs(j1 - j2), j1 + j2
    nk = int(round(kmax - kmin)) + 1
    n1 = int(round(2.0 * j1 + 1.0))
    cg = {ki: np.zeros((int(round(2.0 * (kmin + ki) + 1.0)), n1), dtype=np.float64) for ki in range(nk)}
    prev_vecs = {}
    nM_pos = int(math.floor(kmax)) + 1
    for step_M in range(nM_pos):
        M = kmax - step_M
        if M < -1e-9:
            break
        m1_hi = min(j1, M + j2)
        m1_lo = max(-j1, M - j2)
        dim_M = int(round(m1_hi - m1_lo)) + 1
        m1s = np.array([m1_hi - i for i in range(dim_M)], dtype=np.float64)
        m2s = M - m1s
        diag = j1 * (j1 + 1.0) + j2 * (j2 + 1.0) + 2.0 * m1s * m2s
        if dim_M > 1:
            off = np.sqrt(
                (j1 * (j1 + 1.0) - m1s[:-1] * (m1s[:-1] - 1.0))
                * (j2 * (j2 + 1.0) - m2s[:-1] * (m2s[:-1] + 1.0))
            )
            evals, evecs = eigh_tridiagonal(diag, off)
        else:
            evals = diag
            evecs = np.ones((1, 1), dtype=np.float64)
        k_start = max(kmin, M)
        ki_start = int(round(k_start - kmin))
        i1_offset = int(round(j1 - m1_hi))
        new_prev = {}
        for col in range(dim_M):
            ki = ki_start + col
            k = kmin + ki
            assert abs(evals[col] - k * (k + 1.0)) < 1e-10
            v = evecs[:, col].copy()
            if abs(M - k) < 1e-9:
                if v[0] < 0.0:
                    v = -v
            else:
                vp = prev_vecs[ki]
                jm = np.zeros(dim_M, dtype=np.float64)
                for idx_c in range(dim_M):
                    m1 = m1s[idx_c]
                    m2 = m2s[idx_c]
                    i1 = i1_offset + idx_c
                    val = 0.0
                    if i1 > 0 and abs((M + 1.0) - (m1 + 1.0)) <= j2 + 1e-9:
                        val += vp[i1 - 1] * math.sqrt(max(0.0, j1 * (j1 + 1.0) - (m1 + 1.0) * m1))
                    if abs(m2 + 1.0) <= j2 + 1e-9 and abs((M + 1.0) - m1) <= j2 + 1e-9:
                        val += vp[i1] * math.sqrt(max(0.0, j2 * (j2 + 1.0) - (m2 + 1.0) * m2))
                    jm[idx_c] = val
                ov = float(np.dot(v, jm))
                assert abs(ov) > 1e-7
                if ov < 0.0:
                    v = -v
            fv = np.zeros(n1, dtype=np.float64)
            fv[i1_offset:i1_offset + dim_M] = v
            cg[ki][int(round(k - M))] = fv
            new_prev[ki] = fv
            if M > 1e-9:
                sgn_sym = 1.0 if int(round(j1 + j2 - k)) % 2 == 0 else -1.0
                cg[ki][int(round(k + M))] = sgn_sym * fv[::-1]
        prev_vecs = new_prev
    return cg


def livine_speziale_regular_intertwiner(j):
    """Exact normalized Livine-Speziale coherent regular tetrahedron in (12)-recoupling basis."""
    n_reg = [
        np.array([-1.0, -1.0, -1.0]) / math.sqrt(3.0),
        np.array([-1.0, +1.0, +1.0]) / math.sqrt(3.0),
        np.array([+1.0, -1.0, +1.0]) / math.sqrt(3.0),
        np.array([+1.0, +1.0, -1.0]) / math.sqrt(3.0),
    ]
    two_j = int(round(2.0 * j))
    n_dim = two_j + 1
    cohs = []
    for nv in n_reg:
        th = math.acos(max(-1.0, min(1.0, float(nv[2]))))
        phi = math.atan2(float(nv[1]), float(nv[0]))
        z0 = math.cos(0.5 * th) * np.exp(-0.5j * phi)
        z1 = math.sin(0.5 * th) * np.exp(0.5j * phi)
        vec = np.array(
            [math.sqrt(math.comb(two_j, i)) * (z0 ** (two_j - i)) * (z1 ** i) for i in range(n_dim)],
            dtype=np.complex128,
        )
        cohs.append(vec)
    cg = cg_table_exact(j, j)
    nk = two_j + 1
    psi = np.zeros(nk, dtype=np.complex128)
    for k_idx in range(nk):
        k = float(k_idx)
        mat = cg[k_idx]
        nM = 2 * k_idx + 1
        inv_sq = 1.0 / math.sqrt(float(nM))
        tot = 0.0 + 0.0j
        for row in range(nM):
            M = k - row
            row_neg = int(round(k + M))
            sgn = 1.0 if int(round(k - M)) % 2 == 0 else -1.0
            a12 = 0.0 + 0.0j
            a34 = 0.0 + 0.0j
            for i1 in range(n_dim):
                m1 = j - i1
                m2 = M - m1
                if abs(m2) <= j + 1e-9:
                    a12 += mat[row, i1] * cohs[0][i1] * cohs[1][int(round(j - m2))]
                m4 = -M - m1
                if abs(m4) <= j + 1e-9:
                    a34 += mat[row_neg, i1] * cohs[2][i1] * cohs[3][int(round(j - m4))]
            tot += sgn * inv_sq * a12 * a34
        psi[k_idx] = tot
    return psi / float(np.linalg.norm(psi))


def build_4sphere_operators(j):
    """
    Build ALL exact dense operators on the FULL unconstrained Hilbert space H_4 = V_j^(x)4:
      J[f][a], J_tot^2, J_dot[a,b] = J_a.J_b, Q_{abc} (all 4 triples),
      Q123^2, Q_sym^2 = (1/4) sum_{a<b<c} Q_{abc}^2, H_shape_mix = sum_{a<b} (J_a.J_b)^2,
      and exact permutation matrices P_123 (3-cycle) and P_34 (transposition / parity).
    """
    n = int(round(2.0 * j + 1.0))
    dim = n ** 4
    Ls = su2_generators_j(j)
    In = np.eye(n, dtype=np.complex128)

    def emb(f_idx, M):
        out = np.array([[1.0 + 0j]])
        for f in range(4):
            out = np.kron(out, M if f == f_idx else In)
        return out

    J = [[emb(f, Ls[a]) for a in range(3)] for f in range(4)]
    Jtot = [sum(J[f][a] for f in range(4)) for a in range(3)]
    Jtot2 = sum(Jtot[a] @ Jtot[a] for a in range(3))
    Jtot2 = 0.5 * (Jtot2 + Jtot2.conj().T)

    Jdot = {}
    for a in range(4):
        for b in range(a + 1, 4):
            op = sum(J[a][c] @ J[b][c] for c in range(3))
            Jdot[(a, b)] = 0.5 * (op + op.conj().T)

    # Exact commutator check: [J_0.J_1, J_1.J_2] == -i Q_{012}
    comm_01_12 = Jdot[(0, 1)] @ Jdot[(1, 2)] - Jdot[(1, 2)] @ Jdot[(0, 1)]

    triples = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    Q_triples = {}
    for (f1, f2, f3) in triples:
        Qop = np.zeros((dim, dim), dtype=np.complex128)
        for a, b, c, sgn in EPS3:
            Qop += sgn * (J[f1][a] @ J[f2][b] @ J[f3][c])
        Q_triples[(f1, f2, f3)] = 0.5 * (Qop + Qop.conj().T)

    n_Q123 = max(1.0, float(np.linalg.norm(Q_triples[(0, 1, 2)])))
    comm_id_err = float(np.linalg.norm(comm_01_12 - (-1j * Q_triples[(0, 1, 2)]))) / n_Q123
    assert comm_id_err < 1e-13, f"Commutator identity error: {comm_id_err}"

    Q123 = Q_triples[(0, 1, 2)]
    Q123_sq = Q123 @ Q123
    Q123_sq = 0.5 * (Q123_sq + Q123_sq.conj().T)
    n_Q123_sq = max(1.0, float(np.linalg.norm(Q123_sq)))
    comm_sq_err = float(np.linalg.norm((comm_01_12 @ comm_01_12) - (-Q123_sq))) / n_Q123_sq
    assert comm_sq_err < 1e-13

    Qsym_sq = 0.25 * sum(Q_triples[t] @ Q_triples[t] for t in triples)
    Qsym_sq = 0.5 * (Qsym_sq + Qsym_sq.conj().T)

    # S_4-invariant parity-even shape operator sum_{a<b} (J_a.J_b)^2
    H_dot2 = sum(op @ op for op in Jdot.values())
    H_dot2 = 0.5 * (H_dot2 + H_dot2.conj().T)

    # Permutation operators on V_j^(x)4: P_123 sends (i0,i1,i2,i3) -> (i1,i2,i0,i3), P_34 swaps 2<->3
    def perm_mat(perm):
        P = np.zeros((dim, dim), dtype=np.complex128)
        idx = np.arange(dim).reshape((n, n, n, n))
        idx_p = np.transpose(idx, perm).ravel()
        P[idx_p, np.arange(dim)] = 1.0
        return P

    P_123 = perm_mat((1, 2, 0, 3))
    P_34 = perm_mat((0, 1, 3, 2))

    # Verify Q_sym^2 commutes with J_tot^2, P_123, and P_34 to relative precision < 1e-13!
    n_Qs = max(1.0, float(np.linalg.norm(Qsym_sq)))
    n_J2 = max(1.0, float(np.linalg.norm(Jtot2)))
    assert float(np.linalg.norm(Qsym_sq @ Jtot2 - Jtot2 @ Qsym_sq)) / (n_Qs * n_J2) < 1e-13
    assert float(np.linalg.norm(Qsym_sq @ P_123 - P_123 @ Qsym_sq)) / n_Qs < 1e-13
    assert float(np.linalg.norm(Qsym_sq @ P_34 - P_34 @ Qsym_sq)) / n_Qs < 1e-13

    return {
        "j": j,
        "n": n,
        "dim": dim,
        "J": J,
        "Jtot": Jtot,
        "Jtot2": Jtot2,
        "Jdot": Jdot,
        "Q_triples": Q_triples,
        "Q123": Q123,
        "Q123_sq": Q123_sq,
        "Qsym_sq": Qsym_sq,
        "H_dot2": H_dot2,
        "P_123": P_123,
        "P_34": P_34,
        "comm_id_err": comm_id_err,
        "comm_sq_err": comm_sq_err,
    }


# ==============================================================================
# PART 1A: EXACT UNCONSTRAINED DYNAMICAL BINDING OF 4 QUANTUM 2-SPHERES
# ==============================================================================

def run_part1a():
    """
    Exact unconstrained diagonalization of H_tet on V_j^(x)4 for j = 1/2, 1, 3/2, 2
    PLUS exact J_tot=0 large-j scaling up to j = 16!
    """
    unconstrained_rows = []
    perturbation_rows = []

    for j in [0.5, 1.0, 1.5, 2.0]:
        ops = build_4sphere_operators(j)
        Jtot2 = ops["Jtot2"]
        Q123 = ops["Q123"]
        Q123_sq = ops["Q123_sq"]
        Qsym_sq = ops["Qsym_sq"]
        H_dot2 = ops["H_dot2"]
        P_123 = ops["P_123"]
        P_34 = ops["P_34"]
        Jdot = ops["Jdot"]
        dim = ops["dim"]
        j_cas = j * (j + 1.0)
        V_cl_cas = (math.sqrt(2.0) / 3.0) * math.sqrt((4.0 / (3.0 * math.sqrt(3.0))) * (j_cas ** 1.5))

        # 1. Exact decomposition by J_tot sector to find max Q123^2 and max Q_sym^2 in EVERY J_tot!
        ev_J, ec_J = np.linalg.eigh(Jtot2)
        P0 = ec_J[:, ev_J < 1e-9]
        assert P0.shape[1] == int(round(2.0 * j + 1.0))

        # Check all 4 Q_abc^2 are IDENTICAL on J_tot = 0
        q0_ref = P0.conj().T @ Q123_sq @ P0
        n_q0 = max(1.0, float(np.linalg.norm(q0_ref)))
        q_s4_on_0_err = max(
            float(np.linalg.norm(P0.conj().T @ (ops["Q_triples"][t] @ ops["Q_triples"][t]) @ P0 - q0_ref)) / n_q0
            for t in ops["Q_triples"]
        )
        assert q_s4_on_0_err < 1e-12

        # Cross-check Q123 eigenvalues on P0 against exact tridiagonal Racah Q_matrix
        Q0 = P0.conj().T @ Q123 @ P0
        Q0 = 0.5 * (Q0 + Q0.conj().T)
        ev_Q0, ec_Q0 = np.linalg.eigh(Q0)
        _, Q_tri = quantum_tetrahedron_Q_tridiag(j)
        ev_Qtri = np.linalg.eigvalsh(Q_tri)
        tri_err = float(np.max(np.abs(ev_Q0 - ev_Qtri)))
        assert tri_err < 1e-12

        q2_max_J0 = float(ev_Q0[-1] ** 2)
        q2_2nd_J0 = float(sorted(set(round(float(x * x), 11) for x in ev_Q0))[-2]) if len(ev_Q0) >= 3 else None

        # Find exact critical (g_G^2 / lambda_V)_crit across ALL J_tot > 0 sectors!
        # Energy in sector J is (g_G^2 / 2) * J(J+1) - lambda_V * q2_max(J).
        # J = 0 wins globally iff (g_G^2 / 2) * J(J+1) - lambda_V * q2_max(J) > -lambda_V * q2_max(0)
        # i.e. g_G^2 / lambda_V > max_{J >= 1} [ 2 * (q2_max(J) - q2_max(0)) / (J(J+1)) ].
        sector_max_123 = {}
        sector_max_sym = {}
        crit_ratio_123 = 0.0
        crit_ratio_sym = 0.0
        max_J = int(round(4.0 * j))
        for J_val in range(0, max_J + 1):
            mask = np.abs(ev_J - J_val * (J_val + 1.0)) < 1e-7
            if not np.any(mask):
                continue
            PJ = ec_J[:, mask]
            m123 = float(np.max(np.linalg.eigvalsh(0.5 * (PJ.conj().T @ Q123_sq @ PJ + (PJ.conj().T @ Q123_sq @ PJ).conj().T))))
            msym = float(np.max(np.linalg.eigvalsh(0.5 * (PJ.conj().T @ Qsym_sq @ PJ + (PJ.conj().T @ Qsym_sq @ PJ).conj().T))))
            sector_max_123[str(J_val)] = m123
            sector_max_sym[str(J_val)] = msym
            if J_val >= 1:
                r123 = 2.0 * (m123 - q2_max_J0) / (J_val * (J_val + 1.0))
                rsym = 2.0 * (msym - q2_max_J0) / (J_val * (J_val + 1.0))
                crit_ratio_123 = max(crit_ratio_123, r123)
                crit_ratio_sym = max(crit_ratio_sym, rsym)

        # 2. Pick a clean super-critical coupling for full unconstrained diagonalization:
        #    lambda_V = 1.0, g_G^2 = max(10.0, 2.5 * max(crit_ratio_123, crit_ratio_sym, 1.0)) * (j_cas ** 2)
        lam_V = 1.0
        g_G2 = max(4.0 * q2_max_J0, 2.5 * max(crit_ratio_123, crit_ratio_sym) + 2.0)

        H_123 = 0.5 * g_G2 * Jtot2 - lam_V * Q123_sq
        H_S4 = 0.5 * g_G2 * Jtot2 - lam_V * Qsym_sq
        H_123 = 0.5 * (H_123 + H_123.conj().T)
        H_S4 = 0.5 * (H_S4 + H_S4.conj().T)

        ev_123, ec_123 = np.linalg.eigh(H_123)
        ev_S4, ec_S4 = np.linalg.eigh(H_S4)

        E0_S4 = float(ev_S4[0])
        gs_mask = (ev_S4 - E0_S4) < 1e-9
        gs_deg = int(np.sum(gs_mask))
        assert gs_deg == 2, f"Expected exact chiral doublet (deg=2) at j={j}, got {gs_deg}"
        U_gs = ec_S4[:, gs_mask]  # (dim, 2)

        # Diagonalize Q123 inside the 2D ground doublet to isolate |R> (+q_max) and |L> (-q_max)
        Q_in_gs = U_gs.conj().T @ Q123 @ U_gs
        Q_in_gs = 0.5 * (Q_in_gs + Q_in_gs.conj().T)
        q_gs_ev, q_gs_ec = np.linalg.eigh(Q_in_gs)
        psi_L = U_gs @ q_gs_ec[:, 0]
        psi_R = U_gs @ q_gs_ec[:, 1]
        # Lock relative phase via parity swap P_34 |R> = |L> (since P_34 Q123 P_34 = -Q123!)
        ov_p = np.vdot(psi_L, P_34 @ psi_R)
        assert abs(abs(ov_p) - 1.0) < 1e-12
        psi_L = (P_34 @ psi_R)
        psi_plus = (psi_R + psi_L) / math.sqrt(2.0)
        psi_minus = (psi_R - psi_L) / math.sqrt(2.0)

        # Classify S_4 representation of the ground doublet via 3-cycle P_123 eigenvalue on |R>!
        lam_123_R = complex(np.vdot(psi_R, P_123 @ psi_R))
        is_A1_A2 = bool(abs(lam_123_R - 1.0) < 1e-10)
        s4_irrep = "A1 + A2 (1D+1D)" if is_A1_A2 else "E (2D symmetry-protected)"

        # Check exact spontaneous closure, dihedrals, volume on |R>, |L>, |+>, |->
        def state_geom_metrics(psi):
            cl_norm = math.sqrt(sum(float(np.linalg.norm(ops["Jtot"][a] @ psi) ** 2) for a in range(3)))
            cos_list = []
            sig_list = []
            for key, op in Jdot.items():
                m1 = float(np.real(np.vdot(psi, op @ psi)))
                m2 = float(np.real(np.vdot(psi, op @ (op @ psi))))
                c = -m1 / j_cas
                s = math.sqrt(max(0.0, m2 - m1 * m1)) / j_cas
                cos_list.append(c)
                sig_list.append(s)
            q2_val = float(np.real(np.vdot(psi, Qsym_sq @ psi)))
            V_val = (math.sqrt(2.0) / 3.0) * (max(q2_val, 0.0) ** 0.25)
            return {
                "closure_norm": cl_norm,
                "cos_min": min(cos_list),
                "cos_max": max(cos_list),
                "max_cos_err_from_1_3": max(abs(c - 1.0 / 3.0) for c in cos_list),
                "sigma_cos_mean": float(np.mean(sig_list)),
                "V_exact": V_val,
                "V_over_Vcl": V_val / V_cl_cas,
            }

        m_R = state_geom_metrics(psi_R)
        m_plus = state_geom_metrics(psi_plus)
        m_minus = state_geom_metrics(psi_minus)
        assert m_R["closure_norm"] < 1e-13
        assert m_R["max_cos_err_from_1_3"] < 1e-13

        # Compute exact shape gap (inside J_tot = 0) and closure gap (to lowest J_tot >= 1 state)
        shape_gap = (q2_max_J0 - q2_2nd_J0) * lam_V if q2_2nd_J0 is not None else None
        # Lowest eigenvalue in J_tot >= 1 for H_S4 and H_123
        E_open_S4 = min(0.5 * g_G2 * (Jv * (Jv + 1.0)) - lam_V * sector_max_sym[str(Jv)] for Jv in range(1, max_J + 1) if str(Jv) in sector_max_sym)
        E_open_123 = min(0.5 * g_G2 * (Jv * (Jv + 1.0)) - lam_V * sector_max_123[str(Jv)] for Jv in range(1, max_J + 1) if str(Jv) in sector_max_123)
        closure_gap_S4 = E_open_S4 - E0_S4
        closure_gap_123 = E_open_123 - float(ev_123[0])
        total_gap_S4 = float(ev_S4[gs_deg] - E0_S4)

        # Check parity-mixing splitting via S_4-invariant parity-even H_dot2 = sum_{a<b} (J_a.J_b)^2
        M_dot2_gs = U_gs.conj().T @ H_dot2 @ U_gs
        ev_dot2_gs = np.linalg.eigvalsh(0.5 * (M_dot2_gs + M_dot2_gs.conj().T))
        dot2_split = float(ev_dot2_gs[1] - ev_dot2_gs[0])
        # Test H_S4 + eps_T * H_dot2 (and -eps_T * H_dot2) to check unique symmetric ground state |+>
        eps_T = 0.05
        H_tun = H_S4 - eps_T * H_dot2  # sign chosen to check both |+> and |->
        ev_tun, ec_tun = np.linalg.eigh(0.5 * (H_tun + H_tun.conj().T))
        tun_gap = float(ev_tun[1] - ev_tun[0])
        tun_gs_m = state_geom_metrics(ec_tun[:, 0])
        ov_plus_tun = abs(complex(np.vdot(psi_plus, ec_tun[:, 0]))) ** 2
        ov_minus_tun = abs(complex(np.vdot(psi_minus, ec_tun[:, 0]))) ** 2

        unconstrained_rows.append({
            "j": j,
            "full_dim": dim,
            "dim_J0": int(round(2.0 * j + 1.0)),
            "comm_id_err": ops["comm_id_err"],
            "Q_S4_identical_on_J0_err": q_s4_on_0_err,
            "Q_tridiag_match_err": tri_err,
            "q2_max_J0": q2_max_J0,
            "q2_max_global_123": max(sector_max_123.values()),
            "q2_max_global_S4": max(sector_max_sym.values()),
            "crit_gG2_over_lamV_123": crit_ratio_123,
            "crit_gG2_over_lamV_S4": crit_ratio_sym,
            "S4_global_max_in_J0": bool(crit_ratio_sym <= 1e-12),
            "g_G2_used": g_G2,
            "E0_S4": E0_S4,
            "gs_degeneracy": gs_deg,
            "P123_eigenvalue_on_R": [float(np.real(lam_123_R)), float(np.imag(lam_123_R))],
            "S4_doublet_irrep": s4_irrep,
            "shape_gap_DeltaE": shape_gap,
            "closure_gap_S4": closure_gap_S4,
            "closure_gap_123": closure_gap_123,
            "total_gap_above_doublet_S4": total_gap_S4,
            "state_R": m_R,
            "state_plus": m_plus,
            "state_minus": m_minus,
            "parity_even_Hdot2_splitting_per_unit": dot2_split,
            "with_epsT_0p05_Hdot2": {
                "unique_gs_gap": tun_gap,
                "ov_with_plus": ov_plus_tun,
                "ov_with_minus": ov_minus_tun,
                "max_cos_err_from_1_3": tun_gs_m["max_cos_err_from_1_3"],
                "closure_norm": tun_gs_m["closure_norm"],
            },
        })

        # 3. Stiffness / Adversarial Perturbation Test (ZERO floppy modes!)
        #    Test BOTH (a) doublet subspace leakage under generic unconstrained random H_pert,
        #    AND (b) unique chiral state |R> (with small chiral bias -eps_P * Q123) under
        #    non-regular shape + full unconstrained perturbations!
        rng = np.random.default_rng(1000 + int(round(2.0 * j)))
        # Random SU(2)-invariant non-regular shape perturbation (breaks S_4!)
        w_ab = rng.normal(size=6)
        H_nonreg = sum(w * op for w, op in zip(w_ab, Jdot.values()))
        H_nonreg /= float(np.linalg.norm(H_nonreg, 2))
        # Completely generic unconstrained Hermitian perturbation (breaks SU(2) AND S_4!)
        A_r = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        H_rand = 0.5 * (A_r + A_r.conj().T)
        H_rand /= float(np.linalg.norm(H_rand, 2))

        eps_p = 0.05 * total_gap_S4
        # (a) Unbiased doublet leakage under full unconstrained H_rand
        ev_pr, ec_pr = np.linalg.eigh(H_S4 + eps_p * H_rand)
        gs_pr = ec_pr[:, 0]
        doublet_ov_rand = float(np.linalg.norm(U_gs.conj().T @ gs_pr) ** 2)
        cl_rand = math.sqrt(sum(float(np.linalg.norm(ops["Jtot"][a] @ gs_pr) ** 2) for a in range(3)))

        # (b) Unbiased doublet leakage under SU(2)-invariant non-regular H_nonreg
        ev_pn, ec_pn = np.linalg.eigh(H_S4 + eps_p * H_nonreg)
        gs_pn = ec_pn[:, 0]
        doublet_ov_nonreg = float(np.linalg.norm(U_gs.conj().T @ gs_pn) ** 2)

        # (c) Chirality-selected unique ground state (H_S4 - eps_P * Q123) perturbed by eps_p * H_rand
        eps_P = 0.25 * total_gap_S4 / max(math.sqrt(q2_max_J0), 1e-12)
        H_chiral = H_S4 - eps_P * Q123
        ev_c0, ec_c0 = np.linalg.eigh(H_chiral)
        gap_chiral = float(ev_c0[1] - ev_c0[0])
        eps_pc = 0.05 * gap_chiral
        ev_cp, ec_cp = np.linalg.eigh(H_chiral + eps_pc * H_rand)
        gs_cp = ec_cp[:, 0]
        fid_chiral = abs(complex(np.vdot(ec_c0[:, 0], gs_cp))) ** 2
        m_cp = state_geom_metrics(gs_cp)

        perturbation_rows.append({
            "j": j,
            "eps_over_gap": 0.05,
            "doublet_retention_random_full": doublet_ov_rand,
            "doublet_leakage_random_full": 1.0 - doublet_ov_rand,
            "doublet_retention_nonreg_SU2": doublet_ov_nonreg,
            "closure_norm_under_full_rand": cl_rand,
            "chiral_unique_gap": gap_chiral,
            "chiral_unique_fidelity_under_rand": fid_chiral,
            "chiral_unique_max_cos_err": m_cp["max_cos_err_from_1_3"],
            "chiral_unique_V_rel_drift": abs(m_cp["V_exact"] - m_R["V_exact"]) / m_R["V_exact"],
        })

    # 4. Exact Large-j Scaling on J_tot = 0 up to j = 16 (exact tridiagonal Q + LS overlap!)
    large_j_rows = []
    for j in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]:
        ks, Q_mat = quantum_tetrahedron_Q_tridiag(j)
        ev_q, ec_q = np.linalg.eigh(Q_mat)
        q_max = float(ev_q[-1])
        v_R = ec_q[:, -1]
        v_L = ec_q[:, 0]
        j_cas = j * (j + 1.0)
        V_max = (math.sqrt(2.0) / 3.0) * math.sqrt(q_max)
        V_cl_cas = (math.sqrt(2.0) / 3.0) * math.sqrt((4.0 / (3.0 * math.sqrt(3.0))) * (j_cas ** 1.5))
        V_cl_lin = (math.sqrt(2.0) / 3.0) * math.sqrt((4.0 / (3.0 * math.sqrt(3.0))) * (j ** 3.0))

        # Exact J_1.J_2 is DIAGONAL in recoupling basis: 0.5*(k(k+1) - 2*j*(j+1))
        j12_diag = np.array([0.5 * (k * (k + 1.0) - 2.0 * j_cas) for k in ks], dtype=float)
        cos_diag = -j12_diag / j_cas
        p_R = np.abs(v_R) ** 2
        mean_cos_R = float(np.sum(p_R * cos_diag))
        sig_cos_R = math.sqrt(max(0.0, float(np.sum(p_R * (cos_diag - mean_cos_R) ** 2))))
        # Check cross-term <L | cos_12 | R> -> vanishes IFF 2j == 0 (mod 3)!
        cross_cos_LR = abs(complex(np.vdot(v_L, cos_diag * v_R)))

        # Shape gap Delta(Q^2) = q_max^2 - q_2nd^2 (ev_q is exact +/- symmetric)
        assert abs(ev_q[-1] + ev_q[0]) < 1e-10 * max(1.0, abs(ev_q[-1]))
        if len(ev_q) >= 3:
            q2_max_val = float(ev_q[-1] ** 2)
            q2_2nd_val = float(ev_q[-2] ** 2)
            dQ2 = q2_max_val - q2_2nd_val
            rel_dQ2 = dQ2 / q2_max_val
        else:
            dQ2 = None
            rel_dQ2 = None

        # Exact overlap with Livine-Speziale coherent regular tetrahedron!
        psi_ls = livine_speziale_regular_intertwiner(j)
        ls_ov_R = abs(complex(np.vdot(psi_ls, v_R))) ** 2
        ls_ov_L = abs(complex(np.vdot(psi_ls, v_L))) ** 2
        ls_ov_doublet = ls_ov_R + ls_ov_L

        large_j_rows.append({
            "j": j,
            "two_j_mod_3": int(round(2.0 * j)) % 3,
            "dim_J0": len(ks),
            "q_max": q_max,
            "V_max": V_max,
            "V_over_Vcl_casimir": V_max / V_cl_cas,
            "V_over_Vcl_linear_j": V_max / V_cl_lin,
            "mean_cos_12_on_R": mean_cos_R,
            "sigma_cos_12_on_R": sig_cos_R,
            "sqrt_j_times_sigma_cos": math.sqrt(j) * sig_cos_R,
            "abs_cross_L_cos12_R": cross_cos_LR,
            "Delta_Q2_shape_gap": dQ2,
            "rel_Delta_Q2_over_Qmax2": rel_dQ2,
            "j_times_rel_Delta_Q2": (j * rel_dQ2) if rel_dQ2 is not None else None,
            "LS_regular_overlap_max_chiral": max(ls_ov_R, ls_ov_L),
            "LS_regular_overlap_doublet": ls_ov_doublet,
        })

    return {
        "unconstrained_exact_diag": unconstrained_rows,
        "perturbation_stiffness": perturbation_rows,
        "large_j_scaling_J0": large_j_rows,
    }


# ==============================================================================
# PART 1B: EXACT DYNAMICAL FACE-TO-FACE GLUING OF TWO PYRAMIDS
# ==============================================================================

def build_sun_orthonormal_basis(Nc):
    """Orthonormal Hermitian su(Nc) basis Tr_fund(H_a H_b) = delta_{ab}."""
    H_list = []
    for i in range(Nc):
        for j in range(i + 1, Nc):
            Hs = np.zeros((Nc, Nc), dtype=np.complex128)
            Hs[i, j] = Hs[j, i] = 1.0 / math.sqrt(2.0)
            Ha = np.zeros((Nc, Nc), dtype=np.complex128)
            Ha[i, j] = -1j / math.sqrt(2.0)
            Ha[j, i] = +1j / math.sqrt(2.0)
            H_list.extend([Hs, Ha])
    for k in range(1, Nc):
        Hd = np.zeros((Nc, Nc), dtype=np.complex128)
        norm = math.sqrt(k * (k + 1.0))
        for i in range(k):
            Hd[i, i] = 1.0 / norm
        Hd[k, k] = -float(k) / norm
        H_list.append(Hd)
    d = Nc * Nc - 1
    H_flat = np.array([H.reshape(-1) for H in H_list])
    f = np.zeros((d, d, d), dtype=np.float64)
    for a in range(d):
        for b in range(a + 1, d):
            comm = H_list[a] @ H_list[b] - H_list[b] @ H_list[a]
            coeffs = np.real(-1j * (H_flat.conj() @ comm.reshape(-1)))
            f[a, b, :] = coeffs
            f[b, a, :] = -coeffs
    return H_list, f


def build_single_R_rho_generators(Nc):
    """Build exact irreducible R_rho(SU(Nc)) generators T_a (dim = 2^{Nc(Nc-1)/2}) via Kostant D_K."""
    d = Nc * Nc - 1
    _, f = build_sun_orthonormal_basis(Nc)
    m = d // 2
    sX = sparse.csc_matrix(SX)
    sY = sparse.csc_matrix(SY)
    sZ = sparse.csc_matrix(SZ)
    I2 = sparse.eye(2, format="csc", dtype=np.complex128)

    def kron_list(ops):
        out = ops[0]
        for o in ops[1:]:
            out = sparse.kron(out, o, format="csc")
        return out

    gammas = []
    for k in range(m):
        gammas.append(kron_list([sZ] * k + [sX] + [I2] * (m - 1 - k)))
        gammas.append(kron_list([sZ] * k + [sY] + [I2] * (m - 1 - k)))
    if d % 2 == 1:
        gammas.append(kron_list([sZ] * m))
    dim_S = gammas[0].shape[0]
    dim_R = 1 << (Nc * (Nc - 1) // 2)

    bc_cache = {}
    T_ops = []
    for a in range(d):
        Ta = sparse.csc_matrix((dim_S, dim_S), dtype=np.complex128)
        for b in range(d):
            for c in range(b + 1, d):
                fabc = f[a, b, c]
                if abs(fabc) > 1e-14:
                    if (b, c) not in bc_cache:
                        bc_cache[(b, c)] = (gammas[b] @ gammas[c]).tocsc()
                    Ta = Ta + (-0.5j * fabc) * bc_cache[(b, c)]
        T_ops.append(Ta.tocsc())

    DK = sparse.csc_matrix((dim_S, dim_S), dtype=np.complex128)
    for a in range(d):
        for b in range(a + 1, d):
            if not np.any(np.abs(f[a, b, b + 1:]) > 1e-14):
                continue
            if (a, b) not in bc_cache:
                bc_cache[(a, b)] = (gammas[a] @ gammas[b]).tocsc()
            gab = bc_cache[(a, b)]
            for c in range(b + 1, d):
                fabc = f[a, b, c]
                if abs(fabc) > 1e-14:
                    DK = DK + (-0.5j * fabc) * (gab @ gammas[c])
    DK_dense = DK.toarray()
    DK_dense = 0.5 * (DK_dense + DK_dense.conj().T)
    ev_dk, ec_dk = np.linalg.eigh(DK_dense)
    U_ir = ec_dk[:, ev_dk > 0.0]
    assert U_ir.shape[1] == dim_R
    T_ir = []
    for Ta in T_ops:
        M = U_ir.conj().T @ Ta.toarray() @ U_ir
        T_ir.append(0.5 * (M + M.conj().T))
    return dim_R, T_ir


def bipartition_entropy(psi_vec, dA, dB):
    """Exact von Neumann entanglement entropy S_EE(A:B) from SVD of reshaped state."""
    M = psi_vec.reshape((dA, dB))
    s = np.linalg.svd(M, compute_uv=False)
    p = s[s > 1e-13] ** 2
    p = p / np.sum(p)
    return float(-np.sum(p * np.log(p))), int(len(p))


def run_part1b():
    """
    Three exact dynamical face-to-face two-pyramid gluing tests:
      (1B-i)   Naive 8-sphere bond H_A + H_B + g_glue (J_{4A} + J_{4B})^2 (j=1/2 dense, j=1 exact Lanczos)
      (1B-ii)  Gauge-invariant shared-face gluing on V_j^(x)3_A (x) V_j^(x)3_B (j=1/2, 1, 3/2)
      (1B-iii) Kostant-Steinberg shell R_rho(SU(N_c)) gluing (N_c=2, 3, 4) + full 1024-dim check.
    """
    # --- (1B-i) Naive 8-Sphere Antiferromagnetic Bond (Frustration Audit!) ---
    naive_8sphere = {}
    for j in [0.5, 1.0]:
        ops = build_4sphere_operators(j)
        n = ops["n"]
        dA = ops["dim"]  # 16 for j=1/2, 81 for j=1
        j_cas = j * (j + 1.0)
        q2_max = float(np.max(np.linalg.eigvalsh(ops["Qsym_sq"])))
        g_G2 = 10.0 if j == 0.5 else 20.0
        lam_V = 1.0
        H_single = 0.5 * g_G2 * ops["Jtot2"] - lam_V * ops["Qsym_sq"]
        H_single = 0.5 * (H_single + H_single.conj().T)
        J4_list = ops["J"][3]  # face 4 (index 3) on one pyramid
        Jtot2_single = ops["Jtot2"]
        Qsym2_single = ops["Qsym_sq"]
        V_max_single = (math.sqrt(2.0) / 3.0) * (q2_max ** 0.25)

        # Verify algebraic frustration commutator ||[J_tot^2(A), J_{4A}.J_{4B}]|| > 0!
        # Since [J_tot^2(A), J_{4A}^a] != 0, measure ||[J_tot^2, J_4^z]||_F!
        frust_comm = float(np.linalg.norm(Jtot2_single @ J4_list[2] - J4_list[2] @ Jtot2_single))
        assert frust_comm > 1.0

        # Matrix-free exact action of H_8 = H_A x I + I x H_B + g_glue * (2 j(j+1) + 2 sum_a J_{4A}^a x J_{4B}^a)
        # on reshaped Psi of shape (dA, dA):
        #   (A x B) vec(Psi) = vec(A @ Psi @ B.T)
        H_single_T = H_single.T.copy()
        J4_T = [op.T.copy() for op in J4_list]

        def make_linop(g_glue):
            shift = 2.0 * g_glue * j_cas
            def matvec(v):
                M = v.reshape((dA, dA))
                out = H_single @ M + M @ H_single_T + shift * M
                if g_glue != 0.0:
                    for a in range(3):
                        out += (2.0 * g_glue) * (J4_list[a] @ M @ J4_T[a])
                return out.ravel()
            return LinearOperator((dA * dA, dA * dA), matvec=matvec, dtype=np.complex128)

        # Cross-check matrix-free LinearOperator against explicit 256x256 dense matrix at j = 1/2!
        linop_chk_err = None
        if j == 0.5:
            IdA = np.eye(dA, dtype=np.complex128)
            g_test = 3.7
            H_dense_chk = (
                np.kron(H_single, IdA) + np.kron(IdA, H_single)
                + 2.0 * g_test * j_cas * np.eye(dA * dA, dtype=np.complex128)
                + 2.0 * g_test * sum(np.kron(J4_list[a], J4_list[a]) for a in range(3))
            )
            rng_c = np.random.default_rng(77)
            v_c = rng_c.normal(size=dA * dA) + 1j * rng_c.normal(size=dA * dA)
            ref_hv = H_dense_chk @ v_c
            linop_chk_err = float(np.linalg.norm(make_linop(g_test).matvec(v_c) - ref_hv) / np.linalg.norm(ref_hv))
            assert linop_chk_err < 1e-14

        sweep_rows = []
        # Note: at g_glue > 0, test sweep of ratio g_glue / g_G^2
        for ratio in [0.01, 0.05, 0.20, 0.50, 1.0, 2.0, 5.0, 20.0, 100.0]:
            g_glue = ratio * g_G2
            if j == 0.5:
                IdA = np.eye(dA, dtype=np.complex128)
                H_full = (
                    np.kron(H_single, IdA) + np.kron(IdA, H_single)
                    + 2.0 * g_glue * j_cas * np.eye(dA * dA, dtype=np.complex128)
                    + 2.0 * g_glue * sum(np.kron(J4_list[a], J4_list[a]) for a in range(3))
                )
                H_full = 0.5 * (H_full + H_full.conj().T)
                ev, ec = np.linalg.eigh(H_full)
                E0 = float(ev[0])
                deg = int(np.sum((ev - E0) < 1e-8))
                gap = float(ev[deg] - E0) if deg < len(ev) else 0.0
                psi = ec[:, 0]
            else:
                op_lin = make_linop(g_glue)
                # Request k=8 lowest eigenvalues with exact tolerance
                ev, ec = eigsh(op_lin, k=8, which="SA", tol=1e-12, ncv=36, maxiter=8000)
                order = np.argsort(ev)
                ev = ev[order]
                ec = ec[:, order]
                E0 = float(ev[0])
                deg = int(np.sum((ev - E0) < 1e-7))
                gap = float(ev[deg] - E0) if deg < len(ev) else 0.0

            # Orthonormalize degenerate ground subspace (crucial for ARPACK eigsh!)
            # and resolve chiral degeneracy via Q_A + 0.37 Q_B so S_EE measures TRUE
            # dynamical gluing entanglement (not arbitrary chiral-doublet Bell mixing!).
            U_deg, _ = np.linalg.qr(ec[:, :deg])
            if deg > 1:
                Q_s = ops["Q123"]
                Q_s_T = Q_s.T.copy()
                M_ch = np.zeros((deg, deg), dtype=np.complex128)
                for p in range(deg):
                    Mp = U_deg[:, p].reshape((dA, dA))
                    for q in range(deg):
                        Mq = U_deg[:, q].reshape((dA, dA))
                        M_ch[p, q] = np.vdot(Mp, Q_s @ Mq) + 0.37 * np.vdot(Mp, Mq @ Q_s_T)
                _, vc_d = np.linalg.eigh(0.5 * (M_ch + M_ch.conj().T))
                U_deg = U_deg @ vc_d

            S_list, JtotA2_list, J4dot_list, QA2_list, P0A_list = [], [], [], [], []
            ev_JA, ec_JA = np.linalg.eigh(Jtot2_single)
            P0A_proj = ec_JA[:, ev_JA < 1e-9]
            P0A_mat = P0A_proj @ P0A_proj.conj().T
            for idx_g in range(deg):
                vg = U_deg[:, idx_g]
                Mg = vg.reshape((dA, dA))
                s_val, _ = bipartition_entropy(vg, dA, dA)
                j2a = float(np.real(np.vdot(Mg, Jtot2_single @ Mg)))
                j4d = sum(float(np.real(np.vdot(Mg, J4_list[a] @ Mg @ J4_T[a]))) for a in range(3))
                qa2 = float(np.real(np.vdot(Mg, Qsym2_single @ Mg)))
                p0a = float(np.real(np.vdot(Mg, P0A_mat @ Mg)))
                S_list.append(s_val)
                JtotA2_list.append(j2a)
                J4dot_list.append(j4d)
                QA2_list.append(qa2)
                P0A_list.append(p0a)

            # Singlet fidelity on shared face (4A, 4B) = <(J_{4A}+J_{4B})^2> normalized
            mean_j4d = float(np.mean(J4dot_list))
            mean_j2a = float(np.mean(JtotA2_list))
            mean_qa2 = float(np.mean(QA2_list))
            V_A = (math.sqrt(2.0) / 3.0) * (max(mean_qa2, 0.0) ** 0.25)

            sweep_rows.append({
                "g_glue_over_gG2": ratio,
                "g_glue": g_glue,
                "E0": E0,
                "gs_deg": deg,
                "gap": gap,
                "S_EE_AB_mean": float(np.mean(S_list)),
                "S_EE_AB_max": float(np.max(S_list)),
                "ln_2j_plus_1": math.log(n),
                "Jtot_A_sq": mean_j2a,
                "P_pyramidA_closed": float(np.mean(P0A_list)),
                "J4A_dot_J4B": mean_j4d,
                "singlet_target_minus_j_jp1": -j_cas,
                "singlet_alignment_frac": -mean_j4d / j_cas,
                "V_A_over_Vmax": V_A / V_max_single,
            })

        naive_8sphere[f"j={j}"] = {
            "j": j,
            "full_dim_8spheres": dA * dA,
            "g_G2": g_G2,
            "lam_V": lam_V,
            "frustration_commutator_norm": frust_comm,
            "linop_vs_dense_err": linop_chk_err,
            "sweep": sweep_rows,
        }

    # --- (1B-ii) Gauge-Invariant Shared-Face Gluing on V_j^(x)3_A (x) V_j^(x)3_B ---
    # Here J_{4A}^eff = -(J_{1A}+J_{2A}+J_{3A}), J_{4B}^eff = -(J_{1B}+J_{2B}+J_{3B}).
    # Shared-face closure is J_{4A}^eff + J_{4B}^eff = 0 (= global J_tot(A+B) = 0!),
    # plus area-matching ((J_{4A}^eff)^2 - j(j+1))^2 + ((J_{4B}^eff)^2 - j(j+1))^2,
    # plus volume maximization -lam_V * (Q_A^2 + Q_B^2).
    # ALL FOUR TERMS COMMUTE IDENTICALLY!
    shared_face_rows = []
    for j in [0.5, 1.0, 1.5]:
        n = int(round(2.0 * j + 1.0))
        d3 = n ** 3
        j_cas = j * (j + 1.0)
        Ls = su2_generators_j(j)
        In = np.eye(n, dtype=np.complex128)

        def emb3(f_idx, M):
            out = np.array([[1.0 + 0j]])
            for f in range(3):
                out = np.kron(out, M if f == f_idx else In)
            return out

        J3 = [[emb3(f, Ls[a]) for a in range(3)] for f in range(3)]
        J4eff = [-sum(J3[f][a] for f in range(3)) for a in range(3)]
        J4eff_sq = sum(J4eff[a] @ J4eff[a] for a in range(3))
        J4eff_sq = 0.5 * (J4eff_sq + J4eff_sq.conj().T)

        Q3 = np.zeros((d3, d3), dtype=np.complex128)
        for a, b, c, sgn in EPS3:
            Q3 += sgn * (J3[0][a] @ J3[1][b] @ J3[2][c])
        Q3 = 0.5 * (Q3 + Q3.conj().T)
        Q3_sq = 0.5 * (Q3 @ Q3 + (Q3 @ Q3).conj().T)

        # Verify exact zero commutator [J4eff_sq, Q3_sq] == 0!
        comm_err_shared = float(
            np.linalg.norm(J4eff_sq @ Q3_sq - Q3_sq @ J4eff_sq)
            / max(1.0, float(np.linalg.norm(J4eff_sq)) * float(np.linalg.norm(Q3_sq)))
        )
        assert comm_err_shared < 1e-13

        # Audit: what spin J_4 maximizes Q3^2 WITHOUT area-locking vs WITH area-locking?
        ev_j4, ec_j4 = np.linalg.eigh(J4eff_sq)
        q2_by_J4 = {}
        for two_J4 in range(int(round(2 * j)) % 2, int(round(6 * j)) + 1, 2):
            J4_v = 0.5 * two_J4
            msk = np.abs(ev_j4 - J4_v * (J4_v + 1.0)) < 1e-7
            if np.any(msk):
                P_s = ec_j4[:, msk]
                qs = np.linalg.eigvalsh(0.5 * (P_s.conj().T @ Q3_sq @ P_s + (P_s.conj().T @ Q3_sq @ P_s).conj().T))
                q2_by_J4[str(J4_v)] = float(np.max(qs))
        best_J4_unlocked = max(q2_by_J4.items(), key=lambda kv: kv[1])

        # Exact diagonalization of H_shared on V_j^(x)3_A (x) V_j^(x)3_B (dim = d3^2 = 64, 729, 4096)
        g_G2 = 10.0
        g_area2 = 10.0
        lam_V = 1.0
        H_loc = 0.5 * g_area2 * ((J4eff_sq - j_cas * np.eye(d3, dtype=np.complex128)) @ (J4eff_sq - j_cas * np.eye(d3, dtype=np.complex128))) - lam_V * Q3_sq
        H_loc = 0.5 * (H_loc + H_loc.conj().T)
        H_loc_T = H_loc.T.copy()
        J4_T = [op.T.copy() for op in J4eff]

        def matvec_sh(v):
            M = v.reshape((d3, d3))
            # (J4A + J4B)^2 = J4A^2 + J4B^2 + 2 J4A.J4B
            out = (H_loc + 0.5 * g_G2 * J4eff_sq) @ M + M @ (H_loc_T + 0.5 * g_G2 * J4eff_sq.T)
            for a in range(3):
                out += g_G2 * (J4eff[a] @ M @ J4_T[a])
            return out.ravel()

        op_sh = LinearOperator((d3 * d3, d3 * d3), matvec=matvec_sh, dtype=np.complex128)
        if d3 <= 27:
            # Exact dense for j = 1/2 (64) and j = 1 (729)
            Id3 = np.eye(d3, dtype=np.complex128)
            H_sh_dense = (
                np.kron(H_loc + 0.5 * g_G2 * J4eff_sq, Id3)
                + np.kron(Id3, H_loc + 0.5 * g_G2 * J4eff_sq)
                + g_G2 * sum(np.kron(J4eff[a], J4eff[a]) for a in range(3))
            )
            H_sh_dense = 0.5 * (H_sh_dense + H_sh_dense.conj().T)
            ev, ec = np.linalg.eigh(H_sh_dense)
        else:
            ev, ec = eigsh(op_sh, k=10, which="SA", tol=1e-13, ncv=40, maxiter=8000)
            ord_i = np.argsort(ev)
            ev, ec = ev[ord_i], ec[:, ord_i]

        E0 = float(ev[0])
        deg = int(np.sum((ev - E0) < 1e-8))
        # Expect exact 4-fold chiral ground manifold {|R_A,R_B>, |R_A,L_B>, |L_A,R_B>, |L_A,L_B>}!
        assert deg == 4, f"Expected 4-fold chiral doublet x doublet for shared-face j={j}, got {deg}"
        gap = float(ev[deg] - E0)

        # QR-orthonormalize 4D ground subspace (required for ARPACK degenerate subspace!)
        U4, _ = np.linalg.qr(ec[:, :4])
        # Build 4x4 representations of Q_A and Q_B inside U4
        QA_4 = np.zeros((4, 4), dtype=np.complex128)
        QB_4 = np.zeros((4, 4), dtype=np.complex128)
        for p in range(4):
            Mp = U4[:, p].reshape((d3, d3))
            for q in range(4):
                Mq = U4[:, q].reshape((d3, d3))
                QA_4[p, q] = np.vdot(Mp, Q3 @ Mq)
                QB_4[p, q] = np.vdot(Mp, Mq @ Q3.T)
        # Diagonalize QA_4 + 0.37 * QB_4 to pick pure |R_A, R_B>
        _, vec_ch = np.linalg.eigh(0.5 * ((QA_4 + 0.37 * QB_4) + (QA_4 + 0.37 * QB_4).conj().T))
        psi_RR = U4 @ vec_ch[:, -1]
        M_RR = psi_RR.reshape((d3, d3))

        S_ee, s_rank = bipartition_entropy(psi_RR, d3, d3)
        jtot_AB_sq = float(np.real(
            np.vdot(M_RR, J4eff_sq @ M_RR) + np.vdot(M_RR, M_RR @ J4eff_sq.T)
            + 2.0 * sum(np.vdot(M_RR, J4eff[a] @ M_RR @ J4_T[a]) for a in range(3))
        ))
        j4A_sq_val = float(np.real(np.vdot(M_RR, J4eff_sq @ M_RR)))
        j4A_dot_j4B = sum(float(np.real(np.vdot(M_RR, J4eff[a] @ M_RR @ J4_T[a]))) for a in range(3))
        qA2_val = float(np.real(np.vdot(M_RR, Q3_sq @ M_RR)))
        qB2_val = float(np.real(np.vdot(M_RR, M_RR @ Q3_sq.T)))
        _, Q_tri = quantum_tetrahedron_Q_tridiag(j)
        q2_max_ref = float(np.max(np.linalg.eigvalsh(Q_tri) ** 2))

        assert abs(S_ee - math.log(n)) < 1e-11
        assert abs(jtot_AB_sq) < 1e-11
        assert abs(j4A_sq_val - j_cas) < 1e-11
        assert abs(j4A_dot_j4B - (-j_cas)) < 1e-11
        assert abs(qA2_val - q2_max_ref) < 1e-10 and abs(qB2_val - q2_max_ref) < 1e-10

        shared_face_rows.append({
            "j": j,
            "dim_6spheres": d3 * d3,
            "comm_J4sq_Q3sq_err": comm_err_shared,
            "unlocked_best_J4": float(best_J4_unlocked[0]),
            "unlocked_selects_J4_eq_j": bool(abs(float(best_J4_unlocked[0]) - j) < 1e-9),
            "q2_by_J4": q2_by_J4,
            "E0": E0,
            "gs_deg_chiral": deg,
            "gap_above_ground_manifold": gap,
            "J_tot_AB_sq": jtot_AB_sq,
            "J4A_sq_equals_j_jp1_err": abs(j4A_sq_val - j_cas),
            "J4A_dot_J4B": j4A_dot_j4B,
            "Q_A_sq_over_Qmax_sq": qA2_val / q2_max_ref,
            "Q_B_sq_over_Qmax_sq": qB2_val / q2_max_ref,
            "S_EE_AB": S_ee,
            "ln_2j_plus_1": math.log(n),
            "S_EE_err": abs(S_ee - math.log(n)),
            "schmidt_rank": s_rank,
        })

    # --- (1B-iii) Graded Kostant-Steinberg Shell R_rho(SU(N_c)) Gluing ---
    kostant_shelf_rows = []
    for Nc in [2, 3, 4]:
        dim_R, T_ir = build_single_R_rho_generators(Nc)
        c2_single = 0.25 * Nc * (Nc * Nc - 1.0)
        # H_shelf = sum_a (T_a^(4A) + T_a^(4B))^2 = 2*C2 I + 2 sum_a T_a x T_a
        T_ir_T = [Ta.T.copy() for Ta in T_ir]

        def matvec_sh_R(v):
            M = v.reshape((dim_R, dim_R))
            out = (2.0 * c2_single) * M
            for Ta, TaT in zip(T_ir, T_ir_T):
                out += 2.0 * (Ta @ M @ TaT)
            return out.ravel()

        if dim_R <= 8:
            IR = np.eye(dim_R, dtype=np.complex128)
            H_R = 2.0 * c2_single * np.eye(dim_R * dim_R, dtype=np.complex128)
            for Ta in T_ir:
                H_R += 2.0 * np.kron(Ta, Ta)
            H_R = 0.5 * (H_R + H_R.conj().T)
            ev_r, ec_r = np.linalg.eigh(H_R)
        else:
            op_r = LinearOperator((dim_R * dim_R, dim_R * dim_R), matvec=matvec_sh_R, dtype=np.complex128)
            ev_r, ec_r = eigsh(op_r, k=6, which="SA", tol=1e-11, maxiter=5000)
            ord_r = np.argsort(ev_r)
            ev_r, ec_r = ev_r[ord_r], ec_r[:, ord_r]

        E0_r = float(ev_r[0])
        n_sing = int(np.sum(ev_r < 1e-8))
        gap_r = float(ev_r[1] - E0_r)
        assert n_sing == 1 and abs(E0_r) < 1e-10 and gap_r > 0.5
        S_r, rank_r = bipartition_entropy(ec_r[:, 0], dim_R, dim_R)
        S_exact = 0.5 * math.log(2.0) * Nc * (Nc - 1)
        assert abs(S_r - S_exact) < 1e-11 and rank_r == dim_R
        kostant_shelf_rows.append({
            "Nc": Nc,
            "j_face": 0.5 * (Nc - 1),
            "dim_R_rho": dim_R,
            "dim_R_x_R": dim_R * dim_R,
            "E0_singlet": E0_r,
            "n_singlets": n_sing,
            "shelf_gap_per_g_shelf": gap_r,
            "S_shelf_EE": S_r,
            "S_shelf_exact": S_exact,
            "S_shelf_err": abs(S_r - S_exact),
            "schmidt_rank": rank_r,
            "combined_with_shared_face_S_total": S_r + math.log(Nc),
        })

    # Full coupled explicit 1024-dim check for j=1/2 (N_c=2):
    # [V_{1/2}^(x)4_A (x) R_rho(A)] (x) [V_{1/2}^(x)4_B (x) R_rho(B)], dim = (16*2)^2 = 1024!
    ops_half = build_4sphere_operators(0.5)
    dim_R2, T_ir2 = build_single_R_rho_generators(2)
    g_G2_h, lam_V_h, g_sh_h = 10.0, 1.0, 5.0
    H_geom_half = 0.5 * g_G2_h * ops_half["Jtot2"] - lam_V_h * ops_half["Qsym_sq"]
    H_geom_half = 0.5 * (H_geom_half + H_geom_half.conj().T)
    I16 = np.eye(16, dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)
    # One graded pyramid space has dim 32 = 16 (geom) x 2 (shelf)
    H_A_grad = np.kron(H_geom_half, I2)
    T_A_grad = [np.kron(I16, Ta) for Ta in T_ir2]
    c2_R2 = 0.25 * 2 * 3  # 1.5
    # Verify exact zero commutator between H_A_grad and T_A_grad
    comm_grad = max(float(np.linalg.norm(H_A_grad @ Ta - Ta @ H_A_grad)) for Ta in T_A_grad)
    assert comm_grad < 1e-14

    I32 = np.eye(32, dtype=np.complex128)
    H_1024 = (
        np.kron(H_A_grad, I32) + np.kron(I32, H_A_grad)
        + g_sh_h * (2.0 * c2_R2 * np.eye(1024, dtype=np.complex128) + 2.0 * sum(np.kron(Ta, Ta) for Ta in T_A_grad))
    )
    H_1024 = 0.5 * (H_1024 + H_1024.conj().T)
    ev_1024, ec_1024 = np.linalg.eigh(H_1024)
    E0_1024 = float(ev_1024[0])
    deg_1024 = int(np.sum((ev_1024 - E0_1024) < 1e-9))
    assert deg_1024 == 4  # 2 (chiral A) x 2 (chiral B) x 1 (unique shelf singlet)!
    # Project onto chiral |R_A, R_B> x |singlet_shelf>
    U4_1024 = ec_1024[:, :4]
    QA_g = np.kron(ops_half["Q123"], I2)
    QA_4g = np.zeros((4, 4), dtype=np.complex128)
    QB_4g = np.zeros((4, 4), dtype=np.complex128)
    for p in range(4):
        Mp = U4_1024[:, p].reshape((32, 32))
        for q in range(4):
            Mq = U4_1024[:, q].reshape((32, 32))
            QA_4g[p, q] = np.vdot(Mp, QA_g @ Mq)
            QB_4g[p, q] = np.vdot(Mp, Mq @ QA_g.T)
    _, vc_g = np.linalg.eigh(0.5 * ((QA_4g + 0.37 * QB_4g) + (QA_4g + 0.37 * QB_4g).conj().T))
    psi_1024 = U4_1024 @ vc_g[:, -1]
    M_1024 = psi_1024.reshape((32, 32))
    S_1024, rank_1024 = bipartition_entropy(psi_1024, 32, 32)
    Jtot2_g = np.kron(ops_half["Jtot2"], I2)
    Q2_g = np.kron(ops_half["Qsym_sq"], I2)
    j2A_1024 = float(np.real(np.vdot(M_1024, Jtot2_g @ M_1024)))
    j2B_1024 = float(np.real(np.vdot(M_1024, M_1024 @ Jtot2_g.T)))
    q2A_1024 = float(np.real(np.vdot(M_1024, Q2_g @ M_1024)))
    q2B_1024 = float(np.real(np.vdot(M_1024, M_1024 @ Q2_g.T)))
    assert abs(S_1024 - math.log(2.0)) < 1e-12 and abs(j2A_1024) < 1e-13 and abs(j2B_1024) < 1e-13
    assert abs(q2A_1024 - 3.0 / 16.0) < 1e-13 and abs(q2B_1024 - 3.0 / 16.0) < 1e-13

    full_1024_check = {
        "dim": 1024,
        "comm_Hgeom_Tshelf_err": comm_grad,
        "E0": E0_1024,
        "gs_deg": deg_1024,
        "gap": float(ev_1024[deg_1024] - E0_1024),
        "Jtot_A_sq": j2A_1024,
        "Jtot_B_sq": j2B_1024,
        "Q_A_sq": q2A_1024,
        "Q_B_sq": q2B_1024,
        "S_EE_AB": S_1024,
        "ln_2": math.log(2.0),
        "schmidt_rank": rank_1024,
    }

    return {
        "naive_8sphere_frustration": naive_8sphere,
        "shared_face_holonomy_gluing": shared_face_rows,
        "kostant_shelf_gluing": kostant_shelf_rows,
        "full_1024dim_graded_8sphere_check": full_1024_check,
    }


# ==============================================================================
# PART 2: EXACT AUXILIARY MATRIX POTENTIALS, 3D BULK UNIFORMITY, MCMC & ZERO-COORD
# ==============================================================================

def classical_radius(alpha, m):
    disc = alpha * alpha - 8.0 * m * m
    if disc < 0.0:
        raise ValueError(f"No classical fuzzy sphere for alpha={alpha}, m={m}")
    return 0.25 * (alpha + math.sqrt(disc))


def build_offdiag_operators(n1, n2, r1, r2, d, alpha=1.0, m=0.0):
    """Exact off-diagonal H_phys, M_FP, D_K operators for two fuzzy 2-spheres."""
    L1 = su2_generators_n(n1)
    L2 = su2_generators_n(n2)
    I1 = np.eye(n1, dtype=np.complex128)
    I2 = np.eye(n2, dtype=np.complex128)
    dim = n1 * n2
    Id = np.eye(dim, dtype=np.complex128)
    D = [
        (d if a == 2 else 0.0) * Id
        + r1 * np.kron(L1[a], I2)
        - r2 * np.kron(I1, L2[a].T)
        for a in range(3)
    ]
    K = D[0] @ D[0] + D[1] @ D[1] + D[2] @ D[2]
    K = 0.5 * (K + K.conj().T)
    G = np.vstack(D)
    M_FP = 0.5 * (G.conj().T @ G + (G.conj().T @ G).conj().T)

    H_gf = np.zeros((3 * dim, 3 * dim), dtype=np.complex128)
    for a in range(3):
        H_gf[a * dim:(a + 1) * dim, a * dim:(a + 1) * dim] = K + (m * m) * Id
    for a, b, c, sgn in EPS3:
        C_a = 1j * sgn * (r1 * r1) * L1[c]
        C_b = 1j * sgn * (r2 * r2) * L2[c]
        ad_C = np.kron(C_a, I2) - np.kron(I1, C_b.T)
        H_gf[a * dim:(a + 1) * dim, b * dim:(b + 1) * dim] += 2.0 * ad_C - 1j * alpha * sgn * D[c]
    H_gf = 0.5 * (H_gf + H_gf.conj().T)
    H_raw = 0.5 * ((H_gf - G @ G.conj().T) + (H_gf - G @ G.conj().T).conj().T)

    U, s, _ = np.linalg.svd(G, full_matrices=True)
    rank_G = int(np.sum(s > 1e-12 * max(1.0, float(s[0]))))
    Q_perp = U[:, rank_G:]
    H_phys = Q_perp.conj().T @ H_raw @ Q_perp
    H_phys = 0.5 * (H_phys + H_phys.conj().T)

    D_K = np.kron(SIGMA[0], D[0]) + np.kron(SIGMA[1], D[1]) + np.kron(SIGMA[2], D[2])
    D_K = 0.5 * (D_K + D_K.conj().T)
    return {"D": D, "M_FP": M_FP, "H_phys": H_phys, "D_K": D_K}


def eval_pair_observables(n1, n2, r1, r2, d, alpha=1.0, m=0.0, g2=0.50):
    ops = build_offdiag_operators(n1, n2, r1, r2, d, alpha=alpha, m=m)
    ev_phys = np.linalg.eigvalsh(ops["H_phys"])
    ev_fp = np.linalg.eigvalsh(ops["M_FP"])
    ev_dk = np.linalg.eigvalsh(ops["D_K"])

    K = ops["M_FP"]
    Dz = ops["D"][2]
    Kinv = np.linalg.inv(K)
    KinvDz = Kinv @ Dz
    fp = (1.0 / d) + float(np.real(np.trace(KinvDz)))
    fpp = (-1.0 / (d * d)) + float(np.real(np.trace(Kinv) - 2.0 * np.trace(KinvDz @ KinvDz)))
    M_red = (n1 * n2) / (g2 * (n1 + n2))
    V_qm = (fpp + fp * fp) / (2.0 * M_red)
    logdet_C = float(np.sum(np.log(np.maximum(ev_fp, 1e-300))))
    eb = float(np.sum(np.sqrt(ev_phys))) if ev_phys[0] >= 0.0 else float("nan")
    ef = -float(np.sum(np.abs(ev_dk)))
    return {"E_B": eb, "E_F": ef, "V_susy": eb + ef, "V_qm": V_qm, "logdet_C": logdet_C}


def find_tachyon_onset(n1, n2, r1, r2, alpha=1.0, m=0.0):
    d_kiss = 0.5 * r1 * (n1 - 1) + 0.5 * r2 * (n2 - 1)
    ds = np.linspace(0.05, max(5.0, 6.0 * d_kiss + 2.0 * alpha), 400)
    min_p = np.array([np.linalg.eigvalsh(build_offdiag_operators(n1, n2, r1, r2, dd, alpha, m)["H_phys"])[0] for dd in ds])
    neg = np.where(min_p < 0.0)[0]
    if len(neg) == 0:
        return 0.0
    lo, hi = float(ds[neg[-1]]), float(ds[min(neg[-1] + 1, len(ds) - 1)])
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        v = float(np.linalg.eigvalsh(build_offdiag_operators(n1, n2, r1, r2, mid, alpha, m)["H_phys"])[0])
        if v < 0.0:
            lo = mid
        else:
            hi = mid
    return hi


def build_exact_matrix_splines(n_rank=3, alpha=1.0, m=0.0, g2=0.50):
    """Exact quintic splines in u = sqrt(d - d_tach) verified to < 1e-10."""
    r = classical_radius(alpha, m)
    d_tach = find_tachyon_onset(n_rank, n_rank, r, r, alpha, m)
    d_min = d_tach + 0.04
    d_max = 120.0
    u_min = math.sqrt(d_min - d_tach)
    u_max = math.sqrt(d_max - d_tach)
    s_grid = np.linspace(0.0, 1.0, 320)
    u_grid = u_min * ((u_max / u_min) ** s_grid)
    d_grid = d_tach + u_grid * u_grid

    v_susy = np.empty_like(d_grid)
    v_qm = np.empty_like(d_grid)
    v_eb = np.empty_like(d_grid)
    logdet = np.empty_like(d_grid)
    for i, dd in enumerate(d_grid):
        o = eval_pair_observables(n_rank, n_rank, r, r, float(dd), alpha=alpha, m=m, g2=g2)
        v_susy[i] = o["V_susy"]
        v_qm[i] = o["V_qm"]
        v_eb[i] = o["E_B"]
        logdet[i] = o["logdet_C"]

    sp_susy = make_interp_spline(u_grid, v_susy, k=5)
    sp_qm = make_interp_spline(u_grid, v_qm, k=5)
    sp_eb = make_interp_spline(u_grid, v_eb, k=5)
    sp_log = make_interp_spline(u_grid, logdet, k=5)

    sp_susy_u1 = sp_susy.derivative(1)
    sp_qm_u1 = sp_qm.derivative(1)
    sp_eb_u1 = sp_eb.derivative(1)
    sp_log_u1 = sp_log.derivative(1)

    max_err = 0.0
    for td in [d_tach + 0.12, d_tach + 0.45, 4.7, 12.3, 40.5]:
        tu = math.sqrt(td - d_tach)
        o = eval_pair_observables(n_rank, n_rank, r, r, td, alpha=alpha, m=m, g2=g2)
        max_err = max(
            max_err,
            abs(float(sp_susy(tu)) - o["V_susy"]),
            abs(float(sp_qm(tu)) - o["V_qm"]),
            abs(float(sp_eb(tu)) - o["E_B"]),
            abs(float(sp_log(tu)) - o["logdet_C"]),
        )
    assert max_err < 1e-10, f"Spline accuracy failed (m={m}): {max_err}"

    C1_exact = 0.25 * (alpha * alpha - 4.0 * m * m) * (n_rank * n_rank)
    B_qm_tail = 0.5 * g2 * (2 * n_rank) * (n_rank * n_rank + 1.0)

    def eval_components(d_arr):
        """Return dict of (val, deriv) for V_susy, V_qm, E_B, logdet_C on d_arr (with smooth wall below d_min)."""
        d_arr = np.asarray(d_arr, dtype=float)
        lo = d_arr < d_min
        hi = d_arr > d_max
        mid = (~lo) & (~hi)
        out = {k: (np.zeros_like(d_arr), np.zeros_like(d_arr)) for k in ("susy", "qm", "eb", "logdet")}
        if np.any(mid):
            dm = d_arr[mid]
            um = np.sqrt(dm - d_tach)
            du = 1.0 / (2.0 * um)
            out["susy"][0][mid] = sp_susy(um)
            out["susy"][1][mid] = sp_susy_u1(um) * du
            out["qm"][0][mid] = sp_qm(um)
            out["qm"][1][mid] = sp_qm_u1(um) * du
            out["eb"][0][mid] = sp_eb(um)
            out["eb"][1][mid] = sp_eb_u1(um) * du
            out["logdet"][0][mid] = sp_log(um)
            out["logdet"][1][mid] = sp_log_u1(um) * du
        if np.any(hi):
            dh = d_arr[hi]
            out["susy"][0][hi] = -C1_exact / dh
            out["susy"][1][hi] = C1_exact / (dh * dh)
            out["qm"][0][hi] = B_qm_tail / (dh * dh)
            out["qm"][1][hi] = -2.0 * B_qm_tail / (dh ** 3)
            out["eb"][0][hi] = 2.0 * (n_rank ** 2) * dh
            out["eb"][1][hi] = 2.0 * (n_rank ** 2)
            out["logdet"][0][hi] = 2.0 * (n_rank ** 2) * np.log(dh)
            out["logdet"][1][hi] = 2.0 * (n_rank ** 2) / dh
        if np.any(lo):
            dl = d_arr[lo]
            diff = d_min - dl
            u0 = math.sqrt(d_min - d_tach)
            du0 = 1.0 / (2.0 * u0)
            k_wall = 500.0
            for key, sp_v, sp_d in [
                ("susy", sp_susy, sp_susy_u1),
                ("qm", sp_qm, sp_qm_u1),
                ("eb", sp_eb, sp_eb_u1),
                ("logdet", sp_log, sp_log_u1),
            ]:
                v0 = float(sp_v(u0))
                g0 = float(sp_d(u0)) * du0
                sgn_wall = -1.0 if key == "logdet" else +1.0
                out[key][0][lo] = v0 - g0 * diff + 0.5 * sgn_wall * k_wall * (diff ** 2)
                out[key][1][lo] = g0 - sgn_wall * k_wall * diff
        return out

    def eval_susy_val_only(d_arr):
        """Fast value-only evaluation of exact V_SUSY(d) for MCMC (identical to eval_components['susy'][0])."""
        d_arr = np.asarray(d_arr, dtype=float)
        out = np.empty_like(d_arr)
        hi = d_arr > d_max
        mid = ~hi
        if np.any(mid):
            out[mid] = sp_susy(np.sqrt(np.maximum(d_arr[mid] - d_tach, 1e-12)))
        if np.any(hi):
            out[hi] = -C1_exact / d_arr[hi]
        return out

    return {
        "n_rank": n_rank,
        "alpha": alpha,
        "m": m,
        "g2": g2,
        "r": r,
        "d_tach": d_tach,
        "d_min": d_min,
        "C1_exact": C1_exact,
        "max_spline_err": max_err,
        "eval_components": eval_components,
        "eval_susy_val_only": eval_susy_val_only,
    }


def make_model_objective(pair_fn, k_trap=0.0):
    """Build exact vectorized energy + analytic gradient for pairwise potential + optional (1/2) k_trap sum |x_i|^2."""
    def energy_and_grad(x_flat):
        pts = x_flat.reshape(-1, 3)
        M = len(pts)
        idx_i, idx_j = np.triu_indices(M, 1)
        diff = pts[idx_i] - pts[idx_j]
        dist = np.sqrt(np.sum(diff * diff, axis=1) + 1e-24)
        v_p, dv_dd = pair_fn(dist)
        E = float(np.sum(v_p))
        coef = dv_dd / dist
        f_pair = diff * coef[:, None]
        grad = np.zeros_like(pts)
        np.add.at(grad, idx_i, f_pair)
        np.add.at(grad, idx_j, -f_pair)
        if k_trap > 0.0:
            E += 0.5 * k_trap * float(np.sum(pts * pts))
            grad += k_trap * pts
        return E, grad.ravel()
    return energy_and_grad


def verify_grad_fd(fn, x_chk):
    """4th-order Richardson finite-difference gradient check (returns abs_err, rel_err)."""
    _, g_an = fn(x_chk)
    g_fd = np.zeros_like(g_an)
    h1, h2 = 4e-3, 2e-3
    for k in range(len(x_chk)):
        ek = np.zeros_like(x_chk)
        ek[k] = 1.0
        d1 = (fn(x_chk + h1 * ek)[0] - fn(x_chk - h1 * ek)[0]) / (2.0 * h1)
        d2 = (fn(x_chk + h2 * ek)[0] - fn(x_chk - h2 * ek)[0]) / (2.0 * h2)
        g_fd[k] = (4.0 * d2 - d1) / 3.0
    abs_err = float(np.max(np.abs(g_an - g_fd)))
    rel_err = abs_err / max(1.0, float(np.max(np.abs(g_an))))
    return abs_err, rel_err


def numerical_hessian_from_grad(fn, x, eps=1e-5):
    """High-accuracy central FD Hessian from analytic gradient."""
    n = len(x)
    H = np.zeros((n, n), dtype=float)
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = eps
        _, gp = fn(x + ei)
        _, gm = fn(x - ei)
        H[:, i] = (gp - gm) / (2.0 * eps)
    return 0.5 * (H + H.T)


def compute_intrinsic_regge_3d(pts, simplices, edge_lengths_fn=None):
    """Exact 3D intrinsic Regge calculus on a tetrahedral mesh."""
    M = len(pts)
    tets = [tuple(sorted(int(v) for v in s)) for s in simplices]
    edges_set = set()
    faces_count = {}
    for t in tets:
        for a in range(4):
            for b in range(a + 1, 4):
                edges_set.add((t[a], t[b]))
            face = tuple(t[k] for k in range(4) if k != a)
            faces_count[face] = faces_count.get(face, 0) + 1

    bdy_faces = [f for f, c in faces_count.items() if c == 1]
    bdy_edges = set()
    bdy_verts = set()
    for f in bdy_faces:
        bdy_verts.update(f)
        bdy_edges.add((f[0], f[1]))
        bdy_edges.add((f[0], f[2]))
        bdy_edges.add((f[1], f[2]))

    int_edges = sorted(edges_set - bdy_edges)
    int_verts = sorted(set(range(M)) - bdy_verts)

    ell_map = {}
    for e in edges_set:
        if edge_lengths_fn is None:
            ell_map[e] = float(np.linalg.norm(pts[e[0]] - pts[e[1]]))
        else:
            ell_map[e] = float(edge_lengths_fn(e[0], e[1]))

    dihedral_sum = {e: 0.0 for e in edges_set}
    tet_vols = []
    vert_vols = np.zeros(M, dtype=float)
    n_slivers = 0
    n_int_tets = 0
    n_int_slivers = 0

    for t in tets:
        D2 = np.zeros((4, 4), dtype=float)
        max_e = 0.0
        for i in range(4):
            for j in range(i + 1, 4):
                le = ell_map[(t[i], t[j])]
                D2[i, j] = D2[j, i] = le * le
                if le > max_e:
                    max_e = le
        CM = np.ones((5, 5), dtype=float)
        CM[0, 0] = 0.0
        CM[1:, 1:] = D2
        det_cm = float(np.linalg.det(CM))
        vol = math.sqrt(max(det_cm / 288.0, 0.0))
        tet_vols.append(vol)
        is_sliv = (vol / max(max_e ** 3, 1e-18)) < 0.02
        is_int_t = all(v not in bdy_verts for v in t)
        if is_sliv:
            n_slivers += 1
        if is_int_t:
            n_int_tets += 1
            if is_sliv:
                n_int_slivers += 1
        for v in t:
            vert_vols[v] += 0.25 * vol
        if abs(det_cm) < 1e-18:
            continue
        inv_cm = np.linalg.inv(CM)
        G_inv = inv_cm[1:, 1:]
        for a in range(4):
            for b in range(a + 1, 4):
                cos_th = G_inv[a, b] / math.sqrt(max(G_inv[a, a] * G_inv[b, b], 1e-30))
                cos_th = max(-1.0, min(1.0, float(cos_th)))
                th = math.acos(cos_th)
                other = [k for k in range(4) if k != a and k != b]
                e = (t[other[0]], t[other[1]])
                dihedral_sum[e] += th

    deficits = {e: 2.0 * math.pi - dihedral_sum[e] for e in int_edges}
    K_v = np.zeros(M, dtype=float)
    for e, eps in deficits.items():
        K_v[e[0]] += ell_map[e] * eps
        K_v[e[1]] += ell_map[e] * eps

    chi = M - len(edges_set) + len(faces_count) - len(tets)
    hull = ConvexHull(pts)
    vol_sum = float(np.sum(tet_vols))
    vol_hull = float(hull.volume)
    int_R3 = [float(K_v[v] / vert_vols[v]) for v in int_verts if vert_vols[v] > 1e-12]

    return {
        "n_verts": M,
        "n_edges": len(edges_set),
        "n_faces": len(faces_count),
        "n_tets": len(tets),
        "n_int_verts": len(int_verts),
        "int_vert_frac": len(int_verts) / float(M),
        "n_int_edges": len(int_edges),
        "euler_chi": chi,
        "vol_hull": vol_hull,
        "void_volume_frac": abs(vol_hull - vol_sum) / max(vol_hull, 1e-15),
        "sliver_frac": n_slivers / max(len(tets), 1),
        "int_sliver_frac": (n_int_slivers / n_int_tets) if n_int_tets > 0 else None,
        "max_abs_int_deficit": max((abs(v) for v in deficits.values()), default=0.0),
        "max_abs_int_R3": max((abs(v) for v in int_R3), default=0.0),
    }


def analyze_3d_cloud_uniformity(pts, d_tach, R_th=None):
    """Comprehensive 3D bulk uniformity, shell-hollowing, dimensionality, and Delaunay/Regge metrics."""
    pts = pts - pts.mean(axis=0)
    M = len(pts)
    # PCA aspect ratios
    svals = np.linalg.svd(pts, compute_uv=False)
    aspect_min_max = float(svals[2] / max(svals[0], 1e-15))

    # Pairwise distances
    dm = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(dm, np.inf)
    nn = np.min(dm, axis=1)
    min_d = float(np.min(nn))
    mean_nn = float(np.mean(nn))
    nn_cv = float(np.std(nn) / max(mean_nn, 1e-15))

    # Radial distribution diagnostics (uniform solid 3D ball vs hollow 2D shell!)
    r = np.linalg.norm(pts, axis=1)
    r_max = float(np.max(r))
    r_mean_over_rmax = float(np.mean(r) / max(r_max, 1e-15))  # 0.750 for uniform ball, 1.000 for hollow shell!
    r_rms_over_rmax = float(math.sqrt(float(np.mean(r * r))) / max(r_max, 1e-15))  # 0.7746 for uniform ball, 1.000 for shell!
    # Uniform-ball effective radius from second moment: R_eff = sqrt((5/3) <r^2>)
    R_eff = math.sqrt((5.0 / 3.0) * float(np.mean(r * r)))
    # Inner vs outer half-volume count (split at r_cut = 2^{-1/3} R_eff)
    r_half = R_eff * (0.5 ** (1.0 / 3.0))
    n_in = int(np.sum(r < r_half))
    n_out = M - n_in
    rho_in_over_out = float(n_in) / max(float(n_out), 1e-12)
    # Core density (r < 0.75 * r_max) relative to mean ball density (1.000 for uniform 3D ball, 0.562 for -ln r!)
    n_core = int(np.sum(r < 0.75 * r_max))
    rho_core_over_avg = (n_core / float(M)) / (0.75 ** 3)
    # Empirical CDF of u = (r / R_eff)^3 vs Uniform[0, 1]: KS distance!
    u_sorted = np.sort(np.clip((r / max(R_eff, 1e-15)) ** 3, 0.0, 1.0))
    ecdf_hi = np.arange(1, M + 1, dtype=float) / M
    ecdf_lo = np.arange(0, M, dtype=float) / M
    ks_uniform_ball = float(max(np.max(np.abs(ecdf_hi - u_sorted)), np.max(np.abs(ecdf_lo - u_sorted))))

    tri = Delaunay(pts)
    regge = compute_intrinsic_regge_3d(pts, tri.simplices)

    out = {
        "M": M,
        "pca_s3_over_s1": aspect_min_max,
        "min_pair_dist": min_d,
        "min_pair_over_dtach": min_d / d_tach,
        "all_outside_tachyon": bool(min_d > d_tach),
        "mean_nn": mean_nn,
        "nn_cv": nn_cv,
        "r_max": r_max,
        "R_eff_uniform_ball": R_eff,
        "R_eff_over_R_th": (R_eff / R_th) if R_th is not None else None,
        "r_mean_over_rmax": r_mean_over_rmax,
        "r_rms_over_rmax": r_rms_over_rmax,
        "n_inner_half_vol": n_in,
        "n_outer_half_vol": n_out,
        "rho_in_over_rho_out": rho_in_over_out,
        "rho_core_over_avg": rho_core_over_avg,
        "ks_dist_to_uniform_3d_ball": ks_uniform_ball,
        "regge": regge,
    }
    return out, tri


def algebraic_delaunay_3d(D_mat, k_nn=None, tol=1e-9):
    """Exact coordinate-free 5-point Cayley-Menger empty circumsphere extractor (algebraic-trace)."""
    M = D_mat.shape[0]
    D2 = D_mat ** 2
    if k_nn is None or k_nn >= M - 1:
        adj = [set(range(M)) - {i} for i in range(M)]
    else:
        adj = [set() for _ in range(M)]
        for i in range(M):
            nbrs = np.argsort(D2[i])[1:k_nn + 1]
            for j in nbrs:
                adj[i].add(int(j))
                adj[int(j)].add(i)
    tets = []
    e0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    CM = np.ones((5, 5), dtype=float)
    CM[0, 0] = 0.0
    for i in range(M):
        ni = sorted(v for v in adj[i] if v > i)
        for idx_j, j in enumerate(ni):
            nij = [v for v in ni[idx_j + 1:] if v in adj[j]]
            for idx_k, k in enumerate(nij):
                nijk = [v for v in nij[idx_k + 1:] if v in adj[k]]
                for l in nijk:
                    quad = (i, j, k, l)
                    sub = D2[np.ix_(quad, quad)]
                    CM[1:, 1:] = sub
                    if float(np.linalg.det(CM)) <= 1e-12:
                        continue
                    G = 0.5 * (sub[0, 1:][:, None] + sub[0, 1:][None, :] - sub[1:, 1:])
                    if float(np.min(np.linalg.eigvalsh(G))) <= 1e-12:
                        continue
                    u = np.linalg.solve(CM, e0)
                    deltas = u[0] + D2[:, quad] @ u[1:]
                    deltas[list(quad)] = np.inf
                    if float(np.min(deltas)) > -tol:
                        tets.append(quad)
    return tets


def zero_coordinate_matrix_extraction_audit(pts, n_rank, r_sph, tri_ref, k_nn=None, seed=555):
    """
    EXACT algebraic-trace zero-coordinate algebraic pipeline on converged M-sphere matrix cloud:
      1. Build non-commuting Hermitian blocks X_a^(i) = c_a^(i) I_n + r_sph U_i L_a U_i^dag
         with independent Haar-random U_i in U(n),
      2. Compute gauge-invariant commutator-mass matrix M_raw[i,j]^2 and self-energy-subtracted
         algebraic distance matrix D_alg[i,j] purely from matrix traces (ZERO coordinates!),
      3. Run purely algebraic 5-point Cayley-Menger empty circumsphere extraction,
      4. Verify 100% complex match against Euclidean Delaunay, 100% S^2 interior vertex links,
         exact flat Regge curvature, and coordinate-free P1 FEM spectral dimension d_s!
    """
    rng = np.random.default_rng(seed)
    M = len(pts)
    L3 = su2_generators_n(n_rank)
    In = np.eye(n_rank, dtype=np.complex128)
    tr_X = np.zeros((M, 3), dtype=float)
    tr_X2 = np.zeros((M, 3), dtype=float)
    for i in range(M):
        Ui = random_unitary(n_rank, rng)
        for a in range(3):
            Xa = pts[i, a] * In + r_sph * (Ui @ L3[a] @ Ui.conj().T)
            tr_X[i, a] = float(np.real(np.trace(Xa))) / n_rank
            tr_X2[i, a] = float(np.real(np.trace(Xa @ Xa))) / n_rank

    M_raw_sq = np.zeros((M, M), dtype=float)
    for i in range(M):
        for j in range(M):
            M_raw_sq[i, j] = max(0.0, float(np.sum(tr_X2[i] + tr_X2[j] - 2.0 * tr_X[i] * tr_X[j])))
    diag = np.diag(M_raw_sq)
    D_alg_sq = np.maximum(0.0, M_raw_sq - 0.5 * (diag[:, None] + diag[None, :]))
    np.fill_diagonal(D_alg_sq, 0.0)
    D_alg = np.sqrt(D_alg_sq)
    D_euc = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    dist_err = float(np.max(np.abs(D_alg - D_euc)))
    assert dist_err < 1e-13

    tets_alg = algebraic_delaunay_3d(D_alg, k_nn=k_nn)
    set_alg = {tuple(sorted(t)) for t in tets_alg}
    set_ref = {tuple(sorted(int(v) for v in t)) for t in tri_ref.simplices}
    exact_match = (set_alg == set_ref)

    # Purely coordinate-free S^2 interior link check + P1 FEM spectral dimension!
    face_tets = {}
    for tidx, t in enumerate(tets_alg):
        for f in combinations(t, 3):
            face_tets.setdefault(tuple(sorted(f)), []).append(tidx)
    bdy_verts = set()
    for fk, tl in face_tets.items():
        if len(tl) == 1:
            bdy_verts.update(fk)
    n_int_v = M - len(bdy_verts)
    int_s2 = 0
    for v in range(M):
        if v in bdy_verts:
            continue
        lk_faces = [tuple(sorted(x for x in t if x != v)) for t in tets_alg if v in t]
        lk_v, lk_e, ef = set(), set(), {}
        for f in lk_faces:
            lk_v.update(f)
            for a, b in combinations(f, 2):
                lk_e.add((a, b))
                ef[(a, b)] = ef.get((a, b), 0) + 1
        chi = len(lk_v) - len(lk_e) + len(lk_faces)
        if chi == 2 and all(c == 2 for c in ef.values()) and len(lk_v) >= 4:
            vmap = {u: idx for idx, u in enumerate(sorted(lk_v))}
            A_lk = np.zeros((len(lk_v), len(lk_v)))
            for a, b in lk_e:
                A_lk[vmap[a], vmap[b]] = A_lk[vmap[b], vmap[a]] = 1.0
            if connected_components(sparse.csr_matrix(A_lk), directed=False)[0] == 1:
                int_s2 += 1

    # Coordinate-free P1 FEM Laplacian L_FEM = M^{-1/2} S M^{-1/2} purely from D_alg!
    S = np.zeros((M, M), dtype=float)
    mass = np.zeros(M, dtype=float)
    C_in = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    for tet in tets_alg:
        d_sub = D_alg[np.ix_(tet, tet)]
        G = np.zeros((3, 3), dtype=float)
        for p in range(3):
            for q in range(3):
                G[p, q] = 0.5 * (d_sub[0, p + 1] ** 2 + d_sub[0, q + 1] ** 2 - d_sub[p + 1, q + 1] ** 2)
        CM = np.ones((5, 5), dtype=float)
        CM[0, 0] = 0.0
        CM[1:, 1:] = d_sub ** 2
        vol = math.sqrt(max(float(np.linalg.det(CM)) / 288.0, 0.0))
        S_loc = vol * (C_in @ np.linalg.inv(G) @ C_in.T)
        for a_i in range(4):
            mass[tet[a_i]] += 0.25 * vol
            for b_i in range(4):
                S[tet[a_i], tet[b_i]] += S_loc[a_i, b_i]
    inv_sm = 1.0 / np.sqrt(np.maximum(mass, 1e-18))
    L_fem = (inv_sm[:, None] * S) * inv_sm[None, :]
    L_fem = 0.5 * (L_fem + L_fem.T)
    ev_fem = np.linalg.eigvalsh(L_fem)
    pos = ev_fem[ev_fem > 1e-8]
    lam_scale = float(np.median(pos))
    ts = np.geomspace(0.05 / lam_scale, 30.0 / lam_scale, 60)
    ds_hk_peak = max(
        2.0 * t * float(np.sum(ev_fem * np.exp(-t * ev_fem))) / float(np.sum(np.exp(-t * ev_fem)))
        for t in ts
    )

    regge_alg = compute_intrinsic_regge_3d(pts, tets_alg, edge_lengths_fn=lambda a, b: float(D_alg[a, b]))
    assert exact_match and int_s2 == n_int_v and regge_alg["max_abs_int_R3"] < 1e-13

    return {
        "M": M,
        "max_d_alg_err": dist_err,
        "n_tets_extracted": len(tets_alg),
        "exact_match_euclidean_delaunay": exact_match,
        "n_int_verts": n_int_v,
        "int_s2_links": int_s2,
        "all_int_links_S2": bool(int_s2 == n_int_v),
        "euler_chi": regge_alg["euler_chi"],
        "void_volume_frac": regge_alg["void_volume_frac"],
        "sliver_frac": regge_alg["sliver_frac"],
        "max_abs_int_R3": regge_alg["max_abs_int_R3"],
        "fem_ds_hk_peak": ds_hk_peak,
    }


def run_mcmc_flux_ensemble(M, pair_val_fn, k_trap, d_tach, beta, n_burn=2500, n_meas=2000, n_snaps=8, seed=2026):
    """
    EXACT finite-temperature Euclidean matrix ensemble P({x_i}) ~ exp(-beta V_flux({x_i}))
    via Metropolis-Hastings MCMC starting from a disordered random 3D cloud!
    Uses fast O(M) single-particle energy delta updates and enforces d_ij > d_tach + 0.04.
    """
    rng = np.random.default_rng(seed)
    d_hard = d_tach + 0.04
    # Start from a well-spaced random cloud (disordered!)
    pts = rng.normal(scale=4.0, size=(M, 3))
    # Quickly push apart any initial overlaps below d_hard
    for _ in range(50):
        dm = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        np.fill_diagonal(dm, np.inf)
        if float(np.min(dm)) > d_hard + 0.5:
            break
        pts *= 1.2

    step = 0.6
    acc_win = 0
    tot_win = 0
    n_total = n_burn + n_meas
    snap_interval = max(1, n_meas // n_snaps)
    snaps = []
    energies = []

    def total_E(p):
        idx_i, idx_j = np.triu_indices(M, 1)
        d = np.linalg.norm(p[idx_i] - p[idx_j], axis=1)
        return float(np.sum(pair_val_fn(d))) + 0.5 * k_trap * float(np.sum(p * p))

    E_curr = total_E(pts)
    for sw in range(n_total):
        for i in range(M):
            old_pos = pts[i].copy()
            new_pos = old_pos + rng.normal(scale=step, size=3)
            # Compute distances to all other particles
            diff_old = old_pos[None, :] - pts
            diff_new = new_pos[None, :] - pts
            d_old = np.sqrt(np.sum(diff_old * diff_old, axis=1))
            d_new = np.sqrt(np.sum(diff_new * diff_new, axis=1))
            # Mask self
            mask = np.ones(M, dtype=bool)
            mask[i] = False
            d_new_m = d_new[mask]
            if float(np.min(d_new_m)) <= d_hard:
                tot_win += 1
                continue
            d_old_m = d_old[mask]
            dE = (
                float(np.sum(pair_val_fn(d_new_m) - pair_val_fn(d_old_m)))
                + 0.5 * k_trap * (float(np.dot(new_pos, new_pos)) - float(np.dot(old_pos, old_pos)))
            )
            tot_win += 1
            if dE <= 0.0 or rng.random() < math.exp(-min(700.0, beta * dE)):
                pts[i] = new_pos
                E_curr += dE
                acc_win += 1

        # Adapt proposal step size ONLY during first 75% of burn-in (strict detailed balance during measurement!)
        if sw < int(0.75 * n_burn) and (sw + 1) % 100 == 0:
            rate = acc_win / max(tot_win, 1)
            if rate > 0.48:
                step *= 1.15
            elif rate < 0.32:
                step *= 0.85
            acc_win = 0
            tot_win = 0
        elif sw == n_burn - 1:
            acc_win = 0
            tot_win = 0

        if sw >= n_burn and ((sw - n_burn + 1) % snap_interval == 0):
            snaps.append(pts.copy())
            energies.append(E_curr)

    acc_rate_meas = acc_win / max(tot_win, 1)
    # Analyze all snapshots and aggregate ensemble means
    stats_list = [analyze_3d_cloud_uniformity(s, d_tach)[0] for s in snaps]
    return {
        "beta": beta,
        "n_snaps": len(snaps),
        "accept_rate_meas": acc_rate_meas,
        "E_mean": float(np.mean(energies)),
        "E_std": float(np.std(energies)),
        "min_d_over_dtach_mean": float(np.mean([st["min_pair_over_dtach"] for st in stats_list])),
        "nn_cv_mean": float(np.mean([st["nn_cv"] for st in stats_list])),
        "r_mean_over_rmax_mean": float(np.mean([st["r_mean_over_rmax"] for st in stats_list])),
        "rho_in_over_out_mean": float(np.mean([st["rho_in_over_rho_out"] for st in stats_list])),
        "ks_uniform_ball_mean": float(np.mean([st["ks_dist_to_uniform_3d_ball"] for st in stats_list])),
        "int_vert_frac_mean": float(np.mean([st["regge"]["int_vert_frac"] for st in stats_list])),
        "sliver_frac_mean": float(np.mean([st["regge"]["sliver_frac"] for st in stats_list])),
        "void_frac_max": float(np.max([st["regge"]["void_volume_frac"] for st in stats_list])),
        "max_abs_R3_max": float(np.max([st["regge"]["max_abs_int_R3"] for st in stats_list])),
        "final_pts": snaps[-1],
    }


def run_part2():
    """
    Solve the 3D multi-sphere 1D-rod / hollow-shell obstruction across M = 4, 32, 64:
      (2A) Pairwise V_SUSY(d) + V_QM-2body(d) (~ -A/d + B/d^2) at m = 0
      (2B-i) Hollow-shell controls: -c_m ln det M_FP + harmonic trap AND one-loop boson + log control
      (2B-ii) Self-bound extensive H-stable 3D crystals (Yukawa-screened V_SUSY + B/d^4, and -A/d^4 + B/d^8)
      (2C) Auxiliary U(1)-flux matrix ensemble: V_SUSY(m=0.345) + Q^2/d + (m^2 n / 2) r^2
           (T=0 exact Thomson/Berenstein ball, finite-T MCMC crystallization, AND trace-based extraction).
    """
    n_rank = 3
    sp_m0 = build_exact_matrix_splines(n_rank=n_rank, alpha=1.0, m=0.0, g2=0.50)
    sp_ds = build_exact_matrix_splines(n_rank=n_rank, alpha=1.0, m=0.345, g2=0.50)

    # --- Define ALL pairwise models ---
    # 2A: Pairwise exact V_SUSY(d; m=0) + V_QM-2body(d) (~ -2.25/d + 15/d^2)
    def pair_2A(d):
        c = sp_m0["eval_components"](d)
        return c["susy"][0] + c["qm"][0], c["susy"][1] + c["qm"][1]

    # 2B-i-a: Pure Berenstein log repulsion -c_m ln det M_FP(d; m=0.345) + harmonic trap
    cm_trap = 0.85
    k_trap_ds = (0.345 ** 2) * n_rank  # exact m^2 n = 0.357075
    def pair_2Bi_log_trap(d):
        c = sp_ds["eval_components"](d)
        return -cm_trap * c["logdet"][0], -cm_trap * c["logdet"][1]

    # 2B-i-b: One-loop boson + log repulsion control: E_B(d; m=0) - 6.0 ln det M_FP(d; m=0)
    cm_bos_log = 6.0
    def pair_2Bi_boson_log(d):
        c = sp_m0["eval_components"](d)
        return c["eb"][0] - cm_bos_log * c["logdet"][0], c["eb"][1] - cm_bos_log * c["logdet"][1]

    # 2B-ii-a: Self-bound extensive H-stable Double-Yukawa exact V_SUSY(d; m=0)
    #   V(d) = V_SUSY(d; m=0) * exp(-mu_att * d) + (A_rep / d) * exp(-mu_rep * d)
    # Physical: massive mediator (mu_att=0.45) screens -C_1/d attraction; heavier repulsive
    # core (mu_rep=1.05, A_rep=45.0 > C_1=2.25) satisfies Ruelle H-stability (V_hat(k)>0 for large k),
    # with clean bound minimum at d_* = 6.06 = 2.56 d_tach!
    mu_att = 0.45
    mu_rep = 1.05
    A_rep_yuk = 45.0
    def pair_2Bii_double_yukawa(d):
        c = sp_m0["eval_components"](d)
        vs, dvs = c["susy"]
        ea = np.exp(-mu_att * d)
        er = np.exp(-mu_rep * d)
        val = vs * ea + A_rep_yuk * er / d
        der = (dvs - mu_att * vs) * ea - A_rep_yuk * er * (mu_rep / d + 1.0 / (d * d))
        return val, der

    # 2B-ii-b: Self-bound extensive Ruelle-stable power law -A4 / d^4 + B8 / d^8 (d_0 = 5.0)
    d0_pq = 5.0
    A4_pq = 2.0 * (d0_pq ** 4)
    B8_pq = 1.0 * (d0_pq ** 8)
    def pair_2Bii_p4_p8(d):
        val = -A4_pq / (d ** 4) + B8_pq / (d ** 8)
        der = 4.0 * A4_pq / (d ** 5) - 8.0 * B8_pq / (d ** 9)
        return val, der

    # 2C: Auxiliary Charged / U(1)-Flux Matrix Ensemble:
    #   V_flux = sum_{i<j} [ V_SUSY(d_ij; m=0.345) + Q^2 / d_ij ] + (1/2) m^2 n sum_i |x_i|^2
    # Exact C_1(m=0.345, n=3) = 9*(1 - 4*0.345^2)/4 = 1.178775.
    # Choose Q_eff^2 = Q^2 - C_1 = 4.0 => Q^2 = 5.178775 (super-extremal U(1) flux Q > sqrt(C_1)!).
    Q_eff_sq = 4.0
    Q_sq = sp_ds["C1_exact"] + Q_eff_sq
    def pair_2C_flux(d):
        c = sp_ds["eval_components"](d)
        val = c["susy"][0] + Q_sq / d
        der = c["susy"][1] - Q_sq / (d * d)
        return val, der

    models = [
        ("2A_pairwise_SUSY_QM_m0", pair_2A, 0.0, sp_m0["d_tach"], 7.0, None, False),
        ("2Bi_log_repulsion_harmonic_trap", pair_2Bi_log_trap, k_trap_ds, sp_ds["d_tach"], 4.0, None, False),
        ("2Bi_one_loop_boson_log", pair_2Bi_boson_log, 0.0, sp_m0["d_tach"], 4.0, None, False),
        ("2Bii_selfbound_double_Yukawa_SUSY", pair_2Bii_double_yukawa, 0.0, sp_m0["d_tach"], 4.2, None, True),
        ("2Bii_selfbound_Ruelle_p4_p8", pair_2Bii_p4_p8, 0.0, sp_m0["d_tach"], 3.5, None, True),
        ("2C_U1flux_SUSY_trap", pair_2C_flux, k_trap_ds, sp_ds["d_tach"], 5.0, (Q_eff_sq, k_trap_ds), False),
    ]

    # --- 2.0 Exact 4th-Order Richardson FD Gradient Check (< 1e-10) for EVERY model! ---
    rng_g = np.random.default_rng(314)
    base_tet = np.array([[2.5, 2.5, 2.5], [2.5, -2.5, -2.5], [-2.5, 2.5, -2.5], [-2.5, -2.5, 2.5]], dtype=float)
    x_chk = (base_tet + rng_g.normal(scale=0.6, size=(4, 3))).ravel()
    grad_fd_errs = {}
    for name, pfn, k_tr, _, _, _, _ in models:
        obj = make_model_objective(pfn, k_trap=k_tr)
        abs_err, rel_err = verify_grad_fd(obj, x_chk)
        assert rel_err < 1e-10 and abs_err < 1e-9, f"Gradient FD check failed for {name}: abs={abs_err}, rel={rel_err}"
        grad_fd_errs[name] = {"abs_err": abs_err, "rel_err": rel_err}

    # --- 2.1 4-Sphere Rigid Regular Tetrahedron Check across ALL models! ---
    tet4_results = {}
    for name, pfn, k_tr, d_tach, init_sc, _, _ in models:
        obj = make_model_objective(pfn, k_trap=k_tr)
        rng4 = np.random.default_rng(11)
        x0 = rng4.normal(scale=init_sc, size=(4, 3)).ravel()
        res = minimize(obj, x0, method="BFGS", jac=True, options={"gtol": 1e-11, "maxiter": 2500})
        pts = res.x.reshape(4, 3)
        if k_tr == 0.0:
            pts -= pts.mean(axis=0)
        dists = sorted(float(np.linalg.norm(pts[i] - pts[j])) for i in range(4) for j in range(i + 1, 4))
        H12 = numerical_hessian_from_grad(obj, pts.ravel(), eps=1e-5)
        evals = np.linalg.eigvalsh(H12)
        expected_zero = 6 if k_tr == 0.0 else 3  # trap fixes 3 COM translations -> 3 rotational zeros + 9 positive!
        n_zero = int(np.sum(np.abs(evals) < 1e-5))
        n_pos = int(np.sum(evals > 1e-6))
        is_rigid_tet = bool((max(dists) - min(dists)) < 1e-5 and n_zero == expected_zero and n_pos == (12 - expected_zero))
        tet4_results[name] = {
            "converged": bool(res.success),
            "edge_mean": float(np.mean(dists)),
            "edge_spread": max(dists) - min(dists),
            "min_edge_over_dtach": min(dists) / d_tach,
            "n_zero_modes": n_zero,
            "expected_zero_modes": expected_zero,
            "n_positive_modes": n_pos,
            "min_positive_eig": float(evals[expected_zero]),
            "is_rigid_regular_tetrahedron": is_rigid_tet,
        }

    # --- 2.2 M = 32, 64, and 128 3D Bulk Packing & Uniformity Comparison ---
    packing_results = {}
    converged_2C_clouds = {}
    for name, pfn, k_tr, d_tach, init_sc, th_params, compact_init in models:
        obj = make_model_objective(pfn, k_trap=k_tr)
        packing_results[name] = {}
        for M in [32, 64, 128]:
            # Multi-start (3 seeds for M<=64, 2 seeds for M=128) to ensure clean low-energy minimum
            seeds = [42, 43, 44] if M <= 64 else [42, 43]
            best_res = None
            for seed in seeds:
                rng_m = np.random.default_rng(seed + 100 * M)
                if compact_init:
                    # Uniform ball init of target density so short-range attraction doesn't strand outliers
                    u = rng_m.normal(size=(M, 3))
                    u /= np.linalg.norm(u, axis=1, keepdims=True)
                    rad = (init_sc * 1.65 * ((M / 32.0) ** (1.0 / 3.0))) * (rng_m.random(M) ** (1.0 / 3.0))
                    x0 = (u * rad[:, None]).ravel()
                else:
                    sc_m = init_sc * ((M / 32.0) ** (1.0 / 3.0))
                    x0 = rng_m.normal(scale=sc_m, size=(M, 3)).ravel()
                r_opt = minimize(obj, x0, method="L-BFGS-B", jac=True, options={"ftol": 1e-13, "gtol": 1e-7, "maxiter": 5000})
                if best_res is None or r_opt.fun < best_res.fun:
                    best_res = r_opt
            pts = best_res.x.reshape(M, 3)
            R_th = ((M * th_params[0]) / th_params[1]) ** (1.0 / 3.0) if th_params is not None else None
            stats, tri = analyze_3d_cloud_uniformity(pts, d_tach, R_th=R_th)
            stats["energy"] = float(best_res.fun)
            packing_results[name][f"M={M}"] = stats
            if name == "2C_U1flux_SUSY_trap" and M in (32, 64):
                converged_2C_clouds[M] = (pts - pts.mean(axis=0), tri)

        s32 = packing_results[name]["M=32"]
        s64 = packing_results[name]["M=64"]
        s128 = packing_results[name]["M=128"]
        packing_results[name]["scaling_32_64_128"] = {
            "d_min_ratio_64_over_32": s64["min_pair_dist"] / s32["min_pair_dist"],
            "d_min_ratio_128_over_32": s128["min_pair_dist"] / s32["min_pair_dist"],
            "R_eff_ratio_64_over_32": s64["R_eff_uniform_ball"] / s32["R_eff_uniform_ball"],
            "R_eff_ratio_128_over_32": s128["R_eff_uniform_ball"] / s32["R_eff_uniform_ball"],
            "extensive_target_R_64_32": 2.0 ** (1.0 / 3.0),
            "extensive_target_R_128_32": 4.0 ** (1.0 / 3.0),
            "int_vert_frac_32": s32["regge"]["int_vert_frac"],
            "int_vert_frac_64": s64["regge"]["int_vert_frac"],
            "int_vert_frac_128": s128["regge"]["int_vert_frac"],
            "rho_core_over_avg_128": s128["rho_core_over_avg"],
        }

    # --- 2.3 Exact Finite-Temperature Euclidean Matrix Ensemble (MCMC) for 2C ---
    # Dimensionless 3D OCP Wigner plasma parameter Gamma = beta * Q_eff^2 / a_WS
    a_WS = (Q_eff_sq / k_trap_ds) ** (1.0 / 3.0)
    eval_susy_fast = sp_ds["eval_susy_val_only"]
    pair_2C_val_only = lambda d: eval_susy_fast(d) + Q_sq / d
    mcmc_results = {}
    for M in [32, 64]:
        rows_m = []
        n_b = 2000 if M == 32 else 1500
        n_m = 1600 if M == 32 else 1200
        for Gamma in [5.0, 50.0, 200.0, 1000.0]:
            beta = Gamma * a_WS / Q_eff_sq
            res_mc = run_mcmc_flux_ensemble(
                M=M,
                pair_val_fn=pair_2C_val_only,
                k_trap=k_trap_ds,
                d_tach=sp_ds["d_tach"],
                beta=beta,
                n_burn=n_b,
                n_meas=n_m,
                n_snaps=8,
                seed=800 + M + int(Gamma),
            )
            res_mc.pop("final_pts")
            res_mc["Gamma_OCP"] = Gamma
            rows_m.append(res_mc)
        mcmc_results[f"M={M}"] = rows_m

    # --- 2.4 Exact ZERO-COORDINATE Algebraic Extraction (algebraic-trace) on Converged 2C Clouds ---
    zero_coord_audit = {}
    for M, k_nn_use in [(32, None), (64, 24)]:
        pts_m, tri_m = converged_2C_clouds[M]
        zero_coord_audit[f"M={M}"] = zero_coordinate_matrix_extraction_audit(
            pts=pts_m,
            n_rank=n_rank,
            r_sph=sp_ds["r"],
            tri_ref=tri_m,
            k_nn=k_nn_use,
            seed=700 + M,
        )

    return {
        "splines": {
            "m0_d_tach": sp_m0["d_tach"],
            "m0_max_spline_err": sp_m0["max_spline_err"],
            "m0_C1_exact": sp_m0["C1_exact"],
            "ds_m0p345_d_tach": sp_ds["d_tach"],
            "ds_m0p345_max_spline_err": sp_ds["max_spline_err"],
            "ds_m0p345_C1_exact": sp_ds["C1_exact"],
            "ds_m0p345_k_trap": k_trap_ds,
            "ds_m0p345_Q_sq": Q_sq,
            "ds_m0p345_Q_eff_sq": Q_eff_sq,
            "ds_m0p345_a_WS": a_WS,
        },
        "grad_fd_errs": grad_fd_errs,
        "tet4_stability": tet4_results,
        "packing_M32_M64_M128": packing_results,
        "finite_T_MCMC_2C": mcmc_results,
        "zero_coord_algebraic_extraction_2C": zero_coord_audit,
    }


def main():
    t0 = time.time()
    print("=" * 108)
    print("VERIFICATION 2: DYNAMICAL 4-SPHERE PYRAMID BINDING, FACE-TO-FACE GLUING, AND UNIFORM 3D MATRIX FOAM")
    print("=" * 108)

    # PART 1A
    print("\n[PART 1A] Exact Unconstrained 4-Sphere Dynamical Binding (H_4 = V_j^(x)4, ZERO Hard-Coded Closure)")
    print("-" * 108)
    t1a0 = time.time()
    p1a = run_part1a()
    print(f"  {'j':>4} | {'dim':>4} | {'crit(123)':>9} | {'crit(S4)':>9} | {'deg':>3} | {'S4 irrep':>25} | {'||Jtot||':>8} | {'max|cos-1/3|':>12} | {'V/V_cl':>7} | {'dE_shape':>9} | {'dE_close':>9}")
    print("  " + "-" * 104)
    for r in p1a["unconstrained_exact_diag"]:
        ds_s = f"{r['shape_gap_DeltaE']:9.4f}" if r["shape_gap_DeltaE"] is not None else "   (none)"
        print(f"  {r['j']:4.1f} | {r['full_dim']:4d} | {r['crit_gG2_over_lamV_123']:9.4f} | {r['crit_gG2_over_lamV_S4']:9.4f} | "
              f"{r['gs_degeneracy']:3d} | {r['S4_doublet_irrep']:>25} | {r['state_R']['closure_norm']:8.1e} | "
              f"{r['state_R']['max_cos_err_from_1_3']:12.1e} | {r['state_R']['V_over_Vcl']:7.4f} | {ds_s} | {r['closure_gap_S4']:9.3f}")
    print("\n  Parity-even S4-invariant tunneling H_dot2 = sum (J_a.J_b)^2 & Perturbation Stiffness (eps = 5% of gap):")
    for r, rp in zip(p1a["unconstrained_exact_diag"], p1a["perturbation_stiffness"]):
        print(f"    j={r['j']:3.1f}: H_dot2 split={r['parity_even_Hdot2_splitting_per_unit']:.4f} "
              f"(|+> max|cos-1/3|={r['state_plus']['max_cos_err_from_1_3']:.1e}) | "
              f"rand leak={100*rp['doublet_leakage_random_full']:.3f}%, chiral unique fid={100*rp['chiral_unique_fidelity_under_rand']:.3f}%, "
              f"cos_err={rp['chiral_unique_max_cos_err']:.4f}, V_drift={100*rp['chiral_unique_V_rel_drift']:.3f}%")
    print("\n  Exact Large-j Scaling in J_tot = 0 (up to j = 16):")
    for r in p1a["large_j_scaling_J0"]:
        rd = f"{r['j_times_rel_Delta_Q2']:6.3f}" if r["j_times_rel_Delta_Q2"] is not None else "    --"
        print(f"    j={r['j']:4.1f} (2j%3={r['two_j_mod_3']}): V/V_cl(cas)={r['V_over_Vcl_casimir']:.5f}, V/V_cl(lin)={r['V_over_Vcl_linear_j']:.5f} | "
              f"sqrt(j)*sig_cos={r['sqrt_j_times_sigma_cos']:.4f} | |<L|cos|R>|={r['abs_cross_L_cos12_R']:.2e} | "
              f"j*rel_dQ2={rd} | |<LS_reg|R>|^2={r['LS_regular_overlap_max_chiral']:.4f}")
    print(f"  [Part 1A done in {time.time() - t1a0:.2f}s]")

    # PART 1B
    print("\n[PART 1B] Exact Dynamical Face-to-Face Gluing of TWO Pyramids")
    print("-" * 108)
    t1b0 = time.time()
    p1b = run_part1b()
    for lbl, dat in p1b["naive_8sphere_frustration"].items():
        print(f"\n  (1B-i) Naive 8-sphere bond H_A+H_B+g_glue(J4A+J4B)^2 [{lbl}, dim={dat['full_dim_8spheres']}, ||[Jtot^2,J4z]||={dat['frustration_commutator_norm']:.2f}]:")
        print(f"    {'g_glue/gG2':>10} | {'deg':>3} | {'S_EE(A:B)':>9} | {'ln(2j+1)':>8} | {'<JtotA^2>':>9} | {'P(closedA)':>10} | {'-J4A.J4B/j(j+1)':>15} | {'V_A/V_max':>9}")
        for sw in dat["sweep"]:
            print(f"    {sw['g_glue_over_gG2']:10.2f} | {sw['gs_deg']:3d} | {sw['S_EE_AB_mean']:9.4f} | {sw['ln_2j_plus_1']:8.4f} | "
                  f"{sw['Jtot_A_sq']:9.4f} | {100*sw['P_pyramidA_closed']:9.2f}% | {100*sw['singlet_alignment_frac']:14.2f}% | {sw['V_A_over_Vmax']:9.4f}")

    print("\n  (1B-ii) Gauge-Invariant Shared-Face Gluing on V_j^(x)3_A (x) V_j^(x)3_B (ZERO Frustration!):")
    for r in p1b["shared_face_holonomy_gluing"]:
        print(f"    j={r['j']:3.1f} (dim={r['dim_6spheres']:4d}): deg={r['gs_deg_chiral']}, gap={r['gap_above_ground_manifold']:.3f}, "
              f"<JtotAB^2>={r['J_tot_AB_sq']:.1e}, Q_A^2/Qmax^2={r['Q_A_sq_over_Qmax_sq']:.6f}, "
              f"S_EE={r['S_EE_AB']:.6f} vs ln(2j+1)={r['ln_2j_plus_1']:.6f} (err={r['S_EE_err']:.1e}) | unlocked_best_J4={r['unlocked_best_J4']:.1f}")

    print("\n  (1B-iii) Kostant-Steinberg Shell R_rho(SU(N_c)) Singlet Gluing (ZERO Frustration + Area-Law Entropy!):")
    for r in p1b["kostant_shelf_gluing"]:
        print(f"    N_c={r['Nc']} (j={r['j_face']:3.1f}, dim_R={r['dim_R_rho']:2d}, dim_RxR={r['dim_R_x_R']:4d}): "
              f"singlets={r['n_singlets']}, gap/g_shelf={r['shelf_gap_per_g_shelf']:.4f}, "
              f"S_shelf={r['S_shelf_EE']:.6f} vs exact={r['S_shelf_exact']:.6f} (err={r['S_shelf_err']:.1e}) | "
              f"combined S_tot={r['combined_with_shared_face_S_total']:.4f}")
    f1024 = p1b["full_1024dim_graded_8sphere_check"]
    print(f"    Full 1024-dim [V_1/2^4 x R_rho]^2 check: comm_err={f1024['comm_Hgeom_Tshelf_err']:.1e}, "
          f"<JtotA^2>={f1024['Jtot_A_sq']:.1e}, Q_A^2={f1024['Q_A_sq']:.5f}, S_EE={f1024['S_EE_AB']:.6f} (ln 2={f1024['ln_2']:.6f})")
    print(f"  [Part 1B done in {time.time() - t1b0:.2f}s]")

    # PART 2
    print("\n[PART 2] Solving the 3D Multi-Sphere 1D-Rod / Hollow-Shell Obstruction (M = 4, 32, 64)")
    print("-" * 108)
    t20 = time.time()
    p2 = run_part2()
    sp_info = p2["splines"]
    print(f"  Exact matrix splines: m=0 (d_tach={sp_info['m0_d_tach']:.4f}, err={sp_info['m0_max_spline_err']:.1e}) | "
          f"m=0.345 massive dS benchmark (d_tach={sp_info['ds_m0p345_d_tach']:.4f}, err={sp_info['ds_m0p345_max_spline_err']:.1e}, "
          f"C1={sp_info['ds_m0p345_C1_exact']:.4f}, Q^2={sp_info['ds_m0p345_Q_sq']:.4f}, k_trap={sp_info['ds_m0p345_k_trap']:.5f})")
    print("  All 4th-order FD gradient rel_errs (< 1e-10): " + ", ".join(f"{k}={v['rel_err']:.1e} (abs={v['abs_err']:.1e})" for k, v in p2["grad_fd_errs"].items()))

    print("\n  [2.1] 4-Sphere Rigid Regular Tetrahedron Check:")
    for k, r in p2["tet4_stability"].items():
        print(f"    {k:34s}: rigid_tet={str(r['is_rigid_regular_tetrahedron']):5s} | edge={r['edge_mean']:6.3f} "
              f"(spread={r['edge_spread']:.1e}, d/dtach={r['min_edge_over_dtach']:.2f}) | zeros={r['n_zero_modes']}/{r['expected_zero_modes']}, pos={r['n_positive_modes']}, min_pos={r['min_positive_eig']:.3e}")

    print("\n  [2.2] M = 32, 64 & 128 3D Bulk Uniformity, Extensivity, Sliver, Void & Regge Audit:")
    print(f"    {'Model':34s} | {'M':>3} | {'dmin/dt':>7} | {'s3/s1':>5} | {'<r>/Rm':>6} | {'rho_c/a':>7} | {'int_v%':>6} | {'sliv%':>5} | {'void':>7} | {'max|R3|':>7}")
    print("    " + "-" * 106)
    for name, dat in p2["packing_M32_M64_M128"].items():
        for M in [32, 64, 128]:
            s = dat[f"M={M}"]
            rg = s["regge"]
            print(f"    {name:34s} | {M:3d} | {s['min_pair_over_dtach']:7.2f} | {s['pca_s3_over_s1']:5.3f} | "
                  f"{s['r_mean_over_rmax']:6.3f} | {s['rho_core_over_avg']:7.3f} | "
                  f"{100*rg['int_vert_frac']:5.1f}% | {100*rg['sliver_frac']:5.2f} | {rg['void_volume_frac']:7.1e} | {rg['max_abs_int_R3']:7.1e}")
        sc = dat["scaling_32_64_128"]
        print(f"      -> M=32->128 scaling: d_min(128)/d_min(32)={sc['d_min_ratio_128_over_32']:.4f} (ext=1.000), "
              f"R_eff(128)/R_eff(32)={sc['R_eff_ratio_128_over_32']:.4f} (ext=1.5874)")

    print("\n  [2.3] Exact Finite-Temperature Euclidean Matrix Ensemble MCMC for 2C (Auxiliary U(1)-Flux + m=0.345 Trap):")
    for mlbl, rows in p2["finite_T_MCMC_2C"].items():
        print(f"    --- {mlbl} ---")
        for r in rows:
            print(f"      Gamma={r['Gamma_OCP']:6.1f} (beta={r['beta']:6.2f}, acc={100*r['accept_rate_meas']:4.1f}%): "
                  f"dmin/dt={r['min_d_over_dtach_mean']:5.2f}, nn_CV={100*r['nn_cv_mean']:5.2f}%, "
                  f"<r>/Rm={r['r_mean_over_rmax_mean']:.3f}, rho_i/o={r['rho_in_over_out_mean']:.3f}, "
                  f"KS={r['ks_uniform_ball_mean']:.3f}, int_v={100*r['int_vert_frac_mean']:4.1f}%, "
                  f"sliv={100*r['sliver_frac_mean']:5.2f}%, void_max={r['void_frac_max']:.1e}, max|R3|={r['max_abs_R3_max']:.1e}")

    print("\n  [2.4] Exact ZERO-COORDINATE Algebraic Extraction (algebraic-trace Self-Energy-Subtracted Commutator Distances) on 2C:")
    for mlbl, r in p2["zero_coord_algebraic_extraction_2C"].items():
        print(f"    {mlbl}: d_alg_err={r['max_d_alg_err']:.1e} | tets={r['n_tets_extracted']} (exact_match={r['exact_match_euclidean_delaunay']}) | "
              f"int_S2={r['int_s2_links']}/{r['n_int_verts']} | chi={r['euler_chi']}, void={r['void_volume_frac']:.1e}, "
              f"sliv={100*r['sliver_frac']:.2f}%, max|R3|={r['max_abs_int_R3']:.1e} | P1 FEM d_s(HK_peak)={r['fem_ds_hk_peak']:.3f}")
    print(f"  [Part 2 done in {time.time() - t20:.2f}s]")

    out = {
        "part1a_4sphere_dynamical_binding": p1a,
        "part1b_two_pyramid_gluing": p1b,
        "part2_3d_bulk_matrix_foam": p2,
        "runtime_sec": time.time() - t0,
    }
    out_path = os.path.join(OUT_DIR, "sphere_binding_and_3d_crystal_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}  (total runtime {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
