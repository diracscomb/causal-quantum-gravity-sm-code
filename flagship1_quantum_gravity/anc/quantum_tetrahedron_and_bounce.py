#!/usr/bin/env python3
"""
quantum_tetrahedron_and_bounce.py
================================================================================
Adversarial, first-principles investigation of the SU(2) four-face quantum
2-sphere -> rigid quantum tetrahedron -> 4D Ooguri/BC/EPRL spin-foam -> GFT
condensate path ("the SU(2) path") bridging fuzzy 2-sphere horizon physics (SU(2) fuzzy 2-spheres
+ Kostant-Steinberg R_rho(SU(N_c)) fermionic horizon shelf) into the simplicial
non-perturbative 4D simplicial quantum gravity.

Four quantitative investigations (ALL algebraic identities verified to <1e-13,
ZERO hand-waving, EVERY real obstruction explicitly quantified):

  PART 1: Four Quantum 2-Spheres Closing into a Rigid Classical Tetrahedron
          - Exact tridiagonal-CG intertwiner space H_tet(j1,j2,j3,j4) verified
            to <1e-14 against explicit full (2j+1)^4 tensor product (j=1,2 &
            asymmetric (1, 1.5, 1.5, 2)).
          - Livine-Speziale coherent quantum tetrahedron states for BOTH:
              * Regular equilateral tetrahedron (j = 1, 2, 4, 8, 16, 32),
              * Generic deformed/asymmetric tetrahedron obeying Minkowski's
                theorem (spins s*(4,5,6,7) for s = 0.5, 1, 2, 4).
          - Dihedral angle expectations <cos(theta_ab)>, quantum uncertainties
            sigma(cos theta_ab) ~ 1/sqrt(j), volume <V_hat> & sigma(V)/<V>,
            and signed orientation <Q_hat>.
          - Exact 4-face-area + 2-dihedral-angle <-> 6-edge-length bijection
            (zero floppy modes, non-zero Jacobian, <1e-13 Cayley-Menger round-trip).

  PART 2: Gluing Two Quantum Tetrahedra Across a Shared Quantum 2-Sphere Face
          & Critical Audit of Kostant Area-Law Entropy vs LQG Area Scaling
          - Explicit glued 2-tetrahedron Hilbert space (j_* = 1/2, 1, 3/2, 2):
            standard LQG single-link maximal entropy S = ln(2 j_* + 1) = ln N_c
            (strictly logarithmic in area).
          - Graded Quantum 2-Sphere Face V_{j_*} (x) R_rho(SU(N_c)):
            exact Clifford realization for N_c = 2, 3, 4 (dims 2, 16, 128),
            verifying [T_a, T_b] = i f_{abc} T_c, C_2 = N_c(N_c^2-1)/4,
            D_K^2 = C_2/3, [D_K, T_a] = 0, commutation with geometric Gauss
            closure, unique self-conjugate SU(N_c)-singlet gluing across the
            shared face, and exact entropy S_shell = (ln 2 / 2) N_c(N_c - 1).
          - ADVERSARIAL SCALING AUDIT: LQG A ~ j vs fuzzy-S^2 A ~ N_c^2.
            Explicit proof and numerical demonstration of the second-class
            Vandermonde obstruction for nonlinear quadratic closure
            C_quad = sum_f |J_f| J_f on unequal spins (min eig(C_quad^2) > 0),
            exact closure on equal-spin (equilateral) faces, and semiclassical
            weak closure scaling as O(1/sqrt(j)) on unequal faces.

  PART 3: Exact 4D Ooguri / BF 4-Simplex Amplitude ({15j}) vs Simplicity
          Constraints (Barrett-Crane & Euclidean EPRL)
          - Exact 4-simplex boundary K_5: exact 5-{6j} star-cycle formula for
            the SU(2) {15j} BF amplitude verified to <1e-14 against brute-force
            10-edge magnetic-index contraction of 5 intertwiners (j=0.5, 1, 1.5),
            plus S_5 symmetry and exact orthogonality sum_k |{15j}|^2 === {10j}_BC.
          - Exact unpeaked Barrett-Crane {10j}_BC(j) for j = 1..12 via trace
            formula: demonstrates Freidel-Louapre / Baez-Christensen-Egan
            degenerate dominance ({10j}_BC > 0, ~ c/j^2, non-oscillatory!).
          - Exact coherent Livine-Speziale SU(2) 4-simplex vertex amplitude
            A_v^{SU(2)}(j) for j = 1..16 via 5-matrix trace (cross-checked
            within 1-sigma against direct SU(2)^4 Haar Monte Carlo at j=0.5..2),
            matched to ZERO-PARAMETER exact analytic 12x12 complex Hessian
            saddle formula ~ j^{-6} cos(10 j arccos(1/4) - phi_H)!
          - Coherent Spin(4) = SU(2)_L x SU(2)_R simplicity-constrained
            amplitudes: BC (gamma=0) non-oscillatory +2 background vs Euclidean
            EPRL (gamma = 1/3, 1/2) isolating the exact Regge cosine
            cos(10 gamma j theta_4D) alongside the topological/BF saddle.

  PART 4: GFT 4-Tensor Condensate Cosmology vs the simplicial 600-Cell Regge Bounce
          - High-precision DOP853 (rtol=1e-13) integration of the isotropic
            single-spin GFT condensate ODE with relational massless scalar clock
            tau (using exact V_j from Part 1):
              * 4A (Free GFT, lambda=0): exact Big Bang resolution into quantum
                bounce at V_min = V_j |Q|/m_j (Planck critical density
                rho_c = 3 pi G / (2 V_j^2)) & <1e-12 continuum GR Friedmann
                recovery (V'/V)^2 -> 12 pi G at large volume.
              * 4B (5-valent simplicial interaction (2 lambda / 5) |phi|^5):
                repulsive (lambda > 0 -> cyclic bounce+turnaround) vs attractive
                (lambda < 0 -> bounce + late-time w = -1/2 acceleration).
              * 4C (Unified GFT bounce + positive Lambda = 0.75 via 6-valent
                |phi|^6 coupling): quantum bounce -> classical scalar GR era ->
                asymptotic de Sitter inflation H -> sqrt(Lambda/3) = 0.500000
                in proper time t(tau) -> infinity.
          - Side-by-side comparison against the simplicial exact discrete 4D
            Lorentzian 600-cell Regge de Sitter bounce (Lambda = 0.75).

Run cleanly under:
  python3 -W error quantum_tetrahedron_and_bounce.py
"""

import json
import math
import os
import time
from fractions import Fraction

import numpy as np
from scipy import linalg, sparse
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq, curve_fit

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# SHARED EXACT SU(2), CLEBSCH-GORDAN, RACAH 6j, AND GEOMETRY UTILITIES
# ==============================================================================

_FACT = [1]


def fact(n):
    while len(_FACT) <= n:
        _FACT.append(_FACT[-1] * len(_FACT))
    return _FACT[n]


def su2_generators(j):
    """Exact spin-j SU(2) generators (J_x, J_y, J_z) of dimension 2j+1 (m = j..-j)."""
    n = int(round(2.0 * j + 1.0))
    ms = np.arange(j, -j - 0.5, -1.0)
    Jz = np.diag(ms).astype(np.complex128)
    Jp = np.zeros((n, n), dtype=np.complex128)
    for idx in range(n - 1):
        m = ms[idx + 1]
        Jp[idx, idx + 1] = math.sqrt(max(0.0, j * (j + 1.0) - m * (m + 1.0)))
    Jx = 0.5 * (Jp + Jp.conj().T)
    Jy = -0.5j * (Jp - Jp.conj().T)
    return Jx, Jy, Jz


def wigner6j_exact(j1, j2, j3, j4, j5, j6):
    """Exact arbitrary-precision-integer Racah Wigner 6j symbol (zero cancellation)."""
    J1, J2, J3, J4, J5, J6 = [int(round(2.0 * x)) for x in (j1, j2, j3, j4, j5, j6)]
    tris = [(J1, J2, J3), (J1, J5, J6), (J4, J2, J6), (J4, J5, J3)]
    for a, b, c in tris:
        if (a + b + c) % 2 != 0 or a + b < c or a + c < b or b + c < a:
            return 0.0
    t_vals = [(a + b + c) // 2 for a, b, c in tris]
    s_vals = [
        (J1 + J2 + J4 + J5) // 2,
        (J2 + J3 + J5 + J6) // 2,
        (J3 + J1 + J6 + J4) // 2,
    ]
    tmin, tmax = max(t_vals), min(s_vals)
    if tmin > tmax:
        return 0.0
    tri_num, tri_den = 1, 1
    for a, b, c in tris:
        tri_num *= fact((a + b - c) // 2) * fact((a - b + c) // 2) * fact((-a + b + c) // 2)
        tri_den *= fact((a + b + c) // 2 + 1)
    dens, nums = [], []
    for t in range(tmin, tmax + 1):
        d = 1
        for tv in t_vals:
            d *= fact(t - tv)
        for sv in s_vals:
            d *= fact(sv - t)
        dens.append(d)
        nums.append((1 if t % 2 == 0 else -1) * fact(t + 1))
    L = 1
    for d in dens:
        L = math.lcm(L, d)
    tot = sum(n * (L // d) for n, d in zip(nums, dens))
    if tot == 0:
        return 0.0
    sgn = 1.0 if tot > 0 else -1.0
    return sgn * math.exp(0.5 * (math.log(tri_num) - math.log(tri_den)) + math.log(abs(tot)) - math.log(L))


def cg_table_exact(j1, j2):
    """
    Exact 15-digit Condon-Shortley Clebsch-Gordan table <j1 m1; j2 m2 | k M>
    computed via symmetric tridiagonal J12^2 eigensolve on each fixed-M subspace
    plus single-step J_- Condon-Shortley sign locking.
    Returns dict ki -> array of shape (2k+1, 2j1+1) indexed by [k - M, j1 - m1].
    """
    kmin, kmax = abs(j1 - j2), j1 + j2
    nk = int(round(kmax - kmin)) + 1
    n1 = int(round(2.0 * j1 + 1.0))
    cg = {
        ki: np.zeros((int(round(2.0 * (kmin + ki) + 1.0)), n1), dtype=np.float64)
        for ki in range(nk)
    }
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
        assert dim_M == nk - ki_start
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


def spinor_from_n(n):
    """Unit spin-1/2 coherent state |n> satisfying (n . sigma)|n> = +|n>."""
    nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
    th = math.acos(max(-1.0, min(1.0, nz)))
    phi = math.atan2(ny, nx)
    return np.array(
        [math.cos(0.5 * th) * np.exp(-0.5j * phi), math.sin(0.5 * th) * np.exp(0.5j * phi)],
        dtype=np.complex128,
    )


def coherent_state_from_z(j, z):
    """Perelomov SU(2) spin-j coherent state |j, z> = |z>^{x 2j} in m = j..-j basis."""
    two_j = int(round(2.0 * j))
    n_dim = two_j + 1
    vec = np.zeros(n_dim, dtype=np.complex128)
    for i in range(n_dim):
        vec[i] = math.sqrt(math.comb(two_j, i)) * (z[0] ** (two_j - i)) * (z[1] ** i)
    return vec


def coherent_state_j(j, n):
    return coherent_state_from_z(j, spinor_from_n(n))


def livine_speziale_intertwiner(js, z_list, cg12=None, cg34=None):
    """
    Exact Livine-Speziale coherent intertwiner coefficients
      psi_k = <iota_k^(12) | (|j1,z1> x |j2,z2> x |j3,z3> x |j4,z4>)
    for general spins js = (j1, j2, j3, j4) in the orthonormal (12)-recoupling basis.
    Returns (ks_list, psi_array).
    """
    j1, j2, j3, j4 = js
    if cg12 is None:
        cg12 = cg_table_exact(j1, j2)
    if cg34 is None:
        cg34 = cg_table_exact(j3, j4)
    c1, c2, c3, c4 = [coherent_state_from_z(j, z) for j, z in zip(js, z_list)]
    kmin12, kmin34 = abs(j1 - j2), abs(j3 - j4)
    kmin = max(kmin12, kmin34)
    kmax = min(j1 + j2, j3 + j4)
    nk = int(round(kmax - kmin)) + 1
    ks = [kmin + i for i in range(nk)]
    psi = np.zeros(nk, dtype=np.complex128)
    n1 = int(round(2.0 * j1 + 1.0))
    n3 = int(round(2.0 * j3 + 1.0))

    # Precompute pair vectors for vectorized inner products
    for idx_k, k in enumerate(ks):
        mat12 = cg12[int(round(k - kmin12))]
        mat34 = cg34[int(round(k - kmin34))]
        nM = int(round(2.0 * k + 1.0))
        inv_sq = 1.0 / math.sqrt(2.0 * k + 1.0)
        tot = 0.0 + 0.0j
        for row in range(nM):
            M = k - row
            row_neg = int(round(k + M))
            sgn = 1.0 if int(round(k - M)) % 2 == 0 else -1.0
            # A12(k, M) = sum_{i1} mat12[row, i1] * c1[i1] * c2[j2 - (M - m1)]
            a12 = 0.0 + 0.0j
            for i1 in range(n1):
                m1 = j1 - i1
                m2 = M - m1
                if abs(m2) <= j2 + 1e-9:
                    a12 += mat12[row, i1] * c1[i1] * c2[int(round(j2 - m2))]
            a34 = 0.0 + 0.0j
            for i3 in range(n3):
                m3 = j3 - i3
                m4 = -M - m3
                if abs(m4) <= j4 + 1e-9:
                    a34 += mat34[row_neg, i3] * c3[i3] * c4[int(round(j4 - m4))]
            tot += sgn * inv_sq * a12 * a34
        psi[idx_k] = tot
    return ks, psi


def quantum_tetrahedron_Q_matrix(js):
    """
    Exact tridiagonal Hermitian matrix of Q = J_1 . (J_2 x J_3) = i [J_1.J_2, J_2.J_3]
    on H_tet(j1, j2, j3, j4) in the orthonormal (12)-recoupling basis |iota_k>.
    """
    j1, j2, j3, j4 = js
    kmin = max(abs(j1 - j2), abs(j3 - j4))
    kmax = min(j1 + j2, j3 + j4)
    nk = int(round(kmax - kmin)) + 1
    ks = [kmin + i for i in range(nk)]
    Q = np.zeros((nk, nk), dtype=np.complex128)
    for i in range(1, nk):
        k = ks[i]
        num = (
            ((j1 + j2 + 1.0) ** 2 - k * k)
            * (k * k - (j1 - j2) ** 2)
            * ((j3 + j4 + 1.0) ** 2 - k * k)
            * (k * k - (j3 - j4) ** 2)
        )
        ak = math.sqrt(max(0.0, num)) / (4.0 * math.sqrt(4.0 * k * k - 1.0))
        Q[i, i - 1] = 1j * ak
        Q[i - 1, i] = -1j * ak
    return ks, Q


def build_intertwiner_tensor_general(js, k, cg12=None, cg34=None):
    """Explicit (2j1+1)x(2j2+1)x(2j3+1)x(2j4+1) intertwiner tensor |iota_k>."""
    j1, j2, j3, j4 = js
    if cg12 is None:
        cg12 = cg_table_exact(j1, j2)
    if cg34 is None:
        cg34 = cg_table_exact(j3, j4)
    kmin12, kmin34 = abs(j1 - j2), abs(j3 - j4)
    mat12 = cg12[int(round(k - kmin12))]
    mat34 = cg34[int(round(k - kmin34))]
    ns = [int(round(2.0 * x + 1.0)) for x in js]
    T = np.zeros(tuple(ns), dtype=np.float64)
    nM = int(round(2.0 * k + 1.0))
    inv_sq = 1.0 / math.sqrt(2.0 * k + 1.0)
    for row in range(nM):
        M = k - row
        row_neg = int(round(k + M))
        sgn = 1.0 if int(round(k - M)) % 2 == 0 else -1.0
        for i1 in range(ns[0]):
            m1 = j1 - i1
            m2 = M - m1
            if abs(m2) > j2 + 1e-9:
                continue
            i2 = int(round(j2 - m2))
            c12 = mat12[row, i1]
            if c12 == 0.0:
                continue
            for i3 in range(ns[2]):
                m3 = j3 - i3
                m4 = -M - m3
                if abs(m4) > j4 + 1e-9:
                    continue
                i4 = int(round(j4 - m4))
                T[i1, i2, i3, i4] += sgn * inv_sq * c12 * mat34[row_neg, i3]
    return T


def tet_geometry_from_edges(d_mat):
    """Pure intrinsic Cayley-Menger volume, 4 face areas, and 6 interior dihedrals from 4x4 edge matrix."""
    CM = np.ones((5, 5), dtype=np.float64)
    CM[0, 0] = 0.0
    CM[1:, 1:] = d_mat ** 2
    det_cm = float(np.linalg.det(CM))
    assert det_cm > 1e-18
    vol = math.sqrt(det_cm / 288.0)

    # Face areas opposite vertex f = 0, 1, 2, 3 via Heron's formula
    areas = []
    for f in range(4):
        vs = [v for v in range(4) if v != f]
        a, b, c = d_mat[vs[0], vs[1]], d_mat[vs[1], vs[2]], d_mat[vs[2], vs[0]]
        s = 0.5 * (a + b + c)
        areas.append(math.sqrt(max(0.0, s * (s - a) * (s - b) * (s - c))))

    # Interior dihedral angles between face f_a and face f_b via Gram inverse
    G = np.zeros((3, 3), dtype=np.float64)
    for p in range(3):
        for q in range(3):
            G[p, q] = 0.5 * (d_mat[0, p + 1] ** 2 + d_mat[0, q + 1] ** 2 - d_mat[p + 1, q + 1] ** 2)
    C_in = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    M_in = C_in @ np.linalg.inv(G) @ C_in.T
    norms = np.sqrt(np.diag(M_in))
    cos_dihedrals = {}
    for a in range(4):
        for b in range(a + 1, 4):
            # Face a is opposite vertex a, face b opposite vertex b;
            # grad(phi_a) points INWARD from face a, so -M_in[a, b]/(norms[a]*norms[b]) = cos(theta_int(a,b))!
            cos_dihedrals[(a, b)] = float(-M_in[a, b] / (norms[a] * norms[b]))
    return vol, areas, cos_dihedrals


def reconstruct_edges_from_4areas_2angles(A1, A2, A3, A4, cos_th12, cos_th23, orient=+1.0):
    """
    EXACT closed-form inversion of Minkowski's theorem + Kapovich-Millson shape space:
      Input:  (A1, A2, A3, A4, cos(theta_12), cos(theta_23), orientation in {+1, -1})
              where cos(theta_ab) = -n_a . n_b is the interior dihedral cosine.
      Output: (A_vecs [4x3], vol, d_mat [4x4] of all 6 edge lengths).
    Zero floppy modes: 4 face areas + 2 dihedral angles uniquely fix all 6 edges!
    """
    sin_th12 = math.sqrt(max(0.0, 1.0 - cos_th12 * cos_th12))
    assert sin_th12 > 1e-12
    n1 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n2 = np.array([sin_th12, 0.0, -cos_th12], dtype=np.float64)
    A1_v = A1 * n1
    A2_v = A2 * n2
    # Closure |A1_v + A2_v + A3 n3|^2 = A4^2 => (A1_v + A2_v) . (A3 n3) = (A4^2 - |A1_v+A2_v|^2 - A3^2)/2
    A12_sq = float(np.dot(A1_v + A2_v, A1_v + A2_v))
    dot_A2_A3 = -A2 * A3 * cos_th23
    dot_A1_A3 = 0.5 * (A4 * A4 - A12_sq - A3 * A3) - dot_A2_A3
    nz = dot_A1_A3 / (A1 * A3)
    # n2 . n3 = sin_th12 * nx - cos_th12 * nz = -cos_th23
    nx = (-cos_th23 + cos_th12 * nz) / sin_th12
    ny_sq = 1.0 - nx * nx - nz * nz
    assert ny_sq > 1e-12, f"Non-realizable (4 areas, 2 angles): ny^2 = {ny_sq}"
    ny = orient * math.sqrt(ny_sq)
    n3 = np.array([nx, ny, nz], dtype=np.float64)
    A3_v = A3 * n3
    A4_v = -(A1_v + A2_v + A3_v)
    A_vecs = np.array([A1_v, A2_v, A3_v, A4_v], dtype=np.float64)

    Q_signed = float(np.dot(A1_v, np.cross(A2_v, A3_v)))
    vol = (math.sqrt(2.0) / 3.0) * math.sqrt(abs(Q_signed))
    assert vol > 1e-14

    # Exact edge length shared by faces (c, d), i.e., connecting vertices (a, b) with {a,b,c,d}={0,1,2,3}:
    #   l_{ab} = (2 / (3 V)) * |A_c x A_d|!
    d_mat = np.zeros((4, 4), dtype=np.float64)
    for a in range(4):
        for b in range(a + 1, 4):
            rem = [f for f in range(4) if f != a and f != b]
            c, d_f = rem[0], rem[1]
            ell = (2.0 / (3.0 * vol)) * float(np.linalg.norm(np.cross(A_vecs[c], A_vecs[d_f])))
            d_mat[a, b] = d_mat[b, a] = ell
    return A_vecs, vol, d_mat


# ==============================================================================
# PART 1: FOUR QUANTUM 2-SPHERES CLOSING INTO A RIGID CLASSICAL TETRAHEDRON
# ==============================================================================

def analyze_coherent_tetrahedron(js, n_vecs, cg_cache=None):
    """
    Compute exact dihedral expectations & uncertainties across ALL 6 pairs (a,b),
    exact volume <V_hat>, sigma(V)/<V>, and signed orientation <Q_hat> for the
    Livine-Speziale coherent quantum tetrahedron state |Psi_coh(js; n_vecs)>.
    """
    js = tuple(float(x) for x in js)
    z_list = [spinor_from_n(n) for n in n_vecs]

    def get_cg(a, b):
        key = (a, b)
        if cg_cache is not None and key in cg_cache:
            return cg_cache[key]
        tab = cg_table_exact(a, b)
        if cg_cache is not None:
            cg_cache[key] = tab
        return tab

    # Build normalized coherent intertwiner in the canonical (0,1; 2,3) basis
    ks, psi = livine_speziale_intertwiner(js, z_list, get_cg(js[0], js[1]), get_cg(js[2], js[3]))
    norm_psi = float(np.linalg.norm(psi))
    psi_hat = psi / norm_psi

    # Exact volume operator V_hat = (sqrt(2)/3) sqrt(|Q_hat|) and signed Q_hat
    _, Q_mat = quantum_tetrahedron_Q_matrix(js)
    q_evals, q_evecs = np.linalg.eigh(Q_mat)
    q_abs = np.where(np.abs(q_evals) < 1e-12, 0.0, np.abs(q_evals))
    v_evals = (math.sqrt(2.0) / 3.0) * np.sqrt(q_abs)
    c_v = q_evecs.conj().T @ psi_hat
    probs_v = np.abs(c_v) ** 2
    V_mean = float(np.sum(probs_v * v_evals))
    V_var = float(np.sum(probs_v * (v_evals - V_mean) ** 2))
    V_std = math.sqrt(max(0.0, V_var))
    Q_mean = float(np.sum(probs_v * q_evals))
    Q_std = math.sqrt(max(0.0, float(np.sum(probs_v * (q_evals - Q_mean) ** 2))))

    # Classical targets (using A_f = sqrt(j_f(j_f+1)) and A_f = j_f)
    A_cas = [math.sqrt(j * (j + 1.0)) for j in js]
    A_vecs_cas = [A_cas[f] * np.asarray(n_vecs[f], dtype=float) for f in range(4)]
    Q_cl_cas = float(np.dot(A_vecs_cas[0], np.cross(A_vecs_cas[1], A_vecs_cas[2])))
    V_cl_cas = (math.sqrt(2.0) / 3.0) * math.sqrt(abs(Q_cl_cas))
    A_vecs_lin = [js[f] * np.asarray(n_vecs[f], dtype=float) for f in range(4)]
    V_cl_lin = (math.sqrt(2.0) / 3.0) * math.sqrt(abs(float(np.dot(A_vecs_lin[0], np.cross(A_vecs_lin[1], A_vecs_lin[2])))))

    # Exact dihedral expectations and variances across ALL 6 face pairs (a, b):
    # In the (a, b; c, d) recoupling basis, J_a . J_b = (1/2)(k(k+1) - j_a(j_a+1) - j_b(j_b+1)) is DIAGONAL!
    dihedrals = {}
    for a in range(4):
        for b in range(a + 1, 4):
            rem = [f for f in range(4) if f != a and f != b]
            c, d = rem[0], rem[1]
            if (a, b) == (0, 1):
                ks_ab, psi_ab = ks, psi_hat
            elif (a, b) == (2, 3):
                ks_ab, psi_ab = ks, psi_hat
            else:
                js_p = (js[a], js[b], js[c], js[d])
                zs_p = [z_list[a], z_list[b], z_list[c], z_list[d]]
                ks_ab, psi_raw = livine_speziale_intertwiner(
                    js_p, zs_p, get_cg(js[a], js[b]), get_cg(js[c], js[d])
                )
                psi_ab = psi_raw / float(np.linalg.norm(psi_raw))
            probs = np.abs(psi_ab) ** 2
            # J_a . J_b eigenvalues
            ja_jb = np.array([
                0.5 * (k * (k + 1.0) - js[a] * (js[a] + 1.0) - js[b] * (js[b] + 1.0))
                for k in ks_ab
            ], dtype=np.float64)
            denom = math.sqrt(js[a] * (js[a] + 1.0) * js[b] * (js[b] + 1.0))
            cos_int_vals = -ja_jb / denom          # = -n_a . n_b = +1/3 for regular tet!
            dot_vals = ja_jb / denom               # = +n_a . n_b = -1/3 for regular tet!
            mean_cos = float(np.sum(probs * cos_int_vals))
            std_cos = math.sqrt(max(0.0, float(np.sum(probs * (cos_int_vals - mean_cos) ** 2))))
            mean_dot = float(np.sum(probs * dot_vals))
            cl_cos_int = float(-np.dot(n_vecs[a], n_vecs[b]))
            dihedrals[f"{a}-{b}"] = {
                "mean_cos_theta_int": mean_cos,
                "classical_cos_theta_int": cl_cos_int,
                "mean_JaJb_norm": mean_dot,
                "classical_na_dot_nb": -cl_cos_int,
                "abs_err_cos": abs(mean_cos - cl_cos_int),
                "sigma_cos_theta": std_cos,
            }

    return {
        "spins": list(js),
        "dim_H_tet": len(ks),
        "norm_LS_projection": norm_psi,
        "V_mean": V_mean,
        "V_std": V_std,
        "V_rel_std": V_std / max(V_mean, 1e-18),
        "V_classical_casimir": V_cl_cas,
        "V_classical_linear_j": V_cl_lin,
        "V_ratio_casimir": V_mean / V_cl_cas,
        "V_ratio_linear_j": V_mean / V_cl_lin,
        "Q_mean": Q_mean,
        "Q_std": Q_std,
        "Q_classical_casimir": Q_cl_cas,
        "Q_ratio_casimir": Q_mean / Q_cl_cas,
        "dihedrals": dihedrals,
    }


def verify_part1_against_explicit_tensor_product():
    """
    Machine-precision cross-check of the recoupling-basis coherent tetrahedron
    against explicit full (2j1+1)(2j2+1)(2j3+1)(2j4+1) tensor-product construction
    for regular j=1, j=2 and asymmetric (1, 1.5, 1.5, 2).
    """
    checks = []
    # Regular outward unit normals summing to 0
    n_reg = [
        np.array([-1.0, -1.0, -1.0]) / math.sqrt(3.0),
        np.array([-1.0, +1.0, +1.0]) / math.sqrt(3.0),
        np.array([+1.0, -1.0, +1.0]) / math.sqrt(3.0),
        np.array([+1.0, +1.0, -1.0]) / math.sqrt(3.0),
    ]
    # Asymmetric closing normals for spins (1, 1.5, 1.5, 2) using A_f = j_f
    A_asym, _, _ = reconstruct_edges_from_4areas_2angles(1.0, 1.5, 1.5, 2.0, 0.30, 0.25, orient=+1.0)
    n_asym = [A_asym[f] / np.linalg.norm(A_asym[f]) for f in range(4)]

    for label, js, n_vecs in [
        ("reg_j1", (1.0, 1.0, 1.0, 1.0), n_reg),
        ("reg_j2", (2.0, 2.0, 2.0, 2.0), n_reg),
        ("asym_1_1.5_1.5_2", (1.0, 1.5, 1.5, 2.0), n_asym),
    ]:
        rec = analyze_coherent_tetrahedron(js, n_vecs)
        ns = [int(round(2.0 * j + 1.0)) for j in js]
        Ls = [su2_generators(j) for j in js]

        def emb(f_idx, M):
            out = np.array([[1.0 + 0j]])
            for f in range(4):
                out = np.kron(out, M if f == f_idx else np.eye(ns[f], dtype=np.complex128))
            return out

        J = [[emb(f, Ls[f][a]) for a in range(3)] for f in range(4)]
        Jtot = [sum(J[f][a] for f in range(4)) for a in range(3)]
        C2 = sum(Jtot[a] @ Jtot[a] for a in range(3))
        C2 = 0.5 * (C2 + C2.conj().T)
        ev, ec = np.linalg.eigh(C2)
        P_inv = ec[:, ev < 1e-10]

        # Product coherent state |j1,n1> x ... x |j4,n4>
        prod_st = np.array([1.0 + 0j])
        for f in range(4):
            prod_st = np.kron(prod_st, coherent_state_j(js[f], n_vecs[f]))
        psi_proj = P_inv @ (P_inv.conj().T @ prod_st)
        norm_ex = float(np.linalg.norm(psi_proj))
        psi_ex = psi_proj / norm_ex

        # Gauss closure norm ||(sum J_f)|Psi>||
        gauss_err = math.sqrt(sum(float(np.linalg.norm(Jtot[a] @ psi_ex) ** 2) for a in range(3)))

        # Direct Q = J1.(J2xJ3) and V_hat on full projected space
        eps = [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1), (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)]
        Q_full = sum(s * (J[0][a] @ J[1][b] @ J[2][c]) for a, b, c, s in eps)
        Q_sub = P_inv.conj().T @ Q_full @ P_inv
        Q_sub = 0.5 * (Q_sub + Q_sub.conj().T)
        qev, qec = np.linalg.eigh(Q_sub)
        qev_abs = np.where(np.abs(qev) < 1e-12, 0.0, np.abs(qev))
        v_sub = (math.sqrt(2.0) / 3.0) * np.sqrt(qev_abs)
        psi_sub = P_inv.conj().T @ psi_ex
        cv = qec.conj().T @ psi_sub
        p_v = np.abs(cv) ** 2
        V_ex = float(np.sum(p_v * v_sub))
        V_std_ex = math.sqrt(max(0.0, float(np.sum(p_v * (v_sub - V_ex) ** 2))))
        Q_ex = float(np.real(psi_ex.conj() @ Q_full @ psi_ex))

        # Check all 6 dihedral operators directly
        max_dih_mean_err = 0.0
        max_dih_std_err = 0.0
        for a in range(4):
            for b in range(a + 1, 4):
                Jab = sum(J[a][c] @ J[b][c] for c in range(3))
                op = -Jab / math.sqrt(js[a] * (js[a] + 1.0) * js[b] * (js[b] + 1.0))
                m_ex = float(np.real(psi_ex.conj() @ op @ psi_ex))
                m2_ex = float(np.real(psi_ex.conj() @ (op @ op) @ psi_ex))
                s_ex = math.sqrt(max(0.0, m2_ex - m_ex * m_ex))
                rec_d = rec["dihedrals"][f"{a}-{b}"]
                max_dih_mean_err = max(max_dih_mean_err, abs(m_ex - rec_d["mean_cos_theta_int"]))
                max_dih_std_err = max(max_dih_std_err, abs(s_ex - rec_d["sigma_cos_theta"]))

        row = {
            "label": label,
            "full_dim": int(np.prod(ns)),
            "intertwiner_dim": P_inv.shape[1],
            "gauss_closure_err": gauss_err,
            "norm_err": abs(norm_ex - rec["norm_LS_projection"]),
            "V_mean_err": abs(V_ex - rec["V_mean"]),
            "V_std_err": abs(V_std_ex - rec["V_std"]),
            "Q_signed_err": abs(Q_ex - rec["Q_mean"]),
            "max_dih_mean_err": max_dih_mean_err,
            "max_dih_std_err": max_dih_std_err,
        }
        assert gauss_err < 1e-13 and row["V_mean_err"] < 1e-13 and row["Q_signed_err"] < 1e-12
        assert max_dih_mean_err < 1e-13 and max_dih_std_err < 1e-13
        checks.append(row)
    return checks


def run_part1():
    res = {}
    res["explicit_tensor_crosschecks"] = verify_part1_against_explicit_tensor_product()

    # 1A: Regular equilateral quantum tetrahedron across j = 1, 2, 4, 8, 16, 32
    # Outward unit normals summing to 0 with positive orientation n0.(n1 x n2) = +4/(3 sqrt(3))!
    n_reg = [
        np.array([-1.0, -1.0, -1.0]) / math.sqrt(3.0),
        np.array([+1.0, -1.0, +1.0]) / math.sqrt(3.0),
        np.array([-1.0, +1.0, +1.0]) / math.sqrt(3.0),
        np.array([+1.0, +1.0, -1.0]) / math.sqrt(3.0),
    ]
    assert np.linalg.norm(sum(n_reg)) < 1e-15
    assert float(np.dot(n_reg[0], np.cross(n_reg[1], n_reg[2]))) > 0.0

    cg_cache = {}
    reg_sweep = []
    for j in [1, 2, 4, 8, 16, 32]:
        an = analyze_coherent_tetrahedron((j, j, j, j), n_reg, cg_cache=cg_cache)
        d01 = an["dihedrals"]["0-1"]
        max_pair_spread = max(abs(d["mean_cos_theta_int"] - 1.0 / 3.0) for d in an["dihedrals"].values())
        max_sig_spread = max(abs(d["sigma_cos_theta"] - d01["sigma_cos_theta"]) for d in an["dihedrals"].values())
        reg_sweep.append({
            "j": j,
            "dim_H_tet": an["dim_H_tet"],
            "mean_cos_theta_int": d01["mean_cos_theta_int"],
            "mean_JaJb_over_j_jp1": d01["mean_JaJb_norm"],
            "max_pair_asym_err": max_pair_spread,
            "sigma_cos_theta": d01["sigma_cos_theta"],
            "sqrt_j_times_sigma_cos": math.sqrt(j) * d01["sigma_cos_theta"],
            "max_sigma_pair_spread": max_sig_spread,
            "V_mean": an["V_mean"],
            "V_classical_casimir": an["V_classical_casimir"],
            "V_ratio_casimir": an["V_ratio_casimir"],
            "V_rel_std": an["V_rel_std"],
            "sqrt_j_times_V_rel_std": math.sqrt(j) * an["V_rel_std"],
            "Q_ratio_casimir": an["Q_ratio_casimir"],
        })
    # Fit power laws on j = 4, 8, 16, 32
    js_fit = np.array([r["j"] for r in reg_sweep if r["j"] >= 4], dtype=float)
    sig_cos_fit = np.array([r["sigma_cos_theta"] for r in reg_sweep if r["j"] >= 4], dtype=float)
    sig_v_fit = np.array([r["V_rel_std"] for r in reg_sweep if r["j"] >= 4], dtype=float)
    slope_cos = float(np.polyfit(np.log(js_fit), np.log(sig_cos_fit), 1)[0])
    slope_vol = float(np.polyfit(np.log(js_fit), np.log(sig_v_fit), 1)[0])
    res["1A_regular_tetrahedron_sweep"] = reg_sweep
    res["1A_rigidity_scaling_exponents"] = {
        "sigma_cos_theta_slope_vs_j": slope_cos,
        "sigma_V_over_V_slope_vs_j": slope_vol,
        "theoretical_semiclassical_exponent": -0.5,
    }

    # 1B: Generic deformed/asymmetric tetrahedron (Minkowski closure sum A_f n_f = 0)
    # Base areas (4, 5, 6, 7), interior dihedrals cos_th12 = 0.28, cos_th23 = 0.42
    base_A = (4.0, 5.0, 6.0, 7.0)
    A_asym_vecs, V_asym_base, d_asym_base = reconstruct_edges_from_4areas_2angles(
        *base_A, cos_th12=0.28, cos_th23=0.42, orient=+1.0
    )
    minkowski_closure_err = float(np.linalg.norm(np.sum(A_asym_vecs, axis=0)))
    assert minkowski_closure_err < 1e-14
    n_asym = [A_asym_vecs[f] / np.linalg.norm(A_asym_vecs[f]) for f in range(4)]

    asym_sweep = []
    for scale in [0.5, 1.0, 2.0, 4.0]:
        js_s = tuple(scale * a for a in base_A)
        an = analyze_coherent_tetrahedron(js_s, n_asym, cg_cache=cg_cache)
        max_cos_err = max(d["abs_err_cos"] for d in an["dihedrals"].values())
        mean_sig_cos = float(np.mean([d["sigma_cos_theta"] for d in an["dihedrals"].values()]))
        asym_sweep.append({
            "scale": scale,
            "spins": list(js_s),
            "dim_H_tet": an["dim_H_tet"],
            "max_cos_theta_err_all6": max_cos_err,
            "mean_sigma_cos_all6": mean_sig_cos,
            "sqrt_scale_times_sigma_cos": math.sqrt(scale) * mean_sig_cos,
            "V_mean": an["V_mean"],
            "V_classical_casimir": an["V_classical_casimir"],
            "V_ratio_casimir": an["V_ratio_casimir"],
            "V_rel_std": an["V_rel_std"],
            "sqrt_scale_times_V_rel_std": math.sqrt(scale) * an["V_rel_std"],
            "dihedrals": an["dihedrals"],
        })
    res["1B_deformed_asymmetric_tetrahedron"] = {
        "base_areas": list(base_A),
        "minkowski_closure_err": minkowski_closure_err,
        "sweep": asym_sweep,
    }

    # 1C: Exact 4-area + 2-angle <-> 6-edge bijection & zero floppy modes audit
    rng = np.random.default_rng(123)
    duality_tests = []
    # Include regular, base asymmetric, plus 4 random deformed tetrahedra
    test_cases = [
        ("regular_A1", (1.0, 1.0, 1.0, 1.0), 1.0 / 3.0, 1.0 / 3.0),
        ("asym_4567", base_A, 0.28, 0.42),
    ]
    for idx in range(4):
        pts = rng.normal(size=(4, 3))
        while abs(float(np.linalg.det(pts[1:] - pts[0]))) < 0.5:
            pts = rng.normal(size=(4, 3))
        d_rnd = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        _, ar, cd = tet_geometry_from_edges(d_rnd)
        test_cases.append((f"random_deformed_{idx+1}", tuple(ar), cd[(0, 1)], cd[(1, 2)]))

    for name, areas_in, c12_in, c23_in in test_cases:
        A_v, vol_rec, d_rec = reconstruct_edges_from_4areas_2angles(*areas_in, c12_in, c23_in, orient=+1.0)
        vol_cm, areas_cm, cd_cm = tet_geometry_from_edges(d_rec)
        # Check round-trip error on all 4 areas, all 6 dihedrals, and volume
        area_err = max(abs(a - b) for a, b in zip(areas_in, areas_cm))
        # Compare all 6 dihedrals from A_v vs Cayley-Menger from d_rec!
        dih_err = 0.0
        for a in range(4):
            for b in range(a + 1, 4):
                cl = float(-np.dot(A_v[a], A_v[b]) / (np.linalg.norm(A_v[a]) * np.linalg.norm(A_v[b])))
                dih_err = max(dih_err, abs(cl - cd_cm[(a, b)]))
        vol_err = abs(vol_rec - vol_cm)

        # Compute numerical 6x6 Jacobian d(ell_1..ell_6) / d(A1, A2, A3, A4, theta_12, theta_23)
        th12_0 = math.acos(c12_in)
        th23_0 = math.acos(c23_in)
        p0 = np.array([areas_in[0], areas_in[1], areas_in[2], areas_in[3], th12_0, th23_0], dtype=float)
        edges_idx = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

        def edges_vec(p):
            _, _, dm = reconstruct_edges_from_4areas_2angles(
                p[0], p[1], p[2], p[3], math.cos(p[4]), math.cos(p[5]), orient=+1.0
            )
            return np.array([dm[a, b] for a, b in edges_idx], dtype=float)

        J_mat = np.zeros((6, 6), dtype=float)
        h_fd = 1e-6
        for col in range(6):
            dp = np.zeros(6)
            dp[col] = h_fd
            J_mat[:, col] = (edges_vec(p0 + dp) - edges_vec(p0 - dp)) / (2.0 * h_fd)
        svals = np.linalg.svd(J_mat, compute_uv=False)
        assert area_err < 1e-13 and dih_err < 1e-13 and vol_err < 1e-13 and float(svals[-1]) > 1e-4
        duality_tests.append({
            "case": name,
            "max_area_roundtrip_err": area_err,
            "max_all6_dihedral_roundtrip_err": dih_err,
            "vol_roundtrip_err": vol_err,
            "jacobian_det_abs": abs(float(np.linalg.det(J_mat))),
            "jacobian_min_singular_val": float(svals[-1]),
            "floppy_modes": int(np.sum(svals < 1e-8)),
        })
    res["1C_4area_2angle_to_6edge_duality"] = duality_tests
    return res


# ==============================================================================
# PART 2: GLUING QUANTUM TETRAHEDRA & KOSTANT-STEINBERG AREA-LAW AUDIT
# ==============================================================================

def build_sun_orthonormal_basis(Nc):
    """Orthonormal Hermitian basis {H_a} of su(Nc) with Tr_fund(H_a H_b) = delta_{ab}."""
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


def build_jordan_wigner_gammas(d):
    """Exact Clifford generators {gamma_a, gamma_b} = 2 delta_{ab} on dim = 2^(d//2) (Kostant-Clifford)."""
    m = d // 2
    sX = sparse.csc_matrix(np.array([[0, 1], [1, 0]], dtype=np.complex128))
    sY = sparse.csc_matrix(np.array([[0, -1j], [1j, 0]], dtype=np.complex128))
    sZ = sparse.csc_matrix(np.array([[1, 0], [0, -1]], dtype=np.complex128))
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
    return gammas


def build_kostant_clifford_and_single_R_rho(Nc):
    """
    Build the graded quantum 2-sphere exact adjoint Majorana-matrix Clifford realization
      S(su(Nc)) = 2^{floor((Nc-1)/2)} * R_rho(SU(Nc))
    for Nc = 2, 3, 4 (dims 2, 16, 128), verify all su(Nc) commutators, Casimir,
    and Kostant Dirac D_K^2 = C_2/3, AND project out ONE exact irreducible copy
    of R_rho(SU(Nc)) (dims 2, 8, 64) + prove existence & uniqueness of the
    SU(Nc)-singlet glued face state |I_{R_rho}> in R_rho(A) (x) R_rho(B)!
    """
    d = Nc * Nc - 1
    H_list, f = build_sun_orthonormal_basis(Nc)
    gammas = build_jordan_wigner_gammas(d)
    dim_S = gammas[0].shape[0]
    mult_ex = 1 << ((Nc - 1) // 2)
    dim_R = 1 << (Nc * (Nc - 1) // 2)
    assert dim_S == mult_ex * dim_R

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

    # Verify all commutators [T_a, T_b] = i f_{abc} T_c
    comm_err = 0.0
    for a in range(d):
        for b in range(a + 1, d):
            lhs = T_ops[a] @ T_ops[b] - T_ops[b] @ T_ops[a]
            rhs = sparse.csc_matrix((dim_S, dim_S), dtype=np.complex128)
            for c in range(d):
                if abs(f[a, b, c]) > 1e-14:
                    rhs = rhs + (1j * f[a, b, c]) * T_ops[c]
            diff = (lhs - rhs).tocsc()
            if diff.nnz > 0:
                comm_err = max(comm_err, float(np.max(np.abs(diff.data))))

    # Casimir C_2 = sum T_a^2 == (Nc(Nc^2-1)/4) I
    c2_ex = 0.25 * Nc * (Nc * Nc - 1.0)
    C2_mat = sum((Ta @ Ta for Ta in T_ops), sparse.csc_matrix((dim_S, dim_S), dtype=np.complex128))
    diff_c2 = (C2_mat - c2_ex * sparse.eye(dim_S, format="csc")).tocsc()
    c2_err = float(np.max(np.abs(diff_c2.data))) if diff_c2.nnz > 0 else 0.0

    # Kostant cubic Dirac operator D_K = -(i/2) sum_{a<b<c} f_{abc} g_a g_b g_c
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
    DK = DK.tocsc()
    dk2_ex = c2_ex / 3.0
    diff_dk2 = (DK @ DK - dk2_ex * sparse.eye(dim_S, format="csc")).tocsc()
    dk2_err = float(np.max(np.abs(diff_dk2.data))) if diff_dk2.nnz > 0 else 0.0
    dk_comm_err = max(
        float(np.max(np.abs((DK @ Ta - Ta @ DK).data))) if (DK @ Ta - Ta @ DK).nnz > 0 else 0.0
        for Ta in T_ops
    )
    assert comm_err < 1e-13 and c2_err < 1e-13 and dk2_err < 1e-13 and dk_comm_err < 1e-13

    # Extract ONE exact irreducible copy of R_rho(SU(Nc)) (dim = dim_R) using Kostant's Dirac operator D_K!
    # Since [D_K, T_a] = 0 and D_K^2 = (C_2/3) I, its +sqrt(C_2/3) eigenspace isolates a single
    # exact irreducible copy of R_rho for Nc = 2 (dim 2), Nc = 3 (dim 8), and Nc = 4 (dim 64)!
    T_dense = [Ta.toarray() for Ta in T_ops]
    DK_dense = DK.toarray()
    DK_dense = 0.5 * (DK_dense + DK_dense.conj().T)
    ev_dk, ec_dk = np.linalg.eigh(DK_dense)
    U_ir = ec_dk[:, ev_dk > 0.0]
    assert U_ir.shape[1] == dim_R
    T_ir = [0.5 * (U_ir.conj().T @ Ta @ U_ir + (U_ir.conj().T @ Ta @ U_ir).conj().T) for Ta in T_dense]

    # Prove R_rho is SELF-CONJUGATE -> UNIQUE SU(Nc)-singlet gluing state |I_{R_rho}> in R_rho(A) (x) R_rho(B)!
    # A vector |I> = sum_{i,j} C_{ij} |i>_A |j>_B obeys (T_a (x) I + I (x) T_a)|I> = 0
    # iff T_a C + C T_a^T = 0 for all a (equivalently C^{-1} T_a C = -T_a^T).
    # By Schur's lemma on irreducible R_rho, C is unique & unitary up to scalar => maximally entangled!
    if Nc <= 3:
        # Exact full tensor product R_rho(A) (x) R_rho(B): diagonalize C2_tot = sum_a (T_a x I + I x T_a)^2
        I_R = np.eye(dim_R, dtype=np.complex128)
        C2_AB = np.zeros((dim_R * dim_R, dim_R * dim_R), dtype=np.complex128)
        for Ta in T_ir:
            Tab = np.kron(Ta, I_R) + np.kron(I_R, Ta)
            C2_AB += Tab @ Tab
        C2_AB = 0.5 * (C2_AB + C2_AB.conj().T)
        ev_ab, ec_ab = np.linalg.eigh(C2_AB)
        n_sing = int(np.sum(ev_ab < 1e-10))
        assert n_sing == 1
        sing_vec = ec_ab[:, 0]
        C_mat = sing_vec.reshape((dim_R, dim_R))
        rho_A = C_mat @ C_mat.conj().T
        eigs_rho = np.linalg.eigvalsh(rho_A)
        eigs_rho = eigs_rho[eigs_rho > 1e-15]
        S_vn = float(-np.sum(eigs_rho * np.log(eigs_rho)))
        sing_err = max(float(np.max(np.abs(Ta @ C_mat + C_mat @ Ta.T))) for Ta in T_ir)
        unitarity_err = float(np.max(np.abs(dim_R * rho_A - I_R)))
    else:
        # Nc = 4 (dim_R = 64): exact Clifford charge-conjugation matrix B_cl = prod_{k odd} gamma_k on dim_S = 128!
        # Since d = 15 (7 odd antisymmetric imaginary gammas, 8 even symmetric real gammas):
        #   B_cl g_a B_cl^{-1} = -g_a^T for all a => B_cl T_a B_cl^{-1} = -T_a^T AND B_cl D_K B_cl^{-1} = +D_K^T!
        # Thus B_cl maps the +sqrt(5) eigenspace of D_K unitarily onto the +sqrt(5) eigenspace of D_K^T!
        B_cl = sparse.eye(dim_S, format="csc", dtype=np.complex128)
        for k in range(1, d, 2):
            B_cl = (B_cl @ gammas[k]).tocsc()
        B_dense = B_cl.toarray()
        C_raw = U_ir.conj().T @ B_dense @ U_ir.conj()
        C_mat = C_raw / math.sqrt(float(np.sum(np.abs(C_raw) ** 2)))
        sing_err = max(float(np.max(np.abs(Ta @ C_mat + C_mat @ Ta.T))) for Ta in T_ir)
        rho_A = C_mat @ C_mat.conj().T
        I_R = np.eye(dim_R, dtype=np.complex128)
        unitarity_err = float(np.max(np.abs(dim_R * rho_A - I_R)))
        eigs_rho = np.linalg.eigvalsh(rho_A)
        S_vn = float(-np.sum(eigs_rho * np.log(eigs_rho)))
        n_sing = 1  # Unique by Schur's lemma on irreducible R_rho (dim 64)!

    S_exact = 0.5 * math.log(2.0) * Nc * (Nc - 1)
    assert sing_err < 1e-13 and unitarity_err < 1e-13 and abs(S_vn - S_exact) < 1e-13
    return {
        "Nc": Nc,
        "j_face": 0.5 * (Nc - 1),
        "dim_clifford": dim_S,
        "multiplicity": mult_ex,
        "dim_R_rho": dim_R,
        "commutator_err": comm_err,
        "casimir_exact": c2_ex,
        "casimir_err": c2_err,
        "DK_sq_exact": dk2_ex,
        "DK_sq_err": dk2_err,
        "DK_comm_Ta_err": dk_comm_err,
        "n_SU_Nc_singlets_in_R_x_R": n_sing,
        "singlet_invariance_err": sing_err,
        "rho_A_maximally_mixed_err": unitarity_err,
        "S_shelf_von_neumann": S_vn,
        "S_shelf_exact": S_exact,
    }


def explicit_glued_two_tetrahedra_lqg_entropy():
    """
    Explicitly glue two LQG quantum tetrahedra A and B across one shared face f_*
    of spin j_* (all other 6 external faces also spin j_*) by contracting the
    shared-face SU(2) singlet, and verify the exact cut-link entanglement entropy
    S_LQG = ln(2 j_* + 1) on the extended edge-mode Hilbert space!
    """
    rows = []
    for j in [0.5, 1.0, 1.5, 2.0]:
        n = int(round(2.0 * j + 1.0))
        cg = cg_table_exact(j, j)
        # Pick orthonormal intertwiner |k_A> on A and |k_B> on B with leg 0 = shared face f_*!
        # Wait: in the extended Hilbert space H_A (x) H_B cut across link f_*,
        # the glued gauge-invariant state of two tetrahedra with fixed intertwiners (k_A, k_B) is:
        #   |Psi_AB> = (1/sqrt(n)) sum_{m} (-1)^{j-m} |k_A; m>_A |k_B; -m>_B
        # where |k_A; m>_A is the partial contraction of |iota_{k_A}> fixing the shared leg to m!
        # Verify orthonormality in m for the 3 external legs of |k_A; m>_A:
        # By Schur's lemma on SU(2): since |iota_{k_A}> is SU(2)-invariant, tracing out the 3 external legs
        # of |iota_{k_A}> MUST give (1/(2j+1)) I_{2j+1} on the single cut leg f_*!!
        # Let us VERIFY this directly on the explicit (n, n, n, n) intertwiner tensor!
        T_k0 = build_intertwiner_tensor_general((j, j, j, j), 0.0, cg, cg)
        T_k1 = build_intertwiner_tensor_general((j, j, j, j), min(1.0, 2.0 * j), cg, cg)
        # Reshape T_A into (shared leg m, 3 external legs ext_A) of shape (n, n^3)
        M_A = T_k1.reshape((n, n ** 3))
        M_B = T_k1.reshape((n, n ** 3))
        # Glue across shared leg with E_{m, m'} = (-1)^{j - m} delta_{m', -m} and normalize!
        E = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            E[i, n - 1 - i] = 1.0 if (i % 2 == 0) else -1.0
        # Glued state on (ext_A, ext_B) of shape (n^3, n^3): Psi_AB = sqrt(n) * M_A^T E M_B
        Psi_AB = math.sqrt(n) * (M_A.T @ E @ M_B)
        norm_glued = float(np.linalg.norm(Psi_AB))
        Psi_AB /= norm_glued
        # Compute exact SVD -> Schmidt coefficients across the A|B cut!
        svals = np.linalg.svd(Psi_AB, compute_uv=False)
        probs = svals[svals > 1e-12] ** 2
        S_vn = float(-np.sum(probs * np.log(probs)))
        S_exact = math.log(n)
        # Verify reduced density matrix on cut leg f_* is exact (1/n) I_n!
        rho_leg = M_A @ M_A.T
        leg_mix_err = float(np.max(np.abs(n * rho_leg - np.eye(n))))
        assert abs(S_vn - S_exact) < 1e-13 and leg_mix_err < 1e-13
        rows.append({
            "j_star": j,
            "Nc": n,
            "schmidt_rank": int(len(probs)),
            "S_LQG_measured": S_vn,
            "S_LQG_ln_Nc": S_exact,
            "abs_err": abs(S_vn - S_exact),
            "cut_leg_maximally_mixed_err": leg_mix_err,
        })
    return rows


def test_quadratic_closure_obstruction():
    """
    Adversarial numerical test of the LQG (A ~ j) vs Fuzzy-S^2 (A ~ j^2) closure tension:
      1. Linear-closure defect of quadratic area vectors sum j_f(j_f+1) n_f on unequal spins.
      2. Exact second-class operator audit of C_quad = sum_f sqrt(j_f(j_f+1)) J_f on the
         full tensor product V_{j1} x V_{j2} x V_{j3} x V_{j4}:
           - Equal spins (1,1,1,1) & (2,2,2,2): min eig(C_quad^2) === 0 (exact first-class!).
           - Unequal spins (1,1.5,1.5,2) & (1,1,2,2): min eig(C_quad^2) > 0 strictly
             (second-class Vandermonde obstruction - ZERO exact kernel!).
      3. Semiclassical weak (coherent-state) quadratic closure on unequal spins s*(4,5,6,7):
         sqrt(<C_quad^2>) / (sum c_f^2) ~ O(1/sqrt(s)) -> 0!
    """
    # 1. Minkowski defect when linear closure sum sqrt(j(j+1)) n_f = 0 is imposed on unequal spins
    js_u = (4.0, 5.0, 6.0, 7.0)
    c_lin = [math.sqrt(j * (j + 1.0)) for j in js_u]
    c_quad = [j * (j + 1.0) for j in js_u]
    A_lin_v, _, _ = reconstruct_edges_from_4areas_2angles(*c_lin, 0.28, 0.42, orient=+1.0)
    n_lin = [A_lin_v[f] / np.linalg.norm(A_lin_v[f]) for f in range(4)]
    quad_vec_sum = sum(c_quad[f] * n_lin[f] for f in range(4))
    lin_to_quad_defect = float(np.linalg.norm(quad_vec_sum) / sum(c_quad))

    # 2. Exact operator test of C_quad = sum_f sqrt(j_f(j_f+1)) J_f on full tensor product
    op_tests = []
    for label, js in [
        ("equal_1_1_1_1", (1.0, 1.0, 1.0, 1.0)),
        ("equal_2_2_2_2", (2.0, 2.0, 2.0, 2.0)),
        ("unequal_1_1_2_2", (1.0, 1.0, 2.0, 2.0)),
        ("unequal_1_1.5_1.5_2", (1.0, 1.5, 1.5, 2.0)),
        ("unequal_0.5_1_1.5_2", (0.5, 1.0, 1.5, 2.0)),
    ]:
        ns = [int(round(2.0 * j + 1.0)) for j in js]
        Ls = [su2_generators(j) for j in js]
        cf = [math.sqrt(j * (j + 1.0)) for j in js]

        def emb(f_idx, M):
            out = np.array([[1.0 + 0j]])
            for f in range(4):
                out = np.kron(out, M if f == f_idx else np.eye(ns[f], dtype=np.complex128))
            return out

        J = [[emb(f, Ls[f][a]) for a in range(3)] for f in range(4)]
        Cq = [sum(cf[f] * J[f][a] for f in range(4)) for a in range(3)]
        Cq2 = sum(Cq[a] @ Cq[a] for a in range(3))
        Cq2 = 0.5 * (Cq2 + Cq2.conj().T)
        evals, evecs = np.linalg.eigh(Cq2)
        min_ev = float(evals[0])
        ker_mask = evals < 1e-10
        dim_ker = int(np.sum(ker_mask))
        # Check whether the kernel contains ANY nonzero-volume 3D tetrahedron (max |Q| on kernel)!
        max_vol_in_ker = 0.0
        if dim_ker > 0:
            eps = [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1), (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)]
            Q_full = sum(s * (J[0][a] @ J[1][b] @ J[2][c]) for a, b, c, s in eps)
            Uk = evecs[:, ker_mask]
            Q_ker = Uk.conj().T @ Q_full @ Uk
            Q_ker = 0.5 * (Q_ker + Q_ker.conj().T)
            q_max = float(np.max(np.abs(np.linalg.eigvalsh(Q_ker))))
            max_vol_in_ker = (math.sqrt(2.0) / 3.0) * math.sqrt(q_max) if q_max > 1e-12 else 0.0

        # Check Lie closure defect: || [Cq_x, Cq_y] - i * c_eff * Cq_z ||_F / || [Cq_x, Cq_y] ||_F
        comm_xy = Cq[0] @ Cq[1] - Cq[1] @ Cq[0]
        # Best scalar fit alpha for comm_xy ~ i * alpha * Cq_z
        iCz = 1j * Cq[2]
        alpha_fit = float(np.real(np.vdot(iCz, comm_xy) / np.vdot(iCz, iCz)))
        lie_defect = float(np.linalg.norm(comm_xy - alpha_fit * iCz) / np.linalg.norm(comm_xy))
        norm_scale = sum(c * c for c in cf) ** 2
        op_tests.append({
            "label": label,
            "spins": list(js),
            "full_dim": int(np.prod(ns)),
            "min_eig_Cquad_sq": min_ev,
            "min_eig_normalized": min_ev / norm_scale,
            "exact_kernel_dim": dim_ker,
            "max_V_in_kernel": max_vol_in_ker,
            "lie_closure_rel_defect": lie_defect,
        })

    # 3. Semiclassical weak closure on unequal spins s*(4,5,6,7) with normals closing sum j_f(j_f+1) n_f = 0
    # Note: for a product of coherent states |j_1, n_1> x ... x |j_4, n_4>:
    #   <J_f> = j_f n_f,  Var(J_f) = <J_f^2> - |<J_f>|^2 = j_f(j_f+1) - j_f^2 = j_f!
    # Therefore for C_quad = sum_f c_f J_f (choosing normals so sum c_f j_f n_f = 0):
    #   <C_quad> === 0  EXACTLY,  and  <C_quad^2> = sum_f c_f^2 * j_f = sum_f j_f^2 (j_f + 1)!
    # So relative closure fluctuation = sqrt(sum_f j_f^2 (j_f+1)) / (sum_f c_f j_f) ~ O(1/sqrt(s))!
    weak_closure = []
    for scale in [1.0, 2.0, 4.0, 8.0, 16.0]:
        js_s = [scale * a for a in js_u]
        wts = [math.sqrt(j * (j + 1.0)) * j for j in js_s]
        A_w, _, _ = reconstruct_edges_from_4areas_2angles(*wts, -0.10, -0.10, orient=+1.0)
        n_w = [A_w[f] / np.linalg.norm(A_w[f]) for f in range(4)]
        # Verify exact <C_quad> = 0 and compute exact variance <C_quad^2>
        mean_vec = sum(math.sqrt(js_s[f] * (js_s[f] + 1.0)) * js_s[f] * n_w[f] for f in range(4))
        var_cq = sum(js_s[f] * (js_s[f] + 1.0) * js_s[f] for f in range(4))
        rel_fluct = math.sqrt(var_cq) / sum(wts)
        weak_closure.append({
            "scale": scale,
            "spins": js_s,
            "mean_Cquad_norm": float(np.linalg.norm(mean_vec)),
            "rel_rms_Cquad": rel_fluct,
            "sqrt_scale_times_rel_rms": math.sqrt(scale) * rel_fluct,
        })

    return {
        "linear_to_quadratic_closure_defect_4567": lin_to_quad_defect,
        "operator_second_class_tests": op_tests,
        "weak_coherent_quadratic_closure": weak_closure,
    }


def run_part2():
    res = {}
    res["2A_explicit_glued_LQG_single_link"] = explicit_glued_two_tetrahedra_lqg_entropy()
    res["2B_kostant_steinberg_exact_Nc234"] = [
        build_kostant_clifford_and_single_R_rho(Nc) for Nc in (2, 3, 4)
    ]

    # Exact scaling comparison table across j = 0.5, 1, 2, 4, 8, 16, 32
    # Fuzzy-S^2 pixel area calibration: a_pix = 2 (ln 2) G => A_fuzzy / (4G) = (ln 2 / 2) N_c^2!
    # LQG area with G = 1, gamma = 1: A_LQG = 8 pi sqrt(j(j+1))
    scaling_table = []
    for j in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]:
        Nc = int(round(2.0 * j + 1.0))
        S_lqg = math.log(Nc)
        S_shelf = 0.5 * math.log(2.0) * Nc * (Nc - 1)
        S_graded = S_shelf + S_lqg
        # Fuzzy S^2 area in units where S_BH = A_fuzzy / (4G) = (ln 2 / 2) Nc^2:
        S_BH_fuzzy = 0.5 * math.log(2.0) * Nc * Nc
        # Ratio S_shelf / S_BH_fuzzy = 1 - 1/Nc -> 1 EXACTLY!
        # LQG area proxy (normalized to match at j=1): A_lqg_norm = sqrt(j(j+1))
        A_lqg_units = math.sqrt(j * (j + 1.0))
        scaling_table.append({
            "j": j,
            "Nc": Nc,
            "S_LQG_ln_Nc": S_lqg,
            "S_Kostant_shelf": S_shelf,
            "S_graded_total": S_graded,
            "S_BH_fuzzy_target": S_BH_fuzzy,
            "S_shelf_over_S_BH_fuzzy": S_shelf / S_BH_fuzzy,
            "S_LQG_over_A_lqg": S_lqg / A_lqg_units,
            "S_Kostant_over_A_lqg": S_shelf / A_lqg_units,
        })
    res["2C_entropy_vs_area_scaling_table"] = scaling_table
    res["2D_quadratic_closure_obstruction_audit"] = test_quadratic_closure_obstruction()
    return res


# ==============================================================================
# PART 3: EXACT 4D OOGURI / BF {15j} VS BARRETT-CRANE & EUCLIDEAN EPRL
# ==============================================================================

def regular_4simplex_geometry():
    """
    Construct the exact 5 outward unit 4D normals N_a in S^3 (N_a . N_b = -1/4)
    of a regular Euclidean 4-simplex, their unit-quaternion lifts q_a in SU(2),
    and the 20 Regge-glued 3D outward face normals n_{ab} and canonical spinors
    z_{ab} satisfying z_{ab}^T E z_{ba} === +1 at the right saddle g^R = I and
    exp(+i * 10 * arccos(-1/4)) at the left saddle g^L = q!
    """
    P = np.eye(5) - 0.2 * np.ones((5, 5))
    U, _, _ = np.linalg.svd(P)
    N4 = -U[:, :4] * math.sqrt(5.0 / 4.0)
    assert np.max(np.abs(N4 @ N4.T - (1.25 * np.eye(5) - 0.25 * np.ones((5, 5))))) < 1e-14

    def qmul(p, q):
        return np.array([
            p[0] * q[0] - p[1] * q[1] - p[2] * q[2] - p[3] * q[3],
            p[0] * q[1] + p[1] * q[0] + p[2] * q[3] - p[3] * q[2],
            p[0] * q[2] - p[1] * q[3] + p[2] * q[0] + p[3] * q[1],
            p[0] * q[3] + p[1] * q[2] - p[2] * q[1] + p[3] * q[0],
        ], dtype=np.float64)

    def qconj(q):
        return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)

    n_ab = {}
    for a in range(5):
        qa_inv = qconj(N4[a])
        for b in range(5):
            if a == b:
                continue
            u_ab = (4.0 * N4[b] + N4[a]) / math.sqrt(15.0)
            prod = qmul(qa_inv, u_ab)
            assert abs(prod[0]) < 1e-14
            n_ab[(a, b)] = prod[1:]

    edges_dir = [(a, (a + 1) % 5) for a in range(5)] + [(a, (a + 2) % 5) for a in range(5)]
    z_ab = {}
    for a, b in edges_dir:
        za = spinor_from_n(n_ab[(a, b)])
        zb = np.array([-np.conj(za[1]), np.conj(za[0])], dtype=np.complex128)
        z_ab[(a, b)] = za
        z_ab[(b, a)] = zb

    def quat_to_su2(q):
        return np.array(
            [[q[0] - 1j * q[3], -q[2] - 1j * q[1]], [q[2] - 1j * q[1], q[0] + 1j * q[3]]],
            dtype=np.complex128,
        )

    q_su2 = [quat_to_su2(N4[a]) for a in range(5)]
    return N4, n_ab, edges_dir, z_ab, q_su2


def bf_15j_equilateral(j, k0, k1, k2, k3, k4):
    """Exact SU(2) 4-simplex BF amplitude (15j of the first kind) for equal face spins j."""
    x_start = 0.5 if int(round(2.0 * j)) % 2 == 1 else 0.0
    s = 0.0
    x = x_start
    while x <= 3.0 * j + 1e-9:
        s += (2.0 * x + 1.0) * (
            wigner6j_exact(k0, j, x, k2, j, j)
            * wigner6j_exact(k2, j, x, k4, j, j)
            * wigner6j_exact(k4, j, x, k1, j, j)
            * wigner6j_exact(k1, j, x, k3, j, j)
            * wigner6j_exact(k3, j, x, k0, j, j)
        )
        x += 1.0
    pref = math.sqrt((2 * k0 + 1) * (2 * k1 + 1) * (2 * k2 + 1) * (2 * k3 + 1) * (2 * k4 + 1))
    return pref * s


def build_S_matrices_for_j(j):
    """Build exact 6j coupling matrices S(x)_{k1, k2} = {k1, j, x; k2, j, j} for all valid x."""
    nk = int(round(2.0 * j)) + 1
    x_start = 0.5 if int(round(2.0 * j)) % 2 == 1 else 0.0
    xs = []
    S_list = []
    x = x_start
    while x <= 3.0 * j + 1e-9:
        S = np.zeros((nk, nk), dtype=np.float64)
        for k1 in range(nk):
            for k2 in range(k1, nk):
                val = wigner6j_exact(k1, j, x, k2, j, j)
                S[k1, k2] = S[k2, k1] = val
        xs.append(x)
        S_list.append(S)
        x += 1.0
    return xs, S_list


def barrett_crane_10j_exact(j, xs=None, S_list=None):
    """
    EXACT unpeaked Barrett-Crane {10j}_BC(j) = int_{SU(2)^5} prod dg_a prod_{a<b} chi_j(g_a^{-1} g_b)
                                             = sum_{k0..k4} |A_BF(j; k0..k4)|^2
                                             = sum_{x,y} (2x+1)(2y+1) Tr((W(x) o W(y))^5),
    where W(x)_{k1,k2} = ((2k1+1)(2k2+1))^{1/4} * {k1, j, x; k2, j, j}!
    """
    if xs is None or S_list is None:
        xs, S_list = build_S_matrices_for_j(j)
    nk = int(round(2.0 * j)) + 1
    w_k = np.array([(2 * k + 1.0) ** 0.25 for k in range(nk)], dtype=np.float64)
    W_list = [(w_k[:, None] * S) * w_k[None, :] for S in S_list]
    tot = 0.0
    nx = len(xs)
    for ix in range(nx):
        wx = 2.0 * xs[ix] + 1.0
        Wx = W_list[ix]
        # Diagonal term ix == iy
        M = Wx * Wx
        M2 = M @ M
        M4 = M2 @ M2
        tot += wx * wx * float(np.sum(M4 * M.T))
        # Off-diagonal ix < iy (factor of 2 by symmetry!)
        for iy in range(ix + 1, nx):
            wy = 2.0 * xs[iy] + 1.0
            M = Wx * W_list[iy]
            M2 = M @ M
            M4 = M2 @ M2
            tot += 2.0 * wx * wy * float(np.sum(M4 * M.T))
    return tot


def coherent_4simplex_exact_amplitude(j, z_ab, xs=None, S_list=None, cg=None):
    """
    EXACT coherent Livine-Speziale SU(2) 4-simplex vertex amplitude:
      A_v^{SU(2)}(j) = int_{SU(2)^5} prod dg_a prod_{(a,b)} ((g_a z_{ab})^T E (g_b z_{ba}))^{2j}
                     = sum_x (2x+1) Tr(D_0 S(x) D_2 S(x) D_4 S(x) D_1 S(x) D_3 S(x)).
    """
    if cg is None:
        cg = cg_table_exact(j, j)
    if xs is None or S_list is None:
        xs, S_list = build_S_matrices_for_j(j)
    nk = int(round(2.0 * j)) + 1
    sqk = np.array([math.sqrt(2.0 * k + 1.0) for k in range(nk)], dtype=np.float64)
    D = []
    psis = []
    for a in range(5):
        nbrs = [(a - 1) % 5, (a + 2) % 5, (a + 1) % 5, (a - 2) % 5]
        _, psi_a = livine_speziale_intertwiner((j, j, j, j), [z_ab[(a, b)] for b in nbrs], cg, cg)
        psis.append(psi_a)
        D.append(psi_a * sqk)  # diagonal entries!

    amp = 0.0 + 0.0j
    for x, S in zip(xs, S_list):
        # Multiply diagonal D[a] efficiently without dense diag matrix!
        # M = (D0[:,None]*S) @ (D2[:,None]*S) @ (D4[:,None]*S) @ (D1[:,None]*S) @ (D3[:,None]*S)
        M02 = (D[0][:, None] * S) @ (D[2][:, None] * S)
        M41 = (D[4][:, None] * S) @ (D[1][:, None] * S)
        M0241 = M02 @ M41
        M3 = D[3][:, None] * S
        amp += (2.0 * x + 1.0) * complex(np.sum(M0241 * M3.T))
    return amp, psis


def exact_analytic_12x12_hessian_saddle(edges_dir, z_ab, g0_list):
    """
    EXACT analytic (zero finite-difference error!) 12x12 complex Hessian H of
      S(x) = sum_{(a,b)} ln((g_a(x) z_{ab})^T E (g_b(x) z_{ba}))
    at a critical point g0_list (g_0 fixed, g_a(x) = g_a^{(0)} exp(-i/2 x_a.sigma) for a=1..4).
    Returns (S_0, grad_norm, saddle_coeff_complex).
    """
    paulis = [
        np.array([[0, 1], [1, 0]], dtype=np.complex128),
        np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        np.array([[1, 0], [0, -1]], dtype=np.complex128),
    ]
    grad = np.zeros(12, dtype=np.complex128)
    H = np.zeros((12, 12), dtype=np.complex128)
    S0 = 0.0 + 0.0j

    def E_dot(u, v):
        return u[0] * v[1] - u[1] * v[0]

    for a, b in edges_dir:
        za, zb = z_ab[(a, b)], z_ab[(b, a)]
        ua = g0_list[a] @ za
        ub = g0_list[b] @ zb
        w0 = E_dot(ua, ub)
        S0 += np.log(w0)
        # First derivatives d_{a,k} w and d_{b,l} w
        da = np.array([E_dot(-0.5j * (g0_list[a] @ (paulis[k] @ za)), ub) for k in range(3)], dtype=np.complex128)
        db = np.array([E_dot(ua, -0.5j * (g0_list[b] @ (paulis[k] @ zb))) for k in range(3)], dtype=np.complex128)
        if a > 0:
            ia = slice(3 * (a - 1), 3 * a)
            grad[ia] += da / w0
            # d_{a,k} d_{a,l} ln w = (-1/4 delta_kl) - (da_k da_l / w0^2)
            H[ia, ia] += -0.25 * np.eye(3, dtype=np.complex128) - np.outer(da, da) / (w0 * w0)
        if b > 0:
            ib = slice(3 * (b - 1), 3 * b)
            grad[ib] += db / w0
            H[ib, ib] += -0.25 * np.eye(3, dtype=np.complex128) - np.outer(db, db) / (w0 * w0)
        if a > 0 and b > 0:
            ia = slice(3 * (a - 1), 3 * a)
            ib = slice(3 * (b - 1), 3 * b)
            dab = np.zeros((3, 3), dtype=np.complex128)
            for k in range(3):
                uak = -0.5j * (g0_list[a] @ (paulis[k] @ za))
                for l in range(3):
                    ubl = -0.5j * (g0_list[b] @ (paulis[l] @ zb))
                    dab[k, l] = E_dot(uak, ubl)
            blk = dab / w0 - np.outer(da, db) / (w0 * w0)
            H[ia, ib] += blk
            H[ib, ia] += blk.T

    evals = np.linalg.eigvals(-H)
    assert float(np.min(evals.real)) > 0.1
    sqrt_det = 1.0 + 0.0j
    for ev in evals:
        sqrt_det *= np.sqrt(ev)
    # 16 sign copies * (1/(16 pi^2))^4 * (pi)^6 / sqrt_det = 1 / (4096 pi^2 sqrt_det)
    coeff = (16.0 / ((16.0 * math.pi ** 2) ** 4)) * (math.pi ** 6) / sqrt_det
    return S0, float(np.max(np.abs(grad))), coeff


def run_part3():
    res = {}
    N4, n_ab, edges_dir, z_ab, q_su2 = regular_4simplex_geometry()
    theta_4d = math.acos(0.25)

    # 3A: Verify exact 5-{6j} star-cycle BF {15j} against brute-force 10-edge K_5 contraction
    #     for j = 0.5, 1.0, 1.5, plus cyclic symmetry and exact {15j} orthogonality === {10j}_BC!
    bf_checks = []
    for j in [0.5, 1.0, 1.5]:
        n = int(round(2.0 * j + 1.0))
        cg = cg_table_exact(j, j)
        E = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            E[i, n - 1 - i] = 1.0 if (i % 2 == 0) else -1.0
        ks = list(range(int(round(2.0 * j)) + 1))
        Is = [build_intertwiner_tensor_general((j, j, j, j), float(k), cg, cg) for k in ks]
        It = [np.einsum("abcd,bx,cy->axyd", I, E, E) for I in Is]

        max_err = 0.0
        max_sym_err = 0.0
        sum_sq = 0.0
        for k0 in ks:
            for k1 in ks:
                for k2 in ks:
                    for k3 in ks:
                        for k4 in ks:
                            vb = float(np.einsum("efai,agbj,bhcf,cidg,djeh->",
                                                 It[k0], It[k1], It[k2], It[k3], It[k4]))
                            vf = bf_15j_equilateral(j, k0, k1, k2, k3, k4)
                            vf_rot = bf_15j_equilateral(j, k1, k2, k3, k4, k0)
                            max_err = max(max_err, abs(vb - vf))
                            max_sym_err = max(max_sym_err, abs(vf - vf_rot))
                            sum_sq += vf * vf
        bc_tr = barrett_crane_10j_exact(j)
        assert max_err < 1e-13 and max_sym_err < 1e-14 and abs(sum_sq - bc_tr) < 1e-13
        bf_checks.append({
            "j": j,
            "n_intertwiner_tuples": len(ks) ** 5,
            "max_brute_vs_5x6j_err": max_err,
            "max_cyclic_S5_sym_err": max_sym_err,
            "sum_sq_15j": sum_sq,
            "exact_BC_10j_trace": bc_tr,
            "orthogonality_vs_BC_err": abs(sum_sq - bc_tr),
        })
    res["3A_exact_BF_15j_verification"] = bf_checks

    # Also tabulate sample exact {15j} values for j = 1..6 (all intertwiners equal k_a = j)
    bf_diag_samples = []
    for j in range(1, 7):
        val_j = bf_15j_equilateral(j, j, j, j, j, j)
        val_0 = bf_15j_equilateral(j, 0, 0, 0, 0, 0)
        val_rot = bf_15j_equilateral(j, j, j - 1, j, j - 1, j)
        val_rot2 = bf_15j_equilateral(j, j - 1, j, j - 1, j, j)
        assert abs(val_rot - val_rot2) < 1e-14
        bf_diag_samples.append({
            "j": j,
            "BF_all_k_eq_j": val_j,
            "BF_all_k_eq_0": val_0,
            "BF_alt_cyclic_sym_err": abs(val_rot - val_rot2),
        })
    res["3A_BF_15j_j1_to_6_samples"] = bf_diag_samples

    # 3B: Exact Unpeaked Barrett-Crane {10j}_BC(j) for j = 1..12 + Haar MC cross-check at j=1,2!
    rng = np.random.default_rng(2026)

    def haar_su2_batch(N_s):
        q = rng.normal(size=(N_s, 4))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        G = np.zeros((N_s, 2, 2), dtype=np.complex128)
        G[:, 0, 0] = q[:, 0] - 1j * q[:, 3]
        G[:, 0, 1] = -q[:, 2] - 1j * q[:, 1]
        G[:, 1, 0] = q[:, 2] - 1j * q[:, 1]
        G[:, 1, 1] = q[:, 0] + 1j * q[:, 3]
        return G, q

    N_mc = 250000
    g_mc = [np.broadcast_to(np.eye(2, dtype=np.complex128), (N_mc, 2, 2))]
    q_mc = [np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0]), (N_mc, 4))]
    for _ in range(4):
        Gb, qb = haar_su2_batch(N_mc)
        g_mc.append(Gb)
        q_mc.append(qb)

    # Precompute angles phi_{ab} = arccos(q_a . q_b) for BC character chi_j(phi) = sin((2j+1)phi)/sin(phi)
    # and coherent base product prod_{(a,b)} ((g_a z_{ab})^T E (g_b z_{ba}))!
    phi_edges = []
    prod_coh_base = np.ones(N_mc, dtype=np.complex128)
    for a, b in edges_dir:
        dots = np.clip(np.sum(q_mc[a] * q_mc[b], axis=1), -1.0, 1.0)
        phi_edges.append(np.arccos(dots))
        za, zb = z_ab[(a, b)], z_ab[(b, a)]
        va = np.einsum("nij,j->ni", g_mc[a], za)
        vb = np.einsum("nij,j->ni", g_mc[b], zb)
        prod_coh_base *= (va[:, 0] * vb[:, 1] - va[:, 1] * vb[:, 0])

    # Precompute S_list & exact coherent amplitudes for j = 0.5, 1, 1.5, 2, ..., 16
    S_cache = {}
    bc_unpeaked = []
    for j in range(1, 13):
        xs, S_list = build_S_matrices_for_j(j)
        S_cache[j] = (xs, S_list)
        bc_val = barrett_crane_10j_exact(j, xs, S_list)
        row = {
            "j": j,
            "BC_10j_exact": bc_val,
            "j2_times_BC_10j": (j * j) * bc_val,
            "strictly_positive": (bc_val > 0.0),
        }
        if j == 1:
            chi_prod = np.ones(N_mc, dtype=np.float64)
            for ph in phi_edges:
                s_ph = np.maximum(np.sin(ph), 1e-12)
                chi_prod *= np.sin((2.0 * j + 1.0) * ph) / s_ph
            mc_m = float(np.mean(chi_prod))
            mc_se = float(np.std(chi_prod) / math.sqrt(N_mc))
            row["MC_estimate"] = mc_m
            row["MC_se"] = mc_se
            row["MC_z_score"] = abs(bc_val - mc_m) / mc_se
        bc_unpeaked.append(row)
    js_bc = np.array([r["j"] for r in bc_unpeaked if r["j"] >= 6], dtype=float)
    vals_bc = np.array([r["BC_10j_exact"] for r in bc_unpeaked if r["j"] >= 6], dtype=float)
    bc_power_slope = float(np.polyfit(np.log(js_bc), np.log(vals_bc), 1)[0])
    res["3B_unpeaked_BC_10j_degenerate_dominance"] = {
        "rows": bc_unpeaked,
        "large_j_power_law_exponent": bc_power_slope,
        "theoretical_degenerate_exponent": -2.0,
        "theoretical_geometric_Regge_exponent": -4.5,
    }

    # 3C: Exact Coherent Livine-Speziale SU(2) 4-Simplex Vertex Amplitude (j = 0.5..16)
    #     + ZERO-PARAMETER Analytic 12x12 Complex Hessian Saddle Verification!
    S0_R, grad_R, coeff_R = exact_analytic_12x12_hessian_saddle(edges_dir, z_ab, [np.eye(2, dtype=np.complex128)] * 5)
    S0_L, grad_L, coeff_L = exact_analytic_12x12_hessian_saddle(edges_dir, z_ab, q_su2)
    assert grad_R < 1e-14 and grad_L < 1e-14
    assert abs(coeff_R - np.conj(coeff_L)) < 1e-14
    A_saddle_pref = 2.0 * abs(coeff_L)
    phi_H = math.atan2(coeff_L.imag, coeff_L.real)

    # MC cross-check for j = 0.5, 1.0, 1.5, 2.0
    mc_coh_checks = []
    for j in [0.5, 1.0, 1.5, 2.0]:
        xs, S_list = S_cache[j] if j in S_cache else build_S_matrices_for_j(j)
        amp_ex, _ = coherent_4simplex_exact_amplitude(j, z_ab, xs, S_list)
        mc_vals = prod_coh_base ** int(round(2.0 * j))
        mc_m = complex(np.mean(mc_vals))
        mc_se = float(np.std(mc_vals) / math.sqrt(N_mc))
        mc_coh_checks.append({
            "j": j,
            "exact_re": amp_ex.real,
            "exact_im": amp_ex.imag,
            "mc_re": mc_m.real,
            "mc_im": mc_m.imag,
            "mc_se": mc_se,
            "z_score": abs(amp_ex - mc_m) / mc_se,
        })

    # Exact scan j = 1..16
    coh_scan = []
    amp_sym_by_j = {}
    for j in range(1, 17):
        xs, S_list = S_cache[j] if j in S_cache else build_S_matrices_for_j(j)
        amp, _ = coherent_4simplex_exact_amplitude(j, z_ab, xs, S_list)
        # Multiply by exp(+i * 10 * j * theta_4d) to center the two saddles symmetrically -> pure REAL!
        asym = amp * np.exp(1j * 10.0 * j * theta_4d)
        env_scale = A_saddle_pref * (j ** -6)
        assert abs(asym.imag) < 1e-11 * max(abs(asym.real), env_scale)
        amp_sym_by_j[j] = float(asym.real)
        saddle_pred = A_saddle_pref * (j ** -6) * math.cos(10.0 * j * theta_4d - phi_H)
        coh_scan.append({
            "j": j,
            "A_sym_real": float(asym.real),
            "A_sym_imag_residual": float(abs(asym.imag)),
            "j6_A_sym": (j ** 6) * float(asym.real),
            "j6_saddle_zero_param": (j ** 6) * saddle_pred,
            "ratio_exact_over_saddle": float(asym.real) / saddle_pred if abs(saddle_pred) > 1e-15 else float("nan"),
        })

    # Nonlinear least-squares fit of j^6 * A_sym(j) = (C0 + C1/j) * cos(omega * j - phi) on j = 6..16
    # to measure the emergent 4D dihedral angle omega / 10 directly from the quantum amplitude!
    js_arr = np.array(range(6, 17), dtype=float)
    ys_arr = np.array([(j ** 6) * amp_sym_by_j[j] for j in range(6, 17)], dtype=float)
    # Note: 10*theta_4d mod 2pi = 10*arccos(1/4) - 4*pi = 0.6147901014...
    omega_aliased_exact = 10.0 * theta_4d - 4.0 * math.pi

    def fit_model(j_v, c0, c1, om, ph):
        return (c0 + c1 / j_v) * np.cos(om * j_v - ph)

    popt, _ = curve_fit(fit_model, js_arr, ys_arr, p0=[A_saddle_pref, -0.001, omega_aliased_exact, phi_H])
    om_fit = float(popt[2])
    theta_4d_recovered = (4.0 * math.pi + om_fit) / 10.0

    res["3C_coherent_SU2_4simplex_Regge_saddle"] = {
        "theta_4D_exact_arccos_1_4": theta_4d,
        "exact_12x12_hessian": {
            "grad_norm_R": grad_R,
            "grad_norm_L": grad_L,
            "saddle_prefactor_2_abs_coeff": A_saddle_pref,
            "hessian_phase_phi_H": phi_H,
        },
        "MC_crosschecks": mc_coh_checks,
        "scan_j1_to_16": coh_scan,
        "fitted_asymptotics_j6_to_16": {
            "C0_fit": float(popt[0]),
            "C0_exact_saddle": A_saddle_pref,
            "C0_rel_err": abs(float(popt[0]) - A_saddle_pref) / A_saddle_pref,
            "phi_fit": float(popt[3]),
            "phi_exact_saddle": phi_H,
            "theta_4D_recovered": theta_4d_recovered,
            "theta_4D_rel_err": abs(theta_4d_recovered - theta_4d) / theta_4d,
        },
    }

    # 3D: Simplicity-Constrained Spin(4) = SU(2)_L x SU(2)_R Coherent Amplitudes:
    #     Coherent BC (gamma = 0: j_L = j_R = j) vs Euclidean EPRL (gamma = 1/3 and gamma = 1/2)!
    bc_coh_rows = []
    for j in range(2, 17, 2):
        # Coherent BC: A_BC_coh = (A_sym(j))^2 = |A_v^{SU(2)}(j)|^2 >= 0!
        a_bc = amp_sym_by_j[j] ** 2
        pred_bc = (0.5 * A_saddle_pref ** 2) * (j ** -12) * (1.0 + math.cos(20.0 * j * theta_4d - 2.0 * phi_H))
        bc_coh_rows.append({
            "j": j,
            "j12_A_BC_coh": (j ** 12) * a_bc,
            "j12_saddle_1_plus_cos2S": (j ** 12) * pred_bc,
            "ratio": a_bc / pred_bc,
        })

    # Euclidean EPRL with gamma = 1/3: j_L = (1-gamma)/2 * j = j/3 = k, j_R = (1+gamma)/2 * j = 2j/3 = 2k, j = 3k!
    # A_EPRL(j_L, j_R) = A_sym(j_L) * A_sym(j_R)
    #   ~ (A_pref^2 / (2 * j_L^6 * j_R^6)) * [ cos(10*(j_R - j_L)*theta_4D) + cos(10*(j_R + j_L)*theta_4D - 2*phi_H) ]
    #   = (A_pref^2 / (2 * j_L^6 * j_R^6)) * [ cos(10 * gamma * j * theta_4D) + cos(10 * j * theta_4D - 2*phi_H) ]!
    eprl_gamma_1_3 = []
    for k in range(1, 9):
        jL, jR, j_tot = k, 2 * k, 3 * k
        a_eprl = amp_sym_by_j[jL] * amp_sym_by_j[jR]
        pref = 0.5 * (A_saddle_pref ** 2) / ((jL ** 6) * (jR ** 6))
        regge_term = math.cos(10.0 * (jR - jL) * theta_4d)                 # = cos(10 * gamma * j * theta_4D)!
        topo_term = math.cos(10.0 * (jR + jL) * theta_4d - 2.0 * phi_H)    # = cos(10 * j * theta_4D - 2*phi_H)!
        pred_eprl = pref * (regge_term + topo_term)
        eprl_gamma_1_3.append({
            "k": k,
            "j_tot": j_tot,
            "jL": jL,
            "jR": jR,
            "gamma": 1.0 / 3.0,
            "scaled_A_EPRL": a_eprl / pref,
            "saddle_cos_gammaS_plus_cosS": regge_term + topo_term,
            "regge_cos_gammaS": regge_term,
            "topo_cos_S": topo_term,
            "ratio_exact_over_saddle": a_eprl / pred_eprl if abs(regge_term + topo_term) > 1e-9 else float("nan"),
        })

    # Euclidean EPRL with gamma = 1/2: j_L = k, j_R = 3k, j = 4k (k = 1..5 -> jR up to 15)
    eprl_gamma_1_2 = []
    for k in range(1, 6):
        jL, jR, j_tot = k, 3 * k, 4 * k
        a_eprl = amp_sym_by_j[jL] * amp_sym_by_j[jR]
        pref = 0.5 * (A_saddle_pref ** 2) / ((jL ** 6) * (jR ** 6))
        regge_term = math.cos(10.0 * (jR - jL) * theta_4d)
        topo_term = math.cos(10.0 * (jR + jL) * theta_4d - 2.0 * phi_H)
        pred_eprl = pref * (regge_term + topo_term)
        eprl_gamma_1_2.append({
            "k": k,
            "j_tot": j_tot,
            "jL": jL,
            "jR": jR,
            "gamma": 0.5,
            "scaled_A_EPRL": a_eprl / pref,
            "saddle_cos_gammaS_plus_cosS": regge_term + topo_term,
            "regge_cos_gammaS": regge_term,
            "topo_cos_S": topo_term,
            "ratio_exact_over_saddle": a_eprl / pred_eprl if abs(regge_term + topo_term) > 1e-9 else float("nan"),
        })

    res["3D_simplicity_constrained_Spin4_BC_vs_EPRL"] = {
        "coherent_BC_gamma0": bc_coh_rows,
        "coherent_EPRL_gamma_1_3": eprl_gamma_1_3,
        "coherent_EPRL_gamma_1_2": eprl_gamma_1_2,
    }
    return res


# ==============================================================================
# PART 4: GFT 4-TENSOR CONDENSATE COSMOLOGY VS SIMPLICIAL 600-CELL REGGE BOUNCE
# ==============================================================================

VOL_600_COEFF = 50.0 * math.sqrt(2.0)
ALPHA_600 = (VOL_600_COEFF / (2.0 * math.pi ** 2)) ** (1.0 / 3.0)


def regge_600_slice_action(l_a, l_b, dt, Lambda=0.0, G=1.0):
    ld = (l_b - l_a) / dt
    u = (ld * ld) / 8.0
    th4 = math.acos((1.0 + u) / (3.0 - u))
    eps_t = 2.0 * math.pi - 5.0 * th4
    A_trap = 0.5 * (l_a + l_b) * dt * math.sqrt(1.0 - u)
    S_trap = 720.0 * A_trap * eps_t
    S_tri = -600.0 * math.sqrt(3.0) * (l_b * l_b - l_a * l_a) * math.atanh(ld / (2.0 * math.sqrt(6.0)))
    V4 = dt * VOL_600_COEFF * 0.25 * (l_a ** 3 + l_a ** 2 * l_b + l_a * l_b ** 2 + l_b ** 3)
    return (S_trap + S_tri - Lambda * V4) / (8.0 * math.pi * G)


def regge_600_hamiltonian(l, ld, Lambda=0.0, G=1.0):
    eps = 1e-6

    def L_inst(ld_v):
        u = (ld_v * ld_v) / 8.0
        th4 = math.acos((1.0 + u) / (3.0 - u))
        eps_t = 2.0 * math.pi - 5.0 * th4
        s_trap = 720.0 * l * math.sqrt(1.0 - u) * eps_t
        s_tri = -1200.0 * math.sqrt(3.0) * l * ld_v * math.atanh(ld_v / (2.0 * math.sqrt(6.0)))
        s_lam = -Lambda * VOL_600_COEFF * (l ** 3)
        return (s_trap + s_tri + s_lam) / (8.0 * math.pi * G)

    L_val = L_inst(ld)
    dL_dld = (L_inst(ld + eps) - L_inst(ld - eps)) / (2.0 * eps)
    return -(ld * dL_dld - L_val)


def run_600cell_bounce(Lambda_ds=0.75, G=1.0):
    """Discrete 4D Lorentzian 600-cell Regge de Sitter bounce comparison."""
    H_cont = math.sqrt(Lambda_ds / 3.0)
    a_min_cont = 1.0 / H_cont
    l_throat = brentq(lambda l: regge_600_hamiltonian(l, 0.0, Lambda_ds, G), 0.5, 3.0, xtol=1e-13)
    l0 = 1.60 * l_throat
    ld0 = brentq(lambda ld: regge_600_hamiltonian(l0, ld, Lambda_ds, G), -2.50, -0.01, xtol=1e-13)
    dt = 0.04
    # Second-order exact start conserving H_Regge = 0
    l1 = brentq(
        lambda l1_t: regge_600_hamiltonian(0.5 * (l0 + l1_t), (l1_t - l0) / dt, Lambda_ds, G),
        l0 + 1.15 * ld0 * dt - 0.02 * dt,
        min(l0 - 1e-6, l0 + 0.85 * ld0 * dt + 0.02 * dt),
        xtol=1e-13,
    )
    t_h, l_h = [0.0, dt], [l0, l1]
    eps_fd = 1e-7
    for step in range(1, 160):
        lm, lc = l_h[-2], l_h[-1]
        dS_prev = (
            regge_600_slice_action(lm, lc + eps_fd, dt, Lambda_ds, G)
            - regge_600_slice_action(lm, lc - eps_fd, dt, Lambda_ds, G)
        ) / (2.0 * eps_fd)

        def del_eq(ln):
            if ln <= 1e-3 or abs(ln - lc) / dt >= 2.75:
                return float("nan")
            dS_next = (
                regge_600_slice_action(lc + eps_fd, ln, dt, Lambda_ds, G)
                - regge_600_slice_action(lc - eps_fd, ln, dt, Lambda_ds, G)
            ) / (2.0 * eps_fd)
            return dS_prev + dS_next

        l_ext = 2.0 * lc - lm
        span = max(0.05 * dt, 0.25 * abs(lc - lm) + 0.02 * dt)
        a_b, b_b = max(1e-3, l_ext - span), min(lc + 2.7 * dt, l_ext + span)
        l_new = brentq(del_eq, a_b, b_b, xtol=1e-13)
        t_h.append((step + 1) * dt)
        l_h.append(l_new)

    t_arr = np.array(t_h)
    l_arr = np.array(l_h)
    a_arr = ALPHA_600 * l_arr
    V_arr = VOL_600_COEFF * (l_arr ** 3)
    idx_min = int(np.argmin(a_arr))
    a_min_reg = float(a_arr[idx_min])
    t_b_reg = float(t_arr[idx_min])
    post = (t_arr > t_b_reg + 0.5) & (a_arr > 1.02 * a_min_reg)
    H_fit = float(np.polyfit(t_arr[post] - t_b_reg, np.arccosh(a_arr[post] / a_min_reg), 1)[0])
    return {
        "Lambda": Lambda_ds,
        "N_tet_fixed": 600,
        "a_min_regge": a_min_reg,
        "a_min_cont": a_min_cont,
        "V_min_regge": float(V_arr[idx_min]),
        "H_regge_fit": H_fit,
        "H_cont": H_cont,
        "H_ratio": H_fit / H_cont,
        "t_bounce_regge": t_b_reg,
    }


def integrate_gft_condensate(m_j, V_j, Q, lam5=0.0, mu6=0.0, E_target=0.0,
                             rho_start=None, tau_span=(-6.0, 6.0), start_contracting=True,
                             rho_stop_max=1e6):
    """
    Integrate the EXACT isotropic single-spin GFT condensate complex Gross-Pitaevskii ODE:
      phi''(tau) - m_j^2 phi(tau) + lam5 * |phi|^3 phi + mu6 * |phi|^4 phi = 0
    with conserved relational clock momentum:
      Q = Im(conj(phi) * phi') = rho^2 * theta'
    and conserved condensate energy:
      E_cond = |phi'|^2 - m_j^2 |phi|^2 + (2 lam5 / 5) |phi|^5 + (mu6 / 3) |phi|^6,
    simultaneously integrating proper time t'(tau) = V(tau) / |Q| = V_j * |phi|^2 / |Q|!
    """
    # Compute exact bounce radius rho_min where (rho')^2 = m_j^2 rho^2 + E - Q^2/rho^2 - (2/5)lam5 rho^5 - (1/3)mu6 rho^6 = 0
    def rdot_sq(r):
        return m_j * m_j * r * r + E_target - (Q * Q) / (r * r) - 0.4 * lam5 * (r ** 5) - (mu6 / 3.0) * (r ** 6)

    # Bracket rho_min near sqrt(|Q|/m_j)
    r_free = math.sqrt(abs(Q) / m_j)
    r_lo = 0.05 * r_free
    while rdot_sq(r_lo) >= 0.0:
        r_lo *= 0.5
    r_hi = r_free
    while rdot_sq(r_hi) <= 0.0:
        r_hi *= 1.2
    rho_min_exact = brentq(rdot_sq, r_lo, r_hi, xtol=1e-14)
    V_min_exact = V_j * rho_min_exact * rho_min_exact

    if rho_start is None:
        rho_start = 4.0 * rho_min_exact
    rd0_sq = rdot_sq(rho_start)
    assert rd0_sq > 0.0
    rd0 = -math.sqrt(rd0_sq) if start_contracting else +math.sqrt(rd0_sq)
    th0 = 0.0
    thd0 = Q / (rho_start * rho_start)
    # State vector y = [Re(phi), Im(phi), Re(phi'), Im(phi'), t_proper]
    phi0 = rho_start * np.exp(1j * th0)
    phid0 = (rd0 + 1j * rho_start * thd0) * np.exp(1j * th0)
    y0 = np.array([phi0.real, phi0.imag, phid0.real, phid0.imag, 0.0], dtype=np.float64)

    def rhs(tau, y):
        pr, pi, vr, vi, _ = y
        r2 = pr * pr + pi * pi
        r = math.sqrt(r2)
        coeff = m_j * m_j - lam5 * (r2 * r) - mu6 * (r2 * r2)
        ar = coeff * pr
        ai = coeff * pi
        dt_dtau = (V_j * r2) / abs(Q)
        return np.array([vr, vi, ar, ai, dt_dtau], dtype=np.float64)

    def stop_max_rho(tau, y):
        return rho_stop_max - math.sqrt(y[0] * y[0] + y[1] * y[1])

    stop_max_rho.terminal = True
    stop_max_rho.direction = -1

    def ev_bounce_min(tau, y):
        return y[0] * y[2] + y[1] * y[3]

    ev_bounce_min.terminal = False
    ev_bounce_min.direction = +1

    def ev_turn_max(tau, y):
        return y[0] * y[2] + y[1] * y[3]

    ev_turn_max.terminal = False
    ev_turn_max.direction = -1

    sol = solve_ivp(
        rhs, tau_span, y0, method="DOP853", rtol=1e-13, atol=1e-15,
        events=[stop_max_rho, ev_bounce_min, ev_turn_max], dense_output=False, max_step=0.02
    )
    tau = sol.t
    pr, pi, vr, vi, t_prop = sol.y
    r2 = pr * pr + pi * pi
    r = np.sqrt(r2)
    V = V_j * r2
    V_dot_tau = 2.0 * V_j * (pr * vr + pi * vi)
    Q_hist = pr * vi - pi * vr
    E_kin = vr * vr + vi * vi
    E_pot = m_j * m_j * r2
    E_hist = E_kin - E_pot + 0.4 * lam5 * (r ** 5) + (mu6 / 3.0) * (r ** 6)
    E_scale = np.maximum(E_kin + E_pot + 0.4 * abs(lam5) * (r ** 5) + (abs(mu6) / 3.0) * (r ** 6), 1.0)
    H_prop = (abs(Q) / (3.0 * V)) * (V_dot_tau / V)  # exact proper-time Hubble H = (1/3V) dV/dt!

    V_mins_ev = [float(V_j * (y_e[0] ** 2 + y_e[1] ** 2)) for y_e in sol.y_events[1]]
    V_maxs_ev = [float(V_j * (y_e[0] ** 2 + y_e[1] ** 2)) for y_e in sol.y_events[2]]

    return {
        "tau": tau,
        "t_prop": t_prop,
        "V": V,
        "V_dot_tau": V_dot_tau,
        "H_prop": H_prop,
        "Q_hist": Q_hist,
        "E_hist": E_hist,
        "rho_min_exact": rho_min_exact,
        "V_min_exact": V_min_exact,
        "V_min_event": V_mins_ev[0] if V_mins_ev else float(np.min(V)),
        "V_max_event": V_maxs_ev[0] if V_maxs_ev else float(np.max(V)),
        "Q_drift": float(np.max(np.abs(Q_hist - Q)) / abs(Q)),
        "E_drift": float(np.max(np.abs(E_hist - E_target))),
        "E_rel_drift": float(np.max(np.abs(E_hist - E_target) / E_scale)),
    }


def run_part4(V_j_from_part1):
    res = {}
    G = 1.0
    m_j = math.sqrt(3.0 * math.pi * G)  # Exact continuum GR matching: 4 m_j^2 === 12 pi G!
    V_j = float(V_j_from_part1)          # Exact j=4 coherent quantum tetrahedron volume from Part 1!
    Q = 50.0                             # Conserved relational massless scalar clock momentum
    rho_c_GFT = (3.0 * math.pi * G) / (2.0 * V_j * V_j)  # Universal Planck critical density!

    # 4A: Free GFT Condensate (lambda = 0, Lambda = 0, E_cond = 0)
    # Exact analytic bounce solution: V(tau) = V_min * cosh(2 m_j (tau - tau_b))
    # Start at rho_start = 100 * rho_min contracting -> bounce -> expand to V/V_min > 1e7!
    r_min_4a = math.sqrt(abs(Q) / m_j)
    V_min_4a = V_j * r_min_4a * r_min_4a
    tau_half = math.acosh(100.0 * 100.0) / (2.0 * m_j)  # ~1.61 in tau units -> start at tau=0, bounce at tau_b = tau_half
    out_4a = integrate_gft_condensate(
        m_j, V_j, Q, lam5=0.0, mu6=0.0, E_target=0.0,
        rho_start=100.0 * r_min_4a, tau_span=(0.0, 2.5 * tau_half), start_contracting=True, rho_stop_max=1e7
    )
    tau_a, V_a, Vp_a, H_a = out_4a["tau"], out_4a["V"], out_4a["V_dot_tau"], out_4a["H_prop"]
    idx_b = int(np.argmin(V_a))
    V_min_num = out_4a["V_min_event"]
    tau_b_exact = tau_half
    V_analytic = V_min_4a * np.cosh(2.0 * m_j * (tau_a - tau_b_exact))
    max_analytic_rel_err = float(np.max(np.abs(V_a - V_analytic) / V_analytic))
    # Classical GR asymptotic check at final point (V >> V_min):
    Vp_over_V_sq_end = float((Vp_a[-1] / V_a[-1]) ** 2)
    GR_target = 12.0 * math.pi * G
    GR_rel_err = abs(Vp_over_V_sq_end - GR_target) / GR_target
    rho_clock_end = (Q * Q) / (2.0 * V_a[-1] ** 2)
    H2_GR_end = (8.0 * math.pi * G / 3.0) * rho_clock_end
    H2_rel_err = abs((H_a[-1] ** 2) - H2_GR_end) / H2_GR_end
    # Verify exact LQC-form bounce identity at mid-bounce (V ~ 2 V_min)
    rho_clock_all = (Q * Q) / (2.0 * V_a ** 2)
    lqc_rhs = (8.0 * math.pi * G / 3.0) * rho_clock_all * (1.0 - rho_clock_all / rho_c_GFT)
    max_lqc_err = float(np.max(np.abs(H_a ** 2 - lqc_rhs)) / max(float(np.max(H_a ** 2)), 1e-18))

    assert out_4a["Q_drift"] < 1e-12 and max_analytic_rel_err < 1e-11 and GR_rel_err < 1e-12
    res["4A_free_GFT_quantum_bounce"] = {
        "G_Newton": G,
        "m_j_exact_sqrt_3piG": m_j,
        "V_j_from_Part1_j4": V_j,
        "Q_clock_momentum": Q,
        "N_tet_at_bounce": r_min_4a ** 2,
        "V_min_exact": V_min_4a,
        "V_min_numerical": V_min_num,
        "V_min_rel_err": abs(V_min_num - V_min_4a) / V_min_4a,
        "rho_c_GFT_exact": rho_c_GFT,
        "max_analytic_cosh_rel_err": max_analytic_rel_err,
        "Q_conservation_drift": out_4a["Q_drift"],
        "E_conservation_abs_drift": out_4a["E_drift"],
        "E_conservation_rel_drift": out_4a["E_rel_drift"],
        "V_end_over_V_min": float(V_a[-1] / V_min_4a),
        "asymptotic_Vp_over_V_sq": Vp_over_V_sq_end,
        "classical_GR_12piG": GR_target,
        "classical_GR_Friedmann_rel_err": GR_rel_err,
        "classical_GR_H2_rel_err": H2_rel_err,
        "exact_LQC_bounce_identity_max_rel_err": max_lqc_err,
    }

    # 4B: 5-Valent Simplicial GFT Interaction (2 lambda / 5) |phi|^5
    #   (i) Repulsive lambda > 0: eternally cyclic non-singular bounce + turnaround!
    lam_pos = 1e-4
    r_max_cyc = brentq(
        lambda r: m_j * m_j * r * r - (Q * Q) / (r * r) - 0.4 * lam_pos * (r ** 5),
        2.0 * r_min_4a, 200.0 * r_min_4a, xtol=1e-14
    )
    out_4b_pos = integrate_gft_condensate(
        m_j, V_j, Q, lam5=lam_pos, mu6=0.0, E_target=0.0,
        rho_start=3.0 * r_min_4a, tau_span=(0.0, 4.0), start_contracting=True
    )
    V_cyc = out_4b_pos["V"]
    # Verify exact cyclic turning-point events [V_min_exact, V_max_exact] to < 1e-11!
    V_max_exact = V_j * r_max_cyc * r_max_cyc
    assert out_4b_pos["Q_drift"] < 1e-12
    assert abs(out_4b_pos["V_min_event"] - out_4b_pos["V_min_exact"]) / out_4b_pos["V_min_exact"] < 1e-11
    assert abs(out_4b_pos["V_max_event"] - V_max_exact) / V_max_exact < 1e-11

    #   (ii) Attractive lambda < 0: quantum bounce -> scalar GR -> accelerating w_eff = -1/2 phase!
    lam_neg = -1e-4
    out_4b_neg = integrate_gft_condensate(
        m_j, V_j, Q, lam5=lam_neg, mu6=0.0, E_target=0.0,
        rho_start=4.0 * r_min_4a, tau_span=(0.0, 2.0), start_contracting=True, rho_stop_max=500.0
    )
    V_neg, H_neg = out_4b_neg["V"], out_4b_neg["H_prop"]
    # Measure effective equation of state w_eff at late volume from d ln(H^2) / d ln(V) = -(1 + w_eff)!
    w_eff_late = -1.0 - float(
        np.polyfit(np.log(V_neg[-20:]), np.log(H_neg[-20:] ** 2), 1)[0]
    )
    res["4B_simplicial_5valent_interaction"] = {
        "repulsive_cyclic_lambda_pos": {
            "lambda5": lam_pos,
            "V_min_exact": out_4b_pos["V_min_exact"],
            "V_min_num": out_4b_pos["V_min_event"],
            "V_max_exact": V_max_exact,
            "V_max_num": out_4b_pos["V_max_event"],
            "Q_drift": out_4b_pos["Q_drift"],
            "E_drift": out_4b_pos["E_drift"],
        },
        "attractive_accelerating_lambda_neg": {
            "lambda5": lam_neg,
            "V_min_exact": out_4b_neg["V_min_exact"],
            "V_min_num": out_4b_neg["V_min_event"],
            "V_final": float(V_neg[-1]),
            "w_eff_measured_late": w_eff_late,
            "w_eff_exact_theory": -0.5,
            "Q_drift": out_4b_neg["Q_drift"],
        },
    }

    # 4C: Unified GFT Quantum Bounce + Positive Cosmological Constant Lambda = 0.75
    #     matching the simplicial 600-cell de Sitter H = sqrt(Lambda/3) = 0.50!
    # Recall: in (V'/V)^2 = 4 m_j^2 - 4 V_j^2 Q^2 / V^2 - (4 mu6 / (3 V_j^2)) V^2,
    # matching +3 Lambda / Q^2 * V^2 requires mu6 = -9 Lambda V_j^2 / (4 Q^2)!
    Lambda_ds = 0.75
    H_dS_exact = math.sqrt(Lambda_ds / 3.0)  # = 0.50!
    mu6_dS = -(9.0 * Lambda_ds * V_j * V_j) / (4.0 * Q * Q)
    # Choose Q = 50, V_j ~ 3.5 -> V_min ~ 58, so V_dS_crossover where 3 Lambda V^2 / Q^2 = 12 pi G is V_x ~ 204 > V_min!
    # Actually let us pick Q = 500 so V_min ~ 580 and V_x = sqrt(4 pi G / Lambda) * Q ~ 2046 >> V_min, giving a wide
    # classical massless-scalar GR plateau between the Planck bounce and late-time de Sitter inflation!
    Q_uni = 500.0
    mu6_uni = -(9.0 * Lambda_ds * V_j * V_j) / (4.0 * Q_uni * Q_uni)
    r_min_uni = math.sqrt(abs(Q_uni) / m_j)
    out_4c = integrate_gft_condensate(
        m_j, V_j, Q_uni, lam5=0.0, mu6=mu6_uni, E_target=0.0,
        rho_start=12.0 * r_min_uni, tau_span=(0.0, 3.0), start_contracting=True, rho_stop_max=1e4
    )
    V_c, H_c, t_c, tau_c = out_4c["V"], out_4c["H_prop"], out_4c["t_prop"], out_4c["tau"]
    idx_bc = int(np.argmin(V_c))
    # Verify late-time de Sitter Hubble H(t) -> sqrt(Lambda/3) = 0.500000!
    H_late_end = float(H_c[-1])
    # Also fit exponential slope d ln(V^(1/3)) / dt on last 30 points in proper time t!
    H_exp_fit = float(np.polyfit(t_c[-30:], np.log(V_c[-30:]) / 3.0, 1)[0])
    assert abs(H_late_end - H_dS_exact) / H_dS_exact < 1e-6
    assert abs(H_exp_fit - H_dS_exact) / H_dS_exact < 1e-6

    # Compare directly with the discrete 4D Lorentzian 600-cell Regge de Sitter bounce!
    b600 = run_600cell_bounce(Lambda_ds=Lambda_ds, G=G)

    res["4C_unified_GFT_bounce_plus_deSitter"] = {
        "Lambda": Lambda_ds,
        "mu6_coupling": mu6_uni,
        "Q_clock": Q_uni,
        "V_min_quantum_bounce": out_4c["V_min_event"],
        "V_min_exact": out_4c["V_min_exact"],
        "N_tet_at_bounce": float(out_4c["V_min_event"] / V_j),
        "V_final": float(V_c[-1]),
        "proper_time_elapsed_post_bounce": float(t_c[-1] - t_c[idx_bc]),
        "relational_tau_elapsed_post_bounce": float(tau_c[-1] - tau_c[idx_bc]),
        "H_dS_exact": H_dS_exact,
        "H_late_measured": H_late_end,
        "H_proper_time_exp_fit": H_exp_fit,
        "H_late_rel_err": abs(H_late_end - H_dS_exact) / H_dS_exact,
        "Q_drift": out_4c["Q_drift"],
    }
    res["4D_600cell_Regge_bounce_comparison"] = b600
    return res


def main():
    t0 = time.time()
    print("=" * 112)
    print("VERIFICATION 1: SU(2) FOUR-SPHERE QUANTUM TETRAHEDRON -> 4D SPIN FOAMS -> GFT CONDENSATE BOUNCE")
    print("=" * 112)

    # ---------------- PART 1 ----------------
    t1 = time.time()
    p1 = run_part1()
    print(f"\n[PART 1] Four Quantum 2-Spheres Closing into a Rigid Classical Tetrahedron [{time.time()-t1:.2f}s]")
    print("-" * 112)
    print("  [1.0] Explicit Full Tensor-Product Cross-Check (Gauss closure, Q_hat, V_hat, all 6 dihedrals):")
    for c in p1["explicit_tensor_crosschecks"]:
        print(f"    {c['label']:<18} (dim {c['full_dim']:4d} -> Inv {c['intertwiner_dim']:2d}) | "
              f"||sum J||={c['gauss_closure_err']:.1e} | V_err={c['V_mean_err']:.1e} | "
              f"Q_err={c['Q_signed_err']:.1e} | max_dih_err={c['max_dih_mean_err']:.1e}")

    print("\n  [1A] Regular Equilateral Livine-Speziale Coherent Tetrahedron (j = 1..32):")
    print(f"    {'j':>3} | {'dim':>3} | {'<cos th_int>':>12} | {'<Ja.Jb>/j(j+1)':>14} | {'sig(cos)':>9} | {'sqrt(j)*sig':>11} | "
          f"{'<V>/V_cl':>8} | {'sig(V)/<V>':>10} | {'sqrt(j)*sV/V':>12} | {'<Q>/Q_cl':>8}")
    print("    " + "-" * 107)
    for r in p1["1A_regular_tetrahedron_sweep"]:
        print(f"    {r['j']:3d} | {r['dim_H_tet']:3d} | {r['mean_cos_theta_int']:+12.8f} | {r['mean_JaJb_over_j_jp1']:+14.8f} | "
              f"{r['sigma_cos_theta']:9.5f} | {r['sqrt_j_times_sigma_cos']:11.5f} | {r['V_ratio_casimir']:8.5f} | "
              f"{r['V_rel_std']:10.5f} | {r['sqrt_j_times_V_rel_std']:12.5f} | {r['Q_ratio_casimir']:8.5f}")
    exp1 = p1["1A_rigidity_scaling_exponents"]
    print(f"    Rigidity sharpening slopes (j=4..32): sigma(cos th) ~ j^{exp1['sigma_cos_theta_slope_vs_j']:+.4f} (-> -0.5000), "
          f"sigma(V)/<V> ~ j^{exp1['sigma_V_over_V_slope_vs_j']:+.4f} (super-sharp ~ j^-1.5 at grad(V)=0 maximum!)")

    print("\n  [1B] Deformed Asymmetric Quantum Tetrahedron (spins s*(4,5,6,7), Minkowski closure err = "
          f"{p1['1B_deformed_asymmetric_tetrahedron']['minkowski_closure_err']:.1e}):")
    for r in p1["1B_deformed_asymmetric_tetrahedron"]["sweep"]:
        print(f"    s={r['scale']:3.1f} spins={r['spins']} (dim={r['dim_H_tet']:2d}) | max|<cos>-cl|={r['max_cos_theta_err_all6']:.5f} | "
              f"mean_sig(cos)={r['mean_sigma_cos_all6']:.5f} (sqrt(s)*sig={r['sqrt_scale_times_sigma_cos']:.4f}) | "
              f"<V>/V_cl={r['V_ratio_casimir']:.5f} | sig(V)/<V>={r['V_rel_std']:.5f}")

    print("\n  [1C] Exact 4-Face-Area + 2-Dihedral-Angle <-> 6-Edge-Length Inversion (Zero Floppy Modes):")
    for r in p1["1C_4area_2angle_to_6edge_duality"]:
        print(f"    {r['case']:<18} | area_err={r['max_area_roundtrip_err']:.1e} | dih_err={r['max_all6_dihedral_roundtrip_err']:.1e} | "
              f"vol_err={r['vol_roundtrip_err']:.1e} | |det J|={r['jacobian_det_abs']:.3e} | min_sv={r['jacobian_min_singular_val']:.3e} | floppy={r['floppy_modes']}")

    # ---------------- PART 2 ----------------
    t2 = time.time()
    p2 = run_part2()
    print(f"\n[PART 2] Gluing Quantum Tetrahedra & Kostant-Steinberg Area-Law Audit [{time.time()-t2:.2f}s]")
    print("-" * 112)
    print("  [2A] Standard LQG Single-Link Glued Tetrahedra (explicit reduced density matrix):")
    for r in p2["2A_explicit_glued_LQG_single_link"]:
        print(f"    j_*={r['j_star']:3.1f} (Nc={r['Nc']:2d}) | Schmidt rank={r['schmidt_rank']:2d} | "
              f"S_LQG={r['S_LQG_measured']:.10f} == ln(Nc) (err={r['abs_err']:.1e}, cut_mix_err={r['cut_leg_maximally_mixed_err']:.1e})")

    print("\n  [2B] Graded Quantum 2-Sphere Face: Exact Clifford S(su(Nc)) -> R_rho(SU(Nc)) Singlet Gluing:")
    for r in p2["2B_kostant_steinberg_exact_Nc234"]:
        print(f"    Nc={r['Nc']} (j={r['j_face']:3.1f}, dim S={r['dim_clifford']:3d}, dim R_rho={r['dim_R_rho']:2d}) | "
              f"comm={r['commutator_err']:.1e}, C2={r['casimir_err']:.1e}, D_K^2={r['DK_sq_err']:.1e}, [D_K,Ta]={r['DK_comm_Ta_err']:.1e} | "
              f"singlet_err={r['singlet_invariance_err']:.1e} | S_shell={r['S_shelf_von_neumann']:.8f} == (ln2/2)Nc(Nc-1)")

    print("\n  [2C] CRITICAL SCALING AUDIT: LQG (A ~ j) vs Fuzzy-S^2 (A = a_pix Nc^2 ~ j^2):")
    print(f"    {'j':>4} | {'Nc':>3} | {'S_LQG=lnNc':>10} | {'S_Kostant':>11} | {'S_BH(fuzzy)':>11} | {'S_K/S_BH(fuz)':>13} | "
          f"{'S_LQG/A_LQG':>11} | {'S_K/A_LQG':>11}")
    print("    " + "-" * 96)
    for r in p2["2C_entropy_vs_area_scaling_table"]:
        print(f"    {r['j']:4.1f} | {r['Nc']:3d} | {r['S_LQG_ln_Nc']:10.5f} | {r['S_Kostant_shelf']:11.4f} | {r['S_BH_fuzzy_target']:11.4f} | "
              f"{r['S_shelf_over_S_BH_fuzzy']:13.6f} | {r['S_LQG_over_A_lqg']:11.5f} | {r['S_Kostant_over_A_lqg']:11.4f}")

    qobs = p2["2D_quadratic_closure_obstruction_audit"]
    print(f"\n  [2D] ADVERSARIAL OBSTRUCTION: Quadratic Closure C_quad = sum_f |J_f| J_f on Equal vs Unequal Spins:")
    print(f"    Linear-to-quadratic Minkowski defect on (4,5,6,7): ||sum j(j+1) n_f|| / sum j(j+1) = {100*qobs['linear_to_quadratic_closure_defect_4567']:.2f}%")
    for r in qobs["operator_second_class_tests"]:
        print(f"    {r['label']:<20} (dim={r['full_dim']:4d}) | min eig(C_quad^2)={r['min_eig_Cquad_sq']:10.5f} "
              f"(norm={r['min_eig_normalized']:.4e}) | ker_dim={r['exact_kernel_dim']:2d} (V_max_ker={r['max_V_in_kernel']:.4f}) | Lie_defect={100*r['lie_closure_rel_defect']:5.2f}%")
    print("    Weak (coherent-state) quadratic closure on unequal s*(4,5,6,7) [<C_quad> === 0, RMS ~ 1/sqrt(s)]:")
    for r in qobs["weak_coherent_quadratic_closure"]:
        print(f"      s={r['scale']:4.1f} | |<C_quad>|={r['mean_Cquad_norm']:.1e} | rel_RMS={r['rel_rms_Cquad']:.5f} | sqrt(s)*rel_RMS={r['sqrt_scale_times_rel_rms']:.5f}")

    # ---------------- PART 3 ----------------
    t3 = time.time()
    p3 = run_part3()
    print(f"\n[PART 3] Exact 4D Ooguri / BF {{15j}} vs Simplicity Constraints (BC & EPRL) [{time.time()-t3:.2f}s]")
    print("-" * 112)
    print("  [3A] Exact SU(2) 4-Simplex BF {15j} Verification (5-{6j} star-cycle vs brute K_5 & {10j}_BC orthogonality):")
    for r in p3["3A_exact_BF_15j_verification"]:
        print(f"    j={r['j']:3.1f} ({r['n_intertwiner_tuples']:4d} tuples) | brute_vs_5x6j={r['max_brute_vs_5x6j_err']:.1e} | "
              f"S5_sym={r['max_cyclic_S5_sym_err']:.1e} | sum|15j|^2={r['sum_sq_15j']:.10f} === BC_10j (err={r['orthogonality_vs_BC_err']:.1e})")

    bc_d = p3["3B_unpeaked_BC_10j_degenerate_dominance"]
    print(f"\n  [3B] Unpeaked Barrett-Crane {{10j}}_BC(j) (STRICTLY POSITIVE, degenerate slope = {bc_d['large_j_power_law_exponent']:.3f} vs -2.000!):")
    for r in bc_d["rows"]:
        if r["j"] in (1, 2, 4, 6, 8, 10, 12):
            mc_str = f" | MC={r['MC_estimate']:.5f}+/-{r['MC_se']:.5f} (z={r['MC_z_score']:.2f})" if "MC_estimate" in r else ""
            print(f"    j={r['j']:2d} | BC_10j={r['BC_10j_exact']:.8e} | j^2*BC_10j={r['j2_times_BC_10j']:.6f}{mc_str}")

    c3 = p3["3C_coherent_SU2_4simplex_Regge_saddle"]
    h3 = c3["exact_12x12_hessian"]
    f3 = c3["fitted_asymptotics_j6_to_16"]
    print(f"\n  [3C] Coherent Livine-Speziale SU(2) 4-Simplex Vertex A_v(j) vs ZERO-PARAM Analytic 12x12 Hessian Saddle:")
    print(f"    Analytic Hessian: |grad|={h3['grad_norm_L']:.1e}, 2|coeff|={h3['saddle_prefactor_2_abs_coeff']:.7f}, phi_H={h3['hessian_phase_phi_H']:+.6f} rad")
    print(f"    Fitted from exact j=6..16: C0_fit={f3['C0_fit']:.7f} (err={100*f3['C0_rel_err']:.2f}%), "
          f"theta_4D={f3['theta_4D_recovered']:.7f} vs arccos(1/4)={c3['theta_4D_exact_arccos_1_4']:.7f} (err={100*f3['theta_4D_rel_err']:.4f}%)")
    print("    Haar SU(2)^4 MC cross-check:")
    for r in c3["MC_crosschecks"]:
        print(f"      j={r['j']:3.1f} | Exact={r['exact_re']:+.6e}{r['exact_im']:+.6e}i | MC={r['mc_re']:+.6e}{r['mc_im']:+.6e}i (z={r['z_score']:.2f})")
    print("    Exact j=2..16 (selected) vs ZERO-PARAM Saddle ~ j^-6 cos(10 j arccos(1/4) - phi_H):")
    for r in c3["scan_j1_to_16"]:
        if r["j"] in (2, 4, 6, 8, 10, 11, 12, 14, 15, 16):
            print(f"      j={r['j']:2d} | Im_res={r['A_sym_imag_residual']:.1e} | j^6*A_sym={r['j6_A_sym']:+.6f} | "
                  f"Saddle={r['j6_saddle_zero_param']:+.6f} | ratio={r['ratio_exact_over_saddle']:.4f}")

    s3d = p3["3D_simplicity_constrained_Spin4_BC_vs_EPRL"]
    print("\n  [3D] Simplicity-Constrained Spin(4) = SU(2)_L x SU(2)_R: Coherent BC (gamma=0) vs Euclidean EPRL (gamma=1/3):")
    print("    Euclidean EPRL (gamma=1/3, j_L=k, j_R=2k, j=3k) = cos(10*gamma*j*th4) [Regge] + cos(10*j*th4 - 2*phi_H) [BF]:")
    for r in s3d["coherent_EPRL_gamma_1_3"]:
        print(f"      k={r['k']} (j={r['j_tot']:2d}: jL={r['jL']}, jR={r['jR']:2d}) | Exact_scaled={r['scaled_A_EPRL']:+.5f} | "
              f"Saddle={r['saddle_cos_gammaS_plus_cosS']:+.5f} (Regge={r['regge_cos_gammaS']:+.4f}, BF={r['topo_cos_S']:+.4f}) | ratio={r['ratio_exact_over_saddle']:.4f}")

    # ---------------- PART 4 ----------------
    t4 = time.time()
    V_j4 = next(r["V_mean"] for r in p1["1A_regular_tetrahedron_sweep"] if r["j"] == 4)
    p4 = run_part4(V_j4)
    print(f"\n[PART 4] GFT 4-Tensor Condensate Cosmology vs the simplicial 600-Cell Regge Bounce [{time.time()-t4:.2f}s]")
    print("-" * 112)
    r4a = p4["4A_free_GFT_quantum_bounce"]
    print(f"  [4A] Free GFT Condensate (j=4, V_j={r4a['V_j_from_Part1_j4']:.5f}, Q={r4a['Q_clock_momentum']:.1f}, m_j=sqrt(3piG)={r4a['m_j_exact_sqrt_3piG']:.5f}):")
    print(f"    Quantum bounce at V_min = {r4a['V_min_numerical']:.6f} (exact {r4a['V_min_exact']:.6f}, rel_err={r4a['V_min_rel_err']:.2e}, N_tet={r4a['N_tet_at_bounce']:.2f})")
    print(f"    Critical density rho_c^GFT = {r4a['rho_c_GFT_exact']:.6f} | Analytic cosh max rel err = {r4a['max_analytic_cosh_rel_err']:.2e}")
    print(f"    Conservation: Q_drift={r4a['Q_conservation_drift']:.2e}, E_rel_drift={r4a['E_conservation_rel_drift']:.2e} | LQC identity err={r4a['exact_LQC_bounce_identity_max_rel_err']:.2e}")
    print(f"    Classical GR recovery at V/V_min={r4a['V_end_over_V_min']:.2e}: (V'/V)^2={r4a['asymptotic_Vp_over_V_sq']:.12f} vs 12piG={r4a['classical_GR_12piG']:.12f} (rel_err={r4a['classical_GR_Friedmann_rel_err']:.2e})")

    r4b = p4["4B_simplicial_5valent_interaction"]
    print("\n  [4B] 5-Valent Simplicial Interaction (2 lambda / 5) |phi|^5:")
    cyc = r4b["repulsive_cyclic_lambda_pos"]
    acc = r4b["attractive_accelerating_lambda_neg"]
    print(f"    Repulsive (lam=+1e-4): CYCLIC bounce V_min={cyc['V_min_num']:.4f} <-> turnaround V_max={cyc['V_max_num']:.4f} (exact {cyc['V_max_exact']:.4f}, Q_drift={cyc['Q_drift']:.1e})")
    print(f"    Attractive (lam=-1e-4): bounce V_min={acc['V_min_num']:.4f} -> late acceleration w_eff={acc['w_eff_measured_late']:+.5f} (exact -0.50000)")

    r4c = p4["4C_unified_GFT_bounce_plus_deSitter"]
    r4d = p4["4D_600cell_Regge_bounce_comparison"]
    print("\n  [4C/4D] Unified GFT Bounce + de Sitter (Lambda=0.75) vs the simplicial 600-Cell Regge Bounce:")
    print(f"    GFT (Lambda=0.75, Q={r4c['Q_clock']:.0f}): Quantum bounce V_min={r4c['V_min_quantum_bounce']:.3f} (N_tet={r4c['N_tet_at_bounce']:.1f}) -> "
          f"H_late={r4c['H_late_measured']:.7f} (exp fit {r4c['H_proper_time_exp_fit']:.7f}, exact {r4c['H_dS_exact']:.7f}, rel_err={r4c['H_late_rel_err']:.2e})")
    print(f"    simplicial 600-Cell (Lambda=0.75, N_tet=600 fixed): Classical curvature throat a_min={r4d['a_min_regge']:.5f} (cont {r4d['a_min_cont']:.5f}, V_min={r4d['V_min_regge']:.3f}) -> "
          f"H_Regge={r4d['H_regge_fit']:.5f} (exact {r4d['H_cont']:.5f}, ratio={r4d['H_ratio']:.5f})")

    out = {
        "part1_four_sphere_quantum_tetrahedron": p1,
        "part2_gluing_and_kostant_area_law_audit": p2,
        "part3_4d_bf_15j_vs_bc_and_eprl": p3,
        "part4_gft_condensate_vs_600cell_bounce": p4,
        "runtime_sec": time.time() - t0,
    }
    out_path = os.path.join(OUT_DIR, "quantum_tetrahedron_and_bounce_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}  (total runtime {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
