#!/usr/bin/env python3
r"""
verify_jhalf_spinfoam.py
================================================================================
Self-contained first-principles verification suite for:
  "Volume-Driven Ferromagnetic Alignment and Graviton Mass Suppression
   in Spin-1/2 Causal 4-Simplex Models"
  (Dillon Berger)

Verifies every analytical identity and numerical benchmark from scratch
(zero external repository imports; standard NumPy only):

  PART 1 (Section 2): Minimal j = 1/2 Horizon Ensembles & Random-Walk Obstruction
    - Exact LQG black-hole entropy benchmarks (ABCK, Dreyer, Meissner/DL,
      Ghosh-Mitra/ENP in Casimir and Weyl spectra) vs minimal j = 1/2
      horizon area-entropy lock gamma_0 = ln(2)/(2 pi) = 0.110318.
    - Exact area-entropy overcounting S_single(J)/S_BH(J) = 2J for the
      Kostant exterior-algebra face-shell model d_rho(j) = 2^{j(2j+1)} across
      all Table 1b rows (j = 1/2, 1, 3/2, 9/2, 39/2, 199/2; exact K=8 singlet
      loop weight 2^{-135} = 2.30e-41 at j = 9/2), unbounded grand-canonical
      divergence witness, and 4D Dehn-Sommerville entropic shifts
      Delta kappa_0^DS(j) = 2j(2j+1) ln 2 against the 4D CDT phase diagram.
    - Standard spin-only LQG horizon ensemble random-walk check (Meissner/DL
      gamma_M = 0.2375 and Ghosh-Mitra/ENP gamma_ENP = 0.2741, WITHOUT Kostant
      face shells): confirms p(j=1/2) = 54.9% / 45.0% and N^{0.51} random-walk
      collapse independently of the Kostant shell model.
    - Exact Schur-Weyl decomposition of (C^2)^{\otimes N} (N = 1..64):
      unbiased (beta = 0) and singlet-glued random-walk collapse (~ N^{0.51},
      A/A_coh = 0.139 at N = 64) vs single-face Curie-Weiss threshold K_c = 2.0.

  PART 2 (Section 3): Volume Powers |Q|^p (V^{2p}), Q^2 (V^4) Alignment & Universality
    - Exact 8-qubit (N = 2, dim 256) commutation check [J_a^2, H_tet] = 0
      and 4:1 parallel-to-transverse face-alignment tensor M_1.
    - Tetrahedral isoperimetric bound (5,000 random closed tetrahedra) and
      universal large-N Landau free energy f_q(x; kappa) = -kappa x^q - s_bin(x)
      (q = 3p) for H_p = -lambda_p |Q|^p (proportional to V^{2p}) with forced
      Kac scaling beta lambda_p = tilde_lambda_p N^{1-3p}, closed transcendental
      equation (1 - 1/q) x_c atanh(x_c) + (1/2) ln(1 - x_c^2) = 0, and
      large-q asymptotics 1 - x_c ~ 2^{-(2q-1)}, tilde_lambda_c ~ 432 ln 2.
    - Universality across p (mean-field & exact N = 4..32 closed-sector
      Schur-Weyl): linear 3-volume V (p=1/2, smooth crossover), V^{4/3}
      (p=2/3, second-order Curie-Weiss at kappa_c = 1/2), true squared
      3-volume |Q| ~ V^2 (p=1, first-order at x_c = 0.9481), parity-odd
      signed -lambda_1 Q (suppressing Q < 0 to 3.16e-4), and fourth-power
      3-volume Q^2 ~ V^4 (p=2, lowest parity-even polynomial in J_a,
      tilde_lambda_c = 299.33, x_c = 0.9995, K_eff^MF = 8.30 = 4.15 K_c).
    - Exact closed-sector (J_tot = 0) Schur-Weyl diagonalization across
      N = 2..32 (up to Catalan C_64 = 3.68e35 across 3,960 blocks), spin-flip
      gap 3/N, specific-heat peak scaling, and Metropolis-Hastings hysteresis.
    - Exact Livine-Speziale coherent regular tetrahedron bundling (N = 1..128):
      1/sqrt(N) angular sharpening and first-principles dihedral crossover
      directly from sigma_theta^tet(N) (<= 0.25 rad at N_onset = 15;
      <= 0.10 rad at N_* = 99).

  PART 3 (Section 4): Causal Projection, Palatini-Schur Theorem & Massless Gravitons
    - Exact 4D Lorentzian (A_base, A_side) = (8, 3) 4-simplex orientation
      invariants (det N, Plebanski chi_Pleb = +-6 V_4, Engle boost alignment
      w_hat . n = +-1, signed volume Q_grp * Q_bdy), verified to lock into a
      single Z_2 sign across 40/40 branches of 20 random Lorentzian 4-simplices.
    - Parameter-free hard causal projector Pi_Q = Theta(Q_grp * Q_hat) on base
      (8,8,8,8)lam and side (8,3,3,3)lam tetrahedra, and 21D boost integral
      across lam = 2..48: exact det(U_1..U_4) = c_det cosh(eta) sinh^3(eta),
      sinh^8(eta) Haar suppression + exp(-0.329 lam) decay at eta = 0, order-6
      pure single-branch (C_- = 0) convergence to 9.23e-14 (lam >= 34) vs
      soft tanh(kappa eta) leakage exp(-2 kappa eta_0), and unitary/parity checks.
    - Discrete Palatini-to-Metric Schur-Complement Theorem:
      M_II^dyn(gamma) J_{A,l} = +i gamma J_{sum Theta, l} = -i gamma J_{eps, l},
      verified across ALL FIVE gamma in {gamma_0, gamma_M, 0.5, 1.0, pi} on
      flat 4 -> 2, flat 5 -> 1 (with 4 exact full-10D diffeomorphism zero modes
      and metric-nonmetric off-shell Schur complement boundary), and curved
      4 -> 2 (nonzero deficits |eps| <= 0.061 rad, 7.4-9.9e12x mass suppression).
    - Curved K = 4 ring (eps = 0.20) 16-sector folded-spacetime audit, exact
      0-interior-edge boundary diagnosis (delta A_0 at fixed boundary is
      non-metric), and dynamical intertwiner relaxation across gamma.
    - Exact 114D analytic EPRL Hessian with exact algebraic closure projector
      P_R (zero finite differences!): linearized 1/L^2 tensor graviton
      propagator across lam = 4, 16, 64, 256 (slope vs L = -2.000000000000,
      spin-2 match & physical-area gamma-independence to 1e-14..1.3e-13 across
      all five gamma in {gamma_0, gamma_M, 0.5, 1.0, pi}).

  PART 4 (Section 5): Continuum 4D Regge Limit, Schlafli Identity & Convergence
    - Exact 4D Schlafli identity A^T J_{Theta,l} = 0 (< 1e-14) on Lorentzian
      and Euclidean 4-simplices and multi-simplex bulk complexes.
    - Direct variational 1D spherically symmetry-reduced 4D Schwarzschild Regge
      action: O(a^2) radial mesh convergence of M_ADM, gamma_PPN -> 1, 1PN
      light bending c_1 -> 4, 2PN light bending c_2 -> 15 pi/4, and perihelion
      precession across N_r = 32..256 and N_ext = 64, 128, 256, 512.
    - Exact Euclidean 4D Kuhn T^4 cubic 3-graviton vertex convergence to
      continuum Einstein-Hilbert across all three TT polarization triples.

Run cleanly under:
  python3 -W error anc/verify_jhalf_spinfoam.py
"""

import cmath
from collections import Counter
from itertools import combinations, permutations
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "jhalf_spinfoam_results.json")


# ==============================================================================
# PURE-NUMPY NUMERICAL PRIMITIVES (ZERO SCIPY DEPENDENCY)
# ==============================================================================

def _bisect_root(func, a, b, tol=1e-14, max_iter=200):
    fa, fb = func(a), func(b)
    assert fa * fb <= 0.0, f"Root not bracketed: f({a})={fa}, f({b})={fb}"
    lo, hi = a, b
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if hi - lo <= tol * max(1.0, abs(mid)):
            return mid
        fm = func(mid)
        if fm == 0.0:
            return mid
        if fa * fm <= 0.0:
            hi, fb = mid, fm
        else:
            lo, fa = mid, fm
    return 0.5 * (lo + hi)


class _NotAKnotCubicSpline:
    """Exact 1D not-a-knot cubic spline in pure NumPy."""

    def __init__(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n = len(x)
        h = np.diff(x)
        div = np.diff(y) / h
        # Tridiagonal system for slopes s_i = S'(x_i) with not-a-knot boundary conditions
        A = np.zeros((n, n), dtype=np.float64)
        rhs = np.zeros(n, dtype=np.float64)
        for i in range(1, n - 1):
            A[i, i - 1] = h[i]
            A[i, i] = 2.0 * (h[i - 1] + h[i])
            A[i, i + 1] = h[i - 1]
            rhs[i] = 3.0 * (h[i] * div[i - 1] + h[i - 1] * div[i])
        # Not-a-knot at x_0 and x_{n-1}
        A[0, 0] = h[1]
        A[0, 1] = h[0] + h[1]
        rhs[0] = ((h[0] + 2.0 * (h[0] + h[1])) * h[1] * div[0] + (h[0] ** 2) * div[1]) / (h[0] + h[1])
        A[-1, -2] = h[-2] + h[-1]
        A[-1, -1] = h[-2]
        rhs[-1] = ((h[-1] ** 2) * div[-2] + (2.0 * (h[-2] + h[-1]) + h[-1]) * h[-2] * div[-1]) / (h[-2] + h[-1])
        s = np.linalg.solve(A, rhs)
        self.x = x
        self.y = y
        self.h = h
        self.c1 = s[:-1]
        self.c2 = (3.0 * div - 2.0 * s[:-1] - s[1:]) / h
        self.c3 = (s[:-1] + s[1:] - 2.0 * div) / (h * h)

    def __call__(self, xv):
        xv = float(xv)
        idx = int(np.searchsorted(self.x, xv, side="right")) - 1
        idx = max(0, min(len(self.h) - 1, idx))
        dx = xv - self.x[idx]
        return float(self.y[idx] + dx * (self.c1[idx] + dx * (self.c2[idx] + dx * self.c3[idx])))


def _lm_least_squares(resid_fn, p0, max_iter=150, tol=1e-13):
    """Damped Gauss-Newton / Levenberg-Marquardt nonlinear least squares in pure NumPy."""
    p = np.asarray(p0, dtype=np.float64).copy()
    r = resid_fn(p)
    cost = 0.5 * float(np.dot(r, r))
    mu = 1e-4
    n = len(p)
    eye_n = np.eye(n, dtype=np.float64)
    for _ in range(max_iter):
        J = np.zeros((len(r), n), dtype=np.float64)
        for k in range(n):
            h = 1e-7 * max(1.0, abs(p[k]))
            dp = np.zeros(n, dtype=np.float64)
            dp[k] = h
            J[:, k] = (resid_fn(p + dp) - resid_fn(p - dp)) / (2.0 * h)
        g = J.T @ r
        if float(np.max(np.abs(g))) < tol:
            break
        H = J.T @ J
        diag_scale = np.maximum(np.diag(H), 1.0)
        accepted = False
        for _ in range(25):
            try:
                step = -np.linalg.solve(H + mu * np.diag(diag_scale) + 1e-15 * eye_n, g)
            except np.linalg.LinAlgError:
                mu *= 10.0
                continue
            p_new = p + step
            r_new = resid_fn(p_new)
            cost_new = 0.5 * float(np.dot(r_new, r_new))
            if cost_new < cost:
                p, r, cost = p_new, r_new, cost_new
                mu = max(1e-14, mu * 0.3)
                accepted = True
                if float(np.linalg.norm(step)) < tol * (1.0 + float(np.linalg.norm(p))):
                    return p
                break
            mu *= 5.0
        if not accepted:
            break
    return p


class _LinalgShim:
    inv = staticmethod(np.linalg.inv)
    solve = staticmethod(np.linalg.solve)
    eigh = staticmethod(np.linalg.eigh)

    @staticmethod
    def svd(a):
        return np.linalg.svd(a, full_matrices=True)

    @staticmethod
    def svdvals(a):
        return np.linalg.svd(a, compute_uv=False)

    @staticmethod
    def qr(a, mode="full"):
        return np.linalg.qr(a, mode="complete" if mode == "full" else "reduced")


linalg = _LinalgShim()

PI = math.pi
LN2 = math.log(2.0)
GAMMA_0 = LN2 / (2.0 * PI)  # 0.11031780007632578

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])
I2 = np.eye(2, dtype=np.complex128)
SIGMA = [
    np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
    np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
]
T_SL2C = [-0.5j * s for s in SIGMA] + [0.5 * s for s in SIGMA]
Td_SL2C = [T.conj().T for T in T_SL2C]

FACES = [(a, b) for a in range(5) for b in range(a + 1, 5)]
EDGES_V = [(i, j) for i in range(5) for j in range(i + 1, 5)]
DIR_PAIRS = [(a, b) for a in range(5) for b in range(5) if a != b]
DP_IDX = {p: i for i, p in enumerate(DIR_PAIRS)}

E_PLUS = np.array([0, 0, 0, 0, 1, -1, 0, 0, -1, 1], dtype=np.float64) / 2.0
E_CROSS = np.array([0, 0, 0, 0, 1, 1, -2, -2, 1, 1], dtype=np.float64) / math.sqrt(12.0)
P_SPIN2 = np.column_stack([E_PLUS, E_CROSS])

_LF = np.zeros(501, dtype=np.float64)
for _k in range(2, 501):
    _LF[_k] = _LF[_k - 1] + math.log(_k)


# ==============================================================================
# SHARED SU(2), SL(2,C), AND LORENTZIAN 4-SIMPLEX UTILITIES
# ==============================================================================

def ballot_multiplicity(N, j2):
    r"""Exact Schur-Weyl multiplicity m(N, j = j2/2) inside (C^2)^{\otimes N}."""
    if (N - j2) % 2 != 0 or j2 < 0 or j2 > N:
        return 0
    k = (N - j2) // 2
    num = (j2 + 1) * math.comb(N, k)
    den = (N + j2) // 2 + 1
    assert num % den == 0
    return num // den


def log_tri(a2, b2, c2):
    s = (a2 + b2 + c2) // 2
    x1 = (a2 + b2 - c2) // 2
    x2 = (a2 - b2 + c2) // 2
    x3 = (-a2 + b2 + c2) // 2
    if x1 < 0 or x2 < 0 or x3 < 0:
        return None
    return 0.5 * (_LF[x1] + _LF[x2] + _LF[x3] - _LF[s + 1])


def wigner_3j_int(j1_2, j2_2, j3_2, m1_2, m2_2, m3_2):
    if m1_2 + m2_2 + m3_2 != 0:
        return 0.0
    if abs(m1_2) > j1_2 or abs(m2_2) > j2_2 or abs(m3_2) > j3_2:
        return 0.0
    if (j1_2 + j2_2 + j3_2) % 2 != 0:
        return 0.0
    if (j1_2 - m1_2) % 2 != 0 or (j2_2 - m2_2) % 2 != 0 or (j3_2 - m3_2) % 2 != 0:
        return 0.0
    lt = log_tri(j1_2, j2_2, j3_2)
    if lt is None:
        return 0.0
    a1 = (j1_2 + j2_2 - j3_2) // 2
    a2 = (j1_2 - m1_2) // 2
    a3 = (j2_2 + m2_2) // 2
    b1 = (j3_2 - j2_2 + m1_2) // 2
    b2 = (j3_2 - j1_2 - m2_2) // 2
    t_min = max(0, -b1, -b2)
    t_max = min(a1, a2, a3)
    if t_min > t_max:
        return 0.0
    log_pref = lt + 0.5 * (
        _LF[(j1_2 + m1_2) // 2] + _LF[(j1_2 - m1_2) // 2]
        + _LF[(j2_2 + m2_2) // 2] + _LF[(j2_2 - m2_2) // 2]
        + _LF[(j3_2 + m3_2) // 2] + _LF[(j3_2 - m3_2) // 2]
    )
    terms_log, terms_sgn = [], []
    for t in range(t_min, t_max + 1):
        denom = _LF[t] + _LF[a1 - t] + _LF[a2 - t] + _LF[a3 - t] + _LF[b1 + t] + _LF[b2 + t]
        terms_log.append(log_pref - denom)
        terms_sgn.append(-1.0 if (t % 2) else 1.0)
    max_l = max(terms_log)
    val = sum(s * math.exp(l - max_l) for s, l in zip(terms_sgn, terms_log)) * math.exp(max_l)
    phase = -1.0 if (((j1_2 - j2_2 - m3_2) // 2) % 2) else 1.0
    return phase * val


def cg_coeff_int(j1_2, m1_2, j2_2, m2_2, J_2, M_2):
    if M_2 != m1_2 + m2_2:
        return 0.0
    phase = -1.0 if (((j1_2 - j2_2 + M_2) // 2) % 2) else 1.0
    return phase * math.sqrt(J_2 + 1.0) * wigner_3j_int(j1_2, j2_2, J_2, m1_2, m2_2, -M_2)


def J_spinor(z):
    return np.array([-np.conj(z[1]), np.conj(z[0])], dtype=np.complex128)


def spinor_from_n(n):
    nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
    th = math.acos(max(-1.0, min(1.0, nz)))
    phi = math.atan2(ny, nx)
    return np.array(
        [math.cos(0.5 * th) * np.exp(-0.5j * phi), math.sin(0.5 * th) * np.exp(+0.5j * phi)],
        dtype=np.complex128,
    )


def bloch_vec(z):
    n2 = float(np.vdot(z, z).real)
    return np.array([float(np.vdot(z, SIGMA[k] @ z).real) / n2 for k in range(3)], dtype=np.float64)


def mink_dot(u, v):
    return float(-u[0] * v[0] + u[1] * v[1] + u[2] * v[2] + u[3] * v[3])


def vec_to_herm(v):
    return v[0] * I2 + v[1] * SIGMA[0] + v[2] * SIGMA[1] + v[3] * SIGMA[2]


def herm_to_vec(M):
    return np.array(
        [
            0.5 * float(np.trace(M).real),
            0.5 * float(np.trace(M @ SIGMA[0]).real),
            0.5 * float(np.trace(M @ SIGMA[1]).real),
            0.5 * float(np.trace(M @ SIGMA[2]).real),
        ],
        dtype=np.float64,
    )


def boost_matrix_from_U(U):
    eta_a = math.acosh(max(1.0, float(U[0])))
    if eta_a < 1e-14:
        return I2.copy()
    u_hat = U[1:] / math.sinh(eta_a)
    return math.cosh(0.5 * eta_a) * I2 + math.sinh(0.5 * eta_a) * (
        u_hat[0] * SIGMA[0] + u_hat[1] * SIGMA[1] + u_hat[2] * SIGMA[2]
    )


def su2_from_frame_match(vecs_src, vecs_dst):
    M = sum(np.outer(d, s) for s, d in zip(vecs_src, vecs_dst))
    U_s, _, Vt_s = linalg.svd(M)
    R = U_s @ Vt_s
    if float(np.linalg.det(R)) < 0.0:
        U_s[:, -1] *= -1.0
        R = U_s @ Vt_s
    for s, d in zip(vecs_src, vecs_dst):
        assert float(np.linalg.norm(R @ s - d)) < 1e-12
    tr = float(np.trace(R))
    if tr > -0.999999:
        q0 = 0.5 * math.sqrt(max(0.0, 1.0 + tr))
        qx = (R[2, 1] - R[1, 2]) / (4.0 * q0)
        qy = (R[0, 2] - R[2, 0]) / (4.0 * q0)
        qz = (R[1, 0] - R[0, 1]) / (4.0 * q0)
    else:
        vals, vecs = linalg.eigh(R)
        n = vecs[:, int(np.argmax(vals))]
        q0, qx, qy, qz = 0.0, float(n[0]), float(n[1]), float(n[2])
    return q0 * I2 - 1j * (qx * SIGMA[0] + qy * SIGMA[1] + qz * SIGMA[2])


def lorentz_simplex_geometry(V):
    """Exact Minkowski R^{1,3} geometry of a spacelike-boundary Lorentzian 4-simplex."""
    N_out = np.zeros((5, 4), dtype=np.float64)
    eps = np.zeros(5, dtype=np.float64)
    V3 = np.zeros(5, dtype=np.float64)
    for a in range(5):
        others = [i for i in range(5) if i != a]
        E = np.array([V[others[k]] - V[others[0]] for k in range(1, 4)], dtype=np.float64)
        G = E @ ETA @ E.T
        detG = float(np.linalg.det(G))
        assert detG > 1e-14
        V3[a] = math.sqrt(detG) / 6.0
        c = np.zeros(4, dtype=np.float64)
        for mu in range(4):
            cols = [j for j in range(4) if j != mu]
            c[mu] = ((-1.0) ** mu) * float(np.linalg.det(E[:, cols]))
        if float(np.dot(c, V[others[0]] - V[a])) < 0.0:
            c = -c
        c_sq = float(c @ ETA @ c)
        assert c_sq < -1e-14
        c_unit = c / math.sqrt(-c_sq)
        N_out[a] = -(ETA @ c_unit)
        eps[a] = 1.0 if N_out[a, 0] > 0.0 else -1.0

    U = eps[:, None] * N_out
    closure_4d = np.sum(V3[:, None] * N_out, axis=0)
    V4 = abs(float(np.linalg.det(V[1:] - V[0]))) / 24.0
    edges = [(a, b) for a in range(5) for b in range(a + 1, 5)]
    A, Theta, V_tilde = {}, {}, {}
    for a, b in edges:
        tri = [i for i in range(5) if i != a and i != b]
        e1 = V[tri[1]] - V[tri[0]]
        e2 = V[tri[2]] - V[tri[0]]
        det2 = mink_dot(e1, e1) * mink_dot(e2, e2) - mink_dot(e1, e2) ** 2
        assert det2 > 1e-14
        A[(a, b)] = 0.5 * math.sqrt(det2)
        dot_ab = mink_dot(N_out[a], N_out[b])
        Theta[(a, b)] = (eps[a] * eps[b]) * math.acosh(max(1.0, abs(dot_ab)))
        for x, y in [(a, b), (b, a)]:
            w = N_out[y] + mink_dot(N_out[y], U[x]) * U[x]
            V_xy = -w / math.sqrt(mink_dot(w, w))
            V_tilde[(x, y)] = eps[x] * V_xy

    g_plus = [boost_matrix_from_U(U[a]) for a in range(5)]
    g_minus = [linalg.inv(g.conj().T) for g in g_plus]
    n_ab = {}
    max_3d_closure = 0.0
    for a in range(5):
        gi = linalg.inv(g_plus[a])
        for b in range(5):
            if a == b:
                continue
            vl = herm_to_vec(gi @ vec_to_herm(V_tilde[(a, b)]) @ gi.conj().T)
            n_ab[(a, b)] = vl[1:] / np.linalg.norm(vl[1:])
        c3 = sum(A[(min(a, b), max(a, b))] * n_ab[(a, b)] for b in range(5) if b != a)
        max_3d_closure = max(max_3d_closure, float(np.linalg.norm(c3)))

    return {
        "V": V, "N_out": N_out, "eps": eps, "U": U, "V3": V3, "V4": V4,
        "closure_4d_err": float(np.linalg.norm(closure_4d)),
        "max_3d_closure_err": max_3d_closure,
        "edges": edges, "A": A, "Theta": Theta,
        "g_plus": g_plus, "g_minus": g_minus, "n_ab": n_ab,
        "S_Regge_Lor": sum(A[e] * Theta[e] for e in edges),
    }


def build_benchmark_simplex():
    """Symmetric spacelike-boundary Lorentzian 4-simplex with (A_base, A_side) = (8, 3)."""
    r = math.sqrt(4.0 / math.sqrt(3.0))
    r_in = r / math.sqrt(3.0)
    beta = math.sqrt(15.0 / 32.0)
    t0 = beta * r_in
    V0 = np.array(
        [
            [t0, 0.0, 0.0, 0.0],
            [0.0, +r, +r, +r],
            [0.0, +r, -r, -r],
            [0.0, -r, +r, -r],
            [0.0, -r, -r, +r],
        ],
        dtype=np.float64,
    )
    geom = lorentz_simplex_geometry(V0)
    assert geom["closure_4d_err"] < 1e-14 and geom["max_3d_closure_err"] < 1e-13
    assert abs(geom["A"][(0, 1)] - 8.0) < 1e-13 and abs(geom["A"][(1, 2)] - 3.0) < 1e-13
    return V0, geom


def build_canonical_regge_spinors(geom):
    xi, z_plus, z_minus = {}, {}, {}
    for a, b in geom["edges"]:
        xi_ab = spinor_from_n(geom["n_ab"][(a, b)])
        gab = linalg.inv(geom["g_plus"][a]) @ geom["g_plus"][b]
        Jxi_ba = linalg.inv(gab) @ xi_ab
        Jxi_ba /= np.linalg.norm(Jxi_ba)
        xi_ba = -J_spinor(Jxi_ba)
        assert float(np.linalg.norm(bloch_vec(xi_ba) - geom["n_ab"][(b, a)])) < 1e-13
        xi[(a, b)] = xi_ab
        xi[(b, a)] = xi_ba
        zp = geom["g_minus"][a] @ xi_ab
        zm = geom["g_plus"][a] @ xi_ab
        z_plus[(a, b)] = zp / np.linalg.norm(zp)
        z_minus[(a, b)] = zm / np.linalg.norm(zm)
    return xi, z_plus, z_minus


def analytic_area_and_theta_jacobians(l_vec, lorentzian=True):
    """Exact analytic 10x10 dA/dl, dTheta/dl, and 10x10x10 d^2A/dl^2 for a 4-simplex."""
    s = l_vec * l_vec
    s_mat = np.zeros((5, 5), dtype=np.float64)
    edge_idx = {e: idx for idx, e in enumerate(EDGES_V)}
    for idx, (i, j) in enumerate(EDGES_V):
        s_mat[i, j] = s_mat[j, i] = s[idx]
    M = np.zeros((6, 6), dtype=np.float64)
    M[0, 1:] = 1.0
    M[1:, 0] = 1.0
    M[1:, 1:] = s_mat
    K = linalg.inv(M)[1:, 1:]

    A_vec = np.zeros(10, dtype=np.float64)
    Th_vec = np.zeros(10, dtype=np.float64)
    J_Al = np.zeros((10, 10), dtype=np.float64)
    H_A = np.zeros((10, 10, 10), dtype=np.float64)
    for t_idx, (a, b) in enumerate(FACES):
        tri = [v for v in range(5) if v != a and v != b]
        e_list = [
            edge_idx[(min(tri[0], tri[1]), max(tri[0], tri[1]))],
            edge_idx[(min(tri[1], tri[2]), max(tri[1], tri[2]))],
            edge_idx[(min(tri[2], tri[0]), max(tri[2], tri[0]))],
        ]
        s0, s1, s2 = s[e_list[0]], s[e_list[1]], s[e_list[2]]
        D = 2.0 * (s0 * s1 + s1 * s2 + s2 * s0) - s0 * s0 - s1 * s1 - s2 * s2
        A = 0.25 * math.sqrt(D)
        A_vec[t_idx] = A
        c_ab = K[a, b] / math.sqrt(K[a, a] * K[b, b])
        Th_vec[t_idx] = math.copysign(math.acosh(abs(c_ab)), c_ab) if lorentzian else math.acos(c_ab)
        dD_ds = [2.0 * (s1 + s2 - s0), 2.0 * (s2 + s0 - s1), 2.0 * (s0 + s1 - s2)]
        dA_ds = [d / (32.0 * A) for d in dD_ds]
        for p in range(3):
            ep = e_list[p]
            J_Al[t_idx, ep] = 2.0 * l_vec[ep] * dA_ds[p]
            for q in range(3):
                eq = e_list[q]
                d2D_ds = -2.0 if p == q else 2.0
                d2A_ds = d2D_ds / (32.0 * A) - (dA_ds[p] * dA_ds[q]) / A
                val = 4.0 * l_vec[ep] * l_vec[eq] * d2A_ds + (2.0 * dA_ds[p] if p == q else 0.0)
                H_A[t_idx, ep, eq] = val

    J_Thl = np.zeros((10, 10), dtype=np.float64)
    for e_idx, (i, j) in enumerate(EDGES_V):
        dK = -(np.outer(K[:, i], K[j, :]) + np.outer(K[:, j], K[i, :]))
        for t_idx, (a, b) in enumerate(FACES):
            denom = math.sqrt(K[a, a] * K[b, b])
            c_ab = K[a, b] / denom
            dc_ds = dK[a, b] / denom - 0.5 * c_ab * (dK[a, a] / K[a, a] + dK[b, b] / K[b, b])
            if lorentzian:
                J_Thl[t_idx, e_idx] = (2.0 * l_vec[e_idx] / math.sqrt(c_ab * c_ab - 1.0)) * dc_ds
            else:
                J_Thl[t_idx, e_idx] = -(2.0 * l_vec[e_idx] / math.sqrt(1.0 - c_ab * c_ab)) * dc_ds

    return A_vec, Th_vec, J_Al, H_A, J_Thl


# ==============================================================================
# PART 1: HORIZON ENTROPY COMPARISON, CDT CONSISTENCY, AND RANDOM-WALK COLLAPSE
# ==============================================================================

def solve_lqg_partition_root(deg_mode, area_variant, j_max=2000):
    two_js = np.arange(1, 2 * j_max + 1, dtype=np.float64)
    js = 0.5 * two_js
    degs = np.full_like(js, 2.0) if deg_mode == "DL_m_pm_j" else (two_js + 1.0)
    fs = np.sqrt(js * (js + 1.0)) if area_variant == "casimir" else (js + 0.5)
    root = _bisect_root(lambda g: float(np.sum(degs * np.exp(-2.0 * PI * g * fs))) - 1.0, 0.01, 2.0, tol=1e-15)
    assert float(degs[-1] * math.exp(-2.0 * PI * root * float(fs[-1]))) < 1e-30
    return root


def part1_horizon_and_random_walk():
    print("\n=== PART 1: Horizon Entropy Matching, CDT Consistency, and Random-Walk Obstruction ===")
    # 1A. Standard LQG black-hole entropy benchmarks vs minimal j = 1/2 lock
    benchmarks = {
        "gamma_0_jhalf_weyl": GAMMA_0,
        "ABCK_1998_casimir": LN2 / (PI * math.sqrt(3.0)),
        "Dreyer_2003_j1_casimir": math.log(3.0) / (PI * math.sqrt(8.0)),
        "Meissner_DL_2004_casimir": solve_lqg_partition_root("DL_m_pm_j", "casimir"),
        "GhoshMitra_ENP_casimir": solve_lqg_partition_root("GM_full_2j_plus_1", "casimir"),
        "DL_weyl_exact_ln2_over_pi": solve_lqg_partition_root("DL_m_pm_j", "weyl"),
        "GM_weyl_exact": solve_lqg_partition_root("GM_full_2j_plus_1", "weyl"),
    }
    assert abs(benchmarks["Meissner_DL_2004_casimir"] - 0.2375329579659207) < 1e-12
    assert abs(benchmarks["DL_weyl_exact_ln2_over_pi"] - LN2 / PI) < 1e-14

    # 1B. Area-entropy overcounting for single spin-J shell vs j = 1/2 tiling
    A_lin_half = 8.0 * PI * GAMMA_0 * 1.0  # 4 ln 2 l_P^2
    assert abs(A_lin_half - 4.0 * LN2) < 1e-14
    tiling_rows = []
    for Nf in (1, 2, 3, 5, 10, 20, 50, 100):
        J = Nf - 0.5
        A_macro = Nf * A_lin_half
        S_BH = A_macro / 4.0
        S_single = LN2 * J * (2.0 * J + 1.0)
        S_tiled = Nf * LN2
        assert abs(S_tiled / S_BH - 1.0) < 1e-14
        assert abs(S_single / S_BH - (2 * Nf - 1)) < 1e-13
        tiling_rows.append({
            "N_f": Nf, "J_macro": J, "A_lP2": A_macro, "S_BH": S_BH,
            "S_single": S_single, "ratio_single_over_BH": S_single / S_BH,
            "S_tiled": S_tiled, "ratio_tiled_over_BH": S_tiled / S_BH,
        })

    # Grand-canonical divergence witness for unbounded quadratic-entropy shells
    gc_witness = []
    for g_val, j_probe in [(GAMMA_0, 5.0), (0.25, 5.0), (1.0, 10.0), (5.0, 46.0)]:
        log_term = LN2 * j_probe * (2.0 * j_probe + 1.0) - 2.0 * PI * g_val * (j_probe + 0.5)
        gc_witness.append({"gamma": g_val, "j_probe": j_probe, "log10_term": log_term / math.log(10.0)})
        assert log_term > 20.0

    # Singlet loop contractions d_rho^{-(K-2)/2} & 4D Dehn-Sommerville shifts Delta kappa_0^DS = 2 j (2j+1) ln 2
    # Computed directly for EVERY row in Table 1b (j = 1/2, 1, 3/2, 9/2, 39/2, 199/2)
    ds_rows = []
    for d_j in (2, 3, 4, 10, 40, 200):
        j_eff = 0.5 * (d_j - 1)
        exp_bits = (d_j * (d_j - 1)) // 2
        S_cut = exp_bits * LN2
        dk0 = 2.0 * S_cut
        k8_log10 = -3.0 * exp_bits * math.log10(2.0)
        k8_weight = (2.0 ** (-3 * exp_bits)) if (3 * exp_bits <= 1000) else None
        ds_rows.append({
            "j": j_eff,
            "d_j": d_j,
            "N_f": int(round(j_eff + 0.5)) if (d_j % 2 == 0) else None,
            "log2_d_rho": exp_bits,
            "d_rho_exact": (1 << exp_bits) if exp_bits <= 60 else None,
            "S_single": S_cut,
            "ratio_single_over_BH": 2.0 * j_eff,
            "Delta_kappa0_DS": dk0,
            "K8_singlet_log10": k8_log10,
            "K8_singlet_loop_weight": k8_weight,
        })
    assert abs(ds_rows[3]["K8_singlet_loop_weight"] - 2.0 ** (-135)) < 1e-55
    assert abs(ds_rows[3]["K8_singlet_loop_weight"] - 2.2958874039497803e-41) < 1e-50

    # 1C. Random-walk dispersion of uncorrelated & singlet-glued N-ribbon bundles
    NS = [1, 2, 4, 8, 16, 32, 64]
    rw_rows = []
    for N in NS:
        j2_vals = list(range(N % 2, N + 1, 2))
        mults = [ballot_multiplicity(N, j2) for j2 in j2_vals]
        assert sum(m * (j2 + 1) for m, j2 in zip(mults, j2_vals)) == (1 << N)
        catalan_N = math.comb(2 * N, N) // (N + 1)
        assert sum(m * m for m in mults) == catalan_N

        p_unb = np.array([m * (j2 + 1) / float(1 << N) for m, j2 in zip(mults, j2_vals)], dtype=np.float64)
        p_sgl = np.array([m * m / float(catalan_N) for m in mults], dtype=np.float64)
        j_vals = np.array([0.5 * j2 for j2 in j2_vals], dtype=np.float64)
        area_vals = np.sqrt(j_vals * (j_vals + 1.0))
        A_coh = math.sqrt((0.5 * N) * (0.5 * N + 1.0))

        mean_j_unb = float(np.sum(p_unb * j_vals))
        mean_A_unb = float(np.sum(p_unb * area_vals))
        mean_j_sgl = float(np.sum(p_sgl * j_vals))
        mean_A_sgl = float(np.sum(p_sgl * area_vals))
        rw_rows.append({
            "N": N, "j_max": 0.5 * N, "A_coh": A_coh,
            "unbiased_mean_j": mean_j_unb, "unbiased_mean_A": mean_A_unb,
            "unbiased_A_over_Acoh": mean_A_unb / A_coh,
            "singlet_mean_j": mean_j_sgl, "singlet_mean_A": mean_A_sgl,
            "singlet_A_over_Acoh": mean_A_sgl / A_coh,
        })

    logN_asy = np.log(np.array([r["N"] for r in rw_rows if r["N"] >= 4], dtype=np.float64))
    alpha_unb = float(np.polyfit(logN_asy, np.log([r["unbiased_mean_A"] for r in rw_rows if r["N"] >= 4]), 1)[0])
    alpha_sgl = float(np.polyfit(logN_asy, np.log([r["singlet_mean_A"] for r in rw_rows if r["N"] >= 4]), 1)[0])

    # Single-face Curie-Weiss benchmark H = -(K/N) J^2 at N = 64 (exact K_c = 2.0)
    N_cw = 64
    j2_cw = list(range(0, N_cw + 1, 2))
    mults_cw = [ballot_multiplicity(N_cw, j2) for j2 in j2_cw]
    j_cw = np.array([0.5 * j2 for j2 in j2_cw], dtype=np.float64)
    cw_scan = []
    for K in [0.0, 0.5, 1.0, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0, 4.0, 6.0, 8.3]:
        lw = np.array([
            math.log(m) + math.log(j2 + 1.0) + (K / N_cw) * (0.5 * j2) * (0.5 * j2 + 1.0)
            for m, j2 in zip(mults_cw, j2_cw)
        ])
        lw -= np.max(lw)
        p = np.exp(lw)
        p /= np.sum(p)
        cw_scan.append({"K": K, "mean_m": float(np.sum(p * j_cw) / (0.5 * N_cw))})

    # 1D. Standard spin-only LQG horizon puncture ensembles (NO Kostant shell, NO Weyl spectrum)
    two_js_lqg = np.arange(1, 200, dtype=np.float64)
    js_lqg = 0.5 * two_js_lqg
    f_cas_lqg = np.sqrt(js_lqg * (js_lqg + 1.0))
    rng_lqg = np.random.default_rng(2026)
    standard_lqg_rw = {}
    for name, degs_l, g_val in [
        ("Meissner_DL_casimir", np.full_like(js_lqg, 2.0), benchmarks["Meissner_DL_2004_casimir"]),
        ("GhoshMitra_ENP_casimir", two_js_lqg + 1.0, benchmarks["GhoshMitra_ENP_casimir"]),
    ]:
        probs_l = degs_l * np.exp(-2.0 * PI * g_val * f_cas_lqg)
        probs_l /= np.sum(probs_l)
        mean_a1 = float(np.sum(probs_l * f_cas_lqg))
        rw_pts = []
        for N_l in (4, 16, 64):
            idx = rng_lqg.choice(len(js_lqg), size=(4000, N_l), p=probs_l)
            mags = f_cas_lqg[idx]
            dirs = rng_lqg.normal(size=(4000, N_l, 3))
            dirs /= np.linalg.norm(dirs, axis=2, keepdims=True)
            mean_len = float(np.mean(np.linalg.norm(np.sum(mags[:, :, None] * dirs, axis=1), axis=1)))
            coh_len = N_l * mean_a1
            rw_pts.append({"N": N_l, "mean_len": mean_len, "coh_len": coh_len, "ratio": mean_len / coh_len})
        slope_l = float(np.polyfit(np.log([r["N"] for r in rw_pts]), np.log([r["mean_len"] for r in rw_pts]), 1)[0])
        assert 0.48 < slope_l < 0.53
        standard_lqg_rw[name] = {
            "gamma": g_val,
            "p_j_half": float(probs_l[0]),
            "mean_j": float(np.sum(probs_l * js_lqg)),
            "rms_area_per_puncture": math.sqrt(float(np.sum(probs_l * js_lqg * (js_lqg + 1.0)))),
            "random_walk_slope": slope_l,
            "rw_ratio_N64": rw_pts[-1]["ratio"],
            "rw_points": rw_pts,
        }

    print(f"  gamma_0 = {GAMMA_0:.6f} vs Meissner = {benchmarks['Meissner_DL_2004_casimir']:.6f} vs ENP = {benchmarks['GhoshMitra_ENP_casimir']:.6f}")
    print(f"  Dehn-Sommerville shifts: j=1/2 -> {ds_rows[0]['Delta_kappa0_DS']:.4f}, j=1 -> {ds_rows[1]['Delta_kappa0_DS']:.4f}, j=3/2 -> {ds_rows[2]['Delta_kappa0_DS']:.4f}")
    print(f"  Random-walk area scaling: unbiased alpha={alpha_unb:.4f}, singlet alpha={alpha_sgl:.4f}, A/A_coh(64)={rw_rows[-1]['unbiased_A_over_Acoh']:.4f}")
    print(f"  Standard LQG (no Kostant shell): Meissner slope={standard_lqg_rw['Meissner_DL_casimir']['random_walk_slope']:.4f} (p1/2={standard_lqg_rw['Meissner_DL_casimir']['p_j_half']:.3f}), ENP slope={standard_lqg_rw['GhoshMitra_ENP_casimir']['random_walk_slope']:.4f} (p1/2={standard_lqg_rw['GhoshMitra_ENP_casimir']['p_j_half']:.3f})")

    return {
        "lqg_benchmarks": benchmarks,
        "A_lin_jhalf_lP2": A_lin_half,
        "tiling_vs_large_j": tiling_rows,
        "grand_canonical_divergence": gc_witness,
        "dehn_sommerville_cdt_shifts": ds_rows,
        "random_walk_rows": rw_rows,
        "unbiased_area_exponent": alpha_unb,
        "singlet_area_exponent": alpha_sgl,
        "standard_lqg_without_kostant_shell": standard_lqg_rw,
        "curie_weiss_N64_scan": cw_scan,
        "curie_weiss_Kc": 2.0,
    }


# ==============================================================================
# PART 2: TETRAHEDRAL VOLUME OPERATOR Q^2 & FIRST-ORDER FERROMAGNETIC ALIGNMENT
# ==============================================================================

def _golden_min(func, a, b, tol=1e-11, max_iter=200):
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    lo, hi = a, b
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = func(c), func(d)
    for _ in range(max_iter):
        if hi - lo <= tol * max(1.0, abs(lo) + abs(hi)):
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = func(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = func(d)
    x = 0.5 * (lo + hi)
    return x, func(x)


def _q_eigs_sq_closed_tet(j1, j2, j3, j4):
    """Exact eigenvalues of Q_{123}^2 on Inv_{SU(2)}(V_{j1} x ... x V_{j4})."""
    kmin = max(abs(j1 - j2), abs(j3 - j4))
    kmax = min(j1 + j2, j3 + j4)
    if kmax < kmin - 1e-9:
        return np.array([], dtype=np.float64)
    nk = int(round(kmax - kmin)) + 1
    if nk == 1:
        return np.array([0.0], dtype=np.float64)
    off = np.zeros(nk - 1, dtype=np.float64)
    for i in range(1, nk):
        k = kmin + i
        num = (
            ((j1 + j2 + 1.0) ** 2 - k * k) * (k * k - (j1 - j2) ** 2)
            * ((j3 + j4 + 1.0) ** 2 - k * k) * (k * k - (j3 - j4) ** 2)
        )
        off[i - 1] = math.sqrt(max(0.0, num)) / (4.0 * math.sqrt(4.0 * k * k - 1.0))
    mat = np.zeros((nk, nk), dtype=np.float64)
    idx = np.arange(nk - 1)
    mat[idx, idx + 1] = off
    mat[idx + 1, idx] = off
    ev = np.linalg.eigvalsh(mat)
    return ev * ev


def _build_closed_Q2_spectrum(N):
    j2_list = list(range(N % 2, N + 1, 2))
    mults = {j2: ballot_multiplicity(N, j2) for j2 in j2_list}
    log_mults = {j2: math.log(mults[j2]) for j2 in j2_list}
    log_w_list, q2_list, x_list = [], [], []
    q2_best, js_best, q2_flip = -1.0, None, None
    n_blocks, total_states = 0, 0
    m_len = len(j2_list)
    for i1 in range(m_len):
        j2_1 = j2_list[i1]
        for i2 in range(i1, m_len):
            j2_2 = j2_list[i2]
            for i3 in range(i2, m_len):
                j2_3 = j2_list[i3]
                j2_s123 = j2_1 + j2_2 + j2_3
                for i4 in range(i3, m_len):
                    j2_4 = j2_list[i4]
                    if j2_4 > j2_s123:
                        break
                    j1, j2, j3, j4 = 0.5 * j2_1, 0.5 * j2_2, 0.5 * j2_3, 0.5 * j2_4
                    q2_ev = _q_eigs_sq_closed_tet(j1, j2, j3, j4)
                    if len(q2_ev) == 0:
                        continue
                    n_blocks += 1
                    cnt = Counter((j2_1, j2_2, j2_3, j2_4))
                    pm = 24
                    for v in cnt.values():
                        pm //= math.factorial(v)
                    lm = math.log(pm) + log_mults[j2_1] + log_mults[j2_2] + log_mults[j2_3] + log_mults[j2_4]
                    xm = (j1 + j2 + j3 + j4) / (2.0 * N)
                    qm = float(np.max(q2_ev))
                    if qm > q2_best + 1e-12:
                        q2_best, js_best = qm, [j1, j2, j3, j4]
                    if j2_1 == N - 2 and j2_2 == N and j2_3 == N and j2_4 == N:
                        q2_flip = qm
                    total_states += pm * mults[j2_1] * mults[j2_2] * mults[j2_3] * mults[j2_4] * len(q2_ev)
                    log_w_list.extend([lm] * len(q2_ev))
                    q2_list.extend(q2_ev.tolist())
                    x_list.extend([xm] * len(q2_ev))
    catalan_2N = math.comb(4 * N, 2 * N) // (2 * N + 1)
    assert total_states == catalan_2N
    return {
        "N": N, "n_blocks": n_blocks, "catalan_2N_log10": math.log10(catalan_2N),
        "log_w": np.array(log_w_list, dtype=np.float64),
        "q2": np.array(q2_list, dtype=np.float64),
        "x": np.array(x_list, dtype=np.float64),
        "gs_js": js_best, "q2_max": q2_best, "delta_q2_flip": q2_best - q2_flip,
    }


def _eval_Q2_thermo(spec, lam_tilde):
    N = spec["N"]
    beta_lamV = lam_tilde / (N ** 5)
    lw = spec["log_w"] + beta_lamV * spec["q2"]
    lw -= np.max(lw)
    p = np.exp(lw)
    p /= np.sum(p)
    mean_x = float(np.sum(p * spec["x"]))
    mean_q2 = float(np.sum(p * spec["q2"]))
    var_q2 = float(np.sum(p * ((spec["q2"] - mean_q2) ** 2)))
    return mean_x, float(((beta_lamV ** 2) * var_q2) / (4.0 * N))


def coherent_state_vec(j2, n_vec):
    sp = spinor_from_n(n_vec)
    u, v = sp[0], sp[1]
    dim = j2 + 1
    vec = np.zeros(dim, dtype=np.complex128)
    for k in range(dim):
        vec[k] = math.exp(0.5 * (_LF[j2] - _LF[k] - _LF[j2 - k])) * (u ** k) * (v ** (j2 - k))
    return vec


def deformed_tet_normals(delta):
    ca = 1.0 / math.sqrt(3.0)
    sa = math.sqrt(2.0 / 3.0)
    phi = 0.5 * PI + delta
    normals = np.array([
        [+sa, 0.0, +ca],
        [-sa, 0.0, +ca],
        [+sa * math.cos(phi), +sa * math.sin(phi), -ca],
        [-sa * math.cos(phi), -sa * math.sin(phi), -ca],
    ], dtype=np.float64)
    assert float(np.linalg.norm(normals.sum(axis=0))) < 1e-14
    return normals


def build_equal_j_tet_ops(j2):
    j = 0.5 * j2
    dim = j2 + 1
    jj1 = j * (j + 1.0)
    ks = np.arange(dim, dtype=np.float64)
    D12 = np.diag(0.5 * (ks * (ks + 1.0) - 2.0 * jj1))
    D23 = np.zeros((dim, dim), dtype=np.float64)
    for k in range(dim):
        D23[k, k] = -0.25 * k * (k + 1.0)
        if k + 1 < dim:
            a_k = ((k + 1.0) * ((j2 + 1.0) ** 2 - (k + 1.0) ** 2)) / (
                4.0 * math.sqrt((2.0 * k + 1.0) * (2.0 * k + 3.0))
            )
            D23[k, k + 1] = a_k
            D23[k + 1, k] = a_k
    if dim >= 2:
        c0 = np.array([cg_coeff_int(j2, m2, j2, -m2, 0, 0) for m2 in range(-j2, j2 + 1, 2)])
        c1 = np.array([cg_coeff_int(j2, m2, j2, -m2, 2, 0) for m2 in range(-j2, j2 + 1, 2)])
        mv = np.array([0.5 * m2 for m2 in range(-j2, j2 + 1, 2)])
        exact_01 = -math.sqrt(3.0) * float(np.sum(c1 * (-mv) * c0)) * float(np.sum(c1 * mv * c0))
        if exact_01 * D23[0, 1] < 0.0:
            for k in range(dim - 1):
                D23[k, k + 1] *= -1.0
                D23[k + 1, k] *= -1.0
    Q_hat = 1j * (D12 @ D23 - D23 @ D12)
    return D12, D23, Q_hat


def _su2_spin_mats(j):
    d = int(round(2.0 * j)) + 1
    ms = np.array([j - k for k in range(d)], dtype=np.float64)
    Jz = np.diag(ms).astype(np.complex128)
    Jp = np.zeros((d, d), dtype=np.complex128)
    for k in range(d - 1):
        m = ms[k + 1]
        Jp[k, k + 1] = math.sqrt(j * (j + 1.0) - m * (m + 1.0))
    Jm = Jp.conj().T
    return 0.5 * (Jp + Jm), -0.5j * (Jp - Jm), Jz


def _wigner_D(k, u):
    c = max(-1.0, min(1.0, 0.5 * float(np.trace(u).real)))
    s_vec = np.array([
        -0.5 * float((u[0, 1] + u[1, 0]).imag),
        -0.5 * float((u[0, 1] - u[1, 0]).real),
        -0.5 * float((u[0, 0] - u[1, 1]).imag),
    ], dtype=np.float64)
    s = float(np.linalg.norm(s_vec))
    if s < 1e-14:
        return np.eye(int(round(2.0 * k)) + 1, dtype=np.complex128)
    th = 2.0 * math.atan2(s, c)
    n = s_vec / s
    Jx, Jy, Jz = _su2_spin_mats(k)
    vals, vecs = linalg.eigh(n[0] * Jx + n[1] * Jy + n[2] * Jz)
    return (vecs * np.exp(-1j * th * vals)[None, :]) @ vecs.conj().T


def _cg_max_m1(j1, j2, k, m):
    m2 = m - j1
    if abs(m2) > j2 + 1e-9 or abs(m) > k + 1e-9:
        return 0.0
    lg = math.lgamma
    num = math.log(2.0 * k + 1.0) + lg(2.0 * j1 + 1.0) + lg(j2 + k - j1 + 1.0) + lg(k + m + 1.0) + lg(j2 - m2 + 1.0)
    den = lg(j1 + j2 + k + 2.0) + lg(j1 + j2 - k + 1.0) + lg(j1 + k - j2 + 1.0) + lg(k - m + 1.0) + lg(j2 + m2 + 1.0)
    return math.exp(0.5 * (num - den))


def _coh_Jm(j, xi_v):
    tj = int(round(2.0 * j))
    lg = math.lgamma
    return np.array(
        [math.exp(0.5 * (lg(tj + 1) - lg(tj - i + 1) - lg(i + 1))) * (xi_v[0] ** (tj - i)) * (xi_v[1] ** i) for i in range(tj + 1)],
        dtype=np.complex128,
    )


def ls_intertwiner_and_Q_general(js, xis):
    """Exact O(j^2) Livine-Speziale coherent intertwiner c_k and tridiagonal Q_{123}."""
    j1, j2, j3, j4 = js
    xi1, xi2, xi3, xi4 = xis
    u1, u3 = np.column_stack([xi1, J_spinor(xi1)]), np.column_stack([xi3, J_spinor(xi3)])
    v2, v4 = _coh_Jm(j2, u1.conj().T @ xi2), _coh_Jm(j4, u3.conj().T @ xi4)
    kmin, kmax = max(abs(j1 - j2), abs(j3 - j4)), min(j1 + j2, j3 + j4)
    ks = [kmin + i for i in range(int(round(kmax - kmin)) + 1)]
    u_rel = u1.conj().T @ u3
    ck = np.zeros(len(ks), dtype=np.complex128)
    for ik, k in enumerate(ks):
        dk = int(round(2.0 * k)) + 1
        p12, p34 = np.zeros(dk, dtype=np.complex128), np.zeros(dk, dtype=np.complex128)
        for im in range(dk):
            m = k - im
            if abs(m - j1) <= j2 + 1e-9:
                p12[im] = _cg_max_m1(j1, j2, k, m) * v2[int(round(j2 - (m - j1)))]
            if abs(m - j3) <= j4 + 1e-9:
                p34[im] = _cg_max_m1(j3, j4, k, m) * v4[int(round(j4 - (m - j3)))]
        vr = _wigner_D(k, u_rel) @ p34
        sgns = np.array([(-1.0) ** i for i in range(dk)], dtype=np.float64)
        ck[ik] = np.sum(sgns * p12 * vr[::-1]) / math.sqrt(2.0 * k + 1.0)
    Q = np.zeros((len(ks), len(ks)), dtype=np.complex128)
    for i in range(1, len(ks)):
        k = ks[i]
        num = (
            ((j1 + j2 + 1.0) ** 2 - k * k) * (k * k - (j1 - j2) ** 2)
            * ((j3 + j4 + 1.0) ** 2 - k * k) * (k * k - (j3 - j4) ** 2)
        )
        ak = 0.25 * math.sqrt(max(0.0, num) / (4.0 * k * k - 1.0))
        Q[i, i - 1], Q[i - 1, i] = 1j * ak, -1j * ak
    return ck, Q


def livine_speziale_equal_j_fast(j2, normals):
    j = 0.5 * j2
    xis = [spinor_from_n(normals[a]) for a in range(4)]
    ck, _ = ls_intertwiner_and_Q_general((j, j, j, j), xis)
    return ck / float(np.linalg.norm(ck))


def livine_speziale_equal_j(j2, normals):
    dim = j2 + 1
    psi = [coherent_state_vec(j2, normals[a]) for a in range(4)]
    c = np.zeros(dim, dtype=np.complex128)
    for k in range(dim):
        k2 = 2 * k
        acc = 0.0 + 0.0j
        inv_s = 1.0 / math.sqrt(2.0 * k + 1.0)
        for M in range(-k, k + 1):
            M2 = 2 * M
            A12, A34 = 0.0 + 0.0j, 0.0 + 0.0j
            for i1 in range(max(0, M), min(j2, j2 + M) + 1):
                m1_2 = -j2 + 2 * i1
                m2_2 = M2 - m1_2
                A12 += cg_coeff_int(j2, m1_2, j2, m2_2, k2, M2) * psi[0][i1] * psi[1][(j2 + m2_2) // 2]
            for i3 in range(max(0, -M), min(j2, j2 - M) + 1):
                m3_2 = -j2 + 2 * i3
                m4_2 = -M2 - m3_2
                A34 += cg_coeff_int(j2, m3_2, j2, m4_2, k2, -M2) * psi[2][i3] * psi[3][(j2 + m4_2) // 2]
            acc += (-1.0 if (k - M) % 2 else 1.0) * inv_s * A12 * A34
        c[k] = acc
    return c / float(np.linalg.norm(c))


def part2_volume_ferromagnetic_alignment():
    print("\n=== PART 2: Tetrahedral Q^2 First-Order Ferromagnetic Alignment & Coherent Sharpening ===")
    # 2A. Exact single-face mean-field alignment tensor M_1 (4:1 parallel-to-transverse)
    s3 = 1.0 / math.sqrt(3.0)
    n_reg = np.array([[+s3, +s3, +s3], [+s3, -s3, -s3], [-s3, +s3, -s3], [-s3, -s3, +s3]], dtype=np.float64)
    M1 = np.zeros((3, 3), dtype=np.float64)
    for b, c in [(1, 2), (1, 3), (2, 3)]:
        v = np.cross(n_reg[b], n_reg[c])
        M1 += 0.25 * np.outer(v, v)
    ev_M1 = np.linalg.eigvalsh(M1)
    lam_par = float(n_reg[0] @ M1 @ n_reg[0])
    assert abs(lam_par - 4.0 / 9.0) < 1e-14 and abs(ev_M1[0] - 1.0 / 9.0) < 1e-14

    # 2B. Universal closed-form Landau free energy f_q(x; kappa) = -kappa x^q - s_bin(x)
    # for H_p = -lambda_p |Q|^p (proportional to V^{2p}, Landau degree q = 3p, Kac N^{1-3p}).
    # First verify the tetrahedral isoperimetric bound across 5,000 random closed tetrahedra.
    rng_iso = np.random.default_rng(42)
    q_reg_iso = 4.0 / (3.0 * math.sqrt(3.0))
    iso_max_ratio = 0.0
    for _ in range(5000):
        v_r = rng_iso.normal(size=(3, 3))
        v4_r = -np.sum(v_r, axis=0)
        xbar_r = 0.25 * (sum(float(np.linalg.norm(v_r[k])) for k in range(3)) + float(np.linalg.norm(v4_r)))
        q_r = abs(float(np.dot(v_r[0], np.cross(v_r[1], v_r[2]))))
        iso_max_ratio = max(iso_max_ratio, q_r / (q_reg_iso * (xbar_r ** 3)))
    assert iso_max_ratio <= 1.0 + 1e-12

    def s_bin(x):
        if x <= 0.0:
            return LN2
        if x >= 1.0:
            return 0.0
        return -0.5 * (1.0 + x) * math.log(0.5 * (1.0 + x)) - 0.5 * (1.0 - x) * math.log(0.5 * (1.0 - x))

    mf_universality = []
    for label_p, p_val in [
        ("p=1/2 (linear V)", 0.5),
        ("p=2/3 (V^{4/3})", 2.0 / 3.0),
        ("p=1 (V^2 = |Q|)", 1.0),
        ("p=3/2 (V^3)", 1.5),
        ("p=2 (V^4 = Q^2)", 2.0),
    ]:
        q_val = 3.0 * p_val
        scale_fac = 4.0 * (108.0 ** (0.5 * p_val))
        row_u = {
            "label": label_p, "p": p_val, "volume_power_2p": 2.0 * p_val,
            "landau_degree_q": q_val, "kac_N_exponent": 1.0 - q_val,
            "tilde_lambda_over_kappa": scale_fac,
        }
        if q_val > 2.0 + 1e-12:
            def trans_eq(x, qv=q_val):
                return (1.0 - 1.0 / qv) * x * math.atanh(x) + 0.5 * math.log(1.0 - x * x)
            xc_u = _bisect_root(trans_eq, 1e-5, 1.0 - 1e-13, tol=1e-14)
            kc_u = math.atanh(xc_u) / (q_val * (xc_u ** (q_val - 1.0)))
            xsp_u, ksp_u = _golden_min(lambda x, qv=q_val: math.atanh(x) / (qv * (x ** (qv - 1.0))), 1e-4, 1.0 - 1e-10, tol=1e-12)
            xbr_u, _ = _golden_min(lambda x, qv=q_val, kc=kc_u: kc * (x ** qv) + s_bin(x), 1e-4, xc_u - 1e-6, tol=1e-12)
            df_u = float(-kc_u * (xbr_u ** q_val) - s_bin(xbr_u) + LN2)
            row_u.update({
                "transition_type": "first_order", "x_c": xc_u, "one_minus_x_c": 1.0 - xc_u,
                "asy_one_minus_x_c_2pow": 2.0 ** (-(2.0 * q_val - 1.0)),
                "kappa_c": kc_u, "kappa_c_over_ln2": kc_u / LN2,
                "tilde_lambda_c": scale_fac * kc_u, "asy_tilde_lambda_c": scale_fac * LN2,
                "x_spinodal": xsp_u, "kappa_spinodal": ksp_u, "tilde_lambda_spinodal": scale_fac * ksp_u,
                "x_barrier": xbr_u, "barrier_df": df_u, "trans_eq_residual": abs(trans_eq(xc_u)),
            })
        elif abs(q_val - 2.0) < 1e-12:
            row_u.update({
                "transition_type": "second_order_curie_weiss",
                "x_c": 0.0, "kappa_c": 0.5, "tilde_lambda_c": 0.5 * scale_fac,
            })
        else:
            row_u.update({
                "transition_type": "no_threshold_smooth_crossover",
                "x_c": 0.0, "kappa_c": 0.0, "tilde_lambda_c": 0.0,
            })
        mf_universality.append(row_u)

    row_p2 = mf_universality[-1]
    x_c = row_p2["x_c"]
    kappa_c = row_p2["kappa_c"]
    lam_tilde_c = row_p2["tilde_lambda_c"]
    x_spin = row_p2["x_spinodal"]
    lam_tilde_spin = row_p2["tilde_lambda_spinodal"]
    x_bar = row_p2["x_barrier"]
    delta_f_bar = row_p2["barrier_df"]
    K_eff_E = 4.0 * kappa_c * (x_c ** 4)
    K_eff_MF = 12.0 * kappa_c * (x_c ** 4)
    assert abs(lam_tilde_c - 299.3327145) < 1e-4 and abs(x_c - 0.9995001) < 1e-5
    assert abs(432.0 * LN2 - lam_tilde_c) / lam_tilde_c < 4e-4
    assert abs(K_eff_MF - 8.29818) < 1e-4

    # 2C. Exact 8-qubit (N = 2, dim 256) commutation [J_a^2, H_tet] = 0
    S_half = tuple(0.5 * s for s in SIGMA)

    def emb8(q_idx, M):
        out = np.array([[1.0 + 0j]], dtype=np.complex128)
        for q in range(8):
            out = np.kron(out, M if q == q_idx else I2)
        return out

    J_raw = [[emb8(2 * a, S_half[c]) + emb8(2 * a + 1, S_half[c]) for c in range(3)] for a in range(4)]
    Ja2_raw = [sum(J_raw[a][c] @ J_raw[a][c] for c in range(3)) for a in range(4)]
    Jtot2_raw = sum(sum(J_raw[a][c] for a in range(4)) @ sum(J_raw[a][c] for a in range(4)) for c in range(3))
    EPS3 = [(0, 1, 2, 1.0), (1, 2, 0, 1.0), (2, 0, 1, 1.0), (0, 2, 1, -1.0), (2, 1, 0, -1.0), (1, 0, 2, -1.0)]
    Qsym2 = np.zeros((256, 256), dtype=np.complex128)
    for f1, f2, f3 in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]:
        Qop = sum(sgn * (J_raw[f1][a] @ J_raw[f2][b] @ J_raw[f3][c]) for a, b, c, sgn in EPS3)
        Qsym2 += 0.25 * (Qop @ Qop)
    comm_err_N2 = max(
        max(float(np.linalg.norm(Ja2_raw[a] @ Jtot2_raw - Jtot2_raw @ Ja2_raw[a])),
            float(np.linalg.norm(Ja2_raw[a] @ Qsym2 - Qsym2 @ Ja2_raw[a])))
        for a in range(4)
    )
    assert comm_err_N2 < 1e-13

    # 2D. Exact closed-sector Schur-Weyl thermodynamics across N = 2..32
    sw_rows, specs_cache = [], {}
    lam_curve_grid = np.linspace(50.0, 340.0, 60)
    curves_by_N = {}
    for N in [2, 4, 6, 8, 12, 16, 32]:
        spec = _build_closed_Q2_spectrum(N)
        assert spec["gs_js"] == [0.5 * N] * 4
        if N in (4, 8, 16, 32):
            specs_cache[N] = spec
        if N in (8, 16, 32):
            curves_by_N[str(N)] = {
                "lam_tilde": lam_curve_grid.tolist(),
                "mean_x": [_eval_Q2_thermo(spec, lt)[0] for lt in lam_curve_grid],
            }
        grid = np.linspace(1.0, 350.0, 120)
        cvs = [_eval_Q2_thermo(spec, lt)[1] for lt in grid]
        idx_pk = int(np.argmax(cvs))
        lam_cv, neg_cv_pk = _golden_min(
            lambda lt: -_eval_Q2_thermo(spec, lt)[1],
            float(grid[max(0, idx_pk - 2)]), float(grid[min(len(grid) - 1, idx_pk + 2)]), tol=1e-6,
        )
        x_lo, _ = _eval_Q2_thermo(spec, 0.90 * lam_cv)
        x_hi, _ = _eval_Q2_thermo(spec, 1.10 * lam_cv)
        flip_frac = spec["delta_q2_flip"] / spec["q2_max"]
        sw_rows.append({
            "N": N, "n_blocks": spec["n_blocks"], "catalan_2N_log10": spec["catalan_2N_log10"],
            "N_times_flip_frac": N * flip_frac, "lam_tilde_c": lam_cv, "Cv_peak": -neg_cv_pk,
            "mean_x_0p9": x_lo, "mean_x_1p1": x_hi,
            "K_eff_E": (lam_cv / (N ** 5)) * spec["q2_max"] / N,
        })
    assert abs(sw_rows[-1]["lam_tilde_c"] - 249.40) < 0.05

    # 2D-ii. Exact finite-N closed-sector universality across H_p = -lambda_p |Q|^p (and signed -lambda_1 Q)
    def eval_thermo_power(spec, p_val, kappa_val, signed_odd=False):
        N_s = spec["N"]
        q_val = 3.0 * p_val
        scale_fac = 4.0 * (108.0 ** (0.5 * p_val))
        beta_lam = (scale_fac * kappa_val) * (N_s ** (1.0 - q_val))
        q_abs = np.sqrt(np.maximum(0.0, spec["q2"]))
        if not signed_odd:
            E_pow = np.power(q_abs, p_val)
            lw = spec["log_w"] + beta_lam * E_pow
            lw -= np.max(lw)
            w = np.exp(lw); w /= np.sum(w)
            mean_x = float(np.sum(w * spec["x"]))
            mean_E = float(np.sum(w * E_pow))
            var_E = float(np.sum(w * ((E_pow - mean_E) ** 2)))
            return mean_x, float(((beta_lam ** 2) * var_E) / (4.0 * N_s)), None
        aq = beta_lam * q_abs
        pos_mask = q_abs > 1e-12
        log_fac = np.where(pos_mask, aq + np.log(0.5 * (1.0 + np.exp(-2.0 * np.minimum(aq, 350.0)))), 0.0)
        lw = spec["log_w"] + log_fac
        lw -= np.max(lw)
        w = np.exp(lw); w /= np.sum(w)
        mean_x = float(np.sum(w * spec["x"]))
        p_neg = np.where(pos_mask, 1.0 / (1.0 + np.exp(np.minimum(2.0 * aq, 700.0))), 0.5)
        p_wrong = float(np.sum(w * p_neg))
        mean_Q = float(np.sum(w * np.where(pos_mask, q_abs * np.tanh(aq), 0.0)))
        mean_Q2 = float(np.sum(w * spec["q2"]))
        return mean_x, float(((beta_lam ** 2) * max(0.0, mean_Q2 - mean_Q * mean_Q)) / (4.0 * N_s)), p_wrong

    finite_N_universality = {}
    for key_u, p_u, signed_u in [
        ("p_0p5_linear_V", 0.5, False),
        ("p_0p667_V43", 2.0 / 3.0, False),
        ("p_1_V2_absQ", 1.0, False),
        ("p_1_signed_Q_poly", 1.0, True),
        ("p_2_V4_Q2_S3", 2.0, False),
    ]:
        u_rows = []
        for N_u in (4, 8, 16, 32):
            spec_u = specs_cache[N_u]
            k_grid = np.linspace(0.05, 1.50, 146)
            cvs_u = [eval_thermo_power(spec_u, p_u, float(kv), signed_odd=signed_u)[1] for kv in k_grid]
            ipk = int(np.argmax(cvs_u))
            k_pk, neg_cv = _golden_min(
                lambda kv: -eval_thermo_power(spec_u, p_u, float(kv), signed_odd=signed_u)[1],
                float(k_grid[max(0, ipk - 2)]), float(k_grid[min(len(k_grid) - 1, ipk + 2)]), tol=1e-6,
            )
            x_lo_u, _, _ = eval_thermo_power(spec_u, p_u, 0.90 * k_pk, signed_odd=signed_u)
            x_hi_u, _, p_wr_hi = eval_thermo_power(spec_u, p_u, 1.10 * k_pk, signed_odd=signed_u)
            x_1_u, _, p_wr_1 = eval_thermo_power(spec_u, p_u, 1.00, signed_odd=signed_u)
            rec_u = {
                "N": N_u, "kappa_peak": k_pk, "Cv_peak": -neg_cv,
                "x_at_0p9_kpk": x_lo_u, "x_at_1p1_kpk": x_hi_u,
                "jump_pm10pct": x_hi_u - x_lo_u, "x_at_kappa_1p0": x_1_u,
            }
            if signed_u:
                rec_u["P_wrong_orient_at_1p1_kpk"] = p_wr_hi
                rec_u["P_wrong_orient_at_kappa_1p0"] = p_wr_1
            u_rows.append(rec_u)
        finite_N_universality[key_u] = u_rows
    assert finite_N_universality["p_1_V2_absQ"][-1]["jump_pm10pct"] > 0.65
    assert finite_N_universality["p_1_signed_Q_poly"][-1]["P_wrong_orient_at_1p1_kpk"] < 5e-4

    # Metropolis-Hastings MC hysteresis check at N = 16, 32
    rng = np.random.default_rng(2026)
    mc_hyst = {}
    for N in [16, 32]:
        lam_c = [r for r in sw_rows if r["N"] == N][0]["lam_tilde_c"]
        beta_lamV = lam_c / (N ** 5)
        j2_vals = list(range(0, N + 1, 2))
        lm_map = {j2: math.log(ballot_multiplicity(N, j2)) for j2 in j2_vals}
        lt_cache = {}

        def log_tr(js_sorted):
            if js_sorted not in lt_cache:
                q2_ev = _q_eigs_sq_closed_tet(*(0.5 * v for v in js_sorted))
                if len(q2_ev) == 0:
                    lt_cache[js_sorted] = -1e300
                else:
                    a = beta_lamV * q2_ev
                    am = float(np.max(a))
                    lt_cache[js_sorted] = am + math.log(float(np.sum(np.exp(a - am))))
            return lt_cache[js_sorted]

        def run_mc(init_state, n_steps=16000, burn=4000):
            state = list(init_state)
            cur = sum(lm_map[v] for v in state) + log_tr(tuple(sorted(state)))
            acc_x = 0.0
            for step in range(n_steps):
                cand = state.copy()
                f = int(rng.integers(0, 4))
                nv = cand[f] + (2 if rng.random() < 0.5 else -2)
                if 0 <= nv <= N:
                    cand[f] = nv
                    sc = tuple(sorted(cand))
                    if sc[3] <= sc[0] + sc[1] + sc[2]:
                        nw = sum(lm_map[v] for v in cand) + log_tr(sc)
                        if nw >= cur or math.log(rng.random()) < (nw - cur):
                            state, cur = cand, nw
                if step >= burn:
                    acc_x += sum(state) / (4.0 * N)
            return acc_x / (n_steps - burn)

        x_dis = run_mc([2, 2, 2, 2])
        x_ord = run_mc([N, N, N, N])
        assert x_ord - x_dis > 0.65
        mc_hyst[f"N_{N}"] = {"lam_tilde_c": lam_c, "x_dis": x_dis, "x_ord": x_ord, "gap": x_ord - x_dis}

    # 2E. Coherent Livine-Speziale regular tetrahedron angular sharpening (N = 1..128)
    # Cross-check O(j^2) rotational-frame evaluator against brute-force CG sum at N = 1..8
    n_reg_ls = deformed_tet_normals(0.0)
    n_def_ls = deformed_tet_normals(0.02)
    sin_th_reg = math.sqrt(8.0 / 9.0)
    for N_chk in (1, 2, 4, 8):
        c_brute = livine_speziale_equal_j(N_chk, n_reg_ls)
        c_fast = livine_speziale_equal_j_fast(N_chk, n_reg_ls)
        assert abs(abs(np.vdot(c_brute, c_fast)) - 1.0) < 1e-13

    def eval_ls_point(N):
        j = 0.5 * N
        jj1 = j * (j + 1.0)
        D12, _, Q_hat = build_equal_j_tet_ops(N)
        iota0 = livine_speziale_equal_j_fast(N, n_reg_ls)
        iotad = livine_speziale_equal_j_fast(N, n_def_ls)
        mean_d12 = float(np.real(np.vdot(iota0, D12 @ iota0)))
        var_d12 = float(np.real(np.vdot(iota0, (D12 @ D12) @ iota0))) - mean_d12 ** 2
        sigma_th_tet = math.sqrt(max(0.0, var_d12)) / (jj1 * sin_th_reg)
        q_eigs, q_vecs = np.linalg.eigh(Q_hat)
        vol_eigs = (math.sqrt(2.0) / 3.0) * np.sqrt(np.abs(q_eigs))
        probs = np.abs(q_vecs.conj().T @ iota0) ** 2
        mean_vol = float(np.sum(probs * vol_eigs))
        rel_sig_vol = math.sqrt(max(0.0, float(np.sum(probs * ((vol_eigs - mean_vol) ** 2))))) / mean_vol
        ov_sq = float(abs(np.vdot(iota0, iotad)) ** 2)
        k_eff = -math.log(ov_sq) / (0.02 ** 2)
        return {
            "N": N, "j": j, "dim_H_tet": N + 1,
            "sigma_theta_face": math.sqrt(2.0 / N),
            "glue_closure_err": 2.0 / math.sqrt(N),
            "cos_theta_12": mean_d12 / jj1,
            "sigma_theta_tet": sigma_th_tet,
            "sigma_twist": 1.0 / math.sqrt(2.0 * k_eff),
            "k_eff_over_j": k_eff / j,
            "rel_sigma_vol": rel_sig_vol,
        }

    ls_rows = [eval_ls_point(N) for N in [1, 2, 4, 8, 16, 32, 64, 128]]
    # Exact first-principles dihedral crossover directly from sigma_theta_tet(N)
    pt_14, pt_15 = eval_ls_point(14), eval_ls_point(15)
    pt_98, pt_99 = eval_ls_point(98), eval_ls_point(99)
    assert pt_14["sigma_theta_tet"] > 0.25 > pt_15["sigma_theta_tet"]
    assert pt_98["sigma_theta_tet"] > 0.10 > pt_99["sigma_theta_tet"]
    n_onset = 15
    n_class = 99

    slope_tet_32_64 = math.log(ls_rows[6]["sigma_theta_tet"] / ls_rows[5]["sigma_theta_tet"]) / LN2
    slope_tw_32_64 = math.log(ls_rows[6]["sigma_twist"] / ls_rows[5]["sigma_twist"]) / LN2
    slope_vol_32_64 = math.log(ls_rows[6]["rel_sigma_vol"] / ls_rows[5]["rel_sigma_vol"]) / LN2
    slope_tet_64_128 = math.log(ls_rows[7]["sigma_theta_tet"] / ls_rows[6]["sigma_theta_tet"]) / LN2
    slope_tw_64_128 = math.log(ls_rows[7]["sigma_twist"] / ls_rows[6]["sigma_twist"]) / LN2
    slope_vol_64_128 = math.log(ls_rows[7]["rel_sigma_vol"] / ls_rows[6]["rel_sigma_vol"]) / LN2

    gamma_M = solve_lqg_partition_root("DL_m_pm_j", "casimir")
    # Equilateral triangle edge length a = sqrt(4 A / sqrt(3)) at N_* = 99
    a_class_tiled_g0 = math.sqrt((4.0 / math.sqrt(3.0)) * n_class * (8.0 * PI * GAMMA_0 * 1.0))
    a_class_coh_g0 = math.sqrt((4.0 / math.sqrt(3.0)) * (8.0 * PI * GAMMA_0 * (0.5 * n_class + 0.5)))
    a_class_coh_gM = math.sqrt((4.0 / math.sqrt(3.0)) * (8.0 * PI * gamma_M * math.sqrt(0.5 * n_class * (0.5 * n_class + 1.0))))

    print(f"  Mean-field Q^2: lam_tilde_c={lam_tilde_c:.2f}, x_c={x_c:.6f}, K_eff^MF={K_eff_MF:.2f} (4.15 K_c), spinodal={lam_tilde_spin:.2f}")
    print(f"  Exact SW N=32: lam_tilde_c={sw_rows[-1]['lam_tilde_c']:.2f}, jump {sw_rows[-1]['mean_x_0p9']:.3f}->{sw_rows[-1]['mean_x_1p1']:.4f}, MC hyst={mc_hyst['N_32']['gap']:.3f}")
    print(f"  LS bundling (64->128 slopes): tet={slope_tet_64_128:.4f}, twist={slope_tw_64_128:.4f}, vol={slope_vol_64_128:.4f}; exact N_onset={n_onset} ({pt_15['sigma_theta_tet']:.4f} rad), N_*={n_class} ({pt_99['sigma_theta_tet']:.5f} rad)")

    return {
        "M1_parallel_eig": lam_par, "M1_perp_eig": float(ev_M1[0]),
        "N2_8qubit_comm_err": comm_err_N2,
        "tetrahedron_isoperimetric_max_ratio_5000": iso_max_ratio,
        "mean_field_universality": mf_universality,
        "finite_N_universality": finite_N_universality,
        "mean_field": {
            "lam_tilde_c": lam_tilde_c, "lam_tilde_spinodal": lam_tilde_spin,
            "x_spinodal": x_spin, "x_c": x_c, "x_barrier": x_bar,
            "barrier_df": delta_f_bar, "K_eff_E": K_eff_E, "K_eff_MF": K_eff_MF,
            "ratio_K_eff_MF_over_Kc": K_eff_MF / 2.0,
        },
        "exact_closed_schur_weyl": sw_rows,
        "exact_order_curves": curves_by_N,
        "mc_hysteresis": mc_hyst,
        "coherent_ls_bundling": ls_rows,
        "ls_local_slopes_32_64": {
            "sigma_theta_face": -0.5, "sigma_theta_tet": slope_tet_32_64,
            "sigma_twist": slope_tw_32_64, "rel_sigma_vol": slope_vol_32_64,
        },
        "ls_local_slopes_64_128": {
            "sigma_theta_face": -0.5, "sigma_theta_tet": slope_tet_64_128,
            "sigma_twist": slope_tw_64_128, "rel_sigma_vol": slope_vol_64_128,
        },
        "crossover_scales": {
            "definition": "exact Livine-Speziale dihedral width sigma_theta_tet(N)",
            "N_onset_0p25rad": n_onset,
            "sigma_tet_at_N14": pt_14["sigma_theta_tet"],
            "sigma_tet_at_N15": pt_15["sigma_theta_tet"],
            "N_classical_0p10rad": n_class,
            "sigma_tet_at_N98": pt_98["sigma_theta_tet"],
            "sigma_tet_at_N99": pt_99["sigma_theta_tet"],
            "a_class_weyl_tiled_g0_lP": a_class_tiled_g0,
            "a_class_coh_weyl_g0_lP": a_class_coh_g0,
            "a_class_coh_casimir_gM_lP": a_class_coh_gM,
        },
    }


# ==============================================================================
# PART 3: CAUSAL ORIENTATION PROJECTOR, GRAVITON MASS SUPPRESSION & 1/L^2 PROP
# ==============================================================================

def exact_analytic_44_grad_hess(geom, xi, g0, z0, gamma):
    N = 44
    S0 = 0.0 + 0.0j
    grad = np.zeros(N, dtype=np.complex128)
    H = np.zeros((N, N), dtype=np.complex128)
    M_meas = 1.0
    for ie, (a, b) in enumerate(geom["edges"]):
        j = geom["A"][(a, b)]
        z0e = z0[(a, b)]
        w0e = J_spinor(z0e)
        Za, Zb = g0[a].conj().T @ z0e, g0[b].conj().T @ z0e
        wa, wb = g0[a].conj().T @ w0e, g0[b].conj().T @ w0e
        Na, Nb = float(np.vdot(Za, Za).real), float(np.vdot(Zb, Zb).real)
        M_meas *= 1.0 / (Na * Nb)
        xi_a, eta_b = xi[(a, b)], J_spinor(xi[(b, a)])
        c1, c2 = np.vdot(xi_a, Za), np.vdot(Zb, eta_b)
        S0 += j * (2.0 * np.log((c1 * c2) / math.sqrt(Na * Nb)) + 1j * gamma * math.log(Nb / Na))
        iu, iv = 24 + 2 * ie, 24 + 2 * ie + 1
        vars_a = ([(6 * (a - 1) + k, Td_SL2C[k] @ Za, k) for k in range(6)] if a > 0 else []) + [(iu, wa, -1), (iv, 1j * wa, -2)]
        vars_b = ([(6 * (b - 1) + k, Td_SL2C[k] @ Zb, k) for k in range(6)] if b > 0 else []) + [(iu, wb, -1), (iv, 1j * wb, -2)]

        def add_Z_terms(Z, wZ, vlist, xi_vec, is_lin, logN_c):
            c = np.vdot(xi_vec, Z) if is_lin else np.vdot(Z, xi_vec)
            Nval = float(np.vdot(Z, Z).real)
            m = len(vlist)
            dc = np.array([(np.vdot(xi_vec, dZ) if is_lin else np.vdot(dZ, xi_vec)) / c for _, dZ, _ in vlist])
            dN = np.array([(np.vdot(dZ, Z) + np.vdot(Z, dZ)) / Nval for _, dZ, _ in vlist])
            for p, (ip, _, _) in enumerate(vlist):
                grad[ip] += j * (2.0 * dc[p] + logN_c * dN[p])
            for p, (ip, dZp, kp) in enumerate(vlist):
                for q in range(p, m):
                    iq, dZq, kq = vlist[q]
                    if kp >= 0 and kq >= 0:
                        d2Z = 0.5 * (Td_SL2C[kp] @ Td_SL2C[kq] + Td_SL2C[kq] @ Td_SL2C[kp]) @ Z
                    elif kp >= 0 and kq < 0:
                        d2Z = Td_SL2C[kp] @ (wZ if kq == -1 else 1j * wZ)
                    elif kp < 0 and kq >= 0:
                        d2Z = Td_SL2C[kq] @ (wZ if kp == -1 else 1j * wZ)
                    else:
                        d2Z = np.zeros(2, dtype=np.complex128)
                    d2c = (np.vdot(xi_vec, d2Z) if is_lin else np.vdot(d2Z, xi_vec)) / c - dc[p] * dc[q]
                    d2N = (np.vdot(d2Z, Z) + np.vdot(Z, d2Z) + np.vdot(dZp, dZq) + np.vdot(dZq, dZp)) / Nval - dN[p] * dN[q]
                    val = j * (2.0 * d2c + logN_c * d2N)
                    H[ip, iq] += val
                    if ip != iq:
                        H[iq, ip] += val

        add_Z_terms(Za, wa, vars_a, xi_a, True, -(1.0 + 1j * gamma))
        add_Z_terms(Zb, wb, vars_b, eta_b, False, -(1.0 - 1j * gamma))
    return S0, grad, H, M_meas


def exact_114_eprl_hessian(geom, xi, g0, z0, gamma):
    S0, grad44, H44, M_meas = exact_analytic_44_grad_hess(geom, xi, g0, z0, gamma)
    H_xB = np.zeros((44, 70), dtype=np.complex128)
    H_BB = np.zeros((70, 70), dtype=np.complex128)
    grad_B = np.zeros(70, dtype=np.complex128)
    for ie, (a, b) in enumerate(FACES):
        j_val = geom["A"][(a, b)]
        z0e = z0[(a, b)]
        w0e = J_spinor(z0e)
        Za, Zb = g0[a].conj().T @ z0e, g0[b].conj().T @ z0e
        wa, wb = g0[a].conj().T @ w0e, g0[b].conj().T @ w0e
        xi_a, eta_b = xi[(a, b)], J_spinor(xi[(b, a)])
        Na, Nb = float(np.vdot(Za, Za).real), float(np.vdot(Zb, Zb).real)
        c1, c2 = np.vdot(xi_a, Za), np.vdot(Zb, eta_b)
        grad_B[ie] = 2.0 * np.log((c1 * c2) / math.sqrt(Na * Nb)) + 1j * gamma * math.log(Nb / Na)
        iu_z, iv_z = 24 + 2 * ie, 24 + 2 * ie + 1

        def add_slot(tet_idx, s_pair, Z, wZ, s_vec, is_lin, logN_c):
            c = np.vdot(s_vec, Z) if is_lin else np.vdot(Z, s_vec)
            Nval = float(np.vdot(Z, Z).real)
            zv = ([(6 * (tet_idx - 1) + k, Td_SL2C[k] @ Z) for k in range(6)] if tet_idx > 0 else []) + [(iu_z, wZ), (iv_z, 1j * wZ)]
            bs = 10 + 3 * DP_IDX[s_pair]
            sv = [(bs + k, -0.5j * (SIGMA[k] @ s_vec), k) for k in range(3)]
            dcs = np.array([(np.vdot(ds, Z) if is_lin else np.vdot(Z, ds)) / c for _, ds, _ in sv])
            for p, (ip, _, _) in enumerate(sv):
                grad_B[ip] += j_val * 2.0 * dcs[p]
                H_BB[ie, ip] += 2.0 * dcs[p]
                H_BB[ip, ie] += 2.0 * dcs[p]
            for p, (ip, _, kp) in enumerate(sv):
                for q in range(p, 3):
                    iq, _, kq = sv[q]
                    d2s = -0.25 * s_vec if kp == kq else np.zeros(2, dtype=np.complex128)
                    d2c = (np.vdot(d2s, Z) if is_lin else np.vdot(Z, d2s)) / c - dcs[p] * dcs[q]
                    val = j_val * 2.0 * d2c
                    H_BB[ip, iq] += val
                    if ip != iq:
                        H_BB[iq, ip] += val
            for iz, dZ in zv:
                dcz = (np.vdot(s_vec, dZ) if is_lin else np.vdot(dZ, s_vec)) / c
                dNz = (np.vdot(dZ, Z) + np.vdot(Z, dZ)) / Nval
                H_xB[iz, ie] += 2.0 * dcz + logN_c * dNz
                for p, (ip, ds, _) in enumerate(sv):
                    H_xB[iz, ip] += j_val * 2.0 * ((np.vdot(ds, dZ) if is_lin else np.vdot(dZ, ds)) / c - dcz * dcs[p])

        add_slot(a, (a, b), Za, wa, xi_a, True, -(1.0 + 1j * gamma))
        add_slot(b, (b, a), Zb, wb, eta_b, False, -(1.0 - 1j * gamma))
    return S0, grad44, H44, M_meas, grad_B, H_xB, H_BB


def compute_ls_intertwiner_norm_hessian(geom):
    M_LS = np.zeros((10, 10), dtype=np.float64)
    for a in range(5):
        K_a = np.zeros((3, 3), dtype=np.float64)
        B_a = np.zeros((3, 10), dtype=np.float64)
        for ie, (x, y) in enumerate(FACES):
            if x == a or y == a:
                b = y if x == a else x
                n = geom["n_ab"][(a, b)]
                j = geom["A"][(x, y)]
                K_a += 0.5 * j * (np.eye(3) - np.outer(n, n))
                B_a[:, ie] = n
        M_LS += 0.5 * B_a.T @ linalg.inv(K_a) @ B_a
    return M_LS


def build_curved_K_ring(K, eps_target, A_star_target=4.0):
    R2 = math.sqrt(4.0 * A_star_target / (3.0 * math.sqrt(3.0)))
    r2 = 0.5 * R2
    p0 = np.array([0.0, R2, 0.0, 0.0])
    p1 = np.array([0.0, -0.5 * R2, +0.5 * math.sqrt(3.0) * R2, 0.0])
    p2 = np.array([0.0, -0.5 * R2, -0.5 * math.sqrt(3.0) * R2, 0.0])
    h_big, h_sm = 0.60 * r2, 0.30 * r2
    M = K // 2
    eta_thin = 0.80 / float(K - 2)
    th_tk = 0.40 + 0.5 * eps_target
    heights = [h_big if (m % 2 == 0) else h_sm for m in range(K)]
    spec = []
    for v in range(M - 1):
        spec.append((heights[v], heights[v + 1], eta_thin, False, +1.0))
    spec.append((heights[M - 1], heights[M], th_tk, True, +1.0))
    for v in range(M, K - 1):
        spec.append((heights[v], heights[v + 1], eta_thin, False, -1.0))
    spec.append((heights[K - 1], heights[0], th_tk, True, -1.0))
    simps = []
    for h_in, h_out, ang, is_thick, side_sgn in spec:
        if not is_thick:
            if side_sgn > 0.0:
                if h_in >= h_out:
                    qin, qout = np.array([0.0, 0.0, 0.0, +h_in]), np.array([+h_out * math.sinh(ang), 0.0, 0.0, +h_out * math.cosh(ang)])
                else:
                    qin, qout = np.array([-h_in * math.sinh(ang), 0.0, 0.0, +h_in * math.cosh(ang)]), np.array([0.0, 0.0, 0.0, +h_out])
            else:
                if h_in >= h_out:
                    qin, qout = np.array([+h_in * math.sinh(ang), 0.0, 0.0, -h_in * math.cosh(ang)]), np.array([0.0, 0.0, 0.0, -h_out])
                else:
                    qin, qout = np.array([0.0, 0.0, 0.0, -h_in]), np.array([-h_out * math.sinh(ang), 0.0, 0.0, -h_out * math.cosh(ang)])
        else:
            qin = np.array([side_sgn * h_in * math.sinh(0.5 * ang), 0.0, 0.0, side_sgn * h_in * math.cosh(0.5 * ang)])
            qout = np.array([side_sgn * h_out * math.sinh(0.5 * ang), 0.0, 0.0, -side_sgn * h_out * math.cosh(0.5 * ang)])
        simps.append(lorentz_simplex_geometry(np.array([qin, qout, p0, p1, p2], dtype=np.float64)))
    assert abs(sum(s["Theta"][(0, 1)] for s in simps) - eps_target) < 1e-13
    return simps


def analyze_curved_K4_ring(eps_target, gamma):
    K = 4
    simps = build_curved_K_ring(K, eps_target=eps_target)
    g_ring = [[g.copy() for g in s["g_plus"]] for s in simps]
    n_ring = [dict(s["n_ab"]) for s in simps]
    for m in range(K):
        vp, vn = (m - 1) % K, m
        u_m = su2_from_frame_match(
            [-n_ring[vp][(0, 1)]] + [-n_ring[vp][(0, k)] for k in (2, 3, 4)],
            [+n_ring[vn][(1, 0)]] + [+n_ring[vn][(1, k)] for k in (2, 3, 4)],
        )
        g_ring[vp][0] = g_ring[vp][0] @ u_m.conj().T
        for b in (1, 2, 3, 4):
            M_r = u_m @ sum(n_ring[vp][(0, b)][c] * SIGMA[c] for c in range(3)) @ u_m.conj().T
            n_ring[vp][(0, b)] = np.array([0.5 * float(np.trace(M_r @ SIGMA[c]).real) for c in range(3)])
    dir_edges = [(1, 0), (1, 2), (1, 3), (1, 4), (2, 0), (3, 0), (4, 0), (2, 3), (2, 4), (3, 4)]
    psi_int = [{} for _ in range(K)]
    psi_int[0][0] = spinor_from_n(n_ring[0][(1, 0)])
    for v in range(K - 1):
        raw = linalg.inv(linalg.inv(g_ring[v][1]) @ g_ring[v][0]) @ psi_int[v][0]
        psi_int[v + 1][0] = raw / np.linalg.norm(raw)
    raw_back = linalg.inv(linalg.inv(g_ring[K - 1][1]) @ g_ring[K - 1][0]) @ psi_int[K - 1][0]
    raw_back /= np.linalg.norm(raw_back)
    if np.vdot(psi_int[0][0], raw_back).real < 0.0:
        g_ring[K - 1][0] = -g_ring[K - 1][0]
    for m in range(K):
        for k in (2, 3, 4):
            psi_int[m][k] = spinor_from_n(n_ring[m][(1, k)])

    n_faces = 1 + 6 * K
    A_faces = np.zeros(n_faces, dtype=np.float64)
    pure_map = {(2, 3): 0, (2, 4): 1, (3, 4): 2}
    edge_data = []
    for v in range(K):
        s_v, m_in, m_out = simps[v], v, (v + 1) % K
        for a, b in dir_edges:
            key = (min(a, b), max(a, b))
            j_val = s_v["A"][key]
            gab = linalg.inv(g_ring[v][a]) @ g_ring[v][b]
            if (a, b) == (1, 0):
                f_idx, s1_src, s2_src = 0, ("int", m_in, 0), ("int", m_out, 0)
                s1_vec = psi_int[m_in][0]
            elif a == 1 and b in (2, 3, 4):
                f_idx, s1_src, s1_vec = 1 + 3 * m_in + (b - 2), ("int", m_in, b), psi_int[m_in][b]
                s2_vec = linalg.inv(gab) @ s1_vec
                s2_vec /= np.linalg.norm(s2_vec)
                s2_src = ("bdy", s2_vec)
            elif b == 0 and a in (2, 3, 4):
                f_idx, s2_src, s2_vec = 1 + 3 * m_out + (a - 2), ("int", m_out, a), psi_int[m_out][a]
                s1_vec = gab @ s2_vec
                s1_vec /= np.linalg.norm(s1_vec)
                s1_src = ("bdy", s1_vec)
            else:
                f_idx = 1 + 3 * K + 3 * v + pure_map[(a, b)]
                s1_vec = spinor_from_n(n_ring[v][(a, b)])
                s2_vec = linalg.inv(gab) @ s1_vec
                s2_vec /= np.linalg.norm(s2_vec)
                s1_src, s2_src = ("bdy", s1_vec), ("bdy", s2_vec)
            A_faces[f_idx] = j_val
            z0 = linalg.inv(g_ring[v][a].conj().T) @ s1_vec
            z0 /= np.linalg.norm(z0)
            edge_data.append((v, a, b, j_val, f_idx, s1_src, s2_src, z0))

    tet_slot = {0: 0, 2: 1, 3: 2, 4: 3}
    f_slot = {0: 0, 2: 1, 3: 2, 4: 3}
    N_g, N_z, N_tot = 24 * K, 20 * K, 52 * K
    H_bulk = np.zeros((N_tot, N_tot), dtype=np.complex128)
    B_mat = np.zeros((N_tot, n_faces), dtype=np.complex128)

    for ie, (v, a, b, j_val, f_idx, s1_src, s2_src, z0) in enumerate(edge_data):
        w0 = J_spinor(z0)
        Za, Zb = g_ring[v][a].conj().T @ z0, g_ring[v][b].conj().T @ z0
        wa, wb = g_ring[v][a].conj().T @ w0, g_ring[v][b].conj().T @ w0
        s1 = psi_int[s1_src[1]][s1_src[2]] if s1_src[0] == "int" else s1_src[1]
        s2 = psi_int[s2_src[1]][s2_src[2]] if s2_src[0] == "int" else s2_src[1]
        iu_z, iv_z = N_g + 2 * ie, N_g + 2 * ie + 1

        def add_slot(tet_idx, Z, wZ, s_src, s_vec, is_lin, logN_c):
            c = np.vdot(s_vec, Z) if is_lin else np.vdot(Z, s_vec)
            Nval = float(np.vdot(Z, Z).real)
            zv = ([(24 * v + 6 * tet_slot[tet_idx] + k, Td_SL2C[k] @ Z, k) for k in range(6)] if tet_idx != 1 else []) + [(iu_z, wZ, -1), (iv_z, 1j * wZ, -2)]
            sv = []
            if s_src[0] == "int":
                bs = N_g + N_z + 8 * s_src[1] + 2 * f_slot[s_src[2]]
                ws = J_spinor(s_vec)
                sv = [(bs, ws), (bs + 1, 1j * ws)]
            dcz = np.array([(np.vdot(s_vec, dZ) if is_lin else np.vdot(dZ, s_vec)) / c for _, dZ, _ in zv])
            dNz = np.array([(np.vdot(dZ, Z) + np.vdot(Z, dZ)) / Nval for _, dZ, _ in zv])
            for p, (ip, _, _) in enumerate(zv):
                B_mat[ip, f_idx] += 2.0 * dcz[p] + logN_c * dNz[p]
            for p, (ip, dZp, kp) in enumerate(zv):
                for q in range(p, len(zv)):
                    iq, dZq, kq = zv[q]
                    if kp >= 0 and kq >= 0:
                        d2Z = 0.5 * (Td_SL2C[kp] @ Td_SL2C[kq] + Td_SL2C[kq] @ Td_SL2C[kp]) @ Z
                    elif kp >= 0 and kq < 0:
                        d2Z = Td_SL2C[kp] @ (wZ if kq == -1 else 1j * wZ)
                    elif kp < 0 and kq >= 0:
                        d2Z = Td_SL2C[kq] @ (wZ if kp == -1 else 1j * wZ)
                    else:
                        d2Z = np.zeros(2, dtype=np.complex128)
                    d2c = (np.vdot(s_vec, d2Z) if is_lin else np.vdot(d2Z, s_vec)) / c - dcz[p] * dcz[q]
                    d2N = (np.vdot(d2Z, Z) + np.vdot(Z, d2Z) + np.vdot(dZp, dZq) + np.vdot(dZq, dZp)) / Nval - dNz[p] * dNz[q]
                    val = j_val * (2.0 * d2c + logN_c * d2N)
                    H_bulk[ip, iq] += val
                    if ip != iq:
                        H_bulk[iq, ip] += val
            if sv:
                dcs = np.array([(np.vdot(ds, Z) if is_lin else np.vdot(Z, ds)) / c for _, ds in sv])
                for p, (ip, _) in enumerate(sv):
                    B_mat[ip, f_idx] += 2.0 * dcs[p]
                for p, (ip, _) in enumerate(sv):
                    for q in range(p, 2):
                        iq = sv[q][0]
                        val = j_val * (-2.0 * dcs[p] * dcs[q] - (2.0 if p == q else 0.0))
                        H_bulk[ip, iq] += val
                        if ip != iq:
                            H_bulk[iq, ip] += val
                for p, (ip, dZp, _) in enumerate(zv):
                    for q, (iq, dsq) in enumerate(sv):
                        val = j_val * 2.0 * ((np.vdot(dsq, dZp) if is_lin else np.vdot(dZp, dsq)) / c - dcz[p] * dcs[q])
                        H_bulk[ip, iq] += val
                        if ip != iq:
                            H_bulk[iq, ip] += val

        add_slot(a, Za, wa, s1_src, s1, True, -(1.0 + 1j * gamma))
        add_slot(b, Zb, wb, s2_src, s2, False, -(1.0 - 1j * gamma))

    fixed_idx = []
    for m in range(K):
        bs = N_g + N_z + 8 * m
        fixed_idx.extend([bs, bs + 1, bs + 3])
    keep_idx = [i for i in range(N_tot) if i not in fixed_idx]
    H_dyn, B_dyn = H_bulk[np.ix_(keep_idx, keep_idx)], B_mat[keep_idx, :]
    M_dyn = 0.5 * (B_dyn.T @ linalg.solve(H_dyn, B_dyn) + (B_dyn.T @ linalg.solve(H_dyn, B_dyn)).T)
    H_frz, B_frz = H_bulk[: N_g + N_z, : N_g + N_z], B_mat[: N_g + N_z, :]
    M_frz = 0.5 * (B_frz.T @ linalg.solve(H_frz, B_frz) + (B_frz.T @ linalg.solve(H_frz, B_frz)).T)

    # Folded-sector 16-pattern audit on K = 4 ring
    th01 = [s["Theta"][(0, 1)] for s in simps]
    n_zero_def = 0
    for bits in range(16):
        sgns = [1.0 if ((bits >> k) & 1) else -1.0 for k in range(4)]
        if abs(sum(sg * th for sg, th in zip(sgns, th01))) < 1e-12:
            n_zero_def += 1
    assert n_zero_def == 4

    A_s = float(A_faces[0])
    a_dyn, a_frz = complex(M_dyn[0, 0]), complex(M_frz[0, 0])
    c_dyn, c_frz = float((1.0 / a_dyn).real), float((1.0 / a_frz).real)
    eps_max_dyn = math.sqrt(2.0 * A_s / (c_dyn * gamma * 1000.0))
    eps_max_frz = math.sqrt(2.0 * A_s / (c_frz * gamma * 1000.0))
    return {
        "M00_frz_Re": float(a_frz.real), "M00_frz_Im": float(a_frz.imag),
        "M00_dyn_Re": float(a_dyn.real), "M00_dyn_Im": float(a_dyn.imag),
        "M00_re_suppression": float(a_frz.real / a_dyn.real),
        "c_flat_dyn": c_dyn, "c_flat_frz": c_frz,
        "c_flat_ratio": float(c_frz / c_dyn),
        "eps_max_dyn_rad": eps_max_dyn, "eps_max_frz_rad": eps_max_frz,
        "relax_factor": float(a_dyn.real / a_frz.real),
        "n_zero_deficit_folded_sectors": n_zero_def,
        "simps": simps,
    }


def build_pachner_complex_hessian(coords, simp_vtuples, gamma):
    K = len(simp_vtuples)
    simps = [lorentz_simplex_geometry(coords[list(vt)].copy()) for vt in simp_vtuples]
    g_list = [[g.copy() for g in s["g_plus"]] for s in simps]
    n_list = [dict(s["n_ab"]) for s in simps]

    tet_inc, tri_inc = {}, {}
    for v, vt in enumerate(simp_vtuples):
        for a in range(5):
            gt = tuple(sorted(vt[i] for i in range(5) if i != a))
            tet_inc.setdefault(gt, []).append((v, a))
            for b in range(a + 1, 5):
                tr = tuple(sorted(vt[i] for i in range(5) if i != a and i != b))
                tri_inc.setdefault(tr, []).append((v, a, b))

    int_tets = sorted([t for t, inc in tet_inc.items() if len(inc) == 2])
    bdy_tets = sorted([t for t, inc in tet_inc.items() if len(inc) == 1])
    bdy_tri_set = {tuple(sorted(gt[j] for j in range(4) if j != i)) for gt in bdy_tets for i in range(4)}
    int_tris = sorted([tr for tr in tri_inc.keys() if tr not in bdy_tri_set])
    bdy_tris = sorted(list(bdy_tri_set))
    all_tris = int_tris + bdy_tris
    tri_to_idx = {tr: i for i, tr in enumerate(all_tris)}
    n_int_f, n_faces = len(int_tris), len(all_tris)
    int_tet_idx = {gt: m for m, gt in enumerate(int_tets)}
    int_tet_face_order = [sorted([tuple(sorted(gt[j] for j in range(4) if j != i)) for i in range(4)]) for gt in int_tets]

    psi_int = [{} for _ in int_tets]
    for m, gt in enumerate(int_tets):
        _, (v1, a1) = tet_inc[gt]
        vt1 = simp_vtuples[v1]
        for tr in int_tet_face_order[m]:
            b1 = next(loc for loc in range(5) if loc != a1 and tuple(sorted(vt1[i] for i in range(5) if i != a1 and i != loc)) == tr)
            psi_int[m][tr] = spinor_from_n(n_list[v1][(a1, b1)])

    A_faces = np.zeros(n_faces, dtype=np.float64)
    edge_data = []
    S_regge_total = 0.0
    for v in range(K):
        s_v, vt = simps[v], simp_vtuples[v]
        for a in range(5):
            for b in range(a + 1, 5):
                tr = tuple(sorted(vt[i] for i in range(5) if i != a and i != b))
                f_idx = tri_to_idx[tr]
                j_val = s_v["A"][(a, b)]
                A_faces[f_idx] = j_val
                S_regge_total += j_val * s_v["Theta"][(a, b)]
                gt_a = tuple(sorted(vt[i] for i in range(5) if i != a))
                gt_b = tuple(sorted(vt[i] for i in range(5) if i != b))

                def make_slot(gt_x, loc_x, loc_other, is_s1):
                    targ_n = n_list[v][(loc_x, loc_other)] if is_s1 else -n_list[v][(loc_x, loc_other)]
                    if gt_x in int_tet_idx:
                        m = int_tet_idx[gt_x]
                        p_vec = psi_int[m][tr]
                        if float(np.linalg.norm(bloch_vec(p_vec) - targ_n)) < 1e-10:
                            return ("int_lin", m, tr), p_vec
                        jp = J_spinor(p_vec)
                        assert float(np.linalg.norm(bloch_vec(jp) - targ_n)) < 1e-10
                        return ("int_anti", m, tr), jp
                    sv = spinor_from_n(targ_n)
                    return ("bdy", sv), sv

                s1_src, s1_vec = make_slot(gt_a, a, b, True)
                s2_src, _ = make_slot(gt_b, b, a, False)
                z0 = linalg.inv(g_list[v][a].conj().T) @ s1_vec
                z0 /= np.linalg.norm(z0)
                edge_data.append((v, a, b, j_val, f_idx, s1_src, s2_src, z0))

    n_int_tets = len(int_tets)
    N_g, N_z, N_psi = 24 * K, 20 * K, 8 * n_int_tets
    N_gz, N_tot = N_g + N_z, N_g + N_z + N_psi
    int_face_slot = [{tr: k for k, tr in enumerate(int_tet_face_order[m])} for m in range(n_int_tets)]
    H_bulk = np.zeros((N_tot, N_tot), dtype=np.complex128)
    B_mat = np.zeros((N_tot, n_faces), dtype=np.complex128)

    for ie, (v, a, b, j_val, f_idx, s1_src, s2_src, z0) in enumerate(edge_data):
        w0 = J_spinor(z0)
        Za, Zb = g_list[v][a].conj().T @ z0, g_list[v][b].conj().T @ z0
        wa, wb = g_list[v][a].conj().T @ w0, g_list[v][b].conj().T @ w0
        s1 = psi_int[s1_src[1]][s1_src[2]] if s1_src[0] == "int_lin" else (J_spinor(psi_int[s1_src[1]][s1_src[2]]) if s1_src[0] == "int_anti" else s1_src[1])
        s2 = psi_int[s2_src[1]][s2_src[2]] if s2_src[0] == "int_lin" else (J_spinor(psi_int[s2_src[1]][s2_src[2]]) if s2_src[0] == "int_anti" else s2_src[1])
        iu_z, iv_z = N_g + 2 * ie, N_g + 2 * ie + 1

        def add_slot(tet_idx, Z, wZ, s_src, s_vec, is_lin, logN_c):
            c = np.vdot(s_vec, Z) if is_lin else np.vdot(Z, s_vec)
            Nval = float(np.vdot(Z, Z).real)
            zv = ([(24 * v + 6 * (tet_idx - 1) + k, Td_SL2C[k] @ Z, k) for k in range(6)] if tet_idx > 0 else []) + [(iu_z, wZ, -1), (iv_z, 1j * wZ, -2)]
            sv = []
            if s_src[0] in ("int_lin", "int_anti"):
                bs = N_gz + 8 * s_src[1] + 2 * int_face_slot[s_src[1]][s_src[2]]
                p0 = psi_int[s_src[1]][s_src[2]]
                sv = [(bs, J_spinor(p0)), (bs + 1, +1j * J_spinor(p0))] if s_src[0] == "int_lin" else [(bs, -p0), (bs + 1, +1j * p0)]
            dcz = np.array([(np.vdot(s_vec, dZ) if is_lin else np.vdot(dZ, s_vec)) / c for _, dZ, _ in zv])
            dNz = np.array([(np.vdot(dZ, Z) + np.vdot(Z, dZ)) / Nval for _, dZ, _ in zv])
            for p, (ip, _, _) in enumerate(zv):
                B_mat[ip, f_idx] += 2.0 * dcz[p] + logN_c * dNz[p]
            for p, (ip, dZp, kp) in enumerate(zv):
                for q in range(p, len(zv)):
                    iq, dZq, kq = zv[q]
                    if kp >= 0 and kq >= 0:
                        d2Z = 0.5 * (Td_SL2C[kp] @ Td_SL2C[kq] + Td_SL2C[kq] @ Td_SL2C[kp]) @ Z
                    elif kp >= 0 and kq < 0:
                        d2Z = Td_SL2C[kp] @ (wZ if kq == -1 else 1j * wZ)
                    elif kp < 0 and kq >= 0:
                        d2Z = Td_SL2C[kq] @ (wZ if kp == -1 else 1j * wZ)
                    else:
                        d2Z = np.zeros(2, dtype=np.complex128)
                    d2c = (np.vdot(s_vec, d2Z) if is_lin else np.vdot(d2Z, s_vec)) / c - dcz[p] * dcz[q]
                    d2N = (np.vdot(d2Z, Z) + np.vdot(Z, d2Z) + np.vdot(dZp, dZq) + np.vdot(dZq, dZp)) / Nval - dNz[p] * dNz[q]
                    val = j_val * (2.0 * d2c + logN_c * d2N)
                    H_bulk[ip, iq] += val
                    if ip != iq:
                        H_bulk[iq, ip] += val
            if sv:
                dcs = np.array([(np.vdot(ds, Z) if is_lin else np.vdot(Z, ds)) / c for _, ds in sv])
                for p, (ip, _) in enumerate(sv):
                    B_mat[ip, f_idx] += 2.0 * dcs[p]
                for p, (ip, _) in enumerate(sv):
                    for q in range(p, 2):
                        iq = sv[q][0]
                        val = j_val * (-2.0 * dcs[p] * dcs[q] - (2.0 if p == q else 0.0))
                        H_bulk[ip, iq] += val
                        if ip != iq:
                            H_bulk[iq, ip] += val
                for p, (ip, dZp, _) in enumerate(zv):
                    for q, (iq, dsq) in enumerate(sv):
                        val = j_val * 2.0 * ((np.vdot(dsq, dZp) if is_lin else np.vdot(dZp, dsq)) / c - dcz[p] * dcs[q])
                        H_bulk[ip, iq] += val
                        if ip != iq:
                            H_bulk[iq, ip] += val

        add_slot(a, Za, wa, s1_src, s1, True, -(1.0 + 1j * gamma))
        add_slot(b, Zb, wb, s2_src, s2, False, -(1.0 - 1j * gamma))

    H_bulk = 0.5 * (H_bulk + H_bulk.T)
    if n_int_tets > 0:
        U_h, S_h, Vh_h = linalg.svd(H_bulk)
        n_zero = int(np.sum(S_h < 1e-9 * S_h[0]))
        assert n_zero == 3 * n_int_tets
        Uk = U_h[:, :-n_zero]
        Vk = Vh_h[:-n_zero, :].conj().T
        Sk = S_h[:-n_zero, None]
        H_pinv_B = Vk @ ((Uk.conj().T @ B_mat) / Sk)
        # One step of iterative refinement inside the physical range of H_bulk
        res_B = B_mat - H_bulk @ H_pinv_B
        H_pinv_B = H_pinv_B + Vk @ ((Uk.conj().T @ res_B) / Sk)
        M_all_dyn = 0.5 * (B_mat.T @ H_pinv_B + (B_mat.T @ H_pinv_B).T)
        logdet_H = float(np.sum(np.log(S_h[:-n_zero])))
        rank_H = len(S_h) - n_zero
    else:
        S_h = linalg.svdvals(H_bulk)
        H_pinv_B = linalg.solve(H_bulk, B_mat)
        M_all_dyn = 0.5 * (B_mat.T @ H_pinv_B + (B_mat.T @ H_pinv_B).T)
        logdet_H = float(np.sum(np.log(S_h)))
        rank_H = len(S_h)
    H_gz, B_gz = H_bulk[:N_gz, :N_gz], B_mat[:N_gz, :]
    M_all_froz = 0.5 * (B_gz.T @ linalg.solve(H_gz, B_gz) + (B_gz.T @ linalg.solve(H_gz, B_gz)).T)
    M_II_dyn = M_all_dyn[:n_int_f, :n_int_f]
    M_II_froz = M_all_froz[:n_int_f, :n_int_f]
    sv_II = linalg.svdvals(M_II_dyn) if n_int_f > 0 else np.array([])
    n_diff_zero = int(np.sum(sv_II < 1e-8 * max(float(sv_II[0]), 1.0))) if n_int_f > 0 else 0
    rank_M = n_int_f - n_diff_zero
    logdet_M = float(np.sum(np.log(sv_II[:rank_M]))) if rank_M > 0 else 0.0
    # Background Lorentzian spacelike interior deficit -sum Theta around every interior triangle
    bg_deficits = [abs(sum(simps[v]["Theta"][(a, b)] for v, a, b in tri_inc[tr])) for tr in int_tris]
    max_bg_deficit = max(bg_deficits) if bg_deficits else 0.0

    return {
        "M_II_dyn": M_II_dyn, "M_II_froz": M_II_froz, "int_tris": int_tris,
        "A_int": A_faces[:n_int_f], "S_Regge_total": S_regge_total,
        "max_bg_deficit": max_bg_deficit,
        "n_vertices": K, "n_int_tets": n_int_tets, "n_int_faces": n_int_f,
        "rank_H": rank_H, "logdet_H": logdet_H, "rank_M": rank_M, "logdet_M": logdet_M,
        "n_diff_zero": n_diff_zero, "sv_II": sv_II,
    }


def embed_lorentz_simplex_from_lengths(s_mat):
    """Construct explicit R^{1,3} vertex coordinates from a 5x5 squared edge-length matrix."""
    G = np.zeros((4, 4), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            G[a, b] = 0.5 * (s_mat[0, a + 1] + s_mat[0, b + 1] - s_mat[a + 1, b + 1])
    vals, vecs = linalg.eigh(G)
    assert vals[0] < -1e-12 and np.all(vals[1:] > 1e-12)
    V = np.zeros((5, 4), dtype=np.float64)
    V[1:, 0] = math.sqrt(-vals[0]) * vecs[:, 0]
    for k in range(1, 4):
        V[1:, k] = math.sqrt(vals[k]) * vecs[:, k]
    for i in range(5):
        for j in range(i + 1, 5):
            assert abs(mink_dot(V[j] - V[i], V[j] - V[i]) - s_mat[i, j]) < 1e-12
    return V


def build_general_complex_hessian_from_simps(simps, simp_vtuples, gamma):
    """Build exact bulk EPRL Hessian and direct / two-stage Schur complements for flat or curved complexes."""
    K = len(simp_vtuples)
    g_list = [[g.copy() for g in s["g_plus"]] for s in simps]
    n_list = [dict(s["n_ab"]) for s in simps]

    tet_inc, tri_inc = {}, {}
    for v, vt in enumerate(simp_vtuples):
        for a in range(5):
            gt = tuple(sorted(vt[i] for i in range(5) if i != a))
            tet_inc.setdefault(gt, []).append((v, a))
            for b in range(a + 1, 5):
                tr = tuple(sorted(vt[i] for i in range(5) if i != a and i != b))
                tri_inc.setdefault(tr, []).append((v, a, b))

    int_tets = sorted([t for t, inc in tet_inc.items() if len(inc) == 2])
    bdy_tets = sorted([t for t, inc in tet_inc.items() if len(inc) == 1])
    bdy_tri_set = {tuple(sorted(gt[j] for j in range(4) if j != i)) for gt in bdy_tets for i in range(4)}
    int_tris = sorted([tr for tr in tri_inc.keys() if tr not in bdy_tri_set])
    bdy_tris = sorted(list(bdy_tri_set))
    all_tris = int_tris + bdy_tris
    tri_to_idx = {tr: i for i, tr in enumerate(all_tris)}
    n_int_f, n_faces = len(int_tris), len(all_tris)
    int_tet_idx = {gt: m for m, gt in enumerate(int_tets)}
    int_tet_face_order = [
        sorted([tuple(sorted(gt[j] for j in range(4) if j != i)) for i in range(4)])
        for gt in int_tets
    ]

    for m, gt in enumerate(int_tets):
        (v0, a0), (v1, a1) = tet_inc[gt]
        vt0, vt1 = simp_vtuples[v0], simp_vtuples[v1]
        src_vecs, dst_vecs = [], []
        for tr in int_tet_face_order[m]:
            b0 = next(loc for loc in range(5) if loc != a0 and tuple(sorted(vt0[i] for i in range(5) if i != a0 and i != loc)) == tr)
            b1 = next(loc for loc in range(5) if loc != a1 and tuple(sorted(vt1[i] for i in range(5) if i != a1 and i != loc)) == tr)
            src_vecs.append(-n_list[v0][(a0, b0)])
            dst_vecs.append(+n_list[v1][(a1, b1)])
        u_m = su2_from_frame_match(src_vecs, dst_vecs)
        g_list[v0][a0] = g_list[v0][a0] @ u_m.conj().T
        for loc in range(5):
            if loc == a0:
                continue
            nv = n_list[v0][(a0, loc)]
            M_r = u_m @ sum(nv[c] * SIGMA[c] for c in range(3)) @ u_m.conj().T
            n_list[v0][(a0, loc)] = np.array([0.5 * float(np.trace(M_r @ SIGMA[c]).real) for c in range(3)])

    psi_int = [{} for _ in int_tets]
    for m, gt in enumerate(int_tets):
        _, (v1, a1) = tet_inc[gt]
        vt1 = simp_vtuples[v1]
        for tr in int_tet_face_order[m]:
            b1 = next(loc for loc in range(5) if loc != a1 and tuple(sorted(vt1[i] for i in range(5) if i != a1 and i != loc)) == tr)
            psi_int[m][tr] = spinor_from_n(n_list[v1][(a1, b1)])

    A_faces = np.zeros(n_faces, dtype=np.float64)
    edge_data = []
    S_regge_total = 0.0
    for v in range(K):
        s_v, vt = simps[v], simp_vtuples[v]
        for a in range(5):
            for b in range(a + 1, 5):
                tr = tuple(sorted(vt[i] for i in range(5) if i != a and i != b))
                f_idx = tri_to_idx[tr]
                j_val = s_v["A"][(a, b)]
                A_faces[f_idx] = j_val
                S_regge_total += j_val * s_v["Theta"][(a, b)]
                gt_a = tuple(sorted(vt[i] for i in range(5) if i != a))
                gt_b = tuple(sorted(vt[i] for i in range(5) if i != b))

                def make_slot(gt_x, loc_x, loc_other, is_s1):
                    targ_n = n_list[v][(loc_x, loc_other)] if is_s1 else -n_list[v][(loc_x, loc_other)]
                    if gt_x in int_tet_idx:
                        m = int_tet_idx[gt_x]
                        p_vec = psi_int[m][tr]
                        if float(np.linalg.norm(bloch_vec(p_vec) - targ_n)) < 1e-10:
                            return ("int_lin", m, tr), p_vec
                        jp = J_spinor(p_vec)
                        assert float(np.linalg.norm(bloch_vec(jp) - targ_n)) < 1e-10
                        return ("int_anti", m, tr), jp
                    sv = spinor_from_n(targ_n)
                    return ("bdy", sv), sv

                s1_src, s1_vec = make_slot(gt_a, a, b, True)
                s2_src, _ = make_slot(gt_b, b, a, False)
                z0 = linalg.inv(g_list[v][a].conj().T) @ s1_vec
                z0 /= np.linalg.norm(z0)
                edge_data.append((v, a, b, j_val, f_idx, s1_src, s2_src, z0))

    n_int_tets = len(int_tets)
    N_g, N_z, N_psi = 24 * K, 20 * K, 8 * n_int_tets
    N_gz, N_tot = N_g + N_z, N_g + N_z + N_psi
    int_face_slot = [{tr: k for k, tr in enumerate(int_tet_face_order[m])} for m in range(n_int_tets)]
    grad_bulk = np.zeros(N_tot, dtype=np.complex128)
    H_bulk = np.zeros((N_tot, N_tot), dtype=np.complex128)
    B_mat = np.zeros((N_tot, n_faces), dtype=np.complex128)

    for ie, (v, a, b, j_val, f_idx, s1_src, s2_src, z0) in enumerate(edge_data):
        w0 = J_spinor(z0)
        Za, Zb = g_list[v][a].conj().T @ z0, g_list[v][b].conj().T @ z0
        wa, wb = g_list[v][a].conj().T @ w0, g_list[v][b].conj().T @ w0
        s1 = psi_int[s1_src[1]][s1_src[2]] if s1_src[0] == "int_lin" else (J_spinor(psi_int[s1_src[1]][s1_src[2]]) if s1_src[0] == "int_anti" else s1_src[1])
        s2 = psi_int[s2_src[1]][s2_src[2]] if s2_src[0] == "int_lin" else (J_spinor(psi_int[s2_src[1]][s2_src[2]]) if s2_src[0] == "int_anti" else s2_src[1])
        iu_z, iv_z = N_g + 2 * ie, N_g + 2 * ie + 1

        def add_slot(tet_idx, Z, wZ, s_src, s_vec, is_lin, logN_c):
            c = np.vdot(s_vec, Z) if is_lin else np.vdot(Z, s_vec)
            Nval = float(np.vdot(Z, Z).real)
            zv = ([(24 * v + 6 * (tet_idx - 1) + k, Td_SL2C[k] @ Z, k) for k in range(6)] if tet_idx > 0 else []) + [(iu_z, wZ, -1), (iv_z, 1j * wZ, -2)]
            sv = []
            if s_src[0] in ("int_lin", "int_anti"):
                bs = N_gz + 8 * s_src[1] + 2 * int_face_slot[s_src[1]][s_src[2]]
                p0 = psi_int[s_src[1]][s_src[2]]
                sv = [(bs, J_spinor(p0)), (bs + 1, +1j * J_spinor(p0))] if s_src[0] == "int_lin" else [(bs, -p0), (bs + 1, +1j * p0)]
            dcz = np.array([(np.vdot(s_vec, dZ) if is_lin else np.vdot(dZ, s_vec)) / c for _, dZ, _ in zv])
            dNz = np.array([(np.vdot(dZ, Z) + np.vdot(Z, dZ)) / Nval for _, dZ, _ in zv])
            for p, (ip, _, _) in enumerate(zv):
                term = 2.0 * dcz[p] + logN_c * dNz[p]
                B_mat[ip, f_idx] += term
                grad_bulk[ip] += j_val * term
            for p, (ip, dZp, kp) in enumerate(zv):
                for q in range(p, len(zv)):
                    iq, dZq, kq = zv[q]
                    if kp >= 0 and kq >= 0:
                        d2Z = 0.5 * (Td_SL2C[kp] @ Td_SL2C[kq] + Td_SL2C[kq] @ Td_SL2C[kp]) @ Z
                    elif kp >= 0 and kq < 0:
                        d2Z = Td_SL2C[kp] @ (wZ if kq == -1 else 1j * wZ)
                    elif kp < 0 and kq >= 0:
                        d2Z = Td_SL2C[kq] @ (wZ if kp == -1 else 1j * wZ)
                    else:
                        d2Z = np.zeros(2, dtype=np.complex128)
                    d2c = (np.vdot(s_vec, d2Z) if is_lin else np.vdot(d2Z, s_vec)) / c - dcz[p] * dcz[q]
                    d2N = (np.vdot(d2Z, Z) + np.vdot(Z, d2Z) + np.vdot(dZp, dZq) + np.vdot(dZq, dZp)) / Nval - dNz[p] * dNz[q]
                    val = j_val * (2.0 * d2c + logN_c * d2N)
                    H_bulk[ip, iq] += val
                    if ip != iq:
                        H_bulk[iq, ip] += val
            if sv:
                dcs = np.array([(np.vdot(ds, Z) if is_lin else np.vdot(Z, ds)) / c for _, ds in sv])
                for p, (ip, _) in enumerate(sv):
                    B_mat[ip, f_idx] += 2.0 * dcs[p]
                    grad_bulk[ip] += j_val * 2.0 * dcs[p]
                for p, (ip, _) in enumerate(sv):
                    for q in range(p, 2):
                        iq = sv[q][0]
                        val = j_val * (-2.0 * dcs[p] * dcs[q] - (2.0 if p == q else 0.0))
                        H_bulk[ip, iq] += val
                        if ip != iq:
                            H_bulk[iq, ip] += val
                for p, (ip, dZp, _) in enumerate(zv):
                    for q, (iq, dsq) in enumerate(sv):
                        val = j_val * 2.0 * ((np.vdot(dsq, dZp) if is_lin else np.vdot(dZp, dsq)) / c - dcz[p] * dcs[q])
                        H_bulk[ip, iq] += val
                        if ip != iq:
                            H_bulk[iq, ip] += val

        add_slot(a, Za, wa, s1_src, s1, True, -(1.0 + 1j * gamma))
        add_slot(b, Zb, wb, s2_src, s2, False, -(1.0 - 1j * gamma))

    H_bulk = 0.5 * (H_bulk + H_bulk.T)
    grad_bulk_norm = float(np.linalg.norm(grad_bulk))
    if n_int_tets > 0:
        U_h, S_h, Vh_h = linalg.svd(H_bulk)
        n_zero = int(np.sum(S_h < 1e-9 * S_h[0]))
        assert n_zero == 3 * n_int_tets
        Uk = U_h[:, :-n_zero]
        Vk = Vh_h[:-n_zero, :].conj().T
        Sk = S_h[:-n_zero, None]
        H_pinv_B = Vk @ ((Uk.conj().T @ B_mat) / Sk)
        for _ in range(2):
            res_B = B_mat - H_bulk @ H_pinv_B
            H_pinv_B = H_pinv_B + Vk @ ((Uk.conj().T @ res_B) / Sk)
        M_all_dyn = 0.5 * (B_mat.T @ H_pinv_B + (B_mat.T @ H_pinv_B).T)
    else:
        H_pinv_B = linalg.solve(H_bulk, B_mat)
        M_all_dyn = 0.5 * (B_mat.T @ H_pinv_B + (B_mat.T @ H_pinv_B).T)

    H_uu, H_up, H_pp = H_bulk[:N_gz, :N_gz], H_bulk[:N_gz, N_gz:], H_bulk[N_gz:, N_gz:]
    B_u, B_p = B_mat[:N_gz, :], B_mat[N_gz:, :]
    H_uu_inv_Bu = linalg.solve(H_uu, B_u)
    H_uu_inv_Hup = linalg.solve(H_uu, H_up)
    M_all_froz = 0.5 * (B_u.T @ H_uu_inv_Bu + (B_u.T @ H_uu_inv_Bu).T)
    if n_int_tets > 0:
        H_pp_eff = 0.5 * ((H_pp - H_up.T @ H_uu_inv_Hup) + (H_pp - H_up.T @ H_uu_inv_Hup).T)
        B_p_eff = B_p - H_up.T @ H_uu_inv_Bu
        Up, Sp, Vhp = linalg.svd(H_pp_eff)
        nz_p = int(np.sum(Sp < 1e-9 * Sp[0]))
        assert nz_p == 3 * n_int_tets
        Upk, Vpk, Spk = Up[:, :-nz_p], Vhp[:-nz_p, :].conj().T, Sp[:-nz_p, None]
        X_p = Vpk @ ((Upk.conj().T @ B_p_eff) / Spk)
        X_p = X_p + Vpk @ ((Upk.conj().T @ (B_p_eff - H_pp_eff @ X_p)) / Spk)
        M_all_twostage = M_all_froz + 0.5 * (B_p_eff.T @ X_p + (B_p_eff.T @ X_p).T)
        twostage_err = float(np.linalg.norm(M_all_twostage - M_all_dyn) / np.linalg.norm(M_all_dyn))
    else:
        twostage_err = 0.0

    bg_deficits = np.array([-sum(simps[v]["Theta"][(a, b)] for v, a, b in tri_inc[tr]) for tr in int_tris], dtype=np.float64)
    return {
        "M_II_dyn": M_all_dyn[:n_int_f, :n_int_f], "M_II_froz": M_all_froz[:n_int_f, :n_int_f],
        "int_tris": int_tris, "A_int": A_faces[:n_int_f], "bg_deficits": bg_deficits,
        "grad_bulk_norm": grad_bulk_norm, "twostage_schur_err": twostage_err,
    }


def compute_exact_complex_jacobians(simps, simp_vtuples, int_edges, int_tris):
    """Exact analytic Cayley-Menger J_{A,l}, J_{sum Theta,l}, Palatini and full Regge Hessians."""
    n_f, n_e = len(int_tris), len(int_edges)
    tri_to_i = {tr: i for i, tr in enumerate(int_tris)}
    edge_to_j = {e: j for j, e in enumerate(int_edges)}
    J_Al = np.zeros((n_f, n_e), dtype=np.float64)
    J_Al_seen = np.zeros((n_f, n_e), dtype=bool)
    J_sumTh_l = np.zeros((n_f, n_e), dtype=np.float64)
    H_eps_d2A = np.zeros((n_e, n_e), dtype=np.float64)
    eps_bg = np.zeros(n_f, dtype=np.float64)
    for v, vt in enumerate(simp_vtuples):
        for a in range(5):
            for b in range(a + 1, 5):
                tr = tuple(sorted(vt[i] for i in range(5) if i != a and i != b))
                if tr in tri_to_i:
                    eps_bg[tri_to_i[tr]] -= simps[v]["Theta"][(a, b)]
    seen_tri = set()
    for v, vt in enumerate(simp_vtuples):
        V_v = simps[v]["V"]
        l_loc = np.array([math.sqrt(mink_dot(V_v[j] - V_v[i], V_v[j] - V_v[i])) for i, j in EDGES_V], dtype=np.float64)
        _, _, J_Al_loc, H_A_loc, J_Thl_loc = analytic_area_and_theta_jacobians(l_loc, lorentzian=True)
        loc_e_to_glob = {le: edge_to_j[tuple(sorted((vt[i], vt[j])))] for le, (i, j) in enumerate(EDGES_V) if tuple(sorted((vt[i], vt[j]))) in edge_to_j}
        for lf, (a, b) in enumerate(FACES):
            tr = tuple(sorted(vt[i] for i in range(5) if i != a and i != b))
            if tr not in tri_to_i:
                continue
            fi = tri_to_i[tr]
            for le, gi in loc_e_to_glob.items():
                if not J_Al_seen[fi, gi]:
                    J_Al[fi, gi] = J_Al_loc[lf, le]
                    J_Al_seen[fi, gi] = True
                else:
                    assert abs(J_Al[fi, gi] - J_Al_loc[lf, le]) < 1e-12
                J_sumTh_l[fi, gi] += J_Thl_loc[lf, le]
            if tr not in seen_tri:
                seen_tri.add(tr)
                for le1, gi1 in loc_e_to_glob.items():
                    for le2, gi2 in loc_e_to_glob.items():
                        H_eps_d2A[gi1, gi2] += eps_bg[fi] * H_A_loc[lf, le1, le2]
    H_palatini = J_Al.T @ J_sumTh_l
    return J_Al, J_sumTh_l, H_palatini, -H_palatini + H_eps_d2A, eps_bg


def part3_causal_projector_and_graviton():
    print("\n=== PART 3: Causal Orientation Projection, Graviton Mass Suppression & 1/L^2 Propagator ===")
    V0, geom = build_benchmark_simplex()
    xi, z_plus, z_minus = build_canonical_regge_spinors(geom)
    S_regge = geom["S_Regge_Lor"]  # -1.370370

    # 3A. Exact 4D orientation invariants on (8, 3) Lorentzian 4-simplex
    def orientation_invariants(g_list):
        U = np.array([herm_to_vec(g @ g.conj().T) for g in g_list], dtype=np.float64)
        det1234 = float(np.linalg.det(U[1:].T))
        c_min = np.array([((-1.0) ** a) * float(np.linalg.det(U[[i for i in range(5) if i != a]].T)) for a in range(5)])
        dots, q_prods = [], []
        for a in range(5):
            gi = linalg.inv(g_list[a])
            others = [b for b in range(5) if b != a]
            w_hat = {}
            for b in others:
                gab = gi @ g_list[b]
                u_sp = herm_to_vec(gab @ gab.conj().T)[1:]
                sgn = 1.0 if (c_min[a] * c_min[b]) > 0.0 else -1.0
                w_hat[b] = -sgn * (u_sp / float(np.linalg.norm(u_sp)))
                dots.append(float(np.dot(w_hat[b], geom["n_ab"][(a, b)])))
            b1, b2, b3 = others[0], others[1], others[2]
            Q_grp = float(np.dot(w_hat[b1], np.cross(w_hat[b2], w_hat[b3])))
            J1 = geom["A"][(min(a, b1), max(a, b1))] * geom["n_ab"][(a, b1)]
            J2 = geom["A"][(min(a, b2), max(a, b2))] * geom["n_ab"][(a, b2)]
            J3 = geom["A"][(min(a, b3), max(a, b3))] * geom["n_ab"][(a, b3)]
            q_prods.append(Q_grp * float(np.dot(J1, np.cross(J2, J3))))
        # Plebanski 4-volume chirality invariant on opposite faces (1,2) and (3,4)
        def biv(a, b):
            Jv = geom["A"][(a, b)] * geom["n_ab"][(a, b)]
            X = Jv[0] * SIGMA[0] + Jv[1] * SIGMA[1] + Jv[2] * SIGMA[2]
            return g_list[a] @ X @ linalg.inv(g_list[a])
        chi_pleb = 0.5 * float(np.trace(biv(1, 2) @ biv(3, 4)).imag)
        return {"det1234": det1234, "chi_pleb": chi_pleb, "dots": dots, "q_prods": q_prods}

    inv_p = orientation_invariants(geom["g_plus"])
    inv_m = orientation_invariants(geom["g_minus"])
    assert abs(inv_p["det1234"] + inv_m["det1234"]) < 1e-13
    assert abs(abs(inv_p["chi_pleb"]) - 6.0 * geom["V4"]) < 1e-13
    assert max(abs(d - 1.0) for d in inv_p["dots"]) < 1e-14
    assert max(abs(d + 1.0) for d in inv_m["dots"]) < 1e-14

    # 3A-ib. Verify all 4 orientation diagnostics lock into one Z_2 sign across 40/40 random simplex branches
    rng_or = np.random.default_rng(777)
    n_orient_agree = 0
    for _ in range(20):
        Vp_o = V0 + rng_or.uniform(-0.04, 0.04, size=(5, 4))
        gp_o = lorentz_simplex_geometry(Vp_o)
        for br_sgn, g_list in [(+1, gp_o["g_plus"]), (-1, gp_o["g_minus"])]:
            Uo = np.array([herm_to_vec(g @ g.conj().T) for g in g_list], dtype=np.float64)
            det_o = float(np.linalg.det(Uo[1:].T))
            cmin_o = np.array([((-1.0) ** a) * float(np.linalg.det(Uo[[i for i in range(5) if i != a]].T)) for a in range(5)])
            dots_o, qps_o = [], []
            for a in range(5):
                gi = linalg.inv(g_list[a])
                others = [b for b in range(5) if b != a]
                wh = {}
                for b in others:
                    gab = gi @ g_list[b]
                    u_sp = herm_to_vec(gab @ gab.conj().T)[1:]
                    sgn = 1.0 if (cmin_o[a] * cmin_o[b]) > 0.0 else -1.0
                    wh[b] = -sgn * (u_sp / float(np.linalg.norm(u_sp)))
                    dots_o.append(float(np.dot(wh[b], gp_o["n_ab"][(a, b)])))
                b1, b2, b3 = others[0], others[1], others[2]
                Qg = float(np.dot(wh[b1], np.cross(wh[b2], wh[b3])))
                J1 = gp_o["A"][(min(a, b1), max(a, b1))] * gp_o["n_ab"][(a, b1)]
                J2 = gp_o["A"][(min(a, b2), max(a, b2))] * gp_o["n_ab"][(a, b2)]
                J3 = gp_o["A"][(min(a, b3), max(a, b3))] * gp_o["n_ab"][(a, b3)]
                qps_o.append(Qg * float(np.dot(J1, np.cross(J2, J3))))
            def biv_o(a, b):
                Jv = gp_o["A"][(a, b)] * gp_o["n_ab"][(a, b)]
                return g_list[a] @ (Jv[0] * SIGMA[0] + Jv[1] * SIGMA[1] + Jv[2] * SIGMA[2]) @ linalg.inv(g_list[a])
            chi_o = 0.5 * float(np.trace(biv_o(1, 2) @ biv_o(3, 4)).imag)
            s_det = 1 if det_o < 0 else -1
            s_chi = 1 if chi_o < 0 else -1
            s_eng = 1 if min(dots_o) > 0.999 else (-1 if max(dots_o) < -0.999 else 0)
            s_q = 1 if min(qps_o) > 0 else (-1 if max(qps_o) < 0 else 0)
            assert s_det == s_chi == s_eng == s_q == br_sgn
            n_orient_agree += 1
    assert n_orient_agree == 40

    # 3A-ii. Quantum intertwiner signed-volume projector Pi_Q = Theta(Q_grp * Q_hat)
    # on base (8,8,8,8)*lam and side (8,3,3,3)*lam tetrahedra across lam = 1..12
    ns_base = [geom["n_ab"][(0, b)] for b in (1, 2, 3, 4)]
    ns_side = [geom["n_ab"][(1, b)] for b in (0, 2, 3, 4)]
    xis_base = [spinor_from_n(n) for n in ns_base]
    xis_side = [spinor_from_n(n) for n in ns_side]
    sgn_base = 1.0 if float(np.dot(ns_base[0], np.cross(ns_base[1], ns_base[2]))) > 0.0 else -1.0
    sgn_side = 1.0 if float(np.dot(ns_side[0], np.cross(ns_side[1], ns_side[2]))) > 0.0 else -1.0
    pi_q_scan = []
    for lam_q in [1, 2, 4, 8, 12]:
        row_q = {"lambda": lam_q}
        for lbl, j0s, xis_t, qsgn in [("base", (8, 8, 8, 8), xis_base, sgn_base), ("side", (8, 3, 3, 3), xis_side, sgn_side)]:
            ck, Qm = ls_intertwiner_and_Q_general(tuple(j * lam_q for j in j0s), xis_t)
            ev, U = linalg.eigh(Qm)
            ce = U.conj().T @ ck
            n2 = float(np.vdot(ck, ck).real)
            w_opp = float(np.sum(np.abs(ce[qsgn * ev < -1e-10]) ** 2) + 0.5 * np.sum(np.abs(ce[np.abs(ev) <= 1e-10]) ** 2)) / n2
            row_q[f"{lbl}_w_opp"] = w_opp
        row_q["five_tet_opp_bound"] = math.sqrt(max(0.0, row_q["base_w_opp"])) * (max(0.0, row_q["side_w_opp"]) ** 2)
        pi_q_scan.append(row_q)
    assert pi_q_scan[-1]["five_tet_opp_bound"] < 1e-10

    # 3B. Exact CP^1-integrated SL(2,C) boost integral: causal single exponential vs cosine
    t_pts = [0.0, 1e-4, 1e-3, 5e-3, 2e-2, 0.08, 0.25, 0.5, 0.75, 0.92, 0.98, 0.995, 0.999, 0.9999, 1.0]
    xg, wg = np.polynomial.legendre.leggauss(14)
    ts_gl = np.concatenate([0.5 * (b - a) * xg + 0.5 * (b + a) for a, b in zip(t_pts[:-1], t_pts[1:])])
    wts_gl = np.concatenate([0.5 * (b - a) * wg for a, b in zip(t_pts[:-1], t_pts[1:])])
    e_pts = np.concatenate([np.linspace(0.0, 0.4, 8), np.linspace(0.4, 1.4, 32)[1:], np.linspace(1.4, 2.8, 16)[1:]])
    xg_e, wg_e = np.polynomial.legendre.leggauss(10)
    etas = np.concatenate([0.5 * (b - a) * xg_e + 0.5 * (b + a) for a, b in zip(e_pts[:-1], e_pts[1:])])
    hw = np.concatenate([0.5 * (b - a) * wg_e for a, b in zip(e_pts[:-1], e_pts[1:])]) * (np.sinh(etas) ** 8)

    u_hats = [geom["V"][k, 1:] / np.linalg.norm(geom["V"][k, 1:]) for k in range(1, 5)]
    eta0 = math.atanh(math.sqrt(15.0 / 32.0))
    prod_2j = float(np.prod([2.0 * geom["A"][e] for e in geom["edges"]]))

    # Exact sign lock on the 1D boost slice: det(U1..U4) = c_det cosh(eta) sinh^3(eta) & Q_grp(-eta) = -Q_grp(+eta)
    c_det_ex = float(np.linalg.det(np.column_stack([np.ones(4), np.array(u_hats)]).T))
    detU_odd_max_err = 0.0
    for eta_t in (-1.2, -0.5, 0.0, 0.5, eta0, 1.2):
        ce, se = math.cosh(0.5 * eta_t), math.sinh(0.5 * eta_t)
        gs_t = [I2] + [ce * I2 + se * (u[0] * SIGMA[0] + u[1] * SIGMA[1] + u[2] * SIGMA[2]) for u in u_hats]
        U_t = np.array([herm_to_vec(g @ g.conj().T) for g in gs_t], dtype=np.float64)
        detU_odd_max_err = max(detU_odd_max_err, abs(float(np.linalg.det(U_t[1:].T)) - c_det_ex * math.cosh(eta_t) * (math.sinh(eta_t) ** 3)))
    assert detU_odd_max_err < 1e-13

    def _Q_grp_eta(eta_t):
        ce, se = math.cosh(0.5 * eta_t), math.sinh(0.5 * eta_t)
        gs_t = [I2] + [ce * I2 + se * (u[0] * SIGMA[0] + u[1] * SIGMA[1] + u[2] * SIGMA[2]) for u in u_hats]
        U_t = np.array([herm_to_vec(g @ g.conj().T) for g in gs_t], dtype=np.float64)
        cm_t = np.array([((-1.0) ** a) * float(np.linalg.det(U_t[[i for i in range(5) if i != a]].T)) for a in range(5)])
        qs_t = []
        for a in range(5):
            gi = linalg.inv(gs_t[a])
            others = [b for b in range(5) if b != a]
            wh = {}
            for b in others:
                u_sp = herm_to_vec((gi @ gs_t[b]) @ (gi @ gs_t[b]).conj().T)[1:]
                wh[b] = (-1.0 if (cm_t[a] * cm_t[b]) > 0.0 else 1.0) * (u_sp / float(np.linalg.norm(u_sp)))
            qs_t.append(float(np.dot(wh[others[0]], np.cross(wh[others[1]], wh[others[2]]))))
        return np.array(qs_t)

    q_grp_odd_err = float(np.linalg.norm(_Q_grp_eta(+eta0) + _Q_grp_eta(-eta0)) / np.linalg.norm(_Q_grp_eta(+eta0)))
    assert q_grp_odd_err < 1e-13

    def prep_kak(gab, xi_a, eta_b):
        U1, sv, Vh = linalg.svd(gab)
        U2 = Vh.conj().T
        s0, s1 = float(sv[0]), float(sv[1])
        al, be = U1.conj().T @ xi_a, U2.conj().T @ eta_b
        A0, A1 = np.conj(al[0]) * be[0] * s0, np.conj(al[1]) * be[1] * s1
        norm2 = (s0 * s0) * (1.0 - ts_gl) + (s1 * s1) * ts_gl
        inv_rn = 1.0 / np.sqrt(norm2)
        x, y = (A0 * (1.0 - ts_gl)) * inv_rn, (A1 * ts_gl) * inv_rn
        return x + y, (x - y) ** 2, np.log(norm2)

    n_e, n_t = len(etas), len(ts_gl)
    xpy_b, xmy2_b, lnN_b = np.zeros((n_e, n_t), dtype=np.complex128), np.zeros((n_e, n_t), dtype=np.complex128), np.zeros((n_e, n_t))
    xpy_s, xmy2_s, lnN_s = np.zeros((n_e, n_t), dtype=np.complex128), np.zeros((n_e, n_t), dtype=np.complex128), np.zeros((n_e, n_t))
    for ie, eta in enumerate(etas):
        c, s = math.cosh(0.5 * eta), math.sinh(0.5 * eta)
        gs = [I2] + [c * I2 + s * (u[0] * SIGMA[0] + u[1] * SIGMA[1] + u[2] * SIGMA[2]) for u in u_hats]
        xpy_b[ie], xmy2_b[ie], lnN_b[ie] = prep_kak(gs[1], xi[(0, 1)], J_spinor(xi[(1, 0)]))
        xpy_s[ie], xmy2_s[ie], lnN_s[ie] = prep_kak(linalg.inv(gs[1]) @ gs[2], xi[(1, 2)], J_spinor(xi[(2, 1)]))

    max_L = 48
    lams = np.arange(2, max_L + 1, dtype=float)
    q_b_store, q_s_store = {}, {}
    qp, qc = np.ones_like(xpy_b), xpy_b.copy()
    for n in range(1, 16 * max_L):
        qp, qc = qc, ((2 * n + 1) * xpy_b * qc - n * xmy2_b * qp) / (n + 1.0)
        if (n + 1) % 16 == 0 and (n + 1) // 16 >= 2:
            q_b_store[(n + 1) // 16] = qc.copy()
    qp, qc = np.ones_like(xpy_s), xpy_s.copy()
    for n in range(1, 6 * max_L):
        qp, qc = qc, ((2 * n + 1) * xpy_s * qc - n * xmy2_s * qp) / (n + 1.0)
        if (n + 1) % 6 == 0 and (n + 1) // 6 >= 2:
            q_s_store[(n + 1) // 6] = qc.copy()

    P_21 = np.zeros((44, 21), dtype=np.float64)
    for k in range(4):
        P_21[6 * k + 3: 6 * k + 6, 0] = u_hats[k]
    P_21[24:, 1:] = np.eye(20, dtype=np.float64)

    proper_by_gamma = []
    for gamma in (GAMMA_0, 0.5, 1.0):
        _, _, Hp, Mp = exact_analytic_44_grad_hess(geom, xi, geom["g_plus"], z_plus, gamma)
        ev_21 = np.linalg.eigvals(-(P_21.T @ Hp @ P_21))
        C21 = complex(np.exp(
            math.log(prod_2j * Mp * (math.sinh(eta0) ** 8)) + 10.5 * math.log(2.0 * PI) - 10.0 * math.log(PI)
            - 0.5 * complex(np.sum(np.log(ev_21)))
        ))
        om_ex = abs(gamma * S_regge)
        A_prop = np.zeros(len(lams), dtype=np.complex128)
        A_unpr = np.zeros(len(lams), dtype=np.complex128)
        for iL, L in enumerate(lams):
            Li = int(L)
            Jb, Js = 8 * Li, 3 * Li
            Ib = (2 * Jb + 1) * ((q_b_store[Li] * np.exp((-1.0 + 1j * gamma * Jb) * lnN_b)) @ wts_gl)
            Is = (2 * Js + 1) * ((q_s_store[Li] * np.exp((-1.0 + 1j * gamma * Js) * lnN_s)) @ wts_gl)
            val_pos = complex(np.dot(hw, (Ib ** 4) * (Is ** 6)))
            A_prop[iL] = val_pos
            A_unpr[iL] = val_pos + np.conj(val_pos)
        y_prop = np.sqrt(lams) * A_prop
        y_unpr = np.sqrt(lams) * A_unpr
        m_12_48 = lams >= 11.5
        lm = lams[m_12_48]

        def fit_two_branch(y_vec):
            X_lin = np.column_stack([
                np.exp(+1j * om_ex * lm), np.exp(+1j * om_ex * lm) / lm, np.exp(+1j * om_ex * lm) / (lm ** 2),
                np.exp(-1j * om_ex * lm), np.exp(-1j * om_ex * lm) / lm, np.exp(-1j * om_ex * lm) / (lm ** 2),
            ])
            coef, *_ = np.linalg.lstsq(X_lin, y_vec, rcond=None)
            def resid(p):
                a0r, a0i, a1r, a1i, a2r, a2i, om, cmr, cmi = p
                pred = np.exp((a0r + 1j * a0i) + (a1r + 1j * a1i) / lm + (a2r + 1j * a2i) / (lm ** 2) + 1j * om * lm) + (cmr + 1j * cmi) * np.exp(-1j * om * lm)
                d = pred - y_vec
                return np.concatenate([d.real, d.imag])
            p0 = np.array([math.log(max(abs(C21), 1e-30)), float(np.angle(C21)), 0.0, 0.0, 0.0, 0.0, om_ex, 0.0, 0.0])
            p_opt = _lm_least_squares(resid, p0)
            a0r, a0i, _, _, _, _, om_f, cmr, cmi = [float(v) for v in p_opt]
            return {
                "omega_fit": om_f, "omega_rel_err": abs(om_f - om_ex) / om_ex,
                "C_minus_over_C_plus_nl": float(math.hypot(cmr, cmi) / math.exp(a0r)),
                "C_minus_over_C_plus_lin": float(abs(coef[3]) / abs(coef[0])),
                "C_plus_over_C21": float(math.exp(a0r) / abs(C21)),
            }

        f_prop = fit_two_branch(y_prop[m_12_48])
        f_unpr = fit_two_branch(y_unpr[m_12_48])
        assert abs(f_unpr["C_minus_over_C_plus_lin"] - 1.0) < 1e-12
        assert f_prop["C_minus_over_C_plus_nl"] < 1e-4
        proper_by_gamma.append({
            "gamma": gamma, "omega_exact": om_ex, "C21_abs": float(abs(C21)),
            "proper_fit": f_prop, "unprojected_ratio": f_unpr["C_minus_over_C_plus_lin"],
            "lams_sample": [int(L) for L in lams[:30]],
            "Re_y_proper": [float(y_prop[i].real / abs(C21)) for i in range(30)],
            "Im_y_proper": [float(y_prop[i].imag / abs(C21)) for i in range(30)],
            "Abs_y_proper": [float(abs(y_prop[i]) / abs(C21)) for i in range(30)],
            "Re_y_unproj": [float(y_unpr[i].real / (2.0 * abs(C21))) for i in range(30)],
        })

    # 3B-ii. Hard parameter-free Theta(eta) origin suppression & order-6 single-branch convergence (gamma=0.5)
    om_05 = abs(0.5 * S_regge)
    F_mat_05 = np.zeros((len(lams), n_e), dtype=np.complex128)
    for iL, L in enumerate(lams):
        Li = int(L)
        Jb, Js = 8 * Li, 3 * Li
        Ib = (2 * Jb + 1) * ((q_b_store[Li] * np.exp((-1.0 + 1j * 0.5 * Jb) * lnN_b)) @ wts_gl)
        Is = (2 * Js + 1) * ((q_s_store[Li] * np.exp((-1.0 + 1j * 0.5 * Js) * lnN_s)) @ wts_gl)
        F_mat_05[iL] = (Ib ** 4) * (Is ** 6)
    A_hard_05 = F_mat_05 @ hw
    y_hard_05 = np.sqrt(lams) * A_hard_05
    mask_strip = etas <= 0.25
    A_strip_05 = F_mat_05[:, mask_strip] @ hw[mask_strip]
    strip_ratio_L12 = float(abs(A_strip_05[10]) / abs(A_hard_05[10]))
    strip_ratio_L48 = float(abs(A_strip_05[-1]) / abs(A_hard_05[-1]))

    def _eval_F_eta(eta_v, L_v, g_v):
        ce, se = math.cosh(0.5 * eta_v), math.sinh(0.5 * eta_v)
        gs_t = [I2] + [ce * I2 + se * (u[0] * SIGMA[0] + u[1] * SIGMA[1] + u[2] * SIGMA[2]) for u in u_hats]
        out_p = []
        for gab, br, kt, Jv in [(gs_t[1], xi[(0, 1)], J_spinor(xi[(1, 0)]), 8 * L_v), (linalg.inv(gs_t[1]) @ gs_t[2], xi[(1, 2)], J_spinor(xi[(2, 1)]), 3 * L_v)]:
            xpy, xmy2, lnN = prep_kak(gab, br, kt)
            qp, qc = np.ones_like(xpy), xpy.copy()
            for n in range(1, 2 * Jv):
                qp, qc = qc, ((2 * n + 1) * xpy * qc - n * xmy2 * qp) / (n + 1.0)
            out_p.append((2 * Jv + 1) * complex(np.dot(wts_gl, qc * np.exp((-1.0 + 1j * g_v * Jv) * lnN))))
        return (out_p[0] ** 4) * (out_p[1] ** 6)

    eta0_lams = np.array([2, 4, 8, 12, 16], dtype=float)
    eta0_log_ratios = np.array([math.log(abs(_eval_F_eta(0.0, int(Lv), GAMMA_0)) / abs(_eval_F_eta(eta0, int(Lv), GAMMA_0))) for Lv in eta0_lams])
    eta0_decay_rate = float(-np.polyfit(eta0_lams, eta0_log_ratios, 1)[0])

    single_branch_conv = []
    for Lmin_s, ord_s in [(12, 2), (12, 4), (20, 6), (28, 6), (34, 6)]:
        msub = lams >= (Lmin_s - 0.5)
        lsub = lams[msub]
        X1 = np.column_stack([np.exp(+1j * om_05 * lsub) / (lsub ** k) for k in range(ord_s + 1)])
        c1, *_ = np.linalg.lstsq(X1, y_hard_05[msub], rcond=None)
        res1 = float(np.linalg.norm(X1 @ c1 - y_hard_05[msub]) / np.linalg.norm(y_hard_05[msub]))
        X2 = np.column_stack([np.exp(+1j * om_05 * lsub) / (lsub ** k) for k in range(ord_s + 1)] + [np.exp(-1j * om_05 * lsub) / (lsub ** k) for k in range(ord_s + 1)])
        c2, *_ = np.linalg.lstsq(X2, y_hard_05[msub], rcond=None)
        single_branch_conv.append({
            "Lmin": Lmin_s, "order": ord_s,
            "pure_one_branch_rel_resid": res1,
            "two_branch_Cm_over_Cp": float(abs(c2[ord_s + 1]) / abs(c2[0])),
        })
    assert single_branch_conv[-1]["pure_one_branch_rel_resid"] < 1e-12

    soft_tanh_audit = []
    m12 = lams >= 11.5
    lm12 = lams[m12]
    X2_o5 = np.column_stack([np.exp(+1j * om_05 * lm12) / (lm12 ** k) for k in range(6)] + [np.exp(-1j * om_05 * lm12) / (lm12 ** k) for k in range(6)])
    for kap_s in (1.0, 2.0, 5.0, 10.0, float("inf")):
        if math.isinf(kap_s):
            Ak = A_hard_05
            th_lk = 0.0
        else:
            p_p, p_m = 0.5 * (1.0 + np.tanh(kap_s * etas)), 0.5 * (1.0 - np.tanh(kap_s * etas))
            Ak = (F_mat_05 * p_p[None, :] + np.conj(F_mat_05) * p_m[None, :]) @ hw
            th_lk = math.exp(-2.0 * kap_s * eta0)
        ck, *_ = np.linalg.lstsq(X2_o5, np.sqrt(lm12) * Ak[m12], rcond=None)
        soft_tanh_audit.append({"kappa": "inf_hard_Theta" if math.isinf(kap_s) else kap_s, "theory_exp_m2keta0": th_lk, "meas_Cm_over_Cp_ord5": float(abs(ck[6]) / abs(ck[0]))})

    # Unitary adjoint law & joint 4D+3D parity covariance on exact KAK face amplitudes at gamma_0
    def eval_face_kak(gab, bra, ket, J_val, gamma_v):
        xpy, xmy2, lnN = prep_kak(gab, bra, ket)
        qp, qc = np.ones_like(xpy), xpy.copy()
        for n in range(1, int(round(2 * J_val))):
            qp, qc = qc, ((2 * n + 1) * xpy * qc - n * xmy2 * qp) / (n + 1.0)
        return (2 * J_val + 1) * complex(np.dot(wts_gl, qc * np.exp((-1.0 + 1j * gamma_v * J_val) * lnN)))

    gp, gm = geom["g_plus"], geom["g_minus"]
    swap_errs, parity_errs = [], []
    for (a, b), J_val in [((0, 1), 16), ((1, 2), 6)]:
        I_fwd = eval_face_kak(linalg.inv(gp[a]) @ gp[b], xi[(a, b)], J_spinor(xi[(b, a)]), J_val, GAMMA_0)
        I_adj = eval_face_kak(linalg.inv(gp[b]) @ gp[a], J_spinor(xi[(b, a)]), xi[(a, b)], J_val, GAMMA_0)
        I_par = eval_face_kak(linalg.inv(gm[a]) @ gm[b], J_spinor(xi[(a, b)]), -xi[(b, a)], J_val, GAMMA_0)
        swap_errs.append(float(abs(I_adj - np.conj(I_fwd)) / abs(I_fwd)))
        parity_errs.append(float(abs(I_par - I_fwd) / abs(I_fwd)))
    unitary_rev_err = max(swap_errs)
    joint_parity_err = max(parity_errs)
    assert unitary_rev_err < 1e-13 and joint_parity_err < 1e-13

    # 3C. Curved K = 4 ring & 4D Lorentzian Pachner 4 -> 2 and 5 -> 1 masslessness audit
    k4_res = analyze_curved_K4_ring(0.20, GAMMA_0)

    V_42 = np.array([
        [-0.041,  1.00,  1.00,  1.00], [-0.038,  1.00, -1.00, -1.00],
        [-0.008, -1.00,  1.00, -1.00], [ 0.087, -1.00, -1.00,  1.00],
        [-0.075,  0.38, -0.25, -0.47], [ 0.075, -0.38,  0.25,  0.47],
    ], dtype=np.float64)
    simps_42A = [(1, 2, 3, 4, 5), (0, 2, 3, 4, 5), (0, 1, 3, 4, 5), (0, 1, 2, 4, 5)]
    simps_42B = [(0, 1, 2, 3, 4), (0, 1, 2, 3, 5)]
    c4A = build_pachner_complex_hessian(V_42, simps_42A, GAMMA_0)
    c2B = build_pachner_complex_hessian(V_42, simps_42B, GAMMA_0)
    S_diff_42 = abs(c4A["S_Regge_total"] - c2B["S_Regge_total"])
    assert S_diff_42 < 1e-12

    s45 = mink_dot(V_42[5] - V_42[4], V_42[5] - V_42[4])
    v_met_42 = np.zeros(4, dtype=np.float64)
    for k, tr in enumerate(c4A["int_tris"]):
        i_v = [u for u in tr if u not in (4, 5)][0]
        si4 = mink_dot(V_42[4] - V_42[i_v], V_42[4] - V_42[i_v])
        si5 = mink_dot(V_42[5] - V_42[i_v], V_42[5] - V_42[i_v])
        v_met_42[k] = (si4 + si5 - s45) / (16.0 * c4A["A_int"][k])
    v_met_42 /= np.linalg.norm(v_met_42)
    Q_42, _ = linalg.qr(v_met_42[:, None], mode="full")
    V_nm_42 = Q_42[:, 1:]
    m42_dyn = complex(v_met_42 @ c4A["M_II_dyn"] @ v_met_42)
    m42_frz = complex(v_met_42 @ c4A["M_II_froz"] @ v_met_42)
    re_nm42_dyn = np.linalg.eigvalsh((V_nm_42.T @ c4A["M_II_dyn"] @ V_nm_42).real)
    re_nm42_frz = np.linalg.eigvalsh((V_nm_42.T @ c4A["M_II_froz"] @ V_nm_42).real)
    supp_42 = float(m42_frz.real / abs(m42_dyn.real))
    assert abs(m42_dyn.real) < 1e-10 and m42_frz.real > 100.0 and supp_42 > 1e12

    V0_51 = np.array([
        [ 0.138, -1.40,  0.32, -1.43], [ 0.073,  1.26, -0.99, -0.67],
        [ 0.071, -0.18,  1.01, -1.32], [-0.046, -0.96,  0.34, -0.20],
        [ 0.081, -0.75,  1.31,  1.34],
    ], dtype=np.float64)
    w_51 = np.array([0.16, 0.24, 0.18, 0.22, 0.20], dtype=np.float64)
    V_51 = np.vstack([V0_51, (w_51 @ V0_51)[None, :]])
    simps_51A = [(1, 2, 3, 4, 5), (0, 2, 3, 4, 5), (0, 1, 3, 4, 5), (0, 1, 2, 4, 5), (0, 1, 2, 3, 5)]
    simps_51B = [(0, 1, 2, 3, 4)]
    c5A = build_pachner_complex_hessian(V_51, simps_51A, GAMMA_0)
    c1B = build_pachner_complex_hessian(V_51, simps_51B, GAMMA_0)
    S_diff_51 = abs(c5A["S_Regge_total"] - c1B["S_Regge_total"])
    assert S_diff_51 < 1e-12 and c5A["n_diff_zero"] == 4

    J_Al_51 = np.zeros((10, 5), dtype=np.float64)
    for k, tr in enumerate(c5A["int_tris"]):
        i, j = [u for u in tr if u != 5]
        s_ij = mink_dot(V_51[i] - V_51[j], V_51[i] - V_51[j])
        s_i5 = mink_dot(V_51[i] - V_51[5], V_51[i] - V_51[5])
        s_j5 = mink_dot(V_51[j] - V_51[5], V_51[j] - V_51[5])
        J_Al_51[k, i] = math.sqrt(s_i5) * (s_ij + s_j5 - s_i5) / (8.0 * c5A["A_int"][k])
        J_Al_51[k, j] = math.sqrt(s_j5) * (s_ij + s_i5 - s_j5) / (8.0 * c5A["A_int"][k])
    J_lx = np.array([(ETA @ (V_51[5] - V_51[i])) / math.sqrt(mink_dot(V_51[5] - V_51[i], V_51[5] - V_51[i])) for i in range(5)])
    J_diff = J_Al_51 @ J_lx
    V_diff, _ = linalg.qr(J_diff, mode="economic")
    U_met, S_met, _ = linalg.svd(J_Al_51 - V_diff @ (V_diff.T @ J_Al_51))
    assert S_met[0] > 1.0 and S_met[1] < 1e-13
    v_met_51 = U_met[:, 0]
    Q_51, _ = linalg.qr(np.hstack([V_diff, v_met_51[:, None]]), mode="full")
    V_nm_51 = Q_51[:, 5:]

    re_diff_dyn = np.linalg.eigvalsh((V_diff.T @ c5A["M_II_dyn"] @ V_diff).real)
    re_diff_frz = np.linalg.eigvalsh((V_diff.T @ c5A["M_II_froz"] @ V_diff).real)
    m51_met_dyn = complex(v_met_51 @ c5A["M_II_dyn"] @ v_met_51)
    m51_met_frz = complex(v_met_51 @ c5A["M_II_froz"] @ v_met_51)
    re_nm51_dyn = np.linalg.eigvalsh((V_nm_51.T @ c5A["M_II_dyn"] @ V_nm_51).real)
    re_nm51_frz = np.linalg.eigvalsh((V_nm_51.T @ c5A["M_II_froz"] @ V_nm_51).real)
    supp_51 = float(m51_met_frz.real / abs(m51_met_dyn.real))
    assert float(np.max(np.abs(re_diff_dyn))) < 1e-10 and abs(m51_met_dyn.real) < 1e-10 and supp_51 > 1e12

    # 3D. Exact 1/L^2 tensor graviton propagator from 114D EPRL Hessian via exact algebraic closure projector P_R (zero FD!)
    l0 = np.array([math.sqrt(mink_dot(V0[j] - V0[i], V0[j] - V0[i])) for i, j in EDGES_V], dtype=np.float64)
    A0, Th0, J_Al, _, J_Thl = analytic_area_and_theta_jacobians(l0, lorentzian=True)
    M_Regge = 0.5 * (J_Thl @ linalg.inv(J_Al) + (J_Thl @ linalg.inv(J_Al)).T)
    M_LS_norm = compute_ls_intertwiner_norm_hessian(geom)

    # Exact algebraic Regge-coherent projector P_R: linearized 3D closure C_clos [dA; w] = 0
    # + exact minimization of Re(M_70|_{gamma=0}) over the 10 tetrahedral shape modes.
    C_clos = np.zeros((15, 70), dtype=np.float64)
    for a in range(5):
        for ie, (x, y) in enumerate(FACES):
            if x == a or y == a:
                b = y if x == a else x
                n = geom["n_ab"][(a, b)]
                A_f = geom["A"][(x, y)]
                C_clos[3 * a: 3 * a + 3, ie] = n
                idx_p = DP_IDX[(a, b)]
                for j_ax in range(3):
                    ej = np.zeros(3); ej[j_ax] = 1.0
                    C_clos[3 * a: 3 * a + 3, 10 + 3 * idx_p + j_ax] = A_f * np.cross(ej, n)
    C_w, C_A = C_clos[:, 10:], C_clos[:, :10]
    U_c, S_c, Vh_c = linalg.svd(C_w)
    N_w = Vh_c[15:, :].T
    W0 = -Vh_c[:15, :].T @ np.diag(1.0 / S_c) @ U_c.T @ C_A
    P0 = np.vstack([np.eye(10), W0])
    Pu = np.vstack([np.zeros((10, 45)), N_w])
    _, _, H44_g0, _, _, HxB_g0, HBB_g0 = exact_114_eprl_hessian(geom, xi, geom["g_plus"], z_plus, 0.0)
    M_70_g0 = HxB_g0.T @ linalg.solve(H44_g0, HxB_g0) - HBB_g0
    M_Au_re = (P0.T @ M_70_g0 @ Pu).real
    M_uu_re = (Pu.T @ M_70_g0 @ Pu).real
    ev_r, U_r = linalg.eigh(M_uu_re)
    pos_r = ev_r > 1e-9 * ev_r[-1]
    assert int(np.sum(pos_r)) == 10
    U_regge = -(U_r[:, pos_r] * (1.0 / ev_r[pos_r])[None, :]) @ (U_r[:, pos_r].T @ M_Au_re.T)
    P_R = P0 + Pu @ U_regge
    W_perp = P_R[10:, :]
    assert float(np.linalg.norm(P_R.T @ M_70_g0 @ P_R)) < 1e-13

    _, _, H44_0, Mp_0, _, HxB_0, HBB_0 = exact_114_eprl_hessian(geom, xi, geom["g_plus"], z_plus, GAMMA_0)
    M_70 = HxB_0.T @ linalg.solve(H44_0, HxB_0) - HBB_0
    M_rc = P_R.T @ M_70 @ P_R
    M_54 = HxB_0[:, :10].T @ linalg.solve(H44_0, HxB_0[:, :10])
    M_nf = M_54 - M_LS_norm

    C_bnd_1 = 0.5 * np.diag(1.0 / A0)
    inv_AA = np.outer(1.0 / A0, 1.0 / A0)
    G_Regge_1 = linalg.inv(C_bnd_1 + 1j * GAMMA_0 * M_Regge) * inv_AA
    G_rc_1 = linalg.inv(C_bnd_1 + M_rc) * inv_AA
    G_nf_1 = linalg.inv(C_bnd_1 + M_nf) * inv_AA
    rel_err_rc = float(np.linalg.norm(G_rc_1 - G_Regge_1) / np.linalg.norm(G_Regge_1))
    s2_rc = complex((P_SPIN2.T @ G_rc_1 @ P_SPIN2)[0, 0])
    s2_reg = complex((P_SPIN2.T @ G_Regge_1 @ P_SPIN2)[0, 0])
    s2_rel_err = float(abs(s2_rc - s2_reg) / abs(s2_reg))
    assert float(np.linalg.norm(M_rc.real)) < 1e-13 and rel_err_rc < 1e-12 and s2_rel_err < 1e-12

    # End-to-end 1/lambda (~ 1/L^2) propagator scaling across lambda = 4, 16, 64, 256
    lam_prop = [4, 16, 64, 256]
    prop_frob_rc, prop_s2_abs_rc, prop_frob_nf = [], [], []
    for lam in lam_prop:
        g_lam = dict(geom)
        g_lam["A"] = {e: float(lam) * geom["A"][e] for e in FACES}
        _, _, H44_l, _, _, HxB_l, HBB_l = exact_114_eprl_hessian(g_lam, xi, geom["g_plus"], z_plus, GAMMA_0)
        M_70_l = HxB_l.T @ linalg.solve(H44_l, HxB_l) - HBB_l
        P_R_l = np.vstack([np.eye(10), W_perp / float(lam)])
        M_rc_l = P_R_l.T @ M_70_l @ P_R_l
        M_nf_l = HxB_l[:, :10].T @ linalg.solve(H44_l, HxB_l[:, :10]) - compute_ls_intertwiner_norm_hessian(g_lam)
        A_l = A0 * float(lam)
        inv_AA_l = np.outer(1.0 / A_l, 1.0 / A_l)
        G_rc_l = linalg.inv(C_bnd_1 / float(lam) + M_rc_l) * inv_AA_l
        G_nf_l = linalg.inv(C_bnd_1 / float(lam) + M_nf_l) * inv_AA_l
        prop_frob_rc.append(float(np.linalg.norm(G_rc_l)))
        prop_s2_abs_rc.append(float(abs((P_SPIN2.T @ G_rc_l @ P_SPIN2)[0, 0])))
        prop_frob_nf.append(float(np.linalg.norm(G_nf_l)))
    prop_slope_L = float(np.polyfit(np.log(np.sqrt(lam_prop)), np.log(prop_s2_abs_rc), 1)[0])
    assert abs(prop_slope_L + 2.0) < 1e-12

    # Explicit gamma-independence verification at Meissner gamma_M = 0.237533
    gamma_M = solve_lqg_partition_root("DL_m_pm_j", "casimir")
    k4_M = analyze_curved_K4_ring(0.20, gamma_M)
    c4A_M = build_pachner_complex_hessian(V_42, simps_42A, gamma_M)
    m42_dyn_M = complex(v_met_42 @ c4A_M["M_II_dyn"] @ v_met_42)
    m42_frz_M = complex(v_met_42 @ c4A_M["M_II_froz"] @ v_met_42)
    supp_42_M = float(m42_frz_M.real / abs(m42_dyn_M.real))
    c5A_M = build_pachner_complex_hessian(V_51, simps_51A, gamma_M)
    re_diff_dyn_M = np.linalg.eigvalsh((V_diff.T @ c5A_M["M_II_dyn"] @ V_diff).real)
    re_diff_frz_M = np.linalg.eigvalsh((V_diff.T @ c5A_M["M_II_froz"] @ V_diff).real)
    m51_met_dyn_M = complex(v_met_51 @ c5A_M["M_II_dyn"] @ v_met_51)
    m51_met_frz_M = complex(v_met_51 @ c5A_M["M_II_froz"] @ v_met_51)
    supp_51_M = float(m51_met_frz_M.real / abs(m51_met_dyn_M.real))
    assert abs(m42_dyn_M.real) < 1e-10 and supp_42_M > 1e12
    assert float(np.max(np.abs(re_diff_dyn_M))) < 1e-10 and abs(m51_met_dyn_M.real) < 1e-10 and supp_51_M > 1e12
    assert c4A["max_bg_deficit"] < 1e-14 and c5A["max_bg_deficit"] < 1e-14

    # Physical-area Immirzi gamma-cancellation across ALL FIVE gamma in {gamma_0, gamma_M, 0.5, 1.0, pi}
    all_gammas_5 = [GAMMA_0, gamma_M, 0.5, 1.0, PI]
    G_phys_Regge = linalg.inv(C_bnd_1 + 1j * M_Regge) * inv_AA
    G_phys_rc = GAMMA_0 * linalg.inv(GAMMA_0 * C_bnd_1 + M_rc) * inv_AA
    G_phys_nf = GAMMA_0 * linalg.inv(GAMMA_0 * C_bnd_1 + M_nf) * inv_AA
    gamma_cancel_rc_err = float(np.linalg.norm(G_phys_rc - G_phys_Regge) / np.linalg.norm(G_phys_Regge))
    gamma_cancel_nf_err = float(np.linalg.norm(G_phys_nf - G_phys_Regge) / np.linalg.norm(G_phys_Regge))
    assert gamma_cancel_rc_err < 1e-12

    single_simplex_5gamma = []
    for g_val in all_gammas_5:
        _, _, H44_g, _, _, HxB_g, HBB_g = exact_114_eprl_hessian(geom, xi, geom["g_plus"], z_plus, g_val)
        M_rc_g = P_R.T @ (HxB_g.T @ linalg.solve(H44_g, HxB_g) - HBB_g) @ P_R
        G_phys_g = g_val * linalg.inv(g_val * C_bnd_1 + M_rc_g) * inv_AA
        err_M_g = float(np.linalg.norm(M_rc_g - 1j * g_val * M_Regge) / np.linalg.norm(g_val * M_Regge))
        err_Re_g = float(np.linalg.norm(M_rc_g.real))
        err_G_g = float(np.linalg.norm(G_phys_g - G_phys_Regge) / np.linalg.norm(G_phys_Regge))
        assert err_M_g < 1e-12 and err_Re_g < 1e-13 and err_G_g < 1e-12
        single_simplex_5gamma.append({
            "gamma": g_val, "M_rc_vs_igamma_MRegge_rel_err": err_M_g,
            "Re_M_rc_norm": err_Re_g, "G_phys_gamma_indep_rel_err": err_G_g,
        })
    gamma_cancel_rc_M_err = single_simplex_5gamma[1]["G_phys_gamma_indep_rel_err"]

    # 3E. Discrete Palatini-to-Metric Schur-Complement Theorem:
    # M_II^dyn(gamma) J_{A,l} = +i gamma J_{sum Theta,l} = -i gamma J_{eps,l}
    # Verified across all 5 gammas on flat 4->2, flat 5->1, and curved 4->2, plus K=4 0-interior-edge boundary.
    simps_42_flat = [lorentz_simplex_geometry(V_42[list(vt)].copy()) for vt in simps_42A]
    int_tris_42 = c4A["int_tris"]
    J_Al_42p, J_sumTh_42p, H_pal_42p, _, _ = compute_exact_complex_jacobians(simps_42_flat, simps_42A, [(4, 5)], int_tris_42)
    Q42p, _ = linalg.qr(J_Al_42p, mode="full")
    q_par_42p, Q_nm_42p = Q42p[:, :1], Q42p[:, 1:]
    palatini_flat_42 = []
    for g_val in all_gammas_5:
        cg = build_general_complex_hessian_from_simps(simps_42_flat, simps_42A, g_val)
        M = cg["M_II_dyn"]
        targ = 1j * g_val * J_sumTh_42p
        os_err = float(np.linalg.norm(M @ J_Al_42p - targ) / np.linalg.norm(targ))
        M_pp, M_pm, M_mm = q_par_42p.T @ M @ q_par_42p, Q_nm_42p.T @ M @ q_par_42p, Q_nm_42p.T @ M @ Q_nm_42p
        M_after_nm = complex((M_pp - M_pm.T @ linalg.solve(M_mm, M_pm))[0, 0])
        assert os_err < 1e-9 and cg["twostage_schur_err"] < 1e-10
        palatini_flat_42.append({
            "gamma": g_val, "onesided_palatini_rel_err": os_err,
            "twostage_schur_err": cg["twostage_schur_err"],
            "re_M_on_metric_norm": float(np.linalg.norm(M.real @ q_par_42p)),
            "cross_Re_norm": float(np.linalg.norm(M_pm.real)),
            "cross_Im_norm": float(np.linalg.norm(M_pm.imag)),
            "M_par_over_igamma": float((M_pp[0, 0] / (1j * g_val)).real),
            "M_par_after_nm_Re": M_after_nm.real, "M_par_after_nm_Im": M_after_nm.imag,
        })

    simps_51_flat = [lorentz_simplex_geometry(V_51[list(vt)].copy()) for vt in simps_51A]
    int_edges_51 = [(i, 5) for i in range(5)]
    int_tris_51 = c5A["int_tris"]
    J_Al_51p, J_sumTh_51p, H_pal_51p, _, _ = compute_exact_complex_jacobians(simps_51_flat, simps_51A, int_edges_51, int_tris_51)
    diffeo_geom_err = float(np.linalg.norm(J_sumTh_51p @ J_lx) / (np.linalg.norm(J_sumTh_51p) * np.linalg.norm(J_lx)))
    assert diffeo_geom_err < 1e-13
    Q51p, _ = linalg.qr(J_Al_51p, mode="full")
    Q_par_51p, Q_nm_51p = Q51p[:, :5], Q51p[:, 5:]
    B_diff_51 = Q_par_51p.T @ V_diff
    B_br_51 = Q_par_51p.T @ v_met_51[:, None]
    palatini_flat_51 = []
    for g_val in all_gammas_5:
        cg = build_general_complex_hessian_from_simps(simps_51_flat, simps_51A, g_val)
        M = cg["M_II_dyn"]
        targ = 1j * g_val * J_sumTh_51p
        os_err = float(np.linalg.norm(M @ J_Al_51p - targ) / np.linalg.norm(targ))
        diff10_err = float(np.linalg.norm(M @ V_diff) / np.linalg.norm(M))
        M_pp, M_pm, M_mm = Q_par_51p.T @ M @ Q_par_51p, Q_nm_51p.T @ M @ Q_par_51p, Q_nm_51p.T @ M @ Q_nm_51p
        M_after_nm = M_pp - M_pm.T @ linalg.solve(M_mm, M_pm)
        br_after_nm = complex((B_br_51.T @ M_after_nm @ B_br_51)[0, 0])
        assert os_err < 1e-9 and diff10_err < 1e-10
        palatini_flat_51.append({
            "gamma": g_val, "onesided_palatini_rel_err": os_err,
            "diffeo_full10_rel_err": diff10_err,
            "cross_diffeo_nm_norm": float(np.linalg.norm(Q_nm_51p.T @ M @ V_diff)),
            "cross_breathing_nm_Re_norm": float(np.linalg.norm((Q_nm_51p.T @ M @ v_met_51).real)),
            "cross_breathing_nm_Im_norm": float(np.linalg.norm((Q_nm_51p.T @ M @ v_met_51).imag)),
            "breathing_over_igamma": float(((v_met_51 @ M @ v_met_51) / (1j * g_val)).real),
            "breathing_after_nm_Re": br_after_nm.real, "breathing_after_nm_Im": br_after_nm.imag,
            "diffeo_after_nm_norm": float(np.linalg.norm(M_after_nm @ B_diff_51)),
        })

    # Curved 4 -> 2 complex (stretching interior edge l_45 by +0.002 off flat Minkowski embedding)
    s_flat42 = np.array([[mink_dot(V_42[j] - V_42[i], V_42[j] - V_42[i]) for j in range(6)] for i in range(6)], dtype=np.float64)
    s_curv42 = s_flat42.copy()
    s_curv42[4, 5] = s_curv42[5, 4] = (math.sqrt(s_flat42[4, 5]) + 0.002) ** 2
    simps_42_curv = []
    for vt in simps_42A:
        V_loc = embed_lorentz_simplex_from_lengths(s_curv42[np.ix_(list(vt), list(vt))])
        if float(np.linalg.det(V_42[list(vt)][1:] - V_42[list(vt)][0])) * float(np.linalg.det(V_loc[1:] - V_loc[0])) < 0.0:
            V_loc[:, 1] *= -1.0
        simps_42_curv.append(lorentz_simplex_geometry(V_loc))
    J_Al_42c, J_sumTh_42c, H_pal_42c, H_regge_42c, eps_bg_42c = compute_exact_complex_jacobians(simps_42_curv, simps_42A, [(4, 5)], int_tris_42)
    v_unit_42c = (J_Al_42c / np.linalg.norm(J_Al_42c))[:, 0]
    palatini_curved_42 = []
    for g_val in (GAMMA_0, gamma_M, 1.0):
        cg = build_general_complex_hessian_from_simps(simps_42_curv, simps_42A, g_val)
        M, Mf = cg["M_II_dyn"], cg["M_II_froz"]
        targ = 1j * g_val * J_sumTh_42c
        os_err = float(np.linalg.norm(M @ J_Al_42c - targ) / np.linalg.norm(targ))
        froz_re, dyn_re, dyn_im = float((v_unit_42c @ Mf @ v_unit_42c).real), float((v_unit_42c @ M @ v_unit_42c).real), float((v_unit_42c @ M @ v_unit_42c).imag)
        assert os_err < 1e-9 and froz_re / abs(dyn_re) > 1e12
        palatini_curved_42.append({
            "gamma": g_val, "max_abs_deficit_rad": float(np.max(np.abs(eps_bg_42c))),
            "onesided_palatini_rel_err": os_err, "frozen_metric_Re": froz_re,
            "dynamic_metric_Re": dyn_re, "dynamic_metric_Im": dyn_im,
            "dynamic_metric_Im_over_gamma": dyn_im / g_val,
            "curved_suppression_ratio": froz_re / abs(dyn_re),
            "H_palatini_val": float(H_pal_42c[0, 0]), "H_regge_full_val": float(H_regge_42c[0, 0]),
            "curvature_shift_eps_d2A": float(H_regge_42c[0, 0] + H_pal_42c[0, 0]),
        })

    # Curved K = 4 ring topological boundary: verify 0 interior edges + multi-gamma Re M_00 drift
    k4_vt = [(3, 4, 0, 1, 2), (4, 5, 0, 1, 2), (5, 6, 0, 1, 2), (6, 3, 0, 1, 2)]
    k4_tets = {}
    for v, vt in enumerate(k4_vt):
        for a in range(5):
            k4_tets.setdefault(tuple(sorted(vt[i] for i in range(5) if i != a)), []).append(v)
    k4_bdy_e = {tuple(sorted((t[i], t[j]))) for t, inc in k4_tets.items() if len(inc) == 1 for i in range(4) for j in range(i + 1, 4)}
    k4_all_e = {tuple(sorted((vt[i], vt[j]))) for vt in k4_vt for i in range(5) for j in range(i + 1, 5)}
    k4_n_int_edges = len(k4_all_e - k4_bdy_e)
    assert k4_n_int_edges == 0
    k4_by_gamma = [
        {"gamma": g_val, "M00_dyn_Re": rk["M00_dyn_Re"], "M00_dyn_Im": rk["M00_dyn_Im"], "suppression": rk["M00_re_suppression"]}
        for g_val in (GAMMA_0, gamma_M, 0.5, 1.0)
        for rk in [analyze_curved_K4_ring(0.20, g_val)]
    ]

    # One-loop Pachner measure scaling on 4 -> 2 and 5 -> 1 (rescaling coords by 2 -> Lambda = 4)
    ln_Lam = math.log(4.0)
    c4A_2 = build_pachner_complex_hessian(2.0 * V_42, simps_42A, GAMMA_0)
    c2B_2 = build_pachner_complex_hessian(2.0 * V_42, simps_42B, GAMMA_0)
    c5A_2 = build_pachner_complex_hessian(2.0 * V_51, simps_51A, GAMMA_0)
    c1B_2 = build_pachner_complex_hessian(2.0 * V_51, simps_51B, GAMMA_0)

    def pachner_oneloop(cA1, cB1, cA2, cB2, p_zero=0.0):
        eHA = (cA2["logdet_H"] - cA1["logdet_H"]) / ln_Lam
        eHB = (cB2["logdet_H"] - cB1["logdet_H"]) / ln_Lam
        eMA = (cA2["logdet_M"] - cA1["logdet_M"]) / ln_Lam
        eMB = (cB2["logdet_M"] - cB1["logdet_M"]) / ln_Lam
        p_bulk = (-0.5 * eHA + 10.0 * cA1["n_vertices"] + 4.0 * cA1["n_int_tets"]) - (-0.5 * eHB + 10.0 * cB1["n_vertices"] + 4.0 * cB1["n_int_tets"])
        p_M = -0.5 * (eMA - eMB)
        dNf = cA1["n_int_faces"] - cB1["n_int_faces"]
        dp_const = p_bulk + p_M + p_zero
        return {"Delta_p_alpha1": dp_const + dNf, "alpha_star": -dp_const / float(dNf)}

    ol_42 = pachner_oneloop(c4A, c2B, c4A_2, c2B_2, p_zero=0.0)
    ol_51_area = pachner_oneloop(c5A, c1B, c5A_2, c1B_2, p_zero=4.0)
    # Faddeev-Popov scaling: J_diff scales as Lambda^{+1/2} per mode -> det_FP ~ Lambda^{+2}
    ol_51_fp = pachner_oneloop(c5A, c1B, c5A_2, c1B_2, p_zero=2.0)
    assert abs(ol_42["alpha_star"] - 3.625) < 1e-6 and abs(ol_51_area["alpha_star"] - 2.60) < 1e-6 and abs(ol_51_fp["alpha_star"] - 2.80) < 1e-6

    # 1D Gaussian chain block-doubling RG illustration (L = 1..64; purely first-principles parameters)
    k_regge_s2 = float(GAMMA_0 * (P_SPIN2.T @ M_Regge @ P_SPIN2)[0, 0])
    k_frz_raw = float((P_SPIN2.T @ M_nf.real @ P_SPIN2)[0, 0])
    k_frz_sc = k_frz_raw * k4_res["relax_factor"]

    def rg_chain(k_deriv, k_mass):
        a, b = complex(k_deriv + k_mass, -k_regge_s2), complex(-k_deriv, +k_regge_s2)
        out = []
        for step in range(7):
            L = 1 << step
            out.append({"L": L, "G_ratio": float(abs(-L * b) / k_regge_s2)})
            a, b = a - (b * b) / (2.0 * a), -(b * b) / (2.0 * a)
        return out

    rg_frz_raw = rg_chain(0.0, k_frz_raw)
    rg_frz_sc = rg_chain(0.0, k_frz_sc)
    rg_dyn_pure = rg_chain(0.0, 0.0)
    xi_raw = float(1.0 / abs(cmath.acosh(1.0 + 1j * k_frz_raw / k_regge_s2).real))
    xi_sc = float(1.0 / abs(cmath.acosh(1.0 + 1j * k_frz_sc / k_regge_s2).real))
    assert abs(rg_dyn_pure[-1]["G_ratio"] - 1.0) < 1e-13

    print(f"  Causal projector (gamma_0={GAMMA_0:.4f}): ord-2 |C_-/C_+|={proper_by_gamma[0]['proper_fit']['C_minus_over_C_plus_nl']:.2e}; ord-6 pure 1-branch resid={single_branch_conv[-1]['pure_one_branch_rel_resid']:.2e} (40/40 random simplex lock)")
    print(f"  Palatini Schur theorem (all 5 gammas): flat 4->2 err<={max(r['onesided_palatini_rel_err'] for r in palatini_flat_42):.2e}, flat 5->1 err<={max(r['onesided_palatini_rel_err'] for r in palatini_flat_51):.2e}, curved 4->2 err<={max(r['onesided_palatini_rel_err'] for r in palatini_curved_42):.2e} ({palatini_curved_42[0]['curved_suppression_ratio']:.2e}x)")
    print(f"  4->2 metric mass (gamma_0): frozen={m42_frz.real:+.3f} -> dynamic={m42_dyn.real:+.2e} ({supp_42:.2e}x); (gamma_M): {supp_42_M:.2e}x")
    print(f"  5->1 metric mass (gamma_0): frozen={m51_met_frz.real:+.3f} -> dynamic={m51_met_dyn.real:+.2e} ({supp_51:.2e}x), 4 diffeo < {float(np.max(np.abs(re_diff_dyn))):.2e}; (gamma_M): {supp_51_M:.2e}x")
    print(f"  1/L^2 spin-2 graviton propagator (exact P_R): slope vs L = {prop_slope_L:.12f}, spin-2 rel err = {s2_rel_err:.2e}, 5-gamma cancel err in [{min(r['G_phys_gamma_indep_rel_err'] for r in single_simplex_5gamma):.2e}, {max(r['G_phys_gamma_indep_rel_err'] for r in single_simplex_5gamma):.2e}]")
    print(f"  1D RG chain: xi_raw={xi_raw:.3f}, xi_sc={xi_sc:.3f} (k_regge={k_regge_s2:.5f}, k_frz_raw={k_frz_raw:.5f}, k_frz_sc={k_frz_sc:.5e})")

    return {
        "orientation_invariants": {
            "V4": geom["V4"], "S_Regge_Lor": S_regge,
            "det1234_plus": inv_p["det1234"], "det1234_minus": inv_m["det1234"],
            "chi_pleb_plus": inv_p["chi_pleb"], "chi_pleb_minus": inv_m["chi_pleb"],
            "unitary_reversal_err": unitary_rev_err,
            "joint_parity_err": joint_parity_err,
            "random_simplex_4diag_agreement_out_of_40": n_orient_agree,
        },
        "quantum_intertwiner_pi_Q": pi_q_scan,
        "proper_vertex_by_gamma": proper_by_gamma,
        "parameter_free_hard_Pi_Q": {
            "detU_odd_formula_max_err": detU_odd_max_err,
            "Q_grp_odd_err": q_grp_odd_err,
            "eta0_origin_decay_rate_c0": eta0_decay_rate,
            "near_origin_strip_ratio_L12": strip_ratio_L12,
            "near_origin_strip_ratio_L48": strip_ratio_L48,
            "single_branch_convergence": single_branch_conv,
            "soft_tanh_vs_hard_Theta": soft_tanh_audit,
        },
        "curved_K4_ring": {k: v for k, v in k4_res.items() if k != "simps"},
        "curved_K4_ring_boundary": {
            "n_interior_edges": k4_n_int_edges,
            "by_gamma": k4_by_gamma,
        },
        "palatini_schur_theorem": {
            "flat_42_by_gamma": palatini_flat_42,
            "flat_51_by_gamma": palatini_flat_51,
            "flat_51_diffeo_geom_err": diffeo_geom_err,
            "curved_42_by_gamma": palatini_curved_42,
            "single_simplex_114D_5gamma": single_simplex_5gamma,
        },
        "pachner_42": {
            "S_Regge_diff": S_diff_42,
            "max_bg_deficit": c4A["max_bg_deficit"],
            "frozen_Re": m42_frz.real, "frozen_Im": m42_frz.imag,
            "dynamic_Re": m42_dyn.real, "dynamic_Im": m42_dyn.imag,
            "suppression_ratio": supp_42,
            "non_metric_dyn_Re": re_nm42_dyn.tolist(), "non_metric_frz_Re": re_nm42_frz.tolist(),
            "oneloop_scaling": ol_42,
        },
        "pachner_51": {
            "S_Regge_diff": S_diff_51,
            "max_bg_deficit": c5A["max_bg_deficit"],
            "diff_4D_frz_Re": re_diff_frz.tolist(), "diff_4D_dyn_Re": re_diff_dyn.tolist(),
            "metric_1D_frz_Re": m51_met_frz.real, "metric_1D_frz_Im": m51_met_frz.imag,
            "metric_1D_dyn_Re": m51_met_dyn.real, "metric_1D_dyn_Im": m51_met_dyn.imag,
            "metric_1D_suppression": supp_51,
            "non_metric_5D_dyn_Re": re_nm51_dyn.tolist(), "non_metric_5D_frz_Re": re_nm51_frz.tolist(),
            "smallest_4_sv_dyn": c5A["sv_II"][-4:].tolist(),
            "oneloop_area": ol_51_area, "oneloop_fp": ol_51_fp,
        },
        "meissner_gamma_M_check": {
            "gamma_M": gamma_M,
            "K4_ring": {k: v for k, v in k4_M.items() if k != "simps"},
            "pachner_42": {
                "frozen_Re": m42_frz_M.real, "dynamic_Re": m42_dyn_M.real,
                "dynamic_Im": m42_dyn_M.imag, "suppression_ratio": supp_42_M,
            },
            "pachner_51": {
                "diff_4D_frz_Re": re_diff_frz_M.tolist(), "diff_4D_dyn_Re": re_diff_dyn_M.tolist(),
                "metric_1D_frz_Re": m51_met_frz_M.real, "metric_1D_dyn_Re": m51_met_dyn_M.real,
                "metric_1D_dyn_Im": m51_met_dyn_M.imag, "metric_1D_suppression": supp_51_M,
            },
            "propagator_gamma_cancel_err": gamma_cancel_rc_M_err,
        },
        "propagator_1overL2": {
            "lambdas": lam_prop, "L_eff": [math.sqrt(l) for l in lam_prop],
            "spin2_abs_rc": prop_s2_abs_rc, "frob_rc": prop_frob_rc, "frob_nf": prop_frob_nf,
            "slope_vs_L": prop_slope_L, "regge_coherent_rel_err": rel_err_rc, "spin2_rel_err": s2_rel_err,
            "gamma_cancel_rc_err": gamma_cancel_rc_err, "gamma_cancel_rc_M_err": gamma_cancel_rc_M_err,
            "gamma_cancel_nf_err": gamma_cancel_nf_err,
            "spin2_rc_lam1": {"re": s2_rc.real, "im": s2_rc.imag},
            "spin2_regge_lam1": {"re": s2_reg.real, "im": s2_reg.imag},
        },
        "rg_chain_1D": {
            "k_regge_spin2": k_regge_s2, "k_frz_raw": k_frz_raw, "k_frz_scaled": k_frz_sc,
            "xi_raw": xi_raw, "xi_scaled": xi_sc,
            "frozen_raw": rg_frz_raw, "frozen_scaled": rg_frz_sc,
            "dynamic_pure": rg_dyn_pure,
        },
    }


# ==============================================================================
# PART 4: 4D SCHLAFLI IDENTITY, NONLINEAR SCHWARZSCHILD & CUBIC GRAVITON VERTEX
# ==============================================================================

def solve_regge_schwarzschild(r_nodes, M_bare):
    """
    Direct variational solver for the 1D spherically symmetry-reduced 4D
    Schwarzschild Regge action (varying shell lapses and radial edge lengths
    directly without assuming the continuum Schwarzschild metric).
    """
    N_r = len(r_nodes) - 1
    dr = np.diff(r_nodes)
    r_eff = r_nodes.copy()

    def grad_hess(x):
        N_v = np.empty(N_r + 1, dtype=np.float64)
        N_v[:N_r], N_v[N_r] = x[:N_r], 1.0
        ell = x[N_r:]
        grad = np.zeros(2 * N_r, dtype=np.float64)
        H = np.zeros((2 * N_r, 2 * N_r), dtype=np.float64)
        grad[0] += (r_eff[0] - M_bare)
        for k in range(N_r):
            Nk, Nkp, rk, rkp, drk, lk = N_v[k], N_v[k + 1], r_eff[k], r_eff[k + 1], dr[k], ell[k]
            il = 1.0 / lk
            il2, il3 = il * il, il * il * il
            grad[k] += 0.25 * (lk - drk * drk * il) - rk * drk * il
            grad[N_r + k] += 0.25 * (Nk + Nkp) * (1.0 + drk * drk * il2) - (rkp * Nkp - rk * Nk) * drk * il2
            h_Nkl = 0.25 * (1.0 + drk * drk * il2) + rk * drk * il2
            h_Nkpl = 0.25 * (1.0 + drk * drk * il2) - rkp * drk * il2
            h_ll = -0.5 * (Nk + Nkp) * drk * drk * il3 + 2.0 * (rkp * Nkp - rk * Nk) * drk * il3
            H[k, N_r + k] += h_Nkl
            H[N_r + k, k] += h_Nkl
            H[N_r + k, N_r + k] += h_ll
            if k + 1 < N_r:
                grad[k + 1] += 0.25 * (lk - drk * drk * il) + rkp * drk * il
                H[k + 1, N_r + k] += h_Nkpl
                H[N_r + k, k + 1] += h_Nkpl
        return grad, H

    x = np.concatenate([np.ones(N_r, dtype=np.float64), dr.copy()])
    tol = 1e-13 * max(1.0, float(r_nodes[-1]) / 40.0)
    for _ in range(35):
        g, H = grad_hess(x)
        if float(np.max(np.abs(g))) < tol:
            break
        step = linalg.solve(H, g)
        alpha = 1.0
        while alpha > 1e-6:
            xt = x - alpha * step
            if np.all(xt[:N_r] > 0.05) and np.all(xt[N_r:] > 0.5 * dr):
                x = xt
                break
            alpha *= 0.5
    N_sol = np.concatenate([x[:N_r], [1.0]])
    ell_sol = x[N_r:]
    r_mid = 0.5 * (r_nodes[:-1] + r_nodes[1:])
    inv_grr = (dr / ell_sol) ** 2
    u1, u2, uo = 1.0 / r_mid[-2], 1.0 / r_mid[-1], 1.0 / r_nodes[-1]
    inv_grr_out = inv_grr[-1] + (inv_grr[-1] - inv_grr[-2]) * (uo - u2) / (u2 - u1)
    f_nodes = (N_sol ** 2) * inv_grr_out
    rs_adm = float(r_mid[-1] * (1.0 - inv_grr[-1]))
    sp_f_u = _NotAKnotCubicSpline((1.0 / r_nodes)[::-1], f_nodes[::-1])
    sp_ig_u = _NotAKnotCubicSpline((1.0 / r_mid)[::-1], inv_grr[::-1])
    return {
        "r_mid": r_mid, "inv_grr": inv_grr, "f_nodes": f_nodes, "rs_adm": rs_adm,
        "sp_f": lambda r, s=sp_f_u: float(s(1.0 / r)),
        "sp_h": lambda r, s=sp_ig_u: 1.0 / float(s(1.0 / r)),
    }


def compute_light_deflection(f_fn, h_fn, r_min, r_max, n_quad=192):
    f_min = f_fn(r_min)
    th_low = math.asin(r_min / r_max)
    xs, ws = np.polynomial.legendre.leggauss(n_quad)
    thetas = 0.5 * (0.5 * PI - th_low) * xs + 0.5 * (0.5 * PI + th_low)
    w_th = 0.5 * (0.5 * PI - th_low) * ws
    tot = 0.0
    for th, w in zip(thetas, w_th):
        s, c = math.sin(th), math.cos(th)
        r = r_min / s
        tot += w * math.sqrt(h_fn(r) * (c * c) / ((f_min / f_fn(r)) - s * s))
    b_phys = r_min / math.sqrt(f_min)
    return b_phys, 2.0 * tot + 2.0 * math.asin(min(1.0, b_phys / r_max)) - PI


def compute_perihelion(f_fn, h_fn, r_p, r_a, n_quad=192):
    fp, fa = f_fn(r_p), f_fn(r_a)
    E2, L2 = linalg.solve(np.array([[1.0 / fp, -1.0 / (r_p ** 2)], [1.0 / fa, -1.0 / (r_a ** 2)]]), np.array([1.0, 1.0]))
    L = math.sqrt(L2)
    r_avg, r_amp = 0.5 * (r_p + r_a), 0.5 * (r_a - r_p)
    xs, ws = np.polynomial.legendre.leggauss(n_quad)
    chis, w_chi = 0.5 * PI * (xs + 1.0), 0.5 * PI * ws
    tot = 0.0
    for chi, w in zip(chis, w_chi):
        r = r_avg - r_amp * math.cos(chi)
        tot += w * (L * math.sqrt(h_fn(r)) * r_amp * math.sin(chi)) / (r * r * math.sqrt(E2 / f_fn(r) - L2 / (r * r) - 1.0))
    return 2.0 * tot - 2.0 * PI


# 4D Kuhn triangulation helpers for cubic 3-graviton vertex
PERMS_S4 = list(permutations(range(4)))
KUHN_SIMP_OFFSETS = []
for _p in PERMS_S4:
    _v, _cur = [(0, 0, 0, 0)], [0, 0, 0, 0]
    for _ax in _p:
        _cur[_ax] += 1
        _v.append(tuple(_cur))
    KUHN_SIMP_OFFSETS.append(_v)

KUHN_UNIQUE_TRIS = sorted({
    (tuple(v1[m] - v0[m] for m in range(4)), tuple(v2[m] - v0[m] for m in range(4)))
    for verts in KUHN_SIMP_OFFSETS for i, j, k in combinations(range(5), 3)
    for v0, v1, v2 in [(verts[i], verts[j], verts[k])]
})
TRI_IDX = {k: i for i, k in enumerate(KUHN_UNIQUE_TRIS)}
KUHN_EDGES = [(a, b, c, d) for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1) if (a, b, c, d) != (0, 0, 0, 0)]
EDGE_IDX = {off: i for i, off in enumerate(KUHN_EDGES)}
KUHN_SIMP_F = [
    [(verts[tri[0]], TRI_IDX[(tuple(verts[tri[1]][m] - verts[tri[0]][m] for m in range(4)),
                               tuple(verts[tri[2]][m] - verts[tri[0]][m] for m in range(4)))])
     for a_i, b_i in FACES for tri in [[v for v in range(5) if v != a_i and v != b_i]]]
    for verts in KUHN_SIMP_OFFSETS
]
KUHN_SIMP_E = [
    [(verts[i], EDGE_IDX[tuple(verts[j][m] - verts[i][m] for m in range(4))]) for i, j in EDGES_V]
    for verts in KUHN_SIMP_OFFSETS
]
KUHN_TRI_E = [
    (((0, 0, 0, 0), EDGE_IDX[d1]), ((0, 0, 0, 0), EDGE_IDX[d2]), (d1, EDGE_IDX[tuple(d2[m] - d1[m] for m in range(4))]))
    for d1, d2 in KUHN_UNIQUE_TRIS
]


def eval_continuum_EH_T4(ks, es, amps, n_grid=16, active_dims=2):
    xs = np.linspace(0.0, 2.0 * PI, n_grid, endpoint=False)
    mesh = np.meshgrid(*([xs] * active_dims), indexing="ij")
    n_pts = n_grid ** active_dims
    pts = np.zeros((n_pts, 4), dtype=np.float64)
    for d in range(active_dims):
        pts[:, d] = mesh[d].ravel()
    g = np.broadcast_to(np.eye(4), (n_pts, 4, 4)).copy()
    dg = np.zeros((n_pts, 4, 4, 4), dtype=np.float64)
    d2g = np.zeros((n_pts, 4, 4, 4, 4), dtype=np.float64)
    for I in range(3):
        cI = amps[I]
        if cI == 0.0:
            continue
        kI, eI = ks[I], es[I]
        ph = pts @ kI
        cs, sn = np.cos(ph), np.sin(ph)
        g += (cI * cs)[:, None, None] * eI[None, :, :]
        dg += (-cI * sn)[:, None, None, None] * kI[None, :, None, None] * eI[None, None, :, :]
        d2g += (-cI * cs)[:, None, None, None, None] * np.outer(kI, kI)[None, :, :, None, None] * eI[None, None, None, :, :]
    g_inv = np.linalg.inv(g)
    sqrt_g = np.sqrt(np.linalg.det(g))
    B = np.transpose(dg, (0, 2, 1, 3)) + np.transpose(dg, (0, 2, 3, 1)) - dg
    Gamma = 0.5 * np.einsum("pad,pdbc->pabc", g_inv, B)
    dg_inv = -np.einsum("pae,pref,pfd->prad", g_inv, dg, g_inv)
    dB = np.transpose(d2g, (0, 1, 3, 2, 4)) + np.transpose(d2g, (0, 1, 3, 4, 2)) - d2g
    dGamma = 0.5 * (np.einsum("prad,pdbc->prabc", dg_inv, B) + np.einsum("pad,prdbc->prabc", g_inv, dB))
    Ric = np.einsum("pccbd->pbd", dGamma) - np.einsum("pdcbc->pbd", dGamma) + np.einsum("pe,pebd->pbd", np.einsum("pcce->pe", Gamma), Gamma) - np.einsum("pcde,pebc->pbd", Gamma, Gamma)
    R_scal = np.einsum("pbd,pbd->p", g_inv, Ric)
    return 0.5 * ((2.0 * PI) ** 4) * float(np.mean(sqrt_g * R_scal))


def eval_kuhn_regge_T4(ks, es, amps, N_side, active_dims=2):
    a = (2.0 * PI) / float(N_side)
    gl_x, gl_w = np.polynomial.legendre.leggauss(5)
    gl_s, gl_w = 0.5 * (gl_x + 1.0), 0.5 * gl_w
    shape_act = (N_side,) * active_dims
    n_cells = N_side ** active_dims
    layer_fac = float(N_side ** (4 - active_dims))
    idx_g = np.meshgrid(*([np.arange(N_side)] * active_dims), indexing="ij")
    v_coords = np.zeros((n_cells, 4), dtype=np.float64)
    for d in range(active_dims):
        v_coords[:, d] = a * idx_g[d].ravel()
    s_edges = np.zeros((n_cells, 15), dtype=np.float64)
    eye4 = np.eye(4, dtype=np.float64)

    def eval_gdg(pts):
        n_p = pts.shape[0]
        gp = np.broadcast_to(eye4, (n_p, 4, 4)).copy()
        dgp = np.zeros((n_p, 4, 4, 4), dtype=np.float64)
        for I in range(3):
            if amps[I] == 0.0:
                continue
            ph = pts @ ks[I]
            gp += (amps[I] * np.cos(ph))[:, None, None] * es[I][None, :, :]
            dgp += (-amps[I] * np.sin(ph))[:, None, None, None] * ks[I][None, :, None, None] * es[I][None, None, :, :]
        return gp, dgp

    for e_i, off in enumerate(KUHN_EDGES):
        dx = a * np.array(off, dtype=np.float64)
        s_int = np.zeros(n_cells, dtype=np.float64)
        for sp, wp in zip(gl_s, gl_w):
            gs, _ = eval_gdg(v_coords + sp * dx[None, :])
            s_int += wp * np.einsum("pmn,m,n->p", gs, dx, dx)
        gm, dgm = eval_gdg(v_coords + 0.5 * dx[None, :])
        A_cov = np.einsum("padb,a,b->pd", dgm, dx, dx) - 0.5 * np.einsum("pdab,a,b->pd", dgm, dx, dx)
        s_edges[:, e_i] = s_int - (1.0 / 12.0) * np.einsum("pde,pd,pe->p", np.linalg.inv(gm), A_cov, A_cov)

    s_grid = s_edges.reshape(shape_act + (15,))

    def fetch(sh4, ei):
        arr = s_grid[..., ei]
        for d in range(active_dims):
            if sh4[d] != 0:
                arr = np.roll(arr, -sh4[d], axis=d)
        return arr.ravel()

    A_grid = np.zeros(shape_act + (50,), dtype=np.float64)
    for ti, ((sh0, e0), (sh1, e1), (sh2, e2)) in enumerate(KUHN_TRI_E):
        s0, s1, s2 = fetch(sh0, e0), fetch(sh1, e1), fetch(sh2, e2)
        A_grid[..., ti] = (0.25 * np.sqrt(2.0 * (s0 * s1 + s1 * s2 + s2 * s0) - s0 * s0 - s1 * s1 - s2 * s2)).reshape(shape_act)

    th_sum = np.zeros(shape_act + (50,), dtype=np.float64)
    M_b = np.zeros((n_cells, 6, 6), dtype=np.float64)
    M_b[:, 0, 1:] = 1.0
    M_b[:, 1:, 0] = 1.0
    for s_idx in range(24):
        M_b[:, 1:, 1:] = 0.0
        for le, (sh, ei) in enumerate(KUHN_SIMP_E[s_idx]):
            i, j = EDGES_V[le]
            sv = fetch(sh, ei)
            M_b[:, 1 + i, 1 + j] = sv
            M_b[:, 1 + j, 1 + i] = sv
        Kb = np.linalg.inv(M_b)[:, 1:, 1:]
        for fl, (ai, bi) in enumerate(FACES):
            v0_sh, tg = KUHN_SIMP_F[s_idx][fl]
            th = np.arccos(np.clip(Kb[:, ai, bi] / np.sqrt(Kb[:, ai, ai] * Kb[:, bi, bi]), -1.0, 1.0)).reshape(shape_act)
            for d in range(active_dims):
                if v0_sh[d] != 0:
                    th = np.roll(th, +v0_sh[d], axis=d)
            th_sum[..., tg] += th
    return layer_fac * float(np.sum(A_grid * ((2.0 * PI) - th_sum)))


def extract_V3_rich(eval_fn, eps1=4e-3, eps2=2e-3):
    def v3(eps):
        return sum(s1 * s2 * s3 * eval_fn((s1 * eps, s2 * eps, s3 * eps))
                   for s1 in (-1.0, 1.0) for s2 in (-1.0, 1.0) for s3 in (-1.0, 1.0)) / (8.0 * (eps ** 3))
    return (4.0 * v3(eps2) - v3(eps1)) / 3.0


def part4_continuum_regge_and_schlafli():
    print("\n=== PART 4: 4D Schlafli Identity, Nonlinear Schwarzschild & Cubic 3-Graviton Vertex ===")
    # 4A. Exact 4D Schlafli identity A^T J_{Theta,l} = 0 on Lorentzian & Euclidean 4-simplices
    V0, _ = build_benchmark_simplex()
    l_lor0 = np.array([math.sqrt(mink_dot(V0[j] - V0[i], V0[j] - V0[i])) for i, j in EDGES_V], dtype=np.float64)
    A_l0, _, _, _, J_Thl_l0 = analytic_area_and_theta_jacobians(l_lor0, lorentzian=True)
    schlafli_bench = float(np.linalg.norm(A_l0 @ J_Thl_l0) / (np.linalg.norm(A_l0) * np.linalg.norm(J_Thl_l0)))
    assert schlafli_bench < 1e-14

    rng = np.random.default_rng(1858)
    lor_errs, euc_errs = [], []
    for _ in range(10):
        V_p = V0 + rng.uniform(-0.05, 0.05, size=(5, 4))
        l_pert = np.array([math.sqrt(mink_dot(V_p[j] - V_p[i], V_p[j] - V_p[i])) for i, j in EDGES_V], dtype=np.float64)
        A_p, _, _, _, JT_p = analytic_area_and_theta_jacobians(l_pert, lorentzian=True)
        lor_errs.append(float(np.linalg.norm(A_p @ JT_p) / (np.linalg.norm(A_p) * np.linalg.norm(JT_p))))
        l_euc = np.ones(10) * (1.0 + rng.uniform(-0.08, 0.08, size=10))
        A_e, _, _, _, JT_e = analytic_area_and_theta_jacobians(l_euc, lorentzian=False)
        euc_errs.append(float(np.linalg.norm(A_e @ JT_e) / (np.linalg.norm(A_e) * np.linalg.norm(JT_e))))
    assert max(lor_errs) < 1e-14 and max(euc_errs) < 1e-14

    # Bulk multi-simplex Schlafli cancellation on curved K=4 ring
    ring_simps = build_curved_K_ring(4, eps_target=0.20)
    ring_schlafli_max = 0.0
    for s in ring_simps:
        Vs = s["V"]
        ls = np.array([math.sqrt(mink_dot(Vs[j] - Vs[i], Vs[j] - Vs[i])) for i, j in EDGES_V])
        As, _, _, _, JTs = analytic_area_and_theta_jacobians(ls, lorentzian=True)
        ring_schlafli_max = max(ring_schlafli_max, float(np.linalg.norm(As @ JTs) / (np.linalg.norm(As) * np.linalg.norm(JTs))))
    assert ring_schlafli_max < 1e-14

    # 4B. Nonlinear 4D Schwarzschild Regge convergence (dyadic radial mesh N_ext = 64, 128, 256, 512)
    r0, r_max_ext = 2.0, 1.0e7
    M_bare = 2.0 - math.sqrt(2.0)
    M_ADM_ex = M_bare - (M_bare ** 2) / (2.0 * r0)
    rs_ex = 2.0 * M_ADM_ex
    assert abs(rs_ex - 1.0) < 1e-15
    target_c2 = 15.0 * PI / 4.0
    f_ex = lambda r: 1.0 - rs_ex / r
    h_ex = lambda r: 1.0 / (1.0 - rs_ex / r)
    h_clk = lambda r: 1.0
    perih_wf_ex = compute_perihelion(f_ex, h_ex, 80.0, 120.0)

    asymp_rows = []
    for N_ext in [64, 128, 256, 512]:
        r_ext = np.geomspace(r0, r_max_ext, N_ext + 1)
        met = solve_regge_schwarzschild(r_ext, M_bare)
        M_meas = 0.5 * met["rs_adm"]
        r_mins = [40.0, 65.0, 100.0, 160.0, 260.0, 420.0]
        eps_b, dphis, dphis_clk = [], [], []
        for rm in r_mins:
            bp, dp = compute_light_deflection(met["sp_f"], met["sp_h"], rm, r_max_ext * 0.99)
            _, dpc = compute_light_deflection(met["sp_f"], h_clk, rm, r_max_ext * 0.99)
            eps_b.append(M_meas / bp)
            dphis.append(dp)
            dphis_clk.append(dpc)
        eps_b = np.array(eps_b)
        X = np.column_stack([eps_b, eps_b ** 2, eps_b ** 3, eps_b ** 4])
        coef, *_ = np.linalg.lstsq(X, np.array(dphis), rcond=None)
        coef_c, *_ = np.linalg.lstsq(X, np.array(dphis_clk), rcond=None)
        perih_r = compute_perihelion(met["sp_f"], met["sp_h"], 80.0, 120.0)
        perih_c = compute_perihelion(met["sp_f"], h_clk, 80.0, 120.0)
        asymp_rows.append({
            "N_ext": N_ext, "c1": float(coef[0]), "c1_rel_err": abs(float(coef[0]) - 4.0) / 4.0,
            "c1_ratio_over_clk": float(coef[0] / coef_c[0]),
            "c2": float(coef[1]), "c2_rel_err": abs(float(coef[1]) - target_c2) / target_c2,
            "perih_rad": perih_r, "perih_ex_rad": perih_wf_ex,
            "perih_rel_err": abs(perih_r - perih_wf_ex) / perih_wf_ex,
            "perih_ratio_over_clk": perih_r / perih_c,
        })

    ns_e = np.array([r["N_ext"] for r in asymp_rows], dtype=float)
    slope_c1 = float(np.polyfit(np.log(1.0 / ns_e), np.log([r["c1_rel_err"] for r in asymp_rows]), 1)[0])
    slope_c2 = float(np.polyfit(np.log(1.0 / ns_e), np.log([r["c2_rel_err"] for r in asymp_rows]), 1)[0])
    slope_pr = float(np.polyfit(np.log(1.0 / ns_e), np.log([r["perih_rel_err"] for r in asymp_rows]), 1)[0])
    assert abs(slope_c1 - 2.0) < 0.05 and abs(slope_c2 - 2.0) < 0.15 and asymp_rows[-1]["c1_rel_err"] < 2e-4

    # Uniform radial grid O(a^2) convergence check (N_r = 32, 64, 128, 256 on r in [2, 40])
    perih_strong_ex = compute_perihelion(f_ex, h_ex, 8.0, 24.0)
    perih_strong_clk = compute_perihelion(f_ex, h_clk, 8.0, 24.0)
    unif_rows = []
    for N_r in [32, 64, 128, 256]:
        r_u = np.linspace(r0, 40.0, N_r + 1)
        met_u = solve_regge_schwarzschild(r_u, M_bare)
        i_idx = np.where((r_u[1:-1] >= 2.5) & (r_u[1:-1] <= 39.5))[0] + 1
        g_ppn = float(np.mean(-((np.log(1.0 / met_u["inv_grr"][i_idx]) - np.log(1.0 / met_u["inv_grr"][i_idx - 1]))
                                / (0.5 * (np.log(met_u["f_nodes"][i_idx + 1]) - np.log(met_u["f_nodes"][i_idx - 1]))))))
        per_s = compute_perihelion(met_u["sp_f"], met_u["sp_h"], 8.0, 24.0)
        unif_rows.append({
            "N_r": N_r, "a_dr": float(r_u[1] - r_u[0]),
            "M_ADM_rel_err": abs(0.5 * met_u["rs_adm"] - M_ADM_ex) / M_ADM_ex,
            "gamma_PPN": g_ppn, "gamma_PPN_err": abs(g_ppn - 1.0),
            "perih_strong_rad": per_s, "perih_strong_rel_err": abs(per_s - perih_strong_ex) / perih_strong_ex,
        })
    gamma_ppn = unif_rows[-1]["gamma_PPN"]
    assert abs(gamma_ppn - 1.0) < 2e-4

    # 4C. Kuhn T^4 cubic 3-graviton vertex convergence across 3 TT polarization triples
    k1, k2, k3 = np.array([1.0, 0, 0, 0]), np.array([0, 1.0, 0, 0]), np.array([-1.0, -1.0, 0, 0])
    u3 = np.array([1.0, -1.0, 0, 0]) / math.sqrt(2.0)
    e2v, e3v = np.array([0, 0, 1.0, 0]), np.array([0, 0, 0, 1.0])
    e1_I, e2_I = np.diag([0.0, 2.0, -1.0, -1.0]), np.diag([2.0, 0.0, -1.0, -1.0])
    e3_I = 2.0 * np.outer(u3, u3) - np.outer(e2v, e2v) - np.outer(e3v, e3v)
    e1_II = np.zeros((4, 4)); e1_II[1, 2] = e1_II[2, 1] = 1.0
    e2_II = np.zeros((4, 4)); e2_II[0, 2] = e2_II[2, 0] = 1.0
    k1_3, k2_3, k3_3 = np.array([1.0, 0, 0, 0]), np.array([0, 1.0, -1.0, 0]), np.array([-1.0, -1.0, 1.0, 0])
    u2_b = np.array([0, 1.0, 1.0, 0]) / math.sqrt(2.0)
    u3_b = np.array([1.0, 1.0, 2.0, 0]) / math.sqrt(6.0)
    e2_III = np.diag([2.0, 0, 0, 0]) - np.outer(u2_b, u2_b) - np.outer(e3v, e3v)
    e3_III = 2.0 * np.outer(e3v, e3v) - np.outer(u3, u3) - np.outer(u3_b, u3_b)

    triples = [
        ("Triple_I_DiagTT", [k1, k2, k3], [e1_I, e2_I, e3_I], 2, [4, 6, 8, 12, 16, 24]),
        ("Triple_II_ShearTT", [k1, k2, k3], [e1_II, e2_II, e3_I], 2, [4, 6, 8, 12, 16, 24]),
        ("Triple_III_Full3D", [k1_3, k2_3, k3_3], [e1_I, e2_III, e3_III], 3, [4, 6, 8, 10]),
    ]
    cubic_res = {}
    for name, ks, es, adim, ns_list in triples:
        v3_eh = extract_V3_rich(lambda a: eval_continuum_EH_T4(ks, es, a, n_grid=16, active_dims=adim))
        rows_t = []
        for N_s in ns_list:
            v3_r = extract_V3_rich(lambda a: eval_kuhn_regge_T4(ks, es, a, N_s, active_dims=adim))
            rows_t.append({"N": N_s, "a": 2.0 * PI / N_s, "V3_regge": v3_r, "rel_err": abs(v3_r - v3_eh) / abs(v3_eh)})
        a_arr = np.array([r["a"] for r in rows_t[-2:]])
        e_arr = np.array([r["rel_err"] for r in rows_t[-2:]])
        sl_v3 = float(np.polyfit(np.log(a_arr), np.log(e_arr), 1)[0])
        # Richardson O(a^2) extrapolation from finest two lattices
        r_hi, r_lo = rows_t[-1], rows_t[-2]
        fac = (r_lo["a"] / r_hi["a"]) ** 2
        v3_rich = (fac * r_hi["V3_regge"] - r_lo["V3_regge"]) / (fac - 1.0)
        rich_err = abs(v3_rich - v3_eh) / abs(v3_eh)
        cubic_res[name] = {
            "V3_EH": v3_eh,
            "V3_richardson": v3_rich,
            "V3_finest": rows_t[-1]["V3_regge"],
            "N_side_finest": rows_t[-1]["N"],
            "k3_a_finest": float(np.linalg.norm(ks[2]) * rows_t[-1]["a"]),
            "slope_V3": sl_v3,
            "V3_richardson_err": rich_err,
            "rows": rows_t,
        }

    print(f"  4D Schlafli residuals: bench={schlafli_bench:.2e}, max_lor10={max(lor_errs):.2e}, max_euc10={max(euc_errs):.2e}, K4_ring={ring_schlafli_max:.2e}")
    print(f"  Schwarzschild N_ext=512: c1={asymp_rows[-1]['c1']:.5f} (slope {slope_c1:.3f}), c2={asymp_rows[-1]['c2']:.4f} (slope {slope_c2:.3f}), perih err={asymp_rows[-1]['perih_rel_err']:.2e}, gamma_PPN={gamma_ppn:.6f}")
    print(f"  Kuhn T^4 cubic 3-graviton Rich. errs: I={cubic_res['Triple_I_DiagTT']['V3_richardson_err']:.2e}, II={cubic_res['Triple_II_ShearTT']['V3_richardson_err']:.2e}, III={cubic_res['Triple_III_Full3D']['V3_richardson_err']:.2e}")

    return {
        "schlafli_4d": {
            "benchmark_lorentz_err": schlafli_bench,
            "random_10_lorentz_max_err": max(lor_errs),
            "random_10_euclidean_max_err": max(euc_errs),
            "curved_K4_ring_max_err": ring_schlafli_max,
        },
        "schwarzschild_regge": {
            "gamma_PPN_N256": gamma_ppn,
            "perih_strong_GR_rad": perih_strong_ex,
            "perih_strong_clock_rad": perih_strong_clk,
            "slope_c1": slope_c1, "slope_c2": slope_c2, "slope_perih": slope_pr,
            "target_c2_15pi_over_4": target_c2,
            "uniform_rows": unif_rows,
            "asymptotic_rows": asymp_rows,
        },
        "kuhn_T4_cubic_graviton": cubic_res,
    }


def main():
    t0 = time.time()
    print("=" * 92)
    print("SELF-CONTAINED VERIFICATION: SPIN-1/2 CAUSAL 4-SIMPLEX QUANTUM GRAVITY")
    print("=" * 92)
    p1 = part1_horizon_and_random_walk()
    p2 = part2_volume_ferromagnetic_alignment()
    p3 = part3_causal_projector_and_graviton()
    p4 = part4_continuum_regge_and_schlafli()
    elapsed = time.time() - t0
    out = {
        "script": "verify_jhalf_spinfoam.py",
        "elapsed_s": elapsed,
        "part1_horizon_and_random_walk": p1,
        "part2_volume_ferromagnetic_alignment": p2,
        "part3_causal_projector_and_graviton": p3,
        "part4_continuum_regge_and_schlafli": p4,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nALL CHECKS PASSED -> {OUT_JSON} ({elapsed:.2f}s)")


if __name__ == "__main__":
    main()
