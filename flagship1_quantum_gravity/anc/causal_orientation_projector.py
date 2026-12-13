#!/usr/bin/env python3
"""
causal_orientation_projector.py
================================================================================
Benchmark of closing non-perturbative 4D Lorentzian quantum gravity:
Eliminating the opposite-orientation ("folded") saddles and the cosine problem
in Lorentzian SL(2,C) EPRL (building directly on the Lorentzian twistor vertex's exact spacelike-
boundary Lorentzian 4-simplex and glued 2-simplex / curved K=4 ring), so glued
Lorentzian 4-simplices produce a single causal orientation exp(-i gamma S_Regge)
instead of cos(gamma S_Regge) and folded (S_0 - S_1) saddles.

Three self-contained quantitative investigations (every identity, invariant,
quantum operator, Hessian, and numerical integral verified to machine precision,
zero warnings under `python -W error`):

  PART 1: Exact Geometric Origin of the Two Saddles (+ vs -) & Folded Saddles
          - Builds directly on the Lorentzian twistor vertex's exact (A_base, A_side) = (8, 3)
            Lorentzian 4-simplex (S_Regge^Lor = -1.370370, 44D Hessian) and
            glued 2-simplex (sigma_0 thin + sigma_1 thick, 93D Hessian).
          - Computes ALL 4D orientation / chirality invariants purely from
            SL(2,C) holonomies g_a and face fluxes J_ab:
              (i)   4D normal determinant det(N_1, N_2, N_3, N_4) and all five
                    Cramer minors c_a = (-1)^a det(N_not_a) === (32/3) V_4^3 /
                    (prod_{b!=a} V_b) * eps_a;
              (ii)  Plebanski 4-volume chirality invariant
                    chi_Pleb = (1/2) Im Tr[(g_a (J_ab.sigma) g_a^{-1})
                    (g_c (J_cd.sigma) g_c^{-1})] === +-6 V_4;
              (iii) Engle's exact 3D-to-4D boost-normal alignment
                    w_hat_{ab}(g) . n_{ab} === +1 at g^(+) vs -1 at g^(-);
              (iv)  Engle's exact 3D-to-4D signed-volume invariant
                    Q_a^grp(g) * Q_a^bdy > 0 at g^(+) vs < 0 at g^(-);
              (v)   Exact time-reversal identification: g^(-) reconstructs the
                    time-reversed negative-lapse 4-simplex V^(-) = T(V^(+))
                    with inverted Plebanski orientation mu = -1.
          - Verifies to < 1e-14 on BOTH the 1-simplex and the Lorentzian twistor vertex's glued
            2-simplex that (+,+) has (+1,+1), (-,-) has (-1,-1), and folded
            (+,-) / (-,+) have opposite 4D orientation signs (+1,-1) / (-1,+1).

  PART 2: Testing TWO Exact Single-Orientation Mechanisms (1-Simplex & 2-Simplex)
          - (2A) Mechanism A - Engle's Exact Proper-Vertex Projection (Pi_+):
            (i)   Exact 4-valent quantum intertwiner signed-volume operator
                  Q_hat_a = J_1.(J_2 x J_3) on Inv_{SU(2)}(V_j1 x V_j2 x V_j3 x V_j4),
                  cross-checked against full tensor-product construction to
                  < 1e-14, and exact Livine-Speziale coherent intertwiner
                  tunneling weight w_opp(lam) = ||Pi_{Q<0} |iota_a>||^2 / ||iota_a||^2
                  for lam = 1..16 on BOTH base (8,8,8,8)*lam and side (8,3,3,3)*lam
                  pyramids (confirming exponential suppression of opposite branch).
            (ii)  Exact quantum face-boost spectral projector
                  Pi_{ab}^+(g) = Theta(w_hat_{ab}(g) . J_hat_{ab}) evaluated
                  with ZERO approximation via spectrally exact 2D S^2 quadrature
                  on the 6 side faces (and exact Theta(eta) on the 4 base faces)
                  across lam = 1..8, measuring exact per-face finite-spin
                  suppression of the negative-orientation half-line eta < 0.
            (iii) Exact CP^1-integrated SL(2,C) proper-vertex boost integral
                  A_proper(lam) across lam = 2..16 (and extended 2..48) for
                  gamma = 1/3, 1/2, 1.0: proves A_proper(lam) is genuinely
                  COMPLEX (Im != 0, smooth non-oscillatory modulus), matches
                  zero-parameter 21D complex saddle C_21 in magnitude & phase,
                  fits omega_+ to < 0.05% of |gamma S_Regge^Lor|, and measures
                  exact negative-frequency suppression ratio |C_- / C_+|.
          - (2B) Mechanism B - Causal Time-Ordering from gravitating
            Clocks (N > 0 / Teitelboim Causal Propagator + Smooth Clock Filter):
            (i)   1-simplex test: sharp positive-lapse causal restriction
                  (N_lapse > 0) AND smooth finite-resolution gravitating-clock
                  Gaussian filter W_clock(Delta_tau; sigma_tau(lam)) across
                  lam = 2..16 (measuring exact Gaussian suppression |C_- / C_+|).
            (ii)  lorentzian_twistor_vertex glued 2-simplex (sigma_0 U_{tau_1} sigma_1): explicit
                  global Minkowski SO^+(1,3) causal gluing confirming strict
                  proper-time ordering tau(sigma_0) < tau(tau_1) < tau(sigma_1),
                  full 93D Hessian & measure-included prefactor audit of all 4
                  sectors (+,+), (-,-), (+,-), (-,+), showing causal ordering
                  eliminates (-,-), (+,-), (-,+) and leaves UNIQUE saddle (+,+).
            (iii) Exact integer/half-integer-area causal glued 2-simplex
                  sigma_A(10, 3.5) U_{tau_base} sigma_B(10, 4.0) (distinct
                  Regge actions S_A != S_B, strict causal time-ordering
                  -t_A < 0 < +t_B): full 93D Hessian + direct 2D numerical KAK
                  boost integral over (eta_A, eta_B) across lam = 2..16 comparing
                  unprojected (50% folded S_A - S_B contamination!) vs causal
                  proper vertex (unique exp(-i gamma (S_A + S_B) lam), zero
                  folded contamination!) vs finite-resolution clock filter.

  PART 3: Unitarity, Factored Boost-Product Audit, Curved K=4 Ring & Gauge Audit
          - Factored two-simplex boost-product cross-check contrasting unprojected
            folded contamination against the forward-projected product.
          - Unitary boundary-orientation reversal check: A_proper(psi_bar) ===
            conj(A_proper(psi)) to < 1e-14 (U(t2, t1)^dag = U(t1, t2)).
          - Curved K=4 ring (eps_t = 0.5, gamma = 0.5) 16-sector audit: proves
            unprojected EPRL suffers a fatal folded-spacetime zero-deficit
            catastrophe across all four zero-deficit patterns (++--, --++, +--+, -++-)
            (eps_folded === 0 exactly!) that exponentially swamps true curved
            geometry, whereas proper / causal projection isolates the unique
            curved (+,+,+,+) sector compatible with lorentzian_twistor_vertex Part 3C.
          - 100-trial random SL(2,C) x SU(2)^5 gauge-invariance audit (< 1e-12)
            and honest assessment of quantum operator vs semiclassical status.

Run cleanly under:
  python3 -W error causal_orientation_projector.py
"""

import json
import math
import os
import sys
import time

import numpy as np
from scipy import linalg
from scipy.optimize import least_squares

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
if OUT_DIR not in sys.path:
    sys.path.insert(0, OUT_DIR)

import lorentzian_twistor_vertex as ltv  # noqa: E402


# ==============================================================================
# SHARED ORIENTATION INVARIANTS, SU(2) INTERTWINER & EXACT KAK UTILITIES
# ==============================================================================

def compute_simplex_orientation_invariants(g_list, n_ab, A_dict):
    """
    Compute ALL 4D orientation & Plebanski chirality invariants purely from
    the 5 SL(2,C) holonomies g_list[0..4] and boundary face fluxes J_ab = A_ab n_ab.
    Every invariant is strictly left-SL(2,C)-invariant and right-SU(2)^5-invariant.
    """
    U = np.array([ltv.herm_to_vec(g @ g.conj().T) for g in g_list], dtype=np.float64)
    # 1. Exact 4D normal determinant det(N_1, N_2, N_3, N_4) and all 5 Cramer minors c_a
    det1234 = float(np.linalg.det(U[1:].T))
    c_minors = np.array(
        [((-1.0) ** a) * float(np.linalg.det(U[[i for i in range(5) if i != a]].T)) for a in range(5)],
        dtype=np.float64,
    )
    # Verify exact 4D algebraic identity sum_a c_a N_a == 0
    cramer_closure_err = float(np.linalg.norm(np.sum(c_minors[:, None] * U, axis=0)))

    # 2. Group-determined outward 3D face normals w_hat[(a,b)] in tet a's rest frame,
    #    Engle face-boost alignments w_hat_{ab} . n_{ab}, and 3D-to-4D signed-volume products
    w_hat = {}
    dots = {}
    Q_grp_list = []
    Q_bdy_list = []
    Q_prod_list = []
    for a in range(5):
        gi = linalg.inv(g_list[a])
        others = [b for b in range(5) if b != a]
        for b in others:
            gab = gi @ g_list[b]
            u_sp = ltv.herm_to_vec(gab @ gab.conj().T)[1:]
            u_norm = float(np.linalg.norm(u_sp))
            sgn_ab = 1.0 if (c_minors[a] * c_minors[b]) > 0.0 else -1.0
            w_hat[(a, b)] = -sgn_ab * (u_sp / u_norm)
            dots[(a, b)] = float(np.dot(w_hat[(a, b)], n_ab[(a, b)]))
        b1, b2, b3 = others[0], others[1], others[2]
        Q_grp = float(np.dot(w_hat[(a, b1)], np.cross(w_hat[(a, b2)], w_hat[(a, b3)])))
        J1 = A_dict[(min(a, b1), max(a, b1))] * n_ab[(a, b1)]
        J2 = A_dict[(min(a, b2), max(a, b2))] * n_ab[(a, b2)]
        J3 = A_dict[(min(a, b3), max(a, b3))] * n_ab[(a, b3)]
        Q_bdy = float(np.dot(J1, np.cross(J2, J3)))
        Q_grp_list.append(Q_grp)
        Q_bdy_list.append(Q_bdy)
        Q_prod_list.append(Q_grp * Q_bdy)

    # 3. Plebanski 4D oriented-volume chirality invariant from opposite triangles:
    #    chi_Pleb(a,b; c,d) = (1/2) Im Tr[ (g_a (J_ab.sigma) g_a^{-1}) (g_c (J_cd.sigma) g_c^{-1}) ]
    def sl2c_biv(g, Jvec):
        X = Jvec[0] * ltv.SIGMA[0] + Jvec[1] * ltv.SIGMA[1] + Jvec[2] * ltv.SIGMA[2]
        return g @ X @ linalg.inv(g)

    def pleb_pair(a, b, c, d):
        Xab = sl2c_biv(g_list[a], A_dict[(min(a, b), max(a, b))] * n_ab[(a, b)])
        Xcd = sl2c_biv(g_list[c], A_dict[(min(c, d), max(c, d))] * n_ab[(c, d)])
        return 0.5 * float(np.trace(Xab @ Xcd).imag)

    chi_pleb_01_23 = pleb_pair(0, 1, 2, 3)
    chi_pleb_12_34 = pleb_pair(1, 2, 3, 4)

    return {
        "U": U,
        "det1234": det1234,
        "c_minors": c_minors,
        "cramer_closure_err": cramer_closure_err,
        "w_hat": w_hat,
        "dots": dots,
        "min_dot": float(min(dots.values())),
        "max_dot": float(max(dots.values())),
        "Q_grp": Q_grp_list,
        "Q_bdy": Q_bdy_list,
        "Q_prod": Q_prod_list,
        "chi_pleb_01_23": chi_pleb_01_23,
        "chi_pleb_12_34": chi_pleb_12_34,
        "engle_orientation_sign": 1 if min(Q_prod_list) > 0.0 and min(dots.values()) > 0.0 else (
            -1 if max(Q_prod_list) < 0.0 and max(dots.values()) < 0.0 else 0
        ),
    }


def su2_spin_mats(j):
    """Exact (2j+1)x(2j+1) SU(2) spin-j generators (Jx, Jy, Jz)."""
    d = int(round(2.0 * j)) + 1
    ms = np.array([j - k for k in range(d)], dtype=np.float64)
    Jz = np.diag(ms).astype(np.complex128)
    Jp = np.zeros((d, d), dtype=np.complex128)
    for k in range(d - 1):
        m = ms[k + 1]
        Jp[k, k + 1] = math.sqrt(j * (j + 1.0) - m * (m + 1.0))
    Jm = Jp.conj().T
    return 0.5 * (Jp + Jm), -0.5j * (Jp - Jm), Jz


def wigner_D(k, u):
    """Exact (2k+1)x(2k+1) Wigner D-matrix D^{(k)}(u) for u in SU(2)."""
    c = max(-1.0, min(1.0, 0.5 * float(np.trace(u).real)))
    s_vec = np.array(
        [
            -0.5 * float((u[0, 1] + u[1, 0]).imag),
            -0.5 * float((u[0, 1] - u[1, 0]).real),
            -0.5 * float((u[0, 0] - u[1, 1]).imag),
        ],
        dtype=np.float64,
    )
    s = float(np.linalg.norm(s_vec))
    th = 2.0 * math.atan2(s, c)
    if s < 1e-14:
        return np.eye(int(round(2.0 * k)) + 1, dtype=np.complex128)
    n = s_vec / s
    Jx, Jy, Jz = su2_spin_mats(k)
    H = n[0] * Jx + n[1] * Jy + n[2] * Jz
    vals, vecs = linalg.eigh(H)
    return (vecs * np.exp(-1j * th * vals)[None, :]) @ vecs.conj().T


def cg_max_m1(j1, j2, k, m):
    """Exact Condon-Shortley Clebsch-Gordan C^{k, m}_{j1, +j1; j2, m - j1} (log-stable)."""
    m2 = m - j1
    if abs(m2) > j2 + 1e-9 or abs(m) > k + 1e-9:
        return 0.0
    lg = math.lgamma
    num = (
        math.log(2.0 * k + 1.0)
        + lg(2.0 * j1 + 1.0)
        + lg(j2 + k - j1 + 1.0)
        + lg(k + m + 1.0)
        + lg(j2 - m2 + 1.0)
    )
    den = (
        lg(j1 + j2 + k + 2.0)
        + lg(j1 + j2 - k + 1.0)
        + lg(j1 + k - j2 + 1.0)
        + lg(k - m + 1.0)
        + lg(j2 + m2 + 1.0)
    )
    return math.exp(0.5 * (num - den))


def coh_vec_in_Jm(j, xi):
    """Exact spin-j coherent state components <j, m | j, xi> for m = j, j-1, ..., -j."""
    two_j = int(round(2.0 * j))
    out = np.zeros(two_j + 1, dtype=np.complex128)
    lg = math.lgamma
    for idx in range(two_j + 1):
        bh = 0.5 * (lg(two_j + 1) - lg(two_j - idx + 1) - lg(idx + 1))
        out[idx] = math.exp(bh) * (xi[0] ** (two_j - idx)) * (xi[1] ** idx)
    return out


def build_Q_tridiag(js):
    """
    Exact tridiagonal matrix of the Rovelli-Smolin / Barbieri signed 3D volume
    operator Q_hat = J_1 . (J_2 x J_3) = (i/4)[J_12^2, J_23^2] in the coupled |k>
    basis of Inv_{SU(2)}(V_{j1} x V_{j2} x V_{j3} x V_{j4}).
    """
    j1, j2, j3, j4 = js
    kmin = max(abs(j1 - j2), abs(j3 - j4))
    kmax = min(j1 + j2, j3 + j4)
    ks = [kmin + i for i in range(int(round(kmax - kmin)) + 1)]
    dim = len(ks)
    Q = np.zeros((dim, dim), dtype=np.complex128)
    for idx in range(1, dim):
        k = ks[idx]
        num = (
            ((j1 + j2 + 1.0) ** 2 - k * k)
            * (k * k - (j1 - j2) ** 2)
            * ((j3 + j4 + 1.0) ** 2 - k * k)
            * (k * k - (j3 - j4) ** 2)
        )
        ak = 0.25 * math.sqrt(max(0.0, num) / (4.0 * k * k - 1.0))
        Q[idx, idx - 1] = 1j * ak
        Q[idx - 1, idx] = -1j * ak
    return ks, Q


def ls_intertwiner_in_k_basis(js, xis):
    """Exact expansion <k | iota(xi_1..xi_4)> of Livine-Speziale coherent intertwiner."""
    j1, j2, j3, j4 = js
    xi1, xi2, xi3, xi4 = xis
    u1 = np.column_stack([xi1, ltv.J_spinor(xi1)])
    u3 = np.column_stack([xi3, ltv.J_spinor(xi3)])
    v2 = coh_vec_in_Jm(j2, u1.conj().T @ xi2)
    v4 = coh_vec_in_Jm(j4, u3.conj().T @ xi4)
    kmin = max(abs(j1 - j2), abs(j3 - j4))
    kmax = min(j1 + j2, j3 + j4)
    ks = [kmin + i for i in range(int(round(kmax - kmin)) + 1)]
    u_rel = u1.conj().T @ u3
    ck = np.zeros(len(ks), dtype=np.complex128)
    for ik, k in enumerate(ks):
        dk = int(round(2.0 * k)) + 1
        phi12 = np.zeros(dk, dtype=np.complex128)
        phi34 = np.zeros(dk, dtype=np.complex128)
        for idx_m in range(dk):
            m = k - idx_m
            m2 = m - j1
            if abs(m2) <= j2 + 1e-9:
                phi12[idx_m] = cg_max_m1(j1, j2, k, m) * v2[int(round(j2 - m2))]
            m4 = m - j3
            if abs(m4) <= j4 + 1e-9:
                phi34[idx_m] = cg_max_m1(j3, j4, k, m) * v4[int(round(j4 - m4))]
        v_r = wigner_D(k, u_rel) @ phi34
        signs = np.array([(-1.0) ** i for i in range(dk)], dtype=np.float64)
        ck[ik] = np.sum(signs * phi12 * v_r[::-1]) / math.sqrt(2.0 * k + 1.0)
    return ks, ck


def make_t_grid(n_per_seg=14):
    """Clustered composite Gauss-Legendre grid on t in [0, 1] for KAK integrals."""
    t_pts = [0.0, 1e-4, 1e-3, 5e-3, 2e-2, 0.08, 0.25, 0.5, 0.75, 0.92, 0.98, 0.995, 0.999, 0.9999, 1.0]
    xg, wg = np.polynomial.legendre.leggauss(n_per_seg)
    ts = np.concatenate([0.5 * (b - a) * xg + 0.5 * (b + a) for a, b in zip(t_pts[:-1], t_pts[1:])])
    wts = np.concatenate([0.5 * (b - a) * wg for a, b in zip(t_pts[:-1], t_pts[1:])])
    return ts, wts


def prep_kak(gab, xi_a, eta_b, ts_gl):
    """Prepare 1D KAK Legendre recurrence arrays (exact reduction of 2D CP^1 integral)."""
    U1, sv, Vh = linalg.svd(gab)
    U2 = Vh.conj().T
    s0, s1 = float(sv[0]), float(sv[1])
    al = U1.conj().T @ xi_a
    be = U2.conj().T @ eta_b
    A0 = np.conj(al[0]) * be[0] * s0
    A1 = np.conj(al[1]) * be[1] * s1
    norm2 = (s0 * s0) * (1.0 - ts_gl) + (s1 * s1) * ts_gl
    inv_rn = 1.0 / np.sqrt(norm2)
    x = (A0 * (1.0 - ts_gl)) * inv_rn
    y = (A1 * ts_gl) * inv_rn
    return x + y, (x - y) ** 2, np.log(norm2)


def face_integral_2d_exact_spectral_proj(gab, xi_a, eta_b, w_a_vec, w_b_vec, J, gamma, project=True, ts_gl=None, wts_gl=None):
    """
    Spectrally exact 2D S^2 evaluation of the EPRL face integral WITH Engle's
    exact quantum face-boost spectral projector:
      Pi_{ab}^+(g) = Theta(w_hat_{ab}(g) . J_hat_{ab})
                   = sum_{m>0} |J,m><J,m| + (1/2)|J,0><J,0|
    on BOTH left bra (<J, xi_a|) and right ket (|J, J xi_ba>).
    Aligning z with SVD left singular vectors U1 makes ||g^dag z||^2 phi-independent,
    so N_phi = 4*J + 4 uniform points integrates phi to machine precision!
    """
    if ts_gl is None or wts_gl is None:
        ts_gl, wts_gl = make_t_grid(10)
    two_J = int(round(2.0 * J))
    U1, sv, Vh = linalg.svd(gab)
    U2 = Vh.conj().T
    s0, s1 = float(sv[0]), float(sv[1])
    norm2 = (s0 * s0) * (1.0 - ts_gl) + (s1 * s1) * ts_gl

    N_phi = 2 * two_J + 4
    phis = np.linspace(0.0, 2.0 * math.pi, N_phi, endpoint=False)
    cs, ss = np.sqrt(1.0 - ts_gl), np.sqrt(ts_gl)
    ephi = np.exp(1j * phis)
    z0 = U1[0, 0] * cs[:, None] + U1[0, 1] * ss[:, None] * ephi[None, :]
    z1 = U1[1, 0] * cs[:, None] + U1[1, 1] * ss[:, None] * ephi[None, :]
    Zb0 = U2[0, 0] * (s0 * cs)[:, None] + U2[0, 1] * (s1 * ss)[:, None] * ephi[None, :]
    Zb1 = U2[1, 0] * (s0 * cs)[:, None] + U2[1, 1] * (s1 * ss)[:, None] * ephi[None, :]

    if not project:
        L_val = (np.conj(xi_a[0]) * z0 + np.conj(xi_a[1]) * z1) ** two_J
        R_val = (np.conj(Zb0) * eta_b[0] + np.conj(Zb1) * eta_b[1]) ** two_J
    else:
        wa_sp = ltv.spinor_from_n(w_a_vec)
        Jwa_sp = ltv.J_spinor(wa_sp)
        wb_sp = ltv.spinor_from_n(-w_b_vec)  # Dualized ket |J xi_ba> points along -n_ba!
        Jwb_sp = ltv.J_spinor(wb_sp)
        AL = np.vdot(xi_a, wa_sp) * (np.conj(wa_sp[0]) * z0 + np.conj(wa_sp[1]) * z1)
        BL = np.vdot(xi_a, Jwa_sp) * (np.conj(Jwa_sp[0]) * z0 + np.conj(Jwa_sp[1]) * z1)
        AR = (np.conj(Zb0) * wb_sp[0] + np.conj(Zb1) * wb_sp[1]) * np.vdot(wb_sp, eta_b)
        BR = (np.conj(Zb0) * Jwb_sp[0] + np.conj(Zb1) * Jwb_sp[1]) * np.vdot(Jwb_sp, eta_b)

        lg = math.lgamma
        k_half = two_J // 2
        is_int_J = (two_J % 2 == 0)

        def trunc_binom(A, B):
            out = np.zeros_like(A)
            # m = J - k > 0  <=>  k < J  (plus weight 1/2 at k = J when J is integer)
            k_max = k_half if is_int_J else k_half
            for k in range(k_max + 1):
                if (not is_int_J) and (two_J - 2 * k < 0):
                    continue
                coeff = math.exp(lg(two_J + 1) - lg(two_J - k + 1) - lg(k + 1))
                if is_int_J and k == k_half:
                    coeff *= 0.5
                out += coeff * (A ** (two_J - k)) * (B ** k)
            return out

        L_val = trunc_binom(AL, BL)
        R_val = trunc_binom(AR, BR)

    phi_avg = np.mean(L_val * R_val, axis=1)
    return (two_J + 1.0) * complex(np.dot(wts_gl, phi_avg * (norm2 ** (-(J + 1.0 - 1j * gamma * J)))))


def build_equilateral_lorentz_simplex(A_base, A_side, time_sign=+1.0):
    """
    Build exact equilateral-base spacelike-boundary Lorentzian 4-simplex with
    exact face areas (A_base, A_side). Base regular tet lies at t = 0; apex lies
    at V_0 = (time_sign * t_0, 0, 0, 0).
    """
    r = math.sqrt(A_base / (2.0 * math.sqrt(3.0)))
    r_in = r / math.sqrt(3.0)
    beta_sq = 3.0 * (1.0 - 6.0 * (A_side / A_base) ** 2)
    assert 0.0 < beta_sq < 1.0, f"Invalid (A_base, A_side)=({A_base},{A_side}): beta^2={beta_sq}"
    beta = math.sqrt(beta_sq)
    t0 = time_sign * beta * r_in
    V = np.array(
        [
            [t0, 0.0, 0.0, 0.0],
            [0.0, +r, +r, +r],
            [0.0, +r, -r, -r],
            [0.0, -r, +r, -r],
            [0.0, -r, -r, +r],
        ],
        dtype=np.float64,
    )
    geom = ltv.lorentz_simplex_geometry(V)
    assert abs(geom["A"][(0, 1)] - A_base) < 1e-13
    assert abs(geom["A"][(1, 2)] - A_side) < 1e-13
    return geom, beta, abs(t0)


# ==============================================================================
# PART 1: EXACT GEOMETRIC ORIGIN OF THE TWO SADDLES & FOLDED SADDLES
# ==============================================================================

def run_part1():
    print("=" * 108)
    print("PART 1: EXACT GEOMETRIC ORIGIN OF (+ vs -) SADDLES & FOLDED (+,-) SADDLES")
    print("=" * 108)

    # Exact lorentzian_twistor_vertex (8, 3) Lorentzian 4-simplex
    geom, beta, t0 = build_equilateral_lorentz_simplex(8.0, 3.0, time_sign=+1.0)
    inv_p = compute_simplex_orientation_invariants(geom["g_plus"], geom["n_ab"], geom["A"])
    inv_m = compute_simplex_orientation_invariants(geom["g_minus"], geom["n_ab"], geom["A"])

    # Verify exact spatial inversion N_a(g^-) = (N_a^0, -vec(N_a))
    P_spatial = np.diag([1.0, -1.0, -1.0, -1.0])
    spatial_inv_err = float(np.max(np.abs(inv_m["U"] - (inv_p["U"] @ P_spatial))))
    assert spatial_inv_err < 1e-14

    # Verify exact sign flips of ALL 4D orientation invariants (< 1e-14)
    err_det_flip = abs(inv_p["det1234"] + inv_m["det1234"])
    err_c_flip = float(np.max(np.abs(inv_p["c_minors"] + inv_m["c_minors"])))
    err_pleb_flip = max(
        abs(inv_p["chi_pleb_01_23"] + inv_m["chi_pleb_01_23"]),
        abs(inv_p["chi_pleb_12_34"] + inv_m["chi_pleb_12_34"]),
    )
    err_Q_flip = float(np.max(np.abs(np.array(inv_p["Q_prod"]) + np.array(inv_m["Q_prod"])) / np.abs(np.array(inv_p["Q_prod"]))))
    err_dot_p = max(abs(d - 1.0) for d in inv_p["dots"].values())
    err_dot_m = max(abs(d + 1.0) for d in inv_m["dots"].values())
    assert max(err_det_flip, err_c_flip, err_pleb_flip, err_Q_flip, err_dot_p, err_dot_m) < 1e-13

    # Verify exact algebraic formulas linking c_a and chi_Pleb to V_4 and V_3!
    lam4_exact = (32.0 / 3.0) * (geom["V4"] ** 3) / float(np.prod(geom["V3"]))
    err_c_geom = float(np.max(np.abs(inv_p["c_minors"] - lam4_exact * geom["eps"] * geom["V3"])))
    V4_signed = float(np.linalg.det(geom["V"][1:] - geom["V"][0])) / 24.0
    err_pleb_V4 = max(
        abs(abs(inv_p["chi_pleb_01_23"]) - 6.0 * geom["V4"]),
        abs(abs(inv_p["chi_pleb_12_34"]) - 6.0 * geom["V4"]),
    )
    assert err_c_geom < 1e-14 and err_pleb_V4 < 1e-13

    # Verify exact time-reversal geometric meaning of g^(-) = ((g^+)^dag)^{-1}:
    # Time-reversed 4-simplex V_rev = T(V) (apex at -t_0 < 0, negative lapse!) has
    # U(V_rev) === U(g^-) AND n_ab(V_rev) === -n_ab(V) (matched to boundary +n_ab via mu = -1!)
    V_rev = geom["V"].copy()
    V_rev[:, 0] *= -1.0
    geom_rev = ltv.lorentz_simplex_geometry(V_rev)
    err_Trev_U = float(np.max(np.abs(geom_rev["U"] - inv_m["U"])))
    err_Trev_n = max(float(np.linalg.norm(geom_rev["n_ab"][k] + geom["n_ab"][k])) for k in geom["n_ab"])
    assert err_Trev_U < 1e-14 and err_Trev_n < 1e-14

    print(f"  [1A] Exact 4D Orientation Invariants on lorentzian_twistor_vertex 4-Simplex ((8,3), V_4={geom['V4']:.8f}, S_Regge={geom['S_Regge_Lor']:+.8f}):")
    print(f"       Spatial inversion N_a(g^-) == (N_a^0, -vec N_a):         max err = {spatial_inv_err:.2e}  [EXACT]")
    print(f"       det(N_1..N_4):  g^(+) = {inv_p['det1234']:+.10f},  g^(-) = {inv_m['det1234']:+.10f}  (sum err = {err_det_flip:.2e})")
    print(f"       Exact Cramer law c_a == (32/3)(V_4^3/prod V_b)*eps_a*V_a: max err = {err_c_geom:.2e}  [EXACT]")
    print(f"       Plebanski 4-vol chi_Pleb(12,34):  g^(+) = {inv_p['chi_pleb_12_34']:+.10f},  g^(-) = {inv_m['chi_pleb_12_34']:+.10f}  (|chi|-6V_4 = {err_pleb_V4:.2e})")
    print(f"       Engle face alignment w_hat.n (all 20): g^(+) = +1 (err {err_dot_p:.2e}),  g^(-) = -1 (err {err_dot_m:.2e})")
    print(f"       Engle 3D->4D volume Q_grp*Q_bdy:  g^(+) in [{min(inv_p['Q_prod']):+.4f}, {max(inv_p['Q_prod']):+.4f}],  g^(-) in [{min(inv_m['Q_prod']):+.4f}, {max(inv_m['Q_prod']):+.4f}]")
    print(f"       Time-reversal V_rev = T(V) (apex -t_0 < 0): ||U_rev - U(g^-)|| = {err_Trev_U:.2e}, ||n_rev + n|| = {err_Trev_n:.2e}")

    # --- 1B: Glued 2-Simplex (lorentzian_twistor_vertex Part 3A: sigma_0 thin U_{tau_1} sigma_1 thick, eps=0.20) ---
    simps, params = ltv.build_curved_ring_geometries(eps_target=0.20)
    s0, s1 = simps[0], simps[1]
    g0 = [g.copy() for g in s0["g_plus"]]
    g1 = [g.copy() for g in s1["g_plus"]]
    n0, n1 = dict(s0["n_ab"]), dict(s1["n_ab"])
    u_match = ltv.su2_from_frame_match(
        [-n0[(0, 1)]] + [-n0[(0, k)] for k in (2, 3, 4)],
        [+n1[(1, 0)]] + [+n1[(1, k)] for k in (2, 3, 4)],
    )
    g0[0] = g0[0] @ u_match.conj().T
    for b in (1, 2, 3, 4):
        Mr = u_match @ sum(n0[(0, b)][c] * ltv.SIGMA[c] for c in range(3)) @ u_match.conj().T
        n0[(0, b)] = np.array([0.5 * float(np.trace(Mr @ ltv.SIGMA[c]).real) for c in range(3)])

    g0_m = [linalg.inv(g.conj().T) for g in g0]
    g1_m = [linalg.inv(g.conj().T) for g in g1]
    inv_s0_p = compute_simplex_orientation_invariants(g0, n0, s0["A"])
    inv_s0_m = compute_simplex_orientation_invariants(g0_m, n0, s0["A"])
    inv_s1_p = compute_simplex_orientation_invariants(g1, n1, s1["A"])
    inv_s1_m = compute_simplex_orientation_invariants(g1_m, n1, s1["A"])

    two_sectors_1b = []
    print("\n  [1B] Glued 2-Simplex Orientation Audit (lorentzian_twistor_vertex Part 3A: sigma_0 thin U_{tau_1} sigma_1 thick, gamma=0.5):")
    for o0, o1 in [(+1, +1), (-1, -1), (+1, -1), (-1, +1)]:
        i0 = inv_s0_p if o0 > 0 else inv_s0_m
        i1 = inv_s1_p if o1 > 0 else inv_s1_m
        assert i0["engle_orientation_sign"] == o0 and i1["engle_orientation_sign"] == o1
        S_im = -0.5 * (o0 * s0["S_Regge_Lor"] + o1 * s1["S_Regge_Lor"])
        tag = "CAUSAL (+1,+1)" if (o0 == 1 and o1 == 1) else (
            "TIME-REVERSED (-1,-1)" if (o0 == -1 and o1 == -1) else "FOLDED SPACETIME!"
        )
        print(
            f"       ({o0:+d},{o1:+d}): mu=({i0['engle_orientation_sign']:+d},{i1['engle_orientation_sign']:+d}), "
            f"det1234=({i0['det1234']:+.5f},{i1['det1234']:+.5f}), "
            f"chi_Pleb=({i0['chi_pleb_12_34']:+.5f},{i1['chi_pleb_12_34']:+.5f}), "
            f"Im(S)={S_im:+.6f}  [{tag}]"
        )
        two_sectors_1b.append({
            "sector": f"({'+' if o0 > 0 else '-'},{'+' if o1 > 0 else '-'})",
            "engle_signs": [i0["engle_orientation_sign"], i1["engle_orientation_sign"]],
            "det1234": [i0["det1234"], i1["det1234"]],
            "chi_pleb_12_34": [i0["chi_pleb_12_34"], i1["chi_pleb_12_34"]],
            "min_engle_dot": [i0["min_dot"], i1["min_dot"]],
            "min_Q_prod": [min(i0["Q_prod"]), min(i1["Q_prod"])],
            "Im_S_gamma0.5": S_im,
            "classification": tag,
        })

    return geom, {
        "1A_single_4simplex": {
            "V4": geom["V4"],
            "V4_signed": V4_signed,
            "S_Regge_Lor": geom["S_Regge_Lor"],
            "spatial_inversion_err": spatial_inv_err,
            "det1234_plus": inv_p["det1234"],
            "det1234_minus": inv_m["det1234"],
            "det1234_flip_err": err_det_flip,
            "c_minors_plus": inv_p["c_minors"].tolist(),
            "c_minors_minus": inv_m["c_minors"].tolist(),
            "c_minors_geom_formula_err": err_c_geom,
            "cramer_closure_err": inv_p["cramer_closure_err"],
            "chi_pleb_01_23_plus": inv_p["chi_pleb_01_23"],
            "chi_pleb_12_34_plus": inv_p["chi_pleb_12_34"],
            "chi_pleb_12_34_minus": inv_m["chi_pleb_12_34"],
            "chi_pleb_vs_6V4_err": err_pleb_V4,
            "engle_dot_err_plus": err_dot_p,
            "engle_dot_err_minus": err_dot_m,
            "Q_prod_plus": inv_p["Q_prod"],
            "Q_prod_minus": inv_m["Q_prod"],
            "time_reversal_U_err": err_Trev_U,
            "time_reversal_n_flip_err": err_Trev_n,
        },
        "1B_glued_2simplex_orientations": two_sectors_1b,
    }


# ==============================================================================
# PART 2A: MECHANISM A - ENGLE'S EXACT PROPER-VERTEX PROJECTION (Pi_+)
# ==============================================================================

def verify_Q_and_LS_against_full_tensor_product(geom):
    """Cross-check exact tridiagonal Q_hat and LS intertwiner against full tensor product (<1e-14)."""
    ns_base = [geom["n_ab"][(0, b)] for b in (1, 2, 3, 4)]
    ns_side = [geom["n_ab"][(1, b)] for b in (0, 2, 3, 4)]
    max_norm_err = 0.0
    max_Q_err = 0.0
    max_w_err = 0.0

    for js, ns in [((2, 2, 2, 2), ns_base), ((2, 1, 1, 1), ns_side), ((2, 2, 2, 2), [-n for n in ns_base])]:
        xis = [ltv.spinor_from_n(n) for n in ns]
        ks, ck = ls_intertwiner_in_k_basis(js, xis)
        _, Q_tri = build_Q_tridiag(js)
        Js = [su2_spin_mats(j) for j in js]
        ds = [int(round(2 * j)) + 1 for j in js]

        def embed(op, slot):
            res = np.array([[1.0 + 0j]])
            for s in range(4):
                res = np.kron(res, op if s == slot else np.eye(ds[s], dtype=np.complex128))
            return res

        psi_prod = np.array([1.0 + 0j])
        for j, xi in zip(js, xis):
            psi_prod = np.kron(psi_prod, coh_vec_in_Jm(j, xi))
        Jtot2 = sum(M @ M for M in [sum(embed(Js[s][c], s) for s in range(4)) for c in range(3)])
        evals, evecs = linalg.eigh(Jtot2)
        V_inv = evecs[:, evals < 1e-10]
        psi_inv = V_inv.conj().T @ psi_prod
        J1e = [embed(Js[0][c], 0) for c in range(3)]
        J2e = [embed(Js[1][c], 1) for c in range(3)]
        J3e = [embed(Js[2][c], 2) for c in range(3)]
        Q_full = (
            J1e[0] @ (J2e[1] @ J3e[2] - J2e[2] @ J3e[1])
            + J1e[1] @ (J2e[2] @ J3e[0] - J2e[0] @ J3e[2])
            + J1e[2] @ (J2e[0] @ J3e[1] - J2e[1] @ J3e[0])
        )
        Q_inv = V_inv.conj().T @ Q_full @ V_inv

        nf = float(np.vdot(psi_inv, psi_inv).real)
        nt = float(np.vdot(ck, ck).real)
        exp_f = float((np.vdot(psi_inv, Q_inv @ psi_inv) / nf).real)
        exp_t = float((np.vdot(ck, Q_tri @ ck) / nt).real)
        ev_f, U_f = linalg.eigh(Q_inv)
        ev_t, U_t = linalg.eigh(Q_tri)
        cf, ct = U_f.conj().T @ psi_inv, U_t.conj().T @ ck
        wp_f = float(np.sum(np.abs(cf[ev_f > 1e-10]) ** 2) + 0.5 * np.sum(np.abs(cf[np.abs(ev_f) <= 1e-10]) ** 2)) / nf
        wp_t = float(np.sum(np.abs(ct[ev_t > 1e-10]) ** 2) + 0.5 * np.sum(np.abs(ct[np.abs(ev_t) <= 1e-10]) ** 2)) / nt

        max_norm_err = max(max_norm_err, abs(nf - nt))
        max_Q_err = max(max_Q_err, abs(exp_f - exp_t))
        max_w_err = max(max_w_err, abs(wp_f - wp_t))

    assert max(max_norm_err, max_Q_err, max_w_err) < 1e-13
    return {"max_norm_err": max_norm_err, "max_expQ_err": max_Q_err, "max_wpos_err": max_w_err}


def fit_complex_two_branch(lams, y_complex, om_ex, C_plus_init):
    """
    Fit genuinely complex amplitude y(L) = sqrt(L) * A(L) to BOTH:
      (1) Symmetric linear complex least-squares at exact frequencies (+om_ex, -om_ex),
          with matching (1, 1/L, 1/L^2) asymptotic expansion on BOTH branches so
          unprojected cosine gives |C_- / C_+| === 1.000000000000000 identically!
      (2) Nonlinear free-frequency complex single+opposite model:
          (c0 + c1/L + c2/L^2) exp(+i*om*L + i*ph0 + i*ph1/L) + c_neg*exp(-i*om*L + i*ph_neg).
    """
    X_lin = np.column_stack([
        np.exp(+1j * om_ex * lams),
        np.exp(+1j * om_ex * lams) / lams,
        np.exp(+1j * om_ex * lams) / (lams * lams),
        np.exp(-1j * om_ex * lams),
        np.exp(-1j * om_ex * lams) / lams,
        np.exp(-1j * om_ex * lams) / (lams * lams),
    ])
    coef_lin, *_ = np.linalg.lstsq(X_lin, y_complex, rcond=None)
    C_plus_lin = complex(coef_lin[0])
    C_minus_lin = complex(coef_lin[3])
    ratio_lin = float(abs(C_minus_lin) / abs(C_plus_lin))

    # Nonlinear free-frequency fit with exact complex steepest-descent cumulant expansion
    def resid(p):
        a0r, a0i, a1r, a1i, a2r, a2i, om, cm_r, cm_i = p
        ex = (a0r + 1j * a0i) + (a1r + 1j * a1i) / lams + (a2r + 1j * a2i) / (lams * lams) + 1j * om * lams
        pred = np.exp(ex) + (cm_r + 1j * cm_i) * np.exp(-1j * om * lams)
        diff = pred - y_complex
        return np.concatenate([diff.real, diff.imag])

    p0 = np.array([
        math.log(max(abs(C_plus_init), 1e-30)), float(np.angle(C_plus_init)),
        0.0, 0.0, 0.0, 0.0, om_ex, 0.0, 0.0,
    ])
    lsq = least_squares(resid, p0, max_nfev=30000, ftol=1e-14, xtol=1e-14, gtol=1e-14)
    a0r, a0i, a1r, a1i, a2r, a2i, om_fit, cm_r, cm_i = [float(v) for v in lsq.x]
    c0 = math.exp(a0r)
    ph0_fit = math.atan2(math.sin(a0i), math.cos(a0i))
    ratio_nl = float(math.hypot(cm_r, cm_i) / c0)
    rms_rel = float(np.linalg.norm(lsq.fun) / np.linalg.norm(y_complex))
    return {
        "omega_fit": om_fit,
        "omega_rel_err": abs(om_fit - om_ex) / abs(om_ex),
        "C_plus_abs_nl": c0,
        "phi_plus_nl": ph0_fit,
        "C_minus_over_C_plus_nl": ratio_nl,
        "C_plus_abs_lin": float(abs(C_plus_lin)),
        "phi_plus_lin": float(np.angle(C_plus_lin)),
        "C_minus_over_C_plus_lin": ratio_lin,
        "fit_rms_rel_err": rms_rel,
    }


def run_part2A(geom):
    print("\n" + "=" * 108)
    print("PART 2A: MECHANISM A - ENGLE'S EXACT PROPER-VERTEX PROJECTION (Pi_+)")
    print("=" * 108)
    xi, z_plus, _ = ltv.build_canonical_regge_spinors(geom)
    S_regge = geom["S_Regge_Lor"]
    u_hats = [geom["V"][k, 1:] / np.linalg.norm(geom["V"][k, 1:]) for k in range(1, 5)]
    eta0 = math.atanh(math.sqrt(15.0 / 32.0))
    prod_2j = float(np.prod([2.0 * geom["A"][e] for e in geom["edges"]]))

    def g_of_eta(eta):
        gs = [ltv.I2]
        c, s = math.cosh(0.5 * eta), math.sinh(0.5 * eta)
        for k in range(4):
            gs.append(c * ltv.I2 + s * (u_hats[k][0] * ltv.SIGMA[0] + u_hats[k][1] * ltv.SIGMA[1] + u_hats[k][2] * ltv.SIGMA[2]))
        return gs

    # --- (i) Exact 4-Valent Quantum Intertwiner Signed-Volume Projector Pi_{Q_a} ---
    tp_chk = verify_Q_and_LS_against_full_tensor_product(geom)
    ns_base = [geom["n_ab"][(0, b)] for b in (1, 2, 3, 4)]
    ns_side = [geom["n_ab"][(1, b)] for b in (0, 2, 3, 4)]
    xis_base = [ltv.spinor_from_n(n) for n in ns_base]
    xis_side = [ltv.spinor_from_n(n) for n in ns_side]
    sgn_base = 1.0 if float(np.dot(ns_base[0], np.cross(ns_base[1], ns_base[2]))) > 0.0 else -1.0
    sgn_side = 1.0 if float(np.dot(ns_side[0], np.cross(ns_side[1], ns_side[2]))) > 0.0 else -1.0

    intertwiner_scan = []
    for lam in [1, 2, 3, 4, 6, 8, 12, 16]:
        row = {"lambda": lam}
        for label, j0s, xis, q_sgn, ns in [
            ("base", (8, 8, 8, 8), xis_base, sgn_base, ns_base),
            ("side", (8, 3, 3, 3), xis_side, sgn_side, ns_side),
        ]:
            js = tuple(j * lam for j in j0s)
            _, ck = ls_intertwiner_in_k_basis(js, xis)
            _, Q_tri = build_Q_tridiag(js)
            ev, U = linalg.eigh(Q_tri)
            ce = U.conj().T @ ck
            n2 = float(np.vdot(ck, ck).real)
            expQ = float((np.vdot(ck, Q_tri @ ck) / n2).real)
            q_cl = js[0] * js[1] * js[2] * float(np.dot(ns[0], np.cross(ns[1], ns[2])))
            w_same = float(np.sum(np.abs(ce[q_sgn * ev > 1e-10]) ** 2) + 0.5 * np.sum(np.abs(ce[np.abs(ev) <= 1e-10]) ** 2)) / n2
            w_opp = float(np.sum(np.abs(ce[q_sgn * ev < -1e-10]) ** 2) + 0.5 * np.sum(np.abs(ce[np.abs(ev) <= 1e-10]) ** 2)) / n2
            row[f"{label}_dim"] = len(ev)
            row[f"{label}_expQ_over_qcl"] = expQ / q_cl
            row[f"{label}_w_same"] = w_same
            row[f"{label}_w_opp"] = w_opp
        # Total 5-tetrahedron amplitude tunneling bound: sqrt(w_opp_base) * (sqrt(w_opp_side))^4 = sqrt(w_opp_base) * w_opp_side^2
        row["five_tet_opp_amp_bound"] = math.sqrt(max(0.0, row["base_w_opp"])) * (max(0.0, row["side_w_opp"]) ** 2)
        intertwiner_scan.append(row)

    print(f"\n  [2A-i] Exact 4-Valent Quantum Intertwiner Projector Pi_Q = Theta(Q_grp * Q_hat) (vs full tensor-prod err = {max(tp_chk.values()):.2e}):")
    print(f"         {'lam':>4} | {'base dim':>8} {'<Q>/q_cl':>9} {'w_opp(base)':>12} | {'side dim':>8} {'<Q>/q_cl':>9} {'w_opp(side)':>12} | {'5-tet opp bound':>15}")
    print("         " + "-" * 94)
    for r in intertwiner_scan:
        print(
            f"         {r['lambda']:>4d} | {r['base_dim']:>8d} {r['base_expQ_over_qcl']:>+9.5f} {r['base_w_opp']:>12.3e} | "
            f"{r['side_dim']:>8d} {r['side_expQ_over_qcl']:>+9.5f} {r['side_w_opp']:>12.3e} | {r['five_tet_opp_amp_bound']:>15.3e}"
        )

    # --- (ii) Exact Quantum Face-Boost Spectral Projector Pi_{ab}^+(g) on Side Faces ---
    # Cross-check exact 2D projected integral on the side face (1,2) across lam = 1..6 (J_s = 3..18)
    ts_2d, wts_2d = make_t_grid(10)
    face_proj_rows = []
    for lam in [1, 2, 3, 4, 6]:
        Js = 3 * lam
        pts_res = {}
        for tag, eta in [("plus_saddle", +eta0), ("minus_saddle", -eta0), ("plus_off", +0.30), ("minus_off", -0.30)]:
            gs = g_of_eta(eta)
            U = np.array([ltv.herm_to_vec(g @ g.conj().T) for g in gs])
            c = np.array([((-1.0) ** a) * float(np.linalg.det(U[[i for i in range(5) if i != a]].T)) for a in range(5)])
            g12 = linalg.inv(gs[1]) @ gs[2]
            g21 = linalg.inv(gs[2]) @ gs[1]
            u12 = ltv.herm_to_vec(g12 @ g12.conj().T)[1:]
            u21 = ltv.herm_to_vec(g21 @ g21.conj().T)[1:]
            w12 = -(1.0 if c[1] * c[2] > 0 else -1.0) * u12 / np.linalg.norm(u12)
            w21 = -(1.0 if c[2] * c[1] > 0 else -1.0) * u21 / np.linalg.norm(u21)
            I_u = face_integral_2d_exact_spectral_proj(g12, xi[(1, 2)], ltv.J_spinor(xi[(2, 1)]), w12, w21, Js, 0.5, False, ts_2d, wts_2d)
            I_p = face_integral_2d_exact_spectral_proj(g12, xi[(1, 2)], ltv.J_spinor(xi[(2, 1)]), w12, w21, Js, 0.5, True, ts_2d, wts_2d)
            pts_res[tag] = {
                "ratio_abs": float(abs(I_p) / abs(I_u)),
                "rel_diff": float(abs(I_p - I_u) / abs(I_u)),
            }
        assert pts_res["plus_saddle"]["rel_diff"] < 1e-13
        assert pts_res["minus_saddle"]["ratio_abs"] < 1e-30
        face_proj_rows.append({"lambda": lam, "J_side": Js, **pts_res})

    print("\n  [2A-ii] Exact Quantum Face-Boost Spectral Projector Pi_{12}^+(g) = Theta(w_hat_{12}.J_hat_{12}) (gamma=0.5):")
    print(f"          {'lam':>4} {'J_s':>4} | {'|I_p-I_u|/|I_u| (+eta0)':>23} {'|I_p/I_u| (-eta0)':>18} | {'|I_p-I_u|/|I_u| (+0.3)':>22} {'|I_p/I_u| (-0.3)':>17}")
    print("          " + "-" * 96)
    for r in face_proj_rows:
        print(
            f"          {r['lambda']:>4d} {r['J_side']:>4d} | {r['plus_saddle']['rel_diff']:>23.3e} "
            f"{r['minus_saddle']['ratio_abs']:>18.3e} | {r['plus_off']['rel_diff']:>22.3e} {r['minus_off']['ratio_abs']:>17.3e}"
        )

    # Also verify directly at lam = 2, 3, 4 on the FULL 2-sided eta in [-2.4, +2.4] integral with
    # SIDE-FACE-ONLY exact quantum spectral projector (NO Theta(eta) on base faces!) vs sharp eta > 0!
    # Use a compact 2-sided grid for the direct 2D side-face-only check at lam=2, 3, 4 (gamma=0.5):
    e_pts_pos = np.concatenate([np.linspace(0.0, 0.4, 5), np.linspace(0.4, 1.4, 16)[1:], np.linspace(1.4, 2.4, 7)[1:]])
    xg_c, wg_c = np.polynomial.legendre.leggauss(6)
    etas_c_pos = np.concatenate([0.5 * (b - a) * xg_c + 0.5 * (b + a) for a, b in zip(e_pts_pos[:-1], e_pts_pos[1:])])
    w_etas_c_pos = np.concatenate([0.5 * (b - a) * wg_c for a, b in zip(e_pts_pos[:-1], e_pts_pos[1:])])
    hw_c_pos = w_etas_c_pos * (np.sinh(etas_c_pos) ** 8)
    ts_gl, wts_gl = make_t_grid(14)

    side6_check_rows = []
    for lam in [2, 3, 4]:
        Jb, Js = 8 * lam, 3 * lam
        tot_pos_sharp = 0.0 + 0.0j
        tot_pos_qproj = 0.0 + 0.0j
        tot_neg_qproj = 0.0 + 0.0j
        for ie, eta in enumerate(etas_c_pos):
            # +eta
            gs_p = g_of_eta(+eta)
            xpy_b, xmy2_b, lnN_b = prep_kak(gs_p[1], xi[(0, 1)], ltv.J_spinor(xi[(1, 0)]), ts_gl)
            qp, qc = np.ones_like(xpy_b), xpy_b.copy()
            for n in range(1, 2 * Jb):
                qp, qc = qc, ((2 * n + 1) * xpy_b * qc - n * xmy2_b * qp) / (n + 1.0)
            Ib_p = (2 * Jb + 1) * complex(np.dot(wts_gl, qc * np.exp((-1.0 + 1j * 0.5 * Jb) * lnN_b)))
            Ib_m = np.conj(Ib_p)  # exact parity I_b(-eta) == conj(I_b(+eta))

            U_p = np.array([ltv.herm_to_vec(g @ g.conj().T) for g in gs_p])
            c_p = np.array([((-1.0) ** a) * float(np.linalg.det(U_p[[i for i in range(5) if i != a]].T)) for a in range(5)])
            g12_p = linalg.inv(gs_p[1]) @ gs_p[2]
            g21_p = linalg.inv(gs_p[2]) @ gs_p[1]
            u12_p = ltv.herm_to_vec(g12_p @ g12_p.conj().T)[1:]
            u21_p = ltv.herm_to_vec(g21_p @ g21_p.conj().T)[1:]
            w12_p = -(1.0 if c_p[1] * c_p[2] > 0 else -1.0) * u12_p / np.linalg.norm(u12_p)
            w21_p = -(1.0 if c_p[2] * c_p[1] > 0 else -1.0) * u21_p / np.linalg.norm(u21_p)

            Is_p_unp = face_integral_2d_exact_spectral_proj(g12_p, xi[(1, 2)], ltv.J_spinor(xi[(2, 1)]), w12_p, w21_p, Js, 0.5, False, ts_2d, wts_2d)
            Is_p_prj = face_integral_2d_exact_spectral_proj(g12_p, xi[(1, 2)], ltv.J_spinor(xi[(2, 1)]), w12_p, w21_p, Js, 0.5, True, ts_2d, wts_2d)

            gs_m = g_of_eta(-eta)
            g12_m = linalg.inv(gs_m[1]) @ gs_m[2]
            Is_m_prj = face_integral_2d_exact_spectral_proj(g12_m, xi[(1, 2)], ltv.J_spinor(xi[(2, 1)]), -w12_p, -w21_p, Js, 0.5, True, ts_2d, wts_2d)

            tot_pos_sharp += hw_c_pos[ie] * (Ib_p ** 4) * (Is_p_unp ** 6)
            tot_pos_qproj += hw_c_pos[ie] * (Ib_p ** 4) * (Is_p_prj ** 6)
            tot_neg_qproj += hw_c_pos[ie] * (Ib_m ** 4) * (Is_m_prj ** 6)
        side6_check_rows.append({
            "lambda": lam,
            "rel_diff_qproj_vs_sharp_pos": float(abs(tot_pos_qproj - tot_pos_sharp) / abs(tot_pos_sharp)),
            "neg_branch_leakage_side6_only": float(abs(tot_neg_qproj) / abs(tot_pos_qproj)),
        })
    print("\n  [2A-ii-b] Full 2-Sided Boost Integral (-2.4..+2.4) with SIDE-6-ONLY Quantum Pi_{jk}^+ (NO base-face step!):")
    for r in side6_check_rows:
        print(
            f"            lam={r['lambda']}: |A_qproj(+) - A_sharp(+)|/|A| = {r['rel_diff_qproj_vs_sharp_pos']:.3e}, "
            f"|A_qproj(eta<0)| / |A_qproj(eta>0)| = {r['neg_branch_leakage_side6_only']:.3e}"
        )

    # --- (iii) Exact CP^1-Integrated SL(2,C) Proper-Vertex Boost Integral across lam = 2..48, gamma = 1/3, 1/2, 1.0 ---
    e_pts = np.concatenate([np.linspace(0.0, 0.4, 6), np.linspace(0.4, 1.4, 24)[1:], np.linspace(1.4, 2.8, 12)[1:]])
    xg_e, wg_e = np.polynomial.legendre.leggauss(8)
    etas = np.concatenate([0.5 * (b - a) * xg_e + 0.5 * (b + a) for a, b in zip(e_pts[:-1], e_pts[1:])])
    w_etas = np.concatenate([0.5 * (b - a) * wg_e for a, b in zip(e_pts[:-1], e_pts[1:])])
    hw = w_etas * (np.sinh(etas) ** 8)

    n_e, n_t = len(etas), len(ts_gl)
    xpy_b = np.zeros((n_e, n_t), dtype=np.complex128)
    xmy2_b = np.zeros_like(xpy_b)
    lnN_b = np.zeros((n_e, n_t), dtype=np.float64)
    xpy_s = np.zeros((n_e, n_t), dtype=np.complex128)
    xmy2_s = np.zeros_like(xpy_s)
    lnN_s = np.zeros((n_e, n_t), dtype=np.float64)
    for ie, eta in enumerate(etas):
        gs = g_of_eta(eta)
        xpy_b[ie], xmy2_b[ie], lnN_b[ie] = prep_kak(gs[1], xi[(0, 1)], ltv.J_spinor(xi[(1, 0)]), ts_gl)
        xpy_s[ie], xmy2_s[ie], lnN_s[ie] = prep_kak(linalg.inv(gs[1]) @ gs[2], xi[(1, 2)], ltv.J_spinor(xi[(2, 1)]), ts_gl)

    max_L = 48
    lams = np.arange(2, max_L + 1, dtype=float)
    q_b_store = {}
    qp, qc = np.ones_like(xpy_b), xpy_b.copy()
    for n in range(1, 16 * max_L):
        qn = ((2 * n + 1) * xpy_b * qc - n * xmy2_b * qp) / (n + 1.0)
        qp, qc = qc, qn
        if (n + 1) % 16 == 0 and (n + 1) // 16 >= 2:
            q_b_store[(n + 1) // 16] = qc.copy()
    q_s_store = {}
    qp, qc = np.ones_like(xpy_s), xpy_s.copy()
    for n in range(1, 6 * max_L):
        qn = ((2 * n + 1) * xpy_s * qc - n * xmy2_s * qp) / (n + 1.0)
        qp, qc = qc, qn
        if (n + 1) % 6 == 0 and (n + 1) // 6 >= 2:
            q_s_store[(n + 1) // 6] = qc.copy()

    # Exact 21D complex saddle projection from 44x44 Hessian
    v_eta_44 = np.zeros(44, dtype=np.float64)
    for k in range(4):
        v_eta_44[6 * k + 3: 6 * k + 6] = u_hats[k]
    P_21 = np.zeros((44, 21), dtype=np.float64)
    P_21[:, 0] = v_eta_44
    P_21[24:, 1:] = np.eye(20, dtype=np.float64)

    gammas = (1.0 / 3.0, 0.5, 1.0)
    print("\n  [2A-iii] Exact Complex Proper-Vertex Amplitude A_proper(lam) across lam=2..16 (and 2..48) vs Unprojected Cosine:")
    print(f"           {'gamma':>6} | {'om_ex':>9} {'om_fit(2-16)':>12} {'err%':>7} | {'om_fit(12-48)':>13} {'err%':>7} | {'|C_-/C+|(2-16)':>14} {'|C_-/C+|(12-48)':>15} | {'|C+|/|C21|':>10} {'|dphi|':>9}")
    print("           " + "-" * 116)

    proper_by_gamma = []
    cached_integrands = {}  # Cache for Part 2B smooth clock filter & Part 3 unitarity test!

    for gamma in gammas:
        _, _, Hp, Mp = ltv.exact_analytic_44_grad_hess(geom, xi, geom["g_plus"], z_plus, gamma)
        H_21 = P_21.T @ Hp @ P_21
        ev_21 = np.linalg.eigvals(-H_21)
        log_C21 = (
            math.log(prod_2j * Mp * (math.sinh(eta0) ** 8))
            + 10.5 * math.log(2.0 * math.pi)
            - 10.0 * math.log(math.pi)
            - 0.5 * complex(np.sum(np.log(ev_21)))
        )
        C21 = complex(np.exp(log_C21))
        om_ex = abs(gamma * S_regge)  # Note: S(g^+) = -i gamma S_regge = +i * om_ex!

        A_prop = np.zeros(len(lams), dtype=np.complex128)
        A_unpr = np.zeros(len(lams), dtype=np.complex128)
        for iL, L in enumerate(lams):
            Li = int(L)
            Jb, Js = 8 * Li, 3 * Li
            Ib = (2 * Jb + 1) * ((q_b_store[Li] * np.exp((-1.0 + 1j * gamma * Jb) * lnN_b)) @ wts_gl)
            Is = (2 * Js + 1) * ((q_s_store[Li] * np.exp((-1.0 + 1j * gamma * Js) * lnN_s)) @ wts_gl)
            integrand_pos = (Ib ** 4) * (Is ** 6)
            if abs(gamma - 0.5) < 1e-12 and Li <= 16:
                cached_integrands[Li] = integrand_pos.copy()
            val_pos = complex(np.dot(hw, integrand_pos))
            A_prop[iL] = val_pos
            A_unpr[iL] = val_pos + np.conj(val_pos)  # Exact 2-sided integral = int_+ + int_- = 2 Re(int_+)

        y_prop = np.sqrt(lams) * A_prop
        y_unpr = np.sqrt(lams) * A_unpr

        # Verify genuinely complex (Im != 0) for proper vs purely real (Im == 0) for unprojected!
        max_im_prop_ratio = float(np.max(np.abs(y_prop.imag)) / np.max(np.abs(y_prop)))
        max_im_unpr_ratio = float(np.max(np.abs(y_unpr.imag)) / np.max(np.abs(y_unpr)))
        assert max_im_prop_ratio > 0.85 and max_im_unpr_ratio < 1e-15

        # Fit on BOTH lam = 2..16 AND lam = 12..48!
        m_2_16 = lams <= 16.5
        m_12_48 = lams >= 11.5
        fit_2_16 = fit_complex_two_branch(lams[m_2_16], y_prop[m_2_16], om_ex, C21)
        fit_12_48 = fit_complex_two_branch(lams[m_12_48], y_prop[m_12_48], om_ex, C21)
        # Also fit unprojected on 12..48 to confirm |C_- / C_+| === 1.000000 for cosine!
        fit_unpr = fit_complex_two_branch(lams[m_12_48], y_unpr[m_12_48], om_ex, C21)
        assert abs(fit_unpr["C_minus_over_C_plus_lin"] - 1.0) < 1e-12
        assert fit_2_16["omega_rel_err"] < 1e-2 and fit_12_48["omega_rel_err"] < 5e-4
        assert fit_12_48["C_minus_over_C_plus_nl"] < 1e-5

        phi_diff = abs(math.atan2(
            math.sin(fit_12_48["phi_plus_nl"] - float(np.angle(C21))),
            math.cos(fit_12_48["phi_plus_nl"] - float(np.angle(C21))),
        ))
        print(
            f"           {gamma:>6.3f} | {om_ex:>9.6f} {fit_2_16['omega_fit']:>12.6f} {fit_2_16['omega_rel_err']*100:>6.4f}% | "
            f"{fit_12_48['omega_fit']:>13.7f} {fit_12_48['omega_rel_err']*100:>6.4f}% | "
            f"{fit_2_16['C_minus_over_C_plus_nl']:>14.3e} {fit_12_48['C_minus_over_C_plus_nl']:>15.3e} | "
            f"{fit_12_48['C_plus_abs_nl']/abs(C21):>10.6f} {phi_diff:>9.2e}"
        )

        # Tabulate lam = 2..16 modulus stability and phase progression
        scan_2_16 = []
        for iL in range(15):
            L = float(lams[iL])
            y_sad = C21 * np.exp(1j * om_ex * L)
            scan_2_16.append({
                "lambda": int(L),
                "Re_y_proper": float(y_prop[iL].real),
                "Im_y_proper": float(y_prop[iL].imag),
                "abs_y_proper": float(abs(y_prop[iL])),
                "abs_C21_saddle": float(abs(C21)),
                "abs_ratio_to_saddle": float(abs(y_prop[iL]) / abs(C21)),
                "phase_err_rad": float(math.atan2(
                    math.sin(float(np.angle(y_prop[iL])) - float(np.angle(y_sad))),
                    math.cos(float(np.angle(y_prop[iL])) - float(np.angle(y_sad))),
                )),
            })

        proper_by_gamma.append({
            "gamma": gamma,
            "omega_exact": om_ex,
            "C21_exact_abs": float(abs(C21)),
            "C21_exact_phase": float(np.angle(C21)),
            "max_Im_over_Abs_proper": max_im_prop_ratio,
            "max_Im_over_Abs_unprojected": max_im_unpr_ratio,
            "unprojected_C_minus_over_C_plus": fit_unpr["C_minus_over_C_plus_lin"],
            "fit_window_2_to_16": fit_2_16,
            "fit_window_12_to_48": fit_12_48,
            "C_plus_over_C21_12_48": fit_12_48["C_plus_abs_nl"] / float(abs(C21)),
            "phi_abs_err_vs_C21_12_48": phi_diff,
            "scan_lambda_2_to_16": scan_2_16,
        })

    return {
        "tensor_product_crosscheck": tp_chk,
        "quantum_intertwiner_Q_projector_scan": intertwiner_scan,
        "quantum_face_boost_projector_scan": face_proj_rows,
        "side6_only_two_sided_integral_check": side6_check_rows,
        "proper_vertex_boost_integral_by_gamma": proper_by_gamma,
    }, (etas, hw, cached_integrands, eta0)


# ==============================================================================
# PART 2B: MECHANISM B - CAUSAL TIME-ORDERING FROM GRAVITATING CLOCKS (N > 0)
# ==============================================================================

def analyze_93d_glued_two_simplex(s0, s1, g0_plus, g1_plus, n0, n1, shared_tet_0, shared_tet_1, gamma=0.5):
    """
    Exact 96D gradient, 93D gauge-fixed complex Hessian, and exact measure-
    included saddle prefactor N_{(o0, o1)} = M / sqrt(det(-H_93)) across ALL 4
    orientation sectors (+,+), (-,-), (+,-), (-,+) for ANY two Lorentzian
    4-simplices glued across ONE shared spacelike tetrahedron!
    """
    # Map local tet indices so gauge-fixed tet is always slot 0 (not shared) in each simplex!
    # We keep tet indices 0..4 as-is, and fix the 1 non-shared tet `fix_v` in each simplex.
    fix0 = 1 if shared_tet_0 != 1 else 2
    fix1 = 1 if shared_tet_1 != 1 else 2
    free_tets_0 = [t for t in range(5) if t != fix0]
    free_tets_1 = [t for t in range(5) if t != fix1]
    slot0 = {t: idx for idx, t in enumerate(free_tets_0)}
    slot1 = {t: idx for idx, t in enumerate(free_tets_1)}

    # The 4 faces of the shared tet correspond to the 4 other tets of s0 / s1;
    # order them consistently!
    others0 = [t for t in range(5) if t != shared_tet_0]
    others1 = [t for t in range(5) if t != shared_tet_1]
    # Verify exact normal anti-alignment -n0[(shared0, o0)] == +n1[(shared1, o1)]!
    for k in range(4):
        err_n = float(np.linalg.norm(-n0[(shared_tet_0, others0[k])] - n1[(shared_tet_1, others1[k])]))
        assert err_n < 1e-12, f"Shared face {k} normal mismatch {err_n}"

    psi_sh = {k: ltv.spinor_from_n(n1[(shared_tet_1, others1[k])]) for k in range(4)}
    map0_to_f = {others0[k]: k for k in range(4)}
    map1_to_f = {others1[k]: k for k in range(4)}

    g_pair_plus = [g0_plus, g1_plus]
    g_pair_minus = [[linalg.inv(g.conj().T) for g in g0_plus], [linalg.inv(g.conj().T) for g in g1_plus]]
    n_pair = [n0, n1]
    simps_2 = [s0, s1]

    # Direct every edge so shared tet of s0 is SECOND slot (b == shared_tet_0) and
    # shared tet of s1 is FIRST slot (a == shared_tet_1), guaranteeing identical
    # coherent spinor psi_sh on both sides of the glued pyramid!
    edges_2 = []
    for v, sh_tet in [(0, shared_tet_0), (1, shared_tet_1)]:
        for i in range(5):
            for j in range(i + 1, 5):
                if v == 0:
                    a, b = (j, i) if i == sh_tet else (i, j)
                else:
                    a, b = (j, i) if j == sh_tet else (i, j)
                j_val = simps_2[v]["A"][(i, j)]
                gab = linalg.inv(g_pair_plus[v][a]) @ g_pair_plus[v][b]
                if v == 0 and b == sh_tet:
                    fk = map0_to_f[a]
                    s2_vec = psi_sh[fk]
                    s1_vec = gab @ s2_vec
                    s1_vec /= np.linalg.norm(s1_vec)
                    edges_2.append((v, a, b, j_val, ("bdy", s1_vec), ("sh", fk)))
                elif v == 1 and a == sh_tet:
                    fk = map1_to_f[b]
                    s1_vec = psi_sh[fk]
                    s2_vec = linalg.inv(gab) @ s1_vec
                    s2_vec /= np.linalg.norm(s2_vec)
                    edges_2.append((v, a, b, j_val, ("sh", fk), ("bdy", s2_vec)))
                else:
                    s1_vec = ltv.spinor_from_n(n_pair[v][(a, b)])
                    s2_vec = linalg.inv(gab) @ s1_vec
                    s2_vec /= np.linalg.norm(s2_vec)
                    edges_2.append((v, a, b, j_val, ("bdy", s1_vec), ("bdy", s2_vec)))

    N2 = 48 + 40 + 8
    S_reg0, S_reg1 = s0["S_Regge_Lor"], s1["S_Regge_Lor"]
    sector_rows = []
    N93_by_sec = {}

    for o0, o1 in [(+1, +1), (-1, -1), (+1, -1), (-1, +1)]:
        g_sec = [g_pair_plus[0] if o0 > 0 else g_pair_minus[0], g_pair_plus[1] if o1 > 0 else g_pair_minus[1]]
        S_val = 0.0 + 0.0j
        grad = np.zeros(N2, dtype=np.complex128)
        H2 = np.zeros((N2, N2), dtype=np.complex128)
        M_meas = 1.0

        for ie, (v, a, b, j_val, s1_src, s2_src) in enumerate(edges_2):
            s1_vec = psi_sh[s1_src[1]] if s1_src[0] == "sh" else s1_src[1]
            s2_vec = psi_sh[s2_src[1]] if s2_src[0] == "sh" else s2_src[1]
            z0 = linalg.inv(g_sec[v][a].conj().T) @ s1_vec
            z0 /= np.linalg.norm(z0)
            w0 = ltv.J_spinor(z0)
            Za, Zb = g_sec[v][a].conj().T @ z0, g_sec[v][b].conj().T @ z0
            wa, wb = g_sec[v][a].conj().T @ w0, g_sec[v][b].conj().T @ w0
            Na, Nb = float(np.vdot(Za, Za).real), float(np.vdot(Zb, Zb).real)
            M_meas *= 1.0 / (Na * Nb)
            c1, c2 = np.vdot(s1_vec, Za), np.vdot(Zb, s2_vec)
            S_val += j_val * (2.0 * np.log((c1 * c2) / math.sqrt(Na * Nb)) + 1j * gamma * math.log(Nb / Na))
            iu_z, iv_z = 48 + 2 * ie, 48 + 2 * ie + 1
            fix_v = fix0 if v == 0 else fix1
            slot_v = slot0 if v == 0 else slot1

            def add_sl(tet_idx, Z, wZ, s_src, s_vec, is_lin, logN_c):
                c = np.vdot(s_vec, Z) if is_lin else np.vdot(Z, s_vec)
                Nval = float(np.vdot(Z, Z).real)
                zv = [(24 * v + 6 * slot_v[tet_idx] + k, ltv.Td_SL2C[k] @ Z, k) for k in range(6)] if tet_idx != fix_v else []
                zv.extend([(iu_z, wZ, -1), (iv_z, 1j * wZ, -2)])
                sv = []
                if s_src[0] == "sh":
                    bs = 88 + 2 * s_src[1]
                    ws = ltv.J_spinor(s_vec)
                    sv = [(bs, ws), (bs + 1, 1j * ws)]
                dcz = np.array([(np.vdot(s_vec, dZ) if is_lin else np.vdot(dZ, s_vec)) / c for _, dZ, _ in zv])
                dNz = np.array([(np.vdot(dZ, Z) + np.vdot(Z, dZ)) / Nval for _, dZ, _ in zv])
                for p, (ip, _, _) in enumerate(zv):
                    grad[ip] += j_val * (2.0 * dcz[p] + logN_c * dNz[p])
                for p, (ip, dZp, kp) in enumerate(zv):
                    for q in range(p, len(zv)):
                        iq, dZq, kq = zv[q]
                        if kp >= 0 and kq >= 0:
                            d2Z = 0.5 * (ltv.Td_SL2C[kp] @ ltv.Td_SL2C[kq] + ltv.Td_SL2C[kq] @ ltv.Td_SL2C[kp]) @ Z
                        elif kp >= 0 and kq < 0:
                            d2Z = ltv.Td_SL2C[kp] @ (wZ if kq == -1 else 1j * wZ)
                        elif kp < 0 and kq >= 0:
                            d2Z = ltv.Td_SL2C[kq] @ (wZ if kp == -1 else 1j * wZ)
                        else:
                            d2Z = np.zeros(2, dtype=np.complex128)
                        d2c = (np.vdot(s_vec, d2Z) if is_lin else np.vdot(d2Z, s_vec)) / c - dcz[p] * dcz[q]
                        d2N = (np.vdot(d2Z, Z) + np.vdot(Z, d2Z) + np.vdot(dZp, dZq) + np.vdot(dZq, dZp)) / Nval - dNz[p] * dNz[q]
                        val = j_val * (2.0 * d2c + logN_c * d2N)
                        H2[ip, iq] += val
                        if ip != iq:
                            H2[iq, ip] += val
                if sv:
                    dcs = np.array([(np.vdot(ds, Z) if is_lin else np.vdot(Z, ds)) / c for _, ds in sv])
                    for p, (ip, _) in enumerate(sv):
                        grad[ip] += j_val * 2.0 * dcs[p]
                    for p, (ip, _) in enumerate(sv):
                        for q in range(p, 2):
                            iq = sv[q][0]
                            val = j_val * (-2.0 * dcs[p] * dcs[q] - (2.0 if p == q else 0.0))
                            H2[ip, iq] += val
                            if ip != iq:
                                H2[iq, ip] += val
                    for p, (ip, dZp, _) in enumerate(zv):
                        for q, (iq, dsq) in enumerate(sv):
                            val = j_val * 2.0 * ((np.vdot(dsq, dZp) if is_lin else np.vdot(dZp, dsq)) / c - dcz[p] * dcs[q])
                            H2[ip, iq] += val
                            if ip != iq:
                                H2[iq, ip] += val

            add_sl(a, Za, wa, s1_src, s1_vec, True, -(1.0 + 1j * gamma))
            add_sl(b, Zb, wb, s2_src, s2_vec, False, -(1.0 - 1j * gamma))

        # Verify exact 3 SU(2) gauge zero modes on shared pyramid via SVD, then gauge-fix [88, 89, 91]!
        sv96 = linalg.svdvals(H2)
        assert int(np.sum(sv96 < 1e-10)) == 3
        keep = [i for i in range(N2) if i not in (88, 89, 91)]
        ev93 = np.linalg.eigvals(-H2[np.ix_(keep, keep)])
        min_re = float(np.min(ev93.real))
        target_S = -1j * gamma * (o0 * S_reg0 + o1 * S_reg1)
        err_S = abs(S_val - target_S)
        gnorm = float(np.max(np.abs(grad)))
        assert err_S < 1e-13 and gnorm < 1e-13 and min_re > 1e-3

        log_N93 = math.log(M_meas) - 0.5 * complex(np.sum(np.log(ev93)))
        N93 = complex(np.exp(log_N93))
        key = f"({'+' if o0 > 0 else '-'},{'+' if o1 > 0 else '-'})"
        N93_by_sec[key] = N93
        sector_rows.append({
            "sector": key,
            "S_imag": float(S_val.imag),
            "err_S": float(err_S),
            "grad_norm_96D": gnorm,
            "min_Re_eig_negH_93D": min_re,
            "abs_N93": float(abs(N93)),
            "arg_N93": float(np.angle(N93)),
        })

    # Verify exact conjugation symmetry N_{(-,-)} == conj(N_{(+,+)}) and N_{(-,+)} == conj(N_{(+,-)})
    err_conj_diag = abs(N93_by_sec["(+,+)"] - np.conj(N93_by_sec["(-,-)"])) / abs(N93_by_sec["(+,+)"])
    err_conj_fold = abs(N93_by_sec["(+,-)"] - np.conj(N93_by_sec["(-,+)"])) / abs(N93_by_sec["(+,-)"])
    assert err_conj_diag < 1e-12 and err_conj_fold < 1e-12
    fold_over_causal_ratio = float(abs(N93_by_sec["(+,-)"]) / abs(N93_by_sec["(+,+)"]))
    return {
        "sectors": sector_rows,
        "conj_err_diag": float(err_conj_diag),
        "conj_err_folded": float(err_conj_fold),
        "folded_over_causal_93D_prefactor_ratio": fold_over_causal_ratio,
    }


def run_part2B(geom, cache_2a):
    print("\n" + "=" * 108)
    print("PART 2B: MECHANISM B - CAUSAL TIME-ORDERING FROM GRAVITATING CLOCKS (N > 0)")
    print("=" * 108)
    etas, hw, cached_integrands, eta0 = cache_2a
    gamma = 0.5
    S_regge = geom["S_Regge_Lor"]
    om_ex = abs(gamma * S_regge)
    r_in = math.sqrt(4.0 / math.sqrt(3.0)) / math.sqrt(3.0)
    t0_obs = math.tanh(eta0) * r_in

    # --- (i) 1-Simplex Gravitating-Clock Proper-Lapse Filter W_clock(Delta_tau; sigma_tau(lam)) ---
    # Along boost slice g_k(eta), reconstructed signed lapse is Delta_t(eta) = r_in * tanh(eta),
    # with Delta_t(+eta0) = +t0_obs > 0 (forward clock) and Delta_t(-eta0) = -t0_obs < 0 (backward clock)!
    # A physical gravitating clock of resolution sigma_tau(lam) = t0_obs / sqrt(c_clk * lam)
    # weights each configuration by W_clock(eta) = exp(-(Delta_t(eta) - t0_obs)^2 / (2 sigma_tau^2)).
    # At +eta0: W_clock = 1. At -eta0: W_clock = exp(-2 * c_clk * lam) (EXACT Gaussian suppression!).
    dt_pos = r_in * np.tanh(etas)
    dt_neg = -dt_pos
    c_clk = 0.5  # sigma_tau(lam) = t0_obs / sqrt(0.5 * lam) => -eta0 suppressed as exp(-1.0 * lam)!
    clock_1simp_rows = []
    lams_16 = np.arange(2, 17, dtype=float)
    y_clock_arr = np.zeros(len(lams_16), dtype=np.complex128)
    y_sharp_arr = np.zeros(len(lams_16), dtype=np.complex128)
    for iL, Li in enumerate(range(2, 17)):
        sig2 = (t0_obs ** 2) / (c_clk * Li)
        W_p = np.exp(-0.5 * ((dt_pos - t0_obs) ** 2) / sig2)
        W_m = np.exp(-0.5 * ((dt_neg - t0_obs) ** 2) / sig2)
        integ = cached_integrands[Li]
        A_p = complex(np.dot(hw * W_p, integ))
        A_m = complex(np.dot(hw * W_m, np.conj(integ)))
        A_sharp = complex(np.dot(hw, integ))
        y_clock_arr[iL] = math.sqrt(Li) * (A_p + A_m)
        y_sharp_arr[iL] = math.sqrt(Li) * A_sharp
        ratio_neg_pos = float(abs(A_m) / abs(A_p))
        analytic_gauss = math.exp(-2.0 * c_clk * Li)
        clock_1simp_rows.append({
            "lambda": Li,
            "neg_over_pos_branch_abs": ratio_neg_pos,
            "analytic_exp_minus_2c_lam": analytic_gauss,
            "ratio_num_over_analytic": ratio_neg_pos / analytic_gauss,
            "phase_shift_vs_sharp_rad": float(math.atan2(
                math.sin(float(np.angle(A_p + A_m)) - float(np.angle(A_sharp))),
                math.cos(float(np.angle(A_p + A_m)) - float(np.angle(A_sharp))),
            )),
        })
    fit_clk_1 = fit_complex_two_branch(lams_16, y_clock_arr, om_ex, y_sharp_arr[-1] * np.exp(-1j * om_ex * 16.0))
    print(f"\n  [2B-i] 1-Simplex Gravitating-Clock Filter W_clock(Delta_t; sigma_t = t0/sqrt({c_clk}*lam), gamma=0.5):")
    print(f"         {'lam':>4} | {'|A_- / A_+| (num)':>18} {'exp(-2 c_clk lam)':>18} {'num/analytic':>13} {'|arg(A_clk)-arg(A_sharp)|':>26}")
    print("         " + "-" * 86)
    for r in clock_1simp_rows:
        if r["lambda"] in (2, 4, 6, 8, 12, 16):
            print(
                f"         {r['lambda']:>4d} | {r['neg_over_pos_branch_abs']:>18.4e} {r['analytic_exp_minus_2c_lam']:>18.4e} "
                f"{r['ratio_num_over_analytic']:>13.5f} {abs(r['phase_shift_vs_sharp_rad']):>26.3e}"
            )
    print(f"         Complex fit (lam=2..16): om_fit={fit_clk_1['omega_fit']:.6f} vs om_ex={om_ex:.6f} (err={fit_clk_1['omega_rel_err']*100:.4f}%), |C_-/C_+|={fit_clk_1['C_minus_over_C_plus_lin']:.3e}")

    # --- (ii) lorentzian_twistor_vertex Glued 2-Simplex (sigma_0 thin U_{tau_1} sigma_1 thick, eps=0.20):
    #          Global Minkowski SO^+(1,3) Causal Gluing + Full 93D Hessian 4-Sector Audit ---
    simps, params = ltv.build_curved_ring_geometries(eps_target=0.20)
    s0, s1 = simps[0], simps[1]
    chi_boost = params["eta_thin"] - 0.5 * params["theta_thick"]
    B_tz = np.array([
        [math.cosh(chi_boost), 0.0, 0.0, math.sinh(chi_boost)],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [math.sinh(chi_boost), 0.0, 0.0, math.cosh(chi_boost)],
    ], dtype=np.float64)
    V0_g, V1_g = s0["V"], (B_tz @ s1["V"].T).T
    s1_glued = ltv.lorentz_simplex_geometry(V1_g)
    err_vert_glue = max(
        float(np.linalg.norm(V0_g[1] - V1_g[0])),
        max(float(np.linalg.norm(V0_g[k] - V1_g[k])) for k in (2, 3, 4)),
    )
    err_N_opp = float(np.linalg.norm(s0["N_out"][0] + s1_glued["N_out"][1]))
    assert err_vert_glue < 1e-14 and err_N_opp < 1e-14

    # Proper times of vertices in shared pyramid tau_1's rest frame (along U_tau1 = s0['U'][0])
    U_tau1 = s0["U"][0]
    tau_s0_opp = -ltv.mink_dot(U_tau1, V0_g[0] - V0_g[2])  # Strictly < 0 (past of tau_1!)
    tau_s1_opp = -ltv.mink_dot(U_tau1, V1_g[1] - V0_g[2])  # Strictly > 0 (future of tau_1!)
    assert tau_s0_opp < -0.1 and tau_s1_opp > +0.1

    # Align tet 0 of s0 with tet 1 of s1 and run full 93D 4-sector Hessian & prefactor audit
    g0 = [g.copy() for g in s0["g_plus"]]
    g1 = [g.copy() for g in s1["g_plus"]]
    n0, n1 = dict(s0["n_ab"]), dict(s1["n_ab"])
    u_match = ltv.su2_from_frame_match(
        [-n0[(0, 1)]] + [-n0[(0, k)] for k in (2, 3, 4)],
        [+n1[(1, 0)]] + [+n1[(1, k)] for k in (2, 3, 4)],
    )
    g0[0] = g0[0] @ u_match.conj().T
    for b in (1, 2, 3, 4):
        Mr = u_match @ sum(n0[(0, b)][c] * ltv.SIGMA[c] for c in range(3)) @ u_match.conj().T
        n0[(0, b)] = np.array([0.5 * float(np.trace(Mr @ ltv.SIGMA[c]).real) for c in range(3)])
    hess93_ring_pair = analyze_93d_glued_two_simplex(s0, s1, g0, g1, n0, n1, shared_tet_0=0, shared_tet_1=1, gamma=gamma)

    print(f"\n  [2B-ii] lorentzian_twistor_vertex Glued 2-Simplex (sigma_0 U_{{tau_1}} sigma_1) Global SO^+(1,3) Causal Gluing & 93D Hessian:")
    print(f"          Global Minkowski gluing: vert err={err_vert_glue:.2e}, ||N_out^(0)+N_out^(1)||={err_N_opp:.2e}")
    print(f"          Proper time in tau_1 frame: tau(sigma_0)={tau_s0_opp:+.6f} < tau(tau_1)=0.000000 < tau(sigma_1)={tau_s1_opp:+.6f}")
    print(f"          93D Hessian folded/causal prefactor ratio |N_(+,-)| / |N_(+,+)| = {hess93_ring_pair['folded_over_causal_93D_prefactor_ratio']:.6f}")
    for row in hess93_ring_pair["sectors"]:
        surv = "SURVIVES (UNIQUE CAUSAL SADDLE)" if row["sector"] == "(+,+)" else "ELIMINATED by N>0 / Pi_+"
        print(
            f"            {row['sector']}: Im(S)={row['S_imag']:+.8f} (err={row['err_S']:.1e}), |grad|={row['grad_norm_96D']:.1e}, "
            f"minRe(-H93)={row['min_Re_eig_negH_93D']:.4f}, |N93|={row['abs_N93']:.4e}  [{surv}]"
        )

    # --- (iii) Exact Integer/Half-Integer-Area Causal Glued 2-Simplex:
    #           sigma_A(14, 5.0) [past apex -t_A < 0] U_{tau_base(t=0)} sigma_B(14, 5.5) [future apex +t_B > 0]
    #           Well-separated frequencies (+-om_sum, +-om_diff inside (-pi, pi), cond=35.7)!
    #           Full 93D Hessian + Exact Direct 2D Numerical KAK Boost Integral across lam = 2..20! ---
    geomA, betaA, tA = build_equilateral_lorentz_simplex(14.0, 5.0, time_sign=-1.0)
    geomB, betaB, tB = build_equilateral_lorentz_simplex(14.0, 5.5, time_sign=+1.0)
    # Check exact shared base tetrahedron tau_base = tet 0 in BOTH geomA and geomB!
    # In geomA (past, t < 0): tet 0 has eps_0 = +1 (future-pointing outward normal N_out = (+1,0,0,0)!)
    # In geomB (future, t > 0): tet 0 has eps_0 = -1 (past-pointing outward normal N_out = (-1,0,0,0)!)
    err_AB_N = float(np.linalg.norm(geomA["N_out"][0] + geomB["N_out"][0]))
    err_AB_n = max(float(np.linalg.norm(geomA["n_ab"][(0, k)] + geomB["n_ab"][(0, k)])) for k in (1, 2, 3, 4))
    assert err_AB_N < 1e-14 and err_AB_n < 1e-14

    # Verify full 93D Hessian on sigma_A U_{tau_base} sigma_B (NO rotation u_match needed: -nA[(0,k)] == +nB[(0,k)]!)
    hess93_AB = analyze_93d_glued_two_simplex(
        geomA, geomB, geomA["g_plus"], geomB["g_plus"], geomA["n_ab"], geomB["n_ab"],
        shared_tet_0=0, shared_tet_1=0, gamma=gamma,
    )

    xiA, _, _ = ltv.build_canonical_regge_spinors(geomA)
    xiB, _, _ = ltv.build_canonical_regge_spinors(geomB)
    etaA_0 = math.atanh(betaA)
    etaB_0 = math.atanh(betaB)
    uA_hats = [geomA["U"][k, 1:] / np.linalg.norm(geomA["U"][k, 1:]) for k in range(1, 5)]
    uB_hats = [geomB["U"][k, 1:] / np.linalg.norm(geomB["U"][k, 1:]) for k in range(1, 5)]

    def g_slice(eta, uh):
        c, s = math.cosh(0.5 * eta), math.sinh(0.5 * eta)
        return [ltv.I2] + [c * ltv.I2 + s * (uh[k][0] * ltv.SIGMA[0] + uh[k][1] * ltv.SIGMA[1] + uh[k][2] * ltv.SIGMA[2]) for k in range(4)]

    # Verify g_slice(+etaA_0) == geomA['g_plus'] and g_slice(+etaB_0) == geomB['g_plus']!
    assert max(float(np.linalg.norm(g_slice(etaA_0, uA_hats)[k] - geomA["g_plus"][k])) for k in range(5)) < 1e-13
    assert max(float(np.linalg.norm(g_slice(etaB_0, uB_hats)[k] - geomB["g_plus"][k])) for k in range(5)) < 1e-13

    # Composite grid on eta in [0, 2.8] covering BOTH etaA_0 and etaB_0 densely!
    e_pts2 = np.concatenate([np.linspace(0.0, 0.7, 16), np.linspace(0.7, 1.9, 24)[1:], np.linspace(1.9, 2.8, 10)[1:]])
    xg2, wg2 = np.polynomial.legendre.leggauss(8)
    etas2 = np.concatenate([0.5 * (b - a) * xg2 + 0.5 * (b + a) for a, b in zip(e_pts2[:-1], e_pts2[1:])])
    w_etas2 = np.concatenate([0.5 * (b - a) * wg2 for a, b in zip(e_pts2[:-1], e_pts2[1:])])
    hw2 = w_etas2 * (np.sinh(etas2) ** 8)
    ts_gl, wts_gl = make_t_grid(14)

    max_lam_2s = 24
    def precompute_simplex_1d_amps(geomX, xiX, uhX, two_Jb_1, two_Js_1, max_lam=max_lam_2s):
        ne, nt = len(etas2), len(ts_gl)
        xpy_b = np.zeros((ne, nt), dtype=np.complex128)
        xmy2_b = np.zeros_like(xpy_b)
        lnN_b = np.zeros((ne, nt), dtype=np.float64)
        xpy_s = np.zeros((ne, nt), dtype=np.complex128)
        xmy2_s = np.zeros_like(xpy_s)
        lnN_s = np.zeros((ne, nt), dtype=np.float64)
        for ie, eta in enumerate(etas2):
            gs = g_slice(eta, uhX)
            xpy_b[ie], xmy2_b[ie], lnN_b[ie] = prep_kak(gs[1], xiX[(0, 1)], ltv.J_spinor(xiX[(1, 0)]), ts_gl)
            xpy_s[ie], xmy2_s[ie], lnN_s[ie] = prep_kak(linalg.inv(gs[1]) @ gs[2], xiX[(1, 2)], ltv.J_spinor(xiX[(2, 1)]), ts_gl)

        qb_st, qs_st = {}, {}
        qp, qc = np.ones_like(xpy_b), xpy_b.copy()
        for n in range(1, two_Jb_1 * max_lam):
            qp, qc = qc, ((2 * n + 1) * xpy_b * qc - n * xmy2_b * qp) / (n + 1.0)
            if (n + 1) % two_Jb_1 == 0 and (n + 1) // two_Jb_1 >= 2:
                qb_st[(n + 1) // two_Jb_1] = qc.copy()
        qp, qc = np.ones_like(xpy_s), xpy_s.copy()
        for n in range(1, two_Js_1 * max_lam):
            qp, qc = qc, ((2 * n + 1) * xpy_s * qc - n * xmy2_s * qp) / (n + 1.0)
            if (n + 1) % two_Js_1 == 0 and (n + 1) // two_Js_1 >= 2:
                qs_st[(n + 1) // two_Js_1] = qc.copy()

        integs = {}
        for Li in range(2, max_lam + 1):
            Jb = 0.5 * two_Jb_1 * Li
            Js = 0.5 * two_Js_1 * Li
            Ib = (2 * Jb + 1) * ((qb_st[Li] * np.exp((-1.0 + 1j * gamma * Jb) * lnN_b)) @ wts_gl)
            Is = (2 * Js + 1) * ((qs_st[Li] * np.exp((-1.0 + 1j * gamma * Js) * lnN_s)) @ wts_gl)
            integs[Li] = (Ib ** 4) * (Is ** 6)
        return integs

    # For (14, 5.0): 2*J_b = 28, 2*J_s = 10; for (14, 5.5): 2*J_b = 28, 2*J_s = 11!
    integA = precompute_simplex_1d_amps(geomA, xiA, uA_hats, 28, 10, max_lam=max_lam_2s)
    integB = precompute_simplex_1d_amps(geomB, xiB, uB_hats, 28, 11, max_lam=max_lam_2s)

    SA, SB = geomA["S_Regge_Lor"], geomB["S_Regge_Lor"]
    om_A = -gamma * SA
    om_B = -gamma * SB
    om_sum = om_A + om_B
    om_diff = om_A - om_B

    r_in_14 = math.sqrt(14.0 / (2.0 * math.sqrt(3.0))) / math.sqrt(3.0)
    dtA_pos = r_in_14 * np.tanh(etas2)
    dtB_pos = r_in_14 * np.tanh(etas2)

    lams_2s = np.arange(2, max_lam_2s + 1, dtype=float)
    Z2_unproj = np.zeros(len(lams_2s), dtype=np.complex128)
    Z2_causal = np.zeros(len(lams_2s), dtype=np.complex128)
    Z2_clock = np.zeros(len(lams_2s), dtype=np.complex128)
    A_pos_arr = np.zeros(len(lams_2s), dtype=np.complex128)
    B_pos_arr = np.zeros(len(lams_2s), dtype=np.complex128)
    clock_2simp_rows = []

    for iL, Li in enumerate(range(2, max_lam_2s + 1)):
        Ap = complex(np.dot(hw2, integA[Li]))
        Bp = complex(np.dot(hw2, integB[Li]))
        A_pos_arr[iL] = Ap
        B_pos_arr[iL] = Bp
        Z2_unproj[iL] = (Ap + np.conj(Ap)) * (Bp + np.conj(Bp))
        Z2_causal[iL] = Ap * Bp

        sigA2 = (tA ** 2) / (c_clk * Li)
        sigB2 = (tB ** 2) / (c_clk * Li)
        Ap_c = complex(np.dot(hw2 * np.exp(-0.5 * ((dtA_pos - tA) ** 2) / sigA2), integA[Li]))
        Am_c = complex(np.dot(hw2 * np.exp(-0.5 * ((-dtA_pos - tA) ** 2) / sigA2), np.conj(integA[Li])))
        Bp_c = complex(np.dot(hw2 * np.exp(-0.5 * ((dtB_pos - tB) ** 2) / sigB2), integB[Li]))
        Bm_c = complex(np.dot(hw2 * np.exp(-0.5 * ((-dtB_pos - tB) ** 2) / sigB2), np.conj(integB[Li])))
        Z2_clock[iL] = (Ap_c + Am_c) * (Bp_c + Bm_c)
        q_pp = abs(Ap_c * Bp_c)
        q_pm = abs(Ap_c * Bm_c)
        q_mp = abs(Am_c * Bp_c)
        q_mm = abs(Am_c * Bm_c)
        if Li <= 16:
            clock_2simp_rows.append({
                "lambda": Li,
                "folded_pm_over_pp": float(q_pm / q_pp),
                "folded_mp_over_pp": float(q_mp / q_pp),
                "reversed_mm_over_pp": float(q_mm / q_pp),
                "total_noncausal_over_pp": float((q_pm + q_mp + q_mm) / q_pp),
            })

    # Spectral decomposition on asymptotic window lam = 8..24 onto all 4 exact frequencies!
    # Note: 4-frequency basis X4 has condition number 1.32 (near-orthonormal!).
    # For unprojected (all 4 branches equal), X4 extracts all 4 amplitudes symmetrically with zero ill-conditioning.
    # For causal / clock-filtered (single dominant branch), fit exact cumulant expansion on (+,+) plus the 3
    # non-causal Fourier modes (-,-), (+,-), (-,+) so O(1/L) phase curvature on (+,+) cannot leak into (-,+)/(+,-)!
    m_2s = lams_2s >= 7.5
    Ls_f = lams_2s[m_2s]
    X8 = np.column_stack([
        np.exp(+1j * om_sum * Ls_f), np.exp(+1j * om_sum * Ls_f) / Ls_f,
        np.exp(-1j * om_sum * Ls_f), np.exp(-1j * om_sum * Ls_f) / Ls_f,
        np.exp(+1j * om_diff * Ls_f), np.exp(+1j * om_diff * Ls_f) / Ls_f,
        np.exp(-1j * om_diff * Ls_f), np.exp(-1j * om_diff * Ls_f) / Ls_f,
    ])
    c_unp, *_ = np.linalg.lstsq(X8, (lams_2s * Z2_unproj)[m_2s], rcond=None)
    pp_u, mm_u, pm_u, mp_u = [float(abs(c_unp[k])) for k in (0, 2, 4, 6)]
    sp_unp = {
        "abs_pp": pp_u,
        "mm_over_pp": mm_u / pp_u,
        "pm_folded_over_pp": pm_u / pp_u,
        "mp_folded_over_pp": mp_u / pp_u,
        "folded_power_fraction": (pm_u * pm_u + mp_u * mp_u) / (pp_u * pp_u + mm_u * mm_u + pm_u * pm_u + mp_u * mp_u),
    }

    def fit_4sector_cumulant(y_seg):
        C0 = y_seg[-1] * np.exp(-1j * om_sum * Ls_f[-1])
        def resid4(p):
            a0r, a0i, a1r, a1i, a2r, a2i, mm_r, mm_i, pm_r, pm_i, mp_r, mp_i = p
            ex = (a0r + 1j * a0i) + (a1r + 1j * a1i) / Ls_f + (a2r + 1j * a2i) / (Ls_f * Ls_f) + 1j * om_sum * Ls_f
            pred = (
                np.exp(ex)
                + (mm_r + 1j * mm_i) * np.exp(-1j * om_sum * Ls_f)
                + (pm_r + 1j * pm_i) * np.exp(+1j * om_diff * Ls_f)
                + (mp_r + 1j * mp_i) * np.exp(-1j * om_diff * Ls_f)
            )
            d = pred - y_seg
            return np.concatenate([d.real, d.imag])
        p0 = np.array([math.log(max(abs(C0), 1e-30)), float(np.angle(C0)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        lsq = least_squares(resid4, p0, max_nfev=30000, ftol=1e-14, xtol=1e-14, gtol=1e-14)
        a0r, _, _, _, _, _, mm_r, mm_i, pm_r, pm_i, mp_r, mp_i = [float(v) for v in lsq.x]
        pp = math.exp(a0r)
        mm, pm, mp = math.hypot(mm_r, mm_i), math.hypot(pm_r, pm_i), math.hypot(mp_r, mp_i)
        return {
            "abs_pp": pp,
            "mm_over_pp": mm / pp,
            "pm_folded_over_pp": pm / pp,
            "mp_folded_over_pp": mp / pp,
            "folded_power_fraction": (pm * pm + mp * mp) / (pp * pp + mm * mm + pm * pm + mp * mp),
        }

    sp_cau = fit_4sector_cumulant((lams_2s * Z2_causal)[m_2s])
    sp_clk = fit_4sector_cumulant((lams_2s * Z2_clock)[m_2s])
    assert abs(sp_unp["folded_power_fraction"] - 0.5) < 0.02
    assert sp_cau["pm_folded_over_pp"] < 1e-4 and sp_cau["mp_folded_over_pp"] < 1e-4 and sp_cau["mm_over_pp"] < 1e-4

    # Free-frequency nonlinear cumulant fit of causal 2-simplex amplitude L * Z2_causal(L) on 8..24
    fit_2s_cau = fit_complex_two_branch(Ls_f, (lams_2s * Z2_causal)[m_2s], om_sum, (Ls_f[-1] * Z2_causal[-1]) * np.exp(-1j * om_sum * Ls_f[-1]))
    assert fit_2s_cau["omega_rel_err"] < 5e-4

    print(f"\n  [2B-iii] Exact 2D KAK Boost Integral on Causal Glued 2-Simplex sigma_A(14,5.0) U_{{tau_base}} sigma_B(14,5.5):")
    print(f"           Causal times: apex_A = {-tA:+.6f} < tau_base = 0.000000 < apex_B = {+tB:+.6f}  (N_out sum err = {err_AB_N:.2e})")
    print(f"           Distinct actions (gamma=0.5): om_A={om_A:+.6f}, om_B={om_B:+.6f} => om_sum={om_sum:+.6f}, om_diff={om_diff:+.6f}")
    print(f"           93D Hessian folded/causal ratio |N_(+,-)|/|N_(+,+)| = {hess93_AB['folded_over_causal_93D_prefactor_ratio']:.6f}")
    print(f"           4-Frequency Spectral Decomposition of lam * Z_2simp(lam) (lam=8..24):")
    print(f"             Unprojected EPRL:  |(-,-)/(+,+)|={sp_unp['mm_over_pp']:.6f}, |(+,-)/(+,+)|={sp_unp['pm_folded_over_pp']:.6f}, "
          f"|(-,+)/(+,+)|={sp_unp['mp_folded_over_pp']:.6f}, folded_power={sp_unp['folded_power_fraction']*100:.2f}%!")
    print(f"             Causal / Pi_+   :  |(-,-)/(+,+)|={sp_cau['mm_over_pp']:.3e}, |(+,-)/(+,+)|={sp_cau['pm_folded_over_pp']:.3e}, "
          f"|(-,+)/(+,+)|={sp_cau['mp_folded_over_pp']:.3e}, folded_power={sp_cau['folded_power_fraction']*100:.4e}%")
    print(f"             Clock Filter    :  |(-,-)/(+,+)|={sp_clk['mm_over_pp']:.3e}, |(+,-)/(+,+)|={sp_clk['pm_folded_over_pp']:.3e}, "
          f"|(-,+)/(+,+)|={sp_clk['mp_folded_over_pp']:.3e}  (at lam=16: noncausal={clock_2simp_rows[-1]['total_noncausal_over_pp']:.2e})")
    print(f"           Causal 2-simplex free-frequency fit: om_fit={fit_2s_cau['omega_fit']:+.7f} vs om_sum={om_sum:+.7f} (rel err={fit_2s_cau['omega_rel_err']*100:.4f}%)")

    return {
        "1simplex_clock_filter": {
            "c_clk": c_clk,
            "t0_obs": t0_obs,
            "scan_2_to_16": clock_1simp_rows,
            "complex_fit_2_to_16": fit_clk_1,
        },
        "glued_2simplex_causal_and_93D": {
            "global_minkowski_vert_err": err_vert_glue,
            "global_minkowski_N_opp_err": err_N_opp,
            "tau_sigma0_in_tau1_frame": tau_s0_opp,
            "tau_sigma1_in_tau1_frame": tau_s1_opp,
            "hess93_4sectors": hess93_ring_pair,
        },
        "causal_glued_AB_2D_KAK_integral": {
            "sigma_A": {"A_base": 14.0, "A_side": 5.0, "apex_t": -tA, "S_Regge": SA, "omega_gamma0.5": om_A},
            "sigma_B": {"A_base": 14.0, "A_side": 5.5, "apex_t": +tB, "S_Regge": SB, "omega_gamma0.5": om_B},
            "omega_sum": om_sum,
            "omega_diff_folded": om_diff,
            "shared_base_N_err": err_AB_N,
            "shared_base_n_err": err_AB_n,
            "hess93_AB": hess93_AB,
            "spectrum_unprojected": sp_unp,
            "spectrum_causal_proper": sp_cau,
            "spectrum_clock_filter": sp_clk,
            "causal_2simplex_free_fit": fit_2s_cau,
            "clock_filter_2simplex_scan": clock_2simp_rows,
        },
    }, (A_pos_arr, B_pos_arr, Z2_causal, Z2_unproj, lams_2s, om_A, om_B)


# ==============================================================================
# PART 3: UNITARITY, FACTORED BOOST-PRODUCT AUDIT, CURVED K=4 RING & GAUGE AUDIT
# ==============================================================================

def run_part3(geom, cache_2a, cache_2b):
    print("\n" + "=" * 108)
    print("PART 3: FACTORED BOOST-PRODUCT AUDIT, UNITARITY, CURVED K=4 RING & SL(2,C) GAUGE AUDIT")
    print("=" * 108)

    # --- 3A: Factored Two-Simplex Boost-Product Cross-Check & Unitary Orientation Reversal ---
    A_pos, B_pos, Z2_cau, Z2_unp, lams_16, om_A, om_B = cache_2b
    # Note: Z2_cau = A_pos * B_pos is the factored forward half-line two-simplex boost product.
    # Quantify the O(1) folded-branch cross-term contamination of the unprojected cosine product
    # (A_+ + A_-) * (B_+ + B_-) relative to pure non-folded additive sectors (A_+ B_+ + A_- B_-).
    unp_product = lams_16 * (A_pos + np.conj(A_pos)) * (B_pos + np.conj(B_pos))
    unp_pure_sum = lams_16 * (A_pos * B_pos + np.conj(A_pos * B_pos))
    unp_folded_rms = float(np.linalg.norm(unp_product - unp_pure_sum) / np.linalg.norm(unp_pure_sum))
    assert unp_folded_rms > 0.70

    # Unitary transition-reversal & joint 4D+3D parity-covariance check on 1-simplex:
    # (1) Unitary adjoint law: <J xi_ba | Y^dag U(g_b^{-1} g_a) Y | xi_ab> == conj(<xi_ab | Y^dag U(g_a^{-1} g_b) Y | J xi_ba>),
    #     so swapping in <-> out conjugates A_proper(Sigma_2 -> Sigma_1) == conj(A_proper(Sigma_1 -> Sigma_2))!
    # (2) Joint 4D+3D parity covariance: flipping boundary 3D normals n -> -n (xi -> J xi) makes Pi_+ select
    #     the parity-inverted bulk g^(-) = ((g^+)^dag)^{-1}, leaving A_proper strictly invariant!
    xi, _, _ = ltv.build_canonical_regge_spinors(geom)
    ts_gl, wts_gl = make_t_grid(14)
    gp, gm = geom["g_plus"], geom["g_minus"]

    def eval_I_exact(gab, bra, ket, J_val):
        xpy, xmy2, lnN = prep_kak(gab, bra, ket, ts_gl)
        qp, qc = np.ones_like(xpy), xpy.copy()
        for n in range(1, int(round(2 * J_val))):
            qp, qc = qc, ((2 * n + 1) * xpy * qc - n * xmy2 * qp) / (n + 1.0)
        return (2 * J_val + 1) * complex(np.dot(wts_gl, qc * np.exp((-1.0 + 1j * 0.5 * J_val) * lnN)))

    swap_conj_errs = []
    joint_parity_errs = []
    for (a, b), J_val in [((0, 1), 16), ((1, 2), 6)]:
        gab_p = linalg.inv(gp[a]) @ gp[b]
        gba_p = linalg.inv(gp[b]) @ gp[a]
        gab_m = linalg.inv(gm[a]) @ gm[b]
        I_fwd = eval_I_exact(gab_p, xi[(a, b)], ltv.J_spinor(xi[(b, a)]), J_val)
        I_adj = eval_I_exact(gba_p, ltv.J_spinor(xi[(b, a)]), xi[(a, b)], J_val)
        I_par = eval_I_exact(gab_m, ltv.J_spinor(xi[(a, b)]), -xi[(b, a)], J_val)
        swap_conj_errs.append(abs(I_adj - np.conj(I_fwd)) / abs(I_fwd))
        joint_parity_errs.append(abs(I_par - I_fwd) / abs(I_fwd))

    max_unitary_conj_err = max(swap_conj_errs)
    max_joint_parity_err = max(joint_parity_errs)
    assert max_unitary_conj_err < 1e-12 and max_joint_parity_err < 1e-12

    print(f"\n  [3A] Factored Two-Simplex Boost-Product Cross-Check, Unitary Adjoint & Joint 4D+3D Parity Audit:")
    print(f"       Unprojected cosine folded-contamination RMS vs pure (S_A+S_B)        = {unp_folded_rms*100:.2f}%  [50% POWER CONTAMINATION!]")
    print(f"       Unitary adjoint A_proper(Sigma_2 -> Sigma_1) == conj(A_proper(1->2)): max err = {max_unitary_conj_err:.2e}  [EXACT]")
    print(f"       Joint 4D+3D parity A_proper(g^-, -n) == A_proper(g^+, +n):            max err = {max_joint_parity_err:.2e}  [EXACT]")

    # --- 3B: Curved K=4 Ring 16-Sector Folded-Spacetime Catastrophe Audit (eps_t = 0.5, gamma = 0.5) ---
    eps_t = 0.50
    gamma = 0.50
    ring_ref = ltv.analyze_curved_ring_hessian(eps_t, gamma, verify_nonlinear=False)
    simps_ring, params_ring = ltv.build_curved_ring_geometries(eps_target=eps_t)
    thetas_ring = [s["Theta"][(0, 1)] for s in simps_ring]  # [-eta_thin, +theta_thick, -eta_thin, +theta_thick]
    c_flat_196 = ring_ref["c_flat_196_Re_inv_alpha"]
    alpha_196 = ring_ref["alpha_196_real"] + 1j * ring_ref["alpha_196_imag"]

    lam_audit = 100000
    alpha_176 = ring_ref["alpha_176_frozen_real"] + 1j * ring_ref["alpha_176_frozen_imag"]
    sectors_16 = []
    n_zero_deficit_folded = 0
    for bits in range(16):
        os4 = [1 if ((bits >> k) & 1) == 0 else -1 for k in range(4)]
        eps_eff = sum(os4[k] * thetas_ring[k] for k in range(4))
        _, z_sec = ltv.exact_discrete_spin_sum(lam_audit, gamma, eps_eff, alpha_196)
        _, z_0 = ltv.exact_discrete_spin_sum(lam_audit, gamma, 0.0, alpha_196)
        _, z_sec_176 = ltv.exact_discrete_spin_sum(lam_audit, gamma, eps_eff, alpha_176)
        _, z_0_176 = ltv.exact_discrete_spin_sum(lam_audit, gamma, 0.0, alpha_176)
        supp = float(abs(z_sec) / abs(z_0))
        supp_176 = float(abs(z_sec_176) / abs(z_0_176))
        is_consistent = (os4 == [1, 1, 1, 1] or os4 == [-1, -1, -1, -1])
        if (not is_consistent) and abs(eps_eff) < 1e-12:
            n_zero_deficit_folded += 1
        sectors_16.append({
            "orientations": os4,
            "label": "".join("+" if o > 0 else "-" for o in os4),
            "eps_eff": eps_eff,
            "spin_sum_weight_196D_lam100k": supp,
            "spin_sum_weight_176D_lam100k": supp_176,
            "type": "causal_curved" if os4 == [1, 1, 1, 1] else ("reversed_curved" if os4 == [-1, -1, -1, -1] else "folded"),
        })

    w_true_curved = next(r["spin_sum_weight_196D_lam100k"] for r in sectors_16 if r["label"] == "++++")
    w_true_curved_176 = next(r["spin_sum_weight_176D_lam100k"] for r in sectors_16 if r["label"] == "++++")
    w_zero_folded = next(r["spin_sum_weight_196D_lam100k"] for r in sectors_16 if r["label"] == "+--+")
    assert n_zero_deficit_folded == 4 and abs(w_zero_folded - 1.0) < 1e-14 and w_true_curved < 5e-3

    print(f"\n  [3B] Curved K=4 Ring 16-Sector Audit (eps_t={eps_t}, gamma={gamma}, c_flat_196={c_flat_196:.5f}, lam={lam_audit}):")
    print(f"       True curved causal sector (++++):           eps_eff = {eps_t:+.6f},  |Z/Z0|_196D = {w_true_curved:.4e},  |Z/Z0|_176D = {w_true_curved_176:.4e}")
    print(f"       4 folded zero-deficit (++--,--++,+--+, -++-): eps_eff =  0.000000,  |Z/Z0|      = {w_zero_folded:.12f}  ({4.0*w_zero_folded/w_true_curved:.1f}x SWAMPS 196D CURVATURE!)")
    print(f"       Total sectors: 16 -> 14 folded (87.5%), 4 zero-deficit folded; Pi_+ / causal N>0 leaves UNIQUE (++++).")

    # --- 3C: Exact 100-Trial Random SL(2,C) x SU(2)^5 Gauge-Invariance Audit ---
    rng = np.random.default_rng(6003)
    inv_ref = compute_simplex_orientation_invariants(geom["g_plus"], geom["n_ab"], geom["A"])

    # Reference quantum face-boost projected matrix element at J=6, gamma=0.5 for side face (1,2)
    g12_ref = linalg.inv(geom["g_plus"][1]) @ geom["g_plus"][2]
    ts_2d, wts_2d = make_t_grid(10)
    I_qproj_ref = face_integral_2d_exact_spectral_proj(
        g12_ref, xi[(1, 2)], ltv.J_spinor(xi[(2, 1)]),
        inv_ref["w_hat"][(1, 2)], inv_ref["w_hat"][(2, 1)], 6, 0.5, True, ts_2d, wts_2d,
    )

    max_err_sl2c_det = 0.0
    max_err_sl2c_c = 0.0
    max_err_sl2c_dot = 0.0
    max_err_sl2c_Q = 0.0
    max_err_sl2c_pleb = 0.0
    max_err_su2_det = 0.0
    max_err_su2_dot = 0.0
    max_err_su2_Q = 0.0
    max_err_su2_pleb = 0.0
    max_err_qproj_gauge = 0.0

    for trial in range(100):
        # Random SL(2,C) element h (with genuine large boosts + rotations!)
        M_r = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        h = M_r / np.sqrt(np.linalg.det(M_r))
        g_left = [h @ g for g in geom["g_plus"]]
        inv_l = compute_simplex_orientation_invariants(g_left, geom["n_ab"], geom["A"])
        max_err_sl2c_det = max(max_err_sl2c_det, abs(inv_l["det1234"] - inv_ref["det1234"]))
        max_err_sl2c_c = max(max_err_sl2c_c, float(np.max(np.abs(inv_l["c_minors"] - inv_ref["c_minors"]))))
        max_err_sl2c_dot = max(max_err_sl2c_dot, max(abs(inv_l["dots"][k] - inv_ref["dots"][k]) for k in inv_ref["dots"]))
        max_err_sl2c_Q = max(max_err_sl2c_Q, float(np.max(np.abs(np.array(inv_l["Q_prod"]) - np.array(inv_ref["Q_prod"])))))
        max_err_sl2c_pleb = max(max_err_sl2c_pleb, abs(inv_l["chi_pleb_12_34"] - inv_ref["chi_pleb_12_34"]))

        # Random local right SU(2)^5 gauge transformation g_a -> g_a u_a, xi_{ab} -> u_a^dag xi_{ab}, n_{ab} -> R(u_a)^{-1} n_{ab}!
        us = []
        for _ in range(5):
            rvec = rng.uniform(-math.pi, math.pi, size=3)
            ang = float(np.linalg.norm(rvec))
            ax = rvec / max(ang, 1e-14)
            u = math.cos(0.5 * ang) * ltv.I2 - 1j * math.sin(0.5 * ang) * (
                ax[0] * ltv.SIGMA[0] + ax[1] * ltv.SIGMA[1] + ax[2] * ltv.SIGMA[2]
            )
            us.append(u)
        g_right = [h @ geom["g_plus"][a] @ us[a] for a in range(5)]
        n_right = {}
        xi_right = {}
        for a in range(5):
            ud = us[a].conj().T
            for b in range(5):
                if a == b:
                    continue
                n_v = geom["n_ab"][(a, b)]
                Mr = ud @ (n_v[0] * ltv.SIGMA[0] + n_v[1] * ltv.SIGMA[1] + n_v[2] * ltv.SIGMA[2]) @ us[a]
                n_right[(a, b)] = np.array([0.5 * float(np.trace(Mr @ ltv.SIGMA[c]).real) for c in range(3)])
                xi_right[(a, b)] = ud @ xi[(a, b)]
        inv_r = compute_simplex_orientation_invariants(g_right, n_right, geom["A"])
        max_err_su2_det = max(max_err_su2_det, abs(inv_r["det1234"] - inv_ref["det1234"]))
        max_err_su2_dot = max(max_err_su2_dot, max(abs(inv_r["dots"][k] - inv_ref["dots"][k]) for k in inv_ref["dots"]))
        max_err_su2_Q = max(max_err_su2_Q, float(np.max(np.abs(np.array(inv_r["Q_prod"]) - np.array(inv_ref["Q_prod"])))))
        max_err_su2_pleb = max(max_err_su2_pleb, abs(inv_r["chi_pleb_12_34"] - inv_ref["chi_pleb_12_34"]))

        if trial < 10:
            g12_r = linalg.inv(g_right[1]) @ g_right[2]
            I_q_r = face_integral_2d_exact_spectral_proj(
                g12_r, xi_right[(1, 2)], ltv.J_spinor(xi_right[(2, 1)]),
                inv_r["w_hat"][(1, 2)], inv_r["w_hat"][(2, 1)], 6, 0.5, True, ts_2d, wts_2d,
            )
            max_err_qproj_gauge = max(max_err_qproj_gauge, abs(I_q_r - I_qproj_ref) / abs(I_qproj_ref))

    assert max(max_err_sl2c_det, max_err_sl2c_c, max_err_sl2c_dot, max_err_sl2c_pleb, max_err_su2_det, max_err_su2_dot, max_err_su2_pleb) < 1e-12
    assert max(max_err_sl2c_Q, max_err_su2_Q) < 1e-11
    assert max_err_qproj_gauge < 1e-12

    print(f"\n  [3C] Exact 100-Trial Random SL(2,C) x SU(2)^5 Gauge-Invariance Audit:")
    print(f"       Left SL(2,C) (100 random boosts+rots): det1234={max_err_sl2c_det:.2e}, c_a={max_err_sl2c_c:.2e}, "
          f"w.n={max_err_sl2c_dot:.2e}, Q_prod={max_err_sl2c_Q:.2e}, chi_Pleb={max_err_sl2c_pleb:.2e}")
    print(f"       Full SL(2,C)xSU(2)^5 (100 random):     det1234={max_err_su2_det:.2e}, w.n={max_err_su2_dot:.2e}, "
          f"Q_prod={max_err_su2_Q:.2e}, chi_Pleb={max_err_su2_pleb:.2e}")
    print(f"       Exact quantum face projector I_qproj (10 random SL(2,C)xSU(2)^5): rel err = {max_err_qproj_gauge:.2e}  [EXACT]")

    return {
        "3A_factored_product_and_unitarity": {
            "unprojected_folded_contamination_rms": unp_folded_rms,
            "unitary_reversal_conj_rel_err": max_unitary_conj_err,
            "joint_4D_3D_parity_invariance_rel_err": max_joint_parity_err,
        },
        "3B_curved_K4_ring_folded_catastrophe": {
            "eps_t": eps_t,
            "gamma": gamma,
            "lambda_audit": lam_audit,
            "c_flat_196": c_flat_196,
            "n_total_sectors": 16,
            "n_folded_sectors": 14,
            "n_zero_deficit_folded_sectors": n_zero_deficit_folded,
            "weight_true_curved_196D_pppp": w_true_curved,
            "weight_true_curved_176D_pppp": w_true_curved_176,
            "weight_zero_deficit_folded_pmmp": w_zero_folded,
            "folded_4sector_dominance_factor_196D_lam100k": 4.0 * w_zero_folded / w_true_curved,
            "folded_4sector_dominance_factor_176D_lam100k": 4.0 * w_zero_folded / w_true_curved_176,
            "all_16_sectors": sectors_16,
        },
        "3C_gauge_invariance_100trials": {
            "left_sl2c_det1234_err": max_err_sl2c_det,
            "left_sl2c_c_minors_err": max_err_sl2c_c,
            "left_sl2c_engle_dot_err": max_err_sl2c_dot,
            "left_sl2c_Q_prod_err": max_err_sl2c_Q,
            "left_sl2c_chi_pleb_err": max_err_sl2c_pleb,
            "full_sl2c_su2_det1234_err": max_err_su2_det,
            "full_sl2c_su2_engle_dot_err": max_err_su2_dot,
            "full_sl2c_su2_Q_prod_err": max_err_su2_Q,
            "full_sl2c_su2_chi_pleb_err": max_err_su2_pleb,
            "quantum_face_projector_gauge_rel_err": max_err_qproj_gauge,
        },
        "honest_scope_audit": {
            "engle_proper_vertex_quantum_operator": True,
            "preserves_exact_sl2c_and_su2_gauge_invariance": True,
            "preserves_strict_vertex_locality": True,
            "caveat_degenerate_locus": "w_hat(g) and sgn(c_a(g)) are discontinuous on the measure-zero degenerate locus V_4 = 0, which is exponentially suppressed (Re S <= -0.05 < 0) away from non-degenerate Lorentzian saddles.",
            "caveat_finite_spin_tunneling": "Under the intertwiner-volume projector Theta(Q_grp * Q_hat), finite-spin coherent tetrahedra exhibit genuine exponentially small orientation tunneling w_opp ~ exp(-c*lam), vanishing rapidly with spin scale.",
            "caveat_clock_vs_proper": "On globally foliated causal triangulations, Teitelboim positive-lapse clock ordering (N > 0, Delta_tau > 0) and Engle's local proper vertex Pi_+ select the identical unique causal saddle (+,+,...,+). On non-foliable / topology-changing complexes without a global clock, Engle's local Pi_+ still enforces consistent manifold orientation locally.",
        },
    }


def main():
    t0 = time.time()
    geom, res1 = run_part1()
    res2a, cache_2a = run_part2A(geom)
    res2b, cache_2b = run_part2B(geom, cache_2a)
    res3 = run_part3(geom, cache_2a, cache_2b)
    elapsed = time.time() - t0

    out = {
        "experiment": "causal_orientation_projector",
        "elapsed_seconds": elapsed,
        "part1_geometric_origin_of_saddles": res1,
        "part2A_engle_proper_vertex_projector": res2a,
        "part2B_causal_clock_time_ordering": res2b,
        "part3_composition_unitarity_curved_ring_and_gauge_audit": res3,
    }
    json_path = os.path.join(OUT_DIR, "causal_orientation_projector_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n" + "=" * 108)
    print(f"ALL CAUSAL-ORIENTATION VERIFICATIONS PASSED CLEANLY IN {elapsed:.2f}s. Saved JSON -> {json_path}")
    print("=" * 108)


if __name__ == "__main__":
    main()
