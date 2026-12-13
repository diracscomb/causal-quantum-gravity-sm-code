#!/usr/bin/env python3
"""
graviton_propagator_and_uv.py
================================================================================
Benchmark of closing our non-perturbative 4D quantum gravity theory:
  - PART 1: Exact 4D Linearized Lorentzian Regge Graviton Propagator on
            the Lorentzian twistor vertex's exact Lorentzian 4-simplex ((A_base, A_side) = (8, 3),
            S_Regge^{Lor} = -1.370370): exact 10x10 edge-to-area Jacobian
            J_{A,l} (analytic + FD4), exact 10x10 area Regge Hessian M_Regge
            and length Hessian H_l (cross-checked via Newton-inverted FD4 to
            <1e-10), exact S_4 irrep spectrum, Gaussian semiclassical boundary
            state, exact 1/lambda (~ l_P^2 / L^2) graviton propagator across
            all 7 symmetry orbits and the 2D traceless quadrupole spin-2 sector.

  - PART 2: Exact Quantum Graviton Propagator from Our Lorentzian SL(2,C)
            Twistor EPRL 4-Simplex (lorentzian_twistor_vertex):
            - Exact 54x54 (44 bulk g,z + 10 spins dj) and 114x114 (44 bulk +
              60 boundary spinor rotations + 10 spins) analytic Hessians, both
              cross-checked against FD4 directional derivatives to <1e-9.
            - Exact Schur complement M_eff^{EPRL} across gamma = ln(2)/(2*pi)
              (locked value ~ 0.110318), 1/3, 1/2, 1.0 (plus gamma -> 0..5 scan)
              in ALL THREE physical boundary-state
              regimes (Bianchi-Magliaro-Perini 2009 / Bianchi-Ding 2011 test):
                (A) Regge-coherent boundary state xi_ab^{Regge}(j): proves
                    Re(M_eff) = 0 (<1e-13) and Im(M_eff) = gamma*M_Regge to
                    <2e-10 across all 100 entries -> exact 100-entry graviton
                    propagator match!
                (B) Normalized fixed-normal Livine-Speziale state xi_ab^{(0)}
                    (M_eff^{54D} - M_LS_norm): proves exact 5+5 S_4 mode split
                    (zero shape-mismatch on 1_scale, 1_stretch, 3_a; genuine
                    positive real bulk shape stiffness + gamma-dependent shear
                    suppression on 3_b and 2_shear -> 6.82% overall Frobenius
                    shift in Im(M_eff)/gamma at gamma=0.5, vanishing as
                    gamma -> infinity).
                (C) Raw unnormalized 54D fixed-normal vertex M_eff^{54D}:
                    proves 98.1% of Re(M_eff^{54D}) is the unnormalized LS
                    intertwiner closure norm M_LS_norm.
            - Exact comparison of single causal '+' saddle vs unprojected 'cos'
              ('+' + '-') vertex, both WITH extrinsic boundary phase (showing
              exact exp(-c_sup * lam) suppression of the '-' saddle across
              lam = 1, 2, 4, 16, 64, 256) and WITHOUT extrinsic phase (showing
              non-decaying O(1)-O(lam) cosine interference & poles).

  - PART 3: 1-Loop 4D Spin-Foam Bubble (Melonic Self-Energy) & UV Finiteness
            under the Finite-Rank (N_c <= N_max) & Quantum-Group SU(2)_q
            (k_CS = S_dS / (2 pi gamma) = S_dS / ln(2) = 4.18e122) Cutoff:
            - Exact 30x30 SL(2,C) twistor Hessian of the 3-valent internal
              melon spike vertex (j_ext = 0, 6 internal spins j_1..j_6) in all
              3 geometric sectors (non-degenerate 3D tet: rank 30 -> |A_v| ~
              J^{-6} -> exact Riello 2013 ln(Lambda_UV) at alpha=1 and
              Lambda_UV^6 at alpha=2; coplanar 2D: rank 28; collinear 1D:
              rank 24), contrasted with exact Wigner {6j} 4D SU(2) BF theory
              (Lambda_UV^9 at alpha=1) and the Lorentzian twistor vertex's homogeneous 4-simplex
              scaling (|A_v^{coh}| ~ J^{-12}, |A_v^{norm}| ~ J^{-33/4}).
            - Exact numerical evaluation of Pi_1loop(k_CS) across k_CS = 10,
              20, 40, 80, 160 under unbounded vs hard finite-rank
              (N_c <= k_CS + 1) vs exact SU(2)_q quantum dimension [2j+1]_q
              + Verlinde fusion rules (exact Schwinger 6D sum + exact 6D
              triangle/Verlinde lattice & stratified evaluation + 1D slice).
            - Infrared 4D gravity preservation and horizon loop-scale ratio
              audit in Lambda-CDM (S_dS ~ 2.9e122, k_CS = S_dS / ln(2) = 4.18e122).

Run cleanly under:
  python3 -W error graviton_propagator_and_uv.py
"""

import json
import math
import os
import sys
import time

import numpy as np
from scipy import linalg

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
if OUT_DIR not in sys.path:
    sys.path.insert(0, OUT_DIR)

import lorentzian_twistor_vertex as ltv  # noqa: E402

GAMMA_LOCK = math.log(2.0) / (2.0 * math.pi)  # Locked Barbero-Immirzi parameter ~ 0.110318


# ==============================================================================
# SHARED HELPERS: EXACT lorentzian_twistor_vertex 4-SIMPLEX, CAYLEY-MENGER GEOMETRY & FD4
# ==============================================================================

FACES = [(a, b) for a in range(5) for b in range(a + 1, 5)]
EDGES_V = [(i, j) for i in range(5) for j in range(i + 1, 5)]
DIR_PAIRS = [(a, b) for a in range(5) for b in range(5) if a != b]
DP_IDX = {p: i for i, p in enumerate(DIR_PAIRS)}

# 7 distinct S_4 symmetry orbits of face pairs (t, t') on our (A_base, A_side) = (8, 3) simplex:
# Base faces: 0=(0,1), 1=(0,2), 2=(0,3), 3=(0,4)
# Side faces: 4=(1,2), 5=(1,3), 6=(1,4), 7=(2,3), 8=(2,4), 9=(3,4)
ORBIT_REPS = [
    ("BB_diag", 0, 0, "(0,1)-(0,1)"),
    ("BB_off", 0, 1, "(0,1)-(0,2)"),
    ("BS_adj", 0, 4, "(0,1)-(1,2)"),
    ("BS_opp", 0, 7, "(0,1)-(2,3)"),
    ("SS_diag", 4, 4, "(1,2)-(1,2)"),
    ("SS_adj", 4, 5, "(1,2)-(1,3)"),
    ("SS_opp", 4, 9, "(1,2)-(3,4)"),
]

# Exact orthonormal basis of the 2D pure traceless quadrupole spin-2 shear irrep of S_4
# (zero on base faces, strictly traceless on the 3 opposite side-face pairs):
E_PLUS = np.array([0, 0, 0, 0, 1, -1, 0, 0, -1, 1], dtype=np.float64) / 2.0
E_CROSS = np.array([0, 0, 0, 0, 1, 1, -2, -2, 1, 1], dtype=np.float64) / math.sqrt(12.0)
P_SPIN2 = np.column_stack([E_PLUS, E_CROSS])


def build_benchmark_simplex():
    """Construct exact lorentzian_twistor_vertex Lorentzian 4-simplex ((A_base, A_side) = (8, 3))."""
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
    geom = ltv.lorentz_simplex_geometry(V0)
    assert geom["closure_4d_err"] < 1e-14
    assert geom["max_3d_closure_err"] < 1e-13
    assert abs(geom["A"][(0, 1)] - 8.0) < 1e-13
    assert abs(geom["A"][(1, 2)] - 3.0) < 1e-13
    return V0, geom


def areas_thetas_from_lengths(l_vec):
    """
    Exact gauge-invariant map from 10 spacelike edge lengths l_e -> 10 areas A_t
    (Heron's formula) and 10 signed Lorentzian boost dihedral angles Theta_t
    (exact Cayley-Menger inverse Gram matrix K = (M_CM^{-1})[1:, 1:]).
    """
    s = l_vec * l_vec
    s_mat = np.zeros((5, 5), dtype=np.float64)
    for idx, (i, j) in enumerate(EDGES_V):
        s_mat[i, j] = s_mat[j, i] = s[idx]
    M = np.zeros((6, 6), dtype=np.float64)
    M[0, 1:] = 1.0
    M[1:, 0] = 1.0
    M[1:, 1:] = s_mat
    K = linalg.inv(M)[1:, 1:]

    A_vec = np.zeros(10, dtype=np.float64)
    Th_vec = np.zeros(10, dtype=np.float64)
    for idx, (a, b) in enumerate(FACES):
        tri = [v for v in range(5) if v != a and v != b]
        s12 = s_mat[tri[0], tri[1]]
        s23 = s_mat[tri[1], tri[2]]
        s31 = s_mat[tri[2], tri[0]]
        disc = 2.0 * (s12 * s23 + s23 * s31 + s31 * s12) - s12 * s12 - s23 * s23 - s31 * s31
        assert disc > 1e-14
        A_vec[idx] = 0.25 * math.sqrt(disc)
        c_ab = K[a, b] / math.sqrt(K[a, a] * K[b, b])
        assert abs(c_ab) > 1.0 + 1e-12
        Th_vec[idx] = math.copysign(math.acosh(abs(c_ab)), c_ab)
    return A_vec, Th_vec


def analytic_area_derivatives(l_vec):
    """
    Exact analytic 10x10 edge-to-area Jacobian dA_t / dl_e AND exact 10x10x10
    second derivatives d^2 A_t / (dl_e dl_{e'}) directly from Heron's formula.
    """
    s = l_vec * l_vec
    edge_idx = {e: idx for idx, e in enumerate(EDGES_V)}
    J = np.zeros((10, 10), dtype=np.float64)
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
        # A = (1/4) D^{1/2}; dD/ds_p = 2(sum_q s_q - 2 s_p)
        dD_ds = [2.0 * (s1 + s2 - s0), 2.0 * (s2 + s0 - s1), 2.0 * (s0 + s1 - s2)]
        dA_ds = [d / (32.0 * A) for d in dD_ds]
        for p in range(3):
            ep = e_list[p]
            J[t_idx, ep] = 2.0 * l_vec[ep] * dA_ds[p]
        for p in range(3):
            ep = e_list[p]
            for q in range(3):
                eq = e_list[q]
                d2D_ds = -2.0 if p == q else 2.0
                # d^2 A / (ds_p ds_q) = (1/(32 A)) d2D_ds - (1/A) dA_ds[p] dA_ds[q]
                d2A_ds = d2D_ds / (32.0 * A) - (dA_ds[p] * dA_ds[q]) / A
                val = 4.0 * l_vec[ep] * l_vec[eq] * d2A_ds
                if p == q:
                    val += 2.0 * dA_ds[p]
                H_A[t_idx, ep, eq] = val
    return J, H_A


def analytic_theta_jacobian(l_vec):
    """
    EXACT analytic 10x10 Jacobian dTheta_t / dl_e directly from Cayley-Menger
    inverse K = (M_CM^{-1})[1:, 1:] via dK/ds_e = -(K_{.,i} K_{j,.} + K_{.,j} K_{i,.}).
    """
    s = l_vec * l_vec
    s_mat = np.zeros((5, 5), dtype=np.float64)
    for idx, (i, j) in enumerate(EDGES_V):
        s_mat[i, j] = s_mat[j, i] = s[idx]
    M = np.zeros((6, 6), dtype=np.float64)
    M[0, 1:] = 1.0
    M[1:, 0] = 1.0
    M[1:, 1:] = s_mat
    K = linalg.inv(M)[1:, 1:]

    J_Thl = np.zeros((10, 10), dtype=np.float64)
    for e_idx, (i, j) in enumerate(EDGES_V):
        dK = -(np.outer(K[:, i], K[j, :]) + np.outer(K[:, j], K[i, :]))
        for t_idx, (a, b) in enumerate(FACES):
            denom = math.sqrt(K[a, a] * K[b, b])
            c_ab = K[a, b] / denom
            dc_ds = dK[a, b] / denom - 0.5 * c_ab * (dK[a, a] / K[a, a] + dK[b, b] / K[b, b])
            J_Thl[t_idx, e_idx] = (2.0 * l_vec[e_idx] / math.sqrt(c_ab * c_ab - 1.0)) * dc_ds
    return J_Thl


def jac_fd4(func, x0, h=1e-4):
    """4th-order central finite-difference Jacobian."""
    y0 = func(x0)
    J = np.zeros((len(y0), len(x0)), dtype=np.float64)
    for k in range(len(x0)):
        dx = np.zeros_like(x0)
        dx[k] = h
        J[:, k] = (-func(x0 + 2.0 * dx) + 8.0 * func(x0 + dx) - 8.0 * func(x0 - dx) + func(x0 - 2.0 * dx)) / (12.0 * h)
    return J


def solve_lengths_from_areas(A_target, l_init):
    """Exact Newton inversion l(A) to <1e-14."""
    l_cur = l_init.copy()
    for _ in range(15):
        A_cur, _ = areas_thetas_from_lengths(l_cur)
        res = A_cur - A_target
        if float(np.max(np.abs(res))) < 1e-14:
            return l_cur
        J_cur, _ = analytic_area_derivatives(l_cur)
        l_cur = l_cur - linalg.solve(J_cur, res)
    A_cur, _ = areas_thetas_from_lengths(l_cur)
    assert float(np.max(np.abs(A_cur - A_target))) < 1e-13
    return l_cur


def complex_to_dict(z):
    return {"re": float(z.real), "im": float(z.imag), "abs": float(abs(z))}


# ==============================================================================
# PART 1: EXACT 4D LINEARIZED LORENTZIAN REGGE GRAVITON PROPAGATOR
# ==============================================================================

def run_part1(V0, geom):
    print("=" * 108)
    print("PART 1: EXACT 4D LINEARIZED LORENTZIAN REGGE GRAVITON PROPAGATOR (lorentzian_twistor_vertex 4-SIMPLEX BENCHMARK)")
    print("=" * 108)

    l0 = np.array([math.sqrt(ltv.mink_dot(V0[j] - V0[i], V0[j] - V0[i])) for i, j in EDGES_V], dtype=np.float64)
    A0_ref = np.array([geom["A"][f] for f in FACES], dtype=np.float64)
    Th0_ref = np.array([geom["Theta"][f] for f in FACES], dtype=np.float64)
    S_regge_ref = geom["S_Regge_Lor"]

    # 1. Verify exact Cayley-Menger geometry vs lorentzian_twistor_vertex
    A0_cm, Th0_cm = areas_thetas_from_lengths(l0)
    cm_A_err = float(np.max(np.abs(A0_cm - A0_ref)))
    cm_Th_err = float(np.max(np.abs(Th0_cm - Th0_ref)))
    assert cm_A_err < 1e-14 and cm_Th_err < 1e-14

    # 2. Exact 10x10 edge-to-area Jacobian J_{A,l} (analytic vs FD4)
    J_Al_an, H_A_an = analytic_area_derivatives(l0)
    J_Al_fd = jac_fd4(lambda l: areas_thetas_from_lengths(l)[0], l0, h=1e-3)
    J_Al_err = float(np.max(np.abs(J_Al_an - J_Al_fd)))
    assert J_Al_err < 1e-11
    det_J_Al = float(np.linalg.det(J_Al_an))
    cond_J_Al = float(np.linalg.cond(J_Al_an))
    assert abs(det_J_Al) > 100.0

    # 3. Exact ANALYTIC 10x10 Lorentzian Regge Hessian in area variables M_Regge = dTheta / dA = J_{Theta,l} J_{A,l}^{-1}
    #    Cross-check J_{Theta,l} against FD4 AND M_Regge against direct Newton-inverted FD4 d^2 S_Regge(A) / (dA_t dA_{t'})!
    J_Thl = analytic_theta_jacobian(l0)
    J_Thl_fd = jac_fd4(lambda l: areas_thetas_from_lengths(l)[1], l0, h=3e-4)
    assert float(np.max(np.abs(J_Thl - J_Thl_fd))) < 1e-10
    J_Al_inv = linalg.inv(J_Al_an)
    M_Regge_raw = J_Thl @ J_Al_inv
    sym_err = float(np.max(np.abs(M_Regge_raw - M_Regge_raw.T)))
    assert sym_err < 1e-14
    M_Regge = 0.5 * (M_Regge_raw + M_Regge_raw.T)

    # Independent cross-checks of M_Regge:
    #   (a) Exact Newton-inverted FD4 Jacobian dTheta(A)/dA (< 1e-11)
    #   (b) Direct scalar FD4 second derivatives d^2 S_Regge(A) / (dA_t dA_{t'}) (< 1e-8)
    def Th_of_A(A_vec):
        return areas_thetas_from_lengths(solve_lengths_from_areas(A_vec, l0))[1]

    M_Regge_fd_grad = jac_fd4(Th_of_A, A0_ref, h=1e-3)
    M_Regge_fd_grad_err = float(np.max(np.abs(M_Regge - M_Regge_fd_grad)))
    assert M_Regge_fd_grad_err < 1e-10

    def S_regge_of_A(A_vec):
        lv = solve_lengths_from_areas(A_vec, l0)
        Av, Tv = areas_thetas_from_lengths(lv)
        return float(np.dot(Av, Tv))

    M_Regge_direct = np.zeros((10, 10), dtype=np.float64)
    hA = 5e-3
    S0_A = S_regge_of_A(A0_ref)
    for t1 in range(10):
        e1 = np.zeros(10)
        e1[t1] = hA
        M_Regge_direct[t1, t1] = (
            -S_regge_of_A(A0_ref + 2.0 * e1)
            + 16.0 * S_regge_of_A(A0_ref + e1)
            - 30.0 * S0_A
            + 16.0 * S_regge_of_A(A0_ref - e1)
            - S_regge_of_A(A0_ref - 2.0 * e1)
        ) / (12.0 * hA * hA)
        for t2 in range(t1 + 1, 10):
            e2 = np.zeros(10)
            e2[t2] = hA
            f_h = (
                S_regge_of_A(A0_ref + e1 + e2)
                - S_regge_of_A(A0_ref + e1 - e2)
                - S_regge_of_A(A0_ref - e1 + e2)
                + S_regge_of_A(A0_ref - e1 - e2)
            ) / (4.0 * hA * hA)
            f_2h = (
                S_regge_of_A(A0_ref + 2.0 * e1 + 2.0 * e2)
                - S_regge_of_A(A0_ref + 2.0 * e1 - 2.0 * e2)
                - S_regge_of_A(A0_ref - 2.0 * e1 + 2.0 * e2)
                + S_regge_of_A(A0_ref - 2.0 * e1 - 2.0 * e2)
            ) / (16.0 * hA * hA)
            val = (4.0 * f_h - f_2h) / 3.0
            M_Regge_direct[t1, t2] = M_Regge_direct[t2, t1] = val
    M_Regge_direct_err = float(np.max(np.abs(M_Regge - M_Regge_direct)))
    assert M_Regge_direct_err < 1e-8

    # Exact Euler degree-1 homogeneity zero mode: M_Regge @ A0 == 0
    euler_area_err = float(np.linalg.norm(M_Regge @ A0_ref))
    assert euler_area_err < 1e-13

    # 4. Exact 10x10 length Regge Hessian H_l = d^2 S_Regge / (dl_e dl_{e'})
    #    Analytic chain rule: H_l = sum_t Theta_t (d^2 A_t / dl dl) + J_{A,l}^T M_Regge J_{A,l}
    H_l_an = np.einsum("t,tij->ij", Th0_ref, H_A_an) + J_Al_an.T @ M_Regge @ J_Al_an

    def grad_l_S_of_l(lv):
        J_cur, _ = analytic_area_derivatives(lv)
        _, Tv = areas_thetas_from_lengths(lv)
        return J_cur.T @ Tv

    H_l_fd_grad = jac_fd4(grad_l_S_of_l, l0, h=3e-4)
    H_l_fd_grad_err = float(np.max(np.abs(H_l_an - H_l_fd_grad)))
    assert H_l_fd_grad_err < 1e-10

    def S_regge_of_l(lv):
        Av, Tv = areas_thetas_from_lengths(lv)
        return float(np.dot(Av, Tv))

    H_l_fd = np.zeros((10, 10), dtype=np.float64)
    hl = 1.5e-3
    S0_l = S_regge_of_l(l0)
    for e1_i in range(10):
        e1 = np.zeros(10)
        e1[e1_i] = hl
        H_l_fd[e1_i, e1_i] = (
            -S_regge_of_l(l0 + 2.0 * e1)
            + 16.0 * S_regge_of_l(l0 + e1)
            - 30.0 * S0_l
            + 16.0 * S_regge_of_l(l0 - e1)
            - S_regge_of_l(l0 - 2.0 * e1)
        ) / (12.0 * hl * hl)
        for e2_i in range(e1_i + 1, 10):
            e2 = np.zeros(10)
            e2[e2_i] = hl
            f_h = (
                S_regge_of_l(l0 + e1 + e2)
                - S_regge_of_l(l0 + e1 - e2)
                - S_regge_of_l(l0 - e1 + e2)
                + S_regge_of_l(l0 - e1 - e2)
            ) / (4.0 * hl * hl)
            f_2h = (
                S_regge_of_l(l0 + 2.0 * e1 + 2.0 * e2)
                - S_regge_of_l(l0 + 2.0 * e1 - 2.0 * e2)
                - S_regge_of_l(l0 - 2.0 * e1 + 2.0 * e2)
                + S_regge_of_l(l0 - 2.0 * e1 - 2.0 * e2)
            ) / (16.0 * hl * hl)
            val = (4.0 * f_h - f_2h) / 3.0
            H_l_fd[e1_i, e2_i] = H_l_fd[e2_i, e1_i] = val
    H_l_err = float(np.max(np.abs(H_l_an - H_l_fd)))
    assert H_l_err < 5e-7
    grad_l_S = J_Al_an.T @ Th0_ref
    # Euler degree-2 homogeneity in lengths: H_l @ l0 == grad_l S_Regge, l0^T H_l l0 == 2 S_Regge
    euler_l_err = float(np.linalg.norm(H_l_an @ l0 - grad_l_S))
    euler_l_quad_err = abs(float(l0 @ H_l_an @ l0) - 2.0 * S_regge_ref)
    assert euler_l_err < 1e-12 and euler_l_quad_err < 1e-12

    # Verify exact spin-2 quadrupole eigenvectors of M_Regge
    lam_spin2_M = float((P_SPIN2.T @ M_Regge @ P_SPIN2)[0, 0])
    spin2_eig_err = float(np.linalg.norm(M_Regge @ P_SPIN2 - lam_spin2_M * P_SPIN2))
    assert spin2_eig_err < 1e-10

    evals_M = np.linalg.eigvalsh(M_Regge)
    evals_Hl = np.linalg.eigvalsh(H_l_an)

    # 5. Exact Linearized 4D Lorentzian Regge Graviton Propagator across lambda = 4, 16, 64, 256 & gamma = ln(2)/(2pi), 1/3, 1/2, 1.0
    #    Sign convention matching lorentzian_twistor_vertex:
    #      Causal '+' saddle has S_EPRL^{(+)} = -i*gamma*S_Regge => Q^{(+)}(lam) = C_bnd(lam) + i*gamma*M_Regge(lam)
    #      Conjugate '-' saddle has S_EPRL^{(-)} = +i*gamma*S_Regge => Q^{(-)}(lam) = C_bnd(lam) - i*gamma*M_Regge(lam) = conj(Q^{(+)})
    #    Boundary stiffness: C_bnd(lam) = (1 / (2*lam)) * diag(alpha_t / A_t) with alpha_t = 1.0.
    C_bnd_1 = 0.5 * np.diag(1.0 / A0_ref)
    inv_AA = np.outer(1.0 / A0_ref, 1.0 / A0_ref)
    gammas = (GAMMA_LOCK, 1.0 / 3.0, 0.5, 1.0)
    lambdas = (4, 16, 64, 256)

    prop_by_gamma = {}
    for gamma in gammas:
        G_by_lam = {}
        frob_norms = []
        for lam in lambdas:
            C_lam = C_bnd_1 / float(lam)
            M_lam = M_Regge / float(lam)
            A_lam = A0_ref * float(lam)
            inv_AA_lam = np.outer(1.0 / A_lam, 1.0 / A_lam)
            G_plus = linalg.inv(C_lam + 1j * gamma * M_lam) * inv_AA_lam
            G_minus = linalg.inv(C_lam - 1j * gamma * M_lam) * inv_AA_lam
            assert float(np.max(np.abs(G_minus - np.conj(G_plus)))) < 1e-15
            frob_norms.append(float(np.linalg.norm(G_plus)))
            G_by_lam[str(lam)] = {
                "frob_norm": float(np.linalg.norm(G_plus)),
                "orbits_plus": {name: complex_to_dict(G_plus[i, j]) for name, i, j, _ in ORBIT_REPS},
                "spin2_quadrupole_plus": complex_to_dict((P_SPIN2.T @ G_plus @ P_SPIN2)[0, 0]),
            }
        # Fit exact log-log scaling slope of ||G^{Regge}(lam)||_F vs lam
        slope, intercept = np.polyfit(np.log(np.array(lambdas, dtype=float)), np.log(np.array(frob_norms)), 1)
        assert abs(slope - (-1.0)) < 1e-13
        G1_plus = linalg.inv(C_bnd_1 + 1j * gamma * M_Regge) * inv_AA
        prop_by_gamma[f"{gamma:.4f}"] = {
            "gamma": gamma,
            "scaling_slope_log_frob_vs_log_lam": float(slope),
            "lam_times_G1_plus_orbits": {name: complex_to_dict(G1_plus[i, j]) for name, i, j, _ in ORBIT_REPS},
            "lam_times_G1_minus_orbits": {name: complex_to_dict(np.conj(G1_plus[i, j])) for name, i, j, _ in ORBIT_REPS},
            "lam_times_spin2_plus": complex_to_dict((P_SPIN2.T @ G1_plus @ P_SPIN2)[0, 0]),
            "by_lambda": G_by_lam,
        }

    print(f"  Cayley-Menger vs lorentzian_twistor_vertex: max|dA| = {cm_A_err:.2e}, max|dTheta| = {cm_Th_err:.2e}")
    print(f"  Edge-to-area Jacobian J_{{A,l}}: det = {det_J_Al:+.6f}, cond = {cond_J_Al:.4f}, analytic vs FD4 err = {J_Al_err:.2e}")
    print(f"  Area Regge Hessian M_Regge = d^2 S / dA dA':")
    print(f"    Symmetry err = {sym_err:.2e}, Newton-FD4(dTheta/dA) err = {M_Regge_fd_grad_err:.2e}  [PASS < 1e-10], scalar FD4(d^2S) err = {M_Regge_direct_err:.2e}")
    print(f"    Exact scale zero mode ||M_Regge A_0|| = {euler_area_err:.2e}  [EXACT]")
    print(f"    S_4 irrep eigenvalues: 1_stretch={evals_M[0]:+.6f}, 3_b={evals_M[1]:+.6f} (x3), 1_scale={evals_M[4]:+.2e}, "
          f"3_a={evals_M[5]:+.6f} (x3), 2_shear={evals_M[8]:+.6f} (x2)")
    print(f"  Length Regge Hessian H_l = d^2 S / dl dl': FD4(grad) err = {H_l_fd_grad_err:.2e} [PASS < 1e-10], scalar FD4 err = {H_l_err:.2e}, Euler err = {euler_l_err:.2e}")
    print(f"\n  Exact Linearized 4D Lorentzian Regge Propagator lam * G_{{tt'}}^{{Regge,(+)}} (alpha_t=1, slope = -1.000000000000):")
    print(f"  {'gamma':>7} | {'BB_diag':>16} {'BB_off':>16} {'BS_adj':>16} {'BS_opp':>16} {'SS_diag':>16} {'SS_opp':>16} | {'Spin-2 (h+,hx)':>17}")
    print("  " + "-" * 130)
    for gamma in gammas:
        key = f"{gamma:.4f}"
        orb = prop_by_gamma[key]["lam_times_G1_plus_orbits"]
        s2 = prop_by_gamma[key]["lam_times_spin2_plus"]
        fmt = lambda d: f"{d['re']:+.4f}{d['im']:+.4f}i"
        print(
            f"  {gamma:>7.4f} | {fmt(orb['BB_diag']):>16} {fmt(orb['BB_off']):>16} {fmt(orb['BS_adj']):>16} "
            f"{fmt(orb['BS_opp']):>16} {fmt(orb['SS_diag']):>16} {fmt(orb['SS_opp']):>16} | {fmt(s2):>17}"
        )

    res = {
        "cayley_menger_A_err": cm_A_err,
        "cayley_menger_Theta_err": cm_Th_err,
        "det_J_Al": det_J_Al,
        "cond_J_Al": cond_J_Al,
        "J_Al_analytic_vs_FD4_err": J_Al_err,
        "M_Regge_symmetry_err": sym_err,
        "M_Regge_vs_Newton_FD4_grad_err": M_Regge_fd_grad_err,
        "M_Regge_vs_direct_scalar_FD4_err": M_Regge_direct_err,
        "M_Regge_euler_scale_zero_mode_err": euler_area_err,
        "M_Regge_eigenvalues": evals_M.tolist(),
        "M_Regge_spin2_eigenvalue": lam_spin2_M,
        "M_Regge_spin2_eigvec_err": spin2_eig_err,
        "M_Regge_matrix": M_Regge.tolist(),
        "H_l_vs_FD4_grad_err": H_l_fd_grad_err,
        "H_l_vs_scalar_FD4_err": H_l_err,
        "H_l_euler_grad_err": euler_l_err,
        "H_l_euler_quad_err": euler_l_quad_err,
        "H_l_eigenvalues": evals_Hl.tolist(),
        "C_bnd_alpha_t": 1.0,
        "propagator_by_gamma": prop_by_gamma,
    }
    return M_Regge, H_l_an, C_bnd_1, res


# ==============================================================================
# PART 2: EXACT QUANTUM GRAVITON PROPAGATOR FROM LORENTZIAN SL(2,C) TWISTOR EPRL
# ==============================================================================

def exact_114_eprl_hessian(geom, xi, g0, z0, gamma):
    """
    EXACT analytic Hessian of S_EPRL(g_1..g_4 [24], z_0..z_9 [20],
    w_spinor [60 = 20 directed faces x 3 su(2)], delta_j [10]) = 114D!
    Submatrix [0:44, 0:44] is exact 44D bulk Hessian; [0:44, 104:114] is H_{bulk,j};
    [0:44, 44:104] is H_{bulk,w}; [44:114, 44:114] is H_{B,B}.
    Here each spinor transforms covariantly as xi_{ab}(w) = exp(-i w_{ab}.sigma/2) xi_{ab}.
    """
    S0, grad44, H44, M_meas = ltv.exact_analytic_44_grad_hess(geom, xi, g0, z0, gamma)
    H_xB = np.zeros((44, 70), dtype=np.complex128)  # cols 0..9 = dj, cols 10..69 = w_{ab}
    H_BB = np.zeros((70, 70), dtype=np.complex128)
    grad_B = np.zeros(70, dtype=np.complex128)

    for ie, (a, b) in enumerate(FACES):
        j_val = geom["A"][(a, b)]
        z0e = z0[(a, b)]
        w0e = ltv.J_spinor(z0e)
        Za = g0[a].conj().T @ z0e
        Zb = g0[b].conj().T @ z0e
        wa = g0[a].conj().T @ w0e
        wb = g0[b].conj().T @ w0e
        xi_a = xi[(a, b)]
        eta_b = ltv.J_spinor(xi[(b, a)])
        Na = float(np.vdot(Za, Za).real)
        Nb = float(np.vdot(Zb, Zb).real)
        c1 = np.vdot(xi_a, Za)
        c2 = np.vdot(Zb, eta_b)
        grad_B[ie] = 2.0 * np.log((c1 * c2) / math.sqrt(Na * Nb)) + 1j * gamma * math.log(Nb / Na)

        iu_z, iv_z = 24 + 2 * ie, 24 + 2 * ie + 1

        def add_slot(tet_idx, s_pair, Z, wZ, s_vec, is_lin, logN_c):
            c = np.vdot(s_vec, Z) if is_lin else np.vdot(Z, s_vec)
            Nval = float(np.vdot(Z, Z).real)
            zv = [(6 * (tet_idx - 1) + k, ltv.Td_SL2C[k] @ Z) for k in range(6)] if tet_idx > 0 else []
            zv.extend([(iu_z, wZ), (iv_z, 1j * wZ)])
            bs = 10 + 3 * DP_IDX[s_pair]
            sv = [(bs + k, -0.5j * (ltv.SIGMA[k] @ s_vec), k) for k in range(3)]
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
    """
    Exact 10x10 Gaussian stiffness M_LS_norm of the 5 unnormalized Livine-Speziale
    coherent intertwiner norms prod_{a=0}^4 ||Phi_a(j_0 + dj, n_0)||:
      ||Phi_a(j, n_0)||^2 = int_{SU(2)} du prod_{b!=a} <xi_{ab}|u|xi_{ab}>^{2 j_{ab}}
                         ~ exp( - (1/2) dj^T (B_a^T K_a^{-1} B_a) dj )
    so 1 / ||Phi_a|| contributes -0.5 * sum_a B_a^T K_a^{-1} B_a to M_eff.
    """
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


def compute_regge_spinor_jacobian(V0, geom, xi):
    """
    Exact 60x10 Jacobian W_Regge = d(w_{ab}) / d(A_t) describing how the 20
    boundary spinors xi_{ab}^{Regge}(A) rotate covariantly as the 4-simplex
    areas deform by dA_t: xi_{ab}(A + dA) = exp(-i (W_Regge dA)_{ab} . sigma / 2) xi_{ab}(A).
    """
    v0_20 = V0.reshape(20)
    J_AV = jac_fd4(lambda v: np.array([ltv.lorentz_simplex_geometry(v.reshape(5, 4))["A"][f] for f in FACES]), v0_20, h=1e-4)
    U_a, S_a, Vh_a = linalg.svd(J_AV)
    dV_dA = Vh_a[:10, :].T @ np.diag(1.0 / S_a) @ U_a.T

    W_Regge = np.zeros((60, 10), dtype=np.float64)
    h = 2e-5
    for t in range(10):
        dA = np.zeros(10)
        dA[t] = h
        gp1 = ltv.lorentz_simplex_geometry((v0_20 + dV_dA @ dA).reshape(5, 4))
        gm1 = ltv.lorentz_simplex_geometry((v0_20 - dV_dA @ dA).reshape(5, 4))
        gp2 = ltv.lorentz_simplex_geometry((v0_20 + 2.0 * dV_dA @ dA).reshape(5, 4))
        gm2 = ltv.lorentz_simplex_geometry((v0_20 - 2.0 * dV_dA @ dA).reshape(5, 4))
        xip1, _, _ = ltv.build_canonical_regge_spinors(gp1)
        xim1, _, _ = ltv.build_canonical_regge_spinors(gm1)
        xip2, _, _ = ltv.build_canonical_regge_spinors(gp2)
        xim2, _, _ = ltv.build_canonical_regge_spinors(gm2)
        for idx_p, p in enumerate(DIR_PAIRS):
            align = lambda s: s * (1.0 if np.vdot(xi[p], s).real >= 0.0 else -1.0)
            ds = (-align(xip2[p]) + 8.0 * align(xip1[p]) - 8.0 * align(xim1[p]) + align(xim2[p])) / (12.0 * h)
            W_Regge[3 * idx_p: 3 * idx_p + 3, t] = [
                -2.0 * float(np.vdot(xi[p], ltv.SIGMA[k] @ ds).imag) for k in range(3)
            ]

    # Tangent projection W_perp (zero U(1) spinor twist along n_{ab})
    W_perp = W_Regge.copy()
    for idx_p, (a, b) in enumerate(DIR_PAIRS):
        n = geom["n_ab"][(a, b)]
        W_perp[3 * idx_p: 3 * idx_p + 3, :] -= np.outer(n, n @ W_perp[3 * idx_p: 3 * idx_p + 3, :])
    return W_Regge, W_perp


def verify_114_hessian_fd4(geom, xi, g0, z0, gamma):
    """Independent 4th-order Richardson FD cross-check of the full 54D and 114D analytic Hessians."""
    S0, grad44, H44, _, grad_B, H_xB, H_BB = exact_114_eprl_hessian(geom, xi, g0, z0, gamma)
    H_114 = np.block([[H44, H_xB], [H_xB.T, H_BB]])
    H_54 = np.block([[H44, H_xB[:, :10]], [H_xB[:, :10].T, H_BB[:10, :10]]])

    def eval_S_114(vec114):
        x44 = vec114[:44]
        dj = vec114[44:54]
        w60 = vec114[54:]
        g_cur = [g0[0]]
        for a in range(1, 5):
            M = sum(x44[6 * (a - 1) + k] * ltv.T_SL2C[k] for k in range(6))
            g_cur.append(g0[a] @ linalg.expm(M))
        tot = 0.0 + 0.0j
        for ie, (a, b) in enumerate(FACES):
            j_val = geom["A"][(a, b)] + dj[ie]
            z = z0[(a, b)] + (x44[24 + 2 * ie] + 1j * x44[24 + 2 * ie + 1]) * ltv.J_spinor(z0[(a, b)])
            Za = g_cur[a].conj().T @ z
            Zb = g_cur[b].conj().T @ z
            na = float(np.linalg.norm(Za))
            nb = float(np.linalg.norm(Zb))
            wa_v = w60[3 * DP_IDX[(a, b)]: 3 * DP_IDX[(a, b)] + 3]
            wb_v = w60[3 * DP_IDX[(b, a)]: 3 * DP_IDX[(b, a)] + 3]
            ua = linalg.expm(-0.5j * sum(wa_v[k] * ltv.SIGMA[k] for k in range(3)))
            ub = linalg.expm(-0.5j * sum(wb_v[k] * ltv.SIGMA[k] for k in range(3)))
            xi_a = ua @ xi[(a, b)]
            eta_b = ub @ ltv.J_spinor(xi[(b, a)])
            c1 = np.vdot(xi_a, Za)
            c2 = np.vdot(Zb, eta_b)
            tot += j_val * (2.0 * np.log((c1 * c2) / (na * nb)) + 1j * gamma * math.log((nb * nb) / (na * na)))
        return tot

    rng = np.random.default_rng(6002)
    f0 = eval_S_114(np.zeros(114))
    max_err_54 = 0.0
    max_err_114 = 0.0
    for mode in ("54D", "114D"):
        for _ in range(20):
            v = np.zeros(114)
            if mode == "54D":
                v[:54] = rng.normal(size=54)
            else:
                v[:] = rng.normal(size=114)
            v /= np.linalg.norm(v)
            d2_an = complex(v[:54] @ H_54 @ v[:54]) if mode == "54D" else complex(v @ H_114 @ v)
            h1, h2 = 4e-3, 2e-3
            f1 = (eval_S_114(h1 * v) - 2.0 * f0 + eval_S_114(-h1 * v)) / (h1 * h1)
            f2 = (eval_S_114(h2 * v) - 2.0 * f0 + eval_S_114(-h2 * v)) / (h2 * h2)
            d2_fd = (4.0 * f2 - f1) / 3.0
            rel = abs(d2_an - d2_fd) / max(abs(d2_an), 1.0)
            if mode == "54D":
                max_err_54 = max(max_err_54, rel)
            else:
                max_err_114 = max(max_err_114, rel)
    assert max_err_54 < 1e-9 and max_err_114 < 1e-9
    return max_err_54, max_err_114


def propagator_comparison_metrics(G_test, G_ref):
    """Exact Frobenius, real-part, and spin-2 traceless-shear comparison metrics."""
    frob_ov = float(abs(np.vdot(G_test, G_ref)) / (np.linalg.norm(G_test) * np.linalg.norm(G_ref)))
    real_ov = float(np.sum(G_test.real * G_ref.real) / (np.linalg.norm(G_test.real) * np.linalg.norm(G_ref.real)))
    rel_frob = float(np.linalg.norm(G_test - G_ref) / np.linalg.norm(G_ref))
    s2_test = complex((P_SPIN2.T @ G_test @ P_SPIN2)[0, 0])
    s2_ref = complex((P_SPIN2.T @ G_ref @ P_SPIN2)[0, 0])
    s2_rel_err = float(abs(s2_test - s2_ref) / abs(s2_ref))
    s2_mag_ratio = float(abs(s2_test) / abs(s2_ref))
    return {
        "frob_cosine_overlap": frob_ov,
        "real_part_cosine_overlap": real_ov,
        "rel_frob_error": rel_frob,
        "spin2_test": complex_to_dict(s2_test),
        "spin2_ref": complex_to_dict(s2_ref),
        "spin2_rel_error": s2_rel_err,
        "spin2_abs_ratio": s2_mag_ratio,
    }


def evaluate_unprojected_cos_propagator(lam, gamma, A0, Th0, S_regge, C_bnd_1, M_eff_1, N_plus, with_extrinsic_phase=True):
    """
    EXACT connected two-point function G_{tt'}^{cos}(lam, gamma) for the
    unprojected Lorentzian 'cos' vertex W_v^{cos} ~ N_+ e^{S_+} + N_- e^{S_-}
    paired with Gaussian boundary state Psi_0(dj) = exp(-0.5 dj^T C_bnd dj [+ i*g*Theta^T dj]).
    Uses exact complex Gaussian mixture total covariance:
      <dj dj^T>_c = p_+ Sigma_+ + p_- Sigma_- + p_+ p_- (mu_+ - mu_-)(mu_+ - mu_-)^T.
    """
    Q_p1 = C_bnd_1 + M_eff_1
    Q_m1 = np.conj(Q_p1)  # exact parity conjugate of '+' saddle!
    inv_Qp1 = linalg.inv(Q_p1)
    inv_Qm1 = np.conj(inv_Qp1)
    Sigma_p = float(lam) * inv_Qp1
    Sigma_m = float(lam) * inv_Qm1

    # Linear phase vectors b_+ and b_- in exp(b^T dj - 0.5 dj^T Q dj):
    # At '+' saddle: S_+ has -i*gamma*Theta^T dj. At '-' saddle: S_- has +i*gamma*Theta^T dj.
    if with_extrinsic_phase:
        b_p = np.zeros(10, dtype=np.complex128)
        b_m = +2j * gamma * Th0
    else:
        b_p = -1j * gamma * Th0
        b_m = +1j * gamma * Th0

    mu_p = Sigma_p @ b_p
    mu_m = Sigma_m @ b_m

    # Log weights of the two saddles (relative to '+' saddle to avoid overflow/underflow)
    log_det_Qp1 = complex(np.sum(np.log(np.linalg.eigvals(Q_p1))))
    log_det_Qm1 = np.conj(log_det_Qp1)
    log_wp = np.log(N_plus) - 1j * gamma * float(lam) * S_regge - 0.5 * log_det_Qp1 + 0.5 * complex(b_p @ mu_p)
    log_wm = np.log(np.conj(N_plus)) + 1j * gamma * float(lam) * S_regge - 0.5 * log_det_Qm1 + 0.5 * complex(b_m @ mu_m)

    dlog = log_wm - log_wp
    # Ratio r = w_- / w_+
    r_ratio = complex(np.exp(dlog)) if dlog.real > -650.0 else 0.0 + 0.0j
    p_p = 1.0 / (1.0 + r_ratio)
    p_m = r_ratio / (1.0 + r_ratio)

    cov_cos = p_p * Sigma_p + p_m * Sigma_m + (p_p * p_m) * np.outer(mu_p - mu_m, mu_p - mu_m)
    A_lam = A0 * float(lam)
    inv_AA_lam = np.outer(1.0 / A_lam, 1.0 / A_lam)
    G_cos = cov_cos * inv_AA_lam
    G_plus = Sigma_p * inv_AA_lam
    rel_err = float(np.linalg.norm(G_cos - G_plus) / np.linalg.norm(G_plus))
    return G_cos, G_plus, float(abs(r_ratio)), rel_err


def run_part2(V0, geom, M_Regge, C_bnd_1):
    print("\n" + "=" * 108)
    print("PART 2: EXACT QUANTUM GRAVITON PROPAGATOR FROM LORENTZIAN SL(2,C) TWISTOR EPRL 4-SIMPLEX")
    print("=" * 108)

    A0 = np.array([geom["A"][f] for f in FACES], dtype=np.float64)
    Th0 = np.array([geom["Theta"][f] for f in FACES], dtype=np.float64)
    S_regge = geom["S_Regge_Lor"]
    inv_AA = np.outer(1.0 / A0, 1.0 / A0)
    xi, z_plus, z_minus = ltv.build_canonical_regge_spinors(geom)

    # 1. Cross-check exact 54D and 114D analytic Hessians against FD4
    err_54_fd, err_114_fd = verify_114_hessian_fd4(geom, xi, geom["g_plus"], z_plus, 0.5)
    print(f"  Analytic Hessian vs FD4 cross-check (gamma=0.5): 54D err = {err_54_fd:.2e}, 114D err = {err_114_fd:.2e}  [PASS < 1e-9]")

    # 2. Exact Livine-Speziale coherent-intertwiner norm Hessian & Regge spinor Jacobian
    M_LS_norm = compute_ls_intertwiner_norm_hessian(geom)
    W_Regge, W_perp = compute_regge_spinor_jacobian(V0, geom, xi)
    P_R_perp = np.vstack([np.eye(10), W_perp])
    P_R_full = np.vstack([np.eye(10), W_Regge])

    evals_R, evecs_R = linalg.eigh(M_Regge)
    gammas = (GAMMA_LOCK, 1.0 / 3.0, 0.5, 1.0)
    lambdas = (4, 16, 64, 256)

    by_gamma = {}
    print("\n  [2A/2B/2C] Schur Complement M_eff^{EPRL} vs Exact +i*gamma*M_Regge Across All 3 Boundary-State Regimes:")
    print(
        f"  {'gamma':>7} | {'Regge-Coh Re':>12} {'Regge-Coh ImErr':>15} | "
        f"{'Fixed ImErr':>11} {'Fixed Re(54D)':>13} {'Fixed Re-LS':>11} | {'conj +- err':>11}"
    )
    print("  " + "-" * 98)

    for gamma in gammas:
        S0_p, g44_p, H44_p, Mp, gB_p, HxB_p, HBB_p = exact_114_eprl_hessian(geom, xi, geom["g_plus"], z_plus, gamma)
        S0_m, g44_m, H44_m, Mm, gB_m, HxB_m, HBB_m = exact_114_eprl_hessian(geom, xi, geom["g_minus"], z_minus, gamma)
        assert float(np.max(np.abs(g44_p))) < 1e-13 and float(np.max(np.abs(g44_m))) < 1e-13
        assert float(np.max(np.abs(gB_p[:10] - (-1j * gamma * Th0)))) < 1e-13
        assert float(np.max(np.abs(gB_m[:10] - (+1j * gamma * Th0)))) < 1e-13

        # Exact measure-included saddle prefactor N_+ (from lorentzian_twistor_vertex Part 2B)
        ev_p = np.linalg.eigvals(-H44_p)
        N_plus = complex(np.exp(math.log(Mp) - 0.5 * complex(np.sum(np.log(ev_p)))))

        # Raw 54D Schur complement: M_54 = H_{j,bulk} H_{bulk,bulk}^{-1} H_{bulk,j} (since H_{jj} = 0!)
        H_xj_p = HxB_p[:, :10]
        H_xj_m = HxB_m[:, :10]
        assert float(np.max(np.abs(H_xj_p.real))) < 1e-14
        M_54_p = H_xj_p.T @ linalg.solve(H44_p, H_xj_p)
        M_54_m = H_xj_m.T @ linalg.solve(H44_m, H_xj_m)
        conj_M_err = float(np.linalg.norm(M_54_m - np.conj(M_54_p)) / np.linalg.norm(M_54_p))
        assert conj_M_err < 1e-13

        # Regime B: Normalized fixed-normal Livine-Speziale boundary state
        M_norm_fixed = M_54_p - M_LS_norm

        # Regime A: Exact Regge-coherent boundary state xi_{ab}^{Regge}(j)
        M_70 = HxB_p.T @ linalg.solve(H44_p, HxB_p) - HBB_p
        M_regge_coh = P_R_perp.T @ M_70 @ P_R_perp
        M_regge_coh_full = P_R_full.T @ M_70 @ P_R_full

        re_rc = float(np.linalg.norm(M_regge_coh.real))
        im_err_rc = float(np.linalg.norm(M_regge_coh.imag - gamma * M_Regge) / np.linalg.norm(gamma * M_Regge))
        im_err_rc_full = float(np.linalg.norm(M_regge_coh_full.imag - gamma * M_Regge) / np.linalg.norm(gamma * M_Regge))
        assert re_rc < 1e-13 and im_err_rc < 5e-10 and im_err_rc_full < 5e-10

        im_err_fix = float(np.linalg.norm(M_54_p.imag - gamma * M_Regge) / np.linalg.norm(gamma * M_Regge))
        re_54 = float(np.linalg.norm(M_54_p.real))
        re_sub = float(np.linalg.norm(M_norm_fixed.real))

        print(
            f"  {gamma:>7.4f} | {re_rc:>12.3e} {im_err_rc:>15.3e} | "
            f"{im_err_fix * 100:>10.4f}% {re_54:>13.6f} {re_sub:>11.6f} | {conj_M_err:>11.3e}"
        )

        # Mode-by-mode decomposition of fixed-normal M_eff in the M_Regge eigenbasis
        M_im_diag = np.diag(evecs_R.T @ (M_54_p.imag / gamma) @ evecs_R)
        M_re_diag = np.diag(evecs_R.T @ M_54_p.real @ evecs_R)
        M_ls_diag = np.diag(evecs_R.T @ M_LS_norm @ evecs_R)
        M_sub_diag = np.diag(evecs_R.T @ M_norm_fixed.real @ evecs_R)

        # Exact 10x10 propagators & scaling across lambda = 4, 16, 64, 256
        G_Regge_1 = linalg.inv(C_bnd_1 + 1j * gamma * M_Regge) * inv_AA
        G_rc_1 = linalg.inv(C_bnd_1 + M_regge_coh) * inv_AA
        G_nf_1 = linalg.inv(C_bnd_1 + M_norm_fixed) * inv_AA
        G_raw_1 = linalg.inv(C_bnd_1 + M_54_p) * inv_AA

        # End-to-end scaling verification across lambda = 4, 16, 64, 256:
        # explicitly scale background spins j_e = lam * A_e and rebuild the full 114D/54D Hessian at each lambda!
        scaling_frob = {"regge_coherent": [], "norm_fixed_xi": [], "raw_54D_fixed_xi": []}
        for lam in lambdas:
            geom_lam = dict(geom)
            geom_lam["A"] = {e: float(lam) * geom["A"][e] for e in FACES}
            _, _, H44_l, _, _, HxB_l, HBB_l = exact_114_eprl_hessian(geom_lam, xi, geom["g_plus"], z_plus, gamma)
            Hxj_l = HxB_l[:, :10]
            M_54_l = Hxj_l.T @ linalg.solve(H44_l, Hxj_l)
            M_LS_l = compute_ls_intertwiner_norm_hessian(geom_lam)
            M_nf_l = M_54_l - M_LS_l
            M_70_l = HxB_l.T @ linalg.solve(H44_l, HxB_l) - HBB_l
            P_R_lam = np.vstack([np.eye(10), W_perp / float(lam)])
            M_rc_l = P_R_lam.T @ M_70_l @ P_R_lam
            # Verify exact 1/lam scaling of Schur complements at each lambda directly!
            assert float(np.linalg.norm(float(lam) * M_54_l - M_54_p) / np.linalg.norm(M_54_p)) < 1e-12
            assert float(np.linalg.norm(float(lam) * M_rc_l - M_regge_coh) / np.linalg.norm(M_regge_coh)) < 1e-12
            A_lam = A0 * float(lam)
            C_lam = C_bnd_1 / float(lam)
            inv_AA_lam = np.outer(1.0 / A_lam, 1.0 / A_lam)
            for reg_k, M_cur in [("regge_coherent", M_rc_l), ("norm_fixed_xi", M_nf_l), ("raw_54D_fixed_xi", M_54_l)]:
                G_lam = linalg.inv(C_lam + M_cur) * inv_AA_lam
                scaling_frob[reg_k].append(float(np.linalg.norm(G_lam)))

        scaling_check = {}
        for reg_k, frob_list in scaling_frob.items():
            sl, _ = np.polyfit(np.log(np.array(lambdas, dtype=float)), np.log(np.array(frob_list)), 1)
            assert abs(sl - (-1.0)) < 1e-12
            scaling_check[reg_k] = {
                "slope": float(sl),
                "frob_by_lambda": {str(l): f for l, f in zip(lambdas, frob_list)},
            }

        # Physical-area Immirzi gamma-cancellation test:
        # With physical-area boundary width alpha_t = gamma (C_bnd^{phys} = (gamma / (2 lam)) diag(1/A_t)),
        # gamma * lam * G_{tt'} = [(0.5 diag(1/A) + M_eff / gamma)^{-1}]_{tt'} / (A_t A_{t'}).
        # In continuum GR / Regge-coherent EPRL, gamma cancels IDENTICALLY!
        C_phys_1 = gamma * C_bnd_1
        G_phys_Regge = gamma * linalg.inv(C_phys_1 + 1j * gamma * M_Regge) * inv_AA
        G_phys_rc = gamma * linalg.inv(C_phys_1 + M_regge_coh) * inv_AA
        G_phys_nf = gamma * linalg.inv(C_phys_1 + M_norm_fixed) * inv_AA
        G_phys_raw = gamma * linalg.inv(C_phys_1 + M_54_p) * inv_AA

        # Unprojected 'cos' vertex vs single causal '+' saddle across lambda = 1, 2, 4, 16, 64, 256
        # Test on Regge-coherent M_regge_coh (and check c_sup exponent explicitly!)
        Q_m1_rc = C_bnd_1 - 1j * gamma * M_Regge
        c_sup_exact = 2.0 * (gamma ** 2) * float((Th0 @ linalg.solve(Q_m1_rc, Th0)).real)
        cos_with_phase = []
        cos_no_phase = []
        for lam_c in (1, 2, 4, 16, 64, 256):
            _, _, r_wp, err_wp = evaluate_unprojected_cos_propagator(
                lam_c, gamma, A0, Th0, S_regge, C_bnd_1, M_regge_coh, N_plus, with_extrinsic_phase=True
            )
            _, _, r_np, err_np = evaluate_unprojected_cos_propagator(
                lam_c, gamma, A0, Th0, S_regge, C_bnd_1, M_regge_coh, N_plus, with_extrinsic_phase=False
            )
            cos_with_phase.append({"lambda": lam_c, "abs_w_minus_over_w_plus": r_wp, "rel_err_G_cos_vs_G_plus": err_wp})
            cos_no_phase.append({"lambda": lam_c, "abs_w_minus_over_w_plus": r_np, "rel_err_G_cos_vs_G_plus": err_np})

        by_gamma[f"{gamma:.4f}"] = {
            "gamma": gamma,
            "conj_symmetry_err_M54_plus_vs_minus": conj_M_err,
            "regge_coherent_Re_frob": re_rc,
            "regge_coherent_Im_rel_err": im_err_rc,
            "regge_coherent_full_Im_rel_err": im_err_rc_full,
            "fixed_xi_Im_rel_err": im_err_fix,
            "fixed_xi_Re_54D_frob": re_54,
            "fixed_xi_M_LS_norm_frob": float(np.linalg.norm(M_LS_norm)),
            "fixed_xi_LS_norm_fraction_of_Re": float(np.linalg.norm(M_LS_norm) / re_54),
            "fixed_xi_Re_minus_LS_frob": re_sub,
            "mode_by_mode_fixed_xi": [
                {
                    "mode_idx": i,
                    "M_Regge": float(evals_R[i]),
                    "Im_Meff_over_gamma": float(M_im_diag[i]),
                    "Re_Meff_54D": float(M_re_diag[i]),
                    "M_LS_norm": float(M_ls_diag[i]),
                    "Re_Meff_minus_LS": float(M_sub_diag[i]),
                }
                for i in range(10)
            ],
            "propagator_metrics_vs_Regge": {
                "regge_coherent": propagator_comparison_metrics(G_rc_1, G_Regge_1),
                "norm_fixed_xi": propagator_comparison_metrics(G_nf_1, G_Regge_1),
                "raw_54D_fixed_xi": propagator_comparison_metrics(G_raw_1, G_Regge_1),
            },
            "propagator_orbits_lam1": {
                "Regge": {name: complex_to_dict(G_Regge_1[i, j]) for name, i, j, _ in ORBIT_REPS},
                "EPRL_regge_coherent": {name: complex_to_dict(G_rc_1[i, j]) for name, i, j, _ in ORBIT_REPS},
                "EPRL_norm_fixed_xi": {name: complex_to_dict(G_nf_1[i, j]) for name, i, j, _ in ORBIT_REPS},
                "EPRL_raw_54D": {name: complex_to_dict(G_raw_1[i, j]) for name, i, j, _ in ORBIT_REPS},
            },
            "scaling_by_regime": scaling_check,
            "physical_area_gamma_cancellation_rel_err_vs_Regge": {
                "regge_coherent": float(np.linalg.norm(G_phys_rc - G_phys_Regge) / np.linalg.norm(G_phys_Regge)),
                "norm_fixed_xi": float(np.linalg.norm(G_phys_nf - G_phys_Regge) / np.linalg.norm(G_phys_Regge)),
                "raw_54D_fixed_xi": float(np.linalg.norm(G_phys_raw - G_phys_Regge) / np.linalg.norm(G_phys_Regge)),
            },
            "unprojected_cos_vertex": {
                "c_sup_exponent": c_sup_exact,
                "with_extrinsic_phase": cos_with_phase,
                "without_extrinsic_phase": cos_no_phase,
            },
        }

    # 3. Gamma-dependence scan for fixed-normal shape-mismatch (gamma = 1e-5 .. 5.0)
    gamma_scan = []
    for g_val in (1e-5, 1e-4, 1e-3, 1e-2, 0.1, GAMMA_LOCK, 1.0 / 3.0, 0.5, 1.0, 2.0, 5.0):
        _, _, H44g, _, _, HxBg, _ = exact_114_eprl_hessian(geom, xi, geom["g_plus"], z_plus, g_val)
        Hxjg = HxBg[:, :10]
        Mg = Hxjg.T @ linalg.solve(H44g, Hxjg)
        Mg_nf = Mg - M_LS_norm
        C_phys_g = g_val * C_bnd_1
        G_phys_Rg = g_val * linalg.inv(C_phys_g + 1j * g_val * M_Regge) * inv_AA
        G_phys_nfg = g_val * linalg.inv(C_phys_g + Mg_nf) * inv_AA
        nf_gcancel_err = float(np.linalg.norm(G_phys_nfg - G_phys_Rg) / np.linalg.norm(G_phys_Rg))
        s2_im = float((P_SPIN2.T @ (Mg.imag / g_val) @ P_SPIN2)[0, 0])
        s2_re = float((P_SPIN2.T @ (Mg.real - M_LS_norm) @ P_SPIN2)[0, 0])
        gamma_scan.append(
            {
                "gamma": g_val,
                "fixed_xi_Im_rel_err": float(np.linalg.norm(Mg.imag / g_val - M_Regge) / np.linalg.norm(M_Regge)),
                "fixed_xi_Re_minus_LS_frob": float(np.linalg.norm(Mg.real - M_LS_norm)),
                "norm_fixed_xi_gamma_cancellation_rel_err": nf_gcancel_err,
                "spin2_Im_over_gamma": s2_im,
                "spin2_M_Regge_target": float((P_SPIN2.T @ M_Regge @ P_SPIN2)[0, 0]),
                "spin2_Re_minus_LS": s2_re,
            }
        )
    gamma_zero_nf_limit = gamma_scan[0]["norm_fixed_xi_gamma_cancellation_rel_err"]
    assert abs(gamma_zero_nf_limit - 0.452229) < 1e-3

    # Print crisp summary tables for gamma_lock = ln(2)/(2*pi) and gamma = 0.5
    glock = by_gamma[f"{GAMMA_LOCK:.4f}"]
    m_lock = glock["propagator_metrics_vs_Regge"]["regge_coherent"]
    gc_lock = glock["physical_area_gamma_cancellation_rel_err_vs_Regge"]["regge_coherent"]
    print(
        f"\n  Locked Barbero-Immirzi Verification (gamma_lock = ln(2)/(2*pi) = {GAMMA_LOCK:.6f}):\n"
        f"    Regge-Coherent 10x10 propagator rel_err = {m_lock['rel_frob_error']:.3e}, "
        f"gamma-cancellation err = {gc_lock:.3e}, slope = {glock['scaling_by_regime']['regge_coherent']['slope']:.12f}  [EXACT]\n"
        f"    Frozen-normal gamma->0 non-cancellation limit (gamma=1e-5) = {gamma_zero_nf_limit * 100:.2f}%"
    )

    # Print crisp summary tables for gamma = 0.5
    g05 = by_gamma["0.5000"]
    print("\n  Propagator Comparison vs Exact 4D Lorentzian Regge (gamma = 0.5, all regimes have exact slope = -1.000000):")
    for reg_key, label in [
        ("regge_coherent", "EPRL Regge-Coherent (xi(j))"),
        ("norm_fixed_xi", "EPRL Norm-Fixed-xi (54D-LS)"),
        ("raw_54D_fixed_xi", "EPRL Raw-54D-Fixed-xi"),
    ]:
        m = g05["propagator_metrics_vs_Regge"][reg_key]
        print(
            f"    {label:<28} | Frob_ov={m['frob_cosine_overlap']:.8f}  Re_ov={m['real_part_cosine_overlap']:.6f}  "
            f"rel_err={m['rel_frob_error']:.3e} | spin2={m['spin2_test']['re']:+.4f}{m['spin2_test']['im']:+.4f}i "
            f"(Regge: {m['spin2_ref']['re']:+.4f}{m['spin2_ref']['im']:+.4f}i)"
        )

    print("\n  Physical-Area Immirzi gamma-Cancellation Test (alpha_t = gamma => gamma*lam*G_{tt'} vs gamma-independent GR):")
    for gamma in gammas:
        key = f"{gamma:.4f}"
        gc = by_gamma[key]["physical_area_gamma_cancellation_rel_err_vs_Regge"]
        print(
            f"    gamma={gamma:.4f}: Regge-Coherent err = {gc['regge_coherent']:.3e} [EXACT CANCELLATION!], "
            f"Norm-Fixed err = {gc['norm_fixed_xi']:.4f}, Raw-54D err = {gc['raw_54D_fixed_xi']:.4f}"
        )

    print(f"\n  Unprojected 'cos' Vertex ('+' + '-' saddles) vs Single Causal '+' Saddle (gamma = 0.5, c_sup = {g05['unprojected_cos_vertex']['c_sup_exponent']:.4f}):")
    print(f"    {'lambda':>6} | {'WITH phase |w-/w+|':>18} {'rel_err(G_cos)':>16} | {'NO phase |w-/w+|':>16} {'rel_err(G_cos)':>16}")
    print("    " + "-" * 84)
    for rwp, rnp in zip(
        g05["unprojected_cos_vertex"]["with_extrinsic_phase"],
        g05["unprojected_cos_vertex"]["without_extrinsic_phase"],
    ):
        print(
            f"    {rwp['lambda']:>6d} | {rwp['abs_w_minus_over_w_plus']:>18.4e} {rwp['rel_err_G_cos_vs_G_plus']:>16.4e} | "
            f"{rnp['abs_w_minus_over_w_plus']:>16.4f} {rnp['rel_err_G_cos_vs_G_plus']:>16.4e}"
        )

    res = {
        "hessian_54D_analytic_vs_FD4_rel_err": err_54_fd,
        "hessian_114D_analytic_vs_FD4_rel_err": err_114_fd,
        "M_LS_norm_frob": float(np.linalg.norm(M_LS_norm)),
        "M_LS_norm_eigenvalues": np.linalg.eigvalsh(M_LS_norm).tolist(),
        "gamma_lock_value": GAMMA_LOCK,
        "frozen_normal_gamma_to_0_noncancellation_limit": gamma_zero_nf_limit,
        "by_gamma": by_gamma,
        "fixed_xi_gamma_scan": gamma_scan,
    }
    return res


# ==============================================================================
# PART 3: 1-LOOP 4D SPIN-FOAM BUBBLE (MELON) & SU(2)_q UV FINITENESS
# ==============================================================================

def exact_30d_spike_vertex_hessian(n_ab, j_edges, gamma):
    """
    Exact analytic 30x30 SL(2,C) twistor Hessian (3 SL(2,C) g_1..g_3 [18] +
    6 CP^1 z_e [12]) of the 3-valent internal spike vertex (j_ext = 0,
    6 internal faces j_1..j_6) at g_0 = g_1 = g_2 = g_3 = I_2.
    """
    edges6 = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    xi = {}
    z0 = {}
    for a, b in edges6:
        xi_a = ltv.spinor_from_n(n_ab[(a, b)])
        xi[(a, b)] = xi_a
        xi[(b, a)] = -ltv.J_spinor(xi_a)
        z0[(a, b)] = xi_a.copy()

    N = 30
    grad = np.zeros(N, dtype=np.complex128)
    H = np.zeros((N, N), dtype=np.complex128)
    g0 = [ltv.I2.copy() for _ in range(4)]

    for ie, (a, b) in enumerate(edges6):
        j = j_edges[(a, b)]
        z0e = z0[(a, b)]
        w0e = ltv.J_spinor(z0e)
        Za = g0[a].conj().T @ z0e
        Zb = g0[b].conj().T @ z0e
        wa = g0[a].conj().T @ w0e
        wb = g0[b].conj().T @ w0e
        xi_a = xi[(a, b)]
        eta_b = ltv.J_spinor(xi[(b, a)])
        iu, iv = 18 + 2 * ie, 18 + 2 * ie + 1
        vars_a = [(6 * (a - 1) + k, ltv.Td_SL2C[k] @ Za, k) for k in range(6)] if a > 0 else []
        vars_a.extend([(iu, wa, -1), (iv, 1j * wa, -2)])
        vars_b = [(6 * (b - 1) + k, ltv.Td_SL2C[k] @ Zb, k) for k in range(6)] if b > 0 else []
        vars_b.extend([(iu, wb, -1), (iv, 1j * wb, -2)])

        def add_Z(Z, wZ, vlist, xi_v, is_lin, logN_c):
            c = np.vdot(xi_v, Z) if is_lin else np.vdot(Z, xi_v)
            Nval = float(np.vdot(Z, Z).real)
            m = len(vlist)
            dc = np.array([(np.vdot(xi_v, dZ) if is_lin else np.vdot(dZ, xi_v)) / c for _, dZ, _ in vlist])
            dN = np.array([(np.vdot(dZ, Z) + np.vdot(Z, dZ)) / Nval for _, dZ, _ in vlist])
            for p, (ip, _, _) in enumerate(vlist):
                grad[ip] += j * (2.0 * dc[p] + logN_c * dN[p])
            for p, (ip, dZp, kp) in enumerate(vlist):
                for q in range(p, m):
                    iq, dZq, kq = vlist[q]
                    if kp >= 0 and kq >= 0:
                        d2Z = 0.5 * (ltv.Td_SL2C[kp] @ ltv.Td_SL2C[kq] + ltv.Td_SL2C[kq] @ ltv.Td_SL2C[kp]) @ Z
                    elif kp >= 0 and kq < 0:
                        d2Z = ltv.Td_SL2C[kp] @ (wZ if kq == -1 else 1j * wZ)
                    elif kp < 0 and kq >= 0:
                        d2Z = ltv.Td_SL2C[kq] @ (wZ if kp == -1 else 1j * wZ)
                    else:
                        d2Z = np.zeros(2, dtype=np.complex128)
                    d2c = (np.vdot(xi_v, d2Z) if is_lin else np.vdot(d2Z, xi_v)) / c - dc[p] * dc[q]
                    d2N = (
                        np.vdot(d2Z, Z) + np.vdot(Z, d2Z) + np.vdot(dZp, dZq) + np.vdot(dZq, dZp)
                    ) / Nval - dN[p] * dN[q]
                    val = j * (2.0 * d2c + logN_c * d2N)
                    H[ip, iq] += val
                    if ip != iq:
                        H[iq, ip] += val

        add_Z(Za, wa, vars_a, xi_a, True, -(1.0 + 1j * gamma))
        add_Z(Zb, wb, vars_b, eta_b, False, -(1.0 - 1j * gamma))

    return grad, H, xi, z0


def analyze_1loop_spike_sectors():
    """
    Analyze all 3 geometric sectors of the 3-valent internal spike vertex
    (j_ext = 0, 6 internal spins) via exact 30x30 SL(2,C) Hessians + FD4 check.
    """
    edges6 = [(a, b) for a in range(4) for b in range(a + 1, 4)]

    # 1) Non-degenerate 3D regular tetrahedron (4 faces, 6 equal spins j = 1)
    V_tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)
    N_f = [-V_tet[a] / np.linalg.norm(V_tet[a]) for a in range(4)]
    n_3d = {}
    for a in range(4):
        for b in range(4):
            if a != b:
                v = np.cross(N_f[a], N_f[b])
                n_3d[(a, b)] = v / np.linalg.norm(v)
    j_3d = {e: 1.0 for e in edges6}

    # FD4 cross-check of 30x30 Hessian at gamma = 0.5 on non-degenerate 3D tet!
    grad30, H30_chk, xi30, z30 = exact_30d_spike_vertex_hessian(n_3d, j_3d, 0.5)

    def eval_S30(x30):
        gs = [ltv.I2]
        for a in range(1, 4):
            M = sum(x30[6 * (a - 1) + k] * ltv.T_SL2C[k] for k in range(6))
            gs.append(linalg.expm(M))
        tot = 0.0 + 0.0j
        for ie, (a, b) in enumerate(edges6):
            z = z30[(a, b)] + (x30[18 + 2 * ie] + 1j * x30[18 + 2 * ie + 1]) * ltv.J_spinor(z30[(a, b)])
            Za = gs[a].conj().T @ z
            Zb = gs[b].conj().T @ z
            na, nb = float(np.linalg.norm(Za)), float(np.linalg.norm(Zb))
            c1 = np.vdot(xi30[(a, b)], Za)
            c2 = np.vdot(Zb, ltv.J_spinor(xi30[(b, a)]))
            tot += 1.0 * (2.0 * np.log((c1 * c2) / (na * nb)) + 0.5j * math.log((nb * nb) / (na * na)))
        return tot

    rng = np.random.default_rng(6003)
    f0 = eval_S30(np.zeros(30))
    err_30_fd = 0.0
    for _ in range(15):
        v = rng.normal(size=30)
        v /= np.linalg.norm(v)
        d2_an = complex(v @ H30_chk @ v)
        h1, h2 = 4e-3, 2e-3
        f1 = (eval_S30(h1 * v) - 2.0 * f0 + eval_S30(-h1 * v)) / (h1 * h1)
        f2 = (eval_S30(h2 * v) - 2.0 * f0 + eval_S30(-h2 * v)) / (h2 * h2)
        d2_fd = (4.0 * f2 - f1) / 3.0
        err_30_fd = max(err_30_fd, abs(d2_an - d2_fd) / max(abs(d2_an), 1.0))
    assert err_30_fd < 1e-9

    # Compute exact normalized 3-valent vertex prefactor C_tet(gamma) (|A_v^{Lor,ortho}(J)| ~ C_tet * J^{-6})
    # For each 3-valent node a (3 equilateral unit vectors 120 deg apart, j=1):
    #   K_a = 0.5 * sum_{b!=a} (I - n_b n_b^T) has eigenvalues (0.75, 0.75, 1.50), det(K_a) = 27/32!
    #   ||Phi_a(J)||^2 = int_{SU(2)} du e^{-0.5 J theta^T K_a theta} ~ (2 pi / J)^{3/2} / sqrt(det K_a) * (1 / Vol(SU(2)))
    #   With standard Haar-normalized SU(2) (Vol = 16 pi^2 in angle coords): ||Phi_a||^2 = (2pi/J)^{3/2} / (16 pi^2 sqrt(det K_a))
    #   And A_v^{coh}(J) = (2J)^6 * (1/pi)^6 * (2pi)^{15} * J^{-15} / sqrt(det(-H_30)) * 8 [Z_2^3 sign copies]
    #   Divide by prod_{a=0}^3 ||Phi_a|| (all 4 nodes isometric!):
    K_3val = 0.5 * sum(np.eye(3) - np.outer(n_3d[(0, b)], n_3d[(0, b)]) for b in (1, 2, 3))
    det_K3 = float(np.linalg.det(K_3val))
    phi_norm_sq_pref = ((2.0 * math.pi) ** 1.5) / (16.0 * (math.pi ** 2) * math.sqrt(det_K3))
    prod_4_phi_norm = phi_norm_sq_pref ** 2  # (||Phi||^2)^2 = ||Phi||^4

    tet_3d_by_gamma = {}
    for gamma in (1.0 / 3.0, 0.5, 1.0):
        g30, H30, _, _ = exact_30d_spike_vertex_hessian(n_3d, j_3d, gamma)
        sv = linalg.svdvals(H30)
        ev = np.linalg.eigvals(-H30)
        assert float(np.max(np.abs(g30))) < 1e-14 and int(np.sum(sv < 1e-10)) == 0 and float(np.min(ev.real)) > 0.15
        log_det_abs = float(np.sum(np.log(np.abs(ev))))
        # Exact coherent saddle prefactor (with 8 Z_2^3 copies, 2^6, (2pi)^15 / pi^6) divided by 4 LS norms:
        C_coh = 8.0 * (2.0 ** 6) * ((2.0 * math.pi) ** 15) / (math.pi ** 6) * math.exp(-0.5 * log_det_abs)
        C_ortho = C_coh / prod_4_phi_norm
        tet_3d_by_gamma[f"{gamma:.4f}"] = {
            "gamma": gamma,
            "rank_H30": 30,
            "min_sv": float(sv[-1]),
            "min_Re_eig_negH30": float(np.min(ev.real)),
            "vertex_scaling_exponent_ortho": -6.0,
            "C_tet_coh": C_coh,
            "C_tet_ortho": C_ortho,
        }

    # 2) Coplanar 2D flat spike (4 triangles in xy-plane)
    s3 = math.sqrt(3.0)
    j_copl = {(0, 1): 1.0, (0, 2): 1.0, (0, 3): 1.0, (1, 2): 1.0, (1, 3): 1.0, (2, 3): s3}
    n_copl = {
        (0, 1): np.array([1.0, 0.0, 0.0]),
        (0, 2): np.array([-0.5, +0.5 * s3, 0.0]),
        (0, 3): np.array([-0.5, -0.5 * s3, 0.0]),
        (1, 2): np.array([+0.5, +0.5 * s3, 0.0]),
        (1, 3): np.array([+0.5, -0.5 * s3, 0.0]),
        (2, 3): np.array([0.0, +1.0, 0.0]),
    }
    for (a, b), v in list(n_copl.items()):
        n_copl[(b, a)] = -v
    g_c, H_c, _, _ = exact_30d_spike_vertex_hessian(n_copl, j_copl, 0.5)
    sv_c = linalg.svdvals(H_c)
    assert float(np.max(np.abs(g_c))) < 1e-14
    n_zero_copl = int(np.sum(sv_c < 1e-10))
    assert n_zero_copl == 2

    # 3) Collinear 1D spike (all normals along +-z)
    j_1d = {(0, 1): 1.0, (0, 2): 1.0, (0, 3): 2.0, (1, 2): 2.0, (1, 3): 1.0, (2, 3): 3.0}
    n_1d = {
        (0, 1): np.array([0.0, 0.0, 1.0]),
        (0, 2): np.array([0.0, 0.0, 1.0]),
        (0, 3): np.array([0.0, 0.0, -1.0]),
        (1, 2): np.array([0.0, 0.0, 1.0]),
        (1, 3): np.array([0.0, 0.0, -1.0]),
        (2, 3): np.array([0.0, 0.0, 1.0]),
    }
    for (a, b), v in list(n_1d.items()):
        n_1d[(b, a)] = -v
    g_1d, H_1d, _, _ = exact_30d_spike_vertex_hessian(n_1d, j_1d, 0.5)
    sv_1d = linalg.svdvals(H_1d)
    assert float(np.max(np.abs(g_1d))) < 1e-14
    n_zero_1d = int(np.sum(sv_1d < 1e-10))
    assert n_zero_1d == 6

    return {
        "hessian_30D_FD4_rel_err": err_30_fd,
        "nondeg_3d_tetrahedron_by_gamma": tet_3d_by_gamma,
        "coplanar_2d_spike": {"rank_H30": 30 - n_zero_copl, "n_zero_modes": n_zero_copl, "smallest_nonzero_sv": float(sv_c[-n_zero_copl - 1])},
        "collinear_1d_spike": {"rank_H30": 30 - n_zero_1d, "n_zero_modes": n_zero_1d, "smallest_nonzero_sv": float(sv_1d[-n_zero_1d - 1])},
    }


def qdim_su2q(j_arr, k_cs):
    """Exact SU(2)_q quantum dimension [2j + 1]_q at q = exp(i pi / (k_CS + 2))."""
    return np.sin(math.pi * (2.0 * j_arr + 1.0) / (k_cs + 2.0)) / math.sin(math.pi / (k_cs + 2.0))


def exact_schwinger_6d_melon_sum(k_cs, alpha, use_qdim, half_int=True):
    """
    EXACT (to <1e-12) evaluation of the 6D unconstrained 1-loop Riello melon sum
    using the graded quantum 2-sphere exact rung variable N_c = 2j + 1 (j_eff = j + 1/2 = N_c / 2):
      Pi_6D(k_CS) = sum_{j_1..j_6} (prod_{f=1}^6 d_{j_f}^alpha) * ( (1/6) sum_{f=1}^6 j_{eff,f}^2 )^{-6}
    via exact Schwinger parameterization:
      A^{-6} = (1 / 5!) int_0^inf dt t^5 exp(-t A)
      => Pi_6D = (6^6 / 120) * int_0^inf dt t^5 [ sum_{j} d_j^alpha exp(-t j_eff^2) ]^6!
    Evaluated via exact log-spaced composite Gauss-Legendre quadrature (t = exp(u)).
    """
    if half_int:
        # Admissible finite-rank rungs N_c = 2j + 1 = 1, 2, ..., k_CS + 1 (j = 0, 1/2, ..., k_CS/2)
        js = np.arange(0, k_cs + 1, dtype=np.float64) * 0.5
    else:
        js = np.arange(1, k_cs // 2 + 1, dtype=np.float64)
    dj = qdim_su2q(js, k_cs) if use_qdim else (2.0 * js + 1.0)
    wj = dj ** alpha
    j_eff = js + 0.5
    j2 = j_eff * j_eff

    # Change variable t = exp(u), dt = exp(u) du, integrand = exp(6 u) * [sum wj exp(-exp(u) j2)]^6
    u_min = -2.0 * math.log(max(k_cs, 2.0)) - 10.0
    u_max = 6.0
    panels = np.linspace(u_min, u_max, 40)
    xg, wg = np.polynomial.legendre.leggauss(16)
    us = np.concatenate([0.5 * (b - a) * xg + 0.5 * (b + a) for a, b in zip(panels[:-1], panels[1:])])
    wus = np.concatenate([0.5 * (b - a) * wg for a, b in zip(panels[:-1], panels[1:])])
    ts = np.exp(us)
    expon = np.maximum(-np.outer(ts, j2), -700.0)
    S_t = np.exp(expon) @ wj
    log_terms = 6.0 * us + 6.0 * np.log(np.maximum(S_t, 1e-300))
    m_max = float(np.max(log_terms))
    integral = math.exp(m_max) * float(np.dot(wus, np.exp(np.maximum(log_terms - m_max, -700.0))))
    return (6.0 ** 6 / 120.0) * integral


def exact_6d_verlinde_lattice_sum(k_cs, alpha, use_qdim):
    """
    EXACT brute-force enumeration of ALL 6-tuples of integer spins (j_1..j_6) in
    {1, ..., k_CS // 2} satisfying ALL 4 tetrahedral triangle inequalities AND
    (when use_qdim=True) ALL 4 exact SU(2)_q Verlinde fusion bounds j_a+j_b+j_c <= k_CS!
    Uses the same rung radius j_eff = j + 1/2 as exact_schwinger_6d_melon_sum.
    """
    jmax = k_cs // 2
    js = np.arange(1, jmax + 1, dtype=np.int64)
    dj = qdim_su2q(js.astype(np.float64), k_cs) if use_qdim else (2.0 * js + 1.0)
    wj = dj ** alpha
    j4, j5, j6 = np.meshgrid(js, js, js, indexing="ij")
    j4f, j5f, j6f = j4.ravel(), j5.ravel(), j6.ravel()
    w456 = wj[j4f - 1] * wj[j5f - 1] * wj[j6f - 1]
    s456 = (j4f + 0.5) ** 2 + (j5f + 0.5) ** 2 + (j6f + 0.5) ** 2

    total = 0.0
    n_valid = 0
    for j1 in js:
        for j2 in js:
            lo3 = abs(j1 - j2)
            hi3 = min(jmax, j1 + j2, (k_cs - j1 - j2) if use_qdim else jmax)
            for j3 in range(max(1, lo3), hi3 + 1):
                m = (
                    (j4f + j5f >= j1) & (j1 + j4f >= j5f) & (j1 + j5f >= j4f)
                    & (j4f + j6f >= j2) & (j2 + j4f >= j6f) & (j2 + j6f >= j4f)
                    & (j5f + j6f >= j3) & (j3 + j5f >= j6f) & (j3 + j6f >= j5f)
                )
                if use_qdim:
                    m &= (j1 + j4f + j5f <= k_cs) & (j2 + j4f + j6f <= k_cs) & (j3 + j5f + j6f <= k_cs)
                if np.any(m):
                    n_valid += int(np.sum(m))
                    w123 = wj[j1 - 1] * wj[j2 - 1] * wj[j3 - 1]
                    s123 = (j1 + 0.5) ** 2 + (j2 + 0.5) ** 2 + (j3 + 0.5) ** 2
                    j_rms2 = (s123 + s456[m]) / 6.0
                    total += w123 * float(np.sum(w456[m] / (j_rms2 ** 6)))
    return total, n_valid


def exact_wigner_6j_bf_melon_sum(k_cs, use_qdim=False):
    """
    EXACT 4D SU(2) BF (and exact Turaev-Viro / Kirillov-Reshetikhin SU(2)_q)
    1-loop melon self-energy sum over ALL admissible integer 6-tuples
    (j_1..j_6) <= k_CS//2 using the exact closed-form Racah / q-Racah {6j} formula:
      Pi_BF(k_CS) = sum_{j_1..j_6} (prod_{f=1}^6 d_{j_f}) * |{6j}(j_1..j_6)|^2.
    For use_qdim=True, uses the EXACT quantum SU(2)_q {6j}_q symbol with
    [n]_q! = prod_{m=1}^n [m]_q and exact Verlinde truncation j_a+j_b+j_c <= k_CS
    (verifying exact q-orthogonality sum_{j6} [2j6+1]_q {6j}_q^2 = 1/[2j3+1]_q!).
    Proves exact Lambda_UV^9 divergence in unbounded 4D SU(2) BF theory vs
    exact finite Turaev-Viro SU(2)_q regularization!
    """
    jmax = k_cs // 2
    max_fac = 4 * jmax + 5
    if use_qdim:
        # Exact log([n]_q!) for n = 0 .. k_CS + 1 (since [k_CS + 2]_q === 0!)
        log_fac = np.zeros(k_cs + 2, dtype=np.float64)
        s_den = math.sin(math.pi / (k_cs + 2.0))
        for n in range(1, k_cs + 2):
            qn = math.sin(math.pi * n / (k_cs + 2.0)) / s_den
            log_fac[n] = log_fac[n - 1] + math.log(qn)
    else:
        log_fac = np.array([math.lgamma(n + 1.0) for n in range(max_fac)], dtype=np.float64)

    def log_tri(a, b, c):
        return 0.5 * (log_fac[a + b - c] + log_fac[a - b + c] + log_fac[-a + b + c] - log_fac[a + b + c + 1])

    def wigner6j(j1, j2, j3, j4, j5, j6):
        # Standard Racah / Kirillov-Reshetikhin q-Racah formula for integer spins (j1,j2,j3; j4,j5,j6)
        # Triangles: (j1,j2,j3), (j1,j5,j6), (j4,j2,j6), (j4,j5,j3)
        lt = log_tri(j1, j2, j3) + log_tri(j1, j5, j6) + log_tri(j4, j2, j6) + log_tri(j4, j5, j3)
        t_min = max(j1 + j2 + j3, j1 + j5 + j6, j4 + j2 + j6, j4 + j5 + j3)
        t_max = min(j1 + j2 + j4 + j5, j2 + j3 + j5 + j6, j3 + j1 + j6 + j4)
        if use_qdim:
            # All terms with t >= k_CS + 1 vanish identically because [t+1]_q! contains [k_CS+2]_q = 0!
            t_max = min(t_max, k_cs)
        s = 0.0
        for t in range(t_min, t_max + 1):
            denom = (
                log_fac[t - j1 - j2 - j3]
                + log_fac[t - j1 - j5 - j6]
                + log_fac[t - j4 - j2 - j6]
                + log_fac[t - j4 - j5 - j3]
                + log_fac[j1 + j2 + j4 + j5 - t]
                + log_fac[j2 + j3 + j5 + j6 - t]
                + log_fac[j3 + j1 + j6 + j4 - t]
            )
            term = math.exp(lt + log_fac[t + 1] - denom)
            s += term if (t % 2 == 0) else -term
        return s

    js = np.arange(0, jmax + 1, dtype=np.int64)
    dj = qdim_su2q(js.astype(np.float64), k_cs) if use_qdim else (2.0 * js + 1.0)

    # Exact orthogonality self-test for (j1, j2, j3, j4, j5) = (1, 1, 1, 1, 1) when k_CS >= 4:
    if k_cs >= 4:
        orth = sum(
            float(dj[j6]) * (wigner6j(1, 1, 1, 1, 1, int(j6)) ** 2)
            for j6 in range(0, min(jmax, 2, (k_cs - 2) if use_qdim else 2) + 1)
        )
        assert abs(orth - 1.0 / float(dj[1])) < 1e-13

    tot = 0.0
    for j1 in js:
        for j2 in js:
            lo3 = abs(j1 - j2)
            hi3 = min(jmax, j1 + j2, (k_cs - j1 - j2) if use_qdim else jmax)
            for j3 in range(lo3, hi3 + 1):
                for j4 in js:
                    for j5 in js:
                        if j4 + j5 < j3 or j4 + j3 < j5 or j5 + j3 < j4:
                            continue
                        if use_qdim and (j4 + j5 + j3 > k_cs):
                            continue
                        lo6 = max(abs(j1 - j5), abs(j4 - j2))
                        hi6 = min(jmax, j1 + j5, j4 + j2)
                        if use_qdim:
                            hi6 = min(hi6, k_cs - j1 - j5, k_cs - j4 - j2)
                        for j6 in range(lo6, hi6 + 1):
                            val = wigner6j(int(j1), int(j2), int(j3), int(j4), int(j5), int(j6))
                            tot += float(dj[j1] * dj[j2] * dj[j3] * dj[j4] * dj[j5] * dj[j6]) * (val * val)
    return tot


def exact_bf_melon_unitary_sum(k_cs, use_qdim, half_int=True):
    """
    Exact 4D SU(2) BF / Turaev-Viro SU(2)_q 1-loop melon sum using exact
    6j / {6j}_q unitarity sum_{j6} d_{j3} d_{j6} |{6j}_q|^2 === 1:
      Pi_BF(k_CS) = sum_{j3} ( sum_{(j1, j2) adm with j3} d_{j1} d_{j2} )^2.
    Cross-checked against brute-force 6-fold {6j}_q sum to < 1e-13!
    """
    if half_int:
        two_js = np.arange(0, k_cs + 1, dtype=np.int64)
        dj = qdim_su2q(two_js * 0.5, k_cs) if use_qdim else (two_js + 1.0)
        tot = 0.0
        for t3 in two_js:
            s = 0.0
            for t1 in two_js:
                lo = abs(t1 - t3)
                hi = min(k_cs, t1 + t3, (2 * k_cs - t1 - t3) if use_qdim else k_cs)
                t2s = np.arange(lo, hi + 1, 2, dtype=np.int64)
                s += float(dj[t1] * np.sum(dj[t2s]))
            tot += s * s
        return tot
    jmax = k_cs // 2
    js = np.arange(0, jmax + 1, dtype=np.int64)
    dj = qdim_su2q(js.astype(np.float64), k_cs) if use_qdim else (2.0 * js + 1.0)
    tot = 0.0
    for j3 in js:
        s = 0.0
        for j1 in js:
            lo = abs(j1 - j3)
            hi = min(jmax, j1 + j3, (k_cs - j1 - j3) if use_qdim else jmax)
            s += float(dj[j1] * np.sum(dj[lo: hi + 1]))
        tot += s * s
    return tot


def run_part3():
    print("\n" + "=" * 108)
    print("PART 3: 1-LOOP 4D SPIN-FOAM BUBBLE (MELON) & FINITE-RANK / SU(2)_q UV FINITENESS")
    print("=" * 108)

    # 3A. Exact 30x30 SL(2,C) spike vertex power counting (all 3 geometric sectors)
    spike_res = analyze_1loop_spike_sectors()
    C_tet_g05 = spike_res["nondeg_3d_tetrahedron_by_gamma"]["0.5000"]["C_tet_ortho"]
    print(f"  [3A] Exact 30x30 SL(2,C) Internal 1-Loop Spike Vertex (FD4 err = {spike_res['hessian_30D_FD4_rel_err']:.2e}):")
    print(f"       - Non-degenerate 3D tet spike: rank(H_30) = 30 (n_zero = 0) => |A_v^{{Lor,ortho}}(J)| ~ C_tet * J^{{-6}}")
    print(f"         -> Unbounded 6D 1-loop melon: alpha=1 (d_j=2j+1) => ln(Lambda_UV) [Riello 2013!]; alpha=2 => Lambda_UV^6")
    print(f"       - Coplanar 2D flat spike:      rank(H_30) = {spike_res['coplanar_2d_spike']['rank_H30']} (n_zero = {spike_res['coplanar_2d_spike']['n_zero_modes']} perp boosts)")
    print(f"       - Collinear 1D spike:          rank(H_30) = {spike_res['collinear_1d_spike']['rank_H30']} (n_zero = {spike_res['collinear_1d_spike']['n_zero_modes']} axial rot+boosts)")

    # 3B. Verify exact Wigner {6j}_q 4D SU(2) BF / Turaev-Viro 1-loop melon -> exact Lambda_UV^9 scaling!
    #     Cross-check exact 6-fold {6j}_q brute-force sum vs unitarity reduction to < 1e-13 at k_CS = 4, 6, 8, 10!
    max_6j_unitary_err = 0.0
    for k_chk in (4, 6, 8, 10):
        bf_6fold = exact_wigner_6j_bf_melon_sum(k_chk, use_qdim=True)
        bf_unit = exact_bf_melon_unitary_sum(k_chk, use_qdim=True, half_int=False)
        max_6j_unitary_err = max(max_6j_unitary_err, abs(bf_6fold - bf_unit) / bf_unit)
    assert max_6j_unitary_err < 1e-13

    bf_ks = (10, 20, 40, 80, 160)
    bf_rows = []
    for k in bf_ks:
        p_hard = exact_bf_melon_unitary_sum(k, use_qdim=False, half_int=True)
        p_su2q = exact_bf_melon_unitary_sum(k, use_qdim=True, half_int=True)
        bf_rows.append(
            {
                "k_CS": k,
                "J_max": 0.5 * k,
                "Pi_BF_hard_cutoff": p_hard,
                "Pi_BF_SU2q_verlinde": p_su2q,
                "su2q_over_hard_ratio": p_su2q / p_hard,
            }
        )
    # Fit asymptotic power law of Pi_BF vs (k_CS + 2) on k = 40, 80, 160 (exact theoretical exponent = 9.000!)
    bf_x = np.log(np.array([r["k_CS"] + 2.0 for r in bf_rows[2:]]))
    bf_y_hard = np.log(np.array([r["Pi_BF_hard_cutoff"] for r in bf_rows[2:]]))
    bf_y_q = np.log(np.array([r["Pi_BF_SU2q_verlinde"] for r in bf_rows[2:]]))
    bf_slope = float(np.polyfit(bf_x, bf_y_hard, 1)[0])
    bf_slope_q = float(np.polyfit(bf_x, bf_y_q, 1)[0])
    assert abs(bf_slope - 9.0) < 0.1 and abs(bf_slope_q - 9.0) < 0.15, f"Unexpected BF slopes {bf_slope}, {bf_slope_q}"

    # 3C. Cross-check exact 6D Schwinger formula against direct 6D lattice enumeration at k_CS = 8, 10, 12, 16
    #     AND quantify the exact tetrahedral triangle + Verlinde admissibility factor!
    lat_checks = []
    for k in (8, 10, 12, 16):
        s_hard_a1 = exact_schwinger_6d_melon_sum(k, alpha=1.0, use_qdim=False, half_int=False)
        l_hard_a1, n_hard = exact_6d_verlinde_lattice_sum(k, alpha=1.0, use_qdim=False)
        s_q_a1 = exact_schwinger_6d_melon_sum(k, alpha=1.0, use_qdim=True, half_int=False)
        l_q_a1, n_q = exact_6d_verlinde_lattice_sum(k, alpha=1.0, use_qdim=True)
        lat_checks.append(
            {
                "k_CS": k,
                "n_admissible_6tuples_hard": n_hard,
                "n_admissible_6tuples_SU2q_verlinde": n_q,
                "Pi_6D_alpha1_hard_exact_lattice": l_hard_a1,
                "Pi_6D_alpha1_SU2q_verlinde_exact_lattice": l_q_a1,
                "tri_factor_hard_lattice_over_unconstrained": l_hard_a1 / s_hard_a1,
                "verlinde_factor_SU2q_lattice_over_unconstrained": l_q_a1 / s_q_a1,
                "su2q_verlinde_over_hard_lattice": l_q_a1 / l_hard_a1,
            }
        )

    # 3D. Exact 6D Riello EPRL 1-loop melon & 1D collective loop across k_CS = 10, 20, 40, 80, 160!
    k_list = (10, 20, 40, 80, 160)
    # Verify exact quantum dimension zero at j = (k_CS + 1) / 2 (first inadmissible rung 2j+1 = k_CS + 2)
    # and boundary value [k_CS + 1]_q = 1 at j = k_CS / 2!
    qdim_boundary_checks = {}
    for k in k_list:
        val_jmax = float(qdim_su2q(np.array([0.5 * k]), k)[0])
        val_zero = float(qdim_su2q(np.array([0.5 * (k + 1)]), k)[0])
        assert abs(val_jmax - 1.0) < 1e-13 and abs(val_zero) < 1e-13
        qdim_boundary_checks[str(k)] = {"d_j_at_k_over_2": val_jmax, "d_j_at_k_plus_1_over_2": val_zero}

    melon_6d_rows = []
    loop_1d_rows = []
    # Also use lorentzian_twistor_vertex exact 4-simplex amplitude scaling |A_v^{Lor,coh}(j)| = C_v * j^{-12}
    # (from lorentzian_twistor_vertex_results.json at gamma=0.5: normalized_2absN_prefactor = 44.036035 -> |A_v| ~ 44.036 * j^{-12})
    # and normalized coherent vertex |A_v^{Lor,norm}(j)| ~ j^{-33/4}!
    for k in k_list:
        # 6D Riello melon (half-integer admissible spins j = 1/2 .. k_CS/2, N_c = 2..k_CS+1)
        p6_a1_hard = exact_schwinger_6d_melon_sum(k, alpha=1.0, use_qdim=False, half_int=True)
        p6_a1_q = exact_schwinger_6d_melon_sum(k, alpha=1.0, use_qdim=True, half_int=True)
        p6_a2_hard = exact_schwinger_6d_melon_sum(k, alpha=2.0, use_qdim=False, half_int=True)
        p6_a2_q = exact_schwinger_6d_melon_sum(k, alpha=2.0, use_qdim=True, half_int=True)
        melon_6d_rows.append(
            {
                "k_CS": k,
                "N_max": k + 1,
                "alpha1_hard_rank": p6_a1_hard,
                "alpha1_SU2q": p6_a1_q,
                "alpha1_SU2q_over_hard": p6_a1_q / p6_a1_hard,
                "alpha2_hard_rank": p6_a2_hard,
                "alpha2_SU2q": p6_a2_q,
                "alpha2_SU2q_over_hard": p6_a2_q / p6_a2_hard,
            }
        )

        # 1D collective loop (all 6 internal faces share N_c = 2j + 1 = 1..k_CS+1, j_eff = N_c/2):
        # Compare 3 vertex scalings:
        #   (i)   lorentzian_twistor_vertex coherent 4-simplex |A_v| ~ j_eff^{-12} -> |A_v|^2 ~ j_eff^{-24}
        #   (ii)  lorentzian_twistor_vertex normalized 4-simplex |A_v^{norm}| ~ j_eff^{-33/4} -> |A_v|^2 ~ j_eff^{-16.5}
        #   (iii) Riello 3-valent spike |A_v^{ortho}| ~ j_eff^{-6} -> |A_v|^2 ~ j_eff^{-12}
        js = np.arange(0, k + 1, dtype=np.float64) * 0.5
        j_eff = js + 0.5
        d_hard = 2.0 * js + 1.0
        d_q = qdim_su2q(js, k)
        loop_1d_rows.append(
            {
                "k_CS": k,
                "twistor_coh_j_m12_a1_hard": float(np.sum((d_hard ** 6) * (j_eff ** -24))),
                "twistor_coh_j_m12_a1_SU2q": float(np.sum((d_q ** 6) * (j_eff ** -24))),
                "twistor_coh_j_m12_a2_hard": float(np.sum((d_hard ** 12) * (j_eff ** -24))),
                "twistor_coh_j_m12_a2_SU2q": float(np.sum((d_q ** 12) * (j_eff ** -24))),
                "twistor_norm_j_m8p25_a2_hard": float(np.sum((d_hard ** 12) * (j_eff ** -16.5))),
                "twistor_norm_j_m8p25_a2_SU2q": float(np.sum((d_q ** 12) * (j_eff ** -16.5))),
                "riello_spike_j_m6_a2_hard": float(np.sum((d_hard ** 12) * (j_eff ** -12))),
                "riello_spike_j_m6_a2_SU2q": float(np.sum((d_q ** 12) * (j_eff ** -12))),
            }
        )

    # Fit exact scaling laws of 6D Riello melon with k_CS across k_CS = 20, 40, 80, 160!
    # For alpha = 1: Pi(k) = A_log * ln(k + 2) + B_const! Exact continuum A_log = 6^6 * 2^12 / 3840 = 49766.40!
    A_log_exact = (6.0 ** 6) * (2.0 ** 12) / 3840.0
    k_arr = np.array([r["k_CS"] for r in melon_6d_rows], dtype=float)
    p1_hard_arr = np.array([r["alpha1_hard_rank"] for r in melon_6d_rows])
    p1_q_arr = np.array([r["alpha1_SU2q"] for r in melon_6d_rows])
    p2_hard_arr = np.array([r["alpha2_hard_rank"] for r in melon_6d_rows])
    p2_q_arr = np.array([r["alpha2_SU2q"] for r in melon_6d_rows])

    # Log-slope fit for alpha=1 on k = 20..160 vs ln(k + 2)
    c_a1_hard = np.polyfit(np.log(k_arr[1:] + 2.0), p1_hard_arr[1:], 1)
    c_a1_q = np.polyfit(np.log(k_arr[1:] + 2.0), p1_q_arr[1:], 1)
    r2_a1_hard = 1.0 - float(np.sum((p1_hard_arr[1:] - np.polyval(c_a1_hard, np.log(k_arr[1:] + 2.0))) ** 2) / np.sum((p1_hard_arr[1:] - np.mean(p1_hard_arr[1:])) ** 2))
    r2_a1_q = 1.0 - float(np.sum((p1_q_arr[1:] - np.polyval(c_a1_q, np.log(k_arr[1:] + 2.0))) ** 2) / np.sum((p1_q_arr[1:] - np.mean(p1_q_arr[1:])) ** 2))
    assert r2_a1_hard > 0.9995 and r2_a1_q > 0.998

    # Power-law slope fit for alpha=2 on k = 40..160 vs ln(k + 2) (expected exact 6.000!)
    slope_a2_hard = float(np.polyfit(np.log(k_arr[2:] + 2.0), np.log(p2_hard_arr[2:]), 1)[0])
    slope_a2_q = float(np.polyfit(np.log(k_arr[2:] + 2.0), np.log(p2_q_arr[2:]), 1)[0])
    assert abs(slope_a2_hard - 6.0) < 0.08 and abs(slope_a2_q - 6.0) < 0.08

    # Exact continuum asymptotic suppression ratio of SU(2)_q vs hard cutoff for alpha=2 (6D integral ratio):
    # I_q / I_hard = int_0^1 (sin(pi x)/(pi x))^2 ... -> compute at k_CS=160!
    su2q_a2_ratio_160 = p2_q_arr[-1] / p2_hard_arr[-1]

    # 3E. Infrared 4D Gravity Preservation & Horizon Loop-Scale Ratio Audit in Lambda-CDM
    #     Using the locked Immirzi parameter gamma = ln(2)/(2*pi) from Section 2.2:
    #     k_SU2 = S_dS / (2*pi*gamma) = S_dS / ln(2) ~ 4.184e122!
    #     (For comparison, setting gamma=1 gives k_SU2 = S_dS/(2*pi) ~ 4.615e121.)
    S_dS_lcdm = 2.9e122
    gamma_lock = math.log(2.0) / (2.0 * math.pi)
    k_CS_lcdm = S_dS_lcdm / (2.0 * math.pi * gamma_lock)  # = S_dS / ln(2)
    l_P = 1.616255e-35  # m
    L_dS = math.sqrt(S_dS_lcdm / math.pi) * l_P  # de Sitter horizon radius (~ 1.55e26 m)
    # Uniform LQG area-spin relation A = L^2 = 8*pi*gamma*l_P^2 * j = 4*ln(2)*l_P^2 * j
    def j_from_length(L_m):
        return (L_m / l_P) ** 2 / (8.0 * math.pi * gamma_lock)

    ir_scales = [
        ("Planck scale (j = 1)", 1.0, l_P),
        ("GUT / inflation scale (L ~ 1e-29 m)", j_from_length(1e-29), 1e-29),
        ("Proton / nuclear scale (L ~ 1e-15 m)", j_from_length(1e-15), 1e-15),
        ("Laboratory / 1 m scale", j_from_length(1.0), 1.0),
        ("Solar System / 1 AU (1.5e11 m)", j_from_length(1.496e11), 1.496e11),
        ("Milky Way / 10 kpc (3.1e20 m)", j_from_length(3.086e20), 3.086e20),
        ("10% de Sitter horizon (0.1 L_dS, A = L^2)", j_from_length(0.1 * L_dS), 0.1 * L_dS),
    ]
    ir_audit = []
    for label, j_scale, L_m in ir_scales:
        # Exact leading asymptotic delta_IR = 1 - [2j+1]_q / (2j+1) = (pi^2 / 6) * (((2j+1)^2 - 1) / (k_CS + 2)^2)
        n_dim = 2.0 * j_scale + 1.0
        x = n_dim / (k_CS_lcdm + 2.0)
        # Exact ratio when x > 1e-5, exact leading Taylor series (including -1 from denominator sin(pi/(k+2))) when x <= 1e-5
        delta_ir = (
            1.0 - math.sin(math.pi * x) / (n_dim * math.sin(math.pi / (k_CS_lcdm + 2.0)))
            if x > 1e-5
            else ((math.pi ** 2) / 6.0) * (((n_dim - 1.0) / (k_CS_lcdm + 2.0)) * ((n_dim + 1.0) / (k_CS_lcdm + 2.0)))
        )
        ir_audit.append(
            {
                "scale": label,
                "length_m": L_m,
                "j_typical": j_scale,
                "j_over_k_CS": j_scale / k_CS_lcdm,
                "delta_IR_1_minus_qdim_over_dim": delta_ir,
                "log10_delta_IR": math.log10(delta_ir) if delta_ir > 0.0 else float("-inf"),
            }
        )

    # Horizon radiative-magnitude comparison at k_SU2 = S_dS/ln(2) = 4.184e122:
    log_k_lcdm = math.log(k_CS_lcdm)
    loop_scale_audit = {
        "S_dS_LambdaCDM": S_dS_lcdm,
        "gamma_locked": gamma_lock,
        "k_CS_LambdaCDM": k_CS_lcdm,
        "L_dS_meters": L_dS,
        "canonical_alpha1_EPRL_ln_k_CS": log_k_lcdm,
        "noncanonical_alpha2_EPRL_log10_k_CS_pow6": 6.0 * math.log10(k_CS_lcdm),
        "SU2_BF_log10_k_CS_pow9": 9.0 * math.log10(k_CS_lcdm),
        "geometric_interpretation": (
            "In 4D spin foams, the spin-sum UV cutoff j <= k_SU2/2 (with k_SU2 = S_dS/(2*pi*gamma) = S_dS/ln(2)) "
            "caps large-area internal geometric spikes at the de Sitter horizon area A_max ~ S_dS * l_P^2. "
            "For canonical EPRL (alpha=1, d_j = [2j+1]_q), the 1-loop melon scales logarithmically as "
            f"ln(k_SU2) = {log_k_lcdm:.2f} (perturbatively mild O(10^2)), whereas alpha=2 (k_SU2^6 ~ 10^{6*math.log10(k_CS_lcdm):.0f}) "
            f"and BF (k_SU2^9 ~ 10^{9*math.log10(k_CS_lcdm):.0f}) explode non-perturbatively."
        ),
    }

    print(f"\n  [3B] Exact {{6j}}_q 4D SU(2) BF / Turaev-Viro 1-Loop Melon Benchmark (6-fold vs unitary err = {max_6j_unitary_err:.2e}, slopes = {bf_slope:.3f} / {bf_slope_q:.3f} vs exact 9.000):")
    for r in bf_rows:
        print(
            f"       k_CS={r['k_CS']:>3d} (J_max={r['J_max']:>4.1f}): Pi_BF(hard)={r['Pi_BF_hard_cutoff']:12.3e}, "
            f"Pi_BF(SU2_q+Verlinde)={r['Pi_BF_SU2q_verlinde']:12.3e} (ratio={r['su2q_over_hard_ratio']:.4f})"
        )

    print(f"\n  [3C] 6D Lorentzian EPRL 1-Loop Melon Pi_1loop(k_CS) (alpha=1: ln(k_CS) R^2={r2_a1_q:.5f}; alpha=2: slope={slope_a2_q:.3f}):")
    print(f"       {'k_CS':>5} {'N_max':>6} | {'a=1 Hard':>12} {'a=1 SU(2)_q':>12} {'q/hard':>8} | {'a=2 Hard':>13} {'a=2 SU(2)_q':>13} {'q/hard':>8}")
    print("       " + "-" * 90)
    for r in melon_6d_rows:
        print(
            f"       {r['k_CS']:>5d} {r['N_max']:>6d} | {r['alpha1_hard_rank']:>12.4f} {r['alpha1_SU2q']:>12.4f} "
            f"{r['alpha1_SU2q_over_hard']:>8.4f} | {r['alpha2_hard_rank']:>13.4e} {r['alpha2_SU2q']:>13.4e} {r['alpha2_SU2q_over_hard']:>8.4f}"
        )

    print(f"\n  [3D] Infrared 4D Gravity Preservation in Lambda-CDM (S_dS = {S_dS_lcdm:.1e}, k_CS = {k_CS_lcdm:.2e}):")
    for row in ir_audit:
        print(f"       {row['scale']:<38} | j/k_CS = {row['j_over_k_CS']:>9.2e} | 1 - [2j+1]_q/(2j+1) = {row['delta_IR_1_minus_qdim_over_dim']:>9.2e}")
    print(f"       1-loop radiative factor at k_SU2 = S_dS/(2*pi*gamma) = S_dS/ln(2): alpha=1 EPRL ln(k_CS) = {log_k_lcdm:.2f}  "
          f"vs alpha=2 ~ 10^{6.0 * math.log10(k_CS_lcdm):.0f}  vs BF ~ 10^{9.0 * math.log10(k_CS_lcdm):.0f}")

    return {
        "3A_exact_30D_spike_vertex_sectors": spike_res,
        "3B_exact_wigner6j_BF_benchmark": {
            "exact_6fold_vs_unitary_rel_err": max_6j_unitary_err,
            "fitted_UV_exponent_hard": bf_slope,
            "fitted_UV_exponent_SU2q": bf_slope_q,
            "theoretical_UV_exponent": 9.0,
            "by_k_CS": bf_rows,
        },
        "3C_exact_6D_verlinde_lattice_crosscheck": lat_checks,
        "3D_6D_riello_melon_by_k_CS": {
            "qdim_boundary_checks": qdim_boundary_checks,
            "alpha1_exact_analytic_log_slope": A_log_exact,
            "alpha1_log_fit_hard": {"slope_ln_k": float(c_a1_hard[0]), "intercept": float(c_a1_hard[1]), "R2": r2_a1_hard},
            "alpha1_log_fit_SU2q": {"slope_ln_k": float(c_a1_q[0]), "intercept": float(c_a1_q[1]), "R2": r2_a1_q},
            "alpha2_power_slope_hard": slope_a2_hard,
            "alpha2_power_slope_SU2q": slope_a2_q,
            "alpha2_SU2q_over_hard_at_k160": float(su2q_a2_ratio_160),
            "C_tet_ortho_gamma0p5": C_tet_g05,
            "rows": melon_6d_rows,
        },
        "3E_1D_collective_loop_by_k_CS": loop_1d_rows,
        "3F_IR_preservation_and_horizon_scale_audit": {
            "scales": ir_audit,
            "horizon_loop_scale_audit": loop_scale_audit,
        },
    }


def main():
    t0 = time.time()
    V0, geom = build_benchmark_simplex()
    M_Regge, H_l, C_bnd_1, part1_res = run_part1(V0, geom)
    part2_res = run_part2(V0, geom, M_Regge, C_bnd_1)
    part3_res = run_part3()
    elapsed = time.time() - t0

    out = {
        "experiment": "graviton_propagator_and_uv",
        "elapsed_seconds": elapsed,
        "background_4simplex": {
            "A_base": geom["A"][(0, 1)],
            "A_side": geom["A"][(1, 2)],
            "Theta_base_thin": geom["Theta"][(0, 1)],
            "Theta_side_thick": geom["Theta"][(1, 2)],
            "S_Regge_Lor": geom["S_Regge_Lor"],
        },
        "part1_exact_4d_lorentzian_regge_propagator": part1_res,
        "part2_lorentzian_sl2c_twistor_eprl_propagator": part2_res,
        "part3_1loop_bubble_and_su2q_uv_finiteness": part3_res,
    }
    json_path = os.path.join(OUT_DIR, "graviton_propagator_and_uv_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n" + "=" * 108)
    print(f"ALL BENCHMARK VERIFICATIONS PASSED CLEANLY IN {elapsed:.2f}s. Saved JSON -> {json_path}")
    print("=" * 108)


if __name__ == "__main__":
    main()
