#!/usr/bin/env python3
"""
Self-contained algebraic and numerical verification script for:
  "Finite Spectral Triples and Chiral Gauge Breaking on an Oriented 4-Simplex"
  (Dillon Berger)

Verifies every theorem, proposition, corollary, matrix identity, anomaly sum,
stabilizer code parameter, KO-dimension 6 axiom, inner-fluctuation Higgs theorem,
single-edge Z_2 flux breaking spectrum, glued-cell averaging unification (8:7:5),
K_5 Kirchhoff Laplacian identity, undirected-weight no-go theorem, regular
4-simplex half-dihedral identity, and two-loop RGE comparison benchmark from
scratch using pure NumPy + standard library only.

Usage:
  python3 -W error anc/verify_k5_spectral_triple.py
"""

import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ANC_DIR = Path(__file__).resolve().parent
PI = math.pi
ETA = np.diag([-1.0, 1.0, 1.0, 1.0])

SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)


def mm(*mats):
    """Matrix product via np.dot (avoids BLAS matmul runtime warnings under -W error)."""
    out = mats[0]
    for m in mats[1:]:
        out = np.dot(out, m)
    return out


def comm(A, B):
    return mm(A, B) - mm(B, A)


def anticomm(A, B):
    return mm(A, B) + mm(B, A)


def block_diag2(A, B):
    na, nb = A.shape[0], B.shape[0]
    out = np.zeros((na + nb, na + nb), dtype=np.complex128)
    out[:na, :na] = A
    out[na:, na:] = B
    return out


def mdot(u, v):
    return float(np.dot(u, np.dot(ETA, v)))


# ==============================================================================
# EXACT PAULI-ALGEBRA ENGINE (EXACT ON FULL 2^n HILBERT SPACE, ZERO SCIPY!)
# Representation: sum of coeff * X^{x_mask} Z^{z_mask} (qubit k at bit n-1-k).
# Exact product: (X^x1 Z^z1)(X^x2 Z^z2) = (-1)^{popcount(z1 & x2)} X^{x1^x2} Z^{z1^z2}.
# ==============================================================================

def pauli_mul_term(k1, k2):
    x1, z1 = k1
    x2, z2 = k2
    sgn = -1.0 if ((z1 & x2).bit_count() & 1) else 1.0
    return (x1 ^ x2, z1 ^ z2), sgn


def psum_add(a, b, scale=1.0):
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, 0.0j) + scale * v
        if abs(nv) > 1e-14:
            out[k] = nv
        elif k in out:
            del out[k]
    return out


def psum_mul(a, b):
    out = {}
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            k, sgn = pauli_mul_term(k1, k2)
            out[k] = out.get(k, 0.0j) + sgn * v1 * v2
    return {k: v for k, v in out.items() if abs(v) > 1e-14}


def psum_comm(a, b):
    out = {}
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            x1, z1 = k1
            x2, z2 = k2
            p12 = (z1 & x2).bit_count() & 1
            p21 = (z2 & x1).bit_count() & 1
            if p12 != p21:
                k = (x1 ^ x2, z1 ^ z2)
                sgn = -2.0 if p12 else 2.0
                out[k] = out.get(k, 0.0j) + sgn * v1 * v2
    return {k: v for k, v in out.items() if abs(v) > 1e-14}


def psum_max_abs(a):
    return max((abs(v) for v in a.values()), default=0.0)


def psum_jw_gammas(n_qubits):
    """Return 2*n_qubits exact Hermitian Clifford generators gamma_0..gamma_{2n-1} as Pauli dicts."""
    gam = []
    for k in range(n_qubits):
        bit_k = 1 << (n_qubits - 1 - k)
        z_pref = sum(1 << (n_qubits - 1 - j) for j in range(k))
        gam.append({(bit_k, z_pref): 1.0 + 0.0j})            # Z^k X I^{n-1-k}
        gam.append({(bit_k, z_pref | bit_k): 1.0j})          # Z^k Y I^{n-1-k} = i Z^k X Z I^{n-1-k}
    return gam


def pauli_to_dense(n_qubits, pdict):
    """Convert Pauli sum on n_qubits to dense 2^n x 2^n complex128 matrix (fast vectorized)."""
    dim = 1 << n_qubits
    M = np.zeros((dim, dim), dtype=np.complex128)
    idx = np.arange(dim, dtype=np.int64)
    for (xm, zm), coeff in pdict.items():
        # Action on ket |j>: X^xm Z^zm |j> = (-1)^{popcount(j & zm)} |j ^ xm>
        if zm == 0:
            phases = np.ones(dim, dtype=np.float64)
        else:
            # Fast vectorized popcount parity for up to 12 bits
            v = idx & zm
            v ^= v >> 8
            v ^= v >> 4
            v ^= v >> 2
            v ^= v >> 1
            phases = np.where((v & 1) == 0, 1.0, -1.0)
        M[idx ^ xm, idx] += coeff * phases
    return M


def apply_pauli_dict(n_qubits, pdict, V):
    """Apply Pauli sum on n_qubits directly to a (2^n, m) matrix V without building 2^n x 2^n dense."""
    dim = 1 << n_qubits
    idx = np.arange(dim, dtype=np.int64)
    out = np.zeros_like(V, dtype=np.complex128)
    for (xm, zm), coeff in pdict.items():
        j = idx ^ xm
        if zm == 0:
            phases = 1.0
        else:
            v = j & zm
            v ^= v >> 8
            v ^= v >> 4
            v ^= v >> 2
            v ^= v >> 1
            phases = np.where((v & 1) == 0, 1.0, -1.0)[:, None]
        out += coeff * (phases * V[j, :])
    return out


# ==============================================================================
# PURE-NUMPY RK4 ODE SOLVER, BISECTION ROOT FINDER & GOLDEN-SECTION MINIMIZER
# ==============================================================================

def rk4_integrate(rhs, t0, t1, y0, n_steps=4000):
    y = np.array(y0, dtype=np.float64)
    h = (t1 - t0) / n_steps
    t = t0
    for _ in range(n_steps):
        k1 = np.array(rhs(t, y), dtype=np.float64)
        k2 = np.array(rhs(t + 0.5 * h, y + 0.5 * h * k1), dtype=np.float64)
        k3 = np.array(rhs(t + 0.5 * h, y + 0.5 * h * k2), dtype=np.float64)
        k4 = np.array(rhs(t + h, y + h * k3), dtype=np.float64)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += h
    return y


def bisect_root(fn, lo, hi, tol=1e-12, maxiter=100):
    flo, fhi = fn(lo), fn(hi)
    assert flo * fhi <= 0.0
    for _ in range(maxiter):
        mid = 0.5 * (lo + hi)
        fmid = fn(mid)
        if abs(fmid) < tol or 0.5 * (hi - lo) < tol:
            return mid
        if flo * fmid <= 0.0:
            hi, fhi = mid, fmid
        else:
            lo, flo = mid, fmid
    return 0.5 * (lo + hi)


def golden_minimize(fn, a, b, tol=1e-12):
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = fn(c), fn(d)
    while abs(b - a) > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = fn(d)
    x = 0.5 * (a + b)
    return x, fn(x)


# ==============================================================================
# SHARED UNIFIED CONVENTIONS:
#   Vertices V = {0, 1, 2, 3, 4} of K_5:
#     F = {0, 1, 2}: future / color SU(3)_c, eps = +1, Y = -1/3
#     P = {3, 4}:    past   / weak  SU(2)_L, eps = -1, Y = +1/2
# ==============================================================================

def build_su5_generators_unified():
    """
    24 orthonormal Hermitian generators of su(5) with Tr(X_A X_B) = (1/2) delta_{AB}:
      0..7   : SU(3)_c on vertices {0, 1, 2}
      8..10  : SU(2)_L on vertices {3, 4}
      11     : U(1)_Y (GUT-normalized sqrt(3/5) * diag(-1/3,-1/3,-1/3,+1/2,+1/2))
      12..23 : 12 broken X, Y bridges between {0,1,2} and {3,4}
    """
    gm3 = [
        np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.complex128) / 2.0,
        np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=np.complex128) / 2.0,
        np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=np.complex128) / 2.0,
        np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=np.complex128) / 2.0,
        np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], dtype=np.complex128) / 2.0,
        np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.complex128) / 2.0,
        np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=np.complex128) / 2.0,
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=np.complex128) / (2.0 * math.sqrt(3.0)),
    ]
    gens, names = [], []
    for k, g in enumerate(gm3):
        M = np.zeros((5, 5), dtype=np.complex128)
        M[:3, :3] = g
        gens.append(M)
        names.append(f"SU3_T{k+1}")
    for lbl, p in [("SU2_T1", 0.5 * SX), ("SU2_T2", 0.5 * SY), ("SU2_T3", 0.5 * SZ)]:
        M = np.zeros((5, 5), dtype=np.complex128)
        M[3:, 3:] = p
        gens.append(M)
        names.append(lbl)
    Y_raw = np.diag([-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, +0.5, +0.5]).astype(np.complex128)
    gens.append(math.sqrt(3.0 / 5.0) * Y_raw)
    names.append("U1_Y_gut")
    for i in (0, 1, 2):
        for j in (3, 4):
            S = np.zeros((5, 5), dtype=np.complex128)
            S[i, j] = 0.5; S[j, i] = 0.5
            A = np.zeros((5, 5), dtype=np.complex128)
            A[i, j] = -0.5j; A[j, i] = 0.5j
            gens.extend([S, A])
            names.extend([f"XY({i},{j})_s", f"XY({i},{j})_a"])

    gram = np.array([[np.real(np.trace(mm(A, B))) for B in gens] for A in gens])
    assert float(np.max(np.abs(gram - 0.5 * np.eye(24)))) < 1e-14

    f_abc = np.zeros((24, 24, 24), dtype=np.float64)
    for A in range(24):
        for B in range(24):
            cab = comm(gens[A], gens[B])
            for C in range(24):
                f_abc[A, B, C] = float(np.real(-2.0j * np.trace(mm(cab, gens[C]))))
    return gens, names, f_abc, Y_raw


def fermionic_ops_jw(n_modes=5):
    c_s = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    cd_s = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    cs, cds = [], []
    for k in range(n_modes):
        oc = np.array([[1.0]], dtype=np.complex128)
        ocd = np.array([[1.0]], dtype=np.complex128)
        for j in range(n_modes):
            if j < k:
                oc = np.kron(oc, SZ)
                ocd = np.kron(ocd, SZ)
            elif j == k:
                oc = np.kron(oc, c_s)
                ocd = np.kron(ocd, cd_s)
            else:
                oc = np.kron(oc, I2)
                ocd = np.kron(ocd, I2)
        cs.append(oc)
        cds.append(ocd)
    return cs, cds


def lift_u5(M, c5, cd5):
    dim = c5[0].shape[0]
    out = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(5):
        for j in range(5):
            if abs(M[i, j]) > 1e-15:
                out += M[i, j] * mm(cd5[i], c5[j])
    return out


# ==============================================================================
# SECTION 2: ORIENTED K_5 LIE ALGEBRA, HYPERCHARGE SPLITTING & GLOBAL Z_6
# ==============================================================================

def verify_section2_lie_algebra_and_splitting():
    print("=== SECTION 2: Oriented K_5 Lie Algebra, Hypercharge Splitting & Global Z_6 ===")
    gens, names, f_abc, Y_raw = build_su5_generators_unified()
    E_23 = np.diag([+1.0, +1.0, +1.0, -1.0, -1.0]).astype(np.complex128)
    E_23_tr = E_23 - (np.trace(E_23) / 5.0) * np.eye(5, dtype=np.complex128)
    hypercharge_id_err = float(np.max(np.abs(E_23_tr + (12.0 / 5.0) * Y_raw)))
    assert hypercharge_id_err < 1e-15

    # Centralizers for 2 -> 3 vs 1 -> 4
    def centralizer_spectrum(E_diag):
        E_mat = np.diag(E_diag).astype(np.complex128)
        M2 = np.array([
            [float(np.real(2.0 * np.trace(mm(comm(E_mat, X).conj().T, comm(E_mat, Y))))) for Y in gens]
            for X in gens
        ])
        eigs = np.sort(np.real(np.linalg.eigvalsh(M2)))
        return int(np.sum(np.abs(eigs) < 1e-12)), int(np.sum(np.abs(eigs - 4.0) < 1e-12))

    n23_0, n23_4 = centralizer_spectrum([1, 1, 1, -1, -1])
    n14_0, n14_4 = centralizer_spectrum([1, 1, 1, 1, -1])
    assert (n23_0, n23_4) == (12, 12) and (n14_0, n14_4) == (16, 8)

    # Quartic trace minimum Tr(Phi^4) on normalized traceless diagonal su(5) (Tr(Phi^2) = 1):
    # 3+2 gives 7/30 (unique global minimum), vs. 2+2+1 (1/4), 3+1+1 (1/2), 4+1 (13/20).
    def quartic_rho4(diag_vals):
        v = np.array(diag_vals, dtype=np.float64)
        v = v - np.mean(v)
        v = v / np.linalg.norm(v)
        return float(np.sum(v ** 4))

    rho4_32 = quartic_rho4([1.0, 1.0, 1.0, -1.0, -1.0])
    rho4_221 = quartic_rho4([1.0, 1.0, -1.0, -1.0, 0.0])
    rho4_311 = quartic_rho4([0.0, 0.0, 0.0, 1.0, -1.0])
    rho4_41 = quartic_rho4([1.0, 1.0, 1.0, 1.0, -1.0])
    assert abs(rho4_32 - 7.0 / 30.0) < 1e-15
    assert abs(rho4_221 - 0.25) < 1e-15
    assert abs(rho4_311 - 0.5) < 1e-15
    assert abs(rho4_41 - 13.0 / 20.0) < 1e-15

    rng_q = np.random.default_rng(42)
    best_rho4 = 1e9
    for _ in range(80):
        x = rng_q.standard_normal(5)
        for _step in range(250):
            x = x - np.mean(x)
            x = x / np.linalg.norm(x)
            grad = 4.0 * (x ** 3)
            grad = grad - np.mean(grad)
            grad = grad - np.dot(grad, x) * x
            x = x - 0.1 * grad
        x = x - np.mean(x)
        x = x / np.linalg.norm(x)
        val = float(np.sum(x ** 4))
        if val < best_rho4:
            best_rho4 = val
    rho4_min_err = abs(best_rho4 - 7.0 / 30.0)
    assert rho4_min_err < 1e-13

    # Exact Cl(20) defect vs complete Cl(24) (4096D) in Pauli-algebra representation
    edges = [(a, b) for a in range(5) for b in range(a + 1, 5)]
    cw = []
    for k in range(1, 5):
        H = np.zeros((5, 5), dtype=np.complex128)
        for j in range(k):
            H[j, j] = 1.0
        H[k, k] = -float(k)
        H /= math.sqrt(2.0 * k * (k + 1.0))
        cw.append(H)
    for a, b in edges:
        S = np.zeros((5, 5), dtype=np.complex128); S[a, b] = 0.5; S[b, a] = 0.5
        A = np.zeros((5, 5), dtype=np.complex128); A[a, b] = -0.5j; A[b, a] = 0.5j
        cw.extend([S, A])
    f_cw = np.zeros((24, 24, 24), dtype=np.float64)
    for A in range(24):
        for B in range(24):
            cab = comm(cw[A], cw[B])
            for C in range(24):
                f_cw[A, B, C] = float(np.real(-2.0j * np.trace(mm(cab, cw[C]))))

    # Cl(20): omitting the 4 Cartans breaks Lie closure by 0.50 (exact check across ALL 276 pairs)
    gam20 = psum_jw_gammas(10)
    T20 = []
    for A in range(24):
        T = {}
        for m in range(20):
            for n in range(m + 1, 20):
                val = f_cw[A, 4 + m, 4 + n]
                if abs(val) > 1e-12:
                    T = psum_add(T, psum_mul(gam20[m], gam20[n]), -0.5j * val)
        T20.append(T)
    cl20_defect = 0.0
    cl20_pairs_tested = 0
    for A in range(24):
        for B in range(A + 1, 24):
            cl20_pairs_tested += 1
            lhs = psum_comm(T20[A], T20[B])
            rhs = {}
            for C in range(24):
                if abs(f_cw[A, B, C]) > 1e-12:
                    rhs = psum_add(rhs, T20[C], 1.0j * f_cw[A, B, C])
            diff = psum_add(lhs, rhs, -1.0)
            if diff:
                M_diff = pauli_to_dense(10, diff)
                cl20_defect = max(cl20_defect, float(np.max(np.abs(M_diff))))
    assert cl20_pairs_tested == 276 and abs(cl20_defect - 0.5) < 1e-12

    # Cl(24) (4096D): exact su(5) closure across all 276 pairs, C_2 = 15 I_4096, D_K^2 = 10 I_4096, [D_K, T_A] = 0
    gam24 = psum_jw_gammas(12)
    T24 = []
    for A in range(24):
        T = {}
        for m in range(24):
            for n in range(m + 1, 24):
                val = f_cw[A, m, n]
                if abs(val) > 1e-12:
                    T = psum_add(T, psum_mul(gam24[m], gam24[n]), -0.5j * val)
        T24.append(T)
    cl24_lie_err = 0.0
    for A in range(24):
        for B in range(A + 1, 24):
            lhs = psum_comm(T24[A], T24[B])
            rhs = {}
            for C in range(24):
                if abs(f_cw[A, B, C]) > 1e-12:
                    rhs = psum_add(rhs, T24[C], 1.0j * f_cw[A, B, C])
            cl24_lie_err = max(cl24_lie_err, psum_max_abs(psum_add(lhs, rhs, -1.0)))

    C2_24 = {}
    for T in T24:
        C2_24 = psum_add(C2_24, psum_mul(T, T), 1.0)
    cl24_c2_err = psum_max_abs(psum_add(C2_24, {(0, 0): 15.0 + 0.0j}, -1.0))

    DK = {}
    n_triples_cw = 0
    for A in range(24):
        for B in range(A + 1, 24):
            for C in range(B + 1, 24):
                val = f_cw[A, B, C]
                if abs(val) > 1e-12:
                    n_triples_cw += 1
                    gABC = psum_mul(psum_mul(gam24[A], gam24[B]), gam24[C])
                    DK = psum_add(DK, gABC, 1.0j * val / math.sqrt(2.0))
    DK2 = psum_mul(DK, DK)
    dk2_err = psum_max_abs(psum_add(DK2, {(0, 0): 10.0 + 0.0j}, -1.0))
    dk_comm_err = max(psum_max_abs(psum_comm(DK, T)) for T in T24)

    # Also verify D_K^2 = 10 I_4096 in the SM-adapted orthonormal basis (68 nonzero ordered triples)
    DK_sm = {}
    n_triples_sm = 0
    for A in range(24):
        for B in range(A + 1, 24):
            for C in range(B + 1, 24):
                val = f_abc[A, B, C]
                if abs(val) > 1e-12:
                    n_triples_sm += 1
                    gABC = psum_mul(psum_mul(gam24[A], gam24[B]), gam24[C])
                    DK_sm = psum_add(DK_sm, gABC, 1.0j * val / math.sqrt(2.0))
    dk2_sm_err = psum_max_abs(psum_add(psum_mul(DK_sm, DK_sm), {(0, 0): 10.0 + 0.0j}, -1.0))
    assert n_triples_cw == 66 and n_triples_sm == 68
    assert cl24_lie_err < 1e-13 and cl24_c2_err < 1e-13 and dk2_err < 1e-13 and dk2_sm_err < 1e-13 and dk_comm_err < 1e-13

    # Faithful global group quotient kernel in SU(3) x SU(2) x U(1)_Y on all 32 states of Lambda*(C^5)
    c5, cd5 = fermionic_ops_jw(5)
    T8_diag = np.real(np.diag(lift_u5(gens[7], c5, cd5)))
    T3_diag = np.real(np.diag(lift_u5(gens[10], c5, cd5)))
    Y_diag = np.real(np.diag(lift_u5(Y_raw, c5, cd5)))
    kernel_elements = []
    for a in range(3):
        for b in range(2):
            for k in range(6):
                phases = np.exp(1.0j * (a * (4.0 * PI / math.sqrt(3.0)) * T8_diag
                                        + b * (2.0 * PI) * T3_diag
                                        + k * (2.0 * PI) * Y_diag))
                if float(np.max(np.abs(phases - 1.0))) < 1e-12:
                    kernel_elements.append((a, b, k))
    assert len(kernel_elements) == 6
    z6_err = float(np.max(np.abs(np.exp(1.0j * ((4.0 * PI / math.sqrt(3.0)) * T8_diag + 2.0 * PI * T3_diag + 2.0 * PI * Y_diag)) - 1.0)))
    assert z6_err < 1e-13

    # Exact spacelike Lorentzian 2 -> 3 4-simplex benchmark (R=1, T=0.35, A_ff == A_pp)
    R, T_b = 1.0, 0.35
    Z_b = (3.0 * math.sqrt(3.0) / 4.0) / math.sqrt(1.0 - T_b * T_b)
    verts = np.array([
        [0.0, R, 0.0, 0.0],
        [0.0, -0.5 * R, +0.5 * math.sqrt(3.0) * R, 0.0],
        [0.0, -0.5 * R, -0.5 * math.sqrt(3.0) * R, 0.0],
        [T_b, 0.0, 0.0, +Z_b],
        [T_b, 0.0, 0.0, -Z_b],
    ], dtype=float)
    N_out, V3, eps_time = [], [], []
    for a in range(5):
        oth = [k for k in range(5) if k != a]
        E3 = np.vstack([verts[oth[1]] - verts[oth[0]], verts[oth[2]] - verts[oth[0]], verts[oth[3]] - verts[oth[0]]])
        cov = np.array([((-1.0) ** mu) * np.linalg.det(E3[:, [c for c in range(4) if c != mu]]) for mu in range(4)])
        vec = np.dot(ETA, cov)
        if mdot(vec, verts[a] - verts[oth[0]]) < 0.0:
            vec = -vec
        n2 = mdot(vec, vec)
        assert n2 < 0.0
        V3.append(math.sqrt(-n2) / 6.0)
        n_unit = vec / math.sqrt(-n2)
        N_out.append(n_unit)
        eps_time.append(+1 if n_unit[0] > 0 else -1)
    closure_err = float(np.linalg.norm(np.sum(np.array(V3)[:, None] * np.array(N_out), axis=0)))
    assert eps_time == [1, 1, 1, -1, -1] and closure_err < 1e-14

    print(f"  E_tr == -(12/5) Y err = {hypercharge_id_err:.2e}, centralizer 2->3: {n23_0}/{n23_4}, 1->4: {n14_0}/{n14_4}; (3+2) min Tr(Phi^4) = 7/30 (err = {rho4_min_err:.2e})")
    print(f"  Cl(20) defect ({cl20_pairs_tested} pairs) = {cl20_defect:.2f}; Cl(24) (CW {n_triples_cw} / SM {n_triples_sm} triples) Lie err = {cl24_lie_err:.2e}, C2(15) err = {cl24_c2_err:.2e}, DK^2(10) err = {dk2_err:.2e} / {dk2_sm_err:.2e}, [DK,T]={dk_comm_err:.2e}")
    print(f"  Global Z_6 kernel order = {len(kernel_elements)} (err = {z6_err:.2e}); Lorentzian 2->3 closure err = {closure_err:.2e}")
    return {
        "hypercharge_id_err": hypercharge_id_err,
        "centralizer_2to3": {"unbroken": n23_0, "broken": n23_4},
        "centralizer_1to4": {"unbroken": n14_0, "broken": n14_4},
        "quartic_trace_min_3plus2": {
            "rho4_32": rho4_32, "rho4_221": rho4_221, "rho4_311": rho4_311, "rho4_41": rho4_41,
            "numerical_global_min": best_rho4, "residual_from_7_over_30": rho4_min_err,
        },
        "cl20_pairs_tested": cl20_pairs_tested,
        "cl20_missing_cartan_defect": cl20_defect,
        "cl24_n_triples_cw": n_triples_cw,
        "cl24_n_triples_sm": n_triples_sm,
        "cl24_lie_err": cl24_lie_err,
        "cl24_c2_err": cl24_c2_err,
        "cl24_dk2_err": dk2_err,
        "cl24_dk2_sm_err": dk2_sm_err,
        "cl24_dk_comm_err": dk_comm_err,
        "global_z6_kernel_order": len(kernel_elements),
        "global_z6_kernel_elements": kernel_elements,
        "z6_generator_err": z6_err,
        "lorentzian_2to3_closure_err": closure_err,
        "lorentzian_2to3_eps": eps_time,
    }


# ==============================================================================
# SECTION 3: 32-STATE FERMIONIC MODULE & [[10, 4, 2]] D_5-CYCLIC STABILIZER CODE
# ==============================================================================

def build_k5_bksf(ordering="cyclic"):
    edges = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    edge_idx = {e: k for k, e in enumerate(edges)}
    if ordering == "lex":
        inc_order = {v: [e for e in edges if v in e] for v in range(5)}
    elif ordering == "cyclic":
        rank_at = {v: {} for v in range(5)}
        for c in range(2):
            step = c + 1
            for v in range(5):
                u = (v + step) % 5
                e = (min(v, u), max(v, u))
                rank_at[v][e] = c
                rank_at[u][e] = 2 + c
        inc_order = {v: [e for e, _ in sorted(rank_at[v].items(), key=lambda kv: kv[1])] for v in range(5)}
    else:
        raise ValueError(ordering)

    Ax = np.zeros((10, 10), dtype=np.uint8)
    Az = np.zeros((10, 10), dtype=np.uint8)
    edge_ranks = {}
    for eid, e in enumerate(edges):
        u, v = e
        ku, kv = inc_order[u].index(e), inc_order[v].index(e)
        edge_ranks[e] = (ku, kv)
        Ax[eid, eid] = 1
        for ez in inc_order[u][:ku]:
            Az[eid, edge_idx[ez]] ^= 1
        for ez in inc_order[v][:kv]:
            Az[eid, edge_idx[ez]] ^= 1

    loops = [(0, 3, 4), (1, 3, 4), (2, 3, 4), (0, 1, 4), (0, 2, 4), (1, 2, 4)]
    Hx = np.zeros((6, 10), dtype=np.uint8)
    Hz = np.zeros((6, 10), dtype=np.uint8)
    nontree_cols = []
    for r, (a, b, c) in enumerate(loops):
        e1, e2, e3 = edge_idx[(a, b)], edge_idx[(b, c)], edge_idx[(a, c)]
        Hx[r] = Ax[e1] ^ Ax[e2] ^ Ax[e3]
        Hz[r] = Az[e1] ^ Az[e2] ^ Az[e3]
        nontree_cols.append(e1)
    nontree_cols = np.array(nontree_cols, dtype=np.int64)
    comm_mat = (mm(Hx.astype(np.int64), Hz.T.astype(np.int64)) + mm(Hz.astype(np.int64), Hx.T.astype(np.int64))) % 2
    assert np.all(comm_mat == 0)
    assert np.array_equal(Hx[:, nontree_cols], np.eye(6, dtype=np.uint8))

    def bit(k):
        return 1 << (9 - k)

    Z_edges = [{(0, bit(k)): 1.0 + 0.0j} for k in range(10)]
    X_edges = [{(bit(k), 0): 1.0 + 0.0j} for k in range(10)]
    Y_edges = [{(bit(k), bit(k)): 1.0j} for k in range(10)]
    B_p = [{(0, sum(bit(edge_idx[e]) for e in inc_order[v])): 1.0 + 0.0j} for v in range(5)]

    A_p = {}
    for e in edges:
        u, v = e
        ku, kv = edge_ranks[e]
        zm = sum(bit(edge_idx[ez]) for ez in (set(inc_order[u][:ku]) | set(inc_order[v][:kv])))
        A_p[e] = {(bit(edge_idx[e]), zm): 1.0 + 0.0j}

    all_tris = [(a, b, c) for a in range(5) for b in range(a + 1, 5) for c in range(b + 1, 5)]
    W_p = {}
    for (a, b, c) in all_tris:
        W = psum_mul(psum_mul(A_p[(a, b)], A_p[(b, c)]), A_p[(a, c)])
        W = {k: (+1.0j) * v for k, v in W.items()}
        assert psum_max_abs(psum_add(psum_mul(W, W), {(0, 0): 1.0 + 0.0j}, -1.0)) < 1e-14
        W_p[(a, b, c)] = W
    L_p = [W_p[t] for t in loops]

    # Link-local E_{uv} as Pauli sums on 1024D (compact and exact!)
    I_p = {(0, 0): 1.0 + 0.0j}
    E_p = {}
    for u in range(5):
        E_p[(u, u)] = psum_add(psum_add({}, I_p, 0.5), B_p[u], -0.5)
        for v in range(u + 1, 5):
            # E_{uv} = (i/4)(I - B_u) A_{uv} (I - B_v)
            p_u = psum_add(I_p, B_p[u], -1.0)
            p_v = psum_add(I_p, B_p[v], -1.0)
            Euv = psum_mul(psum_mul(p_u, A_p[(u, v)]), p_v)
            Euv = {k: 0.25j * val for k, val in Euv.items()}
            E_p[(u, v)] = Euv
            # Hermitian conjugate of coeff * X^x Z^z is conj(coeff) * (-1)^{popcount(x & z)} X^x Z^z
            E_p[(v, u)] = {
                (xm, zm): np.conj(val) * (-1.0 if ((xm & zm).bit_count() & 1) else 1.0)
                for (xm, zm), val in Euv.items()
            }

    # Simultaneous eigendecomposition of the 6 commuting L_p -> 64 sectors (16D each)
    S_flux_p = {}
    for r, L in enumerate(L_p):
        proj = psum_add(psum_add({}, I_p, 0.5), L, -0.5)
        S_flux_p = psum_add(S_flux_p, proj, float(1 << r))
    S_flux_dense = pauli_to_dense(10, S_flux_p)
    ev, evec = np.linalg.eigh(0.5 * (S_flux_dense + S_flux_dense.conj().T))
    sids = np.round(np.real(ev)).astype(int)
    sector_bases = {sid: evec[:, sids == sid] for sid in range(64)}
    assert all(V.shape == (1024, 16) for V in sector_bases.values())

    w_min_edges = {e: 1 + min(ku, 3 - ku) + min(kv, 3 - kv) for e, (ku, kv) in edge_ranks.items()}
    return {
        "ordering": ordering, "edges": edges, "edge_idx": edge_idx,
        "inc_order": inc_order, "edge_ranks": edge_ranks, "w_min_edges": w_min_edges,
        "Hx": Hx, "Hz": Hz, "nontree_cols": nontree_cols,
        "Z_edges": Z_edges, "X_edges": X_edges, "Y_edges": Y_edges,
        "B_p": B_p, "A_p": A_p, "all_tris": all_tris, "W_p": W_p,
        "loops": loops, "L_p": L_p, "E_p": E_p, "sector_bases": sector_bases,
    }


def check_pauli_weight(k5, weight, mode="full"):
    Hx, Hz, nt = k5["Hx"].astype(np.int64), k5["Hz"].astype(np.int64), k5["nontree_cols"]
    if mode == "full":
        pat_x = np.array([1, 0, 1], dtype=np.uint8)
        pat_z = np.array([0, 1, 1], dtype=np.uint8)
        grid = np.array(list(itertools.product([0, 1, 2], repeat=weight)), dtype=np.int64)
        gx_tab, gz_tab, n_pat = pat_x[grid], pat_z[grid], 3 ** weight
    elif mode == "Z":
        gx_tab, gz_tab, n_pat = np.zeros((1, weight), dtype=np.uint8), np.ones((1, weight), dtype=np.uint8), 1
    elif mode == "X":
        gx_tab, gz_tab, n_pat = np.ones((1, weight), dtype=np.uint8), np.zeros((1, weight), dtype=np.uint8), 1
    elif mode == "Y":
        gx_tab, gz_tab, n_pat = np.ones((1, weight), dtype=np.uint8), np.ones((1, weight), dtype=np.uint8), 1
    else:
        raise ValueError(mode)

    combos = list(itertools.combinations(range(10), weight))
    total = len(combos) * n_pat
    n_comm = n_stab = n_log = 0
    examples = []
    edges = k5["edges"]
    batch_combos = max(1, 2000 // n_pat)
    for start in range(0, len(combos), batch_combos):
        sub = combos[start: start + batch_combos]
        B = len(sub) * n_pat
        X = np.zeros((B, 10), dtype=np.uint8)
        Z = np.zeros((B, 10), dtype=np.uint8)
        for bi, cols in enumerate(sub):
            r0, r1 = bi * n_pat, (bi + 1) * n_pat
            for j, c in enumerate(cols):
                X[r0:r1, c] = gx_tab[:, j]
                Z[r0:r1, c] = gz_tab[:, j]
        syn = (mm(X.astype(np.int64), Hz.T) + mm(Z.astype(np.int64), Hx.T)) & 1
        zero_mask = np.all(syn == 0, axis=1)
        if not np.any(zero_mask):
            continue
        Xc, Zc = X[zero_mask], Z[zero_mask]
        n_comm += int(Xc.shape[0])
        coeff = Xc[:, nt].astype(np.int64)
        in_S = np.all((mm(coeff, Hx) & 1) == Xc, axis=1) & np.all((mm(coeff, Hz) & 1) == Zc, axis=1)
        n_stab += int(np.sum(in_S))
        log_idx = np.where(~in_S)[0]
        n_log += int(len(log_idx))
        if len(examples) < 4:
            for idx in log_idx[: 4 - len(examples)]:
                terms = []
                for eid in range(10):
                    xv, zv = int(Xc[idx, eid]), int(Zc[idx, eid])
                    if xv or zv:
                        lbl = "Y" if (xv and zv) else ("X" if xv else "Z")
                        terms.append(f"{lbl}_{edges[eid]}")
                examples.append(" ".join(terms))
    return {"weight": weight, "mode": mode, "total": total, "n_commuting": n_comm, "n_in_S": n_stab, "n_logical": n_log, "examples": examples}


def kl_audit_pauli(n_qubits, p_ops, V_sub):
    d_code = V_sub.shape[1]
    I_code = np.eye(d_code, dtype=np.complex128)
    EV = [apply_pauli_dict(n_qubits, op, V_sub) for op in p_ops]
    max_frob = 0.0
    for a in range(len(p_ops)):
        for b in range(a, len(p_ops)):
            M = mm(EV[a].conj().T, EV[b])
            c = np.trace(M) / d_code
            max_frob = max(max_frob, float(np.linalg.norm(M - c * I_code, "fro")))
    return max_frob


def verify_section3_stabilizer_code_and_anomalies():
    print("\n=== SECTION 3: 32-State Module, [[10,4,2]] D_5-Cyclic Code & Anomaly Cancellation ===")
    k5_lex = build_k5_bksf("lex")
    k5_cyc = build_k5_bksf("cyclic")

    def full_dist(k5):
        tbl = [check_pauli_weight(k5, w, "full") for w in range(1, 5)]
        d_full = next(r["weight"] for r in tbl if r["n_logical"] > 0)
        d_by = {m: next(w for w in range(1, 6) if check_pauli_weight(k5, w, m)["n_logical"] > 0) for m in ("X", "Y", "Z")}
        return {"d": d_full, "d_X": d_by["X"], "d_Y": d_by["Y"], "d_Z": d_by["Z"], "table": tbl}

    dist_lex = full_dist(k5_lex)
    dist_cyc = full_dist(k5_cyc)
    assert dist_lex["d"] == 1 and dist_lex["d_Z"] == 4
    assert dist_cyc["d"] == 2 and dist_cyc["d_X"] == 2 and dist_cyc["d_Y"] == 4 and dist_cyc["d_Z"] == 4
    assert sum(k5_cyc["w_min_edges"].values()) == 20 and all(v == 2 for v in k5_cyc["w_min_edges"].values())

    # Knill-Laflamme exact checks on D_5-cyclic code C_0 (dim 16)
    I_p = {(0, 0): 1.0 + 0.0j}
    V16_cyc = k5_cyc["sector_bases"][0]
    kl_Z = kl_audit_pauli(10, [I_p] + k5_cyc["Z_edges"], V16_cyc)
    kl_Y = kl_audit_pauli(10, [I_p] + k5_cyc["Y_edges"], V16_cyc)
    kl_X = kl_audit_pauli(10, [I_p] + k5_cyc["X_edges"], V16_cyc)
    assert kl_Z < 1e-13 and kl_Y < 1e-13 and kl_X > 0.1

    # Single open boundary link at EVERY attachment vertex v_* in {0, 1, 2, 3, 4}
    # (11 qubits, 6 internal loops -> 32D Lambda*(C^5) with exact CAR + explicit intertwining unitaries U_{4 -> w_*})
    edges = k5_cyc["edges"]
    edge_idx = k5_cyc["edge_idx"]
    ext_id = 10
    I32 = np.eye(32, dtype=np.complex128)
    V32 = np.kron(V16_cyc, I2)

    def bit11(k):
        return 1 << (10 - k)

    ext_models = {}
    car_32_max_all_v = 0.0
    hop_32_max_all_v = 0.0
    for v_star in range(5):
        inc11 = {v: list(k5_cyc["inc_order"][v]) for v in range(5)}
        inc11[v_star].append(("ext", v_star))
        B11_p = [{(0, sum(bit11(ext_id if e == ("ext", v_star) else edge_idx[e]) for e in inc11[v])): 1.0 + 0.0j} for v in range(5)]
        Gamma11_p = {(0, 0): 1.0 + 0.0j}
        for Bp in B11_p:
            Gamma11_p = psum_mul(Gamma11_p, Bp)
        assert Gamma11_p == {(0, bit11(ext_id)): 1.0 + 0.0j}

        A11_p = {}
        for e in edges:
            u, v = e
            ku, kv = inc11[u].index(e), inc11[v].index(e)
            zm = sum(bit11(edge_idx[ez]) for ez in (set(inc11[u][:ku]) | set(inc11[v][:kv])))
            A11_p[e] = {(bit11(edge_idx[e]), zm): 1.0 + 0.0j}
        A_ext_p = {(bit11(ext_id), sum(bit11(edge_idx[e]) for e in edges if v_star in e)): 1.0 + 0.0j}
        L11_p = [{k: (+1.0j) * val for k, val in psum_mul(psum_mul(A11_p[(a, b)], A11_p[(b, c)]), A11_p[(a, c)]).items()} for (a, b, c) in k5_cyc["loops"]]
        for Lp in L11_p:
            assert float(np.max(np.abs(apply_pauli_dict(11, Lp, V32) - V32))) < 1e-13

        B32 = [mm(V32.conj().T, apply_pauli_dict(11, Bp, V32)) for Bp in B11_p]
        A32 = {e: mm(V32.conj().T, apply_pauli_dict(11, A11_p[e], V32)) for e in edges}
        g_vstar = mm(V32.conj().T, apply_pauli_dict(11, A_ext_p, V32))
        g_maj = [None] * 5
        g_maj[v_star] = g_vstar
        for u in range(5):
            if u < v_star:
                g_maj[u] = (+1.0j) * mm(A32[(u, v_star)], g_vstar)
            elif u > v_star:
                g_maj[u] = (+1.0j) * mm(g_vstar, A32[(v_star, u)])
        gp_maj = [(+1.0j) * mm(g_maj[v], B32[v]) for v in range(5)]

        # Verify Hermiticity, Clifford anticommutation, CAR, and exact hopping match -i g_u g_v == A_{(u,v)}
        maj10 = g_maj + gp_maj
        herm_err_v = max(float(np.max(np.abs(M - M.conj().T))) for M in maj10)
        cliff_err_v = max(
            float(np.max(np.abs(anticomm(maj10[a], maj10[b]) - (2.0 if a == b else 0.0) * I32)))
            for a in range(10) for b in range(10)
        )
        hop_err_v = max(
            float(np.max(np.abs((-1.0j) * mm(g_maj[u], g_maj[v]) - A32[(u, v)])))
            for (u, v) in edges
        )
        c32 = [0.5 * (g_maj[v] + 1.0j * gp_maj[v]) for v in range(5)]
        cd32 = [c.conj().T for c in c32]
        car_err_v = max(
            max(float(np.max(np.abs(anticomm(c32[u], cd32[v]) - (1.0 if u == v else 0.0) * I32))),
                float(np.max(np.abs(anticomm(c32[u], c32[v])))))
            for u in range(5) for v in range(5)
        )
        assert max(herm_err_v, cliff_err_v, hop_err_v, car_err_v) < 1e-13
        car_32_max_all_v = max(car_32_max_all_v, car_err_v)
        hop_32_max_all_v = max(hop_32_max_all_v, hop_err_v)
        ext_models[v_star] = {"B32": B32, "A32": A32, "g_maj": g_maj, "gp_maj": gp_maj, "c32": c32, "car_err": car_err_v}

    car_32_err = ext_models[4]["car_err"]

    # Explicit vertex-independence intertwining unitary U_{4 -> w_*} for all w_* in {0, 1, 2, 3}:
    #   U_{4 -> w_*} = (1/2)(I + Z_10) - (i/2)(I - Z_10) A_{(w_*, 4)} B_4^{int} B_{w_*}^{int}
    Z10_32 = np.kron(np.eye(16, dtype=np.complex128), SZ)
    B_int_32 = [np.kron(mm(V16_cyc.conj().T, apply_pauli_dict(10, k5_cyc["B_p"][v], V16_cyc)), I2) for v in range(5)]
    intertwine_max_err = 0.0
    for w_star in range(4):
        A_w4 = ext_models[4]["A32"][(w_star, 4)]
        U_w = 0.5 * (I32 + Z10_32) - 0.5j * mm(I32 - Z10_32, A_w4, B_int_32[4], B_int_32[w_star])
        unit_err = float(np.max(np.abs(mm(U_w.conj().T, U_w) - I32)))
        b_err = max(float(np.max(np.abs(mm(U_w, ext_models[4]["B32"][v], U_w.conj().T) - ext_models[w_star]["B32"][v]))) for v in range(5))
        g_err = max(float(np.max(np.abs(mm(U_w, ext_models[4]["g_maj"][v], U_w.conj().T) - ext_models[w_star]["g_maj"][v]))) for v in range(5))
        c_err = max(float(np.max(np.abs(mm(U_w, ext_models[4]["c32"][v], U_w.conj().T) - ext_models[w_star]["c32"][v]))) for v in range(5))
        intertwine_max_err = max(intertwine_max_err, unit_err, b_err, g_err, c_err)
    assert intertwine_max_err < 1e-13

    # Exact multiplet decomposition & all 6 anomalies on 16_even
    gens, names, f_abc, Y_raw = build_su5_generators_unified()
    c5, cd5 = fermionic_ops_jw(5)
    T_su3 = [lift_u5(gens[k], c5, cd5) for k in range(8)]
    T_su2 = [lift_u5(gens[k], c5, cd5) for k in range(8, 11)]
    Y_op = lift_u5(Y_raw, c5, cd5)
    Q_em = T_su2[2] + Y_op
    N_F = sum(mm(cd5[k], c5[k]) for k in range(5))
    B_minus_L = (4.0 / 5.0) * Y_op - (1.0 / 5.0) * (2.0 * N_F - 5.0 * I32)

    even_idx = [b for b in range(32) if bin(b).count("1") % 2 == 0]
    P16 = np.zeros((32, 16), dtype=np.complex128)
    for k, b in enumerate(even_idx):
        P16[b, k] = 1.0
    Y16 = mm(P16.conj().T, Y_op, P16)
    T3_16 = mm(P16.conj().T, T_su2[2], P16)
    Q16 = mm(P16.conj().T, Q_em, P16)
    Tsu3_16 = [mm(P16.conj().T, T, P16) for T in T_su3]
    Tsu2_16 = [mm(P16.conj().T, T, P16) for T in T_su2]
    C2_su2 = sum(mm(T, T) for T in T_su2)

    mults = Counter()
    for b in even_idx:
        nc = sum((b >> (4 - k)) & 1 for k in range(3))
        c2 = round(float(np.real(C2_su2[b, b])), 4)
        y = round(float(np.real(Y_op[b, b])), 4)
        d3 = {0: "1", 3: "1", 1: "3", 2: "3bar"}[nc]
        d2 = "1" if abs(c2) < 1e-3 else "2"
        mults[(d3, d2, y)] += 1

    anom_grav_Y = float(np.real(np.trace(Y16)))
    anom_Y3 = float(np.real(np.trace(mm(Y16, Y16, Y16))))
    anom_su3_Y = max(abs(np.trace(mm(Ta, Tb, Y16))) for Ta in Tsu3_16 for Tb in Tsu3_16)
    anom_su2_Y = max(abs(np.trace(mm(Ti, Tj, Y16))) for Ti in Tsu2_16 for Tj in Tsu2_16)
    anom_su3_cube = max(abs(np.trace(mm(Ta, anticomm(Tb, Tc)))) for Ta in Tsu3_16 for Tb in Tsu3_16 for Tc in Tsu3_16)
    n_doublets = sum(cnt // 2 for (d3, d2, y), cnt in mults.items() if d2 == "2")
    sin2_tW_unif = float(np.real(np.trace(mm(T3_16, T3_16)) / np.trace(mm(Q16, Q16))))
    assert max(abs(anom_grav_Y), abs(anom_Y3), anom_su3_Y, anom_su2_Y, anom_su3_cube) < 1e-14
    assert n_doublets == 4 and abs(sin2_tW_unif - 0.375) < 1e-15

    # Exact su(5) Lie closure on C_0 (16D flat code space of D_5-cyclic K_5)
    T_k5_16 = []
    for M in gens:
        Tp = {}
        for u in range(5):
            for v in range(5):
                if abs(M[u, v]) > 1e-14:
                    Tp = psum_add(Tp, k5_cyc["E_p"][(u, v)], M[u, v])
        T_k5_16.append(mm(V16_cyc.conj().T, apply_pauli_dict(10, Tp, V16_cyc)))
    k5_code_lie_err = 0.0
    for A in range(24):
        for B in range(A + 1, 24):
            lhs = comm(T_k5_16[A], T_k5_16[B])
            rhs = sum(1.0j * f_abc[A, B, C] * T_k5_16[C] for C in range(24) if abs(f_abc[A, B, C]) > 1e-12)
            k5_code_lie_err = max(k5_code_lie_err, float(np.max(np.abs(lhs - rhs))))
    assert k5_code_lie_err < 1e-13

    print(f"  Lex code: [[10,4,{dist_lex['d']}]] (d_X={dist_lex['d_X']}, d_Y={dist_lex['d_Y']}, d_Z={dist_lex['d_Z']})")
    print(f"  D_5-cyclic code: [[10,4,{dist_cyc['d']}]] (d_X={dist_cyc['d_X']}, d_Y={dist_cyc['d_Y']}, d_Z={dist_cyc['d_Z']}), su(5) err={k5_code_lie_err:.2e}")
    print(f"  KL devs: Z={kl_Z:.2e}, Y={kl_Y:.2e}, X={kl_X:.3f}; 1-link 32D all 5 v_* CAR={car_32_max_all_v:.2e}, hop={hop_32_max_all_v:.2e}, U_intertwine={intertwine_max_err:.2e}")
    print(f"  Anomalies on 16_even: max={max(abs(anom_grav_Y), abs(anom_Y3), anom_su3_Y, anom_su2_Y, anom_su3_cube):.2e}, N_dbl={n_doublets}, sin^2(tW)={sin2_tW_unif:.6f}")

    return {
        "lex_code": dist_lex, "cyclic_code": dist_cyc,
        "kl_Z_dev": kl_Z, "kl_Y_dev": kl_Y, "kl_X_dev": kl_X,
        "ext_link_32d_car_err": car_32_err,
        "ext_link_all5_car_err": car_32_max_all_v,
        "ext_link_all5_hop_err": hop_32_max_all_v,
        "ext_link_intertwine_err": intertwine_max_err,
        "k5_flat_su5_lie_err": k5_code_lie_err,
        "even_16_multiplets": {str(k): v for k, v in sorted(mults.items())},
        "anomalies": {"Tr_Y": anom_grav_Y, "Tr_Y3": anom_Y3, "SU3_sq_Y": float(anom_su3_Y),
                      "SU2_sq_Y": float(anom_su2_Y), "SU3_cube": float(anom_su3_cube), "n_SU2_doublets": n_doublets},
        "sin2_thetaW_unif": sin2_tW_unif,
        "k5_lex": k5_lex, "k5_cyc": k5_cyc,
    }


# ==============================================================================
# SECTION 4: KO-DIMENSION 6 FINITE SPECTRAL TRIPLE & SINGLE-HIGGS SELECTION
# ==============================================================================

def verify_section4_ko6_and_single_higgs():
    print("\n=== SECTION 4: KO-Dimension 6 Spectral Triple & Single-Higgs Selection ===")
    c5, cd5 = fermionic_ops_jw(5)
    I32 = np.eye(32, dtype=np.complex128)
    gamma_F = np.diag([1.0 if bin(b).count("1") % 2 == 0 else -1.0 for b in range(32)]).astype(np.complex128)
    x_ops = [c5[k] + cd5[k] for k in range(5)]
    C = mm(x_ops[0], x_ops[1], x_ops[2], x_ops[3], x_ops[4])
    O_Maj = mm(c5[0], c5[1], c5[2], c5[3], c5[4]) + mm(cd5[4], cd5[3], cd5[2], cd5[1], cd5[0])

    c_2_bits = [0b011, 0b101, 0b110]
    s_c = [1.0, -1.0, 1.0]
    w_1_bits = [0b10, 0b01]

    def rep_AF(lam, q_mat, m_mat):
        M = np.zeros((32, 32), dtype=np.complex128)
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
                for c_idx in range(3):
                    M[idxs[r], idxs[c_idx]] = s_c[r] * s_c[c_idx] * m_mat[r, c_idx]
        return M

    def rand_AF(rng):
        lam = complex(rng.standard_normal(), rng.standard_normal())
        q0, q1, q2, q3 = rng.standard_normal(4)
        q_mat = np.array([[q0 + 1j * q3, q2 + 1j * q1], [-q2 + 1j * q1, q0 - 1j * q3]], dtype=np.complex128)
        m_mat = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        return lam, q_mat, m_mat

    rng = np.random.default_rng(7)
    a1, a2 = rand_AF(rng), rand_AF(rng)
    pi_a1, pi_a2 = rep_AF(*a1), rep_AF(*a2)
    pi_prod = rep_AF(a1[0] * a2[0], mm(a1[1], a2[1]), mm(a1[2], a2[2]))
    pi_star = rep_AF(np.conj(a1[0]), a1[1].conj().T, a1[2].conj().T)
    hom_err = float(np.max(np.abs(mm(pi_a1, pi_a2) - pi_prod)))
    star_err = float(np.max(np.abs(pi_a1.conj().T - pi_star)))
    b_opp = mm(C, pi_a2.T, C)

    P_nc = {nc: np.diag([1.0 if sum((b >> (4 - k)) & 1 for k in range(3)) == nc else 0.0 for b in range(32)]).astype(np.complex128) for nc in range(4)}
    P_nw = {nw: np.diag([1.0 if sum((b >> (4 - k)) & 1 for k in range(3, 5)) == nw else 0.0 for b in range(32)]).astype(np.complex128) for nw in range(3)}

    def build_DF_distinct(H_vec, yu, yd, ye, ynu, M_R_c):
        up_step = mm(P_nw[2], H_vec[0] * cd5[3] + H_vec[1] * cd5[4], P_nw[1])
        dn_step = mm(P_nw[0], np.conj(H_vec[0]) * c5[3] + np.conj(H_vec[1]) * c5[4], P_nw[1])
        D_p = mm(P_nc[1], yu * up_step + yd * dn_step) + mm(P_nc[3], ynu * up_step + ye * dn_step)
        D_p = D_p + D_p.conj().T
        D_maj = M_R_c * mm(c5[0], c5[1], c5[2], c5[3], c5[4]) + np.conj(M_R_c) * mm(cd5[4], cd5[3], cd5[2], cd5[1], cd5[0])
        return D_p + mm(C, D_p.conj(), C) + D_maj

    yu, yd, ye, ynu, M_R_c = 1.3 + 0.4j, 0.7 - 0.5j, 0.25 + 0.15j, 0.9 - 0.8j, 3.7 + 1.2j
    H_rand = rng.standard_normal(2) + 1j * rng.standard_normal(2)
    D_dist = build_DF_distinct(H_rand, yu, yd, ye, ynu, M_R_c)

    J2_err = float(np.max(np.abs(mm(C, C.conj()) - I32)))
    JD_err = float(np.max(np.abs(mm(C, D_dist.conj(), C) - D_dist)))
    Jgam_err = float(np.max(np.abs(mm(C, gamma_F.conj()) + mm(gamma_F, C))))
    Dgam_err = float(np.max(np.abs(anticomm(D_dist, gamma_F))))
    herm_err = float(np.max(np.abs(D_dist - D_dist.conj().T)))
    ord0_err = float(np.max(np.abs(comm(pi_a1, b_opp))))
    ord1_err = float(np.max(np.abs(comm(comm(D_dist, pi_a1), b_opp))))
    assert max(hom_err, star_err, J2_err, JD_err, Jgam_err, Dgam_err, herm_err, ord0_err, ord1_err) < 1e-13

    # Exact 12-generator unimodular inner-fluctuation gauge match
    gens, names, _, Y_raw = build_su5_generators_unified()
    su3_match = max(
        float(np.max(np.abs((rep_AF(0.0, np.zeros((2, 2)), -1j * gens[k][:3, :3].T)
                             + mm(C, rep_AF(0.0, np.zeros((2, 2)), -1j * gens[k][:3, :3].T).conj(), C))
                            - 1j * lift_u5(gens[k], c5, cd5))))
        for k in range(8)
    )
    su2_match = max(
        float(np.max(np.abs((rep_AF(0.0, 1j * gens[k][3:, 3:], np.zeros((3, 3)))
                             + mm(C, rep_AF(0.0, 1j * gens[k][3:, 3:], np.zeros((3, 3))).conj(), C))
                            - 1j * lift_u5(gens[k], c5, cd5))))
        for k in range(8, 11)
    )
    u_Y = rep_AF(1j, np.zeros((2, 2)), -(1j / 3.0) * np.eye(3))
    u1_match = float(np.max(np.abs((u_Y + mm(C, u_Y.conj(), C)) - 2j * lift_u5(Y_raw, c5, cd5))))
    assert max(su3_match, su2_match, u1_match) < 1e-14

    # Non-circular first-order exclusion of color-triplet scalars across all 24x24 real basis pairs of A_F
    Z2, Z3 = np.zeros((2, 2), dtype=np.complex128), np.zeros((3, 3), dtype=np.complex128)
    af_basis = [
        rep_AF(1.0, Z2, Z3), rep_AF(1j, Z2, Z3),
        rep_AF(0.0, np.eye(2, dtype=np.complex128), Z3),
        rep_AF(0.0, np.array([[1j, 0], [0, -1j]], dtype=np.complex128), Z3),
        rep_AF(0.0, np.array([[0, 1], [-1, 0]], dtype=np.complex128), Z3),
        rep_AF(0.0, np.array([[0, 1j], [1j, 0]], dtype=np.complex128), Z3),
    ]
    for r in range(3):
        for c_idx in range(3):
            E_rc = np.zeros((3, 3), dtype=np.complex128)
            E_rc[r, c_idx] = 1.0
            af_basis.append(rep_AF(0.0, Z2, E_rc))
            af_basis.append(rep_AF(0.0, Z2, 1j * E_rc))

    first_order_modes = []
    for k in range(5):
        Dk = cd5[k] + c5[k]
        max_op, max_fr = 0.0, 0.0
        for pa in af_basis:
            for pb in af_basis:
                mat = comm(comm(Dk, pa), mm(C, pb.T, C))
                op_n = float(np.linalg.norm(mat, 2))
                fr_n = float(np.linalg.norm(mat))
                if op_n > max_op:
                    max_op = op_n
                if fr_n > max_fr:
                    max_fr = fr_n
        first_order_modes.append({"mode_k": k, "sector": "color_triplet" if k < 3 else "higgs_doublet",
                                  "max_op_norm": max_op, "max_frob_norm": max_fr})
    assert all(abs(m["max_op_norm"] - 2.0) < 1e-12 for m in first_order_modes[:3])
    assert all(m["max_op_norm"] < 1e-14 for m in first_order_modes[3:])

    # Explicit witness pair a = (i, 0, 0), b = (i, 0, 0) attaining BOTH op_norm = 2.0 and frob = sqrt(24)
    pi_i = rep_AF(1j, Z2, Z3)
    pi_i_opp = mm(C, pi_i.T, C)
    witness_op_errs, witness_fr_errs = [], []
    for k in range(5):
        Dk = cd5[k] + c5[k]
        mat = comm(comm(Dk, pi_i), pi_i_opp)
        op_w, fr_w = float(np.linalg.norm(mat, 2)), float(np.linalg.norm(mat))
        if k < 3:
            witness_op_errs.append(abs(op_w - 2.0))
            witness_fr_errs.append(abs(fr_w - math.sqrt(24.0)))
        else:
            witness_op_errs.append(op_w)
            witness_fr_errs.append(fr_w)
    assert max(witness_op_errs) < 1e-13 and max(witness_fr_errs) < 1e-13

    # Verify exact 2x2 block identity M_tr(H) = Y_0 Q_H on all four particle color blocks
    block_2x2_err = 0.0
    Q_Hrand = np.array([[H_rand[1], -H_rand[0]], [np.conj(H_rand[0]), np.conj(H_rand[1])]], dtype=np.complex128)
    for cb in [0b100, 0b010, 0b001, 0b111]:
        idx4 = [(cb << 2) | w for w in [0b11, 0b00, 0b10, 0b01]]
        blk = D_dist[np.ix_(idx4, idx4)]
        Y0_blk = np.diag([yu, -yd]) if cb != 0b111 else np.diag([ynu, -ye])
        block_2x2_err = max(block_2x2_err, float(np.max(np.abs(blk[:2, 2:] - mm(Y0_blk, Q_Hrand)))))
    assert block_2x2_err < 1e-14

    # Exhaustive inner fluctuation real dimension over all 24 x 24 basis pairs (universal, H0=(0,1), and generic H0)
    def inner_fluct_real_dim(D_seed):
        vecs = []
        for pa in af_basis:
            for pb in af_basis:
                A = mm(pa, comm(D_seed, pb))
                Ah = A + A.conj().T
                Phi = Ah + mm(C, Ah.conj(), C)
                vecs.append(np.concatenate([Phi.real.ravel(), Phi.imag.ravel()]))
        svs = np.linalg.svd(np.array(vecs), compute_uv=False)
        return int(np.sum(svs > 1e-10)), svs[:6].tolist()

    D0_univ = (cd5[4] + c5[4]) + 2.5 * O_Maj
    D0_dist = build_DF_distinct(np.array([0.0, 1.0], dtype=np.complex128), yu, yd, ye, ynu, M_R_c)
    rdim_univ, _ = inner_fluct_real_dim(D0_univ)
    rdim_dist, _ = inner_fluct_real_dim(D0_dist)
    rdim_generic_H, _ = inner_fluct_real_dim(D_dist)
    assert rdim_univ == 4 and rdim_dist == 4 and rdim_generic_H == 4

    # Exact subspace match to single complex Higgs doublet {D_F(H; yu, yd, ye, ynu, 0) : H in C^2}
    dist_fluct_basis = []
    for H_b in [np.array([1.0, 0.0]), np.array([1.0j, 0.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0j])]:
        M_b = build_DF_distinct(H_b.astype(np.complex128), yu, yd, ye, ynu, 0.0)
        dist_fluct_basis.append(np.concatenate([M_b.real.ravel(), M_b.imag.ravel()]))
    Q_target, _ = np.linalg.qr(np.column_stack(dist_fluct_basis))
    max_proj_err = 0.0
    for pa in af_basis:
        for pb in af_basis:
            A = mm(pa, comm(D0_dist, pb))
            Ah = A + A.conj().T
            Phi = Ah + mm(C, Ah.conj(), C)
            v = np.concatenate([Phi.real.ravel(), Phi.imag.ravel()])
            err = float(np.linalg.norm(v - mm(Q_target, mm(Q_target.T, v))))
            if err > max_proj_err:
                max_proj_err = err
    assert max_proj_err < 1e-13

    # Also verify color-triplet leak into universal inner-fluctuation space == 0
    univ_basis = [cd5[3] + c5[3], 1j * (cd5[3] - c5[3]), cd5[4] + c5[4], 1j * (cd5[4] - c5[4])]
    color_basis = [cd5[k] + c5[k] for k in range(3)] + [1j * (cd5[k] - c5[k]) for k in range(3)]
    Q_u, _ = np.linalg.qr(np.column_stack([np.concatenate([M.real.ravel(), M.imag.ravel()]) for M in univ_basis]))
    color_leak = max(float(np.linalg.norm(mm(Q_u.T, np.concatenate([M.real.ravel(), M.imag.ravel()])))) for M in color_basis)
    assert color_leak < 1e-14

    # Seesaw & EWSB
    D_seesaw = 1.0 * (cd5[4] + c5[4]) + 1.0e4 * O_Maj
    eigs_ss = np.sort(np.abs(np.linalg.eigvalsh(D_seesaw)))
    m_nu_light, m_nu_heavy = float(eigs_ss[0]), float(eigs_ss[-1])
    seesaw_rel_err = abs(m_nu_light - 1e-4) / 1e-4
    assert seesaw_rel_err < 1e-7

    T32_sm = [lift_u5(gens[k], c5, cd5) for k in range(12)]
    D_vev = cd5[4] + c5[4]
    M2_ewsb = np.array([
        [float(np.real(np.trace(mm(comm(T32_sm[a], D_vev).conj().T, comm(T32_sm[b], D_vev))))) for b in range(12)]
        for a in range(12)
    ])
    ewsb_eigs = np.sort(np.real(np.linalg.eigvalsh(M2_ewsb)))
    n_ewsb_zero = int(np.sum(np.abs(ewsb_eigs) < 1e-12))
    sin2_tW_ewsb = 1.0 - float(ewsb_eigs[9] / ewsb_eigs[11])
    assert n_ewsb_zero == 9 and abs(sin2_tW_ewsb - 0.375) < 1e-14

    print(f"  KO-dim 6 axioms (distinct complex Yukawas + M_R): max err = {max(hom_err, star_err, J2_err, JD_err, Jgam_err, Dgam_err, herm_err, ord0_err, ord1_err):.2e}")
    print(f"  12-gen gauge match: SU(3)={su3_match:.2e}, SU(2)={su2_match:.2e}, U(1)_Y={u1_match:.2e}")
    print(f"  First-order: color triplets op_norm=2.0 (Frob={first_order_modes[0]['max_frob_norm']:.4f}), Higgs=0.0")
    print(f"  Inner fluctuations real dim: univ={rdim_univ}, distinct-Yukawa={rdim_dist} (proj err={max_proj_err:.2e}, color leak={color_leak:.2e})")
    print(f"  Seesaw m_nu={m_nu_light:.8e} (rel err {seesaw_rel_err:.2e}); EWSB: {n_ewsb_zero} massless, sin^2(tW)={sin2_tW_ewsb:.6f}")

    return {
        "hom_err": hom_err, "star_err": star_err,
        "J2_err": J2_err, "JD_err": JD_err, "Jgam_err": Jgam_err,
        "Dgam_err": Dgam_err, "herm_err": herm_err, "ord0_err": ord0_err, "ord1_err": ord1_err,
        "gauge_match": {"SU3": su3_match, "SU2": su2_match, "U1Y": u1_match},
        "first_order_modes": first_order_modes,
        "first_order_witness_i_i_max_err": max(max(witness_op_errs), max(witness_fr_errs)),
        "block_2x2_identity_err": block_2x2_err,
        "inner_fluct_real_dim_univ": rdim_univ,
        "inner_fluct_real_dim_distinct_yukawa": rdim_dist,
        "inner_fluct_real_dim_generic_H0": rdim_generic_H,
        "inner_fluct_single_higgs_proj_err": max_proj_err,
        "color_triplet_leak": color_leak,
        "seesaw_m_nu_light": m_nu_light, "seesaw_m_nu_heavy": m_nu_heavy, "seesaw_rel_err": seesaw_rel_err,
        "ewsb_massless": n_ewsb_zero, "ewsb_sin2_tW": sin2_tW_ewsb,
    }


# ==============================================================================
# SECTION 5: Z_2 FLUX BREAKING (sid=7), UNDIRECTED NO-GO, 8:7:5 & 2-LOOP RGE
# ==============================================================================

def verify_section5_flux_breaking_nogo_and_rge(k5_lex, k5_cyc):
    print("\n=== SECTION 5: Z_2 Flux Breaking (sid=7), Undirected No-Go, 8:7:5 & 2-Loop RGE ===")
    gens, names, f_abc, Y_raw = build_su5_generators_unified()

    def analyze_64_sectors(k5):
        E_p, W_p, all_tris = k5["E_p"], k5["W_p"], k5["all_tris"]
        I_p = {(0, 0): 1.0 + 0.0j}
        # Exact operator identity [E_{uv}, E_{vw}] == W_{{u,v,w}} E_{uw} across ALL 60 ordered distinct triples (u, v, w)
        ordered_triples = [(u, v, w) for u in range(5) for v in range(5) if v != u for w in range(5) if w != u and w != v]
        assert len(ordered_triples) == 60
        max_tri_err = max(
            psum_max_abs(psum_add(psum_comm(E_p[(u, v)], E_p[(v, w)]), psum_mul(W_p[tuple(sorted((u, v, w)))], E_p[(u, w)]), -1.0))
            for (u, v, w) in ordered_triples
        )
        max_tet_err = 0.0
        for omit in range(5):
            vs = [v for v in range(5) if v != omit]
            prod_w = I_p
            for tri in itertools.combinations(vs, 3):
                prod_w = psum_mul(prod_w, W_p[tri])
            max_tet_err = max(max_tet_err, psum_max_abs(psum_add(prod_w, I_p, -1.0)))
        assert max_tri_err < 1e-14 and max_tet_err < 1e-14

        T_p = []
        for M in gens:
            Tp = {}
            for u in range(5):
                for v in range(5):
                    if abs(M[u, v]) > 1e-14:
                        Tp = psum_add(Tp, E_p[(u, v)], M[u, v])
            T_p.append(Tp)

        pairs_su3 = [(a, b) for a in range(8) for b in range(a + 1, 8)]
        pairs_su2 = [(a, b) for a in range(8, 11) for b in range(a + 1, 11)]
        pairs_gsm = [(a, b) for a in range(12) for b in range(a + 1, 12)]
        pairs_su5 = [(a, b) for a in range(24) for b in range(a + 1, 24)]

        def def_on(Ts, pairs, crange):
            mx = 0.0
            for (A, B) in pairs:
                lhs = comm(Ts[A], Ts[B])
                rhs = np.zeros((16, 16), dtype=np.complex128)
                for C in crange:
                    if abs(f_abc[A, B, C]) > 1e-12:
                        rhs += (1.0j * f_abc[A, B, C]) * Ts[C]
                mx = max(mx, float(np.linalg.norm(lhs - rhs, 2)))
            return mx

        recs = []
        for sid in range(64):
            Vs = k5["sector_bases"][sid]
            Ts = [mm(Vs.conj().T, apply_pauli_dict(10, Tp, Vs)) for Tp in T_p]
            w_signs = {tri: int(round(float(np.real(np.trace(mm(Vs.conj().T, apply_pauli_dict(10, W_p[tri], Vs))))) / 16.0))
                       for tri in all_tris}
            recs.append({
                "sid": sid, "w_signs": w_signs,
                "d_su3": def_on(Ts, pairs_su3, range(8)),
                "d_su2": def_on(Ts, pairs_su2, range(8, 11)),
                "d_gsm": def_on(Ts, pairs_gsm, range(12)),
                "d_su5": def_on(Ts, pairs_su5, range(24)),
            })

        Z34_p = k5["Z_edges"][k5["edge_idx"][(3, 4)]]
        V0, V7 = k5["sector_bases"][0], k5["sector_bases"][7]
        ov = mm(V7.conj().T, apply_pauli_dict(10, Z34_p, V0))
        z34_unit_err = float(np.max(np.abs(mm(ov, ov.conj().T) - np.eye(16))))
        assert z34_unit_err < 1e-13

        T0_s = [mm(V0.conj().T, apply_pauli_dict(10, Tp, V0)) for Tp in T_p]
        T7_s = [mm(V7.conj().T, apply_pauli_dict(10, Tp, V7)) for Tp in T_p]
        T_sum = [block_diag2(T0_s[a], T7_s[a]) for a in range(24)]

        # Full 24 x 24 check on C_0 + C_7:
        #   (a) g_SM (indices 0..11) is the unique maximal simultaneous untwisted Lie subalgebra containing su(2)_L
        #       (equivalently, the unique S_3 x S_2-invariant maximal simultaneous untwisted subalgebra)
        #   (b) Two S_2-conjugate 16D s(u(4) + u(1)) subalgebras (cliques {0,1,2,3} and {0,1,2,4}) are also untwisted
        #       but break su(2)_L (omit T_1^L, T_2^L).
        def subalg_untwisted_err(idx_list):
            mx = 0.0
            for a_i in range(len(idx_list)):
                for b_i in range(a_i + 1, len(idx_list)):
                    A, B = idx_list[a_i], idx_list[b_i]
                    lhs = comm(T_sum[A], T_sum[B])
                    rhs = sum(1.0j * f_abc[A, B, C] * T_sum[C] for C in range(24) if abs(f_abc[A, B, C]) > 1e-12)
                    mx = max(mx, float(np.linalg.norm(lhs - rhs, 2)))
            return mx

        gsm_idx = list(range(12))
        su4_0123_idx = list(range(8)) + [10, 11, 12, 13, 16, 17, 20, 21]
        su4_0124_idx = list(range(8)) + [10, 11, 14, 15, 18, 19, 22, 23]
        assert subalg_untwisted_err(gsm_idx) < 1e-12
        assert subalg_untwisted_err(su4_0123_idx) < 1e-12
        assert subalg_untwisted_err(su4_0124_idx) < 1e-12

        # Verify no bridge generator B in 12..23 preserves untwisted brackets with su(2)_L (indices 8, 9, 10)
        unbroken_with_su2 = []
        for B in range(24):
            ok = True
            for A in (8, 9, 10):
                lhs = comm(T_sum[A], T_sum[B])
                rhs = sum(1.0j * f_abc[A, B, C] * T_sum[C] for C in range(24) if abs(f_abc[A, B, C]) > 1e-12)
                if float(np.linalg.norm(lhs - rhs, 2)) > 1e-10:
                    ok = False
                    break
            if ok:
                unbroken_with_su2.append(names[B])
        assert len(unbroken_with_su2) == 12 and set(unbroken_with_su2) == set(names[:12])
        return recs, max_tri_err, max_tet_err, z34_unit_err

    recs_lex, tri_err_lex, tet_err_lex, z34_err_lex = analyze_64_sectors(k5_lex)
    recs_cyc, tri_err_cyc, tet_err_cyc, z34_err_cyc = analyze_64_sectors(k5_cyc)
    ord_diff = max(abs(recs_lex[s][k] - recs_cyc[s][k]) for s in range(64) for k in ("d_su3", "d_su2", "d_gsm", "d_su5"))
    assert ord_diff < 1e-13

    tol = 1e-10
    n_su5 = sum(1 for r in recs_cyc if r["d_su5"] < tol)
    n_gsm_only = sum(1 for r in recs_cyc if r["d_gsm"] < tol and r["d_su5"] >= tol)
    n_su2_only = sum(1 for r in recs_cyc if r["d_su2"] < tol and r["d_su3"] >= tol)
    assert (n_su5, n_gsm_only, n_su2_only) == (1, 31, 32)

    s3x2_perms = [list(p3) + list(p2) for p3 in itertools.permutations([0, 1, 2]) for p2 in itertools.permutations([3, 4])]
    w_to_sid = {tuple(sorted(r["w_signs"].items())): r["sid"] for r in recs_cyc}
    visited, orbits = set(), []
    for sid in range(64):
        if sid in visited:
            continue
        orb = {w_to_sid[tuple(sorted((tuple(sorted((p[a], p[b], p[c]))), val) for (a, b, c), val in recs_cyc[sid]["w_signs"].items()))]
               for p in s3x2_perms}
        visited |= orb
        orbits.append(sorted(orb))
    inv_sids = sorted([o[0] for o in orbits if len(o) == 1])
    assert inv_sids == [0, 7, 56, 63]
    w7 = recs_cyc[7]["w_signs"]
    assert all(w7[t] == -1 for t in [(0, 3, 4), (1, 3, 4), (2, 3, 4)])
    assert w7[(0, 1, 2)] == +1
    assert all(w7[t] == +1 for t in [(0, 1, 3), (0, 2, 3), (1, 2, 3), (0, 1, 4), (0, 2, 4), (1, 2, 4)])

    # Exhaustive Wilson plaquette frustration & pf bridge sign balance across all 64 Z_2 flux sectors:
    # sid = 7 is the UNIQUE sector out of 64 simultaneously minimizing non-flat Wilson frustration (N_frust = 3)
    # and balancing pf bridge signs (k_+ = k_- = 3).
    edges_k5 = k5_cyc["edges"]
    edge_idx_k5 = k5_cyc["edge_idx"]
    loop_masks = [
        (1 << edge_idx_k5[(a, b)]) | (1 << edge_idx_k5[(b, c)]) | (1 << edge_idx_k5[(a, c)])
        for (a, b, c) in k5_cyc["loops"]
    ]
    sid_to_zmin = {}
    for zmask in range(1024):
        s_val = 0
        for r_idx, lm in enumerate(loop_masks):
            if (zmask & lm).bit_count() & 1:
                s_val |= (1 << r_idx)
        if s_val not in sid_to_zmin or zmask.bit_count() < sid_to_zmin[s_val].bit_count():
            sid_to_zmin[s_val] = zmask
    assert len(sid_to_zmin) == 64

    wilson_hist = Counter()
    k3_wilson_hist = Counter()
    min_wilson_and_k3_sids = []
    for sid in range(64):
        w_s = recs_cyc[sid]["w_signs"]
        n_frust = sum(1 for v in w_s.values() if v == -1)
        wilson_hist[n_frust] += 1
        S_mat = np.ones((5, 5), dtype=np.float64)
        zm = sid_to_zmin[sid]
        for eid, (u, v) in enumerate(edges_k5):
            if (zm >> eid) & 1:
                S_mat[u, v] = S_mat[v, u] = -1.0
        for (a, b, c), wv in w_s.items():
            assert int(round(S_mat[a, b] * S_mat[b, c] * S_mat[a, c])) == wv
        if w_s[(0, 1, 2)] == +1:
            g_f = [1.0, S_mat[0, 1], S_mat[0, 2]]
            assert int(round(g_f[1] * g_f[2] * S_mat[1, 2])) == +1
            eff_pf = [int(round(g_f[i] * S_mat[i, 3])) for i in (0, 1, 2)] + [
                int(round(g_f[i] * S_mat[i, 4] * S_mat[3, 4])) for i in (0, 1, 2)
            ]
            k_plus = sum(1 for s in eff_pf if s == +1)
            if k_plus == 3:
                k3_wilson_hist[n_frust] += 1
                if n_frust == 3:
                    min_wilson_and_k3_sids.append(sid)
    assert dict(sorted(wilson_hist.items())) == {0: 1, 3: 10, 4: 15, 5: 12, 6: 15, 7: 10, 10: 1}
    assert dict(sorted(k3_wilson_hist.items())) == {3: 1, 5: 6, 7: 3}
    assert min_wilson_and_k3_sids == [7]

    # Glued-cell interfacial mass matrix with SU(2)_L alignment U_3 = exp(i pi T_3^L) = diag(1,1,1,i,-i)
    U3 = np.diag([1.0, 1.0, 1.0, 1.0j, -1.0j]).astype(np.complex128)
    deltas = []
    for X in gens:
        Xf = X.copy(); Xf[3, 4] *= -1.0; Xf[4, 3] *= -1.0
        deltas.append(X - mm(U3, Xf, U3.conj().T))
    M2_z2 = np.array([[float(np.real(2.0 * np.trace(mm(deltas[A].conj().T, deltas[B])))) for B in range(24)] for A in range(24)])
    eigs_z2 = np.sort(np.real(np.linalg.eigvalsh(M2_z2)))
    n_z2_0 = int(np.sum(np.abs(eigs_z2) < 1e-12))
    n_z2_2 = int(np.sum(np.abs(eigs_z2 - 2.0) < 1e-12))
    assert n_z2_0 == 12 and n_z2_2 == 12 and float(np.max(np.abs(M2_z2 - np.diag([0.0] * 12 + [2.0] * 12)))) < 1e-14

    # Adversarial U(1)_Y phase-twist check: U(theta) = diag(e^{i 2theta/5} I_3, i e^{-i 3theta/5}, -i e^{-i 3theta/5})
    # Verify: ker(M^2(theta)) = g_SM (12D Lie subalgebra) iff theta != +-pi/2 (mod pi);
    # at theta = +-pi/2, ker(M^2) enlarges to an 18D NON-Lie subspace with commutator leak Frobenius norm 1/sqrt(8)!
    theta_check = []
    for th in [0.0, 0.3, PI / 2.0, -PI / 2.0, PI]:
        phi, psi = 0.4 * th, -0.6 * th
        U_th = np.diag([np.exp(1j * phi)] * 3 + [1j * np.exp(1j * psi), -1j * np.exp(1j * psi)])
        assert abs(np.linalg.det(U_th) - 1.0) < 1e-13
        d_th = []
        for X in gens:
            Xf = X.copy(); Xf[3, 4] *= -1.0; Xf[4, 3] *= -1.0
            d_th.append(X - mm(U_th, Xf, U_th.conj().T))
        M2_th = np.array([[float(np.real(2.0 * np.trace(mm(d_th[A].conj().T, d_th[B])))) for B in range(24)] for A in range(24)])
        ev_th, vec_th = np.linalg.eigh(M2_th)
        ker_mask = np.abs(ev_th) < 1e-12
        ker_dim = int(np.sum(ker_mask))
        # Basis of ker(M^2(theta)) as 5x5 matrices normalized to Tr(K_a K_b) = (1/2) delta_{ab}
        ker_mats = [sum(vec_th[A, k] * gens[A] for A in range(24)) for k in range(24) if ker_mask[k]]
        nonker_mats = [sum(vec_th[A, k] * gens[A] for A in range(24)) for k in range(24) if not ker_mask[k]]
        # Check Lie closure of ker(M^2(theta)): project -i [K_a, K_b] onto non-kernel complement
        max_leak_frob = 0.0
        for a_i in range(len(ker_mats)):
            for b_i in range(a_i + 1, len(ker_mats)):
                cab = -1.0j * comm(ker_mats[a_i], ker_mats[b_i])
                leak_mat = sum((2.0 * np.trace(mm(cab, nk))) * nk for nk in nonker_mats)
                max_leak_frob = max(max_leak_frob, float(np.linalg.norm(leak_mat, "fro")))
        theta_check.append({
            "theta": float(th), "ker_dim": ker_dim, "sum_M2": float(np.sum(ev_th)),
            "m_low_6": float(ev_th[12]), "m_high_6": float(ev_th[18]),
            "ker_lie_leak_frob": max_leak_frob,
        })
    assert all(abs(r["sum_M2"] - 24.0) < 1e-12 for r in theta_check)
    assert theta_check[0]["ker_dim"] == 12 and theta_check[0]["ker_lie_leak_frob"] < 1e-13
    assert theta_check[1]["ker_dim"] == 12 and theta_check[1]["ker_lie_leak_frob"] < 1e-13
    assert theta_check[2]["ker_dim"] == 18 and abs(theta_check[2]["ker_lie_leak_frob"] - 1.0 / math.sqrt(8.0)) < 1e-13
    assert theta_check[3]["ker_dim"] == 18 and abs(theta_check[3]["ker_lie_leak_frob"] - 1.0 / math.sqrt(8.0)) < 1e-13
    assert theta_check[4]["ker_dim"] == 12 and abs(theta_check[4]["m_low_6"] - 2.0) < 1e-13 and abs(theta_check[4]["m_high_6"] - 2.0) < 1e-13

    # --- 5B: Glued-Cell Averaging Unification (8:7:5), U(theta) Mixing, Chiral Equivalence & Kirchhoff Laplacian ---
    sm_gens = gens[:12]
    B_su5 = [math.sqrt(2.0) * T for T in gens]
    S7_mat = np.ones((5, 5), dtype=np.float64)
    S7_mat[3, 4] = S7_mat[4, 3] = -1.0

    def phi_glue(M, U_mat=U3):
        return mm(U_mat, S7_mat * M, U_mat.conj().T)

    def sigma_glue(M, U_mat=U3):
        return 0.5 * (M + phi_glue(M, U_mat))

    glue_herm_err = max(float(np.max(np.abs(phi_glue(X) - phi_glue(X).conj().T))) for X in gens)
    glue_phi4_err = max(float(np.max(np.abs(phi_glue(phi_glue(phi_glue(phi_glue(X)))) - X))) for X in gens)
    glue_phi_gsm_err = max(float(np.max(np.abs(phi_glue(X) - X))) for X in gens[:12])
    glue_phi2_xy_err = max(float(np.max(np.abs(phi_glue(phi_glue(X)) + X))) for X in gens[12:])

    Phi_24 = np.array([
        [float(np.real(np.trace(mm(B_su5[A].conj().T, phi_glue(B_su5[B]))))) for B in range(24)]
        for A in range(24)
    ])
    Sigma_24 = 0.5 * (np.eye(24) + Phi_24)
    Delta_24 = np.eye(24) - Phi_24
    W_glue_24 = mm(Sigma_24.T, Sigma_24)
    M2_ad_24 = mm(Delta_24.T, Delta_24)
    glue_para_err = float(np.max(np.abs(W_glue_24 + 0.25 * M2_ad_24 - np.eye(24))))
    glue_wdiag_err = float(np.max(np.abs(W_glue_24 - np.diag([1.0] * 12 + [0.5] * 12))))
    glue_m2_match_err = float(np.max(np.abs(M2_ad_24 - M2_z2)))
    assert max(glue_herm_err, glue_phi4_err, glue_phi_gsm_err, glue_phi2_xy_err,
               glue_para_err, glue_wdiag_err, glue_m2_match_err) < 1e-14

    K_875_target = np.diag([2.0] * 8 + [1.75] * 3 + [1.25])
    K_glue_A = np.array([
        [0.5 * sum(float(np.real(np.trace(mm(sigma_glue(comm(sm_gens[A], Bm)).conj().T,
                                             sigma_glue(comm(sm_gens[B], Bm)))))) for Bm in B_su5)
         for B in range(12)] for A in range(12)
    ])
    K_glue_B = np.array([
        [0.5 * sum(float(np.real(np.trace(mm(comm(sigma_glue(sm_gens[A]), sigma_glue(Bm)).conj().T,
                                             comm(sigma_glue(sm_gens[B]), sigma_glue(Bm)))))) for Bm in B_su5)
         for B in range(12)] for A in range(12)
    ])
    glue_formA_err = float(np.max(np.abs(K_glue_A - K_875_target)))
    glue_formB_err = float(np.max(np.abs(K_glue_B - K_875_target)))
    assert max(glue_formA_err, glue_formB_err) < 1e-13

    # Exact U(theta) kinetic-mixing identity:
    # K^glue(theta) = diag(2 I_8, 7/4 I_3, 5/4) + (sqrt(15)/4) sin(theta) (E_{T3, X12} + E_{X12, T3})
    glue_theta_err = 0.0
    glue_theta_det_err = 0.0
    for th in [0.0, 0.3, 0.7, 1.2, PI / 2.0, PI]:
        U_th = np.diag([np.exp(0.4j * th)] * 3 + [1j * np.exp(-0.6j * th), -1j * np.exp(-0.6j * th)])
        K_th_A = np.array([
            [0.5 * sum(float(np.real(np.trace(mm(sigma_glue(comm(sm_gens[A], Bm), U_th).conj().T,
                                                 sigma_glue(comm(sm_gens[B], Bm), U_th))))) for Bm in B_su5)
             for B in range(12)] for A in range(12)
        ])
        K_th_B = np.array([
            [0.5 * sum(float(np.real(np.trace(mm(comm(sigma_glue(sm_gens[A], U_th), sigma_glue(Bm, U_th)).conj().T,
                                                 comm(sigma_glue(sm_gens[B], U_th), sigma_glue(Bm, U_th)))))) for Bm in B_su5)
             for B in range(12)] for A in range(12)
        ])
        K_exp = K_875_target.copy()
        mix = (math.sqrt(15.0) / 4.0) * math.sin(th)
        K_exp[10, 11] = mix
        K_exp[11, 10] = mix
        glue_theta_err = max(glue_theta_err, float(np.max(np.abs(K_th_A - K_exp))), float(np.max(np.abs(K_th_B - K_exp))))
        det_exact = (2.0 ** 8) * (1.75 ** 2) * (35.0 - 15.0 * (math.sin(th) ** 2)) / 16.0
        glue_theta_det_err = max(glue_theta_det_err, abs(float(np.linalg.det(K_th_A)) - det_exact) / det_exact)
    assert glue_theta_err < 1e-13 and glue_theta_det_err < 1e-13

    # Equivalent parabolic projection onto P_chiral
    basis_chiral = [math.sqrt(2.0) * T for T in sm_gens]
    for i in range(3):
        for j in (3, 4):
            E_pf = np.zeros((5, 5), dtype=np.complex128); E_pf[i, j] = 1.0
            basis_chiral.append(E_pf)
    K_chiral = np.array([
        [float(np.real(sum(0.5 * np.trace(mm(comm(sm_gens[A], Bm).conj().T, comm(sm_gens[B], Bm))) for Bm in basis_chiral)))
         for B in range(12)] for A in range(12)
    ])
    chiral_875_err = float(np.max(np.abs(K_chiral - K_875_target)))
    assert chiral_875_err < 1e-14
    sin2_tW_875 = 1.75 / (1.75 + (5.0 / 3.0) * 1.25)
    assert abs(sin2_tW_875 - 21.0 / 46.0) < 1e-15

    # Weighted K_5 Kirchhoff Laplacian spectrum == {0, 2 K_1, 2 K_2, 2 K_3, 2 K_3}
    def check_kirchhoff_spectrum(c_ff_v, c_pp_v, c_pf_v):
        L_k5 = np.zeros((5, 5), dtype=np.float64)
        for (u, v) in edges_k5:
            w_uv = c_ff_v if (u < 3 and v < 3) else (c_pp_v if (u >= 3 and v >= 3) else c_pf_v)
            L_k5[u, u] += w_uv; L_k5[v, v] += w_uv; L_k5[u, v] -= w_uv; L_k5[v, u] -= w_uv
        ev_L = np.sort(np.linalg.eigvalsh(L_k5))
        k3_v = 1.5 * c_ff_v + c_pf_v
        k2_v = c_pp_v + 1.5 * c_pf_v
        k1_v = 2.5 * c_pf_v
        ev_exp = np.sort([0.0, 2.0 * k1_v, 2.0 * k2_v, 2.0 * k3_v, 2.0 * k3_v])
        return float(np.max(np.abs(ev_L - ev_exp))), ev_L.tolist()

    kirchhoff_chiral_err, kirchhoff_chiral_eigs = check_kirchhoff_spectrum(1.0, 1.0, 0.5)
    kirchhoff_pdg_err, _ = check_kirchhoff_spectrum(26.457, 29.332, 13.214)
    kirchhoff_rand_err, _ = check_kirchhoff_spectrum(1.73, 2.41, 0.67)
    kirchhoff_max_err = max(kirchhoff_chiral_err, kirchhoff_pdg_err, kirchhoff_rand_err)
    assert kirchhoff_max_err < 1e-12

    cff_t, cpp_t, cpf_t = 26.453, 29.319, 13.220
    basis_full, w_full = [], []
    for idx, T in enumerate(sm_gens):
        basis_full.append(math.sqrt(2.0) * T)
        w_full.append(cff_t if idx < 8 else (cpp_t if idx < 11 else 0.0))
    for i in range(3):
        for j in (3, 4):
            Ep = np.zeros((5, 5), dtype=np.complex128); Ep[i, j] = 1.0
            Ef = np.zeros((5, 5), dtype=np.complex128); Ef[j, i] = 1.0
            basis_full.extend([Ep, Ef]); w_full.extend([cpf_t, cpf_t])
    K_gen = np.array([
        [float(np.real(sum(0.5 * w * np.trace(mm(comm(sm_gens[A], Bm).conj().T, comm(sm_gens[B], Bm))) for w, Bm in zip(w_full, basis_full))))
         for B in range(12)] for A in range(12)
    ])
    gen_err = float(np.max(np.abs(K_gen - np.diag([1.5 * cff_t + cpf_t] * 8 + [cpp_t + 1.5 * cpf_t] * 3 + [2.5 * cpf_t]))))
    assert gen_err < 1e-12

    # --- 5C: Regular 4-simplex half-dihedral angle identity ---
    theta_W_deg = math.degrees(math.asin(math.sqrt(3.0 / 8.0)))
    half_dihed_deg = 0.5 * math.degrees(math.acos(0.25))
    dihed_err = abs(theta_W_deg - half_dihed_deg)
    assert dihed_err < 1e-14
    n_reg = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [-0.25, math.sqrt(15.0) / 4.0, 0.0, 0.0],
        [-0.25, -math.sqrt(15.0) / 12.0, math.sqrt(5.0 / 6.0), 0.0],
        [-0.25, -math.sqrt(15.0) / 12.0, -math.sqrt(5.0 / 24.0), math.sqrt(5.0 / 8.0)],
        [-0.25, -math.sqrt(15.0) / 12.0, -math.sqrt(5.0 / 24.0), -math.sqrt(5.0 / 8.0)],
    ])
    assert float(np.max(np.abs(mm(n_reg, n_reg.T) - (1.25 * np.eye(5) - 0.25 * np.ones((5, 5)))))) < 1e-14
    u_eq = (n_reg[3] + n_reg[4]) / np.linalg.norm(n_reg[3] + n_reg[4])
    assert abs(float(np.dot(n_reg[3], u_eq)) - math.sqrt(3.0 / 8.0)) < 1e-14

    # --- 5D: Two-Loop SM RGE Inversion & Comparison Table (consistent PDG 2024 MS-bar inputs + 5f m_t sensitivity) ---
    M_Z, m_t, M_P = 91.1880, 172.6, 1.2209e19
    M_Pl_red = M_P / math.sqrt(8.0 * PI)
    aem_inv_MZ, s2w_MZ, as_MZ, yt_0, yt_mt = 127.930, 0.23129, 0.1180, 0.95, 0.935
    l1 = 1.0 / (16.0 * PI * PI)
    l2 = l1 * l1
    b_sm = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
    b_sm5_full = b_sm - np.array([17.0 / 30.0, 1.0 / 2.0, 2.0 / 3.0])
    b_sm5_qcd = np.array([41.0 / 10.0, -19.0 / 6.0, -23.0 / 3.0])
    B_sm = np.array([[199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
                     [9.0 / 10.0, 35.0 / 6.0, 12.0],
                     [11.0 / 10.0, 9.0 / 2.0, -26.0]])
    c_yt = np.array([17.0 / 10.0, 3.0 / 2.0, 2.0])

    def rhs_2l(t, y):
        g = y[:3]
        yt = y[3]
        dg = l1 * b_sm * (g ** 3) + l2 * (g ** 3) * (np.dot(B_sm, g * g) - c_yt * yt * yt)
        dyt = l1 * yt * (4.5 * yt * yt - 8.0 * g[2]**2 - 2.25 * g[1]**2 - 0.85 * g[0]**2)
        return [dg[0], dg[1], dg[2], dyt]

    def rhs_2l_5f_full(t, y):
        g = y[:3]
        dg = l1 * b_sm5_full * (g ** 3) + l2 * (g ** 3) * np.dot(B_sm, g * g)
        return [dg[0], dg[1], dg[2], 0.0]

    def rhs_2l_5f_qcd(t, y):
        g = y[:3]
        yt = y[3]
        dg = l1 * b_sm5_qcd * (g ** 3) + l2 * (g ** 3) * (np.dot(B_sm, g * g) - c_yt * yt * yt)
        dyt = l1 * yt * (4.5 * yt * yt - 8.0 * g[2]**2 - 2.25 * g[1]**2 - 0.85 * g[0]**2)
        return [dg[0], dg[1], dg[2], dyt]

    def run_up_invert(mu_uv, alpha_s_val=as_MZ, threshold="6f"):
        a1_0 = (5.0 / 3.0) / (aem_inv_MZ * (1.0 - s2w_MZ))
        a2_0 = 1.0 / (aem_inv_MZ * s2w_MZ)
        y0 = [math.sqrt(4.0 * PI * a1_0), math.sqrt(4.0 * PI * a2_0), math.sqrt(4.0 * PI * alpha_s_val), yt_0]
        t_mt = math.log(m_t / M_Z)
        t_uv = math.log(mu_uv / M_Z)
        if threshold == "6f":
            yf = rk4_integrate(rhs_2l, 0.0, t_uv, y0, n_steps=4000)
        elif threshold == "5f_full":
            ym = rk4_integrate(rhs_2l_5f_full, 0.0, t_mt, y0, n_steps=400)
            ym[3] = yt_mt
            yf = rk4_integrate(rhs_2l, t_mt, t_uv, ym, n_steps=4000)
        elif threshold == "5f_qcd":
            ym = rk4_integrate(rhs_2l_5f_qcd, 0.0, t_mt, y0, n_steps=400)
            yf = rk4_integrate(rhs_2l, t_mt, t_uv, ym, n_steps=4000)
        else:
            raise ValueError(threshold)
        a1, a2, a3 = [4.0 * PI / (yf[i] ** 2) for i in range(3)]
        cpf = a1 / 2.5
        cff = (a3 - cpf) / 1.5
        cpp = a2 - 1.5 * cpf
        return {
            "a1_inv": float(a1), "a2_inv": float(a2), "a3_inv": float(a3), "yt": float(yf[3]),
            "c_ff": float(cff), "c_pp": float(cpp), "c_pf": float(cpf),
            "c_pf_over_c_ff": float(cpf / cff), "c_pp_over_c_ff": float(cpp / cff),
            "c_ff_over_c_pp": float(cff / cpp), "c_pf_over_c_pp": float(cpf / cpp),
        }

    inv_MP = run_up_invert(M_P, as_MZ, "6f")
    inv_MP_lo = run_up_invert(M_P, as_MZ - 0.0009, "6f")
    inv_MP_hi = run_up_invert(M_P, as_MZ + 0.0009, "6f")
    inv_MP_5f_full = run_up_invert(M_P, as_MZ, "5f_full")
    inv_MP_5f_qcd = run_up_invert(M_P, as_MZ, "5f_qcd")
    inv_Mred = run_up_invert(M_Pl_red, as_MZ, "6f")
    assert abs(inv_MP["c_pf_over_c_ff"] - 0.49945) < 1e-4
    assert inv_MP_lo["c_pf_over_c_ff"] < 0.5 < inv_MP_hi["c_pf_over_c_ff"]

    # Unified Proposition 2/3 normalization: alpha_i^{-1}(mu_UV) = K_0 * K_i with c_ff = 1 (so K_0 == c_ff(mu_UV))
    def run_down_model(K3, K2, K1, mu_uv, label):
        t_uv = math.log(mu_uv / M_Z)
        yt_uv = run_up_invert(mu_uv)["yt"]

        def eval_k0(K0):
            y_uv = [math.sqrt(4 * PI / (K0 * K1)), math.sqrt(4 * PI / (K0 * K2)), math.sqrt(4 * PI / (K0 * K3)), yt_uv]
            ym = rk4_integrate(rhs_2l, t_uv, 0.0, y_uv, n_steps=3000)
            a1m, a2m, a3m = [4 * PI / (ym[i] ** 2) for i in range(3)]
            aem = (5.0 / 3.0) * a1m + a2m
            return float(aem), float(a2m / aem), float(1.0 / a3m)

        # Equal SU(5) (K = (5/2, 5/2, 5/2), ratio 1:1:1) at M_P hits a QCD Landau pole well above M_Z!
        if abs(K3 - K2) < 1e-12 and abs(K2 - K1) < 1e-12:
            aG_1L = (aem_inv_MZ - ((5.0 / 3.0) * b_sm[0] + b_sm[1]) * t_uv / (2.0 * PI)) * (3.0 / 8.0)
            K0_1L = aG_1L / K1
            assert abs(K0_1L * K1 - aG_1L) < 1e-12
            a2_1L = aG_1L + (b_sm[1] / (2.0 * PI)) * t_uv
            s2w_1L = a2_1L / aem_inv_MZ
            mu_landau_1L = mu_uv * math.exp(-2.0 * PI * aG_1L / abs(b_sm[2]))
            y = np.array([math.sqrt(4 * PI / aG_1L)] * 3 + [yt_uv], dtype=np.float64)
            t_cur, dt = t_uv, -t_uv / 4000.0
            mu_as1_2L = None
            for _ in range(4000):
                k1 = np.array(rhs_2l(t_cur, y))
                k2 = np.array(rhs_2l(t_cur + 0.5 * dt, y + 0.5 * dt * k1))
                k3 = np.array(rhs_2l(t_cur + 0.5 * dt, y + 0.5 * dt * k2))
                k4 = np.array(rhs_2l(t_cur + dt, y + dt * k3))
                y = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                t_cur += dt
                if y[2] >= math.sqrt(4.0 * PI):
                    mu_as1_2L = M_Z * math.exp(t_cur)
                    break
            return {
                "label": label, "mu_uv_GeV": mu_uv, "K_tuple": [K3, K2, K1], "K0": float(K0_1L),
                "alpha_inv_uv": [float(K0_1L * K3), float(K0_1L * K2), float(K0_1L * K1)],
                "sin2_tW_MZ": float(s2w_1L), "sin2_tW_err_pct": float(100.0 * (s2w_1L - s2w_MZ) / s2w_MZ),
                "alpha_s_MZ": None, "alpha_s_err_pct": None,
                "mu_landau_1L_GeV": float(mu_landau_1L), "mu_alpha_s_eq_1_2L_GeV": float(mu_as1_2L),
            }

        K0_est = (aem_inv_MZ - ((5.0 / 3.0) * b_sm[0] + b_sm[1]) * t_uv / (2.0 * PI)) / ((5.0 / 3.0) * K1 + K2)
        K0_star = bisect_root(lambda k: eval_k0(k)[0] - aem_inv_MZ, 0.94 * K0_est, 1.06 * K0_est)
        aem_out, s2w_out, as_out = eval_k0(K0_star)
        assert abs(aem_out - aem_inv_MZ) < 1e-8
        return {
            "label": label, "mu_uv_GeV": mu_uv, "K_tuple": [K3, K2, K1], "K0": float(K0_star),
            "alpha_inv_uv": [float(K0_star * K3), float(K0_star * K2), float(K0_star * K1)],
            "sin2_tW_MZ": s2w_out, "sin2_tW_err_pct": 100.0 * (s2w_out - s2w_MZ) / s2w_MZ,
            "alpha_s_MZ": as_out, "alpha_s_err_pct": 100.0 * (as_out - as_MZ) / as_MZ,
        }

    rge_bench = [
        run_down_model(2.5, 2.5, 2.5, M_P, "SU(5) equal (5/2, 5/2, 5/2) [1:1:1] at M_P"),
        run_down_model(2.0, 7.0 / 4.0, 5.0 / 4.0, M_P, "Chiral (2, 7/4, 5/4) [8:7:5] at M_P"),
        run_down_model(2.0, 7.0 / 4.0, 5.0 / 4.0, M_Pl_red, "Chiral (2, 7/4, 5/4) [8:7:5] at M_{Pl,red}"),
        run_down_model(2.0, 67.0 / 36.0, 5.0 / 4.0, M_P, "Parity-shifted (2, 67/36, 5/4) [72:67:45] at M_P"),
    ]

    # Causal triangle parity P_Delta = (-1)^{n_P}
    past_set = {3, 4}
    tris = [(i, j, k) for i in range(5) for j in range(i + 1, 5) for k in range(j + 1, 5)]
    def tri_parity(edge):
        inc = [t for t in tris if edge[0] in t and edge[1] in t]
        ne = sum(1 for t in inc if sum(1 for v in t if v in past_set) % 2 == 0)
        return (ne, len(inc) - ne)
    assert tri_parity((0, 1)) == (1, 2) and tri_parity((0, 3)) == (1, 2) and tri_parity((3, 4)) == (3, 0)

    # --- 5E: Analytic Undirected-Weight No-Go Theorem (parameterized by tau = T/R, delta = (Z^2 - T^2)/R^2) ---
    tgt_u, tgt_v = inv_MP["c_ff_over_c_pp"], inv_MP["c_pf_over_c_pp"]
    mred_u, mred_v = inv_Mred["c_ff_over_c_pp"], inv_Mred["c_pf_over_c_pp"]

    def minkowski_circumcenter(pts):
        p0 = pts[0]
        E = np.array([p - p0 for p in pts[1:]], dtype=float)
        G = mm(E, ETA, E.T)
        c = np.linalg.solve(G, 0.5 * np.diag(G))
        return p0 + np.dot(c, E)

    def dec_hodge_2to3(Z, tau):
        verts = np.array([
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -0.5, +0.5 * math.sqrt(3.0), 0.0],
            [0.0, -0.5, -0.5 * math.sqrt(3.0), 0.0],
            [tau, 0.0, 0.0, +Z],
            [tau, 0.0, 0.0, -Z],
        ])
        O4 = minkowski_circumcenter(verts)
        O_tet = [minkowski_circumcenter([verts[k] for k in range(5) if k != a]) for a in range(5)]
        def fh(a, b):
            tri = [verts[k] for k in range(5) if k not in (a, b)]
            u, v = tri[1] - tri[0], tri[2] - tri[0]
            Ap = 0.5 * math.sqrt(max(mdot(u, u) * mdot(v, v) - mdot(u, v) ** 2, 0.0))
            Oab = minkowski_circumcenter(tri)
            d1, d2 = O_tet[a] - O_tet[b], O4 - Oab
            Btot = np.outer(d1, d2) - np.outer(d2, d1)
            Ad = 0.5 * math.sqrt(abs(0.5 * float(np.sum(Btot * mm(ETA, Btot, ETA)))))
            return Ad / Ap
        return fh(0, 1), fh(3, 4), fh(0, 3), O4, O_tet, minkowski_circumcenter([verts[0], verts[1], verts[2]]), minkowski_circumcenter([verts[1], verts[2], verts[4]])

    # Verify explicit closed-form Minkowski circumcenters, w_pp^DEC, w_pf^DEC, delta=1 singularity, and Eq. (25)
    hodge_id_err = 0.0
    circumcenter_err = 0.0
    w_closed_err = 0.0
    for tau in [0.05, 0.15, 0.25, 0.35, 0.45]:
        for delta in [0.15, 0.35, 0.50, 0.75, 1.00, 1.40, 2.50]:
            Z = math.sqrt(delta + tau * tau)
            cf, cp, cpf, O4, O_tet, O34, O03 = dec_hodge_2to3(Z, tau)
            O4_a = np.array([(1.0 - delta) / (2.0 * tau), 0.0, 0.0, 0.0])
            O34_a = np.array([0.0, 0.0, 0.0, 0.0])
            Ot4_a = ((delta - 1.0) / (2.0 * delta)) * np.array([tau, 0.0, 0.0, +Z])
            Ot3_a = ((delta - 1.0) / (2.0 * delta)) * np.array([tau, 0.0, 0.0, -Z])
            Ot0_a = np.array([tau * (2.0 * delta - 1.0) / (1.0 - 4.0 * tau * tau),
                              (delta + 2.0 * tau * tau - 1.0) / (1.0 - 4.0 * tau * tau), 0.0, 0.0])
            O03_a = np.array([(2.0 * delta - 1.0) / (4.0 * delta + 1.0) * tau,
                              -(delta + 1.0) / (4.0 * delta + 1.0), 0.0,
                              -(2.0 * delta - 1.0) / (4.0 * delta + 1.0) * Z])
            circumcenter_err = max(
                circumcenter_err,
                float(np.linalg.norm(O4 - O4_a)), float(np.linalg.norm(O34 - O34_a)),
                float(np.linalg.norm(O_tet[4] - Ot4_a)), float(np.linalg.norm(O_tet[3] - Ot3_a)),
                float(np.linalg.norm(O_tet[0] - Ot0_a)), float(np.linalg.norm(O03 - O03_a)),
            )
            wpp_a = ((1.0 - delta) ** 2 * Z) / (3.0 * math.sqrt(3.0) * tau * delta)
            wpf_a = (Z / (2.0 * math.sqrt(3.0) * tau * delta)) * (
                (1.0 - delta) ** 2 + 4.0 * tau * tau * delta * (2.0 * delta - 1.0) ** 2 / ((1.0 - 4.0 * tau * tau) * (4.0 * delta + 1.0))
            )
            w_closed_err = max(w_closed_err, abs(cp - wpp_a), abs(cpf - wpf_a))
            if abs(delta - 1.0) < 1e-12:
                assert abs(cp) < 1e-14 and cpf > 0.0
            else:
                exact_ratio = 1.5 + (6.0 * tau * tau / (1.0 - 4.0 * tau * tau)) * (delta * (2.0 * delta - 1.0) ** 2) / ((4.0 * delta + 1.0) * (1.0 - delta) ** 2)
                hodge_id_err = max(hodge_id_err, abs(cpf / cp - exact_ratio))
    assert hodge_id_err < 1e-11 and circumcenter_err < 1e-11 and w_closed_err < 1e-11

    v_primal_lb_at_tgt = math.sqrt(1.0 / 9.0 + 0.75 * tgt_u * tgt_u)
    v_m4_lb_at_tgt = 2.0 * tgt_u / (3.0 * tgt_u + 1.0)
    u_m4_opt, f_m4_opt = golden_minimize(lambda u: (u - tgt_u) ** 2 + (2.0 * u / (3.0 * u + 1.0) - tgt_v) ** 2, 0.2, 2.0)
    dist_m4_exact = math.sqrt(f_m4_opt)

    def exact_acosh(x):
        return math.log(2.0 * x) - 1.0 / (4.0 * x * x) if x > 1e8 else math.acosh(x)

    def model4_uv(eps1, delta):
        tau2 = 0.25 * (1.0 - eps1)
        Z = math.sqrt(delta + tau2)
        App = 0.75 * math.sqrt(3.0)
        Aff = math.sqrt((1.0 - tau2) * (delta + tau2))
        Apf = 0.5 * math.sqrt(3.0) * math.sqrt(0.25 + delta)
        tff = exact_acosh((1.0 + 2.0 * tau2) / eps1)
        tpp = exact_acosh((delta + 2.0 * tau2) / delta)
        tpf = exact_acosh(Z / math.sqrt(eps1 * delta))
        return (Aff / tff) / (App / tpp), (Apf / tpf) / (App / tpp), tff, tpp, tpf

    # Verify strict interior positivity over finite spacelike scan AND O(1/ln(1/eps)) -> 0^+ asymptotic decay
    interior_all_positive = True
    for tau in np.concatenate([np.linspace(0.005, 0.495, 80), 0.5 - np.geomspace(1e-7, 1e-2, 20)]):
        eps1 = 1.0 - 4.0 * tau * tau
        for delta in np.geomspace(1e-7, 4.0, 70):
            u, v_val, _, _, _ = model4_uv(float(eps1), float(delta))
            if v_val <= 2.0 * u / (3.0 * u + 1.0):
                interior_all_positive = False
    assert interior_all_positive

    asymp_margins = []
    for log_e in [-2, -4, -8, -16]:
        u, v_val, _, _, _ = model4_uv(10.0 ** log_e, 10.0 ** (2 * log_e))
        asymp_margins.append({"log10_eps1": log_e, "margin": float(v_val - 2.0 * u / (3.0 * u + 1.0))})
    assert all(m["margin"] > 0.0 for m in asymp_margins)
    assert asymp_margins[-1]["margin"] < asymp_margins[0]["margin"]

    # Check M_{Pl,red} margin above the A/|Theta| envelope and exact near-null boost parameters hitting M_{Pl,red}
    mred_env = 2.0 * mred_u / (3.0 * mred_u + 1.0)
    mred_margin = mred_v - mred_env
    assert mred_margin > 0.0
    ratio_v = mred_v / mred_env
    S_est = math.log(3.0) / (ratio_v - 1.0)
    tff_est = S_est / (1.0 + 3.0 * mred_u)
    tpp_est = 3.0 * mred_u * tff_est
    le1, ldel = math.log10(3.0) - tff_est / math.log(10.0), -tpp_est / math.log(10.0)
    for _ in range(15):
        u0, v0, tff_m, tpp_m, tpf_m = model4_uv(10.0 ** le1, 10.0 ** ldel)
        du1, dv1 = (np.array(model4_uv(10.0 ** (le1 + 1e-5), 10.0 ** ldel)[:2]) - np.array([u0, v0])) / 1e-5
        du2, dv2 = (np.array(model4_uv(10.0 ** le1, 10.0 ** (ldel + 1e-5))[:2]) - np.array([u0, v0])) / 1e-5
        step = np.linalg.solve(np.array([[du1, du2], [dv1, dv2]]), np.array([mred_u - u0, mred_v - v0]))
        le1 += float(step[0]); ldel += float(step[1])
    u_hit, v_hit, tff_hit, tpp_hit, tpf_hit = model4_uv(10.0 ** le1, 10.0 ** ldel)
    assert abs(u_hit - mred_u) < 1e-10 and abs(v_hit - mred_v) < 1e-10

    print(f"  64 Z_2^6 sectors: SU(5)={n_su5}, G_SM-only={n_gsm_only}, SU(2)xU(1)-only={n_su2_only} (lex vs cyc diff={ord_diff:.2e}, 60-triple err={max(tri_err_lex, tri_err_cyc):.2e})")
    print(f"  S_3 x S_2 orbits: {len(orbits)} total, 4 invariant sids={inv_sids}; unique min-Wilson(3) & k_+=3 sid={min_wilson_and_k3_sids}; sid=7 mass: {n_z2_0} @ 0, {n_z2_2} @ 2")
    print(f"  Remark 2 U(+-pi/2): ker_dim={theta_check[2]['ker_dim']} (non-Lie leak Frob={theta_check[2]['ker_lie_leak_frob']:.6f} == 1/sqrt(8))")
    print(f"  Glued-cell averaging 8:7:5: Phi^4 err={glue_phi4_err:.2e}, para err={glue_para_err:.2e}, K^glue A/B err={glue_formA_err:.2e}/{glue_formB_err:.2e}, U(theta) mix err={glue_theta_err:.2e}, det err={glue_theta_det_err:.2e}")
    print(f"  Chiral P_chiral equiv err={chiral_875_err:.2e}, Kirchhoff L_K5==2K err={kirchhoff_max_err:.2e}, sin^2(tW)=21/46={sin2_tW_875:.6f}; half-dihedral theta_W={theta_W_deg:.6f} deg (err={dihed_err:.2e})")
    print(f"  DEC Hodge >= 3/2 id err={hodge_id_err:.2e} (centers={circumcenter_err:.2e}, closed_w={w_closed_err:.2e}); primal v(u*)>{v_primal_lb_at_tgt:.4f}")
    print(f"  Model 4 A/|Theta|: M_P v(u*)>{v_m4_lb_at_tgt:.4f} (dist={dist_m4_exact:.4f}); M_Pl,red margin={mred_margin:+.5f} hit at Theta_ff={tff_hit:.1f}, Theta_pp={tpp_hit:.1f}, log10(eps1)={le1:.1f}, log10(delta)={ldel:.1f}")
    print(f"  2-loop PDG 2024 inversion at M_P (6f): c_pf/c_ff = {inv_MP['c_pf_over_c_ff']:.5f} (1sig [{inv_MP_lo['c_pf_over_c_ff']:.4f}, {inv_MP_hi['c_pf_over_c_ff']:.4f}]), c_pp/c_ff = {inv_MP['c_pp_over_c_ff']:.4f}")
    print(f"  2-loop m_t=172.6 GeV threshold sensitivity: 5f_full c_pf/c_ff={inv_MP_5f_full['c_pf_over_c_ff']:.5f}, 5f_qcd c_pf/c_ff={inv_MP_5f_qcd['c_pf_over_c_ff']:.5f}")
    print(f"  2-loop PDG 2024 inversion at M_Pl,red: c_pf/c_ff = {inv_Mred['c_pf_over_c_ff']:.5f}, c_pp/c_ff = {inv_Mred['c_pp_over_c_ff']:.4f}")
    for row in rge_bench:
        as_str = f"{row['alpha_s_MZ']:.4f} ({row['alpha_s_err_pct']:+.2f}%)" if row["alpha_s_MZ"] is not None else "Landau pole"
        print(f"    [{row['label']:50s}] K0={row['K0']:.3f}, sin^2(tW)={row['sin2_tW_MZ']:.5f} ({row['sin2_tW_err_pct']:+.2f}%), alpha_s={as_str}")

    return {
        "sectors_64": {"full_su5": n_su5, "gsm_only": n_gsm_only, "su2_u1_only": n_su2_only,
                       "ordering_diff": ord_diff, "tri_id_60_err": max(tri_err_lex, tri_err_cyc),
                       "tet_id_err": max(tet_err_lex, tet_err_cyc), "z34_unitary_err": z34_err_cyc,
                       "n_s3xs2_orbits": len(orbits), "s3xs2_invariant_sids": inv_sids,
                       "wilson_frust_histogram": {str(k): v for k, v in sorted(wilson_hist.items())},
                       "k3_wilson_histogram": {str(k): v for k, v in sorted(k3_wilson_hist.items())},
                       "unique_min_wilson_and_k3_sids": min_wilson_and_k3_sids},
        "sid7_glued_breaking": {"massless": n_z2_0, "heavy_m2_2": n_z2_2, "u_theta_family": theta_check},
        "glued_cell_unification_875": {
            "hermiticity_err": glue_herm_err,
            "phi4_err": glue_phi4_err,
            "phi_gSM_err": glue_phi_gsm_err,
            "phi2_XY_minus_I_err": glue_phi2_xy_err,
            "parallelogram_law_err": glue_para_err,
            "W_glue_diag_err": glue_wdiag_err,
            "M2_ad_match_err": glue_m2_match_err,
            "K_glue_FormA_err": glue_formA_err,
            "K_glue_FormB_err": glue_formB_err,
            "K_glue_U_theta_mixing_err": glue_theta_err,
            "K_glue_U_theta_det_rel_err": glue_theta_det_err,
        },
        "chiral_875": {"gram_err": chiral_875_err, "gen_theorem_err": gen_err, "sin2_tW_bare": sin2_tW_875},
        "k5_kirchhoff_laplacian": {
            "chiral_1_1_half_eigs": kirchhoff_chiral_eigs,
            "chiral_err": kirchhoff_chiral_err,
            "pdg_err": kirchhoff_pdg_err,
            "rand_err": kirchhoff_rand_err,
            "max_err": kirchhoff_max_err,
        },
        "regular_4simplex_dihedral": {"theta_W_deg": theta_W_deg, "half_dihedral_deg": half_dihed_deg, "err": dihed_err},
        "undirected_nogo": {
            "dec_hodge_3over2_identity_err": hodge_id_err,
            "dec_circumcenter_err": circumcenter_err,
            "dec_closed_weight_err": w_closed_err,
            "pdg_target_u_ff_pp": tgt_u, "pdg_target_v_pf_pp": tgt_v,
            "primal_area_v_lower_bound_at_target": v_primal_lb_at_tgt,
            "model4_v_lower_bound_at_target": v_m4_lb_at_tgt,
            "model4_min_2d_dist": dist_m4_exact,
            "model4_opt_u": u_m4_opt,
            "model4_interior_all_positive": interior_all_positive,
            "model4_asymptotic_margins": asymp_margins,
            "model4_mred_margin": mred_margin,
            "model4_mred_hit": {"Theta_ff": tff_hit, "Theta_pp": tpp_hit, "Theta_pf": tpf_hit,
                                "log10_eps1": le1, "log10_delta": ldel},
        },
        "rge_2loop_inversion_MP": inv_MP,
        "rge_2loop_inversion_MP_1sigma_cpf_cff": [inv_MP_lo["c_pf_over_c_ff"], inv_MP_hi["c_pf_over_c_ff"]],
        "rge_2loop_inversion_MP_5f_full": inv_MP_5f_full,
        "rge_2loop_inversion_MP_5f_qcd": inv_MP_5f_qcd,
        "rge_2loop_inversion_MPlred": inv_Mred,
        "rge_benchmarks": rge_bench,
    }


def main():
    r2 = verify_section2_lie_algebra_and_splitting()
    r3_full = verify_section3_stabilizer_code_and_anomalies()
    k5_lex = r3_full.pop("k5_lex")
    k5_cyc = r3_full.pop("k5_cyc")
    r4 = verify_section4_ko6_and_single_higgs()
    r5 = verify_section5_flux_breaking_nogo_and_rge(k5_lex, k5_cyc)

    out_path = ANC_DIR / "k5_verification_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "section2_lie_algebra_and_splitting": r2,
            "section3_stabilizer_code_and_anomalies": r3_full,
            "section4_ko6_and_single_higgs": r4,
            "section5_flux_breaking_nogo_and_rge": r5,
        }, f, indent=2)
    print(f"\nALL VERIFICATION CHECKS PASSED. Saved results to {out_path}")


if __name__ == "__main__":
    main()
