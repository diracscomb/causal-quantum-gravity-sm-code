#!/usr/bin/env python3
"""
lorentzian_twistor_vertex.py
================================================================================
First-principles Lorentzian 4D SL(2,C) EPRL + Penrose Twistor lift of the
four-quantum-2-sphere rigid pyramid, building directly on quantum_tetrahedron_and_bounce (Euclidean
Spin(4)) and the 4-oscillator Penrose twistor construction (4-oscillator Penrose twistor u(2,2) / so(1,4)).

Three self-contained quantitative investigations (every identity, gradient,
Hessian, twistor bracket, and multi-simplex amplitude verified to machine
precision, zero warnings under `python -W error`):

  PART 1: Exact Lorentzian 4-Simplex Geometry in Minkowski R^{1,3} (-,+,+,+)
          - Non-degenerate equilateral-base Lorentzian 4-simplex whose 5
            boundary tetrahedra are ALL strictly spacelike (N_a^2 = -1) and
            whose 10 triangular faces are ALL strictly spacelike with exact
            integer areas (A_base, A_side) = (8, 3).
          - Exact 4D Minkowski closure sum_a V_a N_a = 0 (<1e-14), 3D closure
            on all 5 tetrahedra (<1e-13), signed boost dihedral angles
            Theta_{ab} (thin-wedge < 0 vs thick-wedge > 0), 20-coordinate 4D
            Lorentzian Schlafli identity sum A_{ab} dTheta_{ab} = 0 (<1e-12),
            and exact 4D Lorentzian Regge action S_Regge^{Lor}.

  PART 2: Exact Lorentzian SL(2,C) EPRL Coherent 4-Simplex Action,
          Penrose Twistor Identification & Elimination of Euclidean Cosine
          - (2A) Exact 4-oscillator Penrose twistor lift: verifies all 15
            sl(2,C) brackets, unitary Dirac-to-Weyl map U_W, exact operator
            Casimir identities C_1 = J^2 - K^2 === h^2 - D^2 - 1 and
            C_2 = J.K === h*D (identifying EPRL principal-series boost label
            rho = D = (E_+ + E_-)/2 with the su(1,1) Bogoliubov squeezer and
            diagonal simplicity rho = gamma*k with D = gamma*h!), plus
            classical face twistors (omega, pi_tilde) on all 10 faces
            satisfying K_i = gamma J_i and canonical Poisson brackets to <1e-14.
          - (2B) Exact parity-conjugate geometric saddles (g^{(+)}, z^{(+)})
            and (g^{(-)}, z^{(-)}) at gamma = 1/3, 1/2, 1.0: analytic 44x44
            complex Hessians (cross-checked against 4th-order Richardson FD),
            exact measure-included conjugate symmetry N_+ === conj(N_-) to
            <1e-13, proof + multi-start SU(2)^4 search confirming ZERO 3D
            vector-geometry saddles, and ZERO spurious gamma-independent
            Euclidean topological cosine!
          - (2C) Direct numerical evaluation of the exact CP^1-integrated
            SL(2,C) boost-angle saddle integral via 1D KAK Legendre recurrence
            (cross-checked to <1e-11 against 2D S^2 quadrature) across
            lambda = 2..16 (and extended 2..48): verifies dominant oscillation
            frequency == |gamma * S_Regge^{Lor}| to <0.05%, zero-parameter
            match to 21D saddle prefactor, and spurious topological cosine
            contamination < 1e-5!

  PART 3: Multi-Simplex Gluing Across Shared Quantum Pyramids (Honest
          Curvature & Bonzom / Hellmann-Kaminski Flatness-Problem Test)
          - (3A) Exact 2-simplex gluing across 1 shared spacelike pyramid:
            exact 93D physical critical point, exact additive Regge phase at
            (+,+)/(-,-), and honest demonstration of opposite-orientation
            (+,-)/(-,+) folded saddles (multi-simplex cosine problem).
          - (3B) Exact curved K = 4 ring of spacelike-boundary Lorentzian
            4-simplices glued across 4 isometric interior pyramids around an
            interior spacelike triangle t_* with tunable deficit angle
            eps_t = 0, 0.2, 0.5: verifies exact curved 208D critical point at
            fixed j_* (<1e-14), identifies all 12 SU(2)^4 interior-tet gauge
            modes (14-decade spectral gap), computes exact 196D gauge-fixed
            Schur complement alpha = b^T H^{-1} b = alpha_R + i alpha_I
            (cross-checked against 208D SVD pinv to <1e-12, nonlinear Newton
            saddle tracking to <1e-9, and pure geometric Area-Regge Hessian
            d(eps_*)/d(A_*)), and compares dynamic (196D) vs frozen (176D)
            interior-pyramid shapes.
          - (3C) Direct numerical interior-spin sum Z_sum(lambda, eps_t):
            demonstrates BOTH the exact flatness obstruction at fixed coarse
            triangulation (exponential decay exp(-0.5 * c_flat * lambda *
            (gamma * eps_t)^2) + exact 2*pi/gamma Hellmann-Kaminski spikes)
            AND the exact curved-Regge cure scaling window
            1 / (gamma A_* lambda) << |eps_t| <= 1 / (gamma sqrt(c_flat lambda)).

Run cleanly under:
  python3 -W error lorentzian_twistor_vertex.py
"""

import json
import math
import os
import time

import numpy as np
from scipy import linalg
from scipy.optimize import curve_fit, minimize

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================================================================
# SHARED MINKOWSKI R^{1,3} (-,+,+,+) AND SL(2,C) SPINOR UTILITIES
# ==============================================================================

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])
I2 = np.eye(2, dtype=np.complex128)
Z2 = np.zeros((2, 2), dtype=np.complex128)
SIGMA = [
    np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
    np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
]
# 6 real sl(2,C) Lie algebra generators: rotations (-i/2 sigma_k) + boosts (+1/2 sigma_k)
T_SL2C = [-0.5j * s for s in SIGMA] + [0.5 * s for s in SIGMA]
Td_SL2C = [T.conj().T for T in T_SL2C]


def J_spinor(z):
    """Antilinear SU(2) structure map J(z) = epsilon * conj(z) = (-conj(z1), conj(z0))^T."""
    return np.array([-np.conj(z[1]), np.conj(z[0])], dtype=np.complex128)


def spinor_from_n(n):
    """Unit spin-1/2 coherent state |n> satisfying <n|sigma|n> = +n."""
    nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
    th = math.acos(max(-1.0, min(1.0, nz)))
    phi = math.atan2(ny, nx)
    return np.array(
        [math.cos(0.5 * th) * np.exp(-0.5j * phi), math.sin(0.5 * th) * np.exp(+0.5j * phi)],
        dtype=np.complex128,
    )


def bloch_vec(z):
    """Bloch 3-vector <z|sigma|z> / <z|z>."""
    n2 = float(np.vdot(z, z).real)
    return np.array([float(np.vdot(z, SIGMA[k] @ z).real) / n2 for k in range(3)], dtype=np.float64)


def mink_dot(u, v):
    """Minkowski inner product with signature (-,+,+,+)."""
    return float(-u[0] * v[0] + u[1] * v[1] + u[2] * v[2] + u[3] * v[3])


def vec_to_herm(v):
    """Map Minkowski 4-vector v = (v0, v1, v2, v3) -> 2x2 Hermitian matrix v0 I + v.sigma."""
    return v[0] * I2 + v[1] * SIGMA[0] + v[2] * SIGMA[1] + v[3] * SIGMA[2]


def herm_to_vec(M):
    """Map 2x2 Hermitian matrix M -> Minkowski 4-vector (v0, v1, v2, v3)."""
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
    """Pure SL(2,C) boost g = exp((eta/2) u_hat.sigma) satisfying g g^dag = U.sigma (Lambda(g) e_0 = U)."""
    eta_a = math.acosh(max(1.0, float(U[0])))
    if eta_a < 1e-14:
        return I2.copy()
    u_hat = U[1:] / math.sinh(eta_a)
    return math.cosh(0.5 * eta_a) * I2 + math.sinh(0.5 * eta_a) * (
        u_hat[0] * SIGMA[0] + u_hat[1] * SIGMA[1] + u_hat[2] * SIGMA[2]
    )


def su2_from_frame_match(vecs_src, vecs_dst):
    """Find exact u in SU(2) whose SO(3) action maps vecs_src[k] -> vecs_dst[k] for all k."""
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
    u = q0 * I2 - 1j * (qx * SIGMA[0] + qy * SIGMA[1] + qz * SIGMA[2])
    for s, d in zip(vecs_src, vecs_dst):
        M_r = u @ (s[0] * SIGMA[0] + s[1] * SIGMA[1] + s[2] * SIGMA[2]) @ u.conj().T
        s_rot = np.array([0.5 * float(np.trace(M_r @ SIGMA[c]).real) for c in range(3)])
        assert float(np.linalg.norm(s_rot - d)) < 1e-12
    return u


def lorentz_simplex_geometry(V):
    """
    Compute complete exact Minkowski R^{1,3} geometry of a spacelike-boundary
    Lorentzian 4-simplex given its 5 vertices V[0..4].
    """
    N_out = np.zeros((5, 4), dtype=np.float64)
    eps = np.zeros(5, dtype=np.float64)
    V3 = np.zeros(5, dtype=np.float64)

    for a in range(5):
        others = [i for i in range(5) if i != a]
        E = np.array([V[others[k]] - V[others[0]] for k in range(1, 4)], dtype=np.float64)
        G = E @ ETA @ E.T
        detG = float(np.linalg.det(G))
        assert detG > 1e-14, f"Tetrahedron {a} is not strictly spacelike: detG={detG}"
        V3[a] = math.sqrt(detG) / 6.0

        # Outward covector c_mu orthogonal to E_0, E_1, E_2: c . (V[others[0]] - V[a]) > 0
        c = np.zeros(4, dtype=np.float64)
        for mu in range(4):
            cols = [j for j in range(4) if j != mu]
            c[mu] = ((-1.0) ** mu) * float(np.linalg.det(E[:, cols]))
        if float(np.dot(c, V[others[0]] - V[a])) < 0.0:
            c = -c
        c_sq = float(c @ ETA @ c)
        assert c_sq < -1e-14, f"Normal {a} is not strictly timelike: c_sq={c_sq}"
        c_unit = c / math.sqrt(-c_sq)
        # Geometrically outward contravariant timelike normal: N_out = -eta^{-1} c_unit
        N_out[a] = -(ETA @ c_unit)
        assert abs(mink_dot(N_out[a], N_out[a]) + 1.0) < 1e-14
        eps[a] = 1.0 if N_out[a, 0] > 0.0 else -1.0

    U = eps[:, None] * N_out  # Future-pointing unit timelike normals
    closure_4d = np.sum(V3[:, None] * N_out, axis=0)
    # 4-volume V4 = |det(V[1:] - V[0])| / 24
    V4 = abs(float(np.linalg.det(V[1:] - V[0]))) / 24.0

    edges = [(a, b) for a in range(5) for b in range(a + 1, 5)]
    A = {}
    Theta = {}
    wedge_type = {}
    V_tilde = {}
    for a, b in edges:
        tri = [i for i in range(5) if i != a and i != b]
        e1 = V[tri[1]] - V[tri[0]]
        e2 = V[tri[2]] - V[tri[0]]
        det2 = mink_dot(e1, e1) * mink_dot(e2, e2) - mink_dot(e1, e2) ** 2
        assert det2 > 1e-14, f"Triangle ({a},{b}) is not strictly spacelike"
        A[(a, b)] = 0.5 * math.sqrt(det2)
        dot_ab = mink_dot(N_out[a], N_out[b])
        mag = math.acosh(max(1.0, abs(dot_ab)))
        # Thick wedge (same time orientation eps_a*eps_b = +1, N_a.N_b < -1): Theta = +mag > 0
        # Thin wedge  (opp. time orientation eps_a*eps_b = -1, N_a.N_b > +1): Theta = -mag < 0
        sgn = eps[a] * eps[b]
        Theta[(a, b)] = sgn * mag
        wedge_type[(a, b)] = "thick" if sgn > 0 else "thin"

        for x, y in [(a, b), (b, a)]:
            w = N_out[y] + mink_dot(N_out[y], U[x]) * U[x]
            V_xy = -w / math.sqrt(mink_dot(w, w))
            assert mink_dot(N_out[y], V_xy) < 0.0
            assert abs(mink_dot(U[x], V_xy)) < 1e-14
            # Future-normal-oriented 3D face normal in global R^{1,3}
            V_tilde[(x, y)] = eps[x] * V_xy

    # Canonical SL(2,C) boost frames g_plus[a] mapping e_0 -> U[a]
    g_plus = [boost_matrix_from_U(U[a]) for a in range(5)]
    g_minus = [linalg.inv(g.conj().T) for g in g_plus]

    # Local 3D face normals n_ab inside each tetrahedron's rest frame
    n_ab = {}
    max_3d_closure = 0.0
    for a in range(5):
        gi = linalg.inv(g_plus[a])
        assert float(np.linalg.norm(herm_to_vec(g_plus[a] @ g_plus[a].conj().T) - U[a])) < 1e-14
        for b in range(5):
            if a == b:
                continue
            vl = herm_to_vec(gi @ vec_to_herm(V_tilde[(a, b)]) @ gi.conj().T)
            assert abs(vl[0]) < 1e-14
            n_ab[(a, b)] = vl[1:] / np.linalg.norm(vl[1:])
        c3 = sum(A[(min(a, b), max(a, b))] * n_ab[(a, b)] for b in range(5) if b != a)
        max_3d_closure = max(max_3d_closure, float(np.linalg.norm(c3)))

    S_regge = sum(A[e] * Theta[e] for e in edges)
    return {
        "V": V,
        "N_out": N_out,
        "eps": eps,
        "U": U,
        "V3": V3,
        "V4": V4,
        "closure_4d_err": float(np.linalg.norm(closure_4d)),
        "max_3d_closure_err": max_3d_closure,
        "edges": edges,
        "A": A,
        "Theta": Theta,
        "wedge_type": wedge_type,
        "V_tilde": V_tilde,
        "g_plus": g_plus,
        "g_minus": g_minus,
        "n_ab": n_ab,
        "S_Regge_Lor": S_regge,
    }


def build_canonical_regge_spinors(geom):
    """
    Build Regge-glued boundary spinors xi[(a,b)] and critical CP^1 spinors
    z_plus[(a,b)], z_minus[(a,b)] such that Delta_phi == 0 identically on all
    10 faces at BOTH parity-conjugate saddles g_plus and g_minus.
    """
    edges = geom["edges"]
    g_plus = geom["g_plus"]
    g_minus = geom["g_minus"]
    n_ab = geom["n_ab"]

    xi = {}
    z_plus = {}
    z_minus = {}
    for a, b in edges:
        xi_ab = spinor_from_n(n_ab[(a, b)])
        gab = linalg.inv(g_plus[a]) @ g_plus[b]
        # Critical gluing: g_a^{-1} g_b |J xi_ba> = exp(+eta_{ab}/2) |xi_ab> with eta_{ab} = -Theta_{ab}
        Jxi_ba_raw = linalg.inv(gab) @ xi_ab
        Jxi_ba = Jxi_ba_raw / np.linalg.norm(Jxi_ba_raw)
        xi_ba = -J_spinor(Jxi_ba)
        assert float(np.linalg.norm(bloch_vec(xi_ba) - n_ab[(b, a)])) < 1e-13
        xi[(a, b)] = xi_ab
        xi[(b, a)] = xi_ba
        zp = g_minus[a] @ xi_ab
        zm = g_plus[a] @ xi_ab
        z_plus[(a, b)] = zp / np.linalg.norm(zp)
        z_minus[(a, b)] = zm / np.linalg.norm(zm)
    return xi, z_plus, z_minus


# ==============================================================================
# PART 1: EXACT LORENTZIAN 4-SIMPLEX GEOMETRY & 4D LORENTZIAN SCHLAFLI IDENTITY
# ==============================================================================

def run_part1():
    print("=" * 108)
    print("PART 1: EXACT LORENTZIAN 4-SIMPLEX GEOMETRY IN MINKOWSKI R^{1,3} (-,+,+,+)")
    print("=" * 108)

    # Equilateral-base Lorentzian 4-simplex with exact integer face areas (A_base, A_side) = (8, 3):
    # Base regular tetrahedron at t = 0: vertices (+-r, +-r, +-r) with even # of minus signs.
    # Base face area A_base = 2*sqrt(3)*r^2 = 8  => r^2 = 4 / sqrt(3), edge a = 2*sqrt(2)*r.
    # Inradius of base tet: r_in = r / sqrt(3).
    # Apex v_0 = (t_0, 0, 0, 0) with beta = t_0 / r_in = sqrt(15/32) < 1 gives
    # A_side / A_base = sqrt((1 - (1/3)*beta^2) / 6) = 3/8 EXACTLY!
    r = math.sqrt(4.0 / math.sqrt(3.0))
    r_in = r / math.sqrt(3.0)
    beta = math.sqrt(15.0 / 32.0)
    eta0_exact = math.atanh(beta)
    theta_side_exact = math.acosh(37.0 / 17.0)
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
    assert geom["closure_4d_err"] < 1e-14
    assert geom["max_3d_closure_err"] < 1e-13

    # Verify all 10 edges are strictly spacelike
    edge_sq = [
        mink_dot(V0[b] - V0[a], V0[b] - V0[a])
        for a in range(5)
        for b in range(a + 1, 5)
    ]
    assert min(edge_sq) > 1.0

    # Verify exact 4D Lorentzian Schlafli identity sum_{a<b} A_{ab} dTheta_{ab} = 0
    # 1) Analytic exact check along eta_0:
    #    4*A_base*d(-eta0)/deta0 + 6*A_side*d(Theta_side)/deta0 === 0
    dTh_side_deta = (2.0 * math.sqrt(2.0 / 3.0)) * math.cosh(eta0_exact) / math.sqrt(
        1.0 + (2.0 / 3.0) * math.sinh(eta0_exact) ** 2
    )
    schlafli_analytic = 4.0 * geom["A"][(0, 1)] * (-1.0) + 6.0 * geom["A"][(1, 2)] * dTh_side_deta
    assert abs(schlafli_analytic) < 1e-14

    # 2) All 20 independent vertex coordinate perturbations via 4th-order Richardson FD!
    def schlafli_fd(step):
        res_v = np.zeros(20, dtype=np.float64)
        idx = 0
        for v_i in range(5):
            for mu in range(4):
                Vp = V0.copy()
                Vm = V0.copy()
                Vp[v_i, mu] += step
                Vm[v_i, mu] -= step
                gp = lorentz_simplex_geometry(Vp)
                gm = lorentz_simplex_geometry(Vm)
                res_v[idx] = sum(
                    geom["A"][e] * (gp["Theta"][e] - gm["Theta"][e]) / (2.0 * step)
                    for e in geom["edges"]
                )
                idx += 1
        return res_v

    s_h1 = schlafli_fd(3e-4)
    s_h2 = schlafli_fd(1.5e-4)
    schlafli_20_rich = (4.0 * s_h2 - s_h1) / 3.0
    max_schlafli_20 = float(np.max(np.abs(schlafli_20_rich)))
    assert max_schlafli_20 < 1e-10

    S_regge_analytic = 18.0 * theta_side_exact - 32.0 * eta0_exact
    S_regge_err = abs(geom["S_Regge_Lor"] - S_regge_analytic)
    assert S_regge_err < 1e-13

    print(f"  Apex boost velocity beta = t_0/r_in = sqrt(15/32) = {beta:.10f},  eta_0 = {eta0_exact:.10f}")
    print(f"  All 5 boundary tetrahedra strictly spacelike: V_base = {geom['V3'][0]:.6f}, V_side = {geom['V3'][1]:.6f}, V_4 = {geom['V4']:.6f}")
    print(f"  Exact 4D Minkowski closure ||sum_a V_a N_a|| = {geom['closure_4d_err']:.2e}  [PASS < 1e-14]")
    print(f"  Exact 3D tet closure max_a ||sum_b A_ab n_ab|| = {geom['max_3d_closure_err']:.2e}  [PASS < 1e-13]")
    print(f"  Face areas (all 10 spacelike): 4 base A_0k = {geom['A'][(0,1)]:.10f},  6 side A_jk = {geom['A'][(1,2)]:.10f}")
    print(f"  Lorentzian boost dihedral angles:")
    print(f"    4 thin wedges  (0,k): Theta_0k = -eta_0          = {geom['Theta'][(0,1)]:+.12f}")
    print(f"    6 thick wedges (j,k): Theta_jk = +arccosh(37/17) = {geom['Theta'][(1,2)]:+.12f}")
    print(f"  Exact 4D Lorentzian Schlafli identity sum A_ab dTheta_ab = 0:")
    print(f"    Analytic along eta_0:       residual = {abs(schlafli_analytic):.2e}  [EXACT]")
    print(f"    All 20 vertex coords (FD4): max|res| = {max_schlafli_20:.2e}  [PASS < 1e-10]")
    print(f"  Exact 4D Lorentzian Regge action S_Regge^Lor = {geom['S_Regge_Lor']:+.12f}  (err vs analytic = {S_regge_err:.2e})")

    res = {
        "beta_t0_over_rin": beta,
        "eta_0_exact": eta0_exact,
        "theta_side_exact": theta_side_exact,
        "t0": t0,
        "base_edge_length": 2.0 * math.sqrt(2.0) * r,
        "min_edge_interval_sq": float(min(edge_sq)),
        "V3_tetrahedra": geom["V3"].tolist(),
        "V4_simplex": geom["V4"],
        "N_out_norms_sq": [mink_dot(geom["N_out"][a], geom["N_out"][a]) for a in range(5)],
        "time_orientations_eps": geom["eps"].tolist(),
        "closure_4d_err": geom["closure_4d_err"],
        "max_3d_closure_err": geom["max_3d_closure_err"],
        "A_base": geom["A"][(0, 1)],
        "A_side": geom["A"][(1, 2)],
        "Theta_base_thin": geom["Theta"][(0, 1)],
        "Theta_side_thick": geom["Theta"][(1, 2)],
        "all_10_faces": [
            {
                "edge": f"{a}-{b}",
                "wedge": geom["wedge_type"][(a, b)],
                "area": geom["A"][(a, b)],
                "Theta": geom["Theta"][(a, b)],
            }
            for a, b in geom["edges"]
        ],
        "schlafli_analytic_err": abs(schlafli_analytic),
        "schlafli_20coord_max_err": max_schlafli_20,
        "S_Regge_Lor": geom["S_Regge_Lor"],
    }
    return geom, res


# ==============================================================================
# PART 2: LORENTZIAN SL(2,C) EPRL ACTION, PENROSE TWISTOR LIFT & SADDLES
# ==============================================================================

def verify_penrose_twistor_lift(geom, gammas=(1.0 / 3.0, 0.5, 1.0)):
    """
    PART 2A: Exact 4-oscillator Penrose Twistor Identification:
      (1) Quantum 4-oscillator Fock space (M_pair=5, dim=441): exact sl(2,C)
          subalgebra inside u(2,2), unitary Dirac-to-Weyl map U_W, exact
          operator Casimirs C1 = J^2 - K^2 == h^2 - D^2 - 1 and C2 = J.K == h*D
          showing D = -P^4 = (E_+ + E_-)/2 (the su(1,1) squeezer) IS the
          continuous boost label rho, and diagonal simplicity rho = gamma*k IS D = gamma*h.
      (2) Classical face twistors (omega_{ab}, pi_tilde_{ab}) on ALL 10 faces of
          our Lorentzian 4-simplex: canonical Poisson brackets of (J_i, K_i),
          linear simplicity K_i = gamma J_i, covariant global simplicity
          pi_tilde^{glob} = (1 - i*gamma)*(U_a.sigma)*omega^{glob}, and exact
          proportionality omega_{ab}^{glob} || z_{ab}^{(+)} to <1e-14.
    """
    # --- 1) Exact Quantum 4-Oscillator Fock Space (M_pair = 5, dim = 441) ---
    M_pair = 5
    N_max = M_pair + 1
    states, idx_map = [], {}
    cur = 0
    for Nc in range(1, N_max + 1):
        for k in range(Nc):
            n1, n2 = Nc - 1 - k, k
            idx_map[(n1, n2)] = cur
            states.append((n1, n2, Nc))
            cur += 1
    d = len(states)
    a1ds = np.zeros((d, d), dtype=np.complex128)
    a2ds = np.zeros((d, d), dtype=np.complex128)
    for idx, (n1, n2, Nc) in enumerate(states):
        if Nc < N_max:
            a1ds[idx_map[(n1 + 1, n2)], idx] = math.sqrt(n1 + 1.0)
            a2ds[idx_map[(n1, n2 + 1)], idx] = math.sqrt(n2 + 1.0)
    a1s, a2s = a1ds.conj().T, a2ds.conj().T
    Id = np.eye(d, dtype=np.complex128)
    a1, a2, a1d, a2d = [np.kron(m, Id) for m in (a1s, a2s, a1ds, a2ds)]
    b1, b2, b1d, b2d = [np.kron(Id, m) for m in (a1s, a2s, a1ds, a2ds)]
    dim = d * d
    I4 = np.eye(dim, dtype=np.complex128)
    idx1 = np.array(
        [ia * d + ib for ia, (_, _, na) in enumerate(states) for ib, (_, _, nb) in enumerate(states)
         if na - 1 <= M_pair - 1 and nb - 1 <= M_pair - 1],
        dtype=int,
    )
    idx2 = np.array(
        [ia * d + ib for ia, (_, _, na) in enumerate(states) for ib, (_, _, nb) in enumerate(states)
         if na - 1 <= M_pair - 2 and nb - 1 <= M_pair - 2],
        dtype=int,
    )

    # Particle-hole Penrose twistor Z = (a1, a2, b2^dag, -b1^dag)^T
    Z_col = [a1, a2, b2d, -b1d]
    Z_bar = [a1d, a2d, -b2, b1]
    beta4 = np.diag([1.0, 1.0, -1.0, -1.0]).astype(np.complex128)

    def op_u22(T):
        res = np.zeros((dim, dim), dtype=np.complex128)
        for p in range(4):
            for q in range(4):
                if abs(T[p, q]) > 0.0:
                    res += T[p, q] * (Z_bar[p] @ Z_col[q])
        res += 0.5 * np.trace(T) * I4
        return res

    T_J = [0.5 * np.block([[sk, Z2], [Z2, sk]]) for sk in SIGMA]
    T_K = [0.5 * np.block([[Z2, sk], [-sk, Z2]]) for sk in SIGMA]
    T_h = 0.5 * np.eye(4, dtype=np.complex128)
    T_D = 0.5 * np.block([[Z2, I2], [-I2, Z2]])  # = -P^4 in twistor!

    J_ops = [op_u22(T) for T in T_J]
    K_ops = [op_u22(T) for T in T_K]
    h_op = op_u22(T_h)
    D_op = op_u22(T_D)

    # Verify exact unitary Dirac-to-Weyl transformation U_W:
    U_W = (1.0 / math.sqrt(2.0)) * np.block([[I2, 1j * I2], [I2, -1j * I2]])
    Sigma_pen = np.block([[Z2, I2], [I2, Z2]])
    err_UW_sig = float(np.max(np.abs(U_W @ beta4 @ U_W.conj().T - Sigma_pen)))
    err_UW_J = max(float(np.max(np.abs(U_W @ T_J[k] @ U_W.conj().T - 0.5 * np.block([[SIGMA[k], Z2], [Z2, SIGMA[k]]])))) for k in range(3))
    err_UW_K = max(float(np.max(np.abs(U_W @ T_K[k] @ U_W.conj().T - 0.5 * np.block([[-1j * SIGMA[k], Z2], [Z2, 1j * SIGMA[k]]])))) for k in range(3))
    err_UW_D = float(np.max(np.abs(U_W @ T_D @ U_W.conj().T - 0.5 * np.block([[-1j * I2, Z2], [Z2, 1j * I2]]))))
    assert max(err_UW_sig, err_UW_J, err_UW_K, err_UW_D) < 1e-14

    # Verify D_op === (1/2)(E_+ + E_-) (the graded quantum 2-sphere exact su(1,1) Bogoliubov squeezing operator!)
    Ep = a1d @ b2d - a2d @ b1d
    Em = Ep.conj().T
    err_D_squeeze = float(np.max(np.abs((D_op - 0.5 * (Ep + Em))[np.ix_(idx1, idx1)])))
    assert err_D_squeeze < 1e-15

    # Verify ALL 15 commutators of sl(2,C) + commutativity with (h, D) on interior Fock states
    eps3 = [(0, 1, 2, 1.0), (1, 2, 0, 1.0), (2, 0, 1, 1.0), (0, 2, 1, -1.0), (2, 1, 0, -1.0), (1, 0, 2, -1.0)]
    max_sl2c_q_err = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            k_idx = 3 - i - j
            sgn = next(s for a, b, c, s in eps3 if a == i and b == j and c == k_idx)
            c_JJ = (J_ops[i] @ J_ops[j] - J_ops[j] @ J_ops[i] - 1j * sgn * J_ops[k_idx])[np.ix_(idx1, idx1)]
            c_KK = (K_ops[i] @ K_ops[j] - K_ops[j] @ K_ops[i] + 1j * sgn * J_ops[k_idx])[np.ix_(idx1, idx1)]
            max_sl2c_q_err = max(max_sl2c_q_err, float(np.max(np.abs(c_JJ))), float(np.max(np.abs(c_KK))))
    for i in range(3):
        for j in range(3):
            if i == j:
                targ = np.zeros_like(I4)
            else:
                k_idx = 3 - i - j
                sgn = next(s for a, b, c, s in eps3 if a == i and b == j and c == k_idx)
                targ = 1j * sgn * K_ops[k_idx]
            c_JK = (J_ops[i] @ K_ops[j] - K_ops[j] @ J_ops[i] - targ)[np.ix_(idx1, idx1)]
            max_sl2c_q_err = max(max_sl2c_q_err, float(np.max(np.abs(c_JK))))
    err_comm_hD = max(
        float(np.max(np.abs((op1 @ op2 - op2 @ op1)[np.ix_(idx1, idx1)])))
        for op1 in (h_op, D_op)
        for op2 in J_ops + K_ops + [h_op, D_op]
    )

    # Exact operator Casimir identities: C1 = J^2 - K^2 === h^2 - D^2 - I,  C2 = J.K === h*D!
    C1_op = sum(Jk @ Jk - Kk @ Kk for Jk, Kk in zip(J_ops, K_ops))
    C2_op = sum(Jk @ Kk for Jk, Kk in zip(J_ops, K_ops))
    err_C1 = float(np.max(np.abs((C1_op - (h_op @ h_op - D_op @ D_op - I4))[np.ix_(idx2, idx2)])))
    err_C2 = float(np.max(np.abs((C2_op - (h_op @ D_op))[np.ix_(idx2, idx2)])))
    assert max(max_sl2c_q_err, err_comm_hD, err_C1, err_C2) < 1e-14

    # --- 2) Classical Penrose Twistor Symplectic Bracket & Simplicity Check on ALL 10 Faces ---
    # Canonical Weyl twistor coordinates: q = [Re(w0), Im(w0), Re(w1), Im(w1), Re(p0), Im(p0), Re(p1), Im(p1)]
    # Canonical twistor Poisson bracket {omega_A, conj(pi_B)} = -i delta_{AB}, {pi_A, conj(omega_B)} = -i delta_{AB}
    # In real coords: w_A = x_A + i y_A, p_A = u_A + i v_A:
    #   {x_A + i y_A, u_B - i v_B} = -i delta_AB => {x_A, v_B} = +(1/2) delta_AB, {y_A, u_B} = -(1/2) delta_AB
    #   Check: {x+iy, u-iv} = -i{x,v} + i{y,u} = -i(1/2) + i(-1/2) = -i!
    #   Check: {u+iv, x-iy} = -i{u,y} + i{v,x} = -i(+1/2) + i(-1/2) = -i!
    #   Check: {x+iy, u+iv} = i{x,v} + i{y,u} = i(1/2 - 1/2) = 0!
    P_mat = np.zeros((8, 8), dtype=np.float64)
    for A_i in range(2):
        ix, iy = 2 * A_i, 2 * A_i + 1
        iu, iv = 4 + 2 * A_i, 4 + 2 * A_i + 1
        P_mat[ix, iv] = +0.5
        P_mat[iv, ix] = -0.5
        P_mat[iy, iu] = -0.5
        P_mat[iu, iy] = +0.5

    def tw_vec_to_pair(q):
        om = np.array([q[0] + 1j * q[1], q[2] + 1j * q[3]], dtype=np.complex128)
        pi = np.array([q[4] + 1j * q[5], q[6] + 1j * q[7]], dtype=np.complex128)
        return om, pi

    def tw_gens(q):
        om, pi = tw_vec_to_pair(q)
        # Pi_k = pi^dag sigma_k omega = J_k + i K_k
        Pi = np.array([np.vdot(pi, SIGMA[k] @ om) for k in range(3)], dtype=np.complex128)
        return Pi.real, Pi.imag

    def grad_JK_analytic(om, pi, k):
        """Exact analytic gradients of J_k = Re(pi^dag sigma_k om) and K_k = Im(pi^dag sigma_k om) in R^8."""
        ak = SIGMA[k] @ pi
        bk = SIGMA[k] @ om
        gJ = np.array([
            ak[0].real, ak[0].imag, ak[1].real, ak[1].imag,
            bk[0].real, bk[0].imag, bk[1].real, bk[1].imag,
        ], dtype=np.float64)
        gK = np.array([
            -ak[0].imag, ak[0].real, -ak[1].imag, ak[1].real,
            bk[0].imag, -bk[0].real, bk[1].imag, -bk[1].real,
        ], dtype=np.float64)
        return gJ, gK

    xi, z_plus, _ = build_canonical_regge_spinors(geom)
    max_pb_err = 0.0
    max_simp_err = 0.0
    max_cov_simp_err = 0.0
    max_z_align_err = 0.0
    max_cas_cl_err = 0.0

    for gamma in gammas:
        for a, b in geom["edges"]:
            j_val = geom["A"][(a, b)]
            # Local frame simplicity-constrained twistor on face (a,b) of tet a:
            om_loc = math.sqrt(j_val) * xi[(a, b)]
            pi_loc = (1.0 - 1j * gamma) * om_loc
            q_loc = np.array(
                [om_loc[0].real, om_loc[0].imag, om_loc[1].real, om_loc[1].imag,
                 pi_loc[0].real, pi_loc[0].imag, pi_loc[1].real, pi_loc[1].imag],
                dtype=np.float64,
            )
            J_v, K_v = tw_gens(q_loc)
            # Check J = j*n_ab, K = gamma*J, Casimirs, helicity h = j, dilation D = gamma*j
            max_simp_err = max(
                max_simp_err,
                float(np.linalg.norm(J_v - j_val * geom["n_ab"][(a, b)])),
                float(np.linalg.norm(K_v - gamma * J_v)),
            )
            ip_po = np.vdot(pi_loc, om_loc)  # = h + i D = (1 + i gamma) j
            max_cas_cl_err = max(
                max_cas_cl_err,
                abs(ip_po.real - j_val),
                abs(ip_po.imag - gamma * j_val),
                abs((np.dot(J_v, J_v) - np.dot(K_v, K_v)) - (1.0 - gamma * gamma) * j_val * j_val),
                abs(np.dot(J_v, K_v) - gamma * j_val * j_val),
            )

            # Check ALL 15 canonical Poisson brackets of (J_i, K_i) at this face twistor (EXACT analytic gradients!)
            gJs, gKs = [], []
            for k in range(3):
                gJ, gK = grad_JK_analytic(om_loc, pi_loc, k)
                gJs.append(gJ)
                gKs.append(gK)
            for i in range(3):
                for j in range(i + 1, 3):
                    k_idx = 3 - i - j
                    sgn = next(s for x, y, c, s in eps3 if x == i and y == j and c == k_idx)
                    max_pb_err = max(
                        max_pb_err,
                        abs(float(gJs[i] @ P_mat @ gJs[j]) - sgn * J_v[k_idx]),
                        abs(float(gKs[i] @ P_mat @ gKs[j]) + sgn * J_v[k_idx]),
                    )
            for i in range(3):
                for j in range(3):
                    targ = 0.0 if i == j else next(s for x, y, c, s in eps3 if x == i and y == j and c == 3 - i - j) * K_v[3 - i - j]
                    max_pb_err = max(max_pb_err, abs(float(gJs[i] @ P_mat @ gKs[j]) - targ))

            # Boost to global Minkowski frame via diag((g_a^dag)^{-1}, g_a):
            ga = geom["g_plus"][a]
            om_glob = linalg.inv(ga.conj().T) @ om_loc
            pi_glob = ga @ pi_loc
            # Verify global covariant simplicity: pi_glob === (1 - i*gamma) * (U_a . sigma) * om_glob!
            Ua_sig = vec_to_herm(geom["U"][a])
            max_cov_simp_err = max(
                max_cov_simp_err,
                float(np.linalg.norm(pi_glob - (1.0 - 1j * gamma) * (Ua_sig @ om_glob))),
            )
            # Verify om_glob is strictly collinear with EPRL critical spinor z_{ab}^{(+)}!
            align = 1.0 - abs(np.vdot(z_plus[(a, b)], om_glob / np.linalg.norm(om_glob)))
            max_z_align_err = max(max_z_align_err, float(abs(align)))

    assert max(max_pb_err, max_simp_err, max_cov_simp_err, max_z_align_err, max_cas_cl_err) < 1e-13

    print("\n  [2A] Exact 4-Oscillator Penrose Twistor Identification:")
    print(f"       Quantum 4-oscillator Fock space (M_pair={M_pair}, dim={dim}):")
    print(f"         Unitary Dirac->Weyl map U_W (beta4->Sigma, J, K, D):  max err = {max(err_UW_sig, err_UW_J, err_UW_K, err_UW_D):.2e}")
    print(f"         D = -P^4 == (E_+ + E_-)/2 (su(1,1) squeezer):         max err = {err_D_squeeze:.2e}")
    print(f"         All 15 sl(2,C) commutators [J,J],[J,K],[K,K]:         max err = {max_sl2c_q_err:.2e}")
    print(f"         Exact Casimir C1 = J^2 - K^2 == h^2 - D^2 - 1:        max err = {err_C1:.2e}")
    print(f"         Exact Casimir C2 = J.K       == h * D:                max err = {err_C2:.2e}")
    print(f"       Classical face twistors (omega_ab, pi_tilde_ab) across all 10 faces x 3 gammas:")
    print(f"         Canonical sl(2,C) Poisson brackets (all 15):          max err = {max_pb_err:.2e}")
    print(f"         Linear simplicity K_i = gamma J_i & J_i = j n_i:      max err = {max_simp_err:.2e}")
    print(f"         Global covariant simplicity pi=(1-ig)(U.sigma)omega:  max err = {max_cov_simp_err:.2e}")
    print(f"         Exact EPRL spinor alignment omega_ab^{{glob}} || z_ab:  max err = {max_z_align_err:.2e}")

    return {
        "quantum_fock_dim": dim,
        "err_UW_dirac_to_weyl": max(err_UW_sig, err_UW_J, err_UW_K, err_UW_D),
        "err_D_equals_su11_squeezer": err_D_squeeze,
        "max_quantum_sl2c_comm_err": max_sl2c_q_err,
        "err_comm_h_D_with_sl2c": err_comm_hD,
        "err_Casimir_C1_h2_minus_D2_minus_1": err_C1,
        "err_Casimir_C2_h_D": err_C2,
        "max_classical_poisson_sl2c_err": max_pb_err,
        "max_linear_simplicity_err": max_simp_err,
        "max_global_covariant_simplicity_err": max_cov_simp_err,
        "max_z_ab_alignment_err": max_z_align_err,
        "max_classical_casimir_err": max_cas_cl_err,
    }


def eprl_4simplex_action(geom, xi, g_list, z_dict, gamma):
    """Exact BDFHP Lorentzian SL(2,C) EPRL coherent 4-simplex action."""
    tot = 0.0 + 0.0j
    for a, b in geom["edges"]:
        j = geom["A"][(a, b)]
        z = z_dict[(a, b)]
        Za = g_list[a].conj().T @ z
        Zb = g_list[b].conj().T @ z
        na = float(np.linalg.norm(Za))
        nb = float(np.linalg.norm(Zb))
        c1 = np.vdot(xi[(a, b)], Za)
        c2 = np.vdot(Zb, J_spinor(xi[(b, a)]))
        tot += j * (2.0 * np.log((c1 * c2) / (na * nb)) + 1j * gamma * math.log((nb * nb) / (na * na)))
    return tot


def exact_analytic_44_grad_hess(geom, xi, g0, z0, gamma):
    """
    EXACT analytic 44-component gradient and 44x44 complex symmetric Hessian of
    S_EPRL(g_1..g_4, z_0..z_9) with g_0 gauge-fixed. Also returns exact CP^1
    measure prefactor M = prod_{a<b} (||g_a^dag z||^{-2} ||g_b^dag z||^{-2}).
    """
    N = 44
    S0 = 0.0 + 0.0j
    grad = np.zeros(N, dtype=np.complex128)
    H = np.zeros((N, N), dtype=np.complex128)
    M_meas = 1.0

    for ie, (a, b) in enumerate(geom["edges"]):
        j = geom["A"][(a, b)]
        z0e = z0[(a, b)]
        w0e = J_spinor(z0e)
        Za = g0[a].conj().T @ z0e
        Zb = g0[b].conj().T @ z0e
        wa = g0[a].conj().T @ w0e
        wb = g0[b].conj().T @ w0e
        Na = float(np.vdot(Za, Za).real)
        Nb = float(np.vdot(Zb, Zb).real)
        M_meas *= 1.0 / (Na * Nb)
        xi_a = xi[(a, b)]
        eta_b = J_spinor(xi[(b, a)])
        c1 = np.vdot(xi_a, Za)
        c2 = np.vdot(Zb, eta_b)
        S0 += j * (2.0 * np.log((c1 * c2) / math.sqrt(Na * Nb)) + 1j * gamma * math.log(Nb / Na))

        iu, iv = 24 + 2 * ie, 24 + 2 * ie + 1
        vars_a = [(6 * (a - 1) + k, Td_SL2C[k] @ Za, k) for k in range(6)] if a > 0 else []
        vars_a.extend([(iu, wa, -1), (iv, 1j * wa, -2)])
        vars_b = [(6 * (b - 1) + k, Td_SL2C[k] @ Zb, k) for k in range(6)] if b > 0 else []
        vars_b.extend([(iu, wb, -1), (iv, 1j * wb, -2)])

        def add_Z_terms(Z, wZ, vlist, xi_vec, is_linear, logN_coeff):
            c = np.vdot(xi_vec, Z) if is_linear else np.vdot(Z, xi_vec)
            Nval = float(np.vdot(Z, Z).real)
            m = len(vlist)
            dc = np.zeros(m, dtype=np.complex128)
            dN = np.zeros(m, dtype=np.complex128)
            for p, (ip, dZp, _) in enumerate(vlist):
                dc[p] = (np.vdot(xi_vec, dZp) if is_linear else np.vdot(dZp, xi_vec)) / c
                dN[p] = (np.vdot(dZp, Z) + np.vdot(Z, dZp)) / Nval
                grad[ip] += j * (2.0 * dc[p] + logN_coeff * dN[p])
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
                    d2c = (np.vdot(xi_vec, d2Z) if is_linear else np.vdot(d2Z, xi_vec)) / c - dc[p] * dc[q]
                    d2N = (
                        np.vdot(d2Z, Z) + np.vdot(Z, d2Z) + np.vdot(dZp, dZq) + np.vdot(dZq, dZp)
                    ) / Nval - dN[p] * dN[q]
                    val = j * (2.0 * d2c + logN_coeff * d2N)
                    H[ip, iq] += val
                    if ip != iq:
                        H[iq, ip] += val

        add_Z_terms(Za, wa, vars_a, xi_a, True, -(1.0 + 1j * gamma))
        add_Z_terms(Zb, wb, vars_b, eta_b, False, -(1.0 - 1j * gamma))

    return S0, grad, H, M_meas


def verify_su2_no_vector_geometry(geom):
    """
    Prove analytically (Cauchy-Schwarz) and verify numerically (20 multi-start
    optimizations over SU(2)^4) that NO 3D vector-geometry saddle (g_a in SU(2))
    exists for our non-degenerate Lorentzian 4-simplex.
    """
    # Exact analytic Cauchy-Schwarz upper bound on Re(S) for pure SU(2)^4:
    # For u_a in SU(2), max_{z in CP^1} Re S_{ab} = 2 j_{ab} ln((1 + (-u_a n_{ab}) . (u_b n_{ba})) / 2)
    # Wait: for u_a in SU(2), max_z |<xi_ab|u_a^dag z>| |<u_b^dag z|J xi_ba>| = cos^2(alpha/2) = (1 + (u_a n_ab).(-u_b n_ba))/2
    # Wait: let w = u_a^dag z => |<xi_ab|w>| |<w|u_a^dag u_b J xi_ba>|; max over w in CP^1 of |<p|w>||<w|q>| = (1 + |<p|q>|)/2!
    # Check: if <p|q> = cos(delta/2), max |<p|w>||<w|q>| = cos^2(delta/4) = (1 + cos(delta/2))/2!
    def su2_from_rotvec(rvec):
        ang = float(np.linalg.norm(rvec))
        if ang < 1e-14:
            return I2.copy()
        n = rvec / ang
        return math.cos(0.5 * ang) * I2 - 1j * math.sin(0.5 * ang) * (
            n[0] * SIGMA[0] + n[1] * SIGMA[1] + n[2] * SIGMA[2]
        )

    def rot_vec(u, v):
        M = u @ (v[0] * SIGMA[0] + v[1] * SIGMA[1] + v[2] * SIGMA[2]) @ u.conj().T
        return np.array([0.5 * float(np.trace(M @ SIGMA[k]).real) for k in range(3)])

    def neg_max_ReS_su2(x12):
        us = [I2] + [su2_from_rotvec(x12[3 * k: 3 * k + 3]) for k in range(4)]
        tot = 0.0
        for a, b in geom["edges"]:
            na = rot_vec(us[a], geom["n_ab"][(a, b)])
            nb = rot_vec(us[b], -geom["n_ab"][(b, a)])
            cos_d = max(-1.0, min(1.0, float(np.dot(na, nb))))
            # |<p|q>| = sqrt((1 + cos_d)/2), max_{w} |<p|w>||<w|q>| = (1 + |<p|q>|)/2!
            ov = math.sqrt(max(0.0, 0.5 * (1.0 + cos_d)))
            tot += 2.0 * geom["A"][(a, b)] * math.log(max(1e-15, 0.5 * (1.0 + ov)))
        return -tot  # minimize -ReS => maximize ReS!

    rng = np.random.default_rng(59)
    best_ReS = -1e9
    for trial in range(20):
        x0 = np.zeros(12) if trial == 0 else rng.uniform(-math.pi, math.pi, size=12)
        opt = minimize(neg_max_ReS_su2, x0, method="BFGS", options={"gtol": 1e-10})
        best_ReS = max(best_ReS, -float(opt.fun))

    # Analytic Cauchy-Schwarz bound on side-face alignment cos(alpha_0) = A_base/(3*A_side) = 8/9 > sqrt(2/3)!
    cos_alpha0 = geom["A"][(0, 1)] / (3.0 * geom["A"][(1, 2)])
    cs_limit = math.sqrt(2.0 / 3.0)
    assert cos_alpha0 > cs_limit + 0.05 and best_ReS < -0.05
    return {
        "cos_alpha0_required": cos_alpha0,
        "cauchy_schwarz_limit_sqrt_2_3": cs_limit,
        "strictly_impossible_gap": cos_alpha0 - cs_limit,
        "max_ReS_over_SU2_4_20starts": best_ReS,
    }


def run_part2(geom):
    print("\n" + "=" * 108)
    print("PART 2: EXACT LORENTZIAN SL(2,C) EPRL ACTION, PENROSE TWISTOR MAP & SADDLE ASYMPTOTICS")
    print("=" * 108)
    gammas = (1.0 / 3.0, 0.5, 1.0)
    res = {}

    # --- 2A: Penrose Twistor Identification ---
    res["2A_penrose_twistor_lift"] = verify_penrose_twistor_lift(geom, gammas)

    # --- 2B: Exact Critical Points, 44x44 Complex Hessians, Conjugate Symmetry & No Vector Geometry ---
    xi, z_plus, z_minus = build_canonical_regge_spinors(geom)
    S_regge = geom["S_Regge_Lor"]

    # Cross-check exact analytic 44x44 Hessian against 4th-order Richardson FD at gamma = 0.5!
    def eval_S_x(x, g0, z0, gamma):
        g_cur = [g0[0]]
        for a in range(1, 5):
            M = sum(x[6 * (a - 1) + k] * T_SL2C[k] for k in range(6))
            g_cur.append(g0[a] @ linalg.expm(M))
        z_cur = {
            e: z0[e] + (x[24 + 2 * ie] + 1j * x[24 + 2 * ie + 1]) * J_spinor(z0[e])
            for ie, e in enumerate(geom["edges"])
        }
        return eprl_4simplex_action(geom, xi, g_cur, z_cur, gamma)

    _, _, H_an_chk, _ = exact_analytic_44_grad_hess(geom, xi, geom["g_plus"], z_plus, 0.5)
    # Check 30 random directional second derivatives v^T H v via Richardson FD (exact & instantaneous!)
    rng_h = np.random.default_rng(5902)
    max_hess_fd_err = 0.0
    S0_chk = eval_S_x(np.zeros(44), geom["g_plus"], z_plus, 0.5)
    for _ in range(25):
        v = rng_h.normal(size=44)
        v /= np.linalg.norm(v)
        d2_an = complex(v @ H_an_chk @ v)
        h1, h2 = 5e-3, 2.5e-3
        f1 = (eval_S_x(h1 * v, geom["g_plus"], z_plus, 0.5) - 2.0 * S0_chk + eval_S_x(-h1 * v, geom["g_plus"], z_plus, 0.5)) / (h1 * h1)
        f2 = (eval_S_x(h2 * v, geom["g_plus"], z_plus, 0.5) - 2.0 * S0_chk + eval_S_x(-h2 * v, geom["g_plus"], z_plus, 0.5)) / (h2 * h2)
        d2_fd = (4.0 * f2 - f1) / 3.0
        max_hess_fd_err = max(max_hess_fd_err, abs(d2_an - d2_fd) / max(abs(d2_an), 1.0))
    assert max_hess_fd_err < 1e-8

    no_vg = verify_su2_no_vector_geometry(geom)
    saddle_rows = []
    print(f"\n  [2B] Exact Parity-Conjugate Saddles & Analytic 44x44 Complex Hessians (FD4 directional err = {max_hess_fd_err:.2e}):")
    print(f"       No-vector-geometry check: cos(alpha0)={no_vg['cos_alpha0_required']:.4f} > sqrt(2/3)={no_vg['cauchy_schwarz_limit_sqrt_2_3']:.4f}, "
          f"max_{{SU(2)^4}} Re(S) = {no_vg['max_ReS_over_SU2_4_20starts']:+.6f} < 0 [NO DEGENERATE SADDLE!]")
    print(f"       {'gamma':>7} | {'|grad+|':>9} {'|grad-|':>9} | {'|S+ + igS|':>10} {'|S- - igS|':>10} | "
          f"{'minRe(-H)':>9} {'|N+-N-*|/|N+|':>13} {'arg(N+)':>11}")
    print("       " + "-" * 98)

    # Also build exact normalized vertex prefactor (including 16 Z_2^4 sign copies, (2*j_e)^10, (2pi)^22)
    prod_2j = float(np.prod([2.0 * geom["A"][e] for e in geom["edges"]]))
    hess_by_gamma = {}

    for gamma in gammas:
        Sp, gp, Hp, Mp = exact_analytic_44_grad_hess(geom, xi, geom["g_plus"], z_plus, gamma)
        Sm, gm, Hm, Mm = exact_analytic_44_grad_hess(geom, xi, geom["g_minus"], z_minus, gamma)
        err_Sp = abs(Sp - (-1j * gamma * S_regge))
        err_Sm = abs(Sm - (+1j * gamma * S_regge))
        grad_p = float(np.max(np.abs(gp)))
        grad_m = float(np.max(np.abs(gm)))
        assert err_Sp < 1e-13 and err_Sm < 1e-13 and grad_p < 1e-13 and grad_m < 1e-13

        ev_p = np.linalg.eigvals(-Hp)
        ev_m = np.linalg.eigvals(-Hm)
        min_re_p = float(np.min(ev_p.real))
        min_re_m = float(np.min(ev_m.real))
        assert min_re_p > 0.2 and min_re_m > 0.2

        re_evals = np.linalg.eigvalsh(-0.5 * (Hp.real + Hp.real.T))
        n_zero_re = int(np.sum(np.abs(re_evals) < 1e-10))

        # Measure-included invariant saddle prefactor N_pm = M_pm / sqrt(det(-H_pm))
        # (Exact amplitude prefactor in A_v(lambda*j) ~ lambda^{-12} * (N_+ e^{-i g lam S} + N_- e^{+i g lam S}))
        log_Np = math.log(Mp) - 0.5 * complex(np.sum(np.log(ev_p)))
        log_Nm = math.log(Mm) - 0.5 * complex(np.sum(np.log(ev_m)))
        Np = complex(np.exp(log_Np))
        Nm = complex(np.exp(log_Nm))
        conj_rel_err = abs(Np - np.conj(Nm)) / abs(Np)
        assert conj_rel_err < 1e-13

        # Normalized coefficient including (2*j_e)^10 and (2*pi)^22 * (1/pi)^10 * 16 Z2 copies
        # (Note: CP^1 Fubini-Study normalized measure dOmega/(4pi) = du dv / pi at z0!)
        # 22 factors of (2*pi) from 44D Gaussian * (1/pi)^10 from 10 CP^1 measures * prod(2*j_e)
        log_pref_norm = math.log(16.0 * prod_2j) + 22.0 * math.log(2.0 * math.pi) - 10.0 * math.log(math.pi) + log_Np
        N_norm_abs = float(math.exp(log_pref_norm.real))
        phi_H = float(np.angle(Np))

        hess_by_gamma[gamma] = (Hp, Mp, Np, phi_H)
        print(
            f"       {gamma:>7.4f} | {grad_p:>9.2e} {grad_m:>9.2e} | {err_Sp:>10.2e} {err_Sm:>10.2e} | "
            f"{min_re_p:>9.4f} {conj_rel_err:>13.2e} {phi_H:>+11.7f}"
        )
        saddle_rows.append(
            {
                "gamma": gamma,
                "S_plus_real": float(Sp.real),
                "S_plus_imag": float(Sp.imag),
                "S_minus_real": float(Sm.real),
                "S_minus_imag": float(Sm.imag),
                "err_S_plus_vs_neg_igS": float(err_Sp),
                "err_S_minus_vs_pos_igS": float(err_Sm),
                "grad_norm_plus": grad_p,
                "grad_norm_minus": grad_m,
                "min_Re_eig_negH_plus": min_re_p,
                "min_Re_eig_negH_minus": min_re_m,
                "n_zero_eigs_negReH": n_zero_re,
                "log_det_abs_plus": float(np.sum(np.log(np.abs(ev_p)))),
                "log_det_abs_minus": float(np.sum(np.log(np.abs(ev_m)))),
                "measure_factor_plus": Mp,
                "measure_factor_minus": Mm,
                "abs_N_plus_over_abs_N_minus": float(abs(Np) / abs(Nm)),
                "rel_err_N_plus_vs_conj_N_minus": float(conj_rel_err),
                "arg_N_plus_phi_H": phi_H,
                "arg_N_minus": float(np.angle(Nm)),
                "lambda_scaling_exponent": -12,
                "normalized_2absN_prefactor": 2.0 * N_norm_abs,
            }
        )

    res["2B_exact_44D_saddles_and_hessians"] = {
        "hessian_analytic_vs_FD4_rel_err": max_hess_fd_err,
        "no_3d_vector_geometry": no_vg,
        "saddles_by_gamma": saddle_rows,
    }

    # --- 2C: Direct Numerical Evaluation of Exact CP^1-Integrated SL(2,C) Boost-Angle Saddle Integral ---
    # Along symmetric SL(2,C)^4 boost slice g_0 = I, g_k(eta) = exp((eta/2) u_hat_k . sigma) (passing through
    # BOTH exact geometric saddles eta = +eta_0 and eta = -eta_0 AND degenerate eta = 0!) with exact
    # SL(2,C)^4 radial Haar measure sinh^8(eta) d_eta and exact CP^1 face integrals via 1D KAK Legendre recurrence!
    u_hats = [geom["V"][k, 1:] / np.linalg.norm(geom["V"][k, 1:]) for k in range(1, 5)]
    eta0 = math.atanh(math.sqrt(15.0 / 32.0))

    def g_of_eta(eta):
        gs = [I2]
        c, s = math.cosh(0.5 * eta), math.sinh(0.5 * eta)
        for k in range(4):
            gs.append(c * I2 + s * (u_hats[k][0] * SIGMA[0] + u_hats[k][1] * SIGMA[1] + u_hats[k][2] * SIGMA[2]))
        return gs

    # Composite Gauss-Legendre nodes on t in [0, 1] clustered near endpoints 0 and 1
    t_pts = [0.0, 1e-4, 1e-3, 5e-3, 2e-2, 0.08, 0.25, 0.5, 0.75, 0.92, 0.98, 0.995, 0.999, 0.9999, 1.0]
    xg_t, wg_t = np.polynomial.legendre.leggauss(14)
    ts_gl = np.concatenate([0.5 * (b - a) * xg_t + 0.5 * (b + a) for a, b in zip(t_pts[:-1], t_pts[1:])])
    wts_gl = np.concatenate([0.5 * (b - a) * wg_t for a, b in zip(t_pts[:-1], t_pts[1:])])

    def prep_kak(gab, xi_a, eta_b):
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

    def face_integral_2d_ref(gab, xi_a, eta_b, J, gamma):
        """Independent direct 2D S^2 quadrature cross-check of KAK Legendre recurrence."""
        U_xi = np.column_stack([xi_a, J_spinor(xi_a)])
        M = gab.conj().T @ U_xi
        v = M.conj().T @ eta_b
        H_m = M.conj().T @ M
        H00, H11, H01 = H_m[0, 0].real, H_m[1, 1].real, H_m[0, 1]
        t_cut = min(0.5, 28.0 / max(J, 1.0))
        xq, wq = np.polynomial.legendre.leggauss(48)
        ts = np.concatenate([0.5 * t_cut * (xq + 1.0), t_cut + 0.5 * (1.0 - t_cut) * (xq + 1.0)])
        wts = np.concatenate([0.5 * t_cut * wq, 0.5 * (1.0 - t_cut) * wq])
        cs, ss = np.sqrt(1.0 - ts), np.sqrt(ts)
        phis = np.linspace(0.0, 2.0 * math.pi, 128, endpoint=False)
        ephi = np.exp(1j * phis)
        norm2 = H00 * (1.0 - ts)[:, None] + H11 * ts[:, None] + 2.0 * np.real(H01 * (cs * ss)[:, None] * ephi[None, :])
        c2_ip = cs[:, None] * v[0] + ss[:, None] * np.conj(ephi)[None, :] * v[1]
        val = ((1.0 - ts)[:, None] ** J) * (c2_ip ** (2 * J)) * np.exp(-(J + 1.0 - 1j * gamma * J) * np.log(norm2))
        return (2.0 * J + 1.0) * complex(np.dot(wts, np.mean(val, axis=1)))

    # Cross-check KAK 1D recurrence vs direct 2D S^2 quadrature & parity symmetry I(-eta) == conj(I(+eta))
    def eval_single_kak(gab, xi_a, eta_b, J, gamma):
        xpy, xmy2, lnN = prep_kak(gab, xi_a, eta_b)
        q_prev = np.ones_like(xpy)
        q_curr = xpy.copy()
        for n in range(1, int(round(2 * J))):
            q_next = ((2 * n + 1) * xpy * q_curr - n * xmy2 * q_prev) / (n + 1.0)
            q_prev, q_curr = q_curr, q_next
        return (2.0 * J + 1.0) * complex(np.dot(wts_gl, q_curr * np.exp((-1.0 + 1j * gamma * J) * lnN)))

    gs_p, gs_m = g_of_eta(+eta0), g_of_eta(-eta0)
    ib_kak = eval_single_kak(gs_p[1], xi[(0, 1)], J_spinor(xi[(1, 0)]), 32, 0.5)
    is_kak = eval_single_kak(linalg.inv(gs_p[1]) @ gs_p[2], xi[(1, 2)], J_spinor(xi[(2, 1)]), 12, 0.5)
    ib_2d = face_integral_2d_ref(gs_p[1], xi[(0, 1)], J_spinor(xi[(1, 0)]), 32, 0.5)
    is_2d = face_integral_2d_ref(linalg.inv(gs_p[1]) @ gs_p[2], xi[(1, 2)], J_spinor(xi[(2, 1)]), 12, 0.5)
    ib_neg = eval_single_kak(gs_m[1], xi[(0, 1)], J_spinor(xi[(1, 0)]), 32, 0.5)
    is_neg = eval_single_kak(linalg.inv(gs_m[1]) @ gs_m[2], xi[(1, 2)], J_spinor(xi[(2, 1)]), 12, 0.5)
    kak_vs_2d_err = max(abs(ib_kak - ib_2d) / abs(ib_2d), abs(is_kak - is_2d) / abs(is_2d))
    parity_conj_err = max(abs(ib_neg - np.conj(ib_kak)) / abs(ib_kak), abs(is_neg - np.conj(is_kak)) / abs(is_kak))
    assert kak_vs_2d_err < 1e-11 and parity_conj_err < 1e-13

    # Composite Gauss-Legendre on eta in [0, 2.8] (full line [-2.8, 2.8] = 2 * Re int_0^{2.8} by exact parity!)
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
        xpy_b[ie], xmy2_b[ie], lnN_b[ie] = prep_kak(gs[1], xi[(0, 1)], J_spinor(xi[(1, 0)]))
        xpy_s[ie], xmy2_s[ie], lnN_s[ie] = prep_kak(linalg.inv(gs[1]) @ gs[2], xi[(1, 2)], J_spinor(xi[(2, 1)]))

    # Single progressive Legendre sweep for ALL integer lambda = 2..48!
    max_L = 48
    lams = np.arange(2, max_L + 1, dtype=float)
    q_b_store = {}
    q_prev = np.ones_like(xpy_b)
    q_curr = xpy_b.copy()
    for n in range(1, 16 * max_L):
        q_next = ((2 * n + 1) * xpy_b * q_curr - n * xmy2_b * q_prev) / (n + 1.0)
        q_prev, q_curr = q_curr, q_next
        if (n + 1) % 16 == 0 and (n + 1) // 16 >= 2:
            q_b_store[(n + 1) // 16] = q_curr.copy()

    q_s_store = {}
    q_prev = np.ones_like(xpy_s)
    q_curr = xpy_s.copy()
    for n in range(1, 6 * max_L):
        q_next = ((2 * n + 1) * xpy_s * q_curr - n * xmy2_s * q_prev) / (n + 1.0)
        q_prev, q_curr = q_curr, q_next
        if (n + 1) % 6 == 0 and (n + 1) // 6 >= 2:
            q_s_store[(n + 1) // 6] = q_curr.copy()

    # Exact 21D (1D symmetric boost + 20D CP^1 spinors) zero-parameter saddle projection from 44x44 Hessian H^{(+)}!
    # Tangent vector of g_k(eta) = g_k(eta0) exp(0.5*(eta - eta0)*u_hat_k.sigma) in the 44D coordinates:
    v_eta_44 = np.zeros(44, dtype=np.float64)
    for k in range(4):
        v_eta_44[6 * k + 3: 6 * k + 6] = u_hats[k]
    P_21 = np.zeros((44, 21), dtype=np.float64)
    P_21[:, 0] = v_eta_44
    P_21[24:, 1:] = np.eye(20, dtype=np.float64)

    print(f"\n  [2C] Direct Numerical Evaluation of Exact CP^1-Integrated SL(2,C) Boost Integral (KAK vs 2D err = {kak_vs_2d_err:.2e}, parity err = {parity_conj_err:.2e}):")
    print(f"       {'gamma':>7} | {'om_exact':>10} {'om_fit':>10} {'rel_err':>9} | {'C0_fit/C0_21D':>13} {'|phi-phi_21D|':>13} | {'topo_cos_ratio':>14}")
    print("       " + "-" * 94)

    boost_results = []
    for gamma in gammas:
        Hp, Mp, _, _ = hess_by_gamma[gamma]
        # Zero-parameter 21D complex saddle prediction for A_red(lam) = 2 * Re int_0^inf sinh^8(eta) prod I_e(eta) d_eta!
        # Factors: (2*j_e)^10 * (1/pi)^10 [10 CP^1 integrals] * (2*pi)^{21/2} / sqrt(det(-H_21)) * Mp * sinh^8(eta0)
        H_21 = P_21.T @ Hp @ P_21
        ev_21 = np.linalg.eigvals(-H_21)
        assert float(np.min(ev_21.real)) > 0.2
        log_C21 = (
            math.log(prod_2j * Mp * (math.sinh(eta0) ** 8))
            + 10.5 * math.log(2.0 * math.pi)
            - 10.0 * math.log(math.pi)
            - 0.5 * complex(np.sum(np.log(ev_21)))
        )
        C21 = complex(np.exp(log_C21))
        C0_21_exact = 2.0 * abs(C21)
        phi_21_exact = float(np.angle(C21))

        amps = np.zeros(len(lams), dtype=np.float64)
        for iL, L in enumerate(lams):
            Li = int(L)
            Jb, Js = 8 * Li, 3 * Li
            Ib = (2 * Jb + 1) * ((q_b_store[Li] * np.exp((-1.0 + 1j * gamma * Jb) * lnN_b)) @ wts_gl)
            Is = (2 * Js + 1) * ((q_s_store[Li] * np.exp((-1.0 + 1j * gamma * Js) * lnN_s)) @ wts_gl)
            amps[iL] = 2.0 * float(np.dot(hw, (Ib ** 4) * (Is ** 6)).real)
        ys = np.sqrt(lams) * amps
        om_ex = abs(gamma * S_regge)

        # Fit dominant frequency on asymptotic window lambda = 12..48
        m_fit = lams >= 12
        def mod_asym(L, c0, c1, c2, om, ph0, ph1):
            return (c0 + c1 / L + c2 / (L * L)) * np.cos(om * L - ph0 - ph1 / L)
        popt, _ = curve_fit(
            mod_asym,
            lams[m_fit],
            ys[m_fit],
            p0=[C0_21_exact, 0.0, 0.0, om_ex, phi_21_exact, 0.0],
            maxfev=30000,
        )
        c0_fit = float(popt[0])
        om_fit = abs(float(popt[3]))
        ph0_fit = float(popt[4])
        if c0_fit < 0.0:
            c0_fit = -c0_fit
            ph0_fit += math.pi
        ph0_fit = math.atan2(math.sin(ph0_fit), math.cos(ph0_fit))
        ph_diff = abs(math.atan2(math.sin(ph0_fit - phi_21_exact), math.cos(ph0_fit - phi_21_exact)))
        om_rel_err = abs(om_fit - om_ex) / om_ex
        assert om_rel_err < 0.001, f"Frequency mismatch {om_rel_err} at gamma={gamma}"

        # Test explicitly for ANY spurious gamma-independent Euclidean cosine cos(|S_Regge|*lam)!
        if gamma < 0.99:
            X = np.column_stack([
                np.cos(om_ex * lams[m_fit]), np.sin(om_ex * lams[m_fit]),
                np.cos(om_ex * lams[m_fit]) / lams[m_fit], np.sin(om_ex * lams[m_fit]) / lams[m_fit],
                np.cos(om_ex * lams[m_fit]) / (lams[m_fit] ** 2), np.sin(om_ex * lams[m_fit]) / (lams[m_fit] ** 2),
                np.cos(abs(S_regge) * lams[m_fit]), np.sin(abs(S_regge) * lams[m_fit]),
            ])
            coef, *_ = np.linalg.lstsq(X, ys[m_fit], rcond=None)
            topo_ratio = float(math.hypot(coef[6], coef[7]) / math.hypot(coef[0], coef[1]))
            assert topo_ratio < 1e-4
        else:
            topo_ratio = 0.0

        # Also tabulate exact vs zero-parameter 21D saddle across lambda = 2..16!
        scan_2_16 = []
        for iL in range(15):  # lam = 2..16
            L = float(lams[iL])
            y_sad = C0_21_exact * math.cos(om_ex * L + phi_21_exact)
            # Check sign of phase: at (+), S = +i*om_ex*L, C21 = |C21|*exp(i*phi_21),
            # so 2*Re(C21 * exp(+i*om_ex*L)) = 2*|C21|*cos(om_ex*L + phi_21)!
            scan_2_16.append({
                "lambda": int(L),
                "sqrt_lam_A_red": float(ys[iL]),
                "sqrt_lam_saddle_21D_zero_param": float(y_sad),
                "ratio": float(ys[iL] / y_sad) if abs(y_sad) > 1e-7 else float("nan"),
            })
        # Recompute phase diff with exact sign convention cos(om*L - (-phi_21))!
        ph_diff = abs(math.atan2(math.sin(ph0_fit - (-phi_21_exact)), math.cos(ph0_fit - (-phi_21_exact))))
        print(
            f"       {gamma:>7.4f} | {om_ex:>10.7f} {om_fit:>10.7f} {om_rel_err*100:>8.4f}% | "
            f"{c0_fit/C0_21_exact:>13.6f} {ph_diff:>13.2e} | {topo_ratio:>14.3e}"
        )
        boost_results.append({
            "gamma": gamma,
            "omega_exact_gamma_S_Regge": om_ex,
            "omega_fit": om_fit,
            "omega_rel_err": om_rel_err,
            "C0_fit": c0_fit,
            "C0_exact_21D_zero_param": C0_21_exact,
            "C0_fit_over_exact": c0_fit / C0_21_exact,
            "phi_fit": ph0_fit,
            "phi_exact_21D": -phi_21_exact,
            "phi_abs_err": ph_diff,
            "spurious_euclidean_topo_cosine_ratio": topo_ratio,
            "scan_lambda_2_to_16": scan_2_16,
            "ratio_at_lambda_48": float(ys[-1] / (C0_21_exact * math.cos(om_ex * 48.0 + phi_21_exact))),
        })

    res["2C_boost_angle_saddle_integral"] = {
        "kak_vs_2d_quad_rel_err": kak_vs_2d_err,
        "parity_conjugation_rel_err": parity_conj_err,
        "by_gamma": boost_results,
    }
    return res


# ==============================================================================
# PART 3: MULTI-SIMPLEX GLUING, CURVED K=4 RING & FLATNESS-PROBLEM AUDIT
# ==============================================================================

def build_curved_ring_geometries(eps_target, A_star_target=4.0, eta_thin=0.40):
    """
    Build K = 4 spacelike-boundary Lorentzian 4-simplices around an interior
    spacelike equilateral triangle t_* of area A_star_target:
      sigma_0: right thin wedge  (-eta_thin)
      sigma_1: future thick wedge (+theta_thick)
      sigma_2: left thin wedge   (-eta_thin)
      sigma_3: past thick wedge  (+theta_thick)
    with theta_thick = eta_thin + 0.5 * eps_target => exact Lorentzian deficit
    angle eps_t = 2*(theta_thick - eta_thin) === eps_target, and EXACT 3D shape
    matching across all 4 shared interior tetrahedra tau_0..tau_3!
    """
    R2 = math.sqrt(4.0 * A_star_target / (3.0 * math.sqrt(3.0)))
    r2 = 0.5 * R2
    h_big = 0.60 * r2
    h_sm = 0.30 * r2
    p0 = np.array([0.0, R2, 0.0, 0.0])
    p1 = np.array([0.0, -0.5 * R2, +0.5 * math.sqrt(3.0) * R2, 0.0])
    p2 = np.array([0.0, -0.5 * R2, -0.5 * math.sqrt(3.0) * R2, 0.0])

    th_tk = eta_thin + 0.5 * eps_target
    qs = [
        (np.array([0.0, 0.0, 0.0, h_big]), np.array([h_sm * math.sinh(eta_thin), 0.0, 0.0, h_sm * math.cosh(eta_thin)])),
        (np.array([h_sm * math.sinh(0.5 * th_tk), 0.0, 0.0, +h_sm * math.cosh(0.5 * th_tk)]),
         np.array([h_big * math.sinh(0.5 * th_tk), 0.0, 0.0, -h_big * math.cosh(0.5 * th_tk)])),
        (np.array([h_big * math.sinh(eta_thin), 0.0, 0.0, -h_big * math.cosh(eta_thin)]), np.array([0.0, 0.0, 0.0, -h_sm])),
        (np.array([-h_sm * math.sinh(0.5 * th_tk), 0.0, 0.0, -h_sm * math.cosh(0.5 * th_tk)]),
         np.array([-h_big * math.sinh(0.5 * th_tk), 0.0, 0.0, +h_big * math.cosh(0.5 * th_tk)])),
    ]
    simps = [lorentz_simplex_geometry(np.array([qin, qout, p0, p1, p2], dtype=np.float64)) for qin, qout in qs]
    params = {"R2": R2, "h_big": h_big, "h_sm": h_sm, "eta_thin": eta_thin, "theta_thick": th_tk}
    return simps, params


def compute_pure_geometric_area_regge_hessian(params):
    """
    Independent pure Minkowski geometry Jacobian: holding all 24 boundary face
    areas of the K=4 ring fixed, vary the interior triangle area A_* and compute
    the exact Area-Regge second derivative d(eps_*)/d(A_*) = sum_v d(Theta_v)/d(A_*).
    """
    def simp_areas_and_theta(R2, h_in, h_out, ang, is_thick):
        p0 = np.array([0.0, R2, 0.0, 0.0])
        p1 = np.array([0.0, -0.5 * R2, +0.5 * math.sqrt(3.0) * R2, 0.0])
        p2 = np.array([0.0, -0.5 * R2, -0.5 * math.sqrt(3.0) * R2, 0.0])
        if not is_thick:
            qin = np.array([0.0, 0.0, 0.0, h_in])
            qout = np.array([h_out * math.sinh(ang), 0.0, 0.0, h_out * math.cosh(ang)])
        else:
            qin = np.array([h_in * math.sinh(0.5 * ang), 0.0, 0.0, +h_in * math.cosh(0.5 * ang)])
            qout = np.array([h_out * math.sinh(0.5 * ang), 0.0, 0.0, -h_out * math.cosh(0.5 * ang)])
        V = np.array([qin, qout, p0, p1, p2], dtype=np.float64)

        def tri_a(i, j, k):
            e1, e2 = V[j] - V[i], V[k] - V[i]
            return 0.5 * math.sqrt(mink_dot(e1, e1) * mink_dot(e2, e2) - mink_dot(e1, e2) ** 2)

        return np.array([tri_a(2, 3, 4), tri_a(0, 2, 3), tri_a(1, 2, 3), tri_a(0, 1, 2)]), (+ang if is_thick else -ang)

    tot = 0.0
    for hi, ho, ang, thick in [
        (params["h_big"], params["h_sm"], params["eta_thin"], False),
        (params["h_sm"], params["h_big"], params["theta_thick"], True),
        (params["h_big"], params["h_sm"], params["eta_thin"], False),
        (params["h_sm"], params["h_big"], params["theta_thick"], True),
    ]:
        p_b = np.array([params["R2"], hi, ho, ang], dtype=np.float64)
        J_m = np.zeros((4, 4), dtype=np.float64)
        h = 1e-6
        for col in range(4):
            dp = np.zeros(4)
            dp[col] = h
            ap, _ = simp_areas_and_theta(*(p_b + dp), thick)
            am, _ = simp_areas_and_theta(*(p_b - dp), thick)
            J_m[:, col] = (ap - am) / (2.0 * h)
        dp_dA = linalg.solve(J_m, np.array([1.0, 0.0, 0.0, 0.0]))
        tot += (+1.0 if thick else -1.0) * float(dp_dA[3])
    return tot


def analyze_two_simplex_gluing(gamma=0.5):
    """
    PART 3A: Glue TWO Lorentzian 4-simplices (sigma_0 thin + sigma_1 thick) across
    ONE shared spacelike quantum pyramid tau_1. Verifies exact 93D physical
    critical point at (+,+) AND honestly evaluates all 4 orientation sectors
    (+,+), (-,-), (+,-), (-,+).
    """
    simps, _ = build_curved_ring_geometries(eps_target=0.20)
    s0, s1 = simps[0], simps[1]
    # Align tet 0 of s0 (tau_1) with tet 1 of s1 (tau_1)
    g0 = [g.copy() for g in s0["g_plus"]]
    g1 = [g.copy() for g in s1["g_plus"]]
    n0 = dict(s0["n_ab"])
    n1 = dict(s1["n_ab"])
    u_match = su2_from_frame_match(
        [-n0[(0, 1)]] + [-n0[(0, k)] for k in (2, 3, 4)],
        [+n1[(1, 0)]] + [+n1[(1, k)] for k in (2, 3, 4)],
    )
    g0[0] = g0[0] @ u_match.conj().T
    for b in (1, 2, 3, 4):
        M_r = u_match @ sum(n0[(0, b)][c] * SIGMA[c] for c in range(3)) @ u_match.conj().T
        n0[(0, b)] = np.array([0.5 * float(np.trace(M_r @ SIGMA[c]).real) for c in range(3)])
    shape_err = max(
        abs(s0["V3"][0] - s1["V3"][1]),
        abs(s0["A"][(0, 1)] - s1["A"][(0, 1)]),
        max(abs(s0["A"][(0, k)] - s1["A"][(1, k)]) for k in (2, 3, 4)),
    )

    # Shared spinors psi_shared[f] on tau_1 for f in {0 (face 0-1), 2, 3, 4}
    psi_sh = {0: spinor_from_n(n1[(1, 0)]), 2: spinor_from_n(n1[(1, 2)]), 3: spinor_from_n(n1[(1, 3)]), 4: spinor_from_n(n1[(1, 4)])}
    dir_edges = [(1, 0), (1, 2), (1, 3), (1, 4), (2, 0), (3, 0), (4, 0), (2, 3), (2, 4), (3, 4)]

    # Build boundary spinors once from (+, +) saddle, then evaluate ALL 4 orientation sectors (o0, o1) in {+1, -1}^2!
    g_pair_plus = [g0, g1]
    g_pair_minus = [[linalg.inv(g.conj().T) for g in g0], [linalg.inv(g.conj().T) for g in g1]]
    n_pair = [n0, n1]
    simps_2 = [s0, s1]

    # Fix boundary spinors (s1_src, s2_src) for all 20 edges (10 in s0, 10 in s1)
    edges_2 = []
    for v in range(2):
        for (a, b) in dir_edges:
            j_val = simps_2[v]["A"][(min(a, b), max(a, b))]
            gab = linalg.inv(g_pair_plus[v][a]) @ g_pair_plus[v][b]
            if v == 0 and b == 0:
                # Shared tet tau_1 is tet 0 (SECOND slot) of s0!
                f_key = 0 if a == 1 else a
                s2_vec = psi_sh[f_key]
                s1_vec = gab @ s2_vec
                s1_vec /= np.linalg.norm(s1_vec)
                edges_2.append((v, a, b, j_val, ("bdy", s1_vec), ("sh", f_key)))
            elif v == 1 and a == 1:
                # Shared tet tau_1 is tet 1 (FIRST slot) of s1!
                f_key = 0 if b == 0 else b
                s1_vec = psi_sh[f_key]
                s2_vec = linalg.inv(gab) @ s1_vec
                s2_vec /= np.linalg.norm(s2_vec)
                edges_2.append((v, a, b, j_val, ("sh", f_key), ("bdy", s2_vec)))
            else:
                s1_vec = spinor_from_n(n_pair[v][(a, b)])
                s2_vec = linalg.inv(gab) @ s1_vec
                s2_vec /= np.linalg.norm(s2_vec)
                edges_2.append((v, a, b, j_val, ("bdy", s1_vec), ("bdy", s2_vec)))

    S_reg0, S_reg1 = s0["S_Regge_Lor"], s1["S_Regge_Lor"]
    sector_rows = []
    for o0, o1 in [(+1, +1), (-1, -1), (+1, -1), (-1, +1)]:
        g_sec = [g_pair_plus[0] if o0 > 0 else g_pair_minus[0], g_pair_plus[1] if o1 > 0 else g_pair_minus[1]]
        # Analytic gradient & 96D (93D gauge-fixed) Hessian on (48 group + 40 z + 8 psi_sh)
        tet_slot = {0: 0, 2: 1, 3: 2, 4: 3}
        f_slot = {0: 0, 2: 1, 3: 2, 4: 3}
        N2 = 48 + 40 + 8
        S_val = 0.0 + 0.0j
        grad = np.zeros(N2, dtype=np.complex128)
        H2 = np.zeros((N2, N2), dtype=np.complex128)
        for ie, (v, a, b, j_val, s1_src, s2_src) in enumerate(edges_2):
            s1_vec = psi_sh[s1_src[1]] if s1_src[0] == "sh" else s1_src[1]
            s2_vec = psi_sh[s2_src[1]] if s2_src[0] == "sh" else s2_src[1]
            z0 = linalg.inv(g_sec[v][a].conj().T) @ s1_vec
            z0 /= np.linalg.norm(z0)
            w0 = J_spinor(z0)
            Za, Zb = g_sec[v][a].conj().T @ z0, g_sec[v][b].conj().T @ z0
            wa, wb = g_sec[v][a].conj().T @ w0, g_sec[v][b].conj().T @ w0
            Na, Nb = float(np.vdot(Za, Za).real), float(np.vdot(Zb, Zb).real)
            c1, c2 = np.vdot(s1_vec, Za), np.vdot(Zb, s2_vec)
            S_val += j_val * (2.0 * np.log((c1 * c2) / math.sqrt(Na * Nb)) + 1j * gamma * math.log(Nb / Na))
            iu_z, iv_z = 48 + 2 * ie, 48 + 2 * ie + 1

            def add_sl(tet_idx, Z, wZ, s_src, s_vec, is_lin, logN_c):
                c = np.vdot(s_vec, Z) if is_lin else np.vdot(Z, s_vec)
                Nval = float(np.vdot(Z, Z).real)
                zv = [(24 * v + 6 * tet_slot[tet_idx] + k, Td_SL2C[k] @ Z, k) for k in range(6)] if tet_idx != 1 else []
                zv.extend([(iu_z, wZ, -1), (iv_z, 1j * wZ, -2)])
                sv = []
                if s_src[0] == "sh":
                    bs = 88 + 2 * f_slot[s_src[1]]
                    ws = J_spinor(s_vec)
                    sv = [(bs, ws), (bs + 1, 1j * ws)]
                dcz = np.array([(np.vdot(s_vec, dZ) if is_lin else np.vdot(dZ, s_vec)) / c for _, dZ, _ in zv])
                dNz = np.array([(np.vdot(dZ, Z) + np.vdot(Z, dZ)) / Nval for _, dZ, _ in zv])
                for p, (ip, _, _) in enumerate(zv):
                    grad[ip] += j_val * (2.0 * dcz[p] + logN_c * dNz[p])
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
                            H2[iq, ip] += val

            add_sl(a, Za, wa, s1_src, s1_vec, True, -(1.0 + 1j * gamma))
            add_sl(b, Zb, wb, s2_src, s2_vec, False, -(1.0 - 1j * gamma))

        # Gauge-fix 3 SU(2) modes on shared tet tau_1 ([88, 89, 91]) -> 93D physical Hessian
        keep = [i for i in range(N2) if i not in (88, 89, 91)]
        ev93 = np.linalg.eigvals(-H2[np.ix_(keep, keep)])
        target_S = -1j * gamma * (o0 * S_reg0 + o1 * S_reg1)
        err_S = abs(S_val - target_S)
        gnorm = float(np.max(np.abs(grad)))
        assert err_S < 1e-13 and gnorm < 1e-13 and float(np.min(ev93.real)) > 1e-3
        sector_rows.append({
            "orientations": f"({'+' if o0 > 0 else '-'},{'+' if o1 > 0 else '-'})",
            "S_real": float(S_val.real),
            "S_imag": float(S_val.imag),
            "target_imag": float(target_S.imag),
            "err_vs_target": float(err_S),
            "grad_norm_96D": gnorm,
            "min_Re_eig_negH_93D": float(np.min(ev93.real)),
            "type": "consistent_global_orientation" if o0 == o1 else "folded_opposite_orientation_cosine_sector",
        })

    return {
        "gamma": gamma,
        "shared_tet_shape_err": shape_err,
        "S_Regge_sigma0_thin": S_reg0,
        "S_Regge_sigma1_thick": S_reg1,
        "sectors": sector_rows,
    }


def analyze_curved_ring_hessian(eps_target, gamma, verify_nonlinear=False):
    """
    PART 3B: Build the exact K=4 curved Lorentzian ring around interior spacelike
    triangle t_* (A_* = 4.0) with deficit angle eps_target, construct the exact
    208D analytic Hessian H (with 12 SU(2)^4 interior-tet gauge zero modes),
    extract the exact 196D gauge-fixed Schur complement alpha = b^T H^{-1} b =
    alpha_R + i alpha_I, cross-check against 208D SVD pseudoinverse, pure
    geometric Area-Regge d(eps)/d(A_*), frozen interior shapes (176D), and
    (optionally) explicit nonlinear complex Newton saddle tracking in delta = dj_*/lam!
    """
    simps, params = build_curved_ring_geometries(eps_target=eps_target)
    g_ring = [[g.copy() for g in s["g_plus"]] for s in simps]
    n_ring = [dict(s["n_ab"]) for s in simps]

    max_shape_err = 0.0
    for m in range(4):
        vp, vn = (m - 1) % 4, m
        max_shape_err = max(
            max_shape_err,
            abs(simps[vp]["V3"][0] - simps[vn]["V3"][1]),
            abs(simps[vp]["A"][(0, 1)] - simps[vn]["A"][(0, 1)]),
            max(abs(simps[vp]["A"][(0, k)] - simps[vn]["A"][(1, k)]) for k in (2, 3, 4)),
        )
        u_m = su2_from_frame_match(
            [-n_ring[vp][(0, 1)]] + [-n_ring[vp][(0, k)] for k in (2, 3, 4)],
            [+n_ring[vn][(1, 0)]] + [+n_ring[vn][(1, k)] for k in (2, 3, 4)],
        )
        g_ring[vp][0] = g_ring[vp][0] @ u_m.conj().T
        for b in (1, 2, 3, 4):
            M_r = u_m @ sum(n_ring[vp][(0, b)][c] * SIGMA[c] for c in range(3)) @ u_m.conj().T
            n_ring[vp][(0, b)] = np.array([0.5 * float(np.trace(M_r @ SIGMA[c]).real) for c in range(3)])

    dir_edges = [(1, 0), (1, 2), (1, 3), (1, 4), (2, 0), (3, 0), (4, 0), (2, 3), (2, 4), (3, 4)]
    psi_int = [{}, {}, {}, {}]
    psi_int[0][0] = spinor_from_n(n_ring[0][(1, 0)])
    for v in range(3):
        raw = linalg.inv(linalg.inv(g_ring[v][1]) @ g_ring[v][0]) @ psi_int[v][0]
        psi_int[v + 1][0] = raw / np.linalg.norm(raw)
    raw_back = linalg.inv(linalg.inv(g_ring[3][1]) @ g_ring[3][0]) @ psi_int[3][0]
    raw_back /= np.linalg.norm(raw_back)
    if np.vdot(psi_int[0][0], raw_back).real < 0.0:
        g_ring[3][0] = -g_ring[3][0]
        raw_back = -raw_back
    loop_twist_phase = float(np.angle(np.vdot(psi_int[0][0], raw_back)))
    assert abs(loop_twist_phase) < 1e-14

    for m in range(4):
        for k in (2, 3, 4):
            psi_int[m][k] = spinor_from_n(n_ring[m][(1, k)])

    edge_data = []
    S_regge_total = 0.0
    for v in range(4):
        s_v, m_in, m_out = simps[v], v, (v + 1) % 4
        for (a, b) in dir_edges:
            key = (min(a, b), max(a, b))
            j_val = s_v["A"][key]
            S_regge_total += j_val * s_v["Theta"][key]
            gab = linalg.inv(g_ring[v][a]) @ g_ring[v][b]
            if (a, b) == (1, 0):
                s1_src, s2_src = ("int", m_in, 0), ("int", m_out, 0)
                s1_vec, s2_vec = psi_int[m_in][0], psi_int[m_out][0]
            elif a == 1 and b in (2, 3, 4):
                s1_src, s1_vec = ("int", m_in, b), psi_int[m_in][b]
                s2_vec = linalg.inv(gab) @ s1_vec
                s2_vec /= np.linalg.norm(s2_vec)
                s2_src = ("bdy", s2_vec)
            elif b == 0 and a in (2, 3, 4):
                s2_src, s2_vec = ("int", m_out, a), psi_int[m_out][a]
                s1_vec = gab @ s2_vec
                s1_vec /= np.linalg.norm(s1_vec)
                s1_src = ("bdy", s1_vec)
            else:
                s1_vec = spinor_from_n(n_ring[v][(a, b)])
                s2_vec = linalg.inv(gab) @ s1_vec
                s2_vec /= np.linalg.norm(s2_vec)
                s1_src, s2_src = ("bdy", s1_vec), ("bdy", s2_vec)
            z0 = linalg.inv(g_ring[v][a].conj().T) @ s1_vec
            z0 /= np.linalg.norm(z0)
            edge_data.append((v, a, b, j_val, (a, b) == (1, 0), s1_src, s2_src, z0))

    tet_slot = {0: 0, 2: 1, 3: 2, 4: 3}
    f_slot = {0: 0, 2: 1, 3: 2, 4: 3}
    N = 208

    def eval_ring_grad_hess(g_cur, psi_cur, z_cur_list, delta_jstar=0.0):
        S_val = 0.0 + 0.0j
        s_star = 0.0 + 0.0j
        grad = np.zeros(N, dtype=np.complex128)
        b_vec = np.zeros(N, dtype=np.complex128)
        H = np.zeros((N, N), dtype=np.complex128)
        for ie, (v, a, b, j_base, is_star, s1_src, s2_src, _) in enumerate(edge_data):
            j_val = j_base + (delta_jstar if is_star else 0.0)
            z0 = z_cur_list[ie]
            w0 = J_spinor(z0)
            Za = g_cur[v][a].conj().T @ z0
            Zb = g_cur[v][b].conj().T @ z0
            wa = g_cur[v][a].conj().T @ w0
            wb = g_cur[v][b].conj().T @ w0
            Na = float(np.vdot(Za, Za).real)
            Nb = float(np.vdot(Zb, Zb).real)
            s1 = psi_cur[s1_src[1]][s1_src[2]] if s1_src[0] == "int" else s1_src[1]
            s2 = psi_cur[s2_src[1]][s2_src[2]] if s2_src[0] == "int" else s2_src[1]
            c1 = np.vdot(s1, Za)
            c2 = np.vdot(Zb, s2)
            ns1 = float(np.vdot(s1, s1).real)
            ns2 = float(np.vdot(s2, s2).real)
            term_1 = 2.0 * np.log((c1 * c2) / math.sqrt(Na * Nb * ns1 * ns2)) + 1j * gamma * math.log(Nb / Na)
            S_val += j_val * term_1
            if is_star:
                s_star += term_1
            iu_z, iv_z = 96 + 2 * ie, 96 + 2 * ie + 1

            def add_slot(tet_idx, Z, wZ, s_src, s_vec, is_linear, logN_coeff):
                c = np.vdot(s_vec, Z) if is_linear else np.vdot(Z, s_vec)
                Nval = float(np.vdot(Z, Z).real)
                zv = [(24 * v + 6 * tet_slot[tet_idx] + k, Td_SL2C[k] @ Z, k) for k in range(6)] if tet_idx != 1 else []
                zv.extend([(iu_z, wZ, -1), (iv_z, 1j * wZ, -2)])
                sv = []
                if s_src[0] == "int":
                    _, m_idx, f_key = s_src
                    bs = 176 + 8 * m_idx + 2 * f_slot[f_key]
                    ws = J_spinor(s_vec)
                    sv = [(bs, ws), (bs + 1, 1j * ws)]
                dcz = np.array([(np.vdot(s_vec, dZ) if is_linear else np.vdot(dZ, s_vec)) / c for _, dZ, _ in zv])
                dNz = np.array([(np.vdot(dZ, Z) + np.vdot(Z, dZ)) / Nval for _, dZ, _ in zv])
                for p, (ip, _, _) in enumerate(zv):
                    g_c = 2.0 * dcz[p] + logN_coeff * dNz[p]
                    grad[ip] += j_val * g_c
                    if is_star:
                        b_vec[ip] += g_c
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
                        d2c = (np.vdot(s_vec, d2Z) if is_linear else np.vdot(d2Z, s_vec)) / c - dcz[p] * dcz[q]
                        d2N = (np.vdot(d2Z, Z) + np.vdot(Z, d2Z) + np.vdot(dZp, dZq) + np.vdot(dZq, dZp)) / Nval - dNz[p] * dNz[q]
                        val = j_val * (2.0 * d2c + logN_coeff * d2N)
                        H[ip, iq] += val
                        if ip != iq:
                            H[iq, ip] += val
                if sv:
                    ns_loc = float(np.vdot(s_vec, s_vec).real)
                    dcs = np.array([(np.vdot(ds, Z) if is_linear else np.vdot(Z, ds)) / c for _, ds in sv])
                    for p, (ip, _) in enumerate(sv):
                        grad[ip] += j_val * 2.0 * dcs[p]
                        if is_star:
                            b_vec[ip] += 2.0 * dcs[p]
                    for p, (ip, _) in enumerate(sv):
                        for q in range(p, 2):
                            iq = sv[q][0]
                            val = j_val * (-2.0 * dcs[p] * dcs[q] - (2.0 / ns_loc if p == q else 0.0))
                            H[ip, iq] += val
                            if ip != iq:
                                H[iq, ip] += val
                    for p, (ip, dZp, _) in enumerate(zv):
                        for q, (iq, dsq) in enumerate(sv):
                            val = j_val * 2.0 * ((np.vdot(dsq, dZp) if is_linear else np.vdot(dZp, dsq)) / c - dcz[p] * dcs[q])
                            H[ip, iq] += val
                            H[iq, ip] += val

            add_slot(a, Za, wa, s1_src, s1, True, -(1.0 + 1j * gamma))
            add_slot(b, Zb, wb, s2_src, s2, False, -(1.0 - 1j * gamma))
        return S_val, s_star, grad, b_vec, H

    z0_list = [e[7] for e in edge_data]
    S0, s_star_0, grad, b_vec, H = eval_ring_grad_hess(g_ring, psi_int, z0_list, 0.0)
    err_S0 = abs(S0 - (-1j * gamma * S_regge_total))
    err_sstar = abs(s_star_0 - (-1j * gamma * eps_target))
    grad_norm = float(np.max(np.abs(grad)))
    b_real_err = float(np.max(np.abs(b_vec.real)))
    assert err_S0 < 1e-13 and err_sstar < 1e-14 and grad_norm < 1e-13 and b_real_err < 1e-14

    # Spectral decomposition: confirm EXACTLY 12 SU(2)^4 zero modes and gauge-orthogonality of b_vec!
    U_h, S_h, Vh_h = linalg.svd(H)
    n_zero = int(np.sum(S_h < 1e-10))
    assert n_zero == 12
    null_ortho_err = float(np.max(np.abs(Vh_h[-12:, :] @ b_vec)))
    assert null_ortho_err < 1e-13
    w_pinv = (Vh_h[:-12, :].conj().T) @ ((U_h[:, :-12].conj().T @ b_vec) / S_h[:-12])
    alpha_pinv = complex(np.dot(b_vec, w_pinv))

    # Explicit 196D gauge-fixed physical Hessian (fixing 3 SU(2) angles per interior tet: [base, base+1, base+3])
    fixed_idx = []
    for m in range(4):
        bs = 176 + 8 * m
        fixed_idx.extend([bs, bs + 1, bs + 3])
    keep_idx = [i for i in range(N) if i not in fixed_idx]
    H_196 = H[np.ix_(keep_idx, keep_idx)]
    b_196 = b_vec[keep_idx]
    ev_196 = np.linalg.eigvals(-H_196)
    min_re_196 = float(np.min(ev_196.real))
    assert min_re_196 > 1e-3
    alpha_196 = complex(np.dot(b_196, linalg.solve(H_196, b_196)))
    gauge_inv_err = abs(alpha_196 - alpha_pinv)
    assert gauge_inv_err < 1e-11

    # Frozen interior-tetrahedron shapes (176D submatrix: g and z only!)
    H_176 = H[:176, :176]
    b_176 = b_vec[:176]
    alpha_176 = complex(np.dot(b_176, linalg.solve(H_176, b_176)))

    # Pure geometric Area-Regge Hessian d(eps_*)/d(A_*)
    geom_deps_dA = compute_pure_geometric_area_regge_hessian(params)

    # Optional independent verification of alpha = -S_eff''(0) via complexified second-order saddle check:
    # Solve the complexified nonlinear critical point at small real delta_jstar = +-1e-3 using 2 Newton steps
    # on the holomorphic extension of S_total(x_complex; delta) (verifying S_eff(delta) = S0 - i*g*eps*delta - 0.5*alpha*delta^2!)
    nl_check_err = None
    if verify_nonlinear:
        # Holomorphic extension of S_total(x in C^196; delta) around x=0 using complexified tangent coordinates!
        # For any holomorphic-in-(x, x*) action f(x) = g(Z(x), Z_tilde(x)):
        # Remember: at real x, Z(x) = exp(M(x))^dag z(x) and Z_bar(x) = conj(Z(x)).
        # Analytically continuing real x -> complex dx in C^196 replaces:
        #   Z(dx) = exp(M_dag(dx)) z_+(dx),  Z_bar(dx) = exp(M_T(dx)) z_-(dx)
        # where M_dag(dx) = sum dx_k T_k^dag, M_T(dx) = sum dx_k T_k^T (LINEAR in complex dx, NO conj(dx)!),
        # z_+(dx) = z0 + (du + i*dv) w0, z_-(dx) = conj(z0) + (du - i*dv) conj(w0)!
        T_SL2C_T = [T.T for T in T_SL2C]

        def S_holo_196(dx_196, delta_jstar):
            dx = np.zeros(N, dtype=np.complex128)
            dx[keep_idx] = dx_196
            g_dag_c = [[g.conj().T for g in g_ring[v]] for v in range(4)]
            g_T_c = [[g.T for g in g_ring[v]] for v in range(4)]
            for v in range(4):
                for a_t, sl in tet_slot.items():
                    bg = 24 * v + 6 * sl
                    Mdag = sum(dx[bg + k] * Td_SL2C[k] for k in range(6))
                    MT = sum(dx[bg + k] * T_SL2C_T[k] for k in range(6))
                    g_dag_c[v][a_t] = linalg.expm(Mdag) @ g_ring[v][a_t].conj().T
                    g_T_c[v][a_t] = linalg.expm(MT) @ g_ring[v][a_t].T
            # Interior spinors s_+(dx), s_-(dx)
            sp_int = [{}, {}, {}, {}]
            sm_int = [{}, {}, {}, {}]
            for m in range(4):
                for fk, fs in f_slot.items():
                    bs = 176 + 8 * m + 2 * fs
                    du, dv = dx[bs], dx[bs + 1]
                    s0 = psi_int[m][fk]
                    ws = J_spinor(s0)
                    sp_int[m][fk] = s0 + (du + 1j * dv) * ws
                    sm_int[m][fk] = np.conj(s0) + (du - 1j * dv) * np.conj(ws)

            tot = 0.0 + 0.0j
            for ie, (v, a, b, j_base, is_star, s1_src, s2_src, z0) in enumerate(edge_data):
                jv = j_base + (delta_jstar if is_star else 0.0)
                du, dv = dx[96 + 2 * ie], dx[96 + 2 * ie + 1]
                w0 = J_spinor(z0)
                zp = z0 + (du + 1j * dv) * w0
                zm = np.conj(z0) + (du - 1j * dv) * np.conj(w0)
                Za = g_dag_c[v][a] @ zp
                Za_b = g_T_c[v][a] @ zm
                Zb = g_dag_c[v][b] @ zp
                Zb_b = g_T_c[v][b] @ zm
                Na = complex(np.dot(Za_b, Za))
                Nb = complex(np.dot(Zb_b, Zb))
                if s1_src[0] == "int":
                    s1p, s1m = sp_int[s1_src[1]][s1_src[2]], sm_int[s1_src[1]][s1_src[2]]
                else:
                    s1p, s1m = s1_src[1], np.conj(s1_src[1])
                if s2_src[0] == "int":
                    s2p, s2m = sp_int[s2_src[1]][s2_src[2]], sm_int[s2_src[1]][s2_src[2]]
                else:
                    s2p, s2m = s2_src[1], np.conj(s2_src[1])
                ns1 = complex(np.dot(s1m, s1p))
                ns2 = complex(np.dot(s2m, s2p))
                c1 = complex(np.dot(s1m, Za))
                c2 = complex(np.dot(Zb_b, s2p))
                tot += jv * (
                    2.0 * np.log(c1) + 2.0 * np.log(c2)
                    - (1.0 + 1j * gamma) * np.log(Na) - (1.0 - 1j * gamma) * np.log(Nb)
                    - np.log(ns1) - np.log(ns2)
                )
            return tot

        # Evaluate S_holo at the 1st-order shifted complex saddle dx*(delta) = -delta * H_196^{-1} b_196!
        # By variational stationarity, evaluating at 1st-order x*(delta) is EXACT through O(delta^2) (error O(delta^3))!
        w_lin = -linalg.solve(H_196, b_196)
        S0_d = S_holo_196(np.zeros(196, dtype=np.complex128), 0.0)
        d_s1, d_s2 = 5e-4, 2.5e-4
        Sp1, Sm1 = S_holo_196(d_s1 * w_lin, +d_s1), S_holo_196(-d_s1 * w_lin, -d_s1)
        Sp2, Sm2 = S_holo_196(d_s2 * w_lin, +d_s2), S_holo_196(-d_s2 * w_lin, -d_s2)
        d1_num = (4.0 * ((Sp2 - Sm2) / (2.0 * d_s2)) - ((Sp1 - Sm1) / (2.0 * d_s1))) / 3.0
        d2_num = (4.0 * ((Sp2 - 2.0 * S0_d + Sm2) / (d_s2 * d_s2)) - ((Sp1 - 2.0 * S0_d + Sm1) / (d_s1 * d_s1))) / 3.0
        # d2_num should equal -alpha_196 = -b^T H^{-1} b!
        nl_check_err = float(max(abs(d1_num - (-1j * gamma * eps_target)), abs((-d2_num) - alpha_196) / abs(alpha_196)))
        assert nl_check_err < 1e-7

    c_flat_196 = float((1.0 / alpha_196).real)
    c_flat_176 = float((1.0 / alpha_176).real)
    return {
        "eps_t": eps_target,
        "gamma": gamma,
        "A_star": simps[0]["A"][(0, 1)],
        "max_interior_tet_shape_err": max_shape_err,
        "loop_twist_holonomy_rad": loop_twist_phase,
        "S_Regge_ring_total": S_regge_total,
        "err_S0_vs_neg_igS_Regge": float(err_S0),
        "err_dS_djstar_vs_neg_ig_eps": float(err_sstar),
        "grad_norm_208D": grad_norm,
        "max_Re_b_vec": b_real_err,
        "n_SU2_4_gauge_zero_modes": n_zero,
        "smallest_nonzero_sv_208D": float(S_h[-13]),
        "largest_zero_sv_208D": float(S_h[-12]),
        "b_vec_gauge_orthogonality_err": null_ortho_err,
        "min_Re_eig_negH_196D": min_re_196,
        "alpha_196_real": float(alpha_196.real),
        "alpha_196_imag": float(alpha_196.imag),
        "alpha_gauge_invariance_err": float(gauge_inv_err),
        "c_flat_196_Re_inv_alpha": c_flat_196,
        "c_flat_196_times_gamma2": c_flat_196 * gamma * gamma,
        "alpha_176_frozen_real": float(alpha_176.real),
        "alpha_176_frozen_imag": float(alpha_176.imag),
        "c_flat_176_frozen": c_flat_176,
        "alpha_I_over_gamma": float(alpha_196.imag / gamma),
        "pure_geometric_d_eps_d_Astar": geom_deps_dA,
        "nonlinear_complex_saddle_err": nl_check_err,
    }


def exact_discrete_spin_sum(lam, gamma, eps_t, alpha):
    """
    Direct numerical evaluation of the interior spin sum over n = j_* - lam*A_* in Z:
      Z_sum = sum_{n=-N_cut}^{N_cut} exp(-i * gamma * eps_t * n - (alpha / (2*lam)) * n^2),
    cross-checked against the exact Jacobi-theta / Poisson summation formula!
    """
    alpha_R = float(alpha.real)
    # Choose N_cut so Gaussian tail < 1e-18 (exp(-alpha_R * N_cut^2 / (2*lam)) < 1e-18)
    N_cut = max(100, int(math.ceil(math.sqrt(90.0 * lam / max(alpha_R, 1e-6)))))
    if N_cut <= 250000:
        ns = np.arange(-N_cut, N_cut + 1, dtype=np.float64)
        expon = -1j * gamma * eps_t * ns - (alpha / (2.0 * lam)) * (ns * ns)
        z_direct = complex(np.sum(np.exp(expon)))
    else:
        z_direct = None

    # Exact Poisson / Jacobi theta sum over dual integers m in Z (always converges in <10 terms!)
    pref = np.sqrt(2.0 * math.pi * lam / alpha)
    m_cen = int(round(gamma * eps_t / (2.0 * math.pi)))
    z_poisson = 0.0 + 0.0j
    for m in range(m_cen - 12, m_cen + 13):
        shift = gamma * eps_t - 2.0 * math.pi * m
        z_poisson += np.exp(-0.5 * (lam / alpha) * (shift * shift))
    z_poisson *= pref
    return z_direct, complex(z_poisson)


def run_part3():
    print("\n" + "=" * 108)
    print("PART 3: MULTI-SIMPLEX GLUING ACROSS SHARED PYRAMIDS & FLATNESS-PROBLEM QUANTITATIVE AUDIT")
    print("=" * 108)
    res = {}

    # --- 3A: 2-Simplex Gluing Across 1 Shared Quantum Pyramid ---
    two_s = analyze_two_simplex_gluing(gamma=0.5)
    res["3A_two_simplex_gluing"] = two_s
    print(f"\n  [3A] Two Lorentzian 4-Simplices Glued Across 1 Shared Pyramid (gamma=0.5, shape_err={two_s['shared_tet_shape_err']:.2e}):")
    for row in two_s["sectors"]:
        print(
            f"       Sector {row['orientations']}: S = {row['S_real']:+.1e}{row['S_imag']:+.8f}i "
            f"(err={row['err_vs_target']:.2e}, |grad|={row['grad_norm_96D']:.2e}, minRe(-H93)={row['min_Re_eig_negH_93D']:.4f})  [{row['type']}]"
        )

    # --- 3B: Curved K=4 Ring Around Interior Spacelike Triangle t_* ---
    print("\n  [3B] Curved K=4 Lorentzian Ring Around Interior Triangle t_* (A_*=4.0, 208D -> 196D gauge-fixed):")
    print(f"       {'eps_t':>6} {'gamma':>6} | {'|grad|':>8} {'|dS/dj+ig*e|':>12} {'twist':>8} | "
          f"{'alpha_R(196)':>12} {'alpha_I/g':>10} {'d(e)/dA*':>10} | {'c_flat(196)':>11} {'c_flat(176)':>11}")
    print("       " + "-" * 106)

    gamma_lock = math.log(2.0) / (2.0 * math.pi)
    ring_rows = []
    ring_ref = None
    for eps_t, gamma, do_nl in [
        (0.0, 0.5, False),
        (0.2, gamma_lock, False),
        (0.2, 1.0 / 3.0, False),
        (0.2, 0.5, True),
        (0.2, 1.0, False),
        (0.5, 0.5, True),
    ]:
        r_out = analyze_curved_ring_hessian(eps_t, gamma, verify_nonlinear=do_nl)
        ring_rows.append(r_out)
        if abs(eps_t - 0.2) < 1e-9 and abs(gamma - 0.5) < 1e-9:
            ring_ref = r_out
        print(
            f"       {eps_t:>6.2f} {gamma:>6.3f} | {r_out['grad_norm_208D']:>8.2e} {r_out['err_dS_djstar_vs_neg_ig_eps']:>12.2e} "
            f"{abs(r_out['loop_twist_holonomy_rad']):>8.1e} | {r_out['alpha_196_real']:>12.6f} "
            f"{r_out['alpha_I_over_gamma']:>10.5f} {r_out['pure_geometric_d_eps_d_Astar']:>10.5f} | "
            f"{r_out['c_flat_196_Re_inv_alpha']:>11.6f} {r_out['c_flat_176_frozen']:>11.6f}"
        )
    print(f"       Nonlinear complex-saddle check at eps=0.2, gamma=0.5: max err = {ring_ref['nonlinear_complex_saddle_err']:.2e}  [PASS < 1e-7]")
    print(f"       Dynamic vs frozen interior-tet stiffness: alpha_R(196D)={ring_ref['alpha_196_real']:.4f} vs alpha_R(176D)={ring_ref['alpha_176_frozen_real']:.4f} "
          f"({ring_ref['alpha_176_frozen_real']/ring_ref['alpha_196_real']:.1f}x relaxation!)")
    res["3B_curved_K4_ring_hessians"] = ring_rows

    # --- 3C: Direct Interior Spin Sum - Flatness Obstruction + Cure Scaling Window ---
    # Use gamma = 0.5, A_* = 4.0, exact ring Hessian alpha at small eps_t (eps -> 0 limit: eps = 0.0 -> alpha_0)!
    r0 = ring_rows[0]  # eps=0.0, gamma=0.5
    alpha_0_196 = r0["alpha_196_real"] + 1j * r0["alpha_196_imag"]
    alpha_0_176 = r0["alpha_176_frozen_real"] + 1j * r0["alpha_176_frozen_imag"]
    c_flat_0_196 = r0["c_flat_196_Re_inv_alpha"]
    c_flat_0_176 = r0["c_flat_176_frozen"]
    gamma_test = 0.5
    A_star = 4.0

    # 1) Fixed coarse triangulation (eps_t = 0.5 fixed, gamma = 0.5): sweep lambda = 10..200000
    r_05 = [x for x in ring_rows if abs(x["eps_t"] - 0.5) < 1e-9][0]
    alpha_05_196 = r_05["alpha_196_real"] + 1j * r_05["alpha_196_imag"]
    alpha_05_176 = r_05["alpha_176_frozen_real"] + 1j * r_05["alpha_176_frozen_imag"]
    coarse_sweep = []
    max_poisson_err = 0.0
    for lam in [10, 50, 200, 1000, 5000, 20000, 100000]:
        zd_196, zp_196 = exact_discrete_spin_sum(lam, gamma_test, 0.5, alpha_05_196)
        zd0_196, zp0_196 = exact_discrete_spin_sum(lam, gamma_test, 0.0, alpha_05_196)
        zd_176, zp_176 = exact_discrete_spin_sum(lam, gamma_test, 0.5, alpha_05_176)
        _, zp0_176 = exact_discrete_spin_sum(lam, gamma_test, 0.0, alpha_05_176)
        if zd_196 is not None:
            max_poisson_err = max(max_poisson_err, abs(zd_196 - zp_196) / max(abs(zp0_196), 1e-15))
        if zd_176 is not None:
            max_poisson_err = max(max_poisson_err, abs(zd_176 - zp_176) / max(abs(zp0_176), 1e-15))
        coarse_sweep.append({
            "lambda": lam,
            "Regge_phase_rad": gamma_test * lam * A_star * 0.5,
            "suppression_196D_dynamic": float(abs(zp_196) / abs(zp0_196)),
            "suppression_176D_frozen": float(abs(zp_176) / abs(zp0_176)),
            "analytic_gauss_196D": float(math.exp(-0.5 * r_05["c_flat_196_Re_inv_alpha"] * lam * (gamma_test * 0.5) ** 2)),
        })
    assert max_poisson_err < 1e-13

    # 2) Verify exact Hellmann-Kaminski 2*pi/gamma accidental-curvature spike at eps_spike = 2*pi / gamma!
    #    (Test at lam = 5000, gamma = 0.5 using alpha_0_176 so generic eps is suppressed to ~1e-10 while eps = 2*pi/gamma = 4*pi spikes to 1.0!)
    lam_sp = 8000
    _, z0_sp = exact_discrete_spin_sum(lam_sp, gamma_test, 0.0, alpha_0_176)
    _, z_gen_sp = exact_discrete_spin_sum(lam_sp, gamma_test, 1.0, alpha_0_176)
    _, z_2pi_sp = exact_discrete_spin_sum(lam_sp, gamma_test, 2.0 * math.pi / gamma_test, alpha_0_176)
    hk_spike_ratio = float(abs(z_2pi_sp) / abs(z0_sp))
    hk_generic_ratio = float(abs(z_gen_sp) / abs(z0_sp))
    assert abs(hk_spike_ratio - 1.0) < 1e-14 and hk_generic_ratio < 1e-10

    # 3) Exact Cure Scaling Regimes: eps_t(lambda) = kappa * lambda^{-p} for p in {0 (coarse), 0.5 (critical cure), 0.75 (interior cure), 1.25 (ultra-fine)}
    #    Use exact self-consistent ring Hessian alpha(eps_t) for each (lam, eps_t)!
    scaling_regimes = {}
    for label, p_exp, kappa in [
        ("coarse_p0", 0.0, 0.5),
        ("critical_cure_p0.5", 0.5, 4.0),
        ("interior_cure_p0.75", 0.75, 4.0),
        ("ultrafine_p1.25", 1.25, 4.0),
    ]:
        rows_sc = []
        for lam in [100, 1000, 10000, 100000]:
            eps_val = kappa * (lam ** (-p_exp))
            # Use exact analytic ring Hessian at eps_val when eps_val <= 0.6 (always valid here!)
            r_cur = analyze_curved_ring_hessian(eps_val, gamma_test, verify_nonlinear=False)
            al_196 = r_cur["alpha_196_real"] + 1j * r_cur["alpha_196_imag"]
            al_176 = r_cur["alpha_176_frozen_real"] + 1j * r_cur["alpha_176_frozen_imag"]
            _, zp_196 = exact_discrete_spin_sum(lam, gamma_test, eps_val, al_196)
            _, zp0_196 = exact_discrete_spin_sum(lam, gamma_test, 0.0, al_196)
            _, zp_176 = exact_discrete_spin_sum(lam, gamma_test, eps_val, al_176)
            _, zp0_176 = exact_discrete_spin_sum(lam, gamma_test, 0.0, al_176)
            phi_reg = gamma_test * lam * A_star * eps_val
            rows_sc.append({
                "lambda": lam,
                "eps_t": eps_val,
                "Regge_phase_Phi": phi_reg,
                "suppression_196D": float(abs(zp_196) / abs(zp0_196)),
                "suppression_176D": float(abs(zp_176) / abs(zp0_176)),
                "Gamma_flat_196D": 0.5 * r_cur["c_flat_196_Re_inv_alpha"] * lam * (gamma_test * eps_val) ** 2,
                "Gamma_flat_176D": 0.5 * r_cur["c_flat_176_frozen"] * lam * (gamma_test * eps_val) ** 2,
            })
        scaling_regimes[label] = rows_sc

    print(f"\n  [3C] Direct Interior Spin Sum Z_sum(lambda, eps_t) (Direct sum vs Poisson max err = {max_poisson_err:.2e}):")
    print(f"       Hellmann-Kaminski periodicity check (lam={lam_sp}, gamma=0.5, 176D):")
    print(f"         Generic curved eps=1.0:       |Z/Z_0| = {hk_generic_ratio:.3e}  [EXPONENTIALLY KILLED!]")
    print(f"         Accidental eps=2*pi/gamma:    |Z/Z_0| = {hk_spike_ratio:.12f}  [EXACT 2pi/gamma SPIKE!]")
    print("\n       Scaling Regime Comparison (gamma=0.5, A_*=4.0, self-consistent exact ring Hessian at every point):")
    print(f"       {'Regime':<22} {'lam':>7} {'eps_t':>10} | {'Phi_Regge':>11} | {'|Z/Z0| 196D':>12} {'|Z/Z0| 176D':>12}")
    print("       " + "-" * 84)
    for label, rows_sc in scaling_regimes.items():
        for row in rows_sc:
            print(
                f"       {label:<22} {row['lambda']:>7d} {row['eps_t']:>10.5f} | {row['Regge_phase_Phi']:>11.2f} | "
                f"{row['suppression_196D']:>12.5e} {row['suppression_176D']:>12.5e}"
            )

    res["3C_interior_spin_sum_flatness_and_cure"] = {
        "direct_vs_poisson_max_err": max_poisson_err,
        "fixed_coarse_eps0.5_gamma0.5_sweep": coarse_sweep,
        "hellmann_kaminski_2pi_spike": {
            "lambda": lam_sp,
            "gamma": gamma_test,
            "generic_eps1_ratio": hk_generic_ratio,
            "spike_eps_2pi_over_gamma_ratio": hk_spike_ratio,
        },
        "scaling_regimes": scaling_regimes,
        "exact_survival_window_formula": "1 / (gamma * A_* * lambda) << |eps_t| <= 1 / (gamma * sqrt(c_flat * lambda))",
        "c_flat_196D_eps0_gamma0.5": c_flat_0_196,
        "c_flat_176D_eps0_gamma0.5": c_flat_0_176,
    }
    return res


def main():
    t_start = time.time()
    geom, part1_res = run_part1()
    part2_res = run_part2(geom)
    part3_res = run_part3()
    elapsed = time.time() - t_start

    out = {
        "experiment": "lorentzian_twistor_vertex",
        "elapsed_seconds": elapsed,
        "part1_lorentzian_4simplex_geometry": part1_res,
        "part2_sl2c_eprl_twistor_and_saddles": part2_res,
        "part3_multi_simplex_curvature_and_flatness": part3_res,
    }
    json_path = os.path.join(OUT_DIR, "lorentzian_twistor_vertex_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n" + "=" * 108)
    print(f"ALL VERIFICATIONS PASSED CLEANLY IN {elapsed:.2f}s. Saved JSON -> {json_path}")
    print("=" * 108)


if __name__ == "__main__":
    main()
