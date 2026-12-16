#!/usr/bin/env python3
"""
eprl_4d_common.py
================================================================================
Self-contained Minkowski R^{1,3}, SL(2,C) spinor, Lorentzian 4-simplex EPRL
critical-point, curved K-ring, and multi-simplex complex Hessian building blocks
shared across the ancillary verification scripts for:
  "Emergent Four-Dimensional General Relativity and Chiral Matter from Minimal
   j = 1/2 Causal Entanglement Ribbons" (Dillon Berger)

Zero external repository imports or hardcoded paths. Runs cleanly under
`python3 -W error`.
"""

import math
import numpy as np
from scipy import linalg

LN2 = math.log(2.0)
GAMMA_LOCK = LN2 / (2.0 * math.pi)  # 0.1103178000763258

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])
I2 = np.eye(2, dtype=np.complex128)
Z2 = np.zeros((2, 2), dtype=np.complex128)
SIGMA = [
    np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
    np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
]
# Six real sl(2,C) Lie algebra generators: rotations (-i/2 sigma_k) + boosts (+1/2 sigma_k)
T_SL2C = [-0.5j * s for s in SIGMA] + [0.5 * s for s in SIGMA]
Td_SL2C = [T.conj().T for T in T_SL2C]

FACES = [(a, b) for a in range(5) for b in range(a + 1, 5)]
EDGES_V = [(i, j) for i in range(5) for j in range(i + 1, 5)]
DIR_PAIRS = [(a, b) for a in range(5) for b in range(5) if a != b]
DP_IDX = {p: i for i, p in enumerate(DIR_PAIRS)}

# Orthonormal basis of the 2D pure traceless quadrupole spin-2 shear irrep of S_4
E_PLUS = np.array([0, 0, 0, 0, 1, -1, 0, 0, -1, 1], dtype=np.float64) / 2.0
E_CROSS = np.array([0, 0, 0, 0, 1, 1, -2, -2, 1, 1], dtype=np.float64) / math.sqrt(12.0)
P_SPIN2 = np.column_stack([E_PLUS, E_CROSS])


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


def tri_area_minkowski(p0, p1, p2):
    """Spacelike triangle area in R^{1,3} with signature (-,+,+,+)."""
    u = p1 - p0
    v = p2 - p0
    uu = mink_dot(u, u)
    vv = mink_dot(v, v)
    uv = mink_dot(u, v)
    return 0.5 * math.sqrt(max(0.0, uu * vv - uv * uv))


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
    """Pure SL(2,C) boost g = exp((eta/2) u_hat.sigma) satisfying g g^dag = U.sigma."""
    eta_a = math.acosh(max(1.0, float(U[0])))
    if eta_a < 1e-14:
        return I2.copy()
    u_hat = U[1:] / math.sinh(eta_a)
    return math.cosh(0.5 * eta_a) * I2 + math.sinh(0.5 * eta_a) * (
        u_hat[0] * SIGMA[0] + u_hat[1] * SIGMA[1] + u_hat[2] * SIGMA[2]
    )


def su2_from_frame_match(vecs_src, vecs_dst):
    """Exact u in SU(2) whose SO(3) action maps vecs_src[k] -> vecs_dst[k] for all k."""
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
    """Complete exact Minkowski R^{1,3} geometry of a spacelike-boundary Lorentzian 4-simplex."""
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

        c = np.zeros(4, dtype=np.float64)
        for mu in range(4):
            cols = [j for j in range(4) if j != mu]
            c[mu] = ((-1.0) ** mu) * float(np.linalg.det(E[:, cols]))
        if float(np.dot(c, V[others[0]] - V[a])) < 0.0:
            c = -c
        c_sq = float(c @ ETA @ c)
        assert c_sq < -1e-14, f"Normal {a} is not strictly timelike: c_sq={c_sq}"
        c_unit = c / math.sqrt(-c_sq)
        N_out[a] = -(ETA @ c_unit)
        assert abs(mink_dot(N_out[a], N_out[a]) + 1.0) < 1e-14
        eps[a] = 1.0 if N_out[a, 0] > 0.0 else -1.0

    U = eps[:, None] * N_out
    closure_4d = np.sum(V3[:, None] * N_out, axis=0)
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
        sgn = eps[a] * eps[b]
        Theta[(a, b)] = sgn * mag
        wedge_type[(a, b)] = "thick" if sgn > 0 else "thin"

        for x, y in [(a, b), (b, a)]:
            w = N_out[y] + mink_dot(N_out[y], U[x]) * U[x]
            V_xy = -w / math.sqrt(mink_dot(w, w))
            assert mink_dot(N_out[y], V_xy) < 0.0
            assert abs(mink_dot(U[x], V_xy)) < 1e-14
            V_tilde[(x, y)] = eps[x] * V_xy

    g_plus = [boost_matrix_from_U(U[a]) for a in range(5)]
    g_minus = [linalg.inv(g.conj().T) for g in g_plus]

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
        "V": V, "N_out": N_out, "eps": eps, "U": U, "V3": V3, "V4": V4,
        "closure_4d_err": float(np.linalg.norm(closure_4d)),
        "max_3d_closure_err": max_3d_closure,
        "edges": edges, "A": A, "Theta": Theta, "wedge_type": wedge_type,
        "V_tilde": V_tilde, "g_plus": g_plus, "g_minus": g_minus, "n_ab": n_ab,
        "S_Regge_Lor": S_regge,
    }


def build_canonical_regge_spinors(geom):
    """Build Regge-glued boundary spinors xi[(a,b)] and critical CP^1 spinors z_plus, z_minus."""
    edges = geom["edges"]
    g_plus = geom["g_plus"]
    g_minus = geom["g_minus"]
    n_ab = geom["n_ab"]

    xi, z_plus, z_minus = {}, {}, {}
    for a, b in edges:
        xi_ab = spinor_from_n(n_ab[(a, b)])
        gab = linalg.inv(g_plus[a]) @ g_plus[b]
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


def build_benchmark_simplex():
    """Construct the symmetric spacelike-boundary Lorentzian 4-simplex ((A_base, A_side) = (8, 3))."""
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
    assert geom["closure_4d_err"] < 1e-14
    assert geom["max_3d_closure_err"] < 1e-13
    assert abs(geom["A"][(0, 1)] - 8.0) < 1e-13
    assert abs(geom["A"][(1, 2)] - 3.0) < 1e-13
    return V0, geom


def analytic_area_derivatives(l_vec):
    """Exact analytic 10x10 edge-to-area Jacobian dA_t/dl_e and 10x10x10 Hessian from Heron's formula."""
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
                d2A_ds = d2D_ds / (32.0 * A) - (dA_ds[p] * dA_ds[q]) / A
                val = 4.0 * l_vec[ep] * l_vec[eq] * d2A_ds
                if p == q:
                    val += 2.0 * dA_ds[p]
                H_A[t_idx, ep, eq] = val
    return J, H_A


def analytic_theta_jacobian(l_vec):
    """Exact analytic 10x10 Jacobian dTheta_t/dl_e from Cayley-Menger inverse K."""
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


def exact_analytic_44_grad_hess(geom, xi, g0, z0, gamma):
    """Exact analytic 44-component gradient and 44x44 complex symmetric Hessian of S_EPRL(g_1..g_4, z_0..z_9)."""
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


def exact_114_eprl_hessian(geom, xi, g0, z0, gamma):
    """Exact analytic 114D Hessian of S_EPRL(g_1..g_4, z_0..z_9, delta_j, w_spinor)."""
    S0, grad44, H44, M_meas = exact_analytic_44_grad_hess(geom, xi, g0, z0, gamma)
    H_xB = np.zeros((44, 70), dtype=np.complex128)
    H_BB = np.zeros((70, 70), dtype=np.complex128)
    grad_B = np.zeros(70, dtype=np.complex128)

    for ie, (a, b) in enumerate(FACES):
        j_val = geom["A"][(a, b)]
        z0e = z0[(a, b)]
        w0e = J_spinor(z0e)
        Za = g0[a].conj().T @ z0e
        Zb = g0[b].conj().T @ z0e
        wa = g0[a].conj().T @ w0e
        wb = g0[b].conj().T @ w0e
        xi_a = xi[(a, b)]
        eta_b = J_spinor(xi[(b, a)])
        Na = float(np.vdot(Za, Za).real)
        Nb = float(np.vdot(Zb, Zb).real)
        c1 = np.vdot(xi_a, Za)
        c2 = np.vdot(Zb, eta_b)
        grad_B[ie] = 2.0 * np.log((c1 * c2) / math.sqrt(Na * Nb)) + 1j * gamma * math.log(Nb / Na)

        iu_z, iv_z = 24 + 2 * ie, 24 + 2 * ie + 1

        def add_slot(tet_idx, s_pair, Z, wZ, s_vec, is_lin, logN_c):
            c = np.vdot(s_vec, Z) if is_lin else np.vdot(Z, s_vec)
            Nval = float(np.vdot(Z, Z).real)
            zv = [(6 * (tet_idx - 1) + k, Td_SL2C[k] @ Z) for k in range(6)] if tet_idx > 0 else []
            zv.extend([(iu_z, wZ), (iv_z, 1j * wZ)])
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
    """Exact 10x10 Gaussian stiffness of the 5 unnormalized Livine-Speziale coherent intertwiner norms."""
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
    """
    Build K spacelike-boundary Lorentzian 4-simplices glued cyclically around
    1 interior spacelike equilateral triangle t_* (area A_star_target) with exact
    3D isometric matching across all K interior tetrahedra and exact deficit eps_target.
    """
    assert K in (3, 4, 6, 8), f"Unsupported K={K}"
    R2 = math.sqrt(4.0 * A_star_target / (3.0 * math.sqrt(3.0)))
    r2 = 0.5 * R2
    p0 = np.array([0.0, R2, 0.0, 0.0])
    p1 = np.array([0.0, -0.5 * R2, +0.5 * math.sqrt(3.0) * R2, 0.0])
    p2 = np.array([0.0, -0.5 * R2, -0.5 * math.sqrt(3.0) * R2, 0.0])

    h_big, h_sm, h_mid = 0.60 * r2, 0.30 * r2, 0.45 * r2

    if K == 3:
        eta_thin = 0.40
        th1 = 0.20 + 0.5 * eps_target
        th2 = 0.20 + 0.5 * eps_target
        spec = [
            (h_big, h_sm, eta_thin, False, +1.0),
            (h_sm, h_mid, th1, True, +1.0),
            (h_mid, h_big, th2, True, -1.0),
        ]
    else:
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
                    qin = np.array([0.0, 0.0, 0.0, +h_in])
                    qout = np.array([+h_out * math.sinh(ang), 0.0, 0.0, +h_out * math.cosh(ang)])
                else:
                    qin = np.array([-h_in * math.sinh(ang), 0.0, 0.0, +h_in * math.cosh(ang)])
                    qout = np.array([0.0, 0.0, 0.0, +h_out])
            else:
                if h_in >= h_out:
                    qin = np.array([+h_in * math.sinh(ang), 0.0, 0.0, -h_in * math.cosh(ang)])
                    qout = np.array([0.0, 0.0, 0.0, -h_out])
                else:
                    qin = np.array([0.0, 0.0, 0.0, -h_in])
                    qout = np.array([-h_out * math.sinh(ang), 0.0, 0.0, -h_out * math.cosh(ang)])
        else:
            qin = np.array([side_sgn * h_in * math.sinh(0.5 * ang), 0.0, 0.0, side_sgn * h_in * math.cosh(0.5 * ang)])
            qout = np.array([side_sgn * h_out * math.sinh(0.5 * ang), 0.0, 0.0, -side_sgn * h_out * math.cosh(0.5 * ang)])
        V = np.array([qin, qout, p0, p1, p2], dtype=np.float64)
        simps.append(lorentz_simplex_geometry(V))

    eps_meas = sum(s["Theta"][(0, 1)] for s in simps)
    assert abs(eps_meas - eps_target) < 1e-13, f"Deficit mismatch: {eps_meas} vs {eps_target}"
    for m in range(K):
        vp, vn = (m - 1) % K, m
        assert abs(simps[vp]["V3"][0] - simps[vn]["V3"][1]) < 1e-13
        assert abs(simps[vp]["A"][(0, 1)] - simps[vn]["A"][(0, 1)]) < 1e-13
        for k in (2, 3, 4):
            assert abs(simps[vp]["A"][(0, k)] - simps[vn]["A"][(1, k)]) < 1e-13

    A_bdy_sums = [sum(simps[m]["A"][(1, k)] for k in (2, 3, 4)) for m in range(K)]
    return simps, {
        "K": K, "R2": R2, "r2": r2, "A_star": A_star_target,
        "A_star_closure_ceiling": min(A_bdy_sums),
    }
