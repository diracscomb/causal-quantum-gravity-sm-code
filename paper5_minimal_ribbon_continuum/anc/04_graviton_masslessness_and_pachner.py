#!/usr/bin/env python3
"""
04_graviton_masslessness_and_pachner.py
================================================================================
Self-contained verification script for Section V.A (Flatness Escape, Exact 4D
Lorentzian Pachner Moves, and Exact Graviton Masslessness Audit) of:
  "Emergent Four-Dimensional General Relativity and Chiral Matter from Minimal
   j = 1/2 Causal Entanglement Ribbons" (Dillon Berger)

Computes from first principles (using only anc/eprl_4d_common.py):
  Part A: Curved K = 4 Lorentzian ring flatness audit at gamma_lock = ln(2)/(2 pi)
          (and gamma scan across [0.002, 2.0]) contrasting dynamic vs frozen
          interior intertwiners (c_flat = 0.02441, eps_max = 1.723 rad at N_Pl = 1000).
  Part B: Exact 4D Lorentzian Pachner moves (3 <-> 3, 4 -> 2, 5 -> 1):
          Regge action invariance (< 3.8e-14), four exact diffeomorphism zero modes
          on 5 -> 1, and directly computed one-loop measure scale exponents
          extracted from rescaled (lambda = 1, 2) bulk and interior Hessians
          (4 -> 2: Delta p(1) = -10.5, alpha* = 3.625; 5 -> 1: un-gauge-fixed
          area measure Delta p(1) = -16.0, alpha* = 2.60 and Faddeev-Popov
          gauge-fixed vertex translation measure Delta p(1) = -18.0, alpha* = 2.80).
  Part C: Exact Graviton Masslessness Resolution:
            (C1) Exact 4D Lorentzian 4 -> 2 complex (boundary fixed, 1D interior
                 metric mode): frozen interior normals yield Re M = +118.323,
                 while gauge-invariant dynamic intertwiners yield Re M = -4.60e-12
                 (2.57e13x suppression) with strictly positive non-metric damping.
            (C2) Exact 4D Lorentzian 5 -> 1 complex with exact 4 + 1 + 5 interior
                 mode decomposition via the 10 x 5 edge-to-area Jacobian J_{A,l}:
                 4 exact 4D diffeomorphism zero modes (< 2.1e-12 vs frozen
                 [1.682, 43.10]), 1 physical curved metric/breathing mode
                 (Re M = 1.17e-11 vs frozen +47.145, pure oscillatory Im M = -11.449),
                 and 5 strictly gapped non-metric shape-mismatch modes (Re M >= 0.0313).
            (C3) Exact 1D shift-symmetric Gaussian chain RG doubling (L = 1 -> 64)
                 contrasting local mass screening (frozen normals) against
                 shift-symmetric Regge and derivative couplings.

Zero external repository imports or hardcoded paths. Runs cleanly under
`python3 -W error` from any working directory.
"""

import json
import math
import os
import sys
import time
import numpy as np
from scipy import linalg

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import eprl_4d_common as ec  # noqa: E402

GAMMA_LOCK = ec.GAMMA_LOCK


# ==============================================================================
# PART A: CURVED K-RING FLATNESS ESCAPE AT LOCKED GAMMA
# ==============================================================================

def analyze_curved_K_ring(K, eps_target, gamma):
    """Exact 52*K bulk Hessian and (1+6K) Schur complement on a curved Lorentzian K-ring."""
    simps, params = ec.build_curved_K_ring(K, eps_target=eps_target)
    g_ring = [[g.copy() for g in s["g_plus"]] for s in simps]
    n_ring = [dict(s["n_ab"]) for s in simps]

    for m in range(K):
        vp, vn = (m - 1) % K, m
        u_m = ec.su2_from_frame_match(
            [-n_ring[vp][(0, 1)]] + [-n_ring[vp][(0, k)] for k in (2, 3, 4)],
            [+n_ring[vn][(1, 0)]] + [+n_ring[vn][(1, k)] for k in (2, 3, 4)],
        )
        g_ring[vp][0] = g_ring[vp][0] @ u_m.conj().T
        for b in (1, 2, 3, 4):
            M_r = u_m @ sum(n_ring[vp][(0, b)][c] * ec.SIGMA[c] for c in range(3)) @ u_m.conj().T
            n_ring[vp][(0, b)] = np.array([0.5 * float(np.trace(M_r @ ec.SIGMA[c]).real) for c in range(3)])

    dir_edges = [(1, 0), (1, 2), (1, 3), (1, 4), (2, 0), (3, 0), (4, 0), (2, 3), (2, 4), (3, 4)]
    psi_int = [{} for _ in range(K)]
    psi_int[0][0] = ec.spinor_from_n(n_ring[0][(1, 0)])
    for v in range(K - 1):
        raw = linalg.inv(linalg.inv(g_ring[v][1]) @ g_ring[v][0]) @ psi_int[v][0]
        psi_int[v + 1][0] = raw / np.linalg.norm(raw)
    raw_back = linalg.inv(linalg.inv(g_ring[K - 1][1]) @ g_ring[K - 1][0]) @ psi_int[K - 1][0]
    raw_back /= np.linalg.norm(raw_back)
    if np.vdot(psi_int[0][0], raw_back).real < 0.0:
        g_ring[K - 1][0] = -g_ring[K - 1][0]
        raw_back = -raw_back
    assert abs(float(np.angle(np.vdot(psi_int[0][0], raw_back)))) < 1e-13

    for m in range(K):
        for k in (2, 3, 4):
            psi_int[m][k] = ec.spinor_from_n(n_ring[m][(1, k)])

    n_faces = 1 + 6 * K
    A_faces = np.zeros(n_faces, dtype=np.float64)
    pure_map = {(2, 3): 0, (2, 4): 1, (3, 4): 2}

    edge_data = []
    for v in range(K):
        s_v, m_in, m_out = simps[v], v, (v + 1) % K
        for (a, b) in dir_edges:
            key = (min(a, b), max(a, b))
            j_val = s_v["A"][key]
            gab = linalg.inv(g_ring[v][a]) @ g_ring[v][b]
            if (a, b) == (1, 0):
                f_idx = 0
                s1_src, s2_src = ("int", m_in, 0), ("int", m_out, 0)
                s1_vec, s2_vec = psi_int[m_in][0], psi_int[m_out][0]
            elif a == 1 and b in (2, 3, 4):
                f_idx = 1 + 3 * m_in + (b - 2)
                s1_src, s1_vec = ("int", m_in, b), psi_int[m_in][b]
                s2_vec = linalg.inv(gab) @ s1_vec
                s2_vec /= np.linalg.norm(s2_vec)
                s2_src = ("bdy", s2_vec)
            elif b == 0 and a in (2, 3, 4):
                f_idx = 1 + 3 * m_out + (a - 2)
                s2_src, s2_vec = ("int", m_out, a), psi_int[m_out][a]
                s1_vec = gab @ s2_vec
                s1_vec /= np.linalg.norm(s1_vec)
                s1_src = ("bdy", s1_vec)
            else:
                f_idx = 1 + 3 * K + 3 * v + pure_map[(a, b)]
                s1_vec = ec.spinor_from_n(n_ring[v][(a, b)])
                s2_vec = linalg.inv(gab) @ s1_vec
                s2_vec /= np.linalg.norm(s2_vec)
                s1_src, s2_src = ("bdy", s1_vec), ("bdy", s2_vec)
            A_faces[f_idx] = j_val
            z0 = linalg.inv(g_ring[v][a].conj().T) @ s1_vec
            z0 /= np.linalg.norm(z0)
            edge_data.append((v, a, b, j_val, f_idx, s1_src, s2_src, z0))

    tet_slot = {0: 0, 2: 1, 3: 2, 4: 3}
    f_slot = {0: 0, 2: 1, 3: 2, 4: 3}
    N_g, N_z = 24 * K, 20 * K
    N_tot = 52 * K

    grad_bulk = np.zeros(N_tot, dtype=np.complex128)
    H_bulk = np.zeros((N_tot, N_tot), dtype=np.complex128)
    B_mat = np.zeros((N_tot, n_faces), dtype=np.complex128)
    grad_j = np.zeros(n_faces, dtype=np.complex128)

    for ie, (v, a, b, j_val, f_idx, s1_src, s2_src, z0) in enumerate(edge_data):
        w0 = ec.J_spinor(z0)
        Za = g_ring[v][a].conj().T @ z0
        Zb = g_ring[v][b].conj().T @ z0
        wa = g_ring[v][a].conj().T @ w0
        wb = g_ring[v][b].conj().T @ w0
        Na = float(np.vdot(Za, Za).real)
        Nb = float(np.vdot(Zb, Zb).real)
        s1 = psi_int[s1_src[1]][s1_src[2]] if s1_src[0] == "int" else s1_src[1]
        s2 = psi_int[s2_src[1]][s2_src[2]] if s2_src[0] == "int" else s2_src[1]
        c1, c2 = np.vdot(s1, Za), np.vdot(Zb, s2)
        grad_j[f_idx] += 2.0 * np.log((c1 * c2) / math.sqrt(Na * Nb)) + 1j * gamma * math.log(Nb / Na)
        iu_z, iv_z = N_g + 2 * ie, N_g + 2 * ie + 1

        def add_slot(tet_idx, Z, wZ, s_src, s_vec, is_linear, logN_coeff):
            c = np.vdot(s_vec, Z) if is_linear else np.vdot(Z, s_vec)
            Nval = float(np.vdot(Z, Z).real)
            zv = [(24 * v + 6 * tet_slot[tet_idx] + k, ec.Td_SL2C[k] @ Z, k) for k in range(6)] if tet_idx != 1 else []
            zv.extend([(iu_z, wZ, -1), (iv_z, 1j * wZ, -2)])
            sv = []
            if s_src[0] == "int":
                _, m_idx, f_key = s_src
                bs = N_g + N_z + 8 * m_idx + 2 * f_slot[f_key]
                ws = ec.J_spinor(s_vec)
                sv = [(bs, ws), (bs + 1, 1j * ws)]
            dcz = np.array([(np.vdot(s_vec, dZ) if is_linear else np.vdot(dZ, s_vec)) / c for _, dZ, _ in zv])
            dNz = np.array([(np.vdot(dZ, Z) + np.vdot(Z, dZ)) / Nval for _, dZ, _ in zv])
            for p, (ip, _, _) in enumerate(zv):
                gc = 2.0 * dcz[p] + logN_coeff * dNz[p]
                grad_bulk[ip] += j_val * gc
                B_mat[ip, f_idx] += gc
            for p, (ip, dZp, kp) in enumerate(zv):
                for q in range(p, len(zv)):
                    iq, dZq, kq = zv[q]
                    if kp >= 0 and kq >= 0:
                        d2Z = 0.5 * (ec.Td_SL2C[kp] @ ec.Td_SL2C[kq] + ec.Td_SL2C[kq] @ ec.Td_SL2C[kp]) @ Z
                    elif kp >= 0 and kq < 0:
                        d2Z = ec.Td_SL2C[kp] @ (wZ if kq == -1 else 1j * wZ)
                    elif kp < 0 and kq >= 0:
                        d2Z = ec.Td_SL2C[kq] @ (wZ if kp == -1 else 1j * wZ)
                    else:
                        d2Z = np.zeros(2, dtype=np.complex128)
                    d2c = (np.vdot(s_vec, d2Z) if is_linear else np.vdot(d2Z, s_vec)) / c - dcz[p] * dcz[q]
                    d2N = (np.vdot(d2Z, Z) + np.vdot(Z, d2Z) + np.vdot(dZp, dZq) + np.vdot(dZq, dZp)) / Nval - dNz[p] * dNz[q]
                    val = j_val * (2.0 * d2c + logN_coeff * d2N)
                    H_bulk[ip, iq] += val
                    if ip != iq:
                        H_bulk[iq, ip] += val
            if sv:
                dcs = np.array([(np.vdot(ds, Z) if is_linear else np.vdot(Z, ds)) / c for _, ds in sv])
                for p, (ip, _) in enumerate(sv):
                    grad_bulk[ip] += j_val * 2.0 * dcs[p]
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
                        val = j_val * 2.0 * ((np.vdot(dsq, dZp) if is_linear else np.vdot(dZp, dsq)) / c - dcz[p] * dcs[q])
                        H_bulk[ip, iq] += val
                        if ip != iq:
                            H_bulk[iq, ip] += val

        add_slot(a, Za, wa, s1_src, s1, True, -(1.0 + 1j * gamma))
        add_slot(b, Zb, wb, s2_src, s2, False, -(1.0 - 1j * gamma))

    assert float(np.max(np.abs(grad_bulk))) < 1e-12
    assert abs(grad_j[0] - (-1j * gamma * eps_target)) < 1e-13

    fixed_idx = []
    for m in range(K):
        bs = N_g + N_z + 8 * m
        fixed_idx.extend([bs, bs + 1, bs + 3])
    keep_idx = [i for i in range(N_tot) if i not in fixed_idx]
    H_dyn = H_bulk[np.ix_(keep_idx, keep_idx)]
    B_dyn = B_mat[keep_idx, :]
    M_full = 0.5 * (B_dyn.T @ linalg.solve(H_dyn, B_dyn) + (B_dyn.T @ linalg.solve(H_dyn, B_dyn)).T)

    H_frz = H_bulk[: N_g + N_z, : N_g + N_z]
    B_frz = B_mat[: N_g + N_z, :]
    M_full_frz = 0.5 * (B_frz.T @ linalg.solve(H_frz, B_frz) + (B_frz.T @ linalg.solve(H_frz, B_frz)).T)

    euler_err = float(np.linalg.norm(M_full @ A_faces) / np.linalg.norm(M_full))
    assert euler_err < 1e-12

    return {
        "K": K, "A_star": float(A_faces[0]), "euler_zero_mode_err": euler_err,
        "alpha_sharp_dyn": complex(M_full[0, 0]),
        "alpha_sharp_frz": complex(M_full_frz[0, 0]),
    }


def part_a_flatness_escape():
    print("\n[Part A] Curved K = 4 Ring Flatness Escape & Gamma Scan (eps = 0.20, N_Pl = 1000):")
    gammas = [0.005, 0.02, 0.05, GAMMA_LOCK, 0.25, 0.5, 1.0, 2.0]
    scan = []
    N_Pl_ref = 1000.0
    for g in gammas:
        info = analyze_curved_K_ring(4, eps_target=0.20, gamma=g)
        A_s = info["A_star"]
        row = {"gamma": g}
        for tag, aval in [("dynamic", info["alpha_sharp_dyn"]), ("frozen", info["alpha_sharp_frz"])]:
            cf = float((1.0 / aval).real)
            eps_max_A = math.sqrt(2.0 * A_s / (max(cf * g, 1e-30) * N_Pl_ref))
            row[tag] = {
                "alpha_R": float(aval.real),
                "alpha_I": float(aval.imag),
                "c_flat": cf,
                "eps_max_fixed_Aphys_rad": eps_max_A,
            }
        scan.append(row)
        if abs(g - GAMMA_LOCK) < 1e-9:
            print(
                f"  gamma_lock = {g:.6f}: dynamic c_flat = {row['dynamic']['c_flat']:.5f}, "
                f"eps_max = {row['dynamic']['eps_max_fixed_Aphys_rad']:.3f} rad | "
                f"frozen c_flat = {row['frozen']['c_flat']:.5f}, "
                f"eps_max = {row['frozen']['eps_max_fixed_Aphys_rad']:.3f} rad"
            )
    lock_row = [r for r in scan if abs(r["gamma"] - GAMMA_LOCK) < 1e-9][0]
    return {"gamma_lock_K4": lock_row, "gamma_scan_K4": scan}


# ==============================================================================
# PART B & C: EXACT 4D LORENTZIAN PACHNER COMPLEX HESSIAN (DYNAMIC VS FROZEN)
# ==============================================================================

def build_complex_hessian_dyn_and_frozen(coords, simp_vtuples, gamma):
    """
    Build exact Lorentzian EPRL 4D simplicial complex Hessian H_bulk on [g, z, psi_int]
    and B_mat = d^2 S / (dx_bulk dA_face), computing BOTH:
      (1) Dynamic interior intertwiners (g, z, psi_int integrated out)
      (2) Frozen interior intertwiners (g, z integrated out; psi_int fixed)
    """
    K = len(simp_vtuples)
    simps = [ec.lorentz_simplex_geometry(coords[list(vt)].copy()) for vt in simp_vtuples]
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
    bdy_tri_set = set()
    for gt in bdy_tets:
        for i in range(4):
            bdy_tri_set.add(tuple(sorted(gt[j] for j in range(4) if j != i)))
    int_tris = sorted([tr for tr in tri_inc.keys() if tr not in bdy_tri_set])
    bdy_tris = sorted(list(bdy_tri_set))
    all_tris = int_tris + bdy_tris
    tri_to_idx = {tr: i for i, tr in enumerate(all_tris)}
    n_int_f = len(int_tris)
    n_bdy_f = len(bdy_tris)
    n_faces = len(all_tris)
    int_tet_idx = {gt: m for m, gt in enumerate(int_tets)}
    int_tet_face_order = [
        sorted([tuple(sorted(gt[j] for j in range(4) if j != i)) for i in range(4)])
        for gt in int_tets
    ]

    psi_int = [{} for _ in int_tets]
    for m, gt in enumerate(int_tets):
        (_, _), (v1, a1) = tet_inc[gt]
        vt1 = simp_vtuples[v1]
        for tr in int_tet_face_order[m]:
            b1 = next(
                loc for loc in range(5)
                if loc != a1 and tuple(sorted(vt1[i] for i in range(5) if i != a1 and i != loc)) == tr
            )
            psi_int[m][tr] = ec.spinor_from_n(n_list[v1][(a1, b1)])

    A_faces = np.zeros(n_faces, dtype=np.float64)
    edge_data = []
    S_regge_total = 0.0
    V4_total = sum(s["V4"] for s in simps)

    for v in range(K):
        s_v = simps[v]
        vt = simp_vtuples[v]
        for a in range(5):
            for b in range(a + 1, 5):
                tr = tuple(sorted(vt[i] for i in range(5) if i != a and i != b))
                f_idx = tri_to_idx[tr]
                j_val = s_v["A"][(a, b)]
                A_faces[f_idx] = j_val
                S_regge_total += j_val * s_v["Theta"][(a, b)]
                gt_a = tuple(sorted(vt[i] for i in range(5) if i != a))
                gt_b = tuple(sorted(vt[i] for i in range(5) if i != b))

                def make_slot_src(gt_x, loc_x, loc_other, is_slot1):
                    targ_n = n_list[v][(loc_x, loc_other)] if is_slot1 else -n_list[v][(loc_x, loc_other)]
                    if gt_x in int_tet_idx:
                        m = int_tet_idx[gt_x]
                        p_vec = psi_int[m][tr]
                        if float(np.linalg.norm(ec.bloch_vec(p_vec) - targ_n)) < 1e-10:
                            return ("int_lin", m, tr), p_vec
                        jp = ec.J_spinor(p_vec)
                        assert float(np.linalg.norm(ec.bloch_vec(jp) - targ_n)) < 1e-10
                        return ("int_anti", m, tr), jp
                    return ("bdy", ec.spinor_from_n(targ_n)), ec.spinor_from_n(targ_n)

                s1_src, s1_vec = make_slot_src(gt_a, a, b, True)
                s2_src, s2_vec = make_slot_src(gt_b, b, a, False)
                z0 = linalg.inv(g_list[v][a].conj().T) @ s1_vec
                z0 /= np.linalg.norm(z0)
                edge_data.append((v, a, b, j_val, f_idx, s1_src, s2_src, z0))

    n_int_tets = len(int_tets)
    N_g, N_z, N_psi = 24 * K, 20 * K, 8 * n_int_tets
    N_gz = N_g + N_z
    N_tot = N_gz + N_psi

    int_face_slot = [{tr: k for k, tr in enumerate(int_tet_face_order[m])} for m in range(n_int_tets)]
    H_bulk = np.zeros((N_tot, N_tot), dtype=np.complex128)
    B_mat = np.zeros((N_tot, n_faces), dtype=np.complex128)

    for ie, (v, a, b, j_val, f_idx, s1_src, s2_src, z0) in enumerate(edge_data):
        w0 = ec.J_spinor(z0)
        Za = g_list[v][a].conj().T @ z0
        Zb = g_list[v][b].conj().T @ z0
        wa = g_list[v][a].conj().T @ w0
        wb = g_list[v][b].conj().T @ w0
        s1 = psi_int[s1_src[1]][s1_src[2]] if s1_src[0] == "int_lin" else (
            ec.J_spinor(psi_int[s1_src[1]][s1_src[2]]) if s1_src[0] == "int_anti" else s1_src[1]
        )
        s2 = psi_int[s2_src[1]][s2_src[2]] if s2_src[0] == "int_lin" else (
            ec.J_spinor(psi_int[s2_src[1]][s2_src[2]]) if s2_src[0] == "int_anti" else s2_src[1]
        )
        iu_z, iv_z = N_g + 2 * ie, N_g + 2 * ie + 1

        def add_slot(tet_idx, Z, wZ, s_src, s_vec, is_linear, logN_coeff):
            c = np.vdot(s_vec, Z) if is_linear else np.vdot(Z, s_vec)
            Nval = float(np.vdot(Z, Z).real)
            zv = [(24 * v + 6 * (tet_idx - 1) + k, ec.Td_SL2C[k] @ Z, k) for k in range(6)] if tet_idx > 0 else []
            zv.extend([(iu_z, wZ, -1), (iv_z, 1j * wZ, -2)])
            sv = []
            if s_src[0] in ("int_lin", "int_anti"):
                _, m_idx, tr_key = s_src
                bs = N_gz + 8 * m_idx + 2 * int_face_slot[m_idx][tr_key]
                p0 = psi_int[m_idx][tr_key]
                if s_src[0] == "int_lin":
                    jp0 = ec.J_spinor(p0)
                    sv = [(bs, jp0), (bs + 1, +1j * jp0)]
                else:
                    sv = [(bs, -p0), (bs + 1, +1j * p0)]

            dcz = np.array([(np.vdot(s_vec, dZ) if is_linear else np.vdot(dZ, s_vec)) / c for _, dZ, _ in zv])
            dNz = np.array([(np.vdot(dZ, Z) + np.vdot(Z, dZ)) / Nval for _, dZ, _ in zv])
            for p, (ip, _, _) in enumerate(zv):
                B_mat[ip, f_idx] += 2.0 * dcz[p] + logN_coeff * dNz[p]
            for p, (ip, dZp, kp) in enumerate(zv):
                for q in range(p, len(zv)):
                    iq, dZq, kq = zv[q]
                    if kp >= 0 and kq >= 0:
                        d2Z = 0.5 * (ec.Td_SL2C[kp] @ ec.Td_SL2C[kq] + ec.Td_SL2C[kq] @ ec.Td_SL2C[kp]) @ Z
                    elif kp >= 0 and kq < 0:
                        d2Z = ec.Td_SL2C[kp] @ (wZ if kq == -1 else 1j * wZ)
                    elif kp < 0 and kq >= 0:
                        d2Z = ec.Td_SL2C[kq] @ (wZ if kp == -1 else 1j * wZ)
                    else:
                        d2Z = np.zeros(2, dtype=np.complex128)
                    d2c = (np.vdot(s_vec, d2Z) if is_linear else np.vdot(d2Z, s_vec)) / c - dcz[p] * dcz[q]
                    d2N = (np.vdot(d2Z, Z) + np.vdot(Z, d2Z) + np.vdot(dZp, dZq) + np.vdot(dZq, dZp)) / Nval - dNz[p] * dNz[q]
                    val = j_val * (2.0 * d2c + logN_coeff * d2N)
                    H_bulk[ip, iq] += val
                    if ip != iq:
                        H_bulk[iq, ip] += val
            if sv:
                dcs = np.array([(np.vdot(ds, Z) if is_linear else np.vdot(Z, ds)) / c for _, ds in sv])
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
                        val = j_val * 2.0 * ((np.vdot(dsq, dZp) if is_linear else np.vdot(dZp, dsq)) / c - dcz[p] * dcs[q])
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
        rank_H_bulk = len(S_h) - n_zero
        logabs_det_H_bulk = float(np.sum(np.log(S_h[:-n_zero])))
        H_pinv_B_dyn = (Vh_h[:-n_zero, :].conj().T) @ ((U_h[:, :-n_zero].conj().T @ B_mat) / S_h[:-n_zero, None])
    else:
        S_h = linalg.svdvals(H_bulk)
        rank_H_bulk = len(S_h)
        logabs_det_H_bulk = float(np.sum(np.log(S_h)))
        H_pinv_B_dyn = linalg.solve(H_bulk, B_mat)
    M_all_dyn = 0.5 * (B_mat.T @ H_pinv_B_dyn + (B_mat.T @ H_pinv_B_dyn).T)

    H_gz = H_bulk[:N_gz, :N_gz]
    B_gz = B_mat[:N_gz, :]
    M_all_froz = 0.5 * (B_gz.T @ linalg.solve(H_gz, B_gz) + (B_gz.T @ linalg.solve(H_gz, B_gz)).T)

    M_II_dyn = M_all_dyn[:n_int_f, :n_int_f]
    M_IB_dyn = M_all_dyn[:n_int_f, n_int_f:]
    M_BB_dyn = M_all_dyn[n_int_f:, n_int_f:]
    M_II_froz = M_all_froz[:n_int_f, :n_int_f]

    if n_int_f > 0:
        sv_II = linalg.svdvals(M_II_dyn)
        n_diff_zero = int(np.sum(sv_II < 1e-8 * max(float(sv_II[0]), 1.0)))
        rank_M_II = n_int_f - n_diff_zero
        logabs_det_M_II = float(np.sum(np.log(sv_II[:rank_M_II]))) if rank_M_II > 0 else 0.0
        if n_diff_zero == 0:
            M_eff_bdy = M_BB_dyn - M_IB_dyn.T @ linalg.solve(M_II_dyn, M_IB_dyn)
        else:
            U_i, S_i, Vh_i = linalg.svd(M_II_dyn)
            n_keep = n_int_f - n_diff_zero
            M_II_pinv_IB = (Vh_i[:n_keep, :].conj().T) @ ((U_i[:, :n_keep].conj().T @ M_IB_dyn) / S_i[:n_keep, None])
            M_eff_bdy = M_BB_dyn - M_IB_dyn.T @ M_II_pinv_IB
    else:
        sv_II = np.array([])
        n_diff_zero = 0
        rank_M_II = 0
        logabs_det_M_II = 0.0
        M_eff_bdy = M_BB_dyn.copy()
    M_eff_bdy = 0.5 * (M_eff_bdy + M_eff_bdy.T)

    M_LS_bdy = np.zeros((n_bdy_f, n_bdy_f), dtype=np.float64)
    bdy_tri_to_local = {t: i for i, t in enumerate(bdy_tris)}
    for gt in bdy_tets:
        (v, a) = tet_inc[gt][0]
        vt = simp_vtuples[v]
        K_a = np.zeros((3, 3), dtype=np.float64)
        B_a = np.zeros((3, n_bdy_f), dtype=np.float64)
        for b in range(5):
            if b == a:
                continue
            tr = tuple(sorted(vt[i] for i in range(5) if i != a and i != b))
            bi = bdy_tri_to_local[tr]
            n_v = n_list[v][(a, b)]
            j_f = simps[v]["A"][(min(a, b), max(a, b))]
            K_a += 0.5 * j_f * (np.eye(3) - np.outer(n_v, n_v))
            B_a[:, bi] += n_v
        M_LS_bdy += 0.5 * B_a.T @ linalg.inv(K_a) @ B_a

    return {
        "M_II_dyn": M_II_dyn, "M_II_froz": M_II_froz,
        "M_eff_bdy_norm": M_eff_bdy - M_LS_bdy,
        "int_tris": int_tris, "bdy_tris": bdy_tris,
        "A_int": A_faces[:n_int_f], "A_bdy": A_faces[n_int_f:],
        "S_Regge_total": S_regge_total, "V4_total": V4_total,
        "n_vertices": K, "n_int_tets": n_int_tets, "n_int_faces": n_int_f,
        "rank_H_bulk": rank_H_bulk, "logabs_det_H_bulk": logabs_det_H_bulk,
        "rank_M_II": rank_M_II, "logabs_det_M_II": logabs_det_M_II,
        "n_diff_zero_modes": n_diff_zero, "sv_II_dyn": sv_II.tolist(),
    }


def build_51_interior_jacobians(coords, int_tris, A_int):
    """
    Exact analytic 10 x 5 interior edge-to-area Jacobian J_{A,l} for the five
    interior edges (0,5)..(4,5) and ten interior triangles (i,j,5) on 5 -> 1,
    together with the 5 x 4 interior vertex-translation Jacobian J_{l,x5} and
    exact 10 x 4 diffeomorphism Jacobian J_diff = J_{A,l} @ J_{l,x5}.
    """
    J_Al = np.zeros((len(int_tris), 5), dtype=np.float64)
    for k, tr in enumerate(int_tris):
        i, j = [u for u in tr if u != 5]
        s_ij = ec.mink_dot(coords[i] - coords[j], coords[i] - coords[j])
        s_i5 = ec.mink_dot(coords[i] - coords[5], coords[i] - coords[5])
        s_j5 = ec.mink_dot(coords[j] - coords[5], coords[j] - coords[5])
        A_k = A_int[k]
        J_Al[k, i] = math.sqrt(s_i5) * (s_ij + s_j5 - s_i5) / (8.0 * A_k)
        J_Al[k, j] = math.sqrt(s_j5) * (s_ij + s_i5 - s_j5) / (8.0 * A_k)

    J_lx = np.zeros((5, 4), dtype=np.float64)
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    for i in range(5):
        dv = coords[5] - coords[i]
        l_i5 = math.sqrt(ec.mink_dot(dv, dv))
        J_lx[i, :] = (eta @ dv) / l_i5

    J_diff = J_Al @ J_lx
    return J_Al, J_lx, J_diff


def compute_pachner_oneloop_scaling(coords, simps_lhs, simps_rhs, cA_1, cB_1, gamma, has_51_zero_modes=False):
    """
    Compute one-loop Pachner scaling exponents directly from first principles by
    evaluating build_complex_hessian_dyn_and_frozen at rescaled geometry
    coords_2 = 2.0 * coords (area/spin scale Lambda = lambda^2 = 4.0):
      - det'(H_bulk) scaling exponent r_H = d ln|det' H_bulk| / d ln Lambda
      - det'(M_II)   scaling exponent e_M = d ln|det' M_II|   / d ln Lambda
      - Combined with exact EPRL vertex/edge measure factors (+10 per 4-simplex
        from the 10-face booster projection giving A_v ~ Lambda^{-12}, and +4 per
        interior tetrahedron from the 4-face Livine-Speziale coherent resolution
        giving A_e ~ Lambda^{+3/2}).
      - For 5 -> 1 (4 diffeomorphism zero modes), computes BOTH:
          (1) Un-gauge-fixed area measure: integral over d^4 A_zero ~ Lambda^{+4}
          (2) Faddeev-Popov gauge-fixed vertex translation measure: factoring out
              gauge orbit Vol(d^4 x_5) leaves Delta_FP = prod_k sigma_k(J_diff) ~ Lambda^{+2}.
    Zero hardcoded scaling literals.
    """
    lam_scale = 2.0
    Lambda = lam_scale * lam_scale  # Area / spin scale factor = 4.0
    ln_Lam = math.log(Lambda)

    cA_2 = build_complex_hessian_dyn_and_frozen(lam_scale * coords, simps_lhs, gamma)
    cB_2 = build_complex_hessian_dyn_and_frozen(lam_scale * coords, simps_rhs, gamma)

    # Extract determinant scaling exponents directly from lambda = 1 vs lambda = 2
    exp_detH_A = (cA_2["logabs_det_H_bulk"] - cA_1["logabs_det_H_bulk"]) / ln_Lam
    exp_detH_B = (cB_2["logabs_det_H_bulk"] - cB_1["logabs_det_H_bulk"]) / ln_Lam
    exp_detM_A = (cA_2["logabs_det_M_II"] - cA_1["logabs_det_M_II"]) / ln_Lam
    exp_detM_B = (cB_2["logabs_det_M_II"] - cB_1["logabs_det_M_II"]) / ln_Lam

    # Cross-check numerically extracted determinant exponents against exact ranks
    assert abs(exp_detH_A - cA_1["rank_H_bulk"]) < 1e-8
    assert abs(exp_detH_B - cB_1["rank_H_bulk"]) < 1e-8
    assert abs(exp_detM_A - (-cA_1["rank_M_II"])) < 1e-8
    assert abs(exp_detM_B - (-cB_1["rank_M_II"])) < 1e-8

    # Bulk EPRL scaling: (-1/2) * exp_detH + 10 * N_v + 4 * N_{e,int} = -12 N_v + (3/2) N_{e,int}
    p_bulk_A = -0.5 * exp_detH_A + 10.0 * cA_1["n_vertices"] + 4.0 * cA_1["n_int_tets"]
    p_bulk_B = -0.5 * exp_detH_B + 10.0 * cB_1["n_vertices"] + 4.0 * cB_1["n_int_tets"]
    assert abs(p_bulk_A - (-12.0 * cA_1["n_vertices"] + 1.5 * cA_1["n_int_tets"])) < 1e-8
    assert abs(p_bulk_B - (-12.0 * cB_1["n_vertices"] + 1.5 * cB_1["n_int_tets"])) < 1e-8

    # Interior non-zero-mode Gaussian integral scaling: (det' M_II)^{-1/2} ~ Lambda^{-(1/2) exp_detM}
    p_M_A = -0.5 * exp_detM_A
    p_M_B = -0.5 * exp_detM_B

    d_p_bulk = p_bulk_A - p_bulk_B
    d_p_M = p_M_A - p_M_B
    d_N_f = cA_1["n_int_faces"] - cB_1["n_int_faces"]

    res = {
        "rescaling_Lambda": Lambda,
        "exp_detH_LHS": exp_detH_A,
        "exp_detH_RHS": exp_detH_B,
        "exp_detM_LHS": exp_detM_A,
        "exp_detM_RHS": exp_detM_B,
        "Delta_p_bulk_Av_Ae": d_p_bulk,
        "Delta_p_M_II_nonzero": d_p_M,
        "Delta_N_int_faces": int(d_N_f),
    }

    if not has_51_zero_modes:
        dp_const = d_p_bulk + d_p_M
        dp_alpha1 = dp_const + d_N_f * 1.0
        res["Delta_p_alpha1"] = dp_alpha1
        if d_N_f != 0:
            res["alpha_star_scale_invariant"] = -dp_const / float(d_N_f)
    else:
        # 1) Un-gauge-fixed area measure: 4 zero-mode areas each scale as A ~ Lambda^1
        area_scale_exp = math.log(np.linalg.norm(cA_2["A_int"]) / np.linalg.norm(cA_1["A_int"])) / ln_Lam
        p_zero_area = float(cA_1["n_diff_zero_modes"]) * area_scale_exp
        dp_const_area = d_p_bulk + d_p_M + p_zero_area
        dp_alpha1_area = dp_const_area + d_N_f * 1.0
        alpha_star_area = -dp_const_area / float(d_N_f)

        # 2) Faddeev-Popov gauge-fixed vertex translation measure:
        #    d^4 A_zero = Delta_FP d^4 x_5, where Delta_FP = sqrt(det(J_diff^T J_diff)) = prod sigma_k(J_diff)
        _, _, J_diff_1 = build_51_interior_jacobians(coords, cA_1["int_tris"], cA_1["A_int"])
        _, _, J_diff_2 = build_51_interior_jacobians(lam_scale * coords, cA_2["int_tris"], cA_2["A_int"])
        det_fp_1 = float(np.prod(linalg.svdvals(J_diff_1)))
        det_fp_2 = float(np.prod(linalg.svdvals(J_diff_2)))
        p_zero_fp = math.log(det_fp_2 / det_fp_1) / ln_Lam
        dp_const_fp = d_p_bulk + d_p_M + p_zero_fp
        dp_alpha1_fp = dp_const_fp + d_N_f * 1.0
        alpha_star_fp = -dp_const_fp / float(d_N_f)

        res.update({
            "p_zero_ungaugefixed_area": p_zero_area,
            "Delta_p_alpha1": dp_alpha1_area,
            "alpha_star_scale_invariant": alpha_star_area,
            "Delta_p_alpha1_ungaugefixed_area": dp_alpha1_area,
            "alpha_star_ungaugefixed_area": alpha_star_area,
            "p_zero_FP_gaugefixed_vertex": p_zero_fp,
            "Delta_p_alpha1_FP_gaugefixed": dp_alpha1_fp,
            "alpha_star_FP_gaugefixed": alpha_star_fp,
        })
    return res


def part_b_and_c_pachner_and_masslessness():
    print("\n[Part B] Exact 4D Lorentzian Pachner Moves (3 <-> 3, 4 -> 2, 5 -> 1):")

    # 1. 3 <-> 3
    V_33 = np.array([
        [ 0.08, -0.65,  0.86,  0.40],
        [-0.03,  1.29,  1.44, -1.37],
        [-0.05, -0.64, -2.30,  0.97],
        [-0.06, -0.17,  0.14, -1.06],
        [ 0.09, -0.49,  1.46, -1.45],
        [-0.03,  0.66, -1.60,  2.51],
    ], dtype=np.float64)
    simps_33A = [(0, 1, 2, 4, 5), (0, 1, 2, 3, 5), (0, 1, 2, 3, 4)]
    simps_33B = [(1, 2, 3, 4, 5), (0, 2, 3, 4, 5), (0, 1, 3, 4, 5)]
    c3A = build_complex_hessian_dyn_and_frozen(V_33, simps_33A, GAMMA_LOCK)
    c3B = build_complex_hessian_dyn_and_frozen(V_33, simps_33B, GAMMA_LOCK)
    S_diff_33 = abs(c3A["S_Regge_total"] - c3B["S_Regge_total"])
    assert S_diff_33 < 1e-12
    sc_33 = compute_pachner_oneloop_scaling(V_33, simps_33A, simps_33B, c3A, c3B, GAMMA_LOCK)

    # 2. 4 -> 2
    V_42 = np.array([
        [-0.041,  1.00,  1.00,  1.00],
        [-0.038,  1.00, -1.00, -1.00],
        [-0.008, -1.00,  1.00, -1.00],
        [ 0.087, -1.00, -1.00,  1.00],
        [-0.075,  0.38, -0.25, -0.47],
        [ 0.075, -0.38,  0.25,  0.47],
    ], dtype=np.float64)
    simps_42A = [(1, 2, 3, 4, 5), (0, 2, 3, 4, 5), (0, 1, 3, 4, 5), (0, 1, 2, 4, 5)]
    simps_42B = [(0, 1, 2, 3, 4), (0, 1, 2, 3, 5)]
    c4A = build_complex_hessian_dyn_and_frozen(V_42, simps_42A, GAMMA_LOCK)
    c2B = build_complex_hessian_dyn_and_frozen(V_42, simps_42B, GAMMA_LOCK)
    S_diff_42 = abs(c4A["S_Regge_total"] - c2B["S_Regge_total"])
    assert S_diff_42 < 1e-12
    im_diff_42 = float(np.linalg.norm(c4A["M_eff_bdy_norm"].imag - c2B["M_eff_bdy_norm"].imag) / np.linalg.norm(c2B["M_eff_bdy_norm"].imag))
    sc_42 = compute_pachner_oneloop_scaling(V_42, simps_42A, simps_42B, c4A, c2B, GAMMA_LOCK)

    # 3. 5 -> 1
    V0_51 = np.array([
        [ 0.138, -1.40,  0.32, -1.43],
        [ 0.073,  1.26, -0.99, -0.67],
        [ 0.071, -0.18,  1.01, -1.32],
        [-0.046, -0.96,  0.34, -0.20],
        [ 0.081, -0.75,  1.31,  1.34],
    ], dtype=np.float64)
    w_51 = np.array([0.16, 0.24, 0.18, 0.22, 0.20], dtype=np.float64)
    V_51 = np.vstack([V0_51, (w_51 @ V0_51)[None, :]])
    simps_51A = [(1, 2, 3, 4, 5), (0, 2, 3, 4, 5), (0, 1, 3, 4, 5), (0, 1, 2, 4, 5), (0, 1, 2, 3, 5)]
    simps_51B = [(0, 1, 2, 3, 4)]
    c5A = build_complex_hessian_dyn_and_frozen(V_51, simps_51A, GAMMA_LOCK)
    c1B = build_complex_hessian_dyn_and_frozen(V_51, simps_51B, GAMMA_LOCK)
    S_diff_51 = abs(c5A["S_Regge_total"] - c1B["S_Regge_total"])
    assert S_diff_51 < 1e-12 and c5A["n_diff_zero_modes"] == 4
    im_diff_51 = float(np.linalg.norm(c5A["M_eff_bdy_norm"].imag - c1B["M_eff_bdy_norm"].imag) / np.linalg.norm(c1B["M_eff_bdy_norm"].imag))
    sc_51 = compute_pachner_oneloop_scaling(V_51, simps_51A, simps_51B, c5A, c1B, GAMMA_LOCK, has_51_zero_modes=True)

    pachner_res = {
        "3_to_3": {
            "S_Regge_diff": S_diff_33,
            **sc_33,
        },
        "4_to_2": {
            "S_Regge_diff": S_diff_42,
            "Im_M_eff_rel_diff": im_diff_42,
            **sc_42,
        },
        "5_to_1": {
            "S_Regge_diff": S_diff_51,
            "Im_M_eff_rel_diff": im_diff_51,
            "n_diff_zero_modes": c5A["n_diff_zero_modes"],
            "sigma_6_zero_mode": float(c5A["sv_II_dyn"][6]),
            **sc_51,
        },
    }
    print(f"  3 <-> 3: |Delta S_Regge| = {S_diff_33:.2e}, Delta p(1) = {sc_33['Delta_p_alpha1']:+.4f}")
    print(f"  4 -> 2 : |Delta S_Regge| = {S_diff_42:.2e}, Im M_eff rel diff = {im_diff_42:.4f}, Delta p(1) = {sc_42['Delta_p_alpha1']:+.4f}, alpha* = {sc_42['alpha_star_scale_invariant']:.4f}")
    print(
        f"  5 -> 1 : |Delta S_Regge| = {S_diff_51:.2e}, 4 diff zero modes (sigma_6 = {c5A['sv_II_dyn'][6]:.2e}), "
        f"area Delta p(1) = {sc_51['Delta_p_alpha1_ungaugefixed_area']:+.4f} (alpha* = {sc_51['alpha_star_ungaugefixed_area']:.4f}) | "
        f"FP Delta p(1) = {sc_51['Delta_p_alpha1_FP_gaugefixed']:+.4f} (alpha* = {sc_51['alpha_star_FP_gaugefixed']:.4f})"
    )

    # ------------------------------------------------------------------
    # PART C1: 4 -> 2 Physical Interior Metric Mode (Frozen vs Dynamic)
    # ------------------------------------------------------------------
    print("\n[Part C] Exact Graviton Masslessness Audit:")
    s45 = ec.mink_dot(V_42[5] - V_42[4], V_42[5] - V_42[4])
    v_metric_42 = np.zeros(4, dtype=np.float64)
    for k, tr in enumerate(c4A["int_tris"]):
        i_v = [u for u in tr if u not in (4, 5)][0]
        si4 = ec.mink_dot(V_42[4] - V_42[i_v], V_42[4] - V_42[i_v])
        si5 = ec.mink_dot(V_42[5] - V_42[i_v], V_42[5] - V_42[i_v])
        v_metric_42[k] = (si4 + si5 - s45) / (16.0 * c4A["A_int"][k])
    v_metric_42 /= np.linalg.norm(v_metric_42)
    Q_42, _ = linalg.qr(v_metric_42[:, None], mode="full")
    V_nonmet_42 = Q_42[:, 1:]

    m_dyn_met = complex(v_metric_42 @ c4A["M_II_dyn"] @ v_metric_42)
    m_froz_met = complex(v_metric_42 @ c4A["M_II_froz"] @ v_metric_42)
    re_dyn_nm42 = np.linalg.eigvalsh((V_nonmet_42.T @ c4A["M_II_dyn"] @ V_nonmet_42).real)
    re_froz_nm42 = np.linalg.eigvalsh((V_nonmet_42.T @ c4A["M_II_froz"] @ V_nonmet_42).real)
    supp_ratio = float(m_froz_met.real / max(abs(m_dyn_met.real), 1e-16))
    assert abs(m_dyn_met.real) < 1e-10 and m_froz_met.real > 100.0
    print(f"  [C1] 4 -> 2 physical interior mode:")
    print(f"       Frozen  normals: Re M = {m_froz_met.real:+.6f}, Im M = {m_froz_met.imag:+.6f}")
    print(f"       Dynamic normals: Re M = {m_dyn_met.real:+.3e}, Im M = {m_dyn_met.imag:+.6f} ({supp_ratio:.2e}x suppression)")

    # ------------------------------------------------------------------
    # PART C2: 5 -> 1 Exact 4 + 1 + 5 Interior Mode Decomposition
    #   - 4D exact 4D diffeomorphism modes (im J_diff subset im J_{A,l})
    #   - 1D physical curved metric/breathing mode (im J_{A,l} perp im J_diff)
    #   - 5D genuine non-metric shape-mismatch complement ((im J_{A,l})^perp)
    # ------------------------------------------------------------------
    J_Al_51, _, J_diff = build_51_interior_jacobians(V_51, c5A["int_tris"], c5A["A_int"])
    V_diff, _ = linalg.qr(J_diff, mode="economic")  # 10 x 4 orthonormal basis of 4D diffeo subspace
    J_met_rem = J_Al_51 - V_diff @ (V_diff.T @ J_Al_51)
    U_met, S_met, _ = linalg.svd(J_met_rem)
    assert S_met[0] > 1.0 and S_met[1] < 1e-13  # exact 1D metric complement inside 5D im(J_{A,l})
    v_met_51 = U_met[:, 0]                      # 10-vector: 1D physical curved metric/breathing mode
    V_metric_5D = np.hstack([V_diff, v_met_51[:, None]])
    Q_51, _ = linalg.qr(V_metric_5D, mode="full")
    V_nonmet_5D = Q_51[:, 5:]                   # 10 x 5 orthonormal basis of 5D non-metric subspace

    sv_51_dyn = linalg.svdvals(c5A["M_II_dyn"])
    sv_51_froz = linalg.svdvals(c5A["M_II_froz"])
    re_diff_dyn = np.linalg.eigvalsh((V_diff.T @ c5A["M_II_dyn"] @ V_diff).real)
    re_diff_froz = np.linalg.eigvalsh((V_diff.T @ c5A["M_II_froz"] @ V_diff).real)
    im_diff_dyn = np.linalg.eigvalsh((V_diff.T @ c5A["M_II_dyn"] @ V_diff).imag)
    m51_met_dyn = complex(v_met_51 @ c5A["M_II_dyn"] @ v_met_51)
    m51_met_froz = complex(v_met_51 @ c5A["M_II_froz"] @ v_met_51)
    re_nm5_dyn51 = np.linalg.eigvalsh((V_nonmet_5D.T @ c5A["M_II_dyn"] @ V_nonmet_5D).real)
    re_nm5_froz51 = np.linalg.eigvalsh((V_nonmet_5D.T @ c5A["M_II_froz"] @ V_nonmet_5D).real)
    assert float(np.max(np.abs(re_diff_dyn))) < 1e-10 and float(np.min(re_diff_froz)) > 1.0
    assert abs(m51_met_dyn.real) < 1e-10 and abs(m51_met_dyn.imag) > 10.0 and m51_met_froz.real > 40.0
    assert float(np.min(re_nm5_dyn51)) > 0.03
    print(f"  [C2] 5 -> 1 exact 4 + 1 + 5 decomposition:")
    print(f"       4D Diffeo  Re M (frozen)  : {[round(float(x), 4) for x in re_diff_froz]}")
    print(f"       4D Diffeo  Re M (dynamic) : {[float(f'{x:.2e}') for x in re_diff_dyn]}")
    print(f"       1D Metric  M    (frozen)  : Re = {m51_met_froz.real:+.4f}, Im = {m51_met_froz.imag:+.4f}")
    print(f"       1D Metric  M    (dynamic) : Re = {m51_met_dyn.real:+.3e}, Im = {m51_met_dyn.imag:+.4f}")
    print(f"       5D Non-Met Re M (dynamic) : {[round(float(x), 5) for x in re_nm5_dyn51]}")

    # ------------------------------------------------------------------
    # PART C3: 1D Block-Decimation RG Doubling (L = 1 -> 64)
    # ------------------------------------------------------------------
    V0, geom = ec.build_benchmark_simplex()
    l0 = np.array([math.sqrt(ec.mink_dot(V0[j] - V0[i], V0[j] - V0[i])) for i, j in ec.EDGES_V], dtype=np.float64)
    J_Al, _ = ec.analytic_area_derivatives(l0)
    J_Thl = ec.analytic_theta_jacobian(l0)
    M_Regge = 0.5 * (J_Thl @ linalg.inv(J_Al) + (J_Thl @ linalg.inv(J_Al)).T)
    xi_b, z_plus, _ = ec.build_canonical_regge_spinors(geom)
    _, _, H44, _, _, HxB, _ = ec.exact_114_eprl_hessian(geom, xi_b, geom["g_plus"], z_plus, GAMMA_LOCK)
    Hxj = HxB[:, :10]
    M_nf = Hxj.T @ linalg.solve(H44, Hxj) - ec.compute_ls_intertwiner_norm_hessian(geom)

    k_regge = float(GAMMA_LOCK * (ec.P_SPIN2.T @ M_Regge @ ec.P_SPIN2)[0, 0])
    k_frozen_local = float((ec.P_SPIN2.T @ M_nf.real @ ec.P_SPIN2)[0, 0])
    # Exact dynamic relaxation factor from K=4 ring (alpha_R_dyn / alpha_R_frz)
    info_k4 = analyze_curved_K_ring(4, eps_target=0.20, gamma=GAMMA_LOCK)
    relax_fac = float(info_k4["alpha_sharp_dyn"].real / info_k4["alpha_sharp_frz"].real)
    k_frozen_scaled = k_frozen_local * relax_fac

    def rg_doubling_chain(k_deriv_real, k_local_mass, n_steps=6):
        a = complex(k_deriv_real + k_local_mass, -k_regge)
        b = complex(-k_deriv_real, +k_regge)
        out = []
        for step in range(n_steps + 1):
            L = 1 << step
            out.append({"L": L, "abs_G_eff_over_G0": float(abs(-L * b) / k_regge), "Re_local_a_plus_b": float((a + b).real)})
            a_new = a - (b * b) / (2.0 * a)
            b_new = -(b * b) / (2.0 * a)
            a, b = a_new, b_new
        return out

    rg_frozen_raw = rg_doubling_chain(0.0, k_frozen_local)
    rg_frozen_scaled = rg_doubling_chain(0.0, k_frozen_scaled)
    rg_gauge_inv_pure = rg_doubling_chain(0.0, 0.0)
    rg_gauge_inv_deriv = rg_doubling_chain(0.0823136554 * k_regge, 0.0)

    def extract_xi(chain):
        for idx in range(1, len(chain)):
            g0 = chain[idx - 1]["abs_G_eff_over_G0"] / chain[idx - 1]["L"]
            g1 = chain[idx]["abs_G_eff_over_G0"] / chain[idx]["L"]
            if 1e-100 < g1 < 0.1 * g0:
                return float((chain[idx]["L"] - chain[idx - 1]["L"]) / math.log(g0 / g1))
        return float("inf")

    xi_raw = extract_xi(rg_frozen_raw)
    xi_scaled = extract_xi(rg_frozen_scaled)
    assert abs(rg_gauge_inv_pure[-1]["abs_G_eff_over_G0"] - 1.0) < 1e-13
    assert abs(rg_gauge_inv_deriv[-1]["abs_G_eff_over_G0"] - math.hypot(1.0, 0.0823136554)) < 1e-11
    print(f"  [C3] 1D RG doubling (L = 1 -> 64) at k_Regge = {k_regge:.5f}:")
    print(f"       Frozen raw    (k_S = {k_frozen_local:.5f}): xi = {xi_raw:.3f} blocks, |G(64)/G0| = {rg_frozen_raw[-1]['abs_G_eff_over_G0']:.2e}")
    print(f"       Frozen scaled (k_S = {k_frozen_scaled:.5f}): xi = {xi_scaled:.3f} blocks, |G(64)/G0| = {rg_frozen_scaled[-1]['abs_G_eff_over_G0']:.2e}")
    print(f"       Dynamic pure  (k_S = 0)      : xi = inf, |G(64)/G0| = {rg_gauge_inv_pure[-1]['abs_G_eff_over_G0']:.12f}")
    print(f"       Dynamic deriv (0.0823 k_R)   : xi = inf, |G(64)/G0| = {rg_gauge_inv_deriv[-1]['abs_G_eff_over_G0']:.6f}")

    masslessness_res = {
        "pachner_42": {
            "metric_mode_frozen": {"Re": m_froz_met.real, "Im": m_froz_met.imag},
            "metric_mode_dynamic": {"Re": m_dyn_met.real, "Im": m_dyn_met.imag},
            "Re_suppression_ratio": supp_ratio,
            "non_metric_3D_Re_eigs_frozen": [float(x) for x in re_froz_nm42],
            "non_metric_3D_Re_eigs_dynamic": [float(x) for x in re_dyn_nm42],
        },
        "pachner_51": {
            "diff_4D_Re_eigs_frozen": [float(x) for x in re_diff_froz],
            "diff_4D_Re_eigs_dynamic": [float(x) for x in re_diff_dyn],
            "diff_4D_Im_eigs_dynamic": [float(x) for x in im_diff_dyn],
            "metric_1D_mode_frozen": {"Re": m51_met_froz.real, "Im": m51_met_froz.imag},
            "metric_1D_mode_dynamic": {"Re": m51_met_dyn.real, "Im": m51_met_dyn.imag},
            "metric_1D_Re_suppression_ratio": float(m51_met_froz.real / max(abs(m51_met_dyn.real), 1e-16)),
            "smallest_4_sv_frozen": [float(x) for x in sv_51_froz[-4:]],
            "smallest_4_sv_dynamic": [float(x) for x in sv_51_dyn[-4:]],
            "non_metric_5D_Re_eigs_frozen": [float(x) for x in re_nm5_froz51],
            "non_metric_5D_Re_eigs_dynamic": [float(x) for x in re_nm5_dyn51],
        },
        "rg_doubling": {
            "k_regge_spin2": k_regge,
            "k_frozen_local": k_frozen_local,
            "k_frozen_scaled": k_frozen_scaled,
            "relax_factor_k4": relax_fac,
            "xi_frozen_raw_blocks": xi_raw,
            "xi_frozen_scaled_blocks": xi_scaled,
            "rg_frozen_raw": rg_frozen_raw,
            "rg_frozen_scaled": rg_frozen_scaled,
            "rg_gauge_inv_pure": rg_gauge_inv_pure,
            "rg_gauge_inv_deriv": rg_gauge_inv_deriv,
        },
    }
    return pachner_res, masslessness_res


def main():
    t0 = time.time()
    print("=" * 88)
    print("SCRIPT 04: FLATNESS ESCAPE, 4D LORENTZIAN PACHNER MOVES, & GRAVITON MASSLESSNESS")
    print("=" * 88)

    ra = part_a_flatness_escape()
    rb, rc = part_b_and_c_pachner_and_masslessness()

    out = {
        "script": "04_graviton_masslessness_and_pachner",
        "elapsed_s": time.time() - t0,
        "part_a_flatness_escape": ra,
        "part_b_exact_4d_pachner": rb,
        "part_c_graviton_masslessness": rc,
    }
    out_path = os.path.join(HERE, "04_graviton_masslessness_and_pachner_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path} ({out['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
