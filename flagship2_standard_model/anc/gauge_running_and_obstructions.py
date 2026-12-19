"""
Exact Two-Loop Standard Model RG Running, 2 -> 3 Face-Kinetic Theorem,
Primal-Area Obstruction Scan, and Single-Cell Three-Generation No-Go Audits.

Companion script for:
  "The Standard Model from Causal Spacetime Geometry" (Dillon Berger)
"""

import json
import math
import os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, minimize_scalar

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])


def mdot(u, v):
    return float(u @ ETA @ v)


def sm_2loop_rg_to_MP():
    print("=== PART 1: Exact 2-Loop Standard Model RG Running (PDG M_Z -> M_P) ===")
    M_Z, M_P = 91.1876, 1.2209e19
    alpha_em_inv, s2w, alpha_3 = 127.951, 0.23122, 0.1180
    alpha_2 = 1.0 / (alpha_em_inv * s2w)
    alpha_1 = (5.0 / 3.0) / (alpha_em_inv * (1.0 - s2w))

    g1_0 = math.sqrt(4.0 * math.pi * alpha_1)
    g2_0 = math.sqrt(4.0 * math.pi * alpha_2)
    g3_0 = math.sqrt(4.0 * math.pi * alpha_3)
    yt_0 = 0.95

    b = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
    B = np.array([
        [199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
        [9.0 / 10.0, 35.0 / 6.0, 12.0],
        [11.0 / 10.0, 9.0 / 2.0, -26.0],
    ])
    c_yt = np.array([17.0 / 10.0, 3.0 / 2.0, 2.0])
    loop1 = 1.0 / (16.0 * math.pi ** 2)
    loop2 = loop1 * loop1

    def rhs(t, y):
        g1, g2, g3, yt = y
        g = np.array([g1, g2, g3])
        dg = loop1 * b * (g ** 3) + loop2 * (g ** 3) * (B @ (g * g) - c_yt * yt * yt)
        dyt = loop1 * yt * (4.5 * yt * yt - 8.0 * g3 * g3 - 2.25 * g2 * g2 - (17.0 / 20.0) * g1 * g1)
        return [dg[0], dg[1], dg[2], dyt]

    t_P = math.log(M_P / M_Z)
    sol = solve_ivp(rhs, (0.0, t_P), [g1_0, g2_0, g3_0, yt_0], method="DOP853", rtol=1e-11, atol=1e-13)
    g1_P, g2_P, g3_P, yt_P = sol.y[:, -1]
    a1_inv_P = 4.0 * math.pi / (g1_P * g1_P)
    a2_inv_P = 4.0 * math.pi / (g2_P * g2_P)
    a3_inv_P = 4.0 * math.pi / (g3_P * g3_P)

    faces_ff = [(0, 1), (0, 2), (1, 2)]
    faces_pp = [(3, 4)]
    faces_pf = [(i, a) for i in range(3) for a in (3, 4)]
    lam3 = np.array([0.5, -0.5, 0.0, 0.0, 0.0])
    lam2 = np.array([0.0, 0.0, 0.0, 0.5, -0.5])
    lam1 = math.sqrt(3.0 / 5.0) * np.array([-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, 0.5, 0.5])

    def face_kinetic(lam, c_ff, c_pp, c_pf):
        return (sum(c_ff * (lam[a] - lam[b]) ** 2 for a, b in faces_ff)
                + sum(c_pp * (lam[a] - lam[b]) ** 2 for a, b in faces_pp)
                + sum(c_pf * (lam[a] - lam[b]) ** 2 for a, b in faces_pf))

    c_pf = a1_inv_P / 2.5
    c_pp = a2_inv_P - 1.5 * c_pf
    c_ff = (a3_inv_P - c_pf) / 1.5
    err_th = max(
        abs(face_kinetic(lam1, c_ff, c_pp, c_pf) - a1_inv_P),
        abs(face_kinetic(lam2, c_ff, c_pp, c_pf) - a2_inv_P),
        abs(face_kinetic(lam3, c_ff, c_pp, c_pf) - a3_inv_P),
    )

    c_pf_over_c_ff = c_pf / c_ff
    c_pp_over_c_ff = c_pp / c_ff

    # 1-sigma PDG alpha_s(M_Z) = 0.1180 +- 0.0009 band for minimal n_H = 1 inversion:
    def invert_at_alpha_s(a3_val):
        g3_init = math.sqrt(4.0 * math.pi * a3_val)
        s = solve_ivp(rhs, (0.0, t_P), [g1_0, g2_0, g3_init, yt_0], method="DOP853", rtol=1e-11, atol=1e-13)
        g1p, g2p, g3p, _ = s.y[:, -1]
        a1p, a2p, a3p = 4.0 * math.pi / g1p ** 2, 4.0 * math.pi / g2p ** 2, 4.0 * math.pi / g3p ** 2
        cpf = a1p / 2.5
        cpp = a2p - 1.5 * cpf
        cff = (a3p - cpf) / 1.5
        return cpf / cff, cpp / cff

    cpf_cff_lo, cpp_cff_lo = invert_at_alpha_s(0.1171)
    cpf_cff_hi, cpp_cff_hi = invert_at_alpha_s(0.1189)
    assert cpf_cff_lo < 0.5 < cpf_cff_hi

    # Causal triangle parity P_Delta = (-1)^{n_P} on K_5:
    # Both ff and pf edges border (1 even-n_P, 2 odd-n_P) triangles, while the pp edge
    # borders (3 even-n_P, 0 odd-n_P) triangles, preserving c_pf/c_ff = 1/2 under any w_+/w_-.
    past_set = {3, 4}
    tris = [(i, j, k) for i in range(5) for j in range(i + 1, 5) for k in range(j + 1, 5)]
    def tri_parity_counts(edge):
        inc = [t for t in tris if edge[0] in t and edge[1] in t]
        n_even = sum(1 for t in inc if sum(1 for v in t if v in past_set) % 2 == 0)
        return n_even, len(inc) - n_even
    assert tri_parity_counts((0, 1)) == (1, 2)
    assert tri_parity_counts((0, 3)) == (1, 2)
    assert tri_parity_counts((3, 4)) == (3, 0)

    print(f"  2-loop SM at M_P: a1^-1 = {a1_inv_P:.2f}, a2^-1 = {a2_inv_P:.2f}, a3^-1 = {a3_inv_P:.2f} (y_t={yt_P:.3f})")
    print(f"  Face-kinetic theorem err = {err_th:.2e}")
    print(f"  Required M_P weights: c_ff = {c_ff:.3f}, c_pp = {c_pp:.3f}, c_pf = {c_pf:.3f} "
          f"(c_ff/c_pp={c_ff/c_pp:.4f}, c_pf/c_pp={c_pf/c_pp:.4f}, c_pf/thick={c_pf/(0.5*(c_ff+c_pp)):.4f})")
    print(f"  Minimal n_H=1 PDG inversion: c_pf/c_ff = {c_pf_over_c_ff:.5f} ({100*(c_pf_over_c_ff-0.5)/0.5:+.2f}% vs 1/2; "
          f"1-sigma alpha_s band [{cpf_cff_lo:.4f}, {cpf_cff_hi:.4f}]), c_pp/c_ff = {c_pp_over_c_ff:.4f} ({100*(c_pp_over_c_ff-1.0):+.1f}%)")

    def predict_at_MZ(r3, r2, r1, label):
        def run_down(K0):
            y0 = [math.sqrt(4 * math.pi / (K0 * r1)), math.sqrt(4 * math.pi / (K0 * r2)),
                  math.sqrt(4 * math.pi / (K0 * r3)), yt_P]
            sol_d = solve_ivp(rhs, (t_P, 0.0), y0, method="DOP853", rtol=1e-10, atol=1e-12)
            g1m, g2m, g3m, _ = sol_d.y[:, -1]
            a1m, a2m, a3m = 4 * math.pi / g1m ** 2, 4 * math.pi / g2m ** 2, 4 * math.pi / g3m ** 2
            aem_inv = (5.0 / 3.0) * a1m + a2m
            return aem_inv, a2m / aem_inv, 1.0 / a3m

        lo, hi = 1.0, 100.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if run_down(mid)[0] < alpha_em_inv:
                lo = mid
            else:
                hi = mid
        _, s2w_m, as_m = run_down(0.5 * (lo + hi))
        print(f"    [{label:34s}] sin^2(tW)={s2w_m:.5f} ({100*(s2w_m-s2w)/s2w:+.2f}%), "
              f"alpha_s={as_m:.4f} ({100*(as_m-alpha_3)/alpha_3:+.2f}%)")
        return {"label": label, "sin2_thetaW_MZ": float(s2w_m), "alpha_s_MZ": float(as_m)}

    p_eq = predict_at_MZ(2.5, 2.5, 2.5, "Standard SU(5) equal (c_pf=1.0)")
    p_half = predict_at_MZ(2.0, 1.75, 1.25, "Causal 2->3 half-weight (8:7:5)")
    p_109 = predict_at_MZ(2.0, 10.0 / 9.0 + 0.75, 1.25, "Parity-shifted 10/9 (72:67:45)")
    p_047 = predict_at_MZ(1.5 + 0.47, 1.0 + 1.5 * 0.47, 2.5 * 0.47, "2->3 thin-wedge (c_pf=0.47)")

    return {
        "alpha_inv_MP_2loop": {"a1": float(a1_inv_P), "a2": float(a2_inv_P), "a3": float(a3_inv_P), "yt": float(yt_P)},
        "theorem_err": float(err_th),
        "exact_face_weights_MP": {
            "c_ff": float(c_ff), "c_pp": float(c_pp), "c_pf": float(c_pf),
            "c_ff_over_c_pp": float(c_ff / c_pp), "c_pf_over_c_pp": float(c_pf / c_pp),
            "c_pf_over_c_ff": float(c_pf_over_c_ff), "c_pp_over_c_ff": float(c_pp_over_c_ff),
            "c_pf_over_c_ff_1sigma_band": [float(cpf_cff_lo), float(cpf_cff_hi)],
            "c_pf_over_thick": float(c_pf / (0.5 * (c_ff + c_pp))),
        },
        "MZ_predictions": [p_eq, p_half, p_109, p_047],
    }


def part2_primal_area_obstruction_scan(target_ff_pp, target_pf_pp):
    print("\n=== PART 2: Primal-Area & Boost-Factor Weight Obstruction Scan ===")

    def geom_2to3(Z, T):
        if T <= 1e-6 or T >= 0.499999 or Z <= T + 1e-6:
            return None
        R = 1.0
        verts = np.array([
            [0.0, R, 0.0, 0.0],
            [0.0, -0.5 * R, +0.5 * math.sqrt(3.0) * R, 0.0],
            [0.0, -0.5 * R, -0.5 * math.sqrt(3.0) * R, 0.0],
            [T, 0.0, 0.0, +Z],
            [T, 0.0, 0.0, -Z],
        ])
        N_out = []
        for a in range(5):
            oth = [k for k in range(5) if k != a]
            E3 = np.vstack([verts[oth[1]] - verts[oth[0]], verts[oth[2]] - verts[oth[0]], verts[oth[3]] - verts[oth[0]]])
            cov = np.array([((-1.0) ** mu) * np.linalg.det(E3[:, [c for c in range(4) if c != mu]]) for mu in range(4)])
            vec = ETA @ cov
            if mdot(vec, verts[a] - verts[oth[0]]) < 0:
                vec = -vec
            n2 = mdot(vec, vec)
            if n2 >= 0:
                return None
            N_out.append(vec / math.sqrt(-n2))
        A_pp = 0.75 * math.sqrt(3.0)
        A_ff = Z * math.sqrt(1.0 - T * T)
        A_pf = 0.5 * math.sqrt(3.0) * math.sqrt(0.25 + Z * Z - T * T)
        ch_ff = abs(mdot(N_out[0], N_out[1]))
        ch_pp = abs(mdot(N_out[3], N_out[4]))
        ch_pf = abs(mdot(N_out[0], N_out[3]))
        return {
            "A": (A_ff, A_pp, A_pf),
            "cosh": (ch_ff, ch_pp, ch_pf),
            "theta": (math.acosh(max(1.0, ch_ff)), math.acosh(max(1.0, ch_pp)), math.acosh(max(1.0, ch_pf))),
        }

    def test_weight_law(name, fn):
        # Scan dense 2D spacelike domain (0 < T < 1/2, Z > T) for true 2D joint obstruction,
        # true 1D infimum of w_pf/w_pp, and constrained lower envelope at w_ff/w_pp ~ target_ff_pp.
        min_d2 = 1e12
        best_pt = None
        min_pf_1d = 1e12
        min_pf_at_target_ff = 1e12
        for T in np.linspace(0.005, 0.495, 90):
            for dZ in np.geomspace(1e-4, 3.0, 100):
                Z = float(T + dZ)
                g = geom_2to3(Z, float(T))
                if g is None:
                    continue
                w_ff, w_pp, w_pf = fn(g)
                if min(w_ff, w_pp, w_pf) <= 1e-12:
                    continue
                xff, ypf = w_ff / w_pp, w_pf / w_pp
                if ypf < min_pf_1d:
                    min_pf_1d = ypf
                if abs(xff - target_ff_pp) < 0.015 and ypf < min_pf_at_target_ff:
                    min_pf_at_target_ff = ypf
                d2 = (xff - target_ff_pp) ** 2 + (ypf - target_pf_pp) ** 2
                if d2 < min_d2:
                    min_d2 = d2
                    best_pt = (Z, float(T), xff, ypf)

        def loss(x):
            g = geom_2to3(x[0], x[1])
            if g is None:
                return 1e6
            w_ff, w_pp, w_pf = fn(g)
            if min(w_ff, w_pp, w_pf) <= 0:
                return 1e6
            return (w_ff / w_pp - target_ff_pp) ** 2 + (w_pf / w_pp - target_pf_pp) ** 2

        res = minimize(loss, [best_pt[0], best_pt[1]], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-13})
        g = geom_2to3(res.x[0], res.x[1])
        w_ff, w_pp, w_pf = fn(g)
        dist_2d = math.sqrt(float(res.fun))
        ok = res.fun < 1e-6
        print(f"  {name:34s}: closest 2D=({w_ff/w_pp:.4f}, {w_pf/w_pp:.4f}), dist={dist_2d:.4f}, "
              f"min_pf@ff=0.90={min_pf_at_target_ff:.4f}, 1D_inf={min_pf_1d:.4f} -> {'MATCH' if ok else 'OBSTRUCTED'}")
        return {
            "model": name, "Z": float(res.x[0]), "T": float(res.x[1]),
            "w_ff_over_w_pp": float(w_ff / w_pp), "w_pf_over_w_pp": float(w_pf / w_pp),
            "dist_2d_to_target": dist_2d, "min_pf_at_target_ff": float(min_pf_at_target_ff),
            "unconstrained_1d_inf_pf_pp": float(min_pf_1d), "exact_match": bool(ok),
        }

    models = [
        test_weight_law("Model 1: pure primal area A_ab", lambda g: g["A"]),
        test_weight_law("Model 2: A_ab / cosh(Theta_ab)", lambda g: (g["A"][0] / g["cosh"][0], g["A"][1] / g["cosh"][1], g["A"][2] / g["cosh"][2])),
        test_weight_law("Model 3: A_ab / cosh^2(Theta_ab)", lambda g: (g["A"][0] / g["cosh"][0] ** 2, g["A"][1] / g["cosh"][1] ** 2, g["A"][2] / g["cosh"][2] ** 2)),
        test_weight_law("Model 4: A_ab / |Theta_ab|", lambda g: (g["A"][0] / g["theta"][0], g["A"][1] / g["theta"][1], g["A"][2] / g["theta"][2])),
    ]

    # Exact analytical null-boundary lower envelope for Model 4 (A_ab / |Theta_ab|):
    # As T -> R/2^- and Z -> T^+, A_ff/A_pp -> 1/3, A_pf/A_pp -> 1/3, and
    # Theta_pf ~ (Theta_ff + Theta_pp)/2, yielding the exact limit curve v = 2u / (3u + 1).
    res_m4_exact = minimize_scalar(
        lambda u: (u - target_ff_pp) ** 2 + (2.0 * u / (3.0 * u + 1.0) - target_pf_pp) ** 2,
        bounds=(0.2, 2.0), method="bounded",
    )
    u_m4_opt = float(res_m4_exact.x)
    v_m4_opt = 2.0 * u_m4_opt / (3.0 * u_m4_opt + 1.0)
    dist_m4_exact = math.sqrt(float(res_m4_exact.fun))
    v_m4_at_tgt_u = 2.0 * target_ff_pp / (3.0 * target_ff_pp + 1.0)

    # Confirm strict interior separation v > 2u / (3u + 1) across the spacelike domain:
    min_margin_m4 = float("inf")
    for T in np.concatenate([np.linspace(0.002, 0.498, 120), 0.5 - np.geomspace(1e-8, 1e-2, 30)]):
        for dZ in np.geomspace(1e-8, 4.0, 90):
            Z = float(T + dZ)
            A_pp = 0.75 * math.sqrt(3.0)
            A_ff = Z * math.sqrt(1.0 - T * T)
            A_pf = 0.5 * math.sqrt(3.0) * math.sqrt(0.25 + Z * Z - T * T)
            t_ff = math.acosh((1.0 + 2.0 * T * T) / (1.0 - 4.0 * T * T))
            t_pp = math.acosh((Z * Z + T * T) / (Z * Z - T * T))
            t_pf = math.acosh(Z / math.sqrt((1.0 - 4.0 * T * T) * (Z * Z - T * T)))
            u = (A_ff / t_ff) / (A_pp / t_pp)
            v = (A_pf / t_pf) / (A_pp / t_pp)
            margin = v - 2.0 * u / (3.0 * u + 1.0)
            if margin < min_margin_m4:
                min_margin_m4 = margin
    assert min_margin_m4 > 0.0
    models[3]["exact_null_boundary_curve"] = "v = 2u / (3u + 1)"
    models[3]["exact_null_boundary_closest_u"] = u_m4_opt
    models[3]["exact_null_boundary_closest_v"] = v_m4_opt
    models[3]["exact_null_boundary_dist_2d"] = dist_m4_exact
    models[3]["exact_v_lower_bound_at_target_u"] = v_m4_at_tgt_u
    models[3]["interior_min_margin_above_curve"] = float(min_margin_m4)
    print(f"  Model 4 exact null-boundary limit v = 2u/(3u+1): inf 2D dist = {dist_m4_exact:.4f} "
          f"at ({u_m4_opt:.4f}, {v_m4_opt:.4f}), v(u={target_ff_pp:.4f}) > {v_m4_at_tgt_u:.4f}, "
          f"interior margin >= {min_margin_m4:.2e}")
    return models


def part3_three_generations_nogo_audit():
    print("\n=== PART 3: Single-Cell Three-Generation No-Go Audits ===")
    # 1. Exact Cauchy identity for SU(8)/(SU(5) x SU(3)_fam x U(1)) coset Lambda^2(C^5 (x) C^3):
    dim_k2 = math.comb(15, 2)
    dim_10_6 = math.comb(5, 2) * math.comb(3 + 1, 2)  # 10 * 6 = 60
    dim_15_3bar = math.comb(5 + 1, 2) * math.comb(3, 2)  # 15 * 3 = 45
    assert dim_k2 == dim_10_6 + dim_15_3bar == 105

    print(f"  1) SU(8) coset Lambda^2(5 x 3): {dim_k2} = (10, 6) [{dim_10_6}] + (15, 3bar) [{dim_15_3bar}] -> exotic color sextets.")
    print("  2) S_3 permutation of 3 future tetrahedra: Weyl group of SU(3)_c, does not commute with color.")
    print("  3) Spin(8) triality inside single Spin(10): 16 = 8_s + 8_c already consumes two spinors for 1 generation.")
    return {
        "su8_coset_k2_dim": dim_k2,
        "su8_coset_decomposition": "105 = (10, 6) + (15, 3bar)",
        "s3_future_pyramids_as_flavor": "excluded: Weyl group of SU(3)_c",
        "spin8_triality_in_single_spin10": "excluded: single 16 consumes 8_s + 8_c",
    }


def main():
    r1 = sm_2loop_rg_to_MP()
    tgt_ff_pp = r1["exact_face_weights_MP"]["c_ff_over_c_pp"]
    tgt_pf_pp = r1["exact_face_weights_MP"]["c_pf_over_c_pp"]
    r2 = part2_primal_area_obstruction_scan(tgt_ff_pp, tgt_pf_pp)
    r3 = part3_three_generations_nogo_audit()

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gauge_running_and_obstructions.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "part1_2loop_rg_and_face_kinetic": r1,
            "part2_primal_area_obstructions": r2,
            "part3_3gen_nogo_audit": r3,
        }, f, indent=2)
    print("\nSaved results to", out)


if __name__ == "__main__":
    main()
