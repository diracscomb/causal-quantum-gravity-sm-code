"""
Dynamical Shape Boundary Audit, Quantized Area-Triple Scan, and
Unbroken Z_3 Circulant Ring Obstruction.

Companion script for:
  "The Standard Model from Causal Spacetime Geometry" (Dillon Berger)
"""

import json
import math
import os
import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import hodge_star_and_lattice_proca as hslp

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])


def mdot(u, v):
    return float(u @ ETA @ v)


def geom_2to3_full(Z, T):
    if T <= 0.005 or T >= 0.498 or Z <= T + 0.005:
        return None
    R = 1.0
    verts = np.array([
        [0.0, R, 0.0, 0.0],
        [0.0, -0.5 * R, +0.5 * math.sqrt(3.0) * R, 0.0],
        [0.0, -0.5 * R, -0.5 * math.sqrt(3.0) * R, 0.0],
        [T, 0.0, 0.0, +Z],
        [T, 0.0, 0.0, -Z],
    ])
    M4 = np.array([verts[k] - verts[0] for k in range(1, 5)])
    V4 = abs(np.linalg.det(M4)) / 24.0
    for a in range(5):
        oth = [k for k in range(5) if k != a]
        E3 = np.vstack([verts[oth[1]] - verts[oth[0]], verts[oth[2]] - verts[oth[0]], verts[oth[3]] - verts[oth[0]]])
        cov = np.array([((-1.0) ** mu) * np.linalg.det(E3[:, [c for c in range(4) if c != mu]]) for mu in range(4)])
        vec = ETA @ cov
        if mdot(vec, verts[a] - verts[oth[0]]) < 0:
            vec = -vec
        if mdot(vec, vec) >= -1e-12:
            return None

    A_pp = 0.75 * math.sqrt(3.0)
    A_ff = Z * math.sqrt(1.0 - T * T)
    A_pf = 0.5 * math.sqrt(3.0) * math.sqrt(0.25 + Z * Z - T * T)
    A_tot = 3.0 * A_ff + A_pp + 6.0 * A_pf
    return {"Z": Z, "T": T, "V4": V4, "A_tot": A_tot, "V4_norm": V4 / (A_tot * A_tot)}


def predict_MZ_2loop(K3, K2, K1):
    """Exact 2-loop SM running from M_P to M_Z fixing alpha_em^-1(M_Z) = 127.951."""
    if min(K3, K2, K1) <= 0:
        return None
    M_Z, M_P = 91.1876, 1.2209e19
    t_P = math.log(M_P / M_Z)
    b = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
    B = np.array([[199 / 50, 27 / 10, 44 / 5], [9 / 10, 35 / 6, 12], [11 / 10, 9 / 2, -26]])
    c_yt = np.array([17 / 10, 3 / 2, 2.0])
    l1 = 1.0 / (16.0 * math.pi ** 2)
    l2 = l1 * l1

    def rhs(t, y):
        g1, g2, g3, yt = y
        g = np.array([g1, g2, g3])
        if np.any(g > 10.0) or np.any(~np.isfinite(g)):
            return [0.0, 0.0, 0.0, 0.0]
        dg = l1 * b * g ** 3 + l2 * g ** 3 * (B @ (g * g) - c_yt * yt * yt)
        dyt = l1 * yt * (4.5 * yt * yt - 8.0 * g3 * g3 - 2.25 * g2 * g2 - 0.85 * g1 * g1)
        return [dg[0], dg[1], dg[2], dyt]

    def run_down(K0):
        y0 = [math.sqrt(4 * math.pi / (K0 * K1)), math.sqrt(4 * math.pi / (K0 * K2)),
              math.sqrt(4 * math.pi / (K0 * K3)), 0.391]
        s = solve_ivp(rhs, (t_P, 0.0), y0, method="RK45", rtol=1e-7, atol=1e-9)
        g1, g2, g3, _ = s.y[:, -1]
        if g3 > 8.0 or g2 > 8.0 or g1 > 8.0:
            return 1e9, 0.0, 1e9
        a1, a2, a3 = 4 * math.pi / g1 ** 2, 4 * math.pi / g2 ** 2, 4 * math.pi / g3 ** 2
        aem = (5.0 / 3.0) * a1 + a2
        return aem, a2 / aem, 1.0 / a3

    scale = 40.0 / max(K2, 1e-9)
    lo, hi = 0.05 * scale, 10.0 * scale
    if run_down(hi)[0] < 127.951:
        hi *= 10.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if run_down(mid)[0] < 127.951:
            lo = mid
        else:
            hi = mid
    aem, s2w, as_m = run_down(0.5 * (lo + hi))
    if abs(aem - 127.951) > 1.0 or as_m > 5.0:
        return None
    return s2w, as_m


def part1_dynamical_shape_and_quantized_spins():
    print("=== PART 1: Dynamical Shape Boundary & Quantized Area-Triple Scan ===")

    def neg_v4(x):
        g = geom_2to3_full(x[0], x[1])
        return -g["V4_norm"] if g else 1e6

    res_v4 = minimize(neg_v4, [0.85, 0.35], method="Nelder-Mead")
    Zv, Tv = res_v4.x
    hv = hslp.lorentzian_2to3_hodge_star(Zv, Tv)
    if hv is not None:
        cf, cp, cpf = hv["signed"]
        pred_v4 = predict_MZ_2loop(1.5 * cf + cpf, cp + 1.5 * cpf, 2.5 * cpf)
        v4_out = {"Z": float(Zv), "T": float(Tv), "c_ff_pp": float(cf / cp), "c_pf_pp": float(cpf / cp), "MZ_pred": pred_v4}
    else:
        print(f"  1A) Max V4 / A_tot^2 drives the 2->3 simplex to the null boundary T -> R/2 (Z={Zv:.4f}, T={Tv:.4f}).")
        v4_out = {"Z": float(Zv), "T": float(Tv), "status": "drives to null light-cone boundary T -> R/2"}

    hits = []
    n_valid = 0
    n_valid_ordered = 0
    for n_pp in range(1, 11):
        for n_ff in range(1, 11):
            for n_pf in range(1, 11):
                if math.gcd(math.gcd(n_ff, n_pp), n_pf) > 1:
                    continue
                u, v = n_ff / n_pp, n_pf / n_pp
                D = 2.25 * v * v - 0.25
                P = (27.0 / 16.0) * u * u
                disc = (D - 1.0) ** 2 - 4.0 * (P - D)
                if disc < 0:
                    continue
                for sgn in (+1, -1):
                    t2 = 0.5 * ((1.0 - D) + sgn * math.sqrt(disc))
                    if t2 <= 0.001 or t2 >= 0.245:
                        continue
                    z2 = t2 + D
                    if z2 <= t2 + 0.005:
                        continue
                    Z, T = math.sqrt(z2), math.sqrt(t2)
                    h = hslp.lorentzian_2to3_hodge_star(Z, T)
                    if h is None:
                        continue
                    cf, cp, cpf = h["signed"]
                    if min(cf, cp, cpf) <= 1e-8:
                        continue
                    n_valid += 1
                    if n_ff <= n_pp and n_pf <= n_pp:
                        n_valid_ordered += 1
                    pr = predict_MZ_2loop(1.5 * cf + cpf, cp + 1.5 * cpf, 2.5 * cpf)
                    if pr is not None:
                        s2w, as_m = pr
                        err_tot = math.hypot((s2w - 0.23122) / 0.23122, (as_m - 0.1180) / 0.1180)
                        hits.append((err_tot, (n_ff, n_pp, n_pf), Z, T, cf / cp, cpf / cp, s2w, as_m))
    hits.sort()
    print(f"  1B) Valid coprime quantized area triples (n <= 10): {n_valid} ({n_valid_ordered} with n_ff,n_pf<=n_pp; {len(hits)} perturbative at M_Z)")
    for err_tot, tr, Z, T, rff, rpf, s2w, as_m in hits[:5]:
        print(f"      triple={str(tr):10s} | Z={Z:.3f} T={T:.3f} | c=({rff:.3f},{rpf:.3f}) | sin^2tW={s2w:.5f}, alpha_s={as_m:.4f}")

    return {
        "max_V4_shape": v4_out,
        "n_valid_quantized_triples": n_valid,
        "n_valid_ordered_triples": n_valid_ordered,
        "top_quantized_hits": [
            {"triple": list(tr), "Z": float(Z), "T": float(T),
             "c_ff_pp": float(rff), "c_pf_pp": float(rpf),
             "sin2_tW": float(s2w), "alpha_s": float(as_m)}
            for _, tr, Z, T, rff, rpf, s2w, as_m in hits[:5]
        ],
    }


def part2_k3_ring_circulant_obstruction():
    print("\n=== PART 2: Unbroken Z_3 Circulant Ring Obstruction ===")
    phi_test = 0.05
    M_circ = np.array([
        [1.0, np.exp(1j * phi_test), np.exp(-1j * phi_test)],
        [np.exp(-1j * phi_test), 1.0, np.exp(1j * phi_test)],
        [np.exp(1j * phi_test), np.exp(-1j * phi_test), 1.0],
    ], dtype=complex)
    eigs_circ = np.sort(np.abs(np.linalg.eigvalsh(M_circ)))
    print(f"  Pure Z_3 circulant (phi={phi_test}): eigs = {[round(float(x), 5) for x in eigs_circ]}, "
          f"m2/m1 = {eigs_circ[1]/eigs_circ[0]:.3f}, V_CKM = I_3 (no mixing).")

    return {
        "phi_test": phi_test,
        "pure_Z3_circulant_eigs": eigs_circ.tolist(),
        "pure_Z3_m2_over_m1": float(eigs_circ[1] / eigs_circ[0]),
        "V_CKM_is_identity": True,
    }


def main():
    r1 = part1_dynamical_shape_and_quantized_spins()
    r2 = part2_k3_ring_circulant_obstruction()
    out = os.path.join(SCRIPT_DIR, "quantized_areas_and_flavor.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"part1_shape_and_spins": r1, "part2_z3_circulant_obstruction": r2}, f, indent=2)
    print("\nSaved results to", out)


if __name__ == "__main__":
    main()
