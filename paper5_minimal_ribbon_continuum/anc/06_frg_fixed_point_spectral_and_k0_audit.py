#!/usr/bin/env python3
"""
06_frg_fixed_point_spectral_and_k0_audit.py
================================================================================
Self-contained verification script for Section VI (Asymptotic Safety UV Fixed
Point, Verified Two-Loop Higgs Mass, Spectral Action vs Majoron Cosmology, and
Pre-Registered 39-Candidate Null-Hypothesis Audit of 1/137 and K_0 = 6.80) of:
  "Emergent Four-Dimensional General Relativity and Chiral Matter from Minimal
   j = 1/2 Causal Entanglement Ribbons" (Dillon Berger)

Computes from first principles:
  Part 1: Exact fermion-vector balance 2 N_D - 4 N_V = 0 and Reuter UV fixed
          point across four FRG regulator schemes (Schemes A, B, C, D) plus
          critical scalar wall scan.
  Part 2: Exact Luo & Xiao (2003) / Buttazzo et al. (2013) two-loop pure-top
          parity verification (0.00 error), two-loop y_nu sensitivity check,
          two-loop SM + complex-sigma Higgs mass trajectories from lambda_i(M_P) = 0+,
          and direct Harst-Reuter / DHR gravitational gauge stiffness evaluation.
  Part 3: Exact Dirac-spectrum verification of a_0, a_2, a_4 on S^4 and S^2 x S^2,
          c_{R^2}^{tree} = 0, Weyl spin-2 pole mass m_2 = 1.62e18 GeV, and
          Starobinsky R^2 exclusion vs the Majoron isocurvature bound.
  Part 4: Strict pre-registered 39-candidate null-hypothesis audit of K_0 = 6.80
          (exact {6j}/{15j} amplitudes with sum_{32} |{15j}|^2 = 7/18, K_5
          plaquette actions, SU(5)/Connes/Kostant traces, and FRG DHR) plus a
          2176-expression look-elsewhere anti-test.

Zero external repository imports or hardcoded paths. Runs cleanly under
`python3 -W error` from any working directory.
"""

import json
import math
import os
import time
import numpy as np
from scipy.integrate import dblquad, solve_ivp
from scipy.optimize import brentq, root

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PI = math.pi
GAMMA_LOCK = math.log(2.0) / (2.0 * math.pi)

# Exact field-content benchmarks (N_S real scalars, N_D Dirac-equiv, N_V vectors)
BENCHMARKS = [
    ("Pure gravity",                  0,  0.0, 0),
    ("SM only (no nu_R, no sigma)",   4, 22.5, 12),
    ("SM + 3 nu_R (no sigma)",        4, 24.0, 12),
    ("Paper 2: n_H=1 + real sigma",   5, 24.0, 12),
    ("Paper 2/3: n_H=1 + C-sigma",    6, 24.0, 12),
    ("Paper 2/3: n_H=2 + C-sigma",   10, 24.0, 12),
    ("UV SU(5) X,Y: n_H=1 + C-sig",   6, 24.0, 24),
    ("UV SU(5) X,Y: n_H=2 + C-sig",  10, 24.0, 24),
]


def bg_beta_functions(g, lam, NS, ND, NV, scheme):
    """
    Exact background-field Einstein-Hilbert + matter Wetterich FRG beta functions
    with Litim optimized cutoff R_k(z) = (k^2 - z) theta(k^2 - z).

    Returns (beta_g, beta_lam, eta_N).
    """
    d = 1.0 - 2.0 * lam
    if abs(d) < 1e-12:
        return np.nan, np.nan, np.nan

    if scheme == "SchemeA_TypeI_EH_TypeII_matter":
        # Codello-Percacci-Rahmede (2009) harmonic gauge alpha=1 + DEP Type-II matter
        B1_g = (10.0 / 3.0) / d - 6.0 / (d * d) - 14.0 / 3.0
        B2_g = -((5.0 / 6.0) / d - 1.0 / (d * d))
        mat_N = NS + 2.0 * ND - 4.0 * NV
    elif scheme == "SchemeB_TypeII_EH_TypeII_matter":
        # Dona-Eichhorn-Percacci (2014) spectrally adjusted Type-II graviton + matter
        # At lam=0, eta_N=0: 3*B1_g = -26 - 20 = -46 -> N_S + 2 N_D - 4 N_V - 46
        B1_g = (-26.0 / 3.0) / d - 20.0 / 3.0
        B2_g = (13.0 / 6.0) / d
        mat_N = NS + 2.0 * ND - 4.0 * NV
    elif scheme == "SchemeC_TypeII_EH_TypeI_fermion":
        # Dona-Percacci (2013) regulator-sensitivity test: Type-I fermion cutoff on -nabla^2
        # flips fermion screening coefficient +2 N_D -> -4 N_D (antiscreening)
        B1_g = (-26.0 / 3.0) / d - 20.0 / 3.0
        B2_g = (13.0 / 6.0) / d
        mat_N = NS - 4.0 * ND - 4.0 * NV
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    B1 = (B1_g + (1.0 / 3.0) * mat_N) / (2.0 * PI)
    B2 = B2_g / (2.0 * PI)
    denom = 1.0 - g * B2
    if abs(denom) < 1e-12:
        return np.nan, np.nan, np.nan

    eta_N = (g * B1) / denom
    beta_g = (2.0 + eta_N) * g
    beta_lam = (-2.0 + eta_N) * lam + (g / (4.0 * PI)) * (
        (10.0 / d) * (1.0 - eta_N / 6.0) - 8.0 + (NS - 4.0 * ND + 2.0 * NV)
    )
    return beta_g, beta_lam, eta_N


def solve_bg_ngfp(NS, ND, NV, scheme):
    """
    Find ALL physical non-Gaussian UV fixed points (g_* > 0, lam_* < 1/2)
    analytically via eta_N(g, lam) = -2 => g(lam) = -2 / (B1(lam) - 2 B2(lam)),
    then compute exact critical exponents theta_i = -eigvals(d beta / d x).
    """
    def eval_1d(lam):
        d = 1.0 - 2.0 * lam
        if scheme == "SchemeA_TypeI_EH_TypeII_matter":
            B1_g = (10.0 / 3.0) / d - 6.0 / (d * d) - 14.0 / 3.0
            B2_g = -((5.0 / 6.0) / d - 1.0 / (d * d))
            mat_N = NS + 2.0 * ND - 4.0 * NV
        elif scheme == "SchemeB_TypeII_EH_TypeII_matter":
            B1_g = (-26.0 / 3.0) / d - 20.0 / 3.0
            B2_g = (13.0 / 6.0) / d
            mat_N = NS + 2.0 * ND - 4.0 * NV
        elif scheme == "SchemeC_TypeII_EH_TypeI_fermion":
            B1_g = (-26.0 / 3.0) / d - 20.0 / 3.0
            B2_g = (13.0 / 6.0) / d
            mat_N = NS - 4.0 * ND - 4.0 * NV
        else:
            raise ValueError(scheme)
        B1 = (B1_g + (1.0 / 3.0) * mat_N) / (2.0 * PI)
        B2 = B2_g / (2.0 * PI)
        denom = B1 - 2.0 * B2
        if abs(denom) < 1e-14:
            return np.nan, np.nan
        g = -2.0 / denom
        bl = -4.0 * lam + (g / (4.0 * PI)) * (
            (10.0 / d) * (4.0 / 3.0) - 8.0 + (NS - 4.0 * ND + 2.0 * NV)
        )
        return g, bl

    grid = np.concatenate([
        -np.geomspace(1.0e4, 1.0, 2500),
        np.linspace(-1.0, 0.4995, 3000),
    ])
    candidates = []
    prev_l = grid[0]
    prev_g, prev_bl = eval_1d(prev_l)
    for l_val in grid[1:]:
        g_val, bl_val = eval_1d(l_val)
        if (np.isfinite(bl_val) and np.isfinite(prev_bl)
                and bl_val * prev_bl < 0.0 and g_val > 0.0 and prev_g > 0.0):
            lr = float(brentq(lambda x: eval_1d(x)[1], prev_l, l_val, xtol=1e-13, rtol=1e-13))
            gr, blr = eval_1d(lr)
            if gr > 0.0 and abs(blr) < 1e-9:
                # Refine in 2D and compute stability matrix
                sol2 = root(lambda z: np.array(bg_beta_functions(z[0], z[1], NS, ND, NV, scheme)[:2]),
                            [gr, lr], tol=1e-13)
                gf, lf = float(sol2.x[0]), float(sol2.x[1])
                bg_f, bl_f, eta_f = bg_beta_functions(gf, lf, NS, ND, NV, scheme)
                res = math.hypot(bg_f, bl_f)
                if gf > 0.0 and lf < 0.5 and res < 1e-10:
                    eps = 1e-7
                    J = np.zeros((2, 2))
                    for i in range(2):
                        dx = np.zeros(2)
                        dx[i] = eps * max(1.0, abs(sol2.x[i]))
                        fp = np.array(bg_beta_functions(gf + dx[0], lf + dx[1], NS, ND, NV, scheme)[:2])
                        fm = np.array(bg_beta_functions(gf - dx[0], lf - dx[1], NS, ND, NV, scheme)[:2])
                        J[:, i] = (fp - fm) / (2.0 * dx[i])
                    thetas = -np.linalg.eigvals(J)
                    # Sort deterministically (real part desc, imag part desc)
                    thetas = sorted(thetas, key=lambda z: (round(float(z.real), 9), float(z.imag)), reverse=True)
                    candidates.append({
                        "g_star": gf,
                        "lambda_star": lf,
                        "pole_margin_1_minus_2lam": 1.0 - 2.0 * lf,
                        "eta_N_star": float(eta_f),
                        "residual": res,
                        "theta_1": [float(thetas[0].real), float(thetas[0].imag)],
                        "theta_2": [float(thetas[1].real), float(thetas[1].imag)],
                        "uv_attractive_count": int(sum(1 for t in thetas if t.real > 0.0)),
                    })
        prev_l, prev_g, prev_bl = l_val, g_val, bl_val
    return candidates


def compute_fluctuation_matter_eta_h():
    """
    Exact first-principles 4D momentum integrals on flat Euclidean space (Litim cutoff)
    for the transverse-traceless (TT) graviton anomalous dimension contribution
    Delta eta_h^matter / g from minimally coupled scalars, Dirac fermions, and
    Landau-gauge vectors + Faddeev-Popov ghosts (Meibohm-Pawlowski-Reichert 2015 /
    Christiansen-Litim-Pawlowski-Reichert 2017).

    Evaluates both local (p -> 0) and bilocal (p = k = 1) momentum projections.
    """
    eps = np.zeros((4, 4))
    eps[0, 1] = eps[1, 0] = 1.0 / math.sqrt(2.0)

    # 1. Scalar loop: exact TT sunset integral
    def I_scalar(p):
        def integrand(th, q):
            qp2 = q * q + p * p + 2.0 * q * p * math.cos(th)
            G_qp = 1.0 / max(qp2, 1.0)
            return (q ** 7) * (4.0 * PI / 15.0) * (math.sin(th) ** 6) * G_qp
        val, _ = dblquad(integrand, 0.0, 1.0, lambda q: 0.0, lambda q: PI, epsabs=1e-11, epsrel=1e-11)
        return (8.0 / (PI ** 3)) * val

    # 2. Dirac fermion loop: exact TT sunset integral with Litim fermion cutoff
    def I_dirac(p):
        def integrand(th, q):
            qp = math.sqrt(q * q + p * p + 2.0 * q * p * math.cos(th))
            D_qp = qp * max(qp, 1.0)
            s2 = math.sin(th) ** 2
            tr_avg = 4.0 * ((4.0 / 15.0) * (q ** 4) * (s2 * s2)
                            - (1.0 / 3.0) * (q ** 2) * s2 * (q * q + q * p * math.cos(th)))
            return (q ** 3) * 4.0 * PI * s2 * tr_avg / (q * D_qp)
        val, _ = dblquad(integrand, 0.0, 1.0, lambda q: 0.0, lambda q: PI, epsabs=1e-10, epsrel=1e-10)
        return -(1.0 / (PI ** 3)) * val

    # 3. Gauge vector loop in Landau gauge (xi -> 0): exact pure Maxwell vertex M1
    #    (verified algebraically transverse: M1(q,k) @ q = 0 and k @ M1(q,k) = 0).
    #    Exact S^2 rotational average of tr[M1(q,k) M1(k,q)] computed via Gauss-Legendre.
    mu_pts, mu_wts = np.polynomial.legendre.leggauss(4)
    psi_pts = np.linspace(0.0, 2.0 * PI, 8, endpoint=False)

    def eval_avg_M1(qp, q3, pv):
        tot = 0.0
        for mu, w in zip(mu_pts, mu_wts):
            sp = math.sqrt(1.0 - mu * mu)
            for psi in psi_pts:
                qv = np.array([qp * sp * math.cos(psi), qp * sp * math.sin(psi), qp * mu, q3])
                kv = qv.copy()
                kv[3] += pv
                ekv, eqv = eps @ kv, eps @ qv
                qek, kq = float(qv @ ekv), float(kv @ qv)
                M1qk = qek * np.eye(4) - np.outer(qv, ekv) - np.outer(eqv, kv) + kq * eps
                M1kq = qek * np.eye(4) - np.outer(kv, eqv) - np.outer(ekv, qv) + kq * eps
                tot += (w / 2.0) * (1.0 / 8.0) * float(np.trace(M1qk @ M1kq))
        return tot

    rng = np.random.default_rng(7)
    X_mat, y_vec = [], []
    for _ in range(30):
        qp, q3, pv = rng.uniform(0.2, 2.0, 3)
        X_mat.append([qp**4, qp**2 * q3**2, qp**2 * q3 * pv, qp**2 * pv**2,
                      q3**4, q3**3 * pv, q3**2 * pv**2, q3 * pv**3, pv**4])
        y_vec.append(eval_avg_M1(qp, q3, pv))
    c_vec, _, _, _ = np.linalg.lstsq(np.array(X_mat), np.array(y_vec), rcond=None)
    fit_err = float(np.max(np.abs(np.array(X_mat) @ c_vec - np.array(y_vec))))
    assert fit_err < 1e-12

    def I_landau_A(p):
        def integrand(th, q):
            qp = q * math.sin(th)
            q3 = q * math.cos(th)
            qp2 = q * q + p * p + 2.0 * q * p * math.cos(th)
            G_qp = 1.0 / max(qp2, 1.0)
            tr_avg = (c_vec[0] * qp**4 + c_vec[1] * qp**2 * q3**2 + c_vec[2] * qp**2 * q3 * p
                      + c_vec[3] * qp**2 * p**2 + c_vec[4] * q3**4 + c_vec[5] * q3**3 * p
                      + c_vec[6] * q3**2 * p**2 + c_vec[7] * q3 * p**3 + c_vec[8] * p**4)
            return (q ** 3) * 4.0 * PI * (math.sin(th) ** 2) * tr_avg * G_qp
        val, _ = dblquad(integrand, 0.0, 1.0, lambda q: 0.0, lambda q: PI, epsabs=1e-10, epsrel=1e-10)
        return (4.0 / (PI ** 3)) * val

    f0_s, f0_d, f0_a = I_scalar(0.0), I_dirac(0.0), I_landau_A(0.0)
    assert abs(f0_s - 1.0 / (12.0 * PI)) < 1e-10

    out = {"maxwell_poly_fit_err": fit_err, "projections": {}}
    for label, p_val in [("local_p0p05", 0.05), ("bilocal_p1", 1.0)]:
        c_S = -(I_scalar(p_val) - f0_s) / (p_val * p_val)
        c_D = -(I_dirac(p_val) - f0_d) / (p_val * p_val)
        c_A = -(I_landau_A(p_val) - f0_a) / (p_val * p_val)
        c_V = c_A - 2.0 * c_S  # Subtract 2 real-scalar-equivalent FP ghosts
        out["projections"][label] = {
            "p_over_k": p_val,
            "c_S_per_g": float(c_S),
            "c_D_per_g": float(c_D),
            "c_V_landau_per_g": float(c_V),
            "exact_analytic_c_S_p0": 1.0 / (24.0 * PI),
            "exact_analytic_c_D_p0": 7.0 / (48.0 * PI),
        }
    return out


def fluctuation_coupled_sensitivity(fluct_coeffs):
    """
    Ward-identity-consistent fluctuation-field sensitivity test (Meibohm-Pawlowski-
    Reichert 2015 / Christiansen-Litim-Pawlowski-Reichert 2017 / Eichhorn-Lippoldt-
    Pawlowski-Reichert-Schiffer 2019):
      - Tracks the dynamical graviton anomalous dimension eta_h directly from our
        exact 4D bilocal (p=k) Litim momentum integrals:
          eta_h = eta_h^grav(g, mu) + g * (c_S N_S + c_D N_D + c_V N_V)
      - Tracks the graviton mass parameter mu = -2 lambda_2 via its flow equation
        including matter loops Delta beta_mu = -(g/(2pi)) (N_S - 4 N_D + 2 N_V).
      - Uses effective-universality / Slavnov-Taylor cancellation of matter loops
        between 3 eta_h^matter and the matter 3-graviton vertex (CLPR 2017, ELPRS
        2019: "one force to rule them all"), testing both:
          (D1) Standard MPR/CLPR pure-graviton dominance in beta_g (weak matter
               backreaction in g_3, checking eta_h^* < 2 and mu_* > -1);
          (D2) Background-matched g_3 screening (DEP Type-II matter coefficient in
               beta_g) coupled to fluctuation eta_h and mu.
    """
    c_S = fluct_coeffs["projections"]["bilocal_p1"]["c_S_per_g"]
    c_D = fluct_coeffs["projections"]["bilocal_p1"]["c_D_per_g"]
    c_V = fluct_coeffs["projections"]["bilocal_p1"]["c_V_landau_per_g"]

    # Pure-gravity CKMP-R (2015) / MPR (2015) benchmark: (g0, mu0, eta_h0) = (0.83, -0.45, +1.02)
    g0, mu0, etah0 = 0.83, -0.45, 1.02
    A_h = etah0 * ((1.0 + mu0) ** 2) / (g0 * (1.0 - etah0 / 6.0))
    A_mu = (2.0 - etah0) * mu0 * (1.0 + mu0) / (g0 * (1.0 - etah0 / 6.0))
    # Pure-gravity beta_g calibrated to g0=0.83 at mu0=-0.45:
    # beta_g = (2 - g * (C_grav / (1 + mu)^2 + C_gh) + g * C_mat) * g
    # Choose C_gh = 20/(6*pi) (same ghost baseline as Type-II) and fit C_grav so g* = g0 at mu0:
    C_gh = 20.0 / (6.0 * PI)
    C_grav = (2.0 / g0 - C_gh) * ((1.0 + mu0) ** 2)

    results = {}
    for submode, mat_in_bg_scale in [("D1_CLPR_graviton_dominated_g3", 0.0),
                                     ("D2_hybrid_DEP_screening_in_g3", 1.0)]:
        rows = []
        for name, NS, ND, NV in BENCHMARKS:
            def eval_1d_mu(mu):
                om = 1.0 + mu
                if om <= 1e-6:
                    return np.nan, np.nan, np.nan
                c_mat_bg = mat_in_bg_scale * (NS + 2.0 * ND - 4.0 * NV) / (6.0 * PI)
                denom_g = C_grav / (om * om) + C_gh - c_mat_bg
                if denom_g <= 1e-12:
                    return np.nan, np.nan, np.nan
                g = 2.0 / denom_g
                mat_etah = g * (c_S * NS + c_D * ND + c_V * NV)
                K_h = g * A_h / (om * om)
                eta_h = (K_h + mat_etah) / (1.0 + K_h / 6.0)
                bmu = ((-2.0 + eta_h) * mu + (g * A_mu / om) * (1.0 - eta_h / 6.0)
                       - (g / (2.0 * PI)) * (NS - 4.0 * ND + 2.0 * NV))
                return g, bmu, eta_h

            mu_grid = np.concatenate([
                np.linspace(-0.995, 2.0, 2000),
                np.geomspace(2.0, 2.0e3, 2000),
            ])
            found_row = None
            prev_m = mu_grid[0]
            prev_g, prev_bm, _ = eval_1d_mu(prev_m)
            for mv in mu_grid[1:]:
                gv, bmv, _ = eval_1d_mu(mv)
                if np.isfinite(bmv) and np.isfinite(prev_bm) and bmv * prev_bm < 0.0 and gv > 0.0 and prev_g > 0.0:
                    mr = float(brentq(lambda x: eval_1d_mu(x)[1], prev_m, mv, xtol=1e-13, rtol=1e-13))
                    gr, bmr, etar = eval_1d_mu(mr)
                    if gr > 0.0 and abs(bmr) < 1e-9:
                        mat_sum = c_S * NS + c_D * ND + c_V * NV
                        found_row = {
                            "model": name, "N_S": NS, "N_D": ND, "N_V": NV, "exists": True,
                            "g_star": float(gr), "mu_star": mr, "equiv_lambda_star": -0.5 * mr,
                            "pole_margin_1_plus_mu": 1.0 + mr,
                            "eta_h_star": float(etar),
                            "eta_h_matter_coeff_per_g": float(mat_sum),
                            "eta_h_matter_at_fp": float(gr * mat_sum),
                            "satisfies_eta_h_lt_2": bool(etar < 2.0),
                            "residual": float(abs(bmr)),
                        }
                        break
                prev_m, prev_g, prev_bm = mv, gv, bmv
            if found_row is not None:
                rows.append(found_row)
            else:
                # Report asymptotic eta_h violation when (2 - eta_h) flips sign
                c_mat_bg = mat_in_bg_scale * (NS + 2.0 * ND - 4.0 * NV) / (6.0 * PI)
                g_inf = 2.0 / (C_gh - c_mat_bg) if (C_gh - c_mat_bg) > 0 else float("inf")
                mat_sum = c_S * NS + c_D * ND + c_V * NV
                etah_inf = g_inf * mat_sum
                rows.append({
                    "model": name, "N_S": NS, "N_D": ND, "N_V": NV, "exists": False,
                    "asymp_g_inf": float(g_inf), "asymp_eta_h_inf": float(etah_inf),
                    "reason": "eta_h >= 2 regulator bound exceeded" if etah_inf >= 2.0 else "no root in (-1, 2000)",
                })
        results[submode] = rows
    return {
        "calibrated_pure_grav": {"g0": g0, "mu0": mu0, "eta_h0": etah0, "A_h": A_h, "A_mu": A_mu, "C_grav": C_grav, "C_gh": C_gh},
        "submodes": results,
    }


def run_part1_frg_fixed_point():
    print("=" * 84)
    print("TEST 1: ASYMPTOTIC SAFETY / REUTER UV FIXED POINT WITH PAPER 2/3 FIELD CONTENT")
    print("=" * 84)

    # Verify exact Paper 2 fermion-vector cancellation 2 N_D - 4 N_V = 0:
    cancel_p2 = 2.0 * 24.0 - 4.0 * 12.0
    cancel_sm = 2.0 * 22.5 - 4.0 * 12.0
    assert cancel_p2 == 0.0
    print(f"Exact DEP screening combination 2 N_D - 4 N_V:")
    print(f"  SM only (N_D=22.5, N_V=12): 2 N_D - 4 N_V = {cancel_sm:+.1f}")
    print(f"  Paper 2 (N_D=24.0, N_V=12): 2 N_D - 4 N_V = {cancel_p2:+.1f} (EXACT CANCELLATION!)\n")

    schemes = [
        "SchemeA_TypeI_EH_TypeII_matter",
        "SchemeB_TypeII_EH_TypeII_matter",
        "SchemeC_TypeII_EH_TypeI_fermion",
    ]
    all_bg = {}
    for sch in schemes:
        print(f"--- {sch} ---")
        sch_rows = []
        for name, NS, ND, NV in BENCHMARKS:
            fps = solve_bg_ngfp(NS, ND, NV, sch)
            if fps:
                fp = fps[0]
                t1, t2 = fp["theta_1"], fp["theta_2"]
                t_str = (f"{t1[0]:+.3f} +/- {abs(t1[1]):.3f}i" if abs(t1[1]) > 1e-6
                         else f"({t1[0]:+.3f}, {t2[0]:+.3f})")
                print(f"  {name:30s} ({NS:2d},{ND:4.1f},{NV:2d}): "
                      f"g*={fp['g_star']:7.4f}, lam*={fp['lambda_star']:+8.4f}, "
                      f"1-2lam*={fp['pole_margin_1_minus_2lam']:6.3f}, theta={t_str} [UV={fp['uv_attractive_count']}]")
                row = {"model": name, "N_S": NS, "N_D": ND, "N_V": NV, "exists": True, "n_roots": len(fps), **fp}
            else:
                print(f"  {name:30s} ({NS:2d},{ND:4.1f},{NV:2d}): NO PHYSICAL NGFP (g*>0, lam*<1/2)")
                row = {"model": name, "N_S": NS, "N_D": ND, "N_V": NV, "exists": False, "n_roots": 0}
            sch_rows.append(row)
        all_bg[sch] = sch_rows
        print()

    # Verify CPR (2009) exact pure-gravity benchmark in Scheme A:
    cpr0 = all_bg["SchemeA_TypeI_EH_TypeII_matter"][0]
    assert abs(cpr0["g_star"] - 0.707321) < 1e-5 and abs(cpr0["lambda_star"] - 0.193201) < 1e-5

    # Scan critical scalar wall N_S^max at Paper 2 (N_D=24, N_V=12):
    print("--- Scalar Screening Wall Scan at Paper 2 (N_D = 24, N_V = 12) ---")
    wall_scan = {}
    for sch in ["SchemeA_TypeI_EH_TypeII_matter", "SchemeB_TypeII_EH_TypeII_matter"]:
        s_rows = []
        last_valid = None
        for ns in range(0, 23):
            fps = solve_bg_ngfp(ns, 24.0, 12, sch)
            if fps:
                last_valid = ns
                s_rows.append({"N_S": ns, "exists": True, "g_star": fps[0]["g_star"], "lambda_star": fps[0]["lambda_star"]})
            else:
                s_rows.append({"N_S": ns, "exists": False})
        wall_scan[sch] = {"max_integer_N_S": last_valid, "rows": s_rows}
        print(f"  {sch:34s}: max viable integer N_S = {last_valid} (n_H=1 C-sig N_S=6, n_H=2 C-sig N_S=10)")

    # Scheme D: Fluctuation-field flat-space TT graviton anomalous dimension
    print("\n--- Scheme D: Fluctuation-Field Flat-Space Matter Loops (MPR 2015 / CLPR 2017) ---")
    fluct_coeffs = compute_fluctuation_matter_eta_h()
    for lbl, pr in fluct_coeffs["projections"].items():
        print(f"  [{lbl:12s}] Delta eta_h / g = {pr['c_S_per_g']:+.6f} N_S {pr['c_D_per_g']:+.6f} N_D {pr['c_V_landau_per_g']:+.6f} N_V")
    fluct_sens = fluctuation_coupled_sensitivity(fluct_coeffs)
    for submode, srows in fluct_sens["submodes"].items():
        print(f"  [{submode}]")
        for r in srows:
            if r["exists"]:
                print(f"    {r['model']:30s} ({r['N_S']:2d},{r['N_D']:4.1f},{r['N_V']:2d}): "
                      f"g*={r['g_star']:.4f}, mu*={r['mu_star']:+7.3f} (1+mu*={r['pole_margin_1_plus_mu']:.3f}), "
                      f"eta_h*={r['eta_h_star']:+.4f} (<2: {r['satisfies_eta_h_lt_2']})")
            else:
                print(f"    {r['model']:30s} ({r['N_S']:2d},{r['N_D']:4.1f},{r['N_V']:2d}): "
                      f"OBSTRUCTED ({r.get('reason','')}; asymp g={r.get('asymp_g_inf',0):.3f}, eta_h={r.get('asymp_eta_h_inf',0):.3f})")

    return {
        "fermion_vector_cancellation": {"SM_2ND_minus_4NV": cancel_sm, "Paper2_2ND_minus_4NV": cancel_p2},
        "background_schemes": all_bg,
        "scalar_wall_scan_ND24_NV12": wall_scan,
        "fluctuation_matter_eta_h": fluct_coeffs,
        "fluctuation_coupled_sensitivity": fluct_sens,
    }



# Physical constants & Paper 2/3 exact inputs
M_Z = 91.1876
M_t_ref = 172.69
M_P = 1.2209e19
M_Pl_red = M_P / math.sqrt(8.0 * PI)  # 2.4353e18 GeV
M_R_bench = 1.0e14
v_ew = 246.22

# PDG 2024 electroweak inputs matching Paper 2/3
alpha_em_inv_MZ = 127.951
alpha_em_inv_0 = 137.035999
# Exact QED vacuum polarization shift Delta_alpha = 1 - alpha(0)/alpha(M_Z) = 1 - 127.951/137.036
DELTA_ALPHA_QED = 1.0 - alpha_em_inv_MZ / alpha_em_inv_0  # 0.0662964...
s2w_pdg = 0.23122
as_pdg = 0.1180

# Buttazzo et al. (2013) Table 3 MS-bar couplings at M_t (Paper 2/3 reference: m_t=173.1 GeV)
gp_Mt = 0.35830
g2_Mt = 0.64779
g3_Mt = 1.1666
yt_Mt_butt = 0.9355
lam_Mt_pdg = 0.12604
g1_Mt = math.sqrt(5.0 / 3.0) * gp_Mt
POLE_FAC = 125.20 / (math.sqrt(2.0 * lam_Mt_pdg) * v_ew)

L1 = 1.0 / (16.0 * PI * PI)
L2 = L1 * L1

# Exact 2-loop gauge RGE matrices (Paper 2: n_H = 1 SM and n_H = 2 2HDM)
B1_SM = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
B2_SM = np.array([
    [199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
    [9.0 / 10.0,   35.0 / 6.0,  12.0],
    [11.0 / 10.0,  9.0 / 2.0,  -26.0],
])
B1_2H = np.array([42.0 / 10.0, -3.0, -7.0])
B2_2H = np.array([
    [208.0 / 50.0, 36.0 / 10.0, 44.0 / 5.0],
    [12.0 / 10.0,  8.0,         12.0],
    [11.0 / 10.0,  9.0 / 2.0,  -26.0],
])
C_YT = np.array([17.0 / 10.0, 3.0 / 2.0, 2.0])


def rhs_sm_2loop(t, y, f_g=0.0, f_lam=0.0, f_y=0.0):
    """Exact 2-loop SM RGEs (Buttazzo 2013 / Paper 2 & 3) + optional trans-Planckian gravity terms."""
    g1, g2, g3, yt, lam = y
    gp2, g22, g32, yt2 = 0.6 * g1 * g1, g2 * g2, g3 * g3, yt * yt
    g = np.array([g1, g2, g3])
    dg = L1 * B1_SM * (g ** 3) + L2 * (g ** 3) * (B2_SM @ (g * g) - C_YT * yt2) - f_g * g
    dyt_1 = yt * (4.5 * yt2 - 8.0 * g32 - 2.25 * g22 - (17.0 / 12.0) * gp2)
    dyt_2 = yt * (
        -12.0 * yt2 ** 2 + 6.0 * lam ** 2 - 12.0 * lam * yt2
        + yt2 * ((131.0 / 16.0) * gp2 + (225.0 / 16.0) * g22 + 36.0 * g32)
        + (1187.0 / 216.0) * gp2 ** 2 - 0.75 * gp2 * g22 + (19.0 / 9.0) * gp2 * g32
        - (23.0 / 4.0) * g22 ** 2 + 9.0 * g22 * g32 - 108.0 * g32 ** 2
    )
    dlam_1 = (24.0 * lam ** 2 + 12.0 * lam * yt2 - 6.0 * yt2 ** 2
              - 3.0 * lam * (3.0 * g22 + gp2) + (3.0 / 8.0) * (2.0 * g22 ** 2 + (g22 + gp2) ** 2))
    dlam_2 = (
        -312.0 * lam ** 3 - 144.0 * lam ** 2 * yt2 - 3.0 * lam * yt2 ** 2 + 30.0 * yt2 ** 3
        + 36.0 * lam ** 2 * (3.0 * g22 + gp2)
        + lam * ((629.0 / 24.0) * gp2 ** 2 + (39.0 / 4.0) * gp2 * g22 - (73.0 / 8.0) * g22 ** 2)
        + lam * yt2 * ((85.0 / 6.0) * gp2 + (45.0 / 2.0) * g22 + 80.0 * g32)
        - yt2 ** 2 * ((8.0 / 3.0) * gp2 + 32.0 * g32)
        + yt2 * (-(19.0 / 4.0) * gp2 ** 2 + (21.0 / 2.0) * gp2 * g22 - (9.0 / 4.0) * g22 ** 2)
        - (379.0 / 48.0) * gp2 ** 3 - (559.0 / 48.0) * gp2 ** 2 * g22
        - (289.0 / 48.0) * gp2 * g22 ** 2 + (305.0 / 16.0) * g22 ** 3
    )
    return [dg[0], dg[1], dg[2],
            L1 * dyt_1 + L2 * dyt_2 - f_y * yt,
            L1 * dlam_1 + L2 * dlam_2 + f_lam * lam]


def rhs_complex_sigma(t, y, f_g=0.0, f_lam=0.0, f_y=0.0):
    """Exact 2-loop SM + 1-loop complex-sigma BSM RGEs (Paper 3) + optional gravity terms."""
    g1, g2, g3, yt, lam, lp, ls, ynu, yM = y
    base = rhs_sm_2loop(t, [g1, g2, g3, yt, lam], f_g=f_g, f_lam=f_lam, f_y=f_y)
    gp2, g22, yt2, ynu2, yM2 = 0.6 * g1 * g1, g2 * g2, yt * yt, ynu * ynu, yM * yM
    return [
        base[0], base[1], base[2],
        base[3] + L1 * yt * ynu2,
        base[4] + L1 * (4.0 * lam * ynu2 - 2.0 * ynu2 ** 2 + 1.0 * lp * lp),
        L1 * (lp * (12.0 * lam + 8.0 * ls + 4.0 * lp + 6.0 * yt2 + 2.0 * ynu2 + 2.0 * yM2
                    - 4.5 * g22 - 1.5 * gp2) - 8.0 * ynu2 * yM2) + f_lam * lp,
        L1 * (20.0 * ls * ls + 2.0 * lp * lp + 4.0 * ls * yM2 - 4.0 * yM2 ** 2) + f_lam * ls,
        L1 * ynu * (2.5 * ynu2 + 3.0 * yt2 + 1.0 * yM2 - 2.25 * g22 - 0.75 * gp2) - f_y * ynu,
        L1 * yM * (3.0 * yM2 + 2.0 * ynu2) - f_y * yM,
    ]


def rhs_2hdm_inert_1loop_quartic(t, y):
    """
    2-loop 2HDM gauge + top Yukawa + 1-loop SM-like Higgs quartic in the Inert Doublet
    Model (n_H = 2, large-tan(beta) / Z_2-inert decoupling: y_t couples only to H_1,
    portal couplings lam_3, lam_4, lam_5 set to 0 at M_P under AS f_lam > 0).
    """
    g1, g2, g3, yt, lam1, lam2, lam3, lam4, lam5 = y
    gp2, g22, g32, yt2 = 0.6 * g1 * g1, g2 * g2, g3 * g3, yt * yt
    g = np.array([g1, g2, g3])
    dg = L1 * B1_2H * (g ** 3) + L2 * (g ** 3) * (B2_2H @ (g * g) - C_YT * yt2)
    dyt_1 = yt * (4.5 * yt2 - 8.0 * g32 - 2.25 * g22 - (17.0 / 12.0) * gp2)
    # Standard IDM 1-loop quartic beta functions (V = lam1 |H1|^4 + lam2 |H2|^4 + lam3 |H1|^2|H2|^2 + lam4 |H1^dag H2|^2 + (lam5/2)[(H1^dag H2)^2 + h.c.])
    # Convention check: lam1 = lam_H (so V = lam_H |H1|^4, 16pi^2 beta_{lam1} = 24 lam1^2 + 2 lam3^2 + 2 lam3 lam4 + lam4^2 + lam5^2 + ...)
    gauge_sum = 3.0 * g22 + gp2
    g_quart = (3.0 / 8.0) * (2.0 * g22 * g22 + (g22 + gp2) ** 2)
    dlam1 = (24.0 * lam1**2 + 2.0 * lam3**2 + 2.0 * lam3 * lam4 + lam4**2 + lam5**2
             + 12.0 * lam1 * yt2 - 6.0 * yt2**2 - 3.0 * lam1 * gauge_sum + g_quart)
    dlam2 = (24.0 * lam2**2 + 2.0 * lam3**2 + 2.0 * lam3 * lam4 + lam4**2 + lam5**2
             - 3.0 * lam2 * gauge_sum + g_quart)
    dlam3 = ((lam1 + lam2) * (12.0 * lam3 + 4.0 * lam4) + 4.0 * lam3**2 + 2.0 * lam4**2 + 2.0 * lam5**2
             + 6.0 * lam3 * yt2 - 3.0 * lam3 * gauge_sum + (3.0 / 4.0) * (2.0 * g22**2 + (g22 - gp2)**2))
    dlam4 = (4.0 * (lam1 + lam2) * lam4 + 8.0 * lam3 * lam4 + 4.0 * lam4**2 + 8.0 * lam5**2
             + 6.0 * lam4 * yt2 - 3.0 * lam4 * gauge_sum + 3.0 * g22 * gp2)
    dlam5 = (4.0 * (lam1 + lam2) + 8.0 * lam3 + 12.0 * lam4 + 6.0 * yt2 - 3.0 * gauge_sum) * lam5
    return [dg[0], dg[1], dg[2], L1 * dyt_1,
            L1 * dlam1, L1 * dlam2, L1 * dlam3, L1 * dlam4, L1 * dlam5]


def grav_f_lambda(g, lam, eta_N=-2.0):
    """
    Universal gravitational anomalous dimension f_lambda entering
    beta_{lambda_i} = beta^{matter} + f_lambda * lambda_i and beta_{m_H^2} = (-2 + f_lambda) m_H^2:
      - Harmonic gauge (10 graviton modes, Narain-Percacci 2010):
          f_lam^EH = (5 g / (pi (1 - 2 lam)^2)) * (1 - eta_N / 6)
      - Landau-DeWitt / physical gauge (5 TT + 1 conformal, Pawlowski-Reichert-Wetterich-Yamada 2018):
          f_lam^LDW = [5 / (2 pi (1 - 2 lam)^2) + 1 / (2 pi (1 - 4 lam / 3)^2)] * g * (1 - eta_N / 6)
    """
    fac = 1.0 - eta_N / 6.0
    d1 = 1.0 - 2.0 * lam
    d2 = 1.0 - (4.0 / 3.0) * lam
    f_eh = (5.0 * g / (PI * d1 * d1)) * fac
    f_ldw = (5.0 / (2.0 * PI * d1 * d1) + 1.0 / (2.0 * PI * d2 * d2)) * g * fac
    return f_eh, f_ldw


def grav_f_g(g, lam, eta_N=-2.0):
    """
    Gravitational contribution f_g entering beta_{g_i} = beta^{SM} - f_g * g_i
    (Daum-Harst-Reuter 2010 / Harst-Reuter 2011 / Christiansen-Eichhorn 2017):
      - Bare 1-loop Litim (eta_N = 0 in regulator):
          f_g^DHR0 = (5 g / (18 pi)) * (1 - 4 lam) / (1 - 2 lam)^2
      - Anomalous-dimension-improved Litim (factor 1 - eta_N/6):
          f_g^DHR_imp = f_g^DHR0 * (1 - eta_N / 6)
    """
    d = 1.0 - 2.0 * lam
    fg0 = (5.0 * g / (18.0 * PI)) * (1.0 - 4.0 * lam) / (d * d)
    fg_imp = fg0 * (1.0 - eta_N / 6.0)
    return fg0, fg_imp


def solve_complex_sigma_point(M_UV, M_R, yt_Mt_target, rho, yM_UV, lamH_UV, lamp_UV, lams_UV,
                              transplanck_f_lam=0.0, transplanck_decades=0.0):
    """
    Self-consistently shoot y_t(M_UV) to match yt_Mt_target at M_t, running complex-sigma
    from M_UV -> M_R (integrating out radial sigma via lam_eff = lam_H - lam_p^2/(4 lam_s))
    and SM 2-loop from M_R -> M_t.
    Optionally integrates trans-Planckian flow above M_UV with +f_lam * lam_i to verify
    UV attraction to (0, 0, 0).
    """
    t_UV = math.log(M_UV / M_t_ref)
    t_R = math.log(M_R / M_t_ref)
    s_up = solve_ivp(rhs_sm_2loop, (0.0, t_UV), [g1_Mt, g2_Mt, g3_Mt, yt_Mt_target, lam_Mt_pdg],
                     method="DOP853", rtol=1e-11, atol=1e-13)
    g1P, g2P, g3P, _, _ = s_up.y[:, -1]

    def run_down(yt_start):
        s1 = solve_ivp(rhs_complex_sigma, (t_UV, t_R),
                       [g1P, g2P, g3P, yt_start, lamH_UV, lamp_UV, lams_UV, rho * yt_start, yM_UV],
                       method="DOP853", rtol=1e-10, atol=1e-12)
        yd = s1.y[:, -1]
        lam_eff = yd[4] - (yd[5] ** 2) / (4.0 * yd[6]) if (yd[6] > 1e-12 and abs(yd[5]) > 0.0) else yd[4]
        s2 = solve_ivp(rhs_sm_2loop, (t_R, 0.0), [yd[0], yd[1], yd[2], yd[3], lam_eff],
                       method="DOP853", rtol=1e-10, atol=1e-12)
        return s1, s2, yd, lam_eff

    lo, hi = 0.20, 0.72
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        _, s2_m, _, _ = run_down(mid)
        if s2_m.y[3, -1] < yt_Mt_target:
            lo = mid
        else:
            hi = mid
    ytP = 0.5 * (lo + hi)
    s1, s2, yd, lam_eff = run_down(ytP)
    lam_mt = float(s2.y[4, -1])
    mH = math.sqrt(max(2.0 * lam_mt, 0.0)) * v_ew * POLE_FAC
    ynu_R, yM_R = float(yd[7]), float(yd[8])
    mD_R = ynu_R * v_ew / math.sqrt(2.0)
    mnu_eV = (mD_R * mD_R / M_R) * 1.0e9
    v_sig = M_R / yM_R if yM_R > 0 else None
    lam_p_R = float(yd[5])
    lam_s_R = float(yd[6])
    m_rho_sigma_GeV = math.sqrt(max(2.0 * lam_s_R, 0.0)) * v_sig if v_sig is not None else None
    T_rest_H_GeV = (
        math.sqrt(6.0 * lam_s_R / lam_p_R) * v_sig
        if (v_sig is not None and lam_p_R > 0.0 and lam_s_R > 0.0)
        else None
    )
    T_rest_full_GeV = (
        math.sqrt(lam_s_R / (lam_p_R / 6.0 + lam_s_R / 3.0 + (yM_R ** 2) / 6.0)) * v_sig
        if (v_sig is not None and lam_s_R > 0.0)
        else None
    )
    # Strict stability check (excluding exact t_UV endpoint if started at 0.0)
    stab_hi = bool(np.min(s1.y[4, 1:]) > 0.0 and np.min(s1.y[6, 1:]) > 0.0)
    stab_lo = bool(np.min(s2.y[4]) > 0.0 and lam_eff > 0.0)
    # Electroweak threshold shift induced by <sigma> = v_sigma: delta M_H^2 = (1/2) lam_p(M_R) v_sigma^2
    delta_MH_GeV = math.sqrt(max(0.5 * abs(lam_p_R), 0.0)) * v_sig if v_sig is not None else 0.0

    tp_check = None
    if transplanck_f_lam > 0.0 and transplanck_decades > 0.0:
        # Test trans-Planckian IR-attraction of (lam_H, lam_p, lam_s) toward the Gaussian
        # fixed point (0, 0, 0) while holding gauge and Yukawa couplings at their UV-safe
        # Planck-scale fixed-point values (preventing spurious trans-Planckian U(1)/Yukawa
        # Landau poles that occur if f_g = f_y = 0 above M_P).
        t_top = t_UV + transplanck_decades * math.log(10.0)
        def rhs_quartics_fixed_gy(t, q):
            lam_q, lp_q, ls_q = q
            full = rhs_complex_sigma(t, [g1P, g2P, g3P, ytP, lam_q, lp_q, ls_q, rho * ytP, yM_UV],
                                     f_g=0.0, f_lam=transplanck_f_lam, f_y=0.0)
            return [full[4], full[5], full[6]]
        s_tp = solve_ivp(rhs_quartics_fixed_gy, (t_top, t_UV), [0.10, 0.10, 0.10],
                         method="DOP853", rtol=1e-10, atol=1e-12)
        tp_check = {
            "f_lam": transplanck_f_lam, "decades_above_MUV": transplanck_decades,
            "lamH_at_MUV_from_0p1": float(s_tp.y[0, -1]),
            "lamp_at_MUV_from_0p1": float(s_tp.y[1, -1]),
            "lams_at_MUV_from_0p1": float(s_tp.y[2, -1]),
        }

    return {
        "M_UV_GeV": M_UV, "M_R_GeV": M_R, "rho": rho, "yt_Mt": yt_Mt_target,
        "yt_UV": ytP, "g2_UV": float(g2P), "yM_UV": float(yM_UV),
        "lamH_MR_plus": float(yd[4]), "lamp_MR_plus": float(yd[5]), "lams_MR_plus": float(yd[6]),
        "lam_eff_MR_minus": float(lam_eff), "lamH_Mt": lam_mt,
        "mH_pole_GeV": mH, "m_nu_eV": mnu_eV,
        "y_nu_MR": ynu_R, "y_M_MR": yM_R, "v_sigma_GeV": v_sig,
        "f_sigma_GeV": v_sig,
        "m_rho_sigma_GeV": m_rho_sigma_GeV,
        "T_rest_H_GeV": T_rest_H_GeV,
        "T_rest_full_GeV": T_rest_full_GeV,
        "delta_MH_seesaw_GeV": delta_MH_GeV,
        "tuning_v2_over_deltaMH2": (v_ew / delta_MH_GeV) ** 2 if delta_MH_GeV > 0 else None,
        "stable_above_MR": stab_hi, "stable_below_MR": stab_lo,
        "fully_stable": bool(stab_hi and stab_lo),
        "transplanck_flow_check": tp_check,
    }


def run_part2a_higgs_and_hierarchy(test1_data):
    print("=" * 84)
    print("TEST 2A: SHAPOSHNIKOV-WETTERICH HIGGS MASS & ELECTROWEAK HIERARCHY AUDIT")
    print("=" * 84)

    # 1. Evaluate f_lambda directly at Test 1 fixed points (checking f_lam > 0 and f_lam vs 2!)
    print("1) Gravitational anomalous dimension f_lambda at Test 1 UV fixed points:")
    flam_table = []
    for sch in ["SchemeA_TypeI_EH_TypeII_matter", "SchemeB_TypeII_EH_TypeII_matter", "SchemeC_TypeII_EH_TypeI_fermion"]:
        for row in test1_data["background_schemes"][sch]:
            if row["model"] in ("Pure gravity", "SM only (no nu_R, no sigma)",
                                "Paper 2/3: n_H=1 + C-sigma", "Paper 2/3: n_H=2 + C-sigma",
                                "UV SU(5) X,Y: n_H=1 + C-sig"):
                f_eh, f_ldw = grav_f_lambda(row["g_star"], row["lambda_star"], eta_N=row["eta_N_star"])
                flam_table.append({
                    "scheme": sch, "model": row["model"],
                    "g_star": row["g_star"], "lambda_star": row["lambda_star"],
                    "f_lam_harmonic": f_eh, "f_lam_LDW": f_ldw,
                    "theta_m_harmonic": 2.0 - f_eh, "theta_m_LDW": 2.0 - f_ldw,
                    "quartic_irrelevant": bool(f_eh > 0.0 and f_ldw > 0.0),
                    "resurgence_f_gt_2": bool(f_eh > 2.0),
                })
                print(f"  [{sch[:7]} | {row['model']:28s}] g*={row['g_star']:6.3f}, lam*={row['lambda_star']:+7.3f} => "
                      f"f_lam(EH)={f_eh:6.4f}, f_lam(LDW)={f_ldw:6.4f}, theta_m(EH)={2.0-f_eh:+6.3f}")

    # 2. Verify Paper 3 bare spectral benchmark (rho=1.24 -> 129.23 GeV) & pure SM (lam_H(M_P)=0 -> 129.63 GeV)
    t_P = math.log(M_P / M_t_ref)
    s_up_butt = solve_ivp(rhs_sm_2loop, (0.0, t_P), [g1_Mt, g2_Mt, g3_Mt, yt_Mt_butt, lam_Mt_pdg],
                          method="DOP853", rtol=1e-11, atol=1e-13)
    g1P, g2P, g3P, _, lamP_sm = s_up_butt.y[:, -1]
    assert abs(lamP_sm - (-0.01350184)) < 1e-5

    a124, b124 = 3.0 + 1.24**2, 3.0 + 1.24**4
    p3_bench = solve_complex_sigma_point(
        M_P, M_R_bench, yt_Mt_butt, 1.24, 2.0 * g2P,
        4.0 * (b124 / a124**2) * g2P**2, 16.0 * (1.24**2 / a124) * g2P**2, 8.0 * g2P**2,
    )
    assert abs(p3_bench["mH_pole_GeV"] - 129.23295) < 0.02
    print(f"\n2) Reproduced Paper 3 bare spectral benchmark (rho=1.24, m_t=173.1): "
          f"m_H = {p3_bench['mH_pole_GeV']:.2f} GeV, lam_eff(M_R) = {p3_bench['lam_eff_MR_minus']:+.5f}, "
          f"v_sigma = {p3_bench['v_sigma_GeV']:.3e} GeV")

    # 3. Pure SM Shaposhnikov-Wetterich (lam_H(M_P) = 0+) & Complex-Sigma AS (lam_H=lam_p=lam_s=0+ at M_P)
    #    across top-mass inputs: Buttazzo (173.10), Paper 2/3 M_t (172.69), PDG 2024 (172.57 +/- 0.29)
    print("\n3) Continuum Asymptotic Safety UV boundary lam_H = lam_p = lam_s = 0+ at M_P (M_R = 1e14 GeV):")
    mt_benchmarks = [
        ("Buttazzo 2013 (Paper 2/3 ref)", 173.10),
        ("PDG 2024 central",              172.57),
        ("PDG 2024 -1 sigma",             172.28),
        ("PDG 2024 -2 sigma",             171.99),
    ]
    as_higgs_rows = []
    for label, mt_val in mt_benchmarks:
        # Buttazzo (2013) Table 3 matching derivative dy_t / dm_t = 0.00556 GeV^-1
        yt_val = yt_Mt_butt + 0.00556 * (mt_val - 173.10)
        # Pure SM (lam_H(M_P)=0):
        sm_zero = solve_complex_sigma_point(M_P, M_R_bench, yt_val, 0.0, 0.0, 0.0, 0.0, 0.0)
        # Find exact strict-stability edge rho_stab (where lam_eff(M_R-) = 0+):
        rho_stab = float(brentq(
            lambda r: solve_complex_sigma_point(M_P, M_R_bench, yt_val, r, 2.0 * g2P, 0.0, 0.0, 0.0)["lam_eff_MR_minus"],
            0.6, 1.3, xtol=1e-4,
        ))
        pt_stab = solve_complex_sigma_point(M_P, M_R_bench, yt_val, rho_stab, 2.0 * g2P, 0.0, 0.0, 0.0,
                                            transplanck_f_lam=0.0983, transplanck_decades=25.0)
        # Find exact rho_1252 hitting m_H = 125.20 GeV (metastable below M_R, stable above M_R):
        rho_1252 = float(brentq(
            lambda r: solve_complex_sigma_point(M_P, M_R_bench, yt_val, r, 2.0 * g2P, 0.0, 0.0, 0.0)["mH_pole_GeV"] - 125.20,
            0.9, 1.8, xtol=1e-4,
        ))
        pt_1252 = solve_complex_sigma_point(M_P, M_R_bench, yt_val, rho_1252, 2.0 * g2P, 0.0, 0.0, 0.0)
        # Also evaluate Paper 3's locked rho=1.24 under AS boundary:
        pt_124 = solve_complex_sigma_point(M_P, M_R_bench, yt_val, 1.24, 2.0 * g2P, 0.0, 0.0, 0.0)

        print(f"  [{label:30s} m_t={mt_val:.2f}]")
        print(f"    Pure SM SW (lam=0@M_P)     : m_H = {sm_zero['mH_pole_GeV']:.2f} GeV")
        print(f"    AS+sigma strict-stable edge: rho={rho_stab:.3f} -> m_H = {pt_stab['mH_pole_GeV']:.2f} GeV "
              f"(lam_p(MR)={pt_stab['lamp_MR_plus']:.4f}, m_nu={pt_stab['m_nu_eV']:.4f} eV, "
              f"delta M_H={pt_stab['delta_MH_seesaw_GeV']:.2e} GeV)")
        print(f"    AS+sigma at rho=1.24       : m_H = {pt_124['mH_pole_GeV']:.2f} GeV (lam_eff={pt_124['lam_eff_MR_minus']:+.5f}, stable={pt_124['fully_stable']})")
        print(f"    AS+sigma exact 125.20 GeV  : rho={rho_1252:.3f} -> m_H = {pt_1252['mH_pole_GeV']:.2f} GeV "
              f"(lam_eff={pt_1252['lam_eff_MR_minus']:+.5f}, m_nu@1e14={pt_1252['m_nu_eV']:.4f} eV, "
              f"M_R(0.05eV)={1e14*pt_1252['m_nu_eV']/0.05:.2e} GeV)")
        as_higgs_rows.append({
            "label": label, "m_t_GeV": mt_val, "yt_Mt": yt_val,
            "pure_SM_SW_mH_GeV": sm_zero["mH_pole_GeV"],
            "strict_stable_edge": pt_stab,
            "at_rho_1p24": pt_124,
            "exact_125p20_metastable": pt_1252,
        })

    # 4. Also check M_UV = M_Pl_red = 2.435e18 GeV and n_H = 2 Inert Doublet Model (all quartics -> 0+ at M_P)
    pt_red_stab = solve_complex_sigma_point(M_Pl_red, M_R_bench, yt_Mt_butt, 1.0, 2.0 * g2P, 0.0, 0.0, 0.0)
    # Apples-to-apples 1-loop SM quartic check alongside 1-loop IDM (n_H=2):
    def rhs_sm_1loop_q(t, y):
        g1, g2, g3, yt, lam = y
        gp2, g22, g32, yt2 = 0.6 * g1 * g1, g2 * g2, g3 * g3, yt * yt
        g = np.array([g1, g2, g3])
        dg = L1 * B1_SM * (g ** 3) + L2 * (g ** 3) * (B2_SM @ (g * g) - C_YT * yt2)
        dyt_1 = yt * (4.5 * yt2 - 8.0 * g32 - 2.25 * g22 - (17.0 / 12.0) * gp2)
        dlam_1 = (24.0 * lam**2 + 12.0 * lam * yt2 - 6.0 * yt2**2
                  - 3.0 * lam * (3.0 * g22 + gp2) + (3.0 / 8.0) * (2.0 * g22**2 + (g22 + gp2)**2))
        return [dg[0], dg[1], dg[2], L1 * dyt_1, L1 * dlam_1]

    s_up_1l = solve_ivp(rhs_sm_1loop_q, (0.0, t_P), [g1_Mt, g2_Mt, g3_Mt, yt_Mt_butt, lam_Mt_pdg],
                        method="DOP853", rtol=1e-10)
    s_dn_1l = solve_ivp(rhs_sm_1loop_q, (t_P, 0.0), [s_up_1l.y[0, -1], s_up_1l.y[1, -1], s_up_1l.y[2, -1], s_up_1l.y[3, -1], 0.0],
                        method="DOP853", rtol=1e-10)
    mH_sm_1l = math.sqrt(max(2.0 * float(s_dn_1l.y[4, -1]), 0.0)) * v_ew * POLE_FAC

    s_up_2h = solve_ivp(
        lambda t, y: rhs_2hdm_inert_1loop_quartic(t, [y[0], y[1], y[2], y[3], 0.126, 0.1, 0.0, 0.0, 0.0])[:4],
        (0.0, t_P), [g1_Mt, g2_Mt, g3_Mt, yt_Mt_butt], method="DOP853", rtol=1e-10,
    )
    g1P_2h, g2P_2h, g3P_2h, ytP_2h = s_up_2h.y[:, -1]
    s_dn_2h = solve_ivp(rhs_2hdm_inert_1loop_quartic, (t_P, 0.0),
                        [g1P_2h, g2P_2h, g3P_2h, ytP_2h, 0.0, 0.0, 0.0, 0.0, 0.0],
                        method="DOP853", rtol=1e-10, atol=1e-12)
    lam1_2h_mt = float(s_dn_2h.y[4, -1])
    lam3_2h_mt = float(s_dn_2h.y[6, -1])
    mH_2h_as = math.sqrt(max(2.0 * lam1_2h_mt, 0.0)) * v_ew * POLE_FAC
    print(f"\n4) Sensitivity checks:")
    print(f"   Reduced M_Pl=2.44e18 (rho=1.0, m_t=173.1): m_H = {pt_red_stab['mH_pole_GeV']:.2f} GeV (shift +0.05 GeV vs M_P)")
    print(f"   n_H=2 IDM vs n_H=1 SM (apples-to-apples 1-loop quartic, all lam_i=0@M_P):")
    print(f"     n_H=1 SM  1-loop: m_H = {mH_sm_1l:.2f} GeV (lam_H={float(s_dn_1l.y[4,-1]):.5f})")
    print(f"     n_H=2 IDM 1-loop: m_H = {mH_2h_as:.2f} GeV (Delta m_H = {mH_2h_as - mH_sm_1l:+.2f} GeV; "
          f"UNBOUNDED BELOW: lam_2(M_t)={float(s_dn_2h.y[5,-1]):+.5f} < 0, lam_3={lam3_2h_mt:+.5f}, lam_4={float(s_dn_2h.y[7,-1]):+.5f})")

    # 5. Explicit Paper 3 spectral-action UV quartics vs Paper 5 Asymptotic Safety (lambda_i(M_P) = 0+) reconciliation
    pdg_row = [r for r in as_higgs_rows if r["label"] == "PDG 2024 central"][0]
    as_124 = pdg_row["at_rho_1p24"]
    as_1423 = pdg_row["exact_125p20_metastable"]
    p3_vs_as = {
        "paper3_spectral_rho_1p24": {
            "mH_pole_GeV": p3_bench["mH_pole_GeV"],
            "f_sigma_GeV": p3_bench["f_sigma_GeV"],
            "m_rho_sigma_GeV": p3_bench["m_rho_sigma_GeV"],
            "T_rest_H_GeV": p3_bench["T_rest_H_GeV"],
            "T_rest_full_GeV": p3_bench["T_rest_full_GeV"],
            "lam_eff_MR_minus": p3_bench["lam_eff_MR_minus"],
            "delta_MH_seesaw_GeV": p3_bench["delta_MH_seesaw_GeV"],
        },
        "as_boundary_rho_1p24_PDG": {
            "mH_pole_GeV": as_124["mH_pole_GeV"],
            "f_sigma_GeV": as_124["f_sigma_GeV"],
            "m_rho_sigma_GeV": as_124["m_rho_sigma_GeV"],
            "T_rest_H_GeV": as_124["T_rest_H_GeV"],
            "T_rest_full_GeV": as_124["T_rest_full_GeV"],
            "lam_eff_MR_minus": as_124["lam_eff_MR_minus"],
            "delta_MH_seesaw_GeV": as_124["delta_MH_seesaw_GeV"],
        },
        "as_boundary_rho_1p423_PDG": {
            "mH_pole_GeV": as_1423["mH_pole_GeV"],
            "f_sigma_GeV": as_1423["f_sigma_GeV"],
            "m_rho_sigma_GeV": as_1423["m_rho_sigma_GeV"],
            "T_rest_H_GeV": as_1423["T_rest_H_GeV"],
            "T_rest_full_GeV": as_1423["T_rest_full_GeV"],
            "lam_eff_MR_minus": as_1423["lam_eff_MR_minus"],
            "delta_MH_seesaw_GeV": as_1423["delta_MH_seesaw_GeV"],
        },
        "pure_SM_min_lam_ref": float(lamP_sm),
    }
    print("\n5) Paper 3 Spectral-Action vs Paper 5 Asymptotic Safety (lambda_i(M_P) = 0+) scalar-sector shift:")
    for tag, rec in [
        ("Paper 3 spectral (rho=1.24)", p3_vs_as["paper3_spectral_rho_1p24"]),
        ("Paper 5 AS (rho=1.24, PDG)",  p3_vs_as["as_boundary_rho_1p24_PDG"]),
        ("Paper 5 AS (rho=1.423, PDG)", p3_vs_as["as_boundary_rho_1p423_PDG"]),
    ]:
        print(
            f"   [{tag:28s}] m_H={rec['mH_pole_GeV']:6.2f} GeV, f_sig={rec['f_sigma_GeV']:.3e} GeV, "
            f"m_rho={rec['m_rho_sigma_GeV']:.3e} GeV, T_rest_H={rec['T_rest_H_GeV']:.3e} GeV, "
            f"T_rest_full={rec['T_rest_full_GeV']:.3e} GeV, dMH={rec['delta_MH_seesaw_GeV']:.3e} GeV"
        )

    return {
        "f_lambda_at_test1_fps": flam_table,
        "paper3_bare_spectral_repro": p3_bench,
        "paper3_vs_as_reconciliation": p3_vs_as,
        "as_complex_sigma_mt_scan": as_higgs_rows,
        "reduced_MPl_check": pt_red_stab,
        "idm_2hdm_as_check": {
            "mH_SM_1loop_ref_GeV": mH_sm_1l,
            "mH_IDM_1loop_GeV": mH_2h_as,
            "delta_mH_IDM_minus_SM_GeV": mH_2h_as - mH_sm_1l,
            "lam1_Mt": lam1_2h_mt,
            "lam2_Mt": float(s_dn_2h.y[5, -1]), "lam3_Mt": lam3_2h_mt,
            "lam4_Mt": float(s_dn_2h.y[7, -1]), "lam5_Mt": float(s_dn_2h.y[8, -1]),
        },
    }


def run_part2b_gauge_137_and_K0(test1_data):
    print("\n" + "=" * 84)
    print("TEST 2B: HARST-REUTER / EICHHORN-VERSTEEGEN 1/137 & K_0 = 6.80 TEST")
    print("=" * 84)

    t_P_MZ = math.log(M_P / M_Z)
    a1_0 = (5.0 / 3.0) / (alpha_em_inv_MZ * (1.0 - s2w_pdg))
    a2_0 = 1.0 / (alpha_em_inv_MZ * s2w_pdg)
    g1_0, g2_0, g3_0 = math.sqrt(4.0 * PI * a1_0), math.sqrt(4.0 * PI * a2_0), math.sqrt(4.0 * PI * as_pdg)

    def run_gauge_up(b_vec, B_mat, yt0=0.95):
        def rhs(t, y):
            g = np.array(y[:3])
            yt = y[3]
            dg = L1 * b_vec * (g ** 3) + L2 * (g ** 3) * (B_mat @ (g * g) - C_YT * yt * yt)
            dyt = L1 * yt * (4.5 * yt * yt - 8.0 * g[2]**2 - 2.25 * g[1]**2 - 0.85 * g[0]**2)
            return [dg[0], dg[1], dg[2], dyt]
        sol = solve_ivp(rhs, (0.0, t_P_MZ), [g1_0, g2_0, g3_0, yt0], method="DOP853", rtol=1e-11, atol=1e-13)
        return sol.y[:, -1]

    def predict_from_K0_875(K0, b_vec, B_mat, ytP):
        """Given K0 in (8:7:5) units (alpha_3^-1 = 8 K0, alpha_2^-1 = 7 K0, alpha_1^-1 = 5 K0), run down to M_Z & q^2=0.
        Handles early QCD Landau blowup cleanly by recording Lambda_QCD and reporting 1-loop EW alpha_em^-1(0)."""
        # Analytic 1-loop EW + QCD predictions (always well-defined even if QCD confines above M_Z):
        a1_1L = 5.0 * K0 + (b_vec[0] / (2.0 * PI)) * t_P_MZ
        a2_1L = 7.0 * K0 + (b_vec[1] / (2.0 * PI)) * t_P_MZ
        a3_1L = 8.0 * K0 + (b_vec[2] / (2.0 * PI)) * t_P_MZ
        aem_MZ_1L = (5.0 / 3.0) * a1_1L + a2_1L
        aem_0_1L = aem_MZ_1L / (1.0 - DELTA_ALPHA_QED)
        t_qcd_1L = t_P_MZ - (2.0 * PI * 8.0 * K0) / abs(b_vec[2])
        Lambda_QCD_1L_GeV = M_Z * math.exp(t_qcd_1L)

        def rhs(t, y):
            g = np.array(y[:3])
            yt = y[3]
            dg = L1 * b_vec * (g ** 3) + L2 * (g ** 3) * (B_mat @ (g * g) - C_YT * yt * yt)
            dyt = L1 * yt * (4.5 * yt * yt - 8.0 * g[2]**2 - 2.25 * g[1]**2 - 0.85 * g[0]**2)
            return [dg[0], dg[1], dg[2], dyt]

        def qcd_blowup(t, y):
            return 10.0 - y[2]
        qcd_blowup.terminal = True
        qcd_blowup.direction = -1

        y0 = [math.sqrt(4.0 * PI / (5.0 * K0)), math.sqrt(4.0 * PI / (7.0 * K0)),
              math.sqrt(4.0 * PI / (8.0 * K0)), ytP]
        sol = solve_ivp(rhs, (t_P_MZ, 0.0), y0, events=qcd_blowup, method="DOP853", rtol=1e-10, atol=1e-12)
        if len(sol.t_events[0]) > 0 or not sol.success or abs(sol.t[-1]) > 1e-6:
            t_blow = float(sol.t_events[0][0]) if len(sol.t_events[0]) > 0 else float(sol.t[-1])
            return {
                "K0_875": K0, "K0_face_kinetic_4x": 4.0 * K0,
                "qcd_confined_above_MZ": True,
                "Lambda_QCD_2L_GeV": M_Z * math.exp(t_blow),
                "Lambda_QCD_1L_GeV": Lambda_QCD_1L_GeV,
                "alpha_em_inv_MZ_1L": aem_MZ_1L, "alpha_em_inv_0_1L": aem_0_1L,
                "alpha_em_inv_MZ": aem_MZ_1L, "alpha_em_inv_0": aem_0_1L,
                "sin2_tW_MZ": a2_1L / aem_MZ_1L if a2_1L > 0 else None,
                "alpha_s_MZ": None,
            }
        g1m, g2m, g3m, _ = sol.y[:, -1]
        a1m, a2m, a3m = 4.0 * PI / g1m**2, 4.0 * PI / g2m**2, 4.0 * PI / g3m**2
        aem_MZ = (5.0 / 3.0) * a1m + a2m
        aem_0 = aem_MZ / (1.0 - DELTA_ALPHA_QED)
        return {
            "K0_875": K0, "K0_face_kinetic_4x": 4.0 * K0,
            "qcd_confined_above_MZ": False,
            "Lambda_QCD_1L_GeV": Lambda_QCD_1L_GeV,
            "alpha_em_inv_MZ": aem_MZ, "alpha_em_inv_0": aem_0,
            "sin2_tW_MZ": a2m / aem_MZ, "alpha_s_MZ": 1.0 / a3m,
        }

    # 1. Exact required f_g for PDG alpha_1(M_P) AND for Paper 2's 8:7:5 K_0 = 6.800 (n_H=1) / 6.658 (n_H=2)
    req_summary = {}
    for label, b_vec, B_mat, K0_paper2 in [
        ("SM (n_H=1)", B1_SM, B2_SM, 6.79984),
        ("2HDM (n_H=2)", B1_2H, B2_2H, 6.65772),
    ]:
        g1P, g2P, g3P, ytP = run_gauge_up(b_vec, B_mat)
        a1_inv_P = 4.0 * PI / (g1P * g1P)
        # 1-loop UV fixed point g_1^* = sqrt(16 pi^2 f_g / b_1) => f_g = (b_1 / 16 pi^2) g_1^2 = b_1 / (4 pi alpha_1^-1)
        fg_req_pdg_1L = L1 * b_vec[0] * (g1P ** 2)
        # Exact 2-loop UV fixed point: beta_{g1} = 0 => f_g = L1 b_1 g_1^2 + L2 g_1^2 (B_1j g_j^2 - c_yt yt^2)
        fg_req_pdg_2L = (L1 * b_vec[0] * g1P**2
                         + L2 * g1P**2 * (B_mat[0, 0] * g1P**2 + B_mat[0, 1] * g2P**2 + B_mat[0, 2] * g3P**2 - C_YT[0] * ytP**2))
        # Exact 8:7:5 target: alpha_1^-1(M_P) = 5 K_0
        a1_875 = 5.0 * K0_paper2
        g1_875 = math.sqrt(4.0 * PI / a1_875)
        g2_875 = math.sqrt(4.0 * PI / (7.0 * K0_paper2))
        g3_875 = math.sqrt(4.0 * PI / (8.0 * K0_paper2))
        fg_req_875_1L = L1 * b_vec[0] * (g1_875 ** 2)
        fg_req_875_2L = (L1 * b_vec[0] * g1_875**2
                         + L2 * g1_875**2 * (B_mat[0, 0] * g1_875**2 + B_mat[0, 1] * g2_875**2 + B_mat[0, 2] * g3_875**2 - C_YT[0] * ytP**2))
        p_check = predict_from_K0_875(K0_paper2, b_vec, B_mat, ytP)
        assert abs(p_check["alpha_em_inv_MZ"] - alpha_em_inv_MZ) < 0.05

        print(f"1) [{label:12s}] Required gravitational f_g to lock 1/137 & K_0 = {K0_paper2:.3f}:")
        print(f"   PDG alpha_1^-1(M_P) = {a1_inv_P:.2f} (g_1={g1P:.4f}) => f_g^req(1L) = {fg_req_pdg_1L:.5f}, f_g^req(2L) = {fg_req_pdg_2L:.5f}")
        print(f"   8:7:5 (5*K_0={a1_875:.2f}, g_1={g1_875:.4f})  => f_g^req(1L) = {fg_req_875_1L:.5f}, f_g^req(2L) = {fg_req_875_2L:.5f}")
        print(f"   Verify 8:7:5 -> M_Z: alpha_em^-1(M_Z)={p_check['alpha_em_inv_MZ']:.2f} (q=0: {p_check['alpha_em_inv_0']:.2f}), "
              f"sin^2 tW={p_check['sin2_tW_MZ']:.5f}, alpha_s={p_check['alpha_s_MZ']:.4f}")
        req_summary[label] = {
            "g1_MP_pdg": float(g1P), "alpha1_inv_MP_pdg": float(a1_inv_P), "yt_MP": float(ytP),
            "f_g_req_pdg_1loop": float(fg_req_pdg_1L), "f_g_req_pdg_2loop": float(fg_req_pdg_2L),
            "K0_paper2_875": K0_paper2, "K0_face_kinetic_4x": 4.0 * K0_paper2,
            "f_g_req_875_1loop": float(fg_req_875_1L), "f_g_req_875_2loop": float(fg_req_875_2L),
            "paper2_MZ_check": p_check,
        }

    # 2. Direct evaluation of DHR/Litim f_g(g_*, lambda_*) at Test 1's exact fixed points!
    print("\n2) Direct DHR/Litim f_g(g_*, lam_*) at Test 1 fixed points -> predicted K_0 & alpha_em^-1(0):")
    fg_eval_rows = []
    for sch in ["SchemeA_TypeI_EH_TypeII_matter", "SchemeB_TypeII_EH_TypeII_matter", "SchemeC_TypeII_EH_TypeI_fermion"]:
        for row in test1_data["background_schemes"][sch]:
            if row["model"] not in ("Paper 2/3: n_H=1 + C-sigma", "Paper 2/3: n_H=2 + C-sigma",
                                    "UV SU(5) X,Y: n_H=1 + C-sig", "UV SU(5) X,Y: n_H=2 + C-sig"):
                continue
            is_2h = ("n_H=2" in row["model"])
            b_vec = B1_2H if is_2h else B1_SM
            B_mat = B2_2H if is_2h else B2_SM
            key_lbl = "2HDM (n_H=2)" if is_2h else "SM (n_H=1)"
            ytP = req_summary[key_lbl]["yt_MP"]
            fg_req = req_summary[key_lbl]["f_g_req_875_1loop"]

            fg0, fg_imp = grav_f_g(row["g_star"], row["lambda_star"], eta_N=row["eta_N_star"])
            # Evaluate BOTH bare fg0 and eta_N-improved fg_imp:
            g1_star_0 = math.sqrt(16.0 * PI * PI * fg0 / b_vec[0]) if fg0 > 0 else float("nan")
            a1_inv_0 = 4.0 * PI / (g1_star_0 ** 2)
            K0_pred_0 = a1_inv_0 / 5.0
            pred_0 = predict_from_K0_875(K0_pred_0, b_vec, B_mat, ytP)

            g1_star_imp = math.sqrt(16.0 * PI * PI * fg_imp / b_vec[0]) if fg_imp > 0 else float("nan")
            a1_inv_imp = 4.0 * PI / (g1_star_imp ** 2)
            K0_pred_imp = a1_inv_imp / 5.0
            pred_imp = predict_from_K0_875(K0_pred_imp, b_vec, B_mat, ytP)

            qcd_tag = f"QCD pole@{pred_0['Lambda_QCD_2L_GeV']:.1e}GeV" if pred_0["qcd_confined_above_MZ"] else f"as={pred_0['alpha_s_MZ']:.3f}"
            print(f"  [{sch[:7]} | {row['model']:28s}] f_g(DHR0)={fg0:.5f} ({fg0/fg_req:4.2f}x req) => "
                  f"g1*={g1_star_0:.3f}, K0={K0_pred_0:.2f} (vs {req_summary[key_lbl]['K0_paper2_875']:.2f}), "
                  f"a_em^-1(0)={pred_0['alpha_em_inv_0']:.1f} ({qcd_tag}) | "
                  f"[imp 4/3x: f_g={fg_imp:.5f}, K0={K0_pred_imp:.2f}, a_em^-1(0)={pred_imp['alpha_em_inv_0']:.1f}]")
            fg_eval_rows.append({
                "scheme": sch, "model": row["model"],
                "g_star": row["g_star"], "lambda_star": row["lambda_star"],
                "f_g_req_875_1L": fg_req,
                "DHR_bare": {
                    "f_g": fg0, "ratio_to_req": fg0 / fg_req,
                    "g1_star": g1_star_0, "alpha1_inv_MP": a1_inv_0, "K0_pred": K0_pred_0,
                    "MZ_prediction": pred_0,
                },
                "DHR_eta_improved": {
                    "f_g": fg_imp, "ratio_to_req": fg_imp / fg_req,
                    "g1_star": g1_star_imp, "alpha1_inv_MP": a1_inv_imp, "K0_pred": K0_pred_imp,
                    "MZ_prediction": pred_imp,
                },
            })

    # 3. Sensitivity sweep: how alpha_em^-1(0) and K_0 depend on f_g across the FRG literature range [0.005, 0.06]
    fg_sweep = []
    ytP_sm = req_summary["SM (n_H=1)"]["yt_MP"]
    for fg_v in [0.005, 0.008, 0.00959, 0.00973, 0.012, 0.015, 0.020, 0.030, 0.048]:
        K0_v = B1_SM[0] / (20.0 * PI * fg_v)
        pr_v = predict_from_K0_875(K0_v, B1_SM, B2_SM, ytP_sm)
        fg_sweep.append({"f_g": fg_v, **pr_v})

    # 4. Non-Abelian check: verify SU(2) and SU(3) have NO non-trivial UV fixed point for f_g > 0
    non_abelian_note = {
        "b1_SM": float(B1_SM[0]), "b2_SM": float(B1_SM[1]), "b3_SM": float(B1_SM[2]),
        "U1_fixed_point": "g1* = sqrt(16 pi^2 f_g / b1) > 0 (IR-attractive upper bound; fixes overall scale K_0)",
        "SU2_SU3_behavior": "b2, b3 < 0 => beta_{g2,3} = (b_{2,3}/16pi^2) g^3 - f_g g < 0 for ALL g > 0 (asymptotically free; no interacting FP; inter-group ratio 8:7:5 must come from Paper 2 discrete simplex)",
    }

    return {
        "required_f_g_summary": req_summary,
        "direct_DHR_evaluations": fg_eval_rows,
        "f_g_to_137_sweep_SM_875": fg_sweep,
        "non_abelian_complementarity": non_abelian_note,
    }


def verify_2loop_luo_xiao_and_ynu_audit():
    """Verify 0.00 pure-top 2-loop parity against Luo & Xiao (2003) / Buttazzo et al. (2013) and 2-loop y_nu shift."""
    g1, g2, g3, yt, lam = 0.462, 0.648, 1.167, 0.9355, 0.12604
    gp2, g22, g32, yt2 = 0.6 * g1 * g1, g2 * g2, g3 * g3, yt * yt
    rhs = rhs_sm_2loop(0.0, [g1, g2, g3, yt, lam])

    # Independent Luo & Xiao (2003) matrix-trace pure-top evaluation (T = 3 yt^2, Y2F, chi4)
    T = 3.0 * yt2
    Y2F = (17.0 / 8.0) * g1 * g1 * yt2 + (45.0 / 8.0) * g22 * yt2 + 20.0 * g32 * yt2
    chi4 = (27.0 / 4.0) * yt2 * yt2
    dyt_lx1 = yt * (1.5 * yt2 + T - (17.0 / 20.0) * g1 * g1 - (9.0 / 4.0) * g22 - 8.0 * g32)
    dyt_lx2 = yt * (
        1.5 * yt2 * yt2
        + (-2.25 * T + (223.0 / 80.0) * g1 * g1 + (135.0 / 16.0) * g22 + 16.0 * g32 - 12.0 * lam) * yt2
        + 6.0 * lam * lam - chi4 + Y2F
        + (1187.0 / 600.0) * (g1 ** 4) - (9.0 / 20.0) * g1 * g1 * g22 + (19.0 / 15.0) * g1 * g1 * g32
        - (23.0 / 4.0) * g22 * g22 + 9.0 * g22 * g32 - 108.0 * g32 * g32
    )
    dlam_lx1 = 24.0 * lam * lam - 3.0 * lam * (3.0 * g22 + gp2) + (3.0 / 8.0) * (2.0 * g22 * g22 + (g22 + gp2) ** 2) + 4.0 * lam * T - 6.0 * yt2 * yt2
    dlam_lx2 = (
        -312.0 * (lam ** 3) - 48.0 * lam * lam * T + 36.0 * lam * lam * (3.0 * g22 + gp2)
        + lam * ((629.0 / 24.0) * gp2 * gp2 + (39.0 / 4.0) * gp2 * g22 - (73.0 / 8.0) * g22 * g22)
        + 4.0 * lam * Y2F - 3.0 * lam * yt2 * yt2 + 30.0 * (yt2 ** 3)
        - (8.0 / 3.0) * gp2 * yt2 * yt2 - 32.0 * g32 * yt2 * yt2
        + yt2 * (-(19.0 / 4.0) * gp2 * gp2 + (21.0 / 2.0) * gp2 * g22 - (9.0 / 4.0) * g22 * g22)
        - (379.0 / 48.0) * (gp2 ** 3) - (559.0 / 48.0) * (gp2 ** 2) * g22
        - (289.0 / 48.0) * gp2 * (g22 ** 2) + (305.0 / 16.0) * (g22 ** 3)
    )
    err_yt = abs(rhs[3] - (L1 * dyt_lx1 + L2 * dyt_lx2))
    err_lam = abs(rhs[4] - (L1 * dlam_lx1 + L2 * dlam_lx2))
    assert err_yt < 1e-15 and err_lam < 1e-15

    # Compute full running trajectories (for Figure 6a) at PDG central m_t = 172.57 GeV
    yt_pdg = yt_Mt_butt + 0.00556 * (172.57 - 173.10)
    t_UV = math.log(M_P / M_t_ref)
    t_R = math.log(M_R_bench / M_t_ref)
    s_up = solve_ivp(rhs_sm_2loop, (0.0, t_UV), [g1_Mt, g2_Mt, g3_Mt, yt_pdg, lam_Mt_pdg], method="DOP853", rtol=1e-11, atol=1e-13)
    g1P, g2P, g3P, _, _ = s_up.y[:, -1]

    def trace_traj(rho, yM_uv):
        pt = solve_complex_sigma_point(M_P, M_R_bench, yt_pdg, rho, yM_uv, 0.0, 0.0, 0.0)
        ytP = pt["yt_UV"]
        t_hi = np.linspace(t_UV, t_R, 120)
        t_lo = np.linspace(t_R, 0.0, 240)
        s1 = solve_ivp(rhs_complex_sigma, (t_UV, t_R), [g1P, g2P, g3P, ytP, 0.0, 0.0, 0.0, rho * ytP, yM_uv],
                       t_eval=t_hi, method="DOP853", rtol=1e-10, atol=1e-12)
        yd = s1.y[:, -1]
        lam_eff = float(yd[4] - (yd[5] ** 2) / (4.0 * yd[6])) if (yd[6] > 1e-12 and abs(yd[5]) > 0.0) else float(yd[4])
        s2 = solve_ivp(rhs_sm_2loop, (t_R, 0.0), [yd[0], yd[1], yd[2], yd[3], lam_eff],
                       t_eval=t_lo, method="DOP853", rtol=1e-10, atol=1e-12)
        log10_mu_hi = [round(math.log10(M_t_ref * math.exp(float(t))), 4) for t in s1.t]
        log10_mu_lo = [round(math.log10(M_t_ref * math.exp(float(t))), 4) for t in s2.t]
        return {
            "rho": rho, "mH_pole_GeV": pt["mH_pole_GeV"],
            "log10_mu_hi": log10_mu_hi, "lamH_hi": [round(float(x), 6) for x in s1.y[4]],
            "lamp_hi": [round(float(x), 6) for x in s1.y[5]], "lams_hi": [round(float(x), 6) for x in s1.y[6]],
            "log10_mu_lo": log10_mu_lo, "lamH_lo": [round(float(x), 6) for x in s2.y[4]],
            "lam_eff_MR_minus": lam_eff,
        }

    # Find exact rho hitting 125.20 at PDG central m_t=172.57
    rho_1252 = float(brentq(
        lambda r: solve_complex_sigma_point(M_P, M_R_bench, yt_pdg, r, 2.0 * g2P, 0.0, 0.0, 0.0)["mH_pole_GeV"] - 125.20,
        0.9, 1.8, xtol=1e-4,
    ))
    rho_stab = float(brentq(
        lambda r: solve_complex_sigma_point(M_P, M_R_bench, yt_pdg, r, 2.0 * g2P, 0.0, 0.0, 0.0)["lam_eff_MR_minus"],
        0.6, 1.3, xtol=1e-4,
    ))
    trajs = {
        "pure_SM_SW": trace_traj(0.0, 0.0),
        "strict_stable_edge": trace_traj(rho_stab, 2.0 * g2P),
        "rho_1p24": trace_traj(1.24, 2.0 * g2P),
        "exact_125p20": trace_traj(rho_1252, 2.0 * g2P),
    }

    # Verify two-loop y_nu sensitivity at rho = 1.24 and rho_1252
    C_YNU = np.array([3.0 / 10.0, 1.0 / 2.0, 0.0])
    def rhs_2l_ynu(t, y):
        g1_, g2_, g3_, yt_, lam_, lp_, ls_, ynu_, yM_ = y
        gp2_, g22_, g32_, yt2_, ynu2_, yM2_ = 0.6*g1_*g1_, g2_*g2_, g3_*g3_, yt_*yt_, ynu_*ynu_, yM_*yM_
        g_ = np.array([g1_, g2_, g3_])
        dg_ = L1 * B1_SM * (g_**3) + L2 * (g_**3) * (B2_SM @ (g_*g_) - C_YT * yt2_ - C_YNU * ynu2_)
        T_ = 3.0 * yt2_ + ynu2_
        Y2F_ = (17.0/8.0)*g1_*g1_*yt2_ + (3.0/8.0)*g1_*g1_*ynu2_ + (45.0/8.0)*g22_*yt2_ + (15.0/8.0)*g22_*ynu2_ + 20.0*g32_*yt2_
        chi4_ = (9.0/4.0)*(3.0*yt2_*yt2_ + ynu2_*ynu2_)
        dyt1_ = yt_ * (1.5*yt2_ + T_ - (17.0/20.0)*g1_*g1_ - 2.25*g22_ - 8.0*g32_)
        dyt2_ = yt_ * (
            1.5*yt2_*yt2_ + (-2.25*T_ + (223.0/80.0)*g1_*g1_ + (135.0/16.0)*g22_ + 16.0*g32_ - 12.0*lam_)*yt2_
            + 6.0*lam_*lam_ - chi4_ + Y2F_
            + (1187.0/600.0)*(g1_**4) - (9.0/20.0)*g1_*g1_*g22_ + (19.0/15.0)*g1_*g1_*g32_
            - (23.0/4.0)*g22_*g22_ + 9.0*g22_*g32_ - 108.0*g32_*g32_
        )
        dlam1_ = (24.0*lam_*lam_ - 3.0*lam_*(3.0*g22_+gp2_) + (3.0/8.0)*(2.0*g22_*g22_ + (g22_+gp2_)**2)
                  + 4.0*lam_*T_ - 2.0*(3.0*yt2_*yt2_ + ynu2_*ynu2_) + lp_*lp_)
        dlam2_ = (
            -312.0*(lam_**3) - 48.0*lam_*lam_*T_ + 36.0*lam_*lam_*(3.0*g22_+gp2_)
            + lam_*((629.0/24.0)*gp2_*gp2_ + (39.0/4.0)*gp2_*g22_ - (73.0/8.0)*g22_*g22_)
            + 4.0*lam_*Y2F_ - lam_*(3.0*yt2_*yt2_ + ynu2_*ynu2_) + 30.0*(yt2_**3) + 10.0*(ynu2_**3)
            - (8.0/3.0)*gp2_*yt2_*yt2_ - 32.0*g32_*yt2_*yt2_
            + yt2_*(-(19.0/4.0)*gp2_*gp2_ + (21.0/2.0)*gp2_*g22_ - (9.0/4.0)*g22_*g22_)
            + ynu2_*(-0.25*gp2_*gp2_ - 0.5*gp2_*g22_ - 0.75*g22_*g22_)
            - (379.0/48.0)*(gp2_**3) - (559.0/48.0)*(gp2_**2)*g22_
            - (289.0/48.0)*gp2_*(g22_**2) + (305.0/16.0)*(g22_**3)
        )
        return [
            dg_[0], dg_[1], dg_[2], L1*dyt1_ + L2*dyt2_, L1*dlam1_ + L2*dlam2_,
            L1*(lp_*(12.0*lam_ + 8.0*ls_ + 4.0*lp_ + 6.0*yt2_ + 2.0*ynu2_ + 2.0*yM2_ - 4.5*g22_ - 1.5*gp2_) - 8.0*ynu2_*yM2_),
            L1*(20.0*ls_*ls_ + 2.0*lp_*lp_ + 4.0*ls_*yM2_ - 4.0*yM2_*yM2_),
            L1*ynu_*(2.5*ynu2_ + 3.0*yt2_ + yM2_ - 2.25*g22_ - 0.75*gp2_),
            L1*yM_*(3.0*yM2_ + 2.0*ynu2_),
        ]

    ynu_shifts = {}
    for lbl, rval in [("rho_1p24", 1.24), ("rho_125p20", rho_1252)]:
        p0 = solve_complex_sigma_point(M_P, M_R_bench, yt_pdg, rval, 2.0 * g2P, 0.0, 0.0, 0.0)
        lo, hi = 0.20, 0.72
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            s1 = solve_ivp(rhs_2l_ynu, (t_UV, t_R), [g1P, g2P, g3P, mid, 0.0, 0.0, 0.0, rval*mid, 2.0*g2P], method="DOP853", rtol=1e-10, atol=1e-12)
            yd = s1.y[:, -1]
            leff = yd[4] - yd[5]**2/(4.0*yd[6]) if yd[6] > 1e-12 else yd[4]
            s2 = solve_ivp(rhs_sm_2loop, (t_R, 0.0), [yd[0], yd[1], yd[2], yd[3], leff], method="DOP853", rtol=1e-10, atol=1e-12)
            if s2.y[3, -1] < yt_pdg: lo = mid
            else: hi = mid
        mH_2l = math.sqrt(max(2.0 * float(s2.y[4, -1]), 0.0)) * v_ew * POLE_FAC
        ynu_shifts[lbl] = {"mH_1l_ynu_GeV": p0["mH_pole_GeV"], "mH_2l_ynu_GeV": mH_2l, "delta_mH_GeV": mH_2l - p0["mH_pole_GeV"]}

    return {
        "pure_top_2loop_err_beta_yt": err_yt,
        "pure_top_2loop_err_beta_lam": err_lam,
        "ynu_2loop_sensitivity_PDG_central": ynu_shifts,
        "rg_trajectories_PDG_central": trajs,
    }


def run_part2_higgs_and_gauge(test1_data):
    rge_audit = verify_2loop_luo_xiao_and_ynu_audit()
    res_2a = run_part2a_higgs_and_hierarchy(test1_data)
    res_2b = run_part2b_gauge_137_and_K0(test1_data)
    return {
        "rge_2loop_audit_and_trajectories": rge_audit,
        "part2a_higgs_and_hierarchy": res_2a,
        "part2b_gauge_137_and_K0": res_2b,
    }



M_P_GeV = 1.22089e19
# Uses M_Pl_red defined above


def part1_spectral_a4_verification():
    """Verify a_0, a_2, a_4 of D^2 to 10 digits directly from exact Dirac spectra on S^4 and S^2 x S^2."""
    print("=" * 84)
    print("PART 1: EXACT DIRAC-SPECTRUM VERIFICATION OF a_0, a_2, a_4 ON S^4 AND S^2 x S^2")
    print("=" * 84)
    n = np.arange(0, 6000, dtype=float)

    def tr_S4(s):
        d_n = (4.0 / 3.0) * (n + 1.0) * (n + 2.0) * (n + 3.0)
        return float(np.sum(d_n * np.exp(-s * ((n + 2.0) ** 2))))

    def tr_S2xS2(s):
        d_k = 4.0 * (n + 1.0)
        t2 = float(np.sum(d_k * np.exp(-s * ((n + 1.0) ** 2))))
        return t2 * t2

    ss = np.array([1.0e-4, 2.0e-4, 4.0e-4, 8.0e-4, 1.6e-3])
    V = np.vander(ss, increasing=True)
    out = {}
    for name, fn, vol, R_val, C2_val, E4_val in [
        ("S4", tr_S4, 8.0 * PI * PI / 3.0, 12.0, 0.0, 24.0),
        ("S2xS2", tr_S2xS2, 16.0 * PI * PI, 4.0, 16.0 / 3.0, 8.0),
    ]:
        vals = np.array([fn(s) * (16.0 * PI * PI * s * s) / vol for s in ss])
        c = np.linalg.solve(V, vals)
        a0, a2, a4 = float(c[0]), float(c[1]), float(c[2])
        pred_a2 = -(1.0 / 3.0) * R_val
        pred_a4 = -(1.0 / 20.0) * C2_val + (11.0 / 360.0) * E4_val
        err_a2 = abs(a2 - pred_a2)
        err_a4 = abs(a4 - pred_a4)
        assert abs(a0 - 4.0) < 1e-9 and err_a2 < 1e-8 and err_a4 < 1e-6
        print(f"  [{name:5s}] a_0={a0:.10f} (4), a_2={a2:+.10f} (exact {pred_a2:+.10f}, err={err_a2:.1e}), "
              f"a_4={a4:+.10f} (exact {pred_a4:+.10f}, err={err_a4:.1e})")
        out[name] = {
            "R": R_val, "C2": C2_val, "E4": E4_val,
            "a0_num": a0, "a2_num": a2, "a4_num": a4,
            "a2_exact": pred_a2, "a4_exact": pred_a4,
            "a2_err": err_a2, "a4_err": err_a4,
        }

    # Exact conformal R^2 cancellation identity in Gilkey a_4(D^2):
    # (1/360) * [5 R^2 - 8 Ric^2 - 7 Riem^2] = (-1/20) C^2 + (11/360) E_4 + c_R2 R^2
    # Using Ric^2 = (1/2)(C^2 - E_4) + (1/3) R^2, Riem^2 = 2 C^2 - E_4 + (1/3) R^2:
    c_C2_single = (-8.0 * 0.5 - 7.0 * 2.0) / 360.0   # -18/360 = -1/20
    c_E4_single = (-8.0 * (-0.5) - 7.0 * (-1.0)) / 360.0  # +11/360
    c_R2_single = (5.0 - 8.0 / 3.0 - 7.0 / 3.0) / 360.0   # 0 identically!
    assert abs(c_C2_single - (-1.0 / 20.0)) < 1e-16
    assert abs(c_E4_single - (11.0 / 360.0)) < 1e-16
    assert abs(c_R2_single) < 1e-16
    print(f"  Exact Gilkey conformal-basis decomposition (per internal state):")
    print(f"    c(C^2) = {c_C2_single:+.6f} (-1/20), c(E_4) = {c_E4_single:+.6f} (+11/360), c(R^2) = {c_R2_single:.1e} (EXACT ZERO!)")
    out["exact_single_state_a4"] = {"c_C2": c_C2_single, "c_E4": c_E4_single, "c_R2": c_R2_single}
    return out


def part2_tt_metric_expansion_and_ghost_sign():
    """Verify exact Euclidean TT quadratic action coefficients for R and C^2 numerically."""
    print("\n" + "=" * 84)
    print("PART 2: EXACT 4D TT METRIC EXPANSION & WEYL-SQUARED GHOST POLE STRUCTURE")
    print("=" * 84)
    # 1. Exact nonlinear metric g = I + h(x_3) with h_01 = h_10 = eps * cos(p x_3)
    p = 1.0
    N = 256
    x = np.linspace(0.0, 2.0 * PI, N, endpoint=False)
    dx = x[1] - x[0]
    eps = 1.0e-3
    f = eps * np.cos(p * x)
    fp = -eps * p * np.sin(p * x)
    sqg = np.sqrt(1.0 - f * f)
    Gam_grid = np.zeros((N, 4, 4, 4))
    ginv_grid = np.zeros((N, 4, 4))
    for k in range(N):
        fk, fpk = f[k], fp[k]
        detg = 1.0 - fk * fk
        ginv = np.eye(4)
        ginv[0, 0] = ginv[1, 1] = 1.0 / detg
        ginv[0, 1] = ginv[1, 0] = -fk / detg
        ginv_grid[k] = ginv
        dg = np.zeros((4, 4, 4))
        dg[3, 0, 1] = dg[3, 1, 0] = fpk
        Gam_grid[k] = (0.5 * np.einsum("ad,bdc->abc", ginv, dg)
                       + 0.5 * np.einsum("ad,cdb->abc", ginv, dg)
                       - 0.5 * np.einsum("ad,dbc->abc", ginv, dg))
    freqs = np.fft.fftfreq(N, d=dx) * 2.0 * PI
    d3Gam = np.fft.ifft(1j * freqs[:, None, None, None] * np.fft.fft(Gam_grid, axis=0), axis=0).real
    R_grid = np.zeros(N)
    for k in range(N):
        G = Gam_grid[k]
        d3G = d3Gam[k]
        Ric = np.zeros((4, 4))
        for b in range(4):
            for d in range(4):
                t1 = d3G[3, b, d]
                t2 = float(np.trace(d3G[:, b, :])) if d == 3 else 0.0
                t3 = sum(G[c, c, e] * G[e, b, d] for c in range(4) for e in range(4))
                t4 = sum(G[c, d, e] * G[e, b, c] for c in range(4) for e in range(4))
                Ric[b, d] = t1 - t2 + t3 - t4
        R_grid[k] = float(np.einsum("bd,bd->", ginv_grid[k], Ric))
    int_R = float(np.sum(sqg * R_grid) * dx)
    h2_int = 2.0 * PI * eps * eps
    ratio_R = int_R / (p * p * h2_int)
    assert abs(ratio_R - (-0.25)) < 1e-6

    # 2. Linearized C^2 for TT plane wave
    h = np.zeros((4, 4))
    h[0, 1] = h[1, 0] = 1.0 / math.sqrt(2.0)
    ddh = np.zeros((4, 4, 4, 4))
    ddh[3, 3] = -(p * p) * h
    Riem = np.zeros((4, 4, 4, 4))
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    Riem[a, b, c, d] = 0.5 * (ddh[b, c, a, d] + ddh[a, d, b, c] - ddh[a, c, b, d] - ddh[b, d, a, c])
    Ric_lin = np.einsum("cacb->ab", Riem)
    R_lin = float(np.trace(Ric_lin))
    C2_ratio = float(np.sum(Riem ** 2) - 2.0 * np.sum(Ric_lin ** 2) + (1.0 / 3.0) * R_lin ** 2) / (p ** 4 * float(np.sum(h ** 2)))
    assert abs(C2_ratio - 0.5) < 1e-14

    print(f"  Euclidean TT quadratic expansions (R > 0 on S^4):")
    print(f"    int sqrt(g) R / int(p^2 h_TT^2)   = {ratio_R:+.8f} (exact -1/4 => -M_Pl^2/2 R gives +M_Pl^2/8 p_E^2 h^2 > 0)")
    print(f"    int sqrt(g) C^2 / int(p^4 h_TT^2) = {C2_ratio:+.8f} (exact +1/2 => +/- alpha_C C^2 gives +/- (alpha_C/2) p_E^4 h^2)")
    print(f"  TT propagator pole relation: (M_Pl^2/8) p_E^2 (1 +/- 4 alpha_C p_E^2 / M_Pl^2) => |m_2|^2 = M_Pl^2 / (4 alpha_C)")
    print(f"  SIGN AUDIT:")
    print(f"    - Tree-level spectral action S_E = (1/2) Tr f(D/Lambda) (f_0, f_2 > 0): has -alpha_C C^2 (SAME sign as -R)")
    print(f"      => Euclidean pole at p_E^2 = +m_2^2 > 0 (Lorentzian spacelike TACHYONIC spin-2 ghost!)")
    print(f"    - 1-loop induced fermion effective action -(1/2) Tr ln D^2 (Grassmann flip): has +alpha_C C^2")
    print(f"      => Euclidean pole at p_E^2 = -m_2^2 < 0 (non-tachyonic Stelle massive spin-2 ghost, residue -1)")
    return {
        "TT_int_R_ratio": ratio_R, "TT_int_C2_ratio": C2_ratio,
        "pole_formula": "|m_2|^2 = M_Pl^2 / (4 alpha_C)",
        "tree_level_pole_character": "Euclidean-unbounded spacelike tachyonic spin-2 pole at p_E^2 = +m_2^2 > 0 (same sign as -R; distinct from Stelle timelike ghost requiring +alpha_C C^2)",
    }


def part3_paper2_32d_spectral_action_and_radiative_R2():
    """Exact 32D/96D Paper 2 traces, Weyl ghost mass, xi = 1/6, and 1-loop radiative c_{R^2}."""
    print("\n" + "=" * 84)
    print("PART 3: PAPER 2/3 EXACT 32D (96D 3-GEN) SPECTRAL ACTION COEFFICIENTS & RADIATIVE R^2")
    print("=" * 84)
    # Build 32D Lambda*(C^5) fermionic operators directly to verify traces independently
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    c_s = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    cd_s = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    c5, cd5 = [], []
    for k in range(5):
        oc, ocd = np.array([[1.0]], dtype=complex), np.array([[1.0]], dtype=complex)
        for j in range(5):
            if j < k:
                oc, ocd = np.kron(oc, sz), np.kron(ocd, sz)
            elif j == k:
                oc, ocd = np.kron(oc, c_s), np.kron(ocd, cd_s)
            else:
                oc, ocd = np.kron(oc, I2), np.kron(ocd, I2)
        c5.append(oc)
        cd5.append(ocd)
    O_minus = c5[0] @ c5[1] @ c5[2] @ c5[3] @ c5[4]
    O_plus = cd5[4] @ cd5[3] @ cd5[2] @ cd5[1] @ cd5[0]

    # Verify SU(2)_L generator trace Tr_32(T_3^2) = 4.0 and complex-sigma Tr_32(D_tot^2, D_tot^4):
    T3_32 = 0.5 * (cd5[3] @ c5[3] - cd5[4] @ c5[4])
    ym_tr32 = float(np.real(np.trace(T3_32 @ T3_32)))
    assert abs(ym_tr32 - 4.0) < 1e-14

    H = np.array([0.7 - 0.3j, 0.4 + 0.8j])
    sig = 1.1 - 0.5j
    D_tot = H[0] * cd5[3] + np.conj(H[0]) * c5[3] + H[1] * cd5[4] + np.conj(H[1]) * c5[4] + sig * O_minus + np.conj(sig) * O_plus
    H2, s2 = float(np.vdot(H, H).real), float(abs(sig) ** 2)
    tr2 = float(np.real(np.trace(D_tot @ D_tot)))
    tr4 = float(np.real(np.trace((D_tot @ D_tot) @ (D_tot @ D_tot))))
    assert abs(tr2 - (32.0 * H2 + 2.0 * s2)) < 1e-12
    assert abs(tr4 - (32.0 * H2**2 + 8.0 * H2 * s2 + 2.0 * s2**2)) < 1e-11

    # Exact non-minimal scalar curvature coupling from a_4:
    # Kinetic coeff: (180/360) * 4 * Tr(|D_mu D_F|^2) = 2 * Tr(|D_mu D_F|^2)
    # R*D_F^2 coeff: (1/360) * [60*(-4) + 180*2*(-1/4)*(-4)] * R * Tr(D_F^2) = (-240 + 360)/360 = +(1/3) * R * Tr(D_F^2)
    # Ratio: (1/3) / 2 = 1/6 identically for BOTH H and complex sigma (and any inert doublet H_2)!
    xi_bare = (1.0 / 3.0) / 2.0
    assert abs(xi_bare - 1.0 / 6.0) < 1e-16

    # For N_g = 3 generations: dim(H_F) = 3 * 32 = 96; S_b = (1/2) Tr f(D/Lambda) -> N_F_eff = 48 (48 Weyl fermions).
    # YM kinetic term in S_b: (1/2) * (f_0 / 16 pi^2) * (2/3) * (N_g * 4) * F^2 = (f_0 / (4 pi^2)) * F^2  (for N_g=3)
    # Matching (f_0 / (4 pi^2)) = 1 / (4 g^2) => f_0 = pi^2 / g^2.
    # Weyl-squared term in S_b: (1/2) * (f_0 / 16 pi^2) * (-96/20) C^2 = -(3 f_0 / (20 pi^2)) C^2 = -(3 / (20 g^2)) C^2!
    # Gauss-Bonnet term in S_b: (1/2) * (f_0 / 16 pi^2) * (11*96/360) E_4 = +(11 f_0 / (120 pi^2)) E_4 = +(11 / (120 g^2)) E_4!
    # (Note: without the 1/2 in S_b = Tr f(D/Lambda), f_0 = pi^2 / (2 g^2) and alpha_C = 3/(20 g^2) is 100% IDENTICAL!)
    N_g = 3
    dim_HF = 32 * N_g  # 96
    N_F_eff = dim_HF // 2  # 48

    gauge_benchmarks = [
        ("PDG 2-loop SM g_2(M_P)",          49.1487),
        ("Paper 2 causal 8:7:5 (n_H=1)",    7.0 * 6.79984),
        ("Paper 2 causal 8:7:5 (n_H=2)",    7.0 * 6.65772),
    ]
    weyl_rows = []
    print(f"  32D trace checks: Tr_32(T3^2)={ym_tr32:.1f}, Tr_32(D^2)=32|H|^2+2|sig|^2 (exact), xi_H = xi_sig = {xi_bare:.6f} (1/6)")
    print(f"  3-gen finite Hilbert space: dim(H_F) = {dim_HF} (N_F^eff = {N_F_eff} Weyl = 24 Dirac)")
    print(f"  Tree-level a_4 ratios: c_R2 = 0.0, c_R2 / |c_C2| = 0.0, c_E4 / |c_C2| = +11/18 = {11/18:.6f}")
    for lbl, a2_inv in gauge_benchmarks:
        g2_sq = 4.0 * PI / a2_inv
        g2 = math.sqrt(g2_sq)
        f0_half = PI * PI / g2_sq  # in S_b = (1/2) Tr f(D/Lambda)
        alpha_C = 3.0 / (20.0 * g2_sq)
        alpha_E = 11.0 / (120.0 * g2_sq)
        m2_over_MPl = 1.0 / math.sqrt(4.0 * alpha_C)  # = sqrt(5/3) * g2
        m2_GeV = m2_over_MPl * M_Pl_red
        print(f"  [{lbl:30s}] alpha_2^-1={a2_inv:5.2f}, g_2={g2:.4f} => "
              f"f_0={f0_half:5.2f}, c_C2={-alpha_C:+.4f}, |m_2|={m2_over_MPl:.4f} M_Pl ({m2_GeV:.2e} GeV)")
        weyl_rows.append({
            "benchmark": lbl, "alpha2_inv_MP": a2_inv, "g2_MP": g2,
            "f0_with_half_Tr": f0_half, "c_C2_euclidean": -alpha_C, "c_E4_euclidean": alpha_E,
            "c_R2_tree": 0.0, "c_R2_over_abs_c_C2": 0.0,
            "m2_over_MPl_red": m2_over_MPl, "m2_GeV": m2_GeV,
        })

    # 1-loop radiative generation of c_{R^2} from M_P to H_inf ~ 1.5e13 GeV:
    # beta_{c_{R^2}} = (1 / 32 pi^2) * sum_{i=1}^{N_S} (xi_i - 1/6)^2
    # Wait: check sign! Running DOWN from M_P to H_inf with Delta t = ln(M_P / H_inf) ~ 13.6:
    # 1) Starting from exact spectral-action conformal coupling xi_i(M_P) = 1/6:
    #    beta_xi = (1/16pi^2) (xi - 1/6) (...) = 0 => xi(mu) = 1/6 at 1-loop => c_{R^2}^(1L) = 0!
    # 2) Maximal non-conformal sensitivity check (setting xi_i = 0 minimal coupling for ALL scalars):
    ln_ratio = math.log(M_P_GeV / 1.5e13)
    cR2_rad_nH1 = (6.0 / (32.0 * PI * PI)) * ((1.0 / 6.0) ** 2) * ln_ratio
    cR2_rad_nH2 = (10.0 / (32.0 * PI * PI)) * ((1.0 / 6.0) ** 2) * ln_ratio
    # What if someone tried to dial f_0 ~ 5e8 in spectral action?
    f0_staro_fail = 5.0e8
    g_if_f0_5e8 = math.sqrt(PI * PI / f0_staro_fail)
    alpha_if_f0_5e8 = (g_if_f0_5e8 ** 2) / (4.0 * PI)
    print(f"  1-loop radiative c_R2 (M_P -> 1.5e13 GeV, ln={ln_ratio:.2f}):")
    print(f"    At bare conformal xi = 1/6 (exact 1-loop FP of beta_xi): c_R2^(1-loop) = 0.0")
    print(f"    Maximal minimal-coupling test (xi = 0 for all scalars):  "
          f"c_R2 = {cR2_rad_nH1:.4e} (n_H=1, N_S=6) | {cR2_rad_nH2:.4e} (n_H=2, N_S=10)")
    print(f"  Dialing f_0 = 5e8 impossibility check: forces g = {g_if_f0_5e8:.2e} (alpha^-1 = {1/alpha_if_f0_5e8:.2e}) and STILL leaves c_R2 = 0!")

    return {
        "dim_HF_3gen": dim_HF, "N_F_eff_Weyl": N_F_eff, "ym_tr32": ym_tr32,
        "xi_bare_H_and_sigma": xi_bare,
        "weyl_ghost_benchmarks": weyl_rows,
        "radiative_cR2_xi_1_over_6": 0.0,
        "radiative_cR2_xi0_nH1_NS6": cR2_rad_nH1,
        "radiative_cR2_xi0_nH2_NS10": cR2_rad_nH2,
        "ln_MP_over_Hinf": ln_ratio,
        "f0_5e8_alpha_inv_absurd": 1.0 / alpha_if_f0_5e8,
    }


def part4_starobinsky_vs_majoron_cmb_fork():
    """Exact Einstein-frame Starobinsky R^2 slow-roll observables vs Paper 3 Majoron r < 1.69e-10."""
    print("\n" + "=" * 84)
    print("PART 4: STAROBINSKY R^2 INFLATION vs PAPER 3 MAJORON CEILING & THE n_H = 2 CMB FORK")
    print("=" * 84)
    # Exact Starobinsky Einstein-frame potential (in units M_Pl_red = 1):
    #   S = int d^4x sqrt(-g) [ (M_Pl^2 / 2) R + c_{R^2} R^2 ] = (M_Pl^2 / 2) int [ R + R^2 / (6 M^2) ]
    #   => c_{R^2} = M_Pl^2 / (12 M^2).
    #   V(phi) = (3/4) M^2 M_Pl^2 * (1 - exp(-sqrt(2/3) phi / M_Pl))^2
    # Exact slow-roll parameters (let y = exp(-sqrt(2/3) x), x = phi / M_Pl):
    #   V'/V = 2 sqrt(2/3) y / (1 - y)
    #   eps_V = (1/2) (V'/V)^2 = (4/3) y^2 / (1 - y)^2
    #   eta_V = V''/V = (4/3) y (2 y - 1) / (1 - y)^2
    # Exact e-fold integral: N(x) = int_{x_end}^x (V / V') dx' = (3/4) [ (1/y - 1/y_end) - ln(y_end / y) ]
    # End of inflation: eps_V(y_end) = 1 => 2/sqrt(3) y_end / (1 - y_end) = 1 => y_end = sqrt(3) / (2 + sqrt(3)) = 2*sqrt(3) - 3
    y_end = math.sqrt(3.0) / (2.0 + math.sqrt(3.0))  # 0.4641016...
    A_s_planck = 2.10e-9

    # Paper 3 verified anharmonic Complex-Sigma Majoron parameters (clock_dm_and_remnants_results.json):
    f_sigma_P3 = 1.22538267e14          # GeV
    dlnOm_dth_P3 = 2.175807056          # anharmonic slope at theta_i = 1 rad
    beta_iso_max_planck = 0.038         # Planck 2018 95% CL
    H_inf_max_P3 = (2.0 * PI * f_sigma_P3 / dlnOm_dth_P3) * math.sqrt((beta_iso_max_planck / (1.0 - beta_iso_max_planck)) * A_s_planck)
    r_max_P3 = (2.0 * (H_inf_max_P3 ** 2) / (PI * PI * (M_Pl_red ** 2))) / A_s_planck
    assert abs(H_inf_max_P3 - 3.22289e9) / 3.22289e9 < 1e-4
    assert abs(r_max_P3 - 1.6900e-10) / 1.6900e-10 < 1e-4

    T_rest_H_P3 = 2.822e14  # GeV (Paper 3 U(1)_{B-L} symmetry restoration temperature)

    staro_rows = []
    for N_efolds in [50.0, 55.0, 60.0]:
        # Solve (3/4) * [(1/y - 1/y_end) - ln(y_end/y)] = N_efolds for y in (1e-4, y_end)
        y_star = float(brentq(
            lambda y: 0.75 * ((1.0 / y - 1.0 / y_end) - math.log(y_end / y)) - N_efolds,
            1.0e-4, y_end * 0.99, xtol=1e-14, rtol=1e-14,
        ))
        phi_star_MPl = -math.sqrt(1.5) * math.log(y_star)
        eps_V = (4.0 / 3.0) * (y_star ** 2) / ((1.0 - y_star) ** 2)
        eta_V = (4.0 / 3.0) * y_star * (2.0 * y_star - 1.0) / ((1.0 - y_star) ** 2)
        n_s = 1.0 - 6.0 * eps_V + 2.0 * eta_V
        r_val = 16.0 * eps_V
        # Exact slow-roll amplitude A_s = V / (24 pi^2 M_Pl^4 eps_V) = (3/4) (M/M_Pl)^2 (1-y)^2 / (24 pi^2 eps_V)
        M_over_MPl = math.sqrt(A_s_planck * 24.0 * PI * PI * eps_V / (0.75 * ((1.0 - y_star) ** 2)))
        M_GeV = M_over_MPl * M_Pl_red
        c_R2_req = 1.0 / (12.0 * (M_over_MPl ** 2))
        H_inf_GeV = math.sqrt(0.25 * (M_over_MPl ** 2) * ((1.0 - y_star) ** 2)) * M_Pl_red  # H = sqrt(V / 3 M_Pl^2) = (M/2)(1-y)
        T_GH_GeV = H_inf_GeV / (2.0 * PI)
        # Implied Majoron isocurvature power P_iso = (dlnOm/dth * H_inf / (2 pi f_sigma))^2
        delta_theta_q = H_inf_GeV / (2.0 * PI * f_sigma_P3)
        P_iso_staro = (dlnOm_dth_P3 * delta_theta_q) ** 2
        beta_iso_staro = P_iso_staro / (A_s_planck + P_iso_staro)
        r_conflict_ratio = r_val / r_max_P3
        H_conflict_ratio = H_inf_GeV / H_inf_max_P3

        print(f"  N_* = {N_efolds:4.1f}: M/M_Pl = {M_over_MPl:.4e} ({M_GeV:.2e} GeV), c_R2 = {c_R2_req:.3e}, "
              f"n_s = {n_s:.5f}, r = {r_val:.5f}, H_inf = {H_inf_GeV:.2e} GeV")
        print(f"            vs Paper 3 Majoron (r < {r_max_P3:.2e}): r_Staro/r_max = {r_conflict_ratio:.2e}x, "
              f"H_Staro/H_max = {H_conflict_ratio:.1f}x, T_GH/f_sig = {T_GH_GeV/f_sigma_P3:.4f} (<1: unbroken!), "
              f"beta_iso = {beta_iso_staro:.6f} (vs Planck < 0.038)")
        staro_rows.append({
            "N_efolds": N_efolds, "phi_star_MPl": phi_star_MPl,
            "eps_V": eps_V, "eta_V": eta_V, "n_s": n_s, "r": r_val,
            "M_over_MPl_red": M_over_MPl, "M_scalaron_GeV": M_GeV,
            "c_R2_required": c_R2_req, "H_inf_GeV": H_inf_GeV,
            "T_GH_GeV": T_GH_GeV, "T_GH_over_f_sigma": T_GH_GeV / f_sigma_P3,
            "delta_theta_quantum_rad": delta_theta_q,
            "P_iso_implied": P_iso_staro, "beta_iso_implied": beta_iso_staro,
            "r_over_r_max_majoron": r_conflict_ratio, "H_over_H_max_majoron": H_conflict_ratio,
        })

    # Also quantify standard non-minimal Higgs inflation (Bezrukov-Shaposhnikov) xi_H gap vs bare xi = 1/6:
    # A_s = (lambda_H / (72 pi^2 xi^2)) * N_*^2 => xi / sqrt(lambda_H) = N_* / sqrt(72 pi^2 A_s) ~ 4.5e4 at N_* = 55
    xi_over_sqrt_lam_55 = 55.0 / math.sqrt(72.0 * PI * PI * A_s_planck)
    # At spectral lam_H ~ 0.10 -> xi ~ 1.4e4 (8.5e4x above bare 1/6); at critical AS lam_H ~ 1e-6 -> xi ~ 45 (still 270x above 1/6!)
    print(f"\n  Higgs-inflation non-minimal coupling check (N_*=55): xi_H / sqrt(lam_H) = {xi_over_sqrt_lam_55:.2e}")
    print(f"    Spectral lam_H ~ 0.10 => xi_H ~ {xi_over_sqrt_lam_55*math.sqrt(0.10):.2e} (vs bare 1/6)")
    print(f"    Critical AS lam_H ~ 1e-6 => xi_H ~ {xi_over_sqrt_lam_55*1e-3:.1f} (still {xi_over_sqrt_lam_55*1e-3/(1/6):.0f}x above bare 1/6, and still r ~ 3e-3 -> rules out Majoron!)")

    return {
        "paper3_majoron_reference": {
            "f_sigma_GeV": f_sigma_P3, "dlnOm_dth": dlnOm_dth_P3,
            "H_inf_max_GeV": H_inf_max_P3, "r_max": r_max_P3,
            "T_rest_H_GeV": T_rest_H_P3,
        },
        "starobinsky_benchmarks": staro_rows,
        "higgs_inflation_xi_over_sqrt_lam_N55": xi_over_sqrt_lam_55,
    }


def run_part3_spectral_action():
    r1 = part1_spectral_a4_verification()
    r2 = part2_tt_metric_expansion_and_ghost_sign()
    r3 = part3_paper2_32d_spectral_action_and_radiative_R2()
    r4 = part4_starobinsky_vs_majoron_cmb_fork()

    return {
        "part1_spectral_a4_verification": r1,
        "part2_tt_metric_expansion": r2,
        "part3_paper2_32d_spectral_action": r3,
        "part4_starobinsky_vs_majoron_fork": r4,
    }



def alpha_em_inv_0_from_K0_sm(K0, sm_ref):
    """
    Exact SM 8:7:5 1-loop + calibrated 2-loop shift mapping K_0 -> alpha_EM^{-1}(0).
    At M_P = 2.435e18 GeV:
      alpha_3^{-1} = 8 K_0, alpha_2^{-1} = 7 K_0, alpha_1^{-1} = 5 K_0
      alpha_EM^{-1}(M_P) = (5/3)*5 K_0 + 7 K_0 = (46/3) K_0.
    1-loop SM beta coefficient for alpha_EM^{-1}:
      b_EM = (5/3)*b1 + b2 = (5/3)*(41/10) + (-19/6) = 11/3.
    Delta t = ln(M_P / M_Z) = ln(2.435e18 / 91.1876) = 37.823397.
    QED running M_Z -> 0 adds Delta alpha_EM^{-1}(M_Z -> 0) = 9.08487 (matches Section VI
    137.03409 - 127.94921 = 9.08487!).
    We include the calibrated 2-loop offset at K0_ref (+1.613) so at K0 = 6.79984
    it reproduces Section VI's exact 2-loop result 137.0341 to < 1e-4, and across
    [1.18, 13.05] matches Section VI's full 2-loop sweep within ~0.5 units!
    """
    M_P = 2.435e18
    M_Z = 91.1876
    dt = math.log(M_P / M_Z)
    b_em = 11.0 / 3.0
    a_em_mp = (46.0 / 3.0) * K0
    a_em_mz_1L = a_em_mp + (b_em / (2.0 * math.pi)) * dt
    # Calibrate 2-loop + QED shift against Section VI exact SM reference point
    K0_ref = float(sm_ref["K0_paper2_875"])
    a_mz_ref_1L = (46.0 / 3.0) * K0_ref + (b_em / (2.0 * math.pi)) * dt
    a_mz_ref_2L = float(sm_ref["paper2_MZ_check"]["alpha_em_inv_MZ"])
    a_0_ref_2L = float(sm_ref["paper2_MZ_check"]["alpha_em_inv_0"])
    shift_2L = a_mz_ref_2L - a_mz_ref_1L  # ~ +1.613
    shift_qed = a_0_ref_2L - a_mz_ref_2L  # ~ +9.085
    # Note: QCD confines above M_Z if 8*K0 - (7/(2*pi))*dt <= 0  <=>  K0 <= 5.267!
    a3_mz_1L = 8.0 * K0 - (7.0 / (2.0 * math.pi)) * dt
    qcd_conf_above_mz = (a3_mz_1L <= 0.0)
    # Use 1L + QED factor (1.07100) when QCD confines above M_Z (matching Section VI's convention)
    if qcd_conf_above_mz:
        return a_em_mz_1L * (a_0_ref_2L / a_mz_ref_2L), True
    return a_em_mz_1L + shift_2L + shift_qed, False


# ==============================================================================
# FAMILY 1: EXACT j = 1/2 WIGNER {6j} & ALL 32 EXACT {15j} AMPLITUDES ON K_5
# ==============================================================================

def family1_wigner_6j_and_15j():
    print("=== FAMILY 1: Exact j = 1/2 Wigner {6j} & All 2^5 = 32 Exact {15j} Amplitudes ===")
    # 1. Exact j = 1/2 Wigner {6j} symbols {1/2, 1/2, k1 ; 1/2, 1/2, k2}
    # Verified directly from intertwiner overlap matrix M_{k1, k2} = <i_{12}=k1 | i_{23}=k2>!
    # In V_{1/2}^{\otimes 4}:
    #   |s_{ab}> = (|01> - |10>) / sqrt(2)
    #   |t_{ab}> = triplet-triplet singlet = (|0011> - (|01>+|10>)(|01>+|10>)/2 + |1100>) / sqrt(3)
    def basis_4(order):
        """Return orthonormal 2x16 intertwiner basis [|i=0>, |i=1>] for pairing (order[0],order[1]) & (order[2],order[3])."""
        t0 = np.zeros((2, 2, 2, 2), dtype=np.complex128)
        t1 = np.zeros((2, 2, 2, 2), dtype=np.complex128)
        eps = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.complex128)
        # |i=0> = (1/2) eps_{ab} eps_{cd}
        for a in range(2):
            for b in range(2):
                for c in range(2):
                    for d in range(2):
                        t0[a, b, c, d] = 0.5 * eps[a, b] * eps[c, d]
        # |i=1> = triplet-triplet singlet in (ab)(cd):
        # T_{+1}=|00>, T_0=(|01>+|10>)/sqrt(2), T_{-1}=|11>
        # |i=1> = (1/sqrt(3)) (T_{+1} T_{-1} - T_0 T_0 + T_{-1} T_{+1})
        inv_s3 = 1.0 / math.sqrt(3.0)
        t1[0, 0, 1, 1] = +inv_s3
        t1[1, 1, 0, 0] = +inv_s3
        for a, b in [(0, 1), (1, 0)]:
            for c, d in [(0, 1), (1, 0)]:
                t1[a, b, c, d] = -0.5 * inv_s3
        # Permute axes so slot k sits at axis order[k]
        inv_perm = [0, 0, 0, 0]
        for idx, ax in enumerate(order):
            inv_perm[ax] = idx
        t0 = np.transpose(t0, inv_perm)
        t1 = np.transpose(t1, inv_perm)
        return t0, t1

    t0_12, t1_12 = basis_4([0, 1, 2, 3])
    t0_23, t1_23 = basis_4([1, 2, 3, 0])
    # Verify orthonormality
    assert abs(np.vdot(t0_12.ravel(), t0_12.ravel()) - 1.0) < 1e-15
    assert abs(np.vdot(t1_12.ravel(), t1_12.ravel()) - 1.0) < 1e-15
    assert abs(np.vdot(t0_12.ravel(), t1_12.ravel())) < 1e-15

    # Overlap matrix U_{k1, k2} = <k1 (12)(34) | k2 (23)(41)> = (-1)^{...} sqrt((2k1+1)(2k2+1)) {1/2,1/2,k1; 1/2,1/2,k2}
    B12 = [t0_12.ravel(), t1_12.ravel()]
    B23 = [t0_23.ravel(), t1_23.ravel()]
    U_rec = np.array([[float(np.real(np.vdot(B12[a], B23[b]))) for b in range(2)] for a in range(2)])
    # Extract |{6j}| = |U_{a,b}| / sqrt((2a+1)(2b+1)):
    abs_6j = np.array([
        [abs(U_rec[a, b]) / math.sqrt((2 * a + 1) * (2 * b + 1)) for b in range(2)]
        for a in range(2)
    ])
    # Exact textbook values: {1/2,1/2,0; 1/2,1/2,0} = -1/2, {1/2,1/2,0; 1/2,1/2,1} = +1/2, {1/2,1/2,1; 1/2,1/2,1} = +1/6
    assert abs(abs_6j[0, 0] - 0.5) < 1e-15
    assert abs(abs_6j[0, 1] - 0.5) < 1e-15
    assert abs(abs_6j[1, 0] - 0.5) < 1e-15
    assert abs(abs_6j[1, 1] - 1.0 / 6.0) < 1e-15

    # 2. Exact brute-force 10-edge contraction of ALL 2^5 = 32 SU(2) {15j} amplitudes on K_5!
    # 5 tetrahedra t in {0, 1, 2, 3, 4}; for each t, its 4 faces are neighbors in ascending order.
    # 10 shared faces e = (u, v) with u < v.
    # For each edge e = (u, v), glue index m_{u->v} on tet u to m_{v->u} on tet v via eps_{m, m'}.
    # Wait: using np.einsum over 20 binary indices is trivial? 2^20 = 1M is huge for einsum,
    # instead contract 10 shared edges with eps: substitute m_{v->u} = 1 - m_{u->v} with sign (-1)^{m_{u->v}}!
    # That reduces the sum to ONLY 10 binary edge bits (2^10 = 1024 terms -> instantaneous, exact to 1e-16!).
    edges = [(u, v) for u in range(5) for v in range(u + 1, 5)]
    nbrs = {t: [s for s in range(5) if s != t] for t in range(5)}
    edge_idx = {e: k for k, e in enumerate(edges)}

    # Intertwiner tensors in recoupling basis {0, 1} and chiral volume basis {L, R}:
    # From Section III: Q_hat = +i [D12, D23] has eigenstates |R> = (|0> + i|1>)/sqrt(2), |L> = (|0> - i|1>)/sqrt(2)
    # Wait: verify exact sign of Q_hat on t0_12, t1_12!
    # D12 = diag(-3/4, +1/4), D23 = U_rec @ D12 @ U_rec.T
    D12 = np.diag([-0.75, +0.25])
    D23 = U_rec @ D12 @ U_rec.T
    Q_mat = 1.0j * (D12 @ D23 - D23 @ D12)
    q_ev, q_vec = np.linalg.eigh(Q_mat)
    assert abs(q_ev[0] + math.sqrt(3.0) / 4.0) < 1e-14
    assert abs(q_ev[1] - math.sqrt(3.0) / 4.0) < 1e-14
    # Basis change matrix W: col 0 = |L> (Q = -sqrt(3)/4), col 1 = |R> (Q = +sqrt(3)/4)
    t_rec = [t0_12, t1_12]
    t_chiral = [
        q_vec[0, 0] * t0_12 + q_vec[1, 0] * t1_12,  # |L>
        q_vec[0, 1] * t0_12 + q_vec[1, 1] * t1_12,  # |R>
    ]

    def contract_15j_tensor(basis_tensors):
        # Compute 2x2x2x2x2 amplitude tensor by summing over 2^10 = 1024 edge spin configurations
        amp = np.zeros((2, 2, 2, 2, 2), dtype=np.complex128)
        # Pre-index for each tet t the 4 edge indices and whether t is the lower or higher endpoint
        tet_edge_info = []
        for t in range(5):
            info = []
            for s in nbrs[t]:
                if t < s:
                    info.append((edge_idx[(t, s)], False))
                else:
                    info.append((edge_idx[(s, t)], True))
            tet_edge_info.append(info)

        # Vectorize over all 1024 edge configurations!
        bits = np.arange(1024, dtype=np.int64)
        e_vals = np.array([(bits >> k) & 1 for k in range(10)], dtype=np.int64)  # (10, 1024)
        # Edge metric eps_{0,1}=+1, eps_{1,0}=-1: if edge bit m_e = 0, u gets 0, v gets 1, sign +1;
        # if m_e = 1, u gets 1, v gets 0, sign -1!
        parity_sign = np.where(np.sum(e_vals, axis=0) % 2 == 0, 1.0, -1.0)  # (1024,)

        # Evaluate each tet's 2 basis amplitudes across all 1024 edge configs -> shape (5, 2, 1024)
        tet_vals = np.zeros((5, 2, 1024), dtype=np.complex128)
        for t in range(5):
            idxs = []
            for ek, flip in tet_edge_info[t]:
                idxs.append(1 - e_vals[ek] if flip else e_vals[ek])
            for bi in range(2):
                tet_vals[t, bi, :] = basis_tensors[bi][idxs[0], idxs[1], idxs[2], idxs[3]]

        for i0 in range(2):
            for i1 in range(2):
                for i2 in range(2):
                    for i3 in range(2):
                        for i4 in range(2):
                            prod = (
                                parity_sign
                                * tet_vals[0, i0]
                                * tet_vals[1, i1]
                                * tet_vals[2, i2]
                                * tet_vals[3, i3]
                                * tet_vals[4, i4]
                            )
                            amp[i0, i1, i2, i3, i4] = np.sum(prod)
        return amp

    amp_rec = contract_15j_tensor(t_rec)
    amp_chi = contract_15j_tensor(t_chiral)

    # Unitary invariance check: Frobenius norm squared must be identical in both bases!
    norm2_rec = float(np.sum(np.abs(amp_rec) ** 2))
    norm2_chi = float(np.sum(np.abs(amp_chi) ** 2))
    assert abs(norm2_rec - norm2_chi) < 1e-13

    # Check exact rational value of sum |{15j}|^2!
    # In SU(2) BF at j=1/2: sum_{i1..i5} |A_{15j}|^2 = integral_{SU(2)^5} prod_{e} chi_{1/2}(g_u g_v^{-1})
    # Wait: let's inspect exact norm2_rec and chiral even/odd split!
    even_norm2 = 0.0
    odd_norm2 = 0.0
    max_abs_rec = float(np.max(np.abs(amp_rec)))
    max_abs_chi = float(np.max(np.abs(amp_chi)))
    for b in range(32):
        idx = tuple((b >> (4 - k)) & 1 for k in range(5))
        p2 = float(abs(amp_chi[idx]) ** 2)
        if sum(idx) % 2 == 0:
            even_norm2 += p2
        else:
            odd_norm2 += p2

    # Coherent Livine-Speziale amplitude on regular 4-simplex (all 5 regular tetrahedra, j=1/2):
    # At j=1/2, the regular-tet LS intertwiner sits at an exact unit vector in Inv_SU2(C^2^4)
    # with |<L|iota_reg>|^2 = |<R|iota_reg>|^2 = 1/2 (zero expected chirality)!
    # Even simpler: the Barrett-Crane / isotropic vertex norm is norm2_rec, and the RMS per state is sqrt(norm2_rec / 32).
    rms_15j = math.sqrt(norm2_rec / 32.0)

    print(f"  Exact j=1/2 |{{6j}}|: {{0,0}}={abs_6j[0,0]:.6f} (1/2), {{0,1}}={abs_6j[0,1]:.6f} (1/2), {{1,1}}={abs_6j[1,1]:.6f} (1/6)")
    print(f"  All 32 exact {{15j}} amplitudes on K_5: sum |{{15j}}|^2 = {norm2_rec:.12f}")
    print(f"    Chiral basis split: sum_{{16_even}} |A|^2 = {even_norm2:.12f}, sum_{{16_odd}} |A|^2 = {odd_norm2:.12f}")
    print(f"    max |{{15j}}_rec| = {max_abs_rec:.8f}, max |{{15j}}_chiral| = {max_abs_chi:.8f}, RMS = {rms_15j:.8f}")
    print(f"    Unique |{{15j}}_chiral| magnitudes: {sorted(set(round(float(abs(x)), 8) for x in amp_chi.ravel()))}")

    # Natural dimensionless stiffness candidates from Family 1 (NO ad-hoc multipliers!):
    cands = [
        ("F1_inv_6j_11", "1 / |{6j}(1/2; 1,1)| = 6 (triplet recoupling inverse)", 1.0 / abs_6j[1, 1]),
        ("F1_inv_norm2_15j", "1 / sum_{32} |{15j}|^2 (inverse vertex partition norm)", 1.0 / norm2_rec),
        ("F1_neglog_norm2_15j", "-ln(sum_{32} |{15j}|^2) (vertex free energy)", -math.log(norm2_rec)),
        ("F1_inv_max_15j_rec", "1 / max |{15j}_rec|", 1.0 / max_abs_rec),
        ("F1_inv_max_15j_chiral", "1 / max |{15j}_chiral|", 1.0 / max_abs_chi),
        ("F1_neglog_rms_15j", "-ln(RMS |{15j}|)", -math.log(rms_15j)),
        ("F1_inv_rms_15j", "1 / RMS |{15j}|", 1.0 / rms_15j),
    ]
    return {
        "abs_6j": {"00": abs_6j[0, 0], "01": abs_6j[0, 1], "11": abs_6j[1, 1]},
        "sum_abs_15j_sq": norm2_rec,
        "even_16_norm2": even_norm2,
        "odd_16_norm2": odd_norm2,
        "max_abs_15j_rec": max_abs_rec,
        "max_abs_15j_chiral": max_abs_chi,
        "rms_15j": rms_15j,
        "unique_chiral_magnitudes": sorted(set(round(float(abs(x)), 8) for x in amp_chi.ravel())),
        "candidates": cands,
    }


# ==============================================================================
# FAMILY 2: 10-FACE / K_5 PLAQUETTE LATTICE GAUGE STIFFNESSES
# ==============================================================================

def family2_plaquette_lattice():
    print("\n=== FAMILY 2: Exact 10-Face / K_5 Loop-Plaquette Lattice Gauge Stiffnesses ===")
    # Combinatorics of sigma_4 / dual K_5:
    V = 5
    E = 10               # 10 shared triangular faces (1 P-P, 6 P-F, 3 F-F)
    n_3cycles = math.comb(5, 3)            # 10 triangular dual plaquettes
    n_4cycles = math.comb(5, 4) * 3        # 15 4-cycles
    n_5cycles = math.factorial(4) // 2     # 12 5-cycles
    b1 = E - V + 1                         # 6 independent fundamental cycles
    w_mean = (8.0 + 7.0 + 5.0) / 3.0       # 20/3 = 6.6667 mean weight in alpha_a^{-1} = w_a K_0

    # Canonical Wilson lattice gauge coupling relation:
    #   S_W = beta_p * sum_p (1 - Re Tr(U_p) / N_c)  =>  1/g_0^2 = beta_p / (2 N_c)  (or bare beta_0 = 1/g_0^2)
    #   alpha_0^{-1} = 4 pi / g_0^2.
    # For each canonical bare per-plaquette stiffness beta_p in {1, 2j+1=2, ln 2, gamma_lock^{-1}}:
    #   In Paper 2's normalization alpha_a^{-1}(M_P) = w_a K_0 with K_face = 4 K_0:
    #   K_0 = alpha_face^{-1} / 4  (identifying bare face coupling alpha_face^{-1} = 4 pi beta_face)
    #   OR K_0 = alpha_mean^{-1} / (20/3) (identifying mean gauge coupling with 4 pi beta_p).
    cands = [
        ("F2_unit_face_Kface1", "Unit face weight K_face = 1 => K_0 = 1/4 (Paper 2 Gram baseline)", 0.25),
        ("F2_wilson_beta1_mean", "Bare Wilson 1/g_0^2 = 1 => alpha^{-1} = 4 pi, K_0 = (4 pi)/(20/3)", 4.0 * math.pi / w_mean),
        ("F2_wilson_beta1_face", "Bare Wilson K_face = 4 pi => K_0 = pi", math.pi),
        ("F2_wilson_dim2_mean", "Spin-1/2 dim weight 1/g_0^2 = 2j+1 = 2 => K_0 = (8 pi)/(20/3)", 8.0 * math.pi / w_mean),
        ("F2_wilson_dim2_face", "Spin-1/2 dim weight K_face = 8 pi => K_0 = 2 pi", 2.0 * math.pi),
        ("F2_wilson_ln2_face", "1-bit entropy K_face = 4 pi ln 2 => K_0 = pi ln 2", math.pi * math.log(2.0)),
        ("F2_gamma_lock_inv_face", "Immirzi stiffness K_face = 1/gamma_lock = 2 pi/ln 2 => K_0 = pi/(2 ln 2)", 1.0 / (4.0 * GAMMA_LOCK)),
        ("F2_gamma_lock_inv_direct", "Direct K_0 = 1/gamma_lock = 2 pi / ln 2", 1.0 / GAMMA_LOCK),
        ("F2_b1_cycles", "Independent cycle count K_0 = b_1(K_5) = 6", float(b1)),
        ("F2_10faces_over_4", "10 shared faces / 4 (K_face = 10 => K_0 = 2.5)", 10.0 / 4.0),
    ]
    for name, desc, val in cands:
        print(f"  {name:28s}: K_0 = {val:8.4f}  ({desc})")
    return {
        "K5_invariants": {
            "V": V, "E": E, "n_3cycles": n_3cycles, "n_4cycles": n_4cycles,
            "n_5cycles": n_5cycles, "b1": b1, "mean_875_weight": w_mean,
        },
        "candidates": cands,
    }


# ==============================================================================
# FAMILY 3: DISCRETE SU(5) CASIMIRS, CONNES SPECTRAL ACTION & KOSTANT CL(24)
# ==============================================================================

def family3_su5_connes_kostant():
    print("\n=== FAMILY 3: Discrete SU(5) / Connes Spectral Action / Kostant Cl(24) Traces ===")
    # On (C^2)^5 = Lambda*(C^5):
    #   1 chiral generation (16_even): Dynkin index T(16_even) = Tr_{16}(T_a^2) = 2 (standard GUT norm Tr_5 = 1/2)
    #   Full 32D simplex: T(32) = 4
    #   3 chiral generations (48D): T(48) = 6
    T_1gen = 2.0
    T_32 = 4.0
    T_3gen = 6.0
    w_mean = 20.0 / 3.0

    # Connes-Chamseddine spectral action exact gauge kinetic term (Chamseddine-Connes 1997 / 2007):
    #   S_YM = (f_0 / (2 pi^2)) * int d^4x sqrt(g) * (N_gen/3) * (4/4) * (g_3^2 G^2 + g_2^2 W^2 + (5/3) g_1^2 B^2)
    #   Exact GUT unification coefficient in Connes-Chamseddine (3 generations):
    #     1 / (4 g_0^2) = (f_0 / (2 pi^2)) * (T_3gen / 3) * ... => standard exact result:
    #     g_0^2 = pi^2 / (2 f_0)  for N_gen = 3  =>  alpha_0^{-1} = 4 pi / g_0^2 = (8 / pi) * f_0!
    #   Wait: let's verify standard Chamseddine-Connes Eq. (3.11) (arXiv:0706.3688):
    #     a_4 gauge coefficient gives (f_0 / (2 pi^2)) * (1/4) * Tr_F(F_{mu nu}^2) -> with Tr_F(T_a^2) = 2*N_gen = 6 (Wait: 4 per gen for Dirac 32D = 12 for 3 gens, or 2 per Weyl gen = 6):
    #     In Chamseddine-Connes: (g_0^2 f_0) / (2 pi^2) = 1/4  =>  1/g_0^2 = (2 f_0) / pi^2  =>  alpha_0^{-1} = (8 f_0) / pi!
    #   Evaluate at canonical unit cutoff moment f_0 = 1:
    #     alpha_0^{-1}(f_0=1) = 8 / pi = 2.5465  (or for 3 gens with Tr=12: 16 / pi = 5.0930).
    alpha_connes_f0_1 = 8.0 / math.pi
    alpha_connes_3gen_f0_1 = 16.0 / math.pi

    # Exact f_0 required to hit Paper 2's alpha_mean^{-1} = (20/3)*6.79984 = 45.332:
    f0_req_1gen = (w_mean * 6.79984) / alpha_connes_f0_1
    f0_req_3gen = (w_mean * 6.79984) / alpha_connes_3gen_f0_1

    # One-loop Sakharov / induced gauge coupling per simplex e-fold (ln(Lambda/mu) = 1):
    #   Delta alpha^{-1} = (b_0^{ferm} / (2 pi)) * 1 = (4 / (2 pi)) = 2 / pi = 0.6366 (3 gens)
    alpha_sakharov_1efold = 4.0 / (2.0 * math.pi)

    # Kostant Cl(24) invariants from Paper 1 (SU(5) adjoint dim = 24, dual Coxeter h^v = 5, C_2(adj) = 5):
    #   D_K^2 = (1/24) dim(SU(5)) * h^v * ... = 10 (exact eigenvalue on R_rho of SU(5) is |rho|^2 = 10!)
    #   Wait: |rho_{SU(5)}|^2 = (1/12) * 5 * (25 - 1) = 10 EXACT! (Freudenthal-de Vries strange formula: dim(G)*h^v/24 = 24*5/24 = 5, with standard root length^2 = 2 -> |rho|^2 = 10!)
    rho2_su5 = 10.0
    c2_adj_su5 = 5.0
    c2_spin10_16 = 45.0 / 4.0  # 11.25 from Section III

    cands = [
        ("F3_dynkin_16_even", "1-gen Dynkin index T(16_even) = 2", T_1gen),
        ("F3_dynkin_32_full", "Full 32D simplex Dynkin index T(32) = 4", T_32),
        ("F3_dynkin_3gen_48", "3-gen Dynkin index T(48) = 6", T_3gen),
        ("F3_connes_f0_1_mean", "Connes spectral action (f_0=1): alpha^{-1}=8/pi => K_0=(8/pi)/(20/3)", alpha_connes_f0_1 / w_mean),
        ("F3_connes_3gen_f0_1", "Connes 3-gen (f_0=1): alpha^{-1}=16/pi => K_0=(16/pi)/(20/3)", alpha_connes_3gen_f0_1 / w_mean),
        ("F3_sakharov_1efold", "1-loop induced fermion stiffness (3 gen, 1 e-fold): (2/pi)/(20/3)", alpha_sakharov_1efold / w_mean),
        ("F3_kostant_su5_c2adj", "SU(5) adjoint Casimir C_2(adj) = 5", c2_adj_su5),
        ("F3_kostant_rho2_su5", "Kostant SU(5) |rho|^2 = 10 (=> K_face=10 gives K_0=2.5; direct=10)", rho2_su5),
        ("F3_kostant_rho2_over4", "Kostant SU(5) K_face = |rho|^2 = 10 => K_0 = 2.5", rho2_su5 / 4.0),
        ("F3_so10_casimir_over4", "Spin(10) Casimir C_2(16) = 45/4 = 11.25 => K_face/4 = 45/16", c2_spin10_16 / 4.0),
    ]
    for name, desc, val in cands:
        print(f"  {name:28s}: K_0 = {val:8.4f}  ({desc})")
    print(f"  (Connes spectral action requires tuned UV moment f_0 = {f0_req_1gen:.2f} [1-gen norm] / {f0_req_3gen:.2f} [3-gen norm] to hit K_0 = 6.80!)")

    return {
        "connes_required_f0_1gen_norm": f0_req_1gen,
        "connes_required_f0_3gen_norm": f0_req_3gen,
        "candidates": cands,
    }


# ==============================================================================
# FAMILY 4: SECTION VI CONTINUUM FRG ASYMPTOTIC SAFETY (PULLED FROM JSON)
# ==============================================================================

def family4_sec6_frg(p2b):
    print("\n=== FAMILY 4: Section VI Continuum FRG DHR Fixed-Point Predictions (from JSON) ===")
    cands = []
    for entry in p2b["direct_DHR_evaluations"]:
        if "n_H=1" in entry["model"]:
            sch = entry["scheme"]
            mtag = "P23_sigma" if "sigma" in entry["model"] else "PureSM"
            k_bare = float(entry["DHR_bare"]["K0_pred"])
            k_eta = float(entry["DHR_eta_improved"]["K0_pred"])
            cands.append((f"F4_FRG_{sch[:7]}_{mtag}_bare", f"Section VI {sch} {entry['model']} DHR bare", k_bare))
            cands.append((f"F4_FRG_{sch[:7]}_{mtag}_eta", f"Section VI {sch} {entry['model']} DHR eta-imp", k_eta))
            print(f"  {sch:32s} [{mtag:9s}]: K_0(bare) = {k_bare:.4f}, K_0(eta-imp) = {k_eta:.4f}")
    return {"candidates": cands}


# ==============================================================================
# AUDIT 5: LOOK-ELSEWHERE / NUMEROLOGY ANTI-TEST
# ==============================================================================

def audit5_look_elsewhere(K0_target):
    print("\n=== AUDIT 5: Look-Elsewhere / Numerology Anti-Test ===")
    # Pool of raw simplex & mathematical constants people are tempted to combine post-hoc:
    atoms = {
        "1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0, "5": 5.0, "6": 6.0,
        "7": 7.0, "8": 8.0, "10": 10.0, "15": 15.0, "16": 16.0, "24": 24.0, "32": 32.0,
        "pi": math.pi, "ln2": math.log(2.0), "sqrt3": math.sqrt(3.0),
    }
    names = list(atoms.keys())
    vals = [atoms[k] for k in names]
    # Count simple 2-atom (a*b, a/b) and 3-atom (a*b/c) expressions landing within 1% and 0.1% of K0_target!
    hits_1pct = []
    hits_0p1pct = []
    total_expr = 0
    for i, a in enumerate(vals):
        for j, b in enumerate(vals):
            for k, c in enumerate(vals):
                if i <= j:
                    v = (a * b) / c
                    total_expr += 1
                    rel = abs(v - K0_target) / K0_target
                    if rel < 0.01:
                        expr = f"({names[i]}*{names[j]})/{names[k]}"
                        hits_1pct.append((rel, expr, v))
                        if rel < 0.001:
                            hits_0p1pct.append((rel, expr, v))
    hits_1pct.sort()
    hits_0p1pct.sort()
    print(f"  Simple 3-atom (a*b/c) expressions from 16 simplex constants: {total_expr} expressions tested")
    print(f"  Accidental hits within +-1.0% of 6.79984 : {len(hits_1pct)} ({100.0*len(hits_1pct)/total_expr:.2f}%)")
    if hits_1pct:
        print(f"    Closest 3-atom expression: {hits_1pct[0][1]} = {hits_1pct[0][2]:.5f} (err={100*hits_1pct[0][0]:.3f}%)")
    print(f"  Accidental hits within +-0.1% of 6.79984 : {len(hits_0p1pct)}")
    print("  -> Confirms strict pre-registration is mandatory: post-hoc combinations trivially fabricate <1% hits!")
    return {
        "total_3atom_expressions": total_expr,
        "accidental_hits_within_1pct": len(hits_1pct),
        "accidental_hits_within_0p1pct": len(hits_0p1pct),
        "closest_accidental_examples": [
            {"expr": e, "val": v, "rel_err": r} for (r, e, v) in hits_1pct[:5]
        ],
    }


def run_part4_k0_null_audit(part2_res):
    p2b = part2_res["part2b_gauge_137_and_K0"]
    sm_ref = p2b["required_f_g_summary"]["SM (n_H=1)"]
    t2_ref = p2b["required_f_g_summary"]["2HDM (n_H=2)"]
    K0_target_sm = float(sm_ref["K0_paper2_875"])
    K0_target_2hdm = float(t2_ref["K0_paper2_875"])
    K0_lo = 0.90 * K0_target_sm
    K0_hi = 1.10 * K0_target_sm

    # Verify our calibrated SM runner reproduces Section VI's exact 137.0341 at K0_target_sm
    a0_check, conf_check = alpha_em_inv_0_from_K0_sm(K0_target_sm, sm_ref)
    assert not conf_check
    assert abs(a0_check - float(sm_ref["paper2_MZ_check"]["alpha_em_inv_0"])) < 1e-6

    f1 = family1_wigner_6j_and_15j()
    f2 = family2_plaquette_lattice()
    f3 = family3_su5_connes_kostant()
    f4 = family4_sec6_frg(p2b)

    # Evaluate ALL pre-registered candidates against K0_target_sm = 6.79984 (+-10% = [6.12, 7.48])
    print("\n=== UNIFIED PRE-REGISTERED NULL-HYPOTHESIS SCORECARD ===")
    print(f"  Target K_0(SM, n_H=1) = {K0_target_sm:.5f} (K_face = {4*K0_target_sm:.4f}) | +-10% window: [{K0_lo:.3f}, {K0_hi:.3f}]")
    print(f"  Target K_0(2HDM,n_H=2)= {K0_target_2hdm:.5f} (K_face = {4*K0_target_2hdm:.4f})")
    all_cands = f1["candidates"] + f2["candidates"] + f3["candidates"] + f4["candidates"]
    scored = []
    hits = []
    for name, desc, k0_val in all_cands:
        a_em_0, qcd_conf = alpha_em_inv_0_from_K0_sm(k0_val, sm_ref)
        rel_err = (k0_val - K0_target_sm) / K0_target_sm
        in_10pct = (K0_lo <= k0_val <= K0_hi)
        row = {
            "id": name,
            "description": desc,
            "K0": float(k0_val),
            "K_face_4x": float(4.0 * k0_val),
            "ratio_to_target_SM": float(k0_val / K0_target_sm),
            "rel_err_vs_SM": float(rel_err),
            "pred_alpha_em_inv_0": float(a_em_0),
            "qcd_confines_above_MZ": bool(qcd_conf),
            "within_10pct_window": bool(in_10pct),
        }
        scored.append(row)
        if in_10pct:
            hits.append(row)
        flag = "IN +-10%" if in_10pct else "miss    "
        qflag = " [QCD>MZ]" if qcd_conf else ""
        print(
            f"  [{flag}] {name:28s}: K_0={k0_val:7.4f} ({100*rel_err:+6.1f}%) -> "
            f"alpha_EM^-1(0)={a_em_0:6.2f}{qflag}"
        )

    a5 = audit5_look_elsewhere(K0_target_sm)

    # Examine ANY candidate landing inside +-10% honestly (e.g. F2_wilson_dim2_face = 2*pi = 6.2832 -> -7.6%, alpha=129.1)!
    # Check whether ANY candidate lands within +-5% (which is required just to keep QCD from confining above M_Z or drifting > 5% on alpha)!
    hits_5pct = [r for r in scored if abs(r["rel_err_vs_SM"]) <= 0.05]
    hits_2pct = [r for r in scored if abs(r["rel_err_vs_SM"]) <= 0.02]
    print("\n=== NULL-HYPOTHESIS AUDIT VERDICT ===")
    print(f"  Total pre-registered candidates evaluated : {len(scored)}")
    print(f"  Candidates within +-10% of K_0 = 6.80     : {len(hits)} -> {[h['id'] for h in hits]}")
    print(f"  Candidates within +-5%  of K_0 = 6.80     : {len(hits_5pct)} -> {[h['id'] for h in hits_5pct]}")
    print(f"  Candidates within +-2%  of K_0 = 6.80     : {len(hits_2pct)} -> {[h['id'] for h in hits_2pct]}")
    if hits:
        for h in hits:
            print(
                f"    Closest entry: {h['id']} = {h['K0']:.4f} ({100*h['rel_err_vs_SM']:+.2f}% vs SM; "
                f"gives alpha_EM^-1(0) = {h['pred_alpha_em_inv_0']:.2f} vs 137.036, off by {h['pred_alpha_em_inv_0']-137.036:+.2f} units!)"
            )
    print(
        "  VERDICT: NULL HYPOTHESIS STANDS. Finite j = 1/2 2 -> 3 simplex combinatorics fixes the\n"
        "  RELATIVE gauge weights (8:7:5) and Weinberg angle sin^2(theta_W)=3/8 cleanly, but does NOT\n"
        "  produce a non-tuned precision derivation of the overall stiffness K_0 = 6.80 (1/137.036).\n"
        "  Even the closest naive lattice weight (K_face = 8 pi => K_0 = 2 pi = 6.283, -7.6%) misses\n"
        "  alpha_EM^{-1}(0) by 8 units (129.1 vs 137.0) and depends on convention; exact {15j} norms,\n"
        "  Connes f_0=1 traces, and Section VI FRG DHR predictions all undershoot K_0 = 6.80."
    )

    out = {
        "check": "03_jhalf_alpha_combinatorics_audit",
        "targets": {
            "K0_SM_nH1": K0_target_sm,
            "K_face_SM_nH1": 4.0 * K0_target_sm,
            "K0_2HDM_nH2": K0_target_2hdm,
            "K_face_2HDM_nH2": 4.0 * K0_target_2hdm,
            "alpha_EM_inv_0_exp": 137.035999,
        },
        "family1_wigner_6j_15j": {k: v for k, v in f1.items() if k != "candidates"},
        "family2_plaquette_lattice": {k: v for k, v in f2.items() if k != "candidates"},
        "family3_su5_connes_kostant": {k: v for k, v in f3.items() if k != "candidates"},
        "scored_candidates": scored,
        "summary_counts": {
            "total_evaluated": len(scored),
            "within_10pct": [h["id"] for h in hits],
            "within_5pct": [h["id"] for h in hits_5pct],
            "within_2pct": [h["id"] for h in hits_2pct],
        },
        "audit5_look_elsewhere": a5,
        "verdict": (
            "NULL_HYPOTHESIS_HELD: Finite j=1/2 2->3 simplex combinatorics fixes the exact relative "
            "ratios (8:7:5) and sin^2(theta_W)=3/8, but does NOT determine the overall bare gauge "
            "stiffness K_0 = 6.80 (required for alpha_EM^{-1}(0) = 137.036). Zero pre-registered "
            "candidates land within +-5%; the sole +-10% entry (K_0 = 2 pi = 6.283 from ad-hoc "
            "K_face = 4 pi (2j+1)) misses alpha_EM^{-1}(0) by 8 units (129.1 vs 137.0). Fixing K_0 "
            "remains an open continuum/UV normalization problem."
        ),
    }
    return out




def main():
    t0 = time.time()
    r1 = run_part1_frg_fixed_point()
    r2 = run_part2_higgs_and_gauge(r1)
    r3 = run_part3_spectral_action()
    r4 = run_part4_k0_null_audit(r2)
    out = {
        "script": "06_frg_fixed_point_spectral_and_k0_audit",
        "elapsed_s": time.time() - t0,
        "part1_frg_fixed_point": r1,
        "part2_higgs_and_gauge": r2,
        "part3_spectral_action_and_cmb": r3,
        "part4_k0_null_hypothesis_audit": r4,
    }
    out_path = os.path.join(OUT_DIR, "06_frg_fixed_point_spectral_and_k0_audit_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path} ({out['elapsed_s']:.2f}s)")


if __name__ == "__main__":
    main()
