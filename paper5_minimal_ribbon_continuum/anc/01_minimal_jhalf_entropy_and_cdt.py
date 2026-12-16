#!/usr/bin/env python3
"""
01_minimal_jhalf_entropy_and_cdt.py
================================================================================
Self-contained verification script for Section II (Theorem 1 and 4D CDT Phase
Placement) of:
  "Emergent Four-Dimensional General Relativity and Chiral Matter from Minimal
   j = 1/2 Causal Entanglement Ribbons" (Dillon Berger)

Computes:
  Part A: Bekenstein-Hawking minimal j_0 = 1/2 tiling theorem vs single
          large-spin Kostant-Steinberg shells at gamma_lock = ln(2)/(2 pi)
          (parameterized cleanly by integer face count N_f with exact
          half-integer single-shell spin J = N_f - 1/2 at fixed area
          A = N_f A_lin(1/2)), explicit R_rho(SU(N_c)) loop-contraction
          weights (N_c = 2, 3, 4), and exact 4D Dehn-Sommerville entropic
          vertex-coupling shifts Delta kappa_0^DS(j) = 2 j (2j + 1) ln 2.
  Part B: Exact combinatorial 7-move 4D S^3 x S^1 Causal Dynamical
          Triangulations (CDT) using anc/cdt_s3_100k.c:
            (B1) Phase-diagram placement at N_4 = 8k, T = 16 contrasting
                 Phase B, canonical AJL Phase C, minimal j = 1/2
                 (kappa_0 = 2 ln 2 = 1.3863), single j = 1
                 (kappa_0 = 6 ln 2 = 4.1589), AJL Phase A (kappa_0 = 6.0),
                 and single j = 3/2 (kappa_0 = 12 ln 2 = 8.3178), under the
                 pure-entropic identification kappa_0^bare = 0, Delta = 0.6.
            (B2) Finite-size scaling N_4 = 4k..32k (T = 12..20) extracting
                 global Hausdorff dimension d_H for AJL Phase C and minimal j = 1/2.
            (B3) Large-volume benchmarks at N_4 = 63k..116k (T = 64, 80) with
                 droplet and uniform seeds, spectral dimension d_s(sigma), and
                 de Sitter profile diagnostics.

Zero external repository imports or hardcoded paths. Compiles cdt_s3_100k.c
automatically via `cc -O3 -Wall -Werror` if libcdt_s3_100k.so is missing.
Runs cleanly under `python3 -W error` from any working directory.
"""

import ctypes
import json
import math
import os
import subprocess
import time
import numpy as np
from scipy import optimize

HERE = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(HERE, "cdt_s3_100k.c")
LIB_PATH = os.path.join(HERE, "libcdt_s3_100k.so")

LN2 = math.log(2.0)
GAMMA_LOCK = LN2 / (2.0 * math.pi)


# ==============================================================================
# PART A: BEKENSTEIN-HAWKING TILING THEOREM & KOSTANT SHELL LOOP WEIGHTS
# ==============================================================================

def verify_bekenstein_hawking_tiling():
    """
    Compare macroscopic horizon entropy at fixed area A = N_f A_lin(1/2)
    (with integer face count N_f in {1, 2, 3, 5, 10, 20, 50, 100} and exact
    half-integer single-shell spin J = N_f - 1/2 in the Weyl linear spectrum
    A_lin(j) = 8 pi gamma_lock l_P^2 (j + 1/2) = 4 ln(2) l_P^2 (j + 1/2)):
      (1) Single macroscopic spin-J Kostant shell R_rho(SU(2J+1)):
            S_single(J) = J (2J + 1) ln 2  vs  S_BH = A / (4 l_P^2) = N_f ln 2
            => S_single / S_BH = 2 J = 2 N_f - 1  (overshoots for every N_f > 1).
      (2) Microscopic tiling by N_f elementary j_0 = 1/2 ribbons:
            S_tiled = N_f ln 2 === S_BH identically (ratio = 1.000000000000000).
    Also computes exact 4D Dehn-Sommerville entropic shifts Delta kappa_0^DS(j)
    = 2 S_single(j) = N_c (N_c - 1) ln 2 = 2 j (2j + 1) ln 2 from N_2 = 2 N_0 + 2 N_4.
    """
    A_lin_half_lP2 = 8.0 * math.pi * GAMMA_LOCK * 1.0  # = 4 ln 2 l_P^2
    assert abs(A_lin_half_lP2 - 4.0 * LN2) < 1e-14

    rows = []
    for N_f in (1, 2, 3, 5, 10, 20, 50, 100):
        J = N_f - 0.5  # exact half-integer spin with A_lin(J) = N_f * A_lin(1/2)
        A_macro_lP2 = N_f * A_lin_half_lP2
        S_BH = A_macro_lP2 / 4.0
        S_single = LN2 * J * (2.0 * J + 1.0)
        S_tiled = N_f * LN2
        ratio_single = S_single / S_BH
        ratio_tiled = S_tiled / S_BH
        assert abs(ratio_tiled - 1.0) < 1e-14
        assert abs(ratio_single - 2.0 * J) < 1e-13
        assert abs(ratio_single - (2 * N_f - 1)) < 1e-13
        rows.append({
            "N_f_elementary_j0_half": int(N_f),
            "J_macro": J,
            "A_macro_lP2": A_macro_lP2,
            "S_BH_A_over_4G": S_BH,
            "S_single_Kostant_face": S_single,
            "ratio_single_Kostant_over_BH": ratio_single,
            "S_tiled_j0_half": S_tiled,
            "ratio_tiled_over_BH": ratio_tiled,
        })

    # Verify exact general ratio S_single(J) / S_BH(J) = 2J for integer spins too (e.g. J = 1, 100;
    # where a pair of spin-J shells has area 2 A_lin(J) = (2J+1) A_lin(1/2) tiled by integer N_f = 2J+1)
    for J_int in (1.0, 2.0, 10.0, 100.0):
        S_BH_int = 2.0 * math.pi * GAMMA_LOCK * (J_int + 0.5)
        S_single_int = LN2 * J_int * (2.0 * J_int + 1.0)
        assert abs(S_single_int / S_BH_int - 2.0 * J_int) < 1e-13

    # Exact 4D Dehn-Sommerville entropic coupling shifts on S^3 x S^1 (N_2 = 2 N_0 + 2 N_4):
    #   d_rho(j)^{N_2} = exp(S_single(j) * (2 N_0 + 2 N_4))
    #   => Delta kappa_0^DS(j) = 2 S_single(j) = N_c (N_c - 1) ln 2 = 2 j (2j + 1) ln 2
    ds_shifts = []
    for Nc in (2, 3, 4, 5):
        j_eff = 0.5 * (Nc - 1)
        S_single_j = LN2 * j_eff * (2.0 * j_eff + 1.0)
        dk0_ds = 2.0 * S_single_j
        assert abs(dk0_ds - Nc * (Nc - 1) * LN2) < 1e-14
        ds_shifts.append({
            "Nc": Nc,
            "j": j_eff,
            "d_rho": 1 << ((Nc * (Nc - 1)) // 2),
            "S_single_j": S_single_j,
            "Delta_kappa0_DS_in_ln2": int(Nc * (Nc - 1)),
            "Delta_kappa0_DS": dk0_ds,
        })

    # Explicit Kostant-Steinberg shell R_rho(SU(N_c)) dimension d_rho = 2^{N_c(N_c-1)/2}
    # and normalized singlet-loop contraction d_rho^{-(K-2)/2} vs rank-1 singlet projector 1.0
    shell_contractions = []
    for Nc in (2, 3, 4):
        j_eff = 0.5 * (Nc - 1)
        d_rho = 1 << ((Nc * (Nc - 1)) // 2)
        S_cut = math.log(float(d_rho))
        # Direct maximally entangled Bell-like singlet state |Psi> = (1/sqrt(d)) sum_m |m>|m>
        rho_A = np.eye(d_rho, dtype=np.float64) / float(d_rho)
        evals = np.linalg.eigvalsh(rho_A)
        S_num = float(-np.sum(evals * np.log(evals)))
        assert abs(S_num - S_cut) < 1e-14
        loop_w = {}
        for K in (2, 3, 4, 6, 8):
            # Trace of K normalized Bell projectors (1/sqrt(d)) I gives d^{1 - K/2} = d^{-(K-2)/2}
            norm_loop = float(d_rho) ** (1.0 - 0.5 * K)
            loop_w[str(K)] = {
                "unnormalized_identity_trace": float(d_rho),
                "normalized_singlet_loop_contraction": norm_loop,
                "rank1_singlet_projected": 1.0,
            }
        shell_contractions.append({
            "Nc": Nc, "j": j_eff, "d_rho": d_rho,
            "S_EE_single_cut": S_num, "S_EE_exact": S_cut,
            "S_EE_err": abs(S_num - S_cut),
            "Delta_kappa0_DS": 2.0 * S_cut,
            "loop_weights_by_K": loop_w,
        })

    return {
        "gamma_lock": GAMMA_LOCK,
        "A_lin_jhalf_lP2": A_lin_half_lP2,
        "tiling_rows": rows,
        "dehn_sommerville_kappa0_shifts": ds_shifts,
        "kostant_shell_loop_contractions": shell_contractions,
    }


# ==============================================================================
# PART B: 4D CAUSAL DYNAMICAL TRIANGULATIONS ON S^3 x S^1 (cdt_s3_100k.c)
# ==============================================================================

class Cdt4dStats(ctypes.Structure):
    _fields_ = [
        ("N0", ctypes.c_int),
        ("N2", ctypes.c_int),
        ("N4", ctypes.c_int),
        ("N41", ctypes.c_int),
        ("N32", ctypes.c_int),
        ("max_v_deg", ctypes.c_int),
        ("max_f_deg", ctypes.c_int),
        ("mean_eps", ctypes.c_double),
        ("mean_eps2", ctypes.c_double),
    ]


def ensure_and_load_cdt_lib():
    if not os.path.exists(LIB_PATH):
        cmd = ["cc", "-O3", "-Wall", "-Werror", "-shared", "-fPIC", "-o", LIB_PATH, C_SRC, "-lm"]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(LIB_PATH)
    lib.cdt4d_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.cdt4d_create.restype = ctypes.c_void_p
    lib.cdt4d_free.argtypes = [ctypes.c_void_p]
    lib.cdt4d_free.restype = None
    lib.cdt4d_verify.argtypes = [ctypes.c_void_p]
    lib.cdt4d_verify.restype = ctypes.c_int
    lib.cdt4d_seed_profile.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.cdt4d_seed_profile.restype = ctypes.c_int
    lib.cdt4d_sweep.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_double,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.cdt4d_sweep.restype = None
    lib.cdt4d_sweep_ex.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.cdt4d_sweep_ex.restype = None
    lib.cdt4d_get_stats_and_dual.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(Cdt4dStats),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.cdt4d_get_stats_and_dual.restype = None
    lib.cdt4d_measure_diffusion_bfs.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.cdt4d_measure_diffusion_bfs.restype = None
    lib.cdt4d_measure_max_slice_3d.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.cdt4d_measure_max_slice_3d.restype = ctypes.c_int
    return lib


def jackknife_mean_se(arr):
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    if n < 2:
        return float(np.mean(arr)), 0.0
    m = float(np.mean(arr))
    jk = (n * m - arr) / (n - 1.0)
    se = float(np.sqrt((n - 1.0) / n * np.sum((jk - m) ** 2)))
    return m, se


def ds_from_P(P_arr):
    s = np.arange(len(P_arr), dtype=float)
    ds = np.zeros(len(P_arr), dtype=float)
    for k in range(2, len(P_arr) - 1):
        if P_arr[k + 1] > 0.0 and P_arr[k - 1] > 0.0:
            ds[k] = -2.0 * (math.log(P_arr[k + 1]) - math.log(P_arr[k - 1])) / (
                math.log(s[k + 1]) - math.log(s[k - 1])
            )
    return ds


def jackknife_ds(P_list, sigma_idx):
    P_mat = np.asarray(P_list, dtype=float)
    n = len(P_mat)
    P_mean = np.mean(P_mat, axis=0)
    val = float(ds_from_P(P_mean)[sigma_idx])
    if n < 2:
        return val, 0.0
    jks = []
    for i in range(n):
        Pm = (n * P_mean - P_mat[i]) / (n - 1.0)
        jks.append(float(ds_from_P(Pm)[sigma_idx]))
    jks = np.array(jks)
    se = float(np.sqrt((n - 1.0) / n * np.sum((jks - np.mean(jks)) ** 2)))
    return val, se


def align_v3_profile(v3):
    T = len(v3)
    angles = 2.0 * math.pi * np.arange(T) / T
    cx = float(np.sum(v3 * np.cos(angles)))
    sy = float(np.sum(v3 * np.sin(angles)))
    t_cm = (math.atan2(sy, cx) % (2.0 * math.pi)) * T / (2.0 * math.pi)
    shift = int(round(T // 2 - t_cm)) % T
    return np.roll(v3, shift)


def fit_cos3_droplet(v3_aligned, N41_mean):
    T = len(v3_aligned)
    ts = np.arange(T, dtype=np.float64)
    y = np.asarray(v3_aligned, dtype=np.float64)

    def model(params):
        v_st, amp, t0, w = params
        dt = np.abs(ts - t0)
        dt = np.minimum(dt, T - dt)
        arg = dt / max(w, 1.0)
        c = np.where(arg < 0.5 * math.pi, np.cos(arg), 0.0)
        return v_st + amp * (c ** 3)

    v_min, v_max = float(np.min(y)), float(np.max(y))
    p0 = [v_min, max(1.0, v_max - v_min), 0.5 * T, 0.25 * T]
    bounds = ([0.0, 0.0, 0.0, 2.0], [v_max, 5.0 * v_max + 10.0, float(T), 2.0 * T])
    res = optimize.least_squares(lambda p: model(p) - y, p0, bounds=bounds)
    y_hat = model(res.x)
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    v_st, amp, t0, w = [float(x) for x in res.x]
    return {
        "R2": r2,
        "V_stalk_fit": v_st,
        "A_peak_fit": amp,
        "t0_fit": t0,
        "W_rad_fit": w,
        "full_support_slices_piW": math.pi * w,
        "s0_ajl_W_over_N41_1quarter": w / (max(N41_mean, 1.0) ** 0.25),
    }


def compute_ds_and_ajl_fit(P_ret, sig_fit_min=40, sig_fit_max=400):
    sig_max = len(P_ret) - 1
    sig_hi = min(sig_fit_max, sig_max - 2)
    ds = ds_from_P(P_ret)
    xs = np.arange(sig_fit_min, sig_hi + 1, dtype=np.float64)
    ys = ds[sig_fit_min:sig_hi + 1]
    res = optimize.least_squares(
        lambda p: (p[0] - p[1] / (p[2] + xs)) - ys,
        [4.0, 200.0, 40.0],
        bounds=([0.5, 0.0, 1.0], [8.0, 1e5, 5000.0]),
    )
    a, b, c = [float(x) for x in res.x]
    rms_fit = float(math.sqrt(np.mean(res.fun ** 2)))
    sample_sigs = [s for s in [10, 20, 40, 80, 120, 200, 300, 380, 420] if s < sig_max]
    curve_sigs = list(range(6, sig_max - 1, 4))
    return {
        "ds_at_sigma": {str(s): float(ds[s]) for s in sample_sigs},
        "ds_curve_sigma": curve_sigs,
        "ds_curve_vals": [round(float(ds[s]), 5) for s in curve_sigs],
        "ds_peak": float(np.max(ds[10:sig_max])),
        "ds_peak_sigma": int(10 + np.argmax(ds[10:sig_max])),
        "ajl_fit_a_IR": a,
        "ajl_fit_b": b,
        "ajl_fit_c": c,
        "ajl_fit_dUV_a_minus_b_over_c": a - b / c,
        "ajl_fit_rms": rms_fit,
    }


def run_phase_point(
    lib, tag, kappa_0, Delta, T, N4_target,
    n_therm_sweeps=1400, n_samples=16, sweeps_per_sample=75,
    sigma_max=160, r_max=60, n_origins=24, seed=42,
):
    max_s = max(35000, int(N4_target * 3.5))
    g = lib.cdt4d_create(T, max_s, seed)
    acc = (ctypes.c_int * 7)()
    st = Cdt4dStats()
    V3_buf = (ctypes.c_int * T)()
    nb_buf = (ctypes.c_int * (5 * max_s))()
    eps = 0.5 / float(N4_target)

    k4_guess = 0.85 + 0.08 * max(0.0, kappa_0 - 2.0) - Delta
    k4_grow = k4_guess - 0.55
    for _ in range(40):
        lib.cdt4d_sweep(g, max(80000, N4_target * 15), kappa_0, k4_grow, Delta, N4_target, 2e-5, acc)
        lib.cdt4d_get_stats_and_dual(g, ctypes.byref(st), V3_buf, None)
        if st.N4 >= int(N4_target * 0.88):
            break

    k4 = k4_guess
    for _ in range(14):
        lib.cdt4d_sweep(g, N4_target * 60, kappa_0, k4, Delta, N4_target, eps, acc)
        lib.cdt4d_get_stats_and_dual(g, ctypes.byref(st), V3_buf, None)
        k4 += 2.0 * eps * (st.N4 - N4_target) * 0.55

    lib.cdt4d_sweep(g, N4_target * n_therm_sweeps, kappa_0, k4, Delta, N4_target, eps, acc)
    assert lib.cdt4d_verify(g) == 0, f"Verify failed after therm for {tag}"

    acc_meas = (ctypes.c_int * 7)()
    P_list, shell_list = [], []
    N4_list, N0_r_list, N32_r_list, mvd_list, mr_list, tipr_list = [], [], [], [], [], []
    P_buf = (ctypes.c_double * (sigma_max + 1))()
    sv_buf = (ctypes.c_double * (r_max + 1))()
    mr_c = ctypes.c_double()

    for m in range(n_samples):
        lib.cdt4d_sweep(g, N4_target * sweeps_per_sample, kappa_0, k4, Delta, N4_target, eps, acc_meas)
        lib.cdt4d_get_stats_and_dual(g, ctypes.byref(st), V3_buf, nb_buf)
        lib.cdt4d_measure_diffusion_bfs(
            st.N4, nb_buf, n_origins, sigma_max, r_max,
            seed * 100003 + m * 997 + 17,
            P_buf, sv_buf, ctypes.byref(mr_c),
        )
        P_list.append(np.array(P_buf[:], dtype=float))
        shell_list.append(np.array(sv_buf[:], dtype=float))
        v = np.array(V3_buf[:], dtype=float)
        sv_tot = float(np.sum(v))
        tipr_list.append((sv_tot ** 2) / float(np.sum(v ** 2)))
        N4_list.append(float(st.N4))
        N0_r_list.append(float(st.N0) / max(1, st.N41))
        N32_r_list.append(float(st.N32) / max(1, st.N41))
        mvd_list.append(float(st.max_v_deg) / max(1, st.N4))
        mr_list.append(float(mr_c.value))

    assert lib.cdt4d_verify(g) == 0, f"Verify failed at end for {tag}"
    lib.cdt4d_free(g)

    N4_m, _ = jackknife_mean_se(N4_list)
    k4_loc = k4 + 2.0 * eps * (N4_m - N4_target)
    n0r_m, n0r_se = jackknife_mean_se(N0_r_list)
    n32r_m, n32r_se = jackknife_mean_se(N32_r_list)
    mvd_m, mvd_se = jackknife_mean_se(mvd_list)
    mr_m, mr_se = jackknife_mean_se(mr_list)
    tipr_m, tipr_se = jackknife_mean_se(tipr_list)

    P_mean = np.mean(P_list, axis=0)
    ds_curve = ds_from_P(P_mean)
    s_pk = int(12 + np.argmax(ds_curve[12:sigma_max - 1]))
    ds_pk_m, ds_pk_se = jackknife_ds(P_list, s_pk)
    ds_100_m, ds_100_se = jackknife_ds(P_list, min(100, sigma_max - 2))
    curve_sigs = list(range(6, sigma_max - 1, 4))

    return {
        "tag": tag, "kappa_0": kappa_0, "Delta": Delta, "T": T,
        "N4_target": N4_target, "N4_mean": N4_m,
        "k4_loc_plus_Delta": k4_loc + Delta,
        "N0_over_N41": n0r_m, "N0_over_N41_se": n0r_se,
        "N32_over_N41": n32r_m, "N32_over_N41_se": n32r_se,
        "max_v_deg_over_N4": mvd_m, "max_v_deg_over_N4_se": mvd_se,
        "mean_r": mr_m, "mean_r_se": mr_se,
        "T_ipr": tipr_m, "T_ipr_se": tipr_se,
        "ds_peak": ds_pk_m, "ds_peak_se": ds_pk_se, "ds_peak_sigma": s_pk,
        "ds_100": ds_100_m, "ds_100_se": ds_100_se,
        "ds_curve_sigma": curve_sigs,
        "ds_curve_vals": [round(float(ds_curve[s]), 5) for s in curve_sigs],
    }


def run_large_volume_cdt(
    lib, label, T, n41_target, k0, Delta, k4_init, seed_mode,
    n_therm_blocks, steps_per_block, n_meas, steps_between_meas,
    sigma_max, n_origins, rng_seed,
):
    t_start = time.time()
    max_s = max(220000, int(3.2 * n41_target))
    g = lib.cdt4d_create(T, max_s, rng_seed)
    assert g is not None

    if seed_mode == "droplet":
        half_w = 14 if T == 64 else 16
        lib.cdt4d_seed_profile(g, n41_target, 1, T // 2 - half_w, T // 2 + half_w, 25000000)
    else:
        lib.cdt4d_seed_profile(g, n41_target, 0, 0, T - 1, 25000000)

    v_seed = lib.cdt4d_verify(g)
    assert v_seed == 0

    st = Cdt4dStats()
    v3_buf = (ctypes.c_int * T)()
    lib.cdt4d_get_stats_and_dual(g, ctypes.byref(st), v3_buf, None)
    v3_seed = np.array(list(v3_buf), dtype=np.int64)
    seed_tipr = float((np.sum(v3_seed) ** 2) / np.sum(v3_seed ** 2))
    seed_n41, seed_n4 = st.N41, st.N4

    eps_vol = 2.0e-5
    k4 = float(k4_init)
    acc = (ctypes.c_int * 7)()
    n_tune = int(0.65 * n_therm_blocks)
    for blk in range(n_therm_blocks):
        lib.cdt4d_sweep_ex(g, steps_per_block, k0, k4, Delta, n41_target, eps_vol, 1, acc)
        lib.cdt4d_get_stats_and_dual(g, ctypes.byref(st), v3_buf, None)
        if 2 <= blk < n_tune:
            dk4 = max(-0.008, min(0.008, 0.20 * (2.0 * eps_vol * (st.N41 - n41_target))))
            k4 += dk4

    v_therm = lib.cdt4d_verify(g)
    assert v_therm == 0

    v3_acc = np.zeros(T, dtype=np.float64)
    P_ret_acc = np.zeros(sigma_max + 1, dtype=np.float64)
    r_max = 80
    mean_r_list = []
    n4_list, n41_list, n32_list, n0_list, tipr_list = [], [], [], [], []

    for ms in range(n_meas):
        if ms > 0:
            lib.cdt4d_sweep_ex(g, steps_between_meas, k0, k4, Delta, n41_target, eps_vol, 1, acc)
        lib.cdt4d_get_stats_and_dual(g, ctypes.byref(st), v3_buf, None)
        n4_cur = st.N4
        nb_buf = (ctypes.c_int * (5 * n4_cur))()
        lib.cdt4d_get_stats_and_dual(g, ctypes.byref(st), v3_buf, nb_buf)
        v3_cur = np.array(list(v3_buf), dtype=np.float64)
        v3_acc += align_v3_profile(v3_cur)
        tipr_list.append(float((np.sum(v3_cur) ** 2) / np.sum(v3_cur ** 2)))
        n4_list.append(st.N4); n41_list.append(st.N41); n32_list.append(st.N32); n0_list.append(st.N0)

        P_buf = (ctypes.c_double * (sigma_max + 1))()
        sh_buf = (ctypes.c_double * (r_max + 1))()
        mr = ctypes.c_double(0.0)
        lib.cdt4d_measure_diffusion_bfs(
            n4_cur, nb_buf, n_origins, sigma_max, r_max,
            rng_seed + 10000 + 97 * ms, P_buf, sh_buf, ctypes.byref(mr),
        )
        P_ret_acc += np.array(list(P_buf), dtype=np.float64)
        mean_r_list.append(float(mr.value))

    v_end = lib.cdt4d_verify(g)
    assert v_end == 0
    lib.cdt4d_free(g)

    v3_mean = v3_acc / n_meas
    P_ret_mean = P_ret_acc / n_meas
    n4_mean = float(np.mean(n4_list))
    n41_mean = float(np.mean(n41_list))
    n32_mean = float(np.mean(n32_list))
    n0_mean = float(np.mean(n0_list))
    cos3_fit = fit_cos3_droplet(v3_mean, n41_mean)
    ds_res = compute_ds_and_ajl_fit(P_ret_mean, sig_fit_min=40, sig_fit_max=min(420, sigma_max - 5))
    elapsed = time.time() - t_start

    print(
        f"  [{label:30s}] ({elapsed:4.1f}s) N4={n4_mean:7.0f} N32/N41={n32_mean/n41_mean:.3f} "
        f"N0/N41={n0_mean/n41_mean:.4f} Tipr={np.mean(tipr_list):.1f}/{T} "
        f"ds_pk={ds_res['ds_peak']:.3f}@{ds_res['ds_peak_sigma']} a_IR={ds_res['ajl_fit_a_IR']:.3f}"
    )

    return {
        "label": label, "T": T, "seed_mode": seed_mode,
        "k0": k0, "Delta": Delta, "k4_final": k4, "k4_plus_Delta_final": k4 + Delta,
        "elapsed_s": elapsed, "verify_codes": [v_seed, v_therm, v_end],
        "seed_N4": int(seed_n4), "seed_N41": int(seed_n41), "seed_Tipr": seed_tipr,
        "N4_mean": n4_mean, "N41_mean": n41_mean, "N32_mean": n32_mean, "N0_mean": n0_mean,
        "N32_over_N41": n32_mean / n41_mean, "N0_over_N41": n0_mean / n41_mean,
        "Tipr_mean": float(np.mean(tipr_list)), "Tipr_over_T": float(np.mean(tipr_list) / T),
        "V3_min_aligned": float(np.min(v3_mean)), "V3_max_aligned": float(np.max(v3_mean)),
        "peak_to_trough_ratio": float(np.max(v3_mean) / max(1.0, np.min(v3_mean))),
        "cos3_fit": cos3_fit, "spectral_dim": ds_res,
        "mean_bfs_r": float(np.mean(mean_r_list)),
        "V3_aligned_profile": [round(float(x), 2) for x in v3_mean],
    }


def main():
    t0 = time.time()
    print("=" * 88)
    print("SCRIPT 01: MINIMAL j = 1/2 BEKENSTEIN-HAWKING TILING & 4D S^3 x S^1 CDT PHASE PLACEMENT")
    print("=" * 88)

    part_a = verify_bekenstein_hawking_tiling()
    print("\n[Part A] Bekenstein-Hawking Tiling Theorem at gamma_lock = ln(2)/(2 pi) = 0.110318:")
    for r in part_a["tiling_rows"]:
        if r["N_f_elementary_j0_half"] in (1, 2, 5, 20, 100):
            print(
                f"  N_f={r['N_f_elementary_j0_half']:3d} (J={r['J_macro']:4.1f}): S_BH={r['S_BH_A_over_4G']:7.3f} | "
                f"S_single/S_BH={r['ratio_single_Kostant_over_BH']:5.1f}x | "
                f"S_tiled(j0=1/2)/S_BH={r['ratio_tiled_over_BH']:.6f}"
            )
    print("  Exact 4D Dehn-Sommerville shifts Delta kappa_0^DS(j) = 2 j (2j + 1) ln 2:")
    for s in part_a["dehn_sommerville_kappa0_shifts"]:
        print(
            f"    j={s['j']:3.1f} (N_c={s['Nc']}, d_rho={s['d_rho']:4d}): "
            f"Delta kappa_0^DS = {s['Delta_kappa0_DS_in_ln2']:2d} ln 2 = {s['Delta_kappa0_DS']:.4f}"
        )

    lib = ensure_and_load_cdt_lib()

    print("\n[Part B1] 4D CDT Phase-Diagram Placement at N_4 = 8k, T = 16 (kappa_0^bare = 0, Delta = 0.6):")
    phase_specs = [
        ("AJL_PhaseB",            2.2,        -0.30, 100),
        ("AJL_PhaseC",            2.2,         0.60, 211),
        ("Minimal_jhalf_PhaseC",  2.0 * LN2,   0.60, 396),
        ("Single_j1_CA_boundary", 6.0 * LN2,   0.60, 507),
        ("AJL_PhaseA",            6.0,         0.60, 248),
        ("Single_j3half_PhaseA",  12.0 * LN2,  0.60, 619),
    ]
    phase_rows = []
    for tag, k0, dlt, sd in phase_specs:
        r = run_phase_point(
            lib, tag, k0, dlt, T=16, N4_target=8000,
            n_therm_sweeps=1400, n_samples=16, sweeps_per_sample=75,
            sigma_max=160, r_max=60, n_origins=24, seed=sd,
        )
        phase_rows.append(r)
        print(
            f"  {tag:22s} k0={k0:5.2f} D={dlt:+5.2f} | N32/N41={r['N32_over_N41']:.3f} "
            f"N0/N41={r['N0_over_N41']:.4f} k4+D={r['k4_loc_plus_Delta']:.4f} "
            f"ds_100={r['ds_100']:.2f} ds_pk={r['ds_peak']:.2f}"
        )

    print("\n[Part B2] Finite-Size Scaling N_4 = 4k .. 32k (T = 12 .. 20):")
    fss_out = {}
    fss_specs = [
        ("Minimal_jhalf_PhaseC", 2.0 * LN2, 0.60, 500),
        ("AJL_PhaseC",           2.2,       0.60, 600),
    ]
    sizes = [(4000, 12), (8000, 14), (16000, 17), (32000, 20)]
    for name, k0, dlt, seed_base in fss_specs:
        rows = []
        for s_idx, (N4t, Tv) in enumerate(sizes):
            n_th = 1400 if N4t <= 8000 else (1200 if N4t == 16000 else 1000)
            n_smp = 16 if N4t <= 16000 else 12
            sw_s = 75 if N4t <= 16000 else 60
            smax = 160 if N4t <= 8000 else 240
            r = run_phase_point(
                lib, f"{name}_N{N4t}_T{Tv}", k0, dlt, T=Tv, N4_target=N4t,
                n_therm_sweeps=n_th, n_samples=n_smp, sweeps_per_sample=sw_s,
                sigma_max=smax, r_max=80, n_origins=20, seed=seed_base + s_idx * 17,
            )
            rows.append(r)
        N4s = np.array([x["N4_mean"] for x in rows])
        mrs = np.array([x["mean_r"] for x in rows])
        dH_global = 1.0 / float(np.polyfit(np.log(N4s), np.log(mrs), 1)[0])
        mvds = np.array([x["max_v_deg_over_N4"] for x in rows])
        alpha_mvd = -float(np.polyfit(np.log(N4s), np.log(mvds), 1)[0])
        print(
            f"  {name:22s}: d_H = {dH_global:.3f}, mvd decay alpha = {alpha_mvd:.3f}, "
            f"32k N32/N41 = {rows[-1]['N32_over_N41']:.3f}, ds_pk = {rows[-1]['ds_peak']:.3f}"
        )
        fss_out[name] = {
            "dH_from_mean_r": dH_global,
            "mvd_decay_alpha": alpha_mvd,
            "rows": rows,
        }

    print("\n[Part B3] Large-Volume 4D CDT Benchmarks (N_4 = 63k .. 116k, T = 64, 80):")
    large_runs = [
        run_large_volume_cdt(
            lib, "AJL_60k_T64_droplet", T=64, n41_target=27000,
            k0=2.2, Delta=0.6, k4_init=0.317, seed_mode="droplet",
            n_therm_blocks=16, steps_per_block=8_000_000,
            n_meas=3, steps_between_meas=10_000_000,
            sigma_max=400, n_origins=10, rng_seed=40101,
        ),
        run_large_volume_cdt(
            lib, "AJL_100k_T80_droplet", T=80, n41_target=46000,
            k0=2.2, Delta=0.6, k4_init=0.318, seed_mode="droplet",
            n_therm_blocks=20, steps_per_block=10_000_000,
            n_meas=3, steps_between_meas=12_000_000,
            sigma_max=450, n_origins=10, rng_seed=40202,
        ),
        run_large_volume_cdt(
            lib, "AJL_100k_T80_uniform", T=80, n41_target=46000,
            k0=2.2, Delta=0.6, k4_init=0.318, seed_mode="uniform",
            n_therm_blocks=20, steps_per_block=10_000_000,
            n_meas=3, steps_between_meas=12_000_000,
            sigma_max=450, n_origins=10, rng_seed=40303,
        ),
        run_large_volume_cdt(
            lib, "Minimal_jhalf_100k_T80_droplet", T=80, n41_target=44000,
            k0=2.0 * LN2, Delta=0.6, k4_init=0.296, seed_mode="droplet",
            n_therm_blocks=20, steps_per_block=10_000_000,
            n_meas=3, steps_between_meas=12_000_000,
            sigma_max=450, n_origins=10, rng_seed=40404,
        ),
    ]

    out = {
        "script": "01_minimal_jhalf_entropy_and_cdt",
        "elapsed_s": time.time() - t0,
        "part_a_bh_tiling_and_kostant": part_a,
        "part_b1_phase_placement_8k": phase_rows,
        "part_b2_fss_4k_to_32k": fss_out,
        "part_b3_large_volume_60k_to_116k": large_runs,
    }
    out_path = os.path.join(HERE, "01_minimal_jhalf_entropy_and_cdt_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path} ({out['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
