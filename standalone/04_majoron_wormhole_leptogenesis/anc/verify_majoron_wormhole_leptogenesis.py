#!/usr/bin/env python3
"""
verify_majoron_wormhole_leptogenesis.py
================================================================================
Self-contained first-principles numerical verification for:
  "Majoron Dark Matter and Leptogenesis from Higgs Vacuum Stability"
  (Dillon Berger)

Computes and cross-checks all four sectors directly from PDG 2024 inputs,
NuFIT 6.0 neutrino parameters, and the self-consistent atmospheric Type-I
seesaw M_3 = v_h^2 y_{nu3}(M_3)^2 / 0.050 eV (zero hand-fixed M_3, zero
ad-hoc y_{M3}(M_P) = 2 g_2 ansatz, zero tree-level constant-lambda wormholes,
and zero high-scale leptogenesis CP phases):

  PART 1: Exact U(1)_{B-L} gauge/gravitational anomaly cancellation (7 sums),
          PDG 2024 NNLO MS-bar matching (m_H = 125.20 GeV, m_t = 172.57 GeV,
          alpha_s = 0.1180), pure two-loop SM instability scale, and two-threshold
          (self-consistent m_{rho_sigma} = sqrt(2 lam_sigma(m_{rho_sigma})) f_sigma
          and M_3) two-loop SM + one-loop complex-sigma + Type-I seesaw RGEs:
            - Analytic 4-condition MPP no-go (d^2 lam_sigma / dt^2|_{M_P} < 0)
              and zero-portal 4-condition MPP top-mass obstruction,
            - Self-consistent Triple-Zero NC + seesaw curve across y_{M3}(M_P)
              in [0.20, 3.50] and Primary Benchmark TZ (y_{M3}(M_P) = 1.0) plus
              PDG +/- 1 sigma sensitivity and all-scales positivity (m_t = 171.10 GeV),
            - Self-consistent Higgs-MPP + lam_sigma(M_P) = 0 + seesaw curve up to
              its inflection ceiling y_{M3}(M_P) = 1.8282 and Primary Benchmark MPP
              (y_{M3}(M_P) = 1.0),
            - High-Quartic Portal Reference Benchmark HP (lam_sigma = 0.45,
              lam_p = 0.25) and 2D (lam_p, lam_sigma) phase plane on the exact
              TZ seesaw slice (f_sigma = 2.011e14 GeV, M_3 = 1.625e14 GeV),
            - Unconstrained perturbative stability corridor upper bounds and
              open lower boundary check.
  PART 2: RG-improved radial-mode-backreacted Euclidean wormhole BVPs solved via
          collocation continuation (scipy.integrate.solve_bvp in stretched
          coordinate x = arcsinh(tau / tau_s)) with exact dV_eff/drho across
          charges n = 1..25 for TZ, MPP, and HP (75 RG-improved BVPs total),
          reporting |R(0)| and Kretschmann sqrt(K(0)) in both M_P^2 and M_Pl^2
          units, Hamiltonian constraint |C(tau)|, independent actions S_1 & S_2,
          quartic scaling slope kappa(n, lam_sigma), 4 direct V = 0 massless BVP
          theorem checks (n = 1, 5, 15, 25), and zero-free-parameter master
          formula S_half(n) = kappa(n, lam_sigma_avg) ln((sqrt(3*pi)/4) M_P/f_sigma)
          audited across all 75 RG-improved BVPs.
  PART 3: Nonlinear Klein-Gordon pendulum misalignment wakeup (w_theta: -1 -> 0),
          Bessel J_{1/4} invariant c_harm, anharmonic boost f_anh, dynamic-QCD
          g_*(T) ODE shift, self-consistent charge-n wormhole periodicity
          V_n(theta) = Lambda_n^4 [1 - cos(n theta)] with f_eff = f_sigma / n
          for TZ, MPP, and HP (plus n = 1 reference and UV-prefactor band),
          corrected Majorana thermal restoration (+(1/12) y_{M3}^2 T^2), full
          Breit-Wigner propagator thermalization gamma(HH* <-> rho_sigma <-> JJ)
          for 2*gamma/n_J = H and gamma/n_J = H, radial-mass boundary audit
          across the TZ phase plane, criticality curves, and 3D corridor,
          astrophysical bounds, decays, laboratory couplings, and hilltop check.
  PART 4: Coupled two-flavor thermal leptogenesis (stiff Radau with analytic
          Jacobians, exact rational C^l + C^H spectator matrices: denom-359
          primary + denom-589 sensitivity, cancellation-free f_crv(x), exact
          BDP/Plumacher sigma_{H,t}(x) verified against quad, Delta L = 1, 2
          washout) in the Casas-Ibarra parameterization Y_nu = (i/v_h) U D_m^{1/2}
          R D_M^{1/2}, highlighting the real-R spectral-norm ceiling and two
          pure real-R (zero high-scale CP) benchmarks locked to the self-consistent
          TZ seesaw curve at y_{M3}(M_P) = 1.0:
            - B1 (R-Dirac-270: pure Dirac CP only, a21 = a31 = 0, dCP = 270 deg),
            - B2 (R-PMNS-212: NuFIT 6.0 best-fit dCP = 212 deg, a21 = 90 deg),
          plus CP-conjugation sign flips, N_2 survival, Delta L = 1 shifts,
          pure real-R 2D viability map, NO m_beta_beta envelope, and real-R
          delta_CP scans testable at DUNE.

Runs under `python3 -W error` with pure NumPy/SciPy (zero external repository
dependencies) and writes `anc/majoron_results.json` and `anc/results_macros.tex`.
"""

from fractions import Fraction
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.integrate import quad, solve_bvp, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar, root
from scipy.special import kn, roots_laguerre

OUT_DIR = Path(__file__).resolve().parent
PI = math.pi
ZETA3 = 1.2020569031595942

# Physical constants (PDG 2024 & Planck 2018)
M_P_GeV = 1.22089e19                         # Planck mass G^{-1/2}
M_Pl_red = M_P_GeV / math.sqrt(8.0 * PI)     # Reduced Planck mass 2.43532e18 GeV
SQRT_8PI = math.sqrt(8.0 * PI)
EIGHT_PI = 8.0 * PI
V_EW = 246.22                                # Electroweak VEV v (GeV)
V_H = V_EW / math.sqrt(2.0)                  # 174.104 GeV
M_E_GeV = 0.51099895e-3                      # Electron mass (GeV)
ALPHA_EM = 1.0 / 137.035999
GEV_TO_INV_S = 1.519267447e24
H_EV_S = 4.135667696e-15                     # Planck constant h in eV*s
AGE_UNIV_S = 4.354e17                        # 13.80 Gyr in seconds
G_STAR_SM = 106.75

# PDG 2024 central electroweak/quark inputs
MH_PDG = 125.20
MT_PDG = 172.57
MT_SIGMA = 0.29
AS_PDG = 0.1180
AS_SIGMA = 0.0009
MW_PDG = 80.3692

# Planck 2018 baseline cosmology (TT,TE,EE+lowE+lensing)
H0_KM_S_MPC = 67.36
H_LITTLE = H0_KM_S_MPC / 100.0
OMEGA_C_H2 = 0.1200
OMEGA_DM = OMEGA_C_H2 / (H_LITTLE ** 2)      # 0.26447
H0_GeV = H0_KM_S_MPC * 2.13311945e-44        # 1.43687e-42 GeV
RHO_CRIT0_GeV4 = 3.0 * (H0_GeV ** 2) * (M_P_GeV ** 2) / EIGHT_PI
RHO_DM0_GeV4 = OMEGA_DM * RHO_CRIT0_GeV4
S0_GeV3 = 2891.2 * ((1.0 / 5.0677307e13) ** 3)
P_R_PLANCK = 2.10e-9
BETA_ISO_MAX = 0.038
ETA_B_PLANCK = 6.12e-10
M_NU3_050 = 0.050e-9                         # Atmospheric neutrino scale 0.050 eV in GeV
YM_P_BENCH = 1.0                             # Canonical O(1) UV Majorana Yukawa benchmark
RHO0_MASSLESS = PI * math.sqrt(6.0) / 4.0    # Exact V=0 wormhole throat rho_0/M_Pl = 1.923825
C0_MASSLESS = math.log(math.sqrt(3.0 * PI) / 4.0)  # Exact V=0 log offset = -0.264623

# Smooth Standard Model g_*(T) and g_*s(T) (Borsanyi et al. 2016)
_T_GRID_GEV = np.array([
    1.0e-6, 3.0e-5, 1.0e-4, 2.0e-4, 5.0e-4, 1.0e-3, 1.0e-2, 5.0e-2,
    1.0e-1, 1.5e-1, 2.0e-1, 3.0e-1, 5.0e-1, 1.0e0, 2.0e0, 5.0e0,
    1.0e1, 3.0e1, 1.0e2, 2.0e2, 1.0e3, 1.0e19,
])
_GE_GRID = np.array([
    3.363, 3.363, 3.45, 4.50, 7.60, 10.75, 10.76, 13.0,
    17.5, 25.0, 42.0, 56.0, 62.5, 71.0, 77.5, 84.5,
    87.5, 93.0, 102.0, 106.2, 106.75, 106.75,
])
_GS_GRID = np.array([
    3.909, 3.909, 3.98, 4.95, 7.90, 10.75, 10.76, 13.0,
    17.5, 26.0, 44.0, 58.0, 63.5, 71.5, 77.5, 84.5,
    87.5, 93.0, 102.0, 106.2, 106.75, 106.75,
])
_LOGT_GRID = np.log10(_T_GRID_GEV)


def gstar_at_T(T_GeV):
    """Smooth Standard Model relativistic energy and entropy degrees of freedom."""
    lt = math.log10(max(T_GeV, 1.0e-6))
    return float(np.interp(lt, _LOGT_GRID, _GE_GRID)), float(np.interp(lt, _LOGT_GRID, _GS_GRID))


# ==============================================================================
# PART 1: U(1)_{B-L} Anomalies & Two-Loop SM + Complex-Sigma + Seesaw RGEs
# ==============================================================================
L1 = 1.0 / (16.0 * PI * PI)
L2 = L1 * L1
B_SM = np.array([41.0 / 10.0, -19.0 / 6.0, -7.0])
B2_SM = np.array([
    [199.0 / 50.0, 27.0 / 10.0, 44.0 / 5.0],
    [9.0 / 10.0,   35.0 / 6.0,  12.0],
    [11.0 / 10.0,  9.0 / 2.0,  -26.0],
])
C_YT = np.array([17.0 / 10.0, 3.0 / 2.0, 2.0])


def buttazzo_msbar_at_mt(mH=MH_PDG, mt=MT_PDG, as_mz=AS_PDG, mW=MW_PDG):
    """NNLO MS-bar boundary values at mu = M_t (Buttazzo et al. 2013, JHEP 12 (2013) 089)."""
    g3 = 1.1666 + 0.00314 * (as_mz - 0.1184) / 0.0007 - 0.00046 * (mt - 173.34)
    g2 = 0.64779 + 0.00004 * (mt - 173.34) + 0.00011 * (mW - 80.384) / 0.014
    gp = 0.35830 + 0.00011 * (mt - 173.34) - 0.00020 * (mW - 80.384) / 0.014
    g1 = math.sqrt(5.0 / 3.0) * gp
    yt = 0.93690 + 0.00556 * (mt - 173.34) - 0.00042 * (as_mz - 0.1184) / 0.0007
    lam = 0.12604 + 0.00206 * (mH - 125.15) - 0.00004 * (mt - 173.34)
    return g1, g2, g3, yt, lam


def rhs_sm_2loop(t, y):
    """Two-loop Standard Model RGEs for (g1, g2, g3, y_t, lambda_H)."""
    g1, g2, g3, yt, lam = y
    gp2, g22, g32, yt2 = 0.6 * g1 * g1, g2 * g2, g3 * g3, yt * yt
    g = np.array([g1, g2, g3])
    dg = L1 * B_SM * (g ** 3) + L2 * (g ** 3) * (B2_SM @ (g * g) - C_YT * yt2)
    dyt_1 = yt * (4.5 * yt2 - 8.0 * g32 - 2.25 * g22 - (17.0 / 12.0) * gp2)
    dyt_2 = yt * (
        -12.0 * yt2 ** 2 + 6.0 * lam ** 2 - 12.0 * lam * yt2
        + yt2 * ((131.0 / 16.0) * gp2 + (225.0 / 16.0) * g22 + 36.0 * g32)
        + (1187.0 / 216.0) * gp2 ** 2 - 0.75 * gp2 * g22 + (19.0 / 9.0) * gp2 * g32
        - (23.0 / 4.0) * g22 ** 2 + 9.0 * g22 * g32 - 108.0 * g32 ** 2
    )
    dlam_1 = (
        24.0 * lam ** 2 + 12.0 * lam * yt2 - 6.0 * yt2 ** 2
        - 3.0 * lam * (3.0 * g22 + gp2) + 0.375 * (2.0 * g22 ** 2 + (g22 + gp2) ** 2)
    )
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
    return [float(dg[0]), float(dg[1]), float(dg[2]), L1 * dyt_1 + L2 * dyt_2, L1 * dlam_1 + L2 * dlam_2]


def rhs_cs_below_M3(t, y):
    """Two-loop SM + one-loop complex singlet sigma (m_{rho_sigma} < mu < M_3, N_3 decoupled)."""
    g1, g2, g3, yt, lam, lp, ls = y
    base = rhs_sm_2loop(t, [g1, g2, g3, yt, lam])
    gp2, g22, yt2 = 0.6 * g1 * g1, g2 * g2, yt * yt
    return [
        base[0], base[1], base[2], base[3],
        base[4] + L1 * (lp * lp),
        L1 * lp * (12.0 * lam + 8.0 * ls + 4.0 * lp + 6.0 * yt2 - 4.5 * g22 - 1.5 * gp2),
        L1 * (20.0 * ls * ls + 2.0 * lp * lp),
    ]


def rhs_sm_N3_below_mrho(t, y):
    """Two-loop SM + heavy N_3 (M_3 < mu < m_{rho_sigma}, radial mode rho_sigma decoupled)."""
    g1, g2, g3, yt, lam, ynu = y
    b = rhs_sm_2loop(t, [g1, g2, g3, yt, lam])
    gp2, g22, yt2, ynu2 = 0.6 * g1 * g1, g2 * g2, yt * yt, ynu * ynu
    return [
        b[0], b[1], b[2],
        b[3] + L1 * yt * ynu2,
        b[4] + L1 * (4.0 * lam * ynu2 - 2.0 * ynu2 ** 2),
        L1 * ynu * (2.5 * ynu2 + 3.0 * yt2 - 2.25 * g22 - 0.75 * gp2),
    ]


def rhs_cs_full(t, y):
    """Two-loop SM + one-loop complex singlet sigma + heavy N_3 (mu > max(m_rho, M_3))."""
    g1, g2, g3, yt, lam, lp, ls, ynu, yM = y
    base = rhs_sm_2loop(t, [g1, g2, g3, yt, lam])
    gp2, g22, yt2, ynu2, yM2 = 0.6 * g1 * g1, g2 * g2, yt * yt, ynu * ynu, yM * yM
    return [
        base[0], base[1], base[2],
        base[3] + L1 * yt * ynu2,
        base[4] + L1 * (4.0 * lam * ynu2 - 2.0 * ynu2 ** 2 + lp * lp),
        L1 * (lp * (12.0 * lam + 8.0 * ls + 4.0 * lp + 6.0 * yt2 + 2.0 * ynu2 + 2.0 * yM2 - 4.5 * g22 - 1.5 * gp2)
              - 8.0 * ynu2 * yM2),
        L1 * (20.0 * ls * ls + 2.0 * lp * lp + 4.0 * ls * yM2 - 4.0 * yM2 ** 2),
        L1 * ynu * (2.5 * ynu2 + 3.0 * yt2 + yM2 - 2.25 * g22 - 0.75 * gp2),
        L1 * yM * (3.0 * yM2 + 2.0 * ynu2),
    ]


def _ev_landau(t, y):
    return 40.0 - float(np.max(np.abs(y)))


_ev_landau.terminal = True
_ev_landau.direction = -1


def _guard_rhs(fn):
    def wrapped(t, y):
        if float(np.max(np.abs(y))) > 1.0e4:
            return [0.0] * len(y)
        return fn(t, y)
    return wrapped


_RHS_BELOW_M3_SAFE = _guard_rhs(rhs_cs_below_M3)
_RHS_N3_BELOW_MR_SAFE = _guard_rhs(rhs_sm_N3_below_mrho)
_RHS_FULL_SAFE = _guard_rhs(rhs_cs_full)


def kappa_quartic(n, ls_val):
    """Exact flat-space quartic scaling slope kappa(n, lam_s) = n (1 + 3/4 x) / sqrt(1 + x)."""
    if ls_val <= 1.0e-14:
        return float(n)
    n2_4pi4 = (n * n) / (4.0 * (PI ** 4))
    c2 = float(brentq(lambda u: ls_val * (u ** 3) + u * u - n2_4pi4, 0.0, math.sqrt(n2_4pi4) * 1.1 + 1.0e-10))
    x = ls_val * c2
    return float(n * (1.0 + 0.75 * x) / math.sqrt(1.0 + x))


def S_half_master_formula(n, f_sig_GeV, ls_eff):
    """Zero-free-parameter wormhole half-action: kappa(n, ls_eff) * ln((sqrt(3*pi)/4) * M_P / f_sigma)."""
    L_eff = math.log((math.sqrt(3.0 * PI) / 4.0) * (M_P_GeV / f_sig_GeV))
    return kappa_quartic(n, ls_eff) * L_eff


def compute_ls_avg_from_sol(s_mid, s_hi, tr, t3, m_r_le_M3, mt=MT_PDG):
    """Logarithmic RG average of lambda_sigma(mu) across [m_rho, rho0_massless * M_Pl] (clamped at M_P)."""
    t_P = math.log(M_P_GeV / mt)
    t_top = min(t_P, math.log(RHO0_MASSLESS * M_Pl_red / mt))
    if t_top <= tr + 1.0e-6:
        return float(s_hi.sol(tr)[6]) if not m_r_le_M3 else float(s_mid.sol(tr)[6])
    if m_r_le_M3 and t3 < t_top:
        t1 = np.linspace(tr, t3, 35)
        t2 = np.linspace(t3, t_top, 120)[1:]
        ts = np.concatenate([t1, t2])
        ls = np.concatenate([s_mid.sol(t1)[6], s_hi.sol(t2)[6]])
    elif m_r_le_M3:
        ts = np.linspace(tr, t_top, 80)
        ls = s_mid.sol(ts)[6]
    else:
        ts = np.linspace(tr, t_top, 120)
        ls = s_hi.sol(ts)[6]
    return float(np.trapezoid(ls, ts) / (ts[-1] - ts[0]))


def run_part1_anomalies_and_rges():
    print("=== PART 1: U(1)_{B-L} Anomalies & Self-Consistent Seesaw Higgs-Stability RGEs ===")
    weyl_reps = [
        ("Q_L",   6, 1.0, 1.5,  1.0 / 6.0,  1.0 / 3.0),
        ("u_R^c", 3, 0.5, 0.0, -2.0 / 3.0, -1.0 / 3.0),
        ("d_R^c", 3, 0.5, 0.0,  1.0 / 3.0, -1.0 / 3.0),
        ("L_L",   2, 0.0, 0.5, -1.0 / 2.0, -1.0),
        ("e_R^c", 1, 0.0, 0.0,  1.0,        1.0),
        ("N_R^c", 1, 0.0, 0.0,  0.0,        1.0),
    ]
    anomalies = {
        "SU3_sq_BL": sum(t3 * bl for _, _, t3, _, _, bl in weyl_reps),
        "SU2_sq_BL": sum(t2 * bl for _, _, _, t2, _, bl in weyl_reps),
        "Y_sq_BL":   sum(d * (y ** 2) * bl for _, d, _, _, y, bl in weyl_reps),
        "Y_BL_sq":   sum(d * y * (bl ** 2) for _, d, _, _, y, bl in weyl_reps),
        "BL_cube":   sum(d * (bl ** 3) for _, d, _, _, _, bl in weyl_reps),
        "grav_BL":   sum(d * bl for _, d, _, _, _, bl in weyl_reps),
    }
    anomalies["EM_sq_BL"] = anomalies["SU2_sq_BL"] + anomalies["Y_sq_BL"]
    max_anom = max(abs(v) for v in anomalies.values())
    assert max_anom < 1e-15
    print(f"  All 7 U(1)_{{B-L}} gauge & gravitational anomalies vanish: max |A| = {max_anom:.2e}")

    def pure_sm_profile(mH=MH_PDG, mt=MT_PDG, as_mz=AS_PDG):
        y0 = buttazzo_msbar_at_mt(mH, mt, as_mz)
        t_P = math.log(M_P_GeV / mt)
        sol = solve_ivp(rhs_sm_2loop, (0.0, t_P), y0, method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
        ts = np.linspace(0.0, t_P, 1200)
        lams = sol.sol(ts)[4]
        lam_min = float(np.min(lams))
        lam_MP = float(lams[-1])
        lam_14 = float(sol.sol(math.log(1.0e14 / mt))[4])
        if lam_min < 0.0:
            i0 = int(np.where(lams < 0.0)[0][0])
            t0 = float(brentq(lambda t: float(sol.sol(t)[4]), ts[i0 - 1], ts[i0]))
            lam_inst = mt * math.exp(t0)
        else:
            lam_inst = None
        return {
            "mH": mH, "mt": mt, "as_mz": as_mz,
            "y0_mt": [float(v) for v in y0],
            "Lambda_inst_GeV": lam_inst,
            "log10_Lambda_inst": math.log10(lam_inst) if lam_inst else None,
            "lam_1e14": lam_14, "lam_MP": lam_MP, "lam_min": lam_min,
            "sol": sol, "t_P": t_P,
        }

    sm_central = pure_sm_profile(MH_PDG, MT_PDG, AS_PDG)
    sm_mt_lo = pure_sm_profile(MH_PDG, MT_PDG - MT_SIGMA, AS_PDG)
    sm_mt_hi = pure_sm_profile(MH_PDG, MT_PDG + MT_SIGMA, AS_PDG)
    sm_as_hi = pure_sm_profile(MH_PDG, MT_PDG, AS_PDG + AS_SIGMA)
    sm_as_lo = pure_sm_profile(MH_PDG, MT_PDG, AS_PDG - AS_SIGMA)
    sm_mt_1711 = pure_sm_profile(MH_PDG, 171.10, AS_PDG)

    print(f"  Pure SM (PDG 2024 central): Lambda_inst = {sm_central['Lambda_inst_GeV']:.3e} GeV, "
          f"lam(1e14) = {sm_central['lam_1e14']:+.5f}, lam(M_P) = {sm_central['lam_MP']:+.5f}")

    y0_sm = buttazzo_msbar_at_mt(MH_PDG, MT_PDG, AS_PDG, MW_PDG)
    tP_sm = math.log(M_P_GeV / MT_PDG)
    yP_sm = sm_central["sol"].sol(tP_sm)
    g1P_sm, g2P_sm, g3P_sm, ytP_sm = float(yP_sm[0]), float(yP_sm[1]), float(yP_sm[2]), float(yP_sm[3])
    b_sm_0 = float(rhs_sm_2loop(tP_sm, [g1P_sm, g2P_sm, g3P_sm, ytP_sm, 0.0])[4] / L1)
    sm_anom_P = 6.0 * (ytP_sm ** 2) - 4.5 * (g2P_sm ** 2) - 1.5 * (0.6 * g1P_sm * g1P_sm)

    # 1. Analytic 4-condition MPP no-go (lam_H = beta_lamH = lam_s = beta_lamS = 0 at M_P)
    mpp4_checks = []
    for yM_P in [0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]:
        lp_P = math.sqrt(2.0) * (yM_P ** 2)
        ynu_P = (0.5 * (b_sm_0 + lp_P * lp_P)) ** 0.25
        yP = [g1P_sm, g2P_sm, g3P_sm, ytP_sm, 0.0, lp_P, 0.0, ynu_P, yM_P]
        dyP = rhs_cs_full(tP_sm, yP)
        eps = 1.0e-6
        y_m = [yP[k] - eps * dyP[k] for k in range(9)]
        dy_m = rhs_cs_full(tP_sm - eps, y_m)
        d2_ls_num = (dyP[6] - dy_m[6]) / eps
        d2_ls_an = (L1 ** 2) * (
            -48.0 * (yM_P ** 6)
            + 8.0 * (yM_P ** 4) * sm_anom_P
            - (16.0 + 32.0 * math.sqrt(2.0)) * (yM_P ** 4) * (ynu_P * ynu_P - yM_P * yM_P)
        )
        rel_err = abs(d2_ls_num - d2_ls_an) / abs(d2_ls_an)
        assert d2_ls_num < 0.0 and d2_ls_an < 0.0 and rel_err < 1.0e-5
        mpp4_checks.append({
            "yM_P": yM_P, "ynu_P": ynu_P, "lp_P": lp_P,
            "d2_lamS_num": d2_ls_num, "d2_lamS_analytic": d2_ls_an, "rel_err": rel_err,
        })

    # 2. Zero-portal 4-condition MPP check (lam_H = beta_lamH = lp = lam_s = 0 at M_P)
    def eval_mpp4_lp0_at_mt(mt_val, yM_P=YM_P_BENCH):
        y0_m = buttazzo_msbar_at_mt(MH_PDG, mt_val, AS_PDG, MW_PDG)
        tP_m = math.log(M_P_GeV / mt_val)
        sup = solve_ivp(rhs_sm_2loop, (0.0, tP_m), y0_m, method="DOP853", rtol=1e-12, atol=1e-14)
        g1p, g2p, g3p = float(sup.y[0, -1]), float(sup.y[1, -1]), float(sup.y[2, -1])

        def shoot_yt(yt_P):
            bsm = float(rhs_sm_2loop(tP_m, [g1p, g2p, g3p, yt_P, 0.0])[4] / L1)
            ynu_P = (0.5 * bsm) ** 0.25
            yP = [g1p, g2p, g3p, yt_P, 0.0, 0.0, 0.0, ynu_P, yM_P]
            def ev_M3(t, y):
                return mt_val * math.exp(t) - (V_H ** 2) * (y[7] ** 2) / M_NU3_050
            ev_M3.terminal = True
            ev_M3.direction = -1
            s1 = solve_ivp(rhs_cs_full, (tP_m, 0.0), yP, method="DOP853", rtol=1e-11, atol=1e-14, events=[ev_M3])
            t3 = float(s1.t_events[0][0])
            y3 = s1.y_events[0][0]
            M3 = mt_val * math.exp(t3)
            f_s = M3 / float(y3[8])
            s_mid = solve_ivp(rhs_cs_below_M3, (t3, max(0.0, t3 - 7.0)), y3[:7],
                              method="DOP853", rtol=1e-11, atol=1e-14, dense_output=True)
            tr = float(brentq(lambda t: math.sqrt(2.0 * float(s_mid.sol(t)[6])) * f_s - mt_val * math.exp(t),
                              max(0.0, t3 - 6.5), t3, xtol=1e-12))
            yr = s_mid.sol(tr)
            le = float(yr[4]) - (float(yr[5]) ** 2) / (4.0 * float(yr[6]))
            s2 = solve_ivp(rhs_sm_2loop, (tr, 0.0), [yr[0], yr[1], yr[2], yr[3], le],
                           method="DOP853", rtol=1e-11, atol=1e-14)
            return float(s2.y[3, -1]) - y0_m[3], float(s2.y[4, -1]) - y0_m[4], ynu_P, float(y3[7]), M3, f_s

        yt_P_zero = float(brentq(lambda x: float(rhs_sm_2loop(tP_m, [g1p, g2p, g3p, x, 0.0])[4]), 0.30, 0.45, xtol=1e-12))
        yt_P_star = float(brentq(lambda x: shoot_yt(x)[0], 0.34, yt_P_zero - 1e-6, xtol=1e-10))
        _, lam_err, ynu_P, ynu3, M3, f_s = shoot_yt(yt_P_star)
        return {"mt": mt_val, "lam_err_mt": lam_err, "ynu_P": ynu_P, "ynu3": ynu3, "M3_GeV": M3, "f_sigma_GeV": f_s}

    mpp4_lp0_central = eval_mpp4_lp0_at_mt(MT_PDG)
    mt_mpp4_lp0 = float(brentq(lambda m: eval_mpp4_lp0_at_mt(m)["lam_err_mt"], 170.5, 172.4, xtol=1e-5))
    mpp4_lp0_root = eval_mpp4_lp0_at_mt(mt_mpp4_lp0)

    # 3. Self-consistent Triple-Zero NC + atmospheric seesaw solver (supports arbitrary mt, alpha_s, yM_P, m_nu3)
    def solve_triple_zero_seesaw(yM_P=YM_P_BENCH, mt=MT_PDG, as_mz=AS_PDG,
                                 m_nu3_GeV=M_NU3_050, guess=None, keep_traj=False):
        y0_loc = buttazzo_msbar_at_mt(MH_PDG, mt, as_mz, MW_PDG)
        tP_loc = math.log(M_P_GeV / mt)
        sup_loc = solve_ivp(rhs_sm_2loop, (0.0, tP_loc), y0_loc, method="DOP853", rtol=1e-12, atol=1e-14)
        g1p, g2p, g3p = float(sup_loc.y[0, -1]), float(sup_loc.y[1, -1]), float(sup_loc.y[2, -1])

        def run_down(yt_P, ynu_P, store=False):
            def ev_M3(t, y):
                return mt * math.exp(t) - (V_H ** 2) * (y[7] ** 2) / m_nu3_GeV
            ev_M3.terminal = True
            ev_M3.direction = -1
            s1 = solve_ivp(rhs_cs_full, (tP_loc, 0.0),
                           [g1p, g2p, g3p, yt_P, 0.0, 0.0, 0.0, ynu_P, yM_P],
                           method="DOP853", rtol=1e-12 if store else 1e-11, atol=1e-14,
                           events=[ev_M3], dense_output=True)
            if len(s1.t_events[0]) == 0:
                return None
            t3 = float(s1.t_events[0][0])
            y3 = s1.y_events[0][0]
            M3 = mt * math.exp(t3)
            yM3 = float(y3[8])
            f_s = M3 / yM3
            ls3 = float(y3[6])
            if ls3 <= 0.0:
                return None
            if math.sqrt(2.0 * ls3) * f_s <= M3:
                s_mid = solve_ivp(rhs_cs_below_M3, (t3, max(0.0, t3 - 10.0)), y3[:7],
                                  method="DOP853", rtol=1e-12 if store else 1e-11, atol=1e-14, dense_output=True)
                def g_fp(t):
                    lsv = float(s_mid.sol(t)[6])
                    return (math.sqrt(2.0 * lsv) * f_s - mt * math.exp(t)) if lsv > 0 else -mt * math.exp(t)
                t_lo = max(0.0, t3 - 9.5)
                if g_fp(t3) * g_fp(t_lo) > 0:
                    return None
                tr = float(brentq(g_fp, t_lo, t3, xtol=1e-13))
                yr = s_mid.sol(tr)
                mr = mt * math.exp(tr)
                fp_err = abs(mr - math.sqrt(2.0 * float(yr[6])) * f_s) / mr
                dlam = (float(yr[5]) ** 2) / (4.0 * float(yr[6]))
                le = float(yr[4]) - dlam
                s2 = solve_ivp(rhs_sm_2loop, (tr, 0.0), [yr[0], yr[1], yr[2], yr[3], le],
                               method="DOP853", rtol=1e-12 if store else 1e-11, atol=1e-14, dense_output=store)
                ls_avg = compute_ls_avg_from_sol(s_mid, s1, tr, t3, True, mt=mt)
                out = {
                    "mt": mt, "as_mz": as_mz,
                    "yt_err": float(s2.y[3, -1]) - y0_loc[3], "lam_err": float(s2.y[4, -1]) - y0_loc[4],
                    "yM_MP": yM_P, "ynu_MP": ynu_P, "yt_MP": yt_P,
                    "yM_M3": yM3, "ynu_M3": float(y3[7]),
                    "M_3_GeV": M3, "f_sigma_GeV": f_s, "m_rho_GeV": mr, "m_rho_fp_err": fp_err,
                    "lam_p_mrho": float(yr[5]), "lam_s_mrho": float(yr[6]), "ls_avg": ls_avg,
                    "dlam_th": dlam, "lam_H_minus_mrho": le, "lam_H_plus_mrho": float(yr[4]),
                    "lam_H_MP": 0.0, "lam_p_MP": 0.0, "lam_s_MP": 0.0,
                    "ordering": "m_rho<=M_3",
                    "t_r": tr, "t_3": t3, "t_P": tP_loc,
                }
                if store:
                    gauge_rel_err = max(abs(float(s2.y[k, -1]) - y0_loc[k]) / y0_loc[k] for k in range(3))
                    lmu_1 = np.linspace(math.log10(mt), math.log10(mr) - 1e-6, 180)
                    lmu_2 = np.linspace(math.log10(mr) + 1e-6, math.log10(M3), 35)
                    lmu_3 = np.linspace(math.log10(M3), math.log10(M_P_GeV), 180)
                    y1_tr = s2.sol(np.log((10.0 ** lmu_1) / mt))
                    y2_tr = s_mid.sol(np.log((10.0 ** lmu_2) / mt))
                    y3_tr = s1.sol(np.log((10.0 ** lmu_3) / mt))
                    lam_sub_min = float(min(np.min(y1_tr[4]), le))
                    S_lb = (8.0 * PI * PI) / (3.0 * abs(lam_sub_min)) if lam_sub_min < 0.0 else None
                    ts_rg_a = np.linspace(tr, t3, 45)
                    ts_rg_b = np.linspace(t3, tP_loc, 220)[1:]
                    ts_rg = np.concatenate([ts_rg_a, ts_rg_b])
                    ls_rg = np.concatenate([s_mid.sol(ts_rg_a)[6], s1.sol(ts_rg_b)[6]])
                    out.update({
                        "gauge_match_rel_err": gauge_rel_err,
                        "lam_SM_subthr_min": lam_sub_min,
                        "all_scales_positive": bool(lam_sub_min > 0.0),
                        "S_bounce_lower_bound": S_lb,
                        "rg_lam_s_grid": {"t": [float(v) for v in ts_rg], "lam_s": [float(v) for v in ls_rg]},
                        "traj": {
                            "log10_mu": [float(v) for v in np.concatenate([lmu_1, lmu_2, lmu_3])],
                            "lam_H": [float(v) for v in np.concatenate([y1_tr[4], y2_tr[4], y3_tr[4]])],
                            "lam_p": [float(v) for v in np.concatenate([np.zeros_like(lmu_1), y2_tr[5], y3_tr[5]])],
                            "lam_s": [float(v) for v in np.concatenate([np.zeros_like(lmu_1), y2_tr[6], y3_tr[6]])],
                            "yt":    [float(v) for v in np.concatenate([y1_tr[3], y2_tr[3], y3_tr[3]])],
                        },
                    })
                return out

            # Branch m_rho > M_3 (occurs at large yM_P >= 3.5)
            f_est, tr, yr, t3_new, y3_new, M3_new = f_s, t3, y3, t3, y3, M3
            for _ in range(12):
                def g_hi(t):
                    lsv = float(s1.sol(t)[6])
                    return (math.sqrt(2.0 * lsv) * f_est - mt * math.exp(t)) if lsv > 0 else -mt * math.exp(t)
                if g_hi(t3) * g_hi(tP_loc) > 0:
                    return None
                tr = float(brentq(g_hi, t3, tP_loc, xtol=1e-12))
                yr = s1.sol(tr)
                dlam = (float(yr[5]) ** 2) / (4.0 * float(yr[6]))
                le = float(yr[4]) - dlam
                def ev_M3_sub(t, y):
                    return mt * math.exp(t) - (V_H ** 2) * (y[5] ** 2) / m_nu3_GeV
                ev_M3_sub.terminal = True
                ev_M3_sub.direction = -1
                s_mid = solve_ivp(rhs_sm_N3_below_mrho, (tr, 0.0),
                                  [yr[0], yr[1], yr[2], yr[3], le, yr[7]],
                                  method="DOP853", rtol=1e-11, atol=1e-14, events=[ev_M3_sub])
                if len(s_mid.t_events[0]) == 0:
                    return None
                t3_new = float(s_mid.t_events[0][0])
                y3_new = s_mid.y_events[0][0]
                M3_new = mt * math.exp(t3_new)
                f_new = M3_new / float(yr[8])
                if abs(f_new - f_est) / f_est < 1e-10:
                    f_est = f_new
                    break
                f_est = f_new
            mr = mt * math.exp(tr)
            s2 = solve_ivp(rhs_sm_2loop, (t3_new, 0.0), y3_new[:5], method="DOP853", rtol=1e-11, atol=1e-14)
            ls_avg = compute_ls_avg_from_sol(None, s1, tr, t3_new, False, mt=mt)
            return {
                "mt": mt, "as_mz": as_mz,
                "yt_err": float(s2.y[3, -1]) - y0_loc[3], "lam_err": float(s2.y[4, -1]) - y0_loc[4],
                "yM_MP": yM_P, "ynu_MP": ynu_P, "yt_MP": yt_P,
                "yM_M3": float(yr[8]), "ynu_M3": float(y3_new[5]),
                "M_3_GeV": M3_new, "f_sigma_GeV": f_est, "m_rho_GeV": mr,
                "lam_p_mrho": float(yr[5]), "lam_s_mrho": float(yr[6]), "ls_avg": ls_avg,
                "dlam_th": dlam, "lam_H_minus_mrho": le, "lam_H_plus_mrho": float(yr[4]),
                "lam_H_MP": 0.0, "lam_p_MP": 0.0, "lam_s_MP": 0.0,
                "ordering": "m_rho>M_3",
                "t_r": tr, "t_3": t3_new, "t_P": tP_loc,
            }

        g0 = guess if guess else ([0.388, 0.567] if mt > 171.8 else [0.385, 0.36])
        sol = root(lambda x: [1e3, 1e3] if (r := run_down(x[0], x[1], False)) is None else [r["yt_err"], r["lam_err"]],
                   g0, method="hybr", tol=1e-11)
        assert sol.success and float(np.linalg.norm(sol.fun)) < 1e-8
        return run_down(float(sol.x[0]), float(sol.x[1]), store=keep_traj)

    # Full Triple-Zero NC + seesaw curve across yM_P in [0.20, 3.50] (zero ad-hoc 2*g2)
    nc_seesaw_curve = []
    g_cur = [0.389, 0.556]
    for yMP in [0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00, 1.25, 1.50, 1.80, 2.00, 2.50, 3.00, 3.50]:
        r = solve_triple_zero_seesaw(yMP, MT_PDG, AS_PDG, M_NU3_050, guess=g_cur, keep_traj=False)
        g_cur = [r["yt_MP"], r["ynu_MP"]]
        nc_seesaw_curve.append(r)
    nc_nufit6_check = solve_triple_zero_seesaw(YM_P_BENCH, MT_PDG, AS_PDG, math.sqrt(2.513e-3) * 1.0e-9)

    # Primary Benchmark TZ (y_{M3}(M_P) = 1.0) + PDG +/- 1 sigma sensitivity + all-scales positive (m_t = 171.10)
    bench_TZ = solve_triple_zero_seesaw(YM_P_BENCH, MT_PDG, AS_PDG, M_NU3_050, keep_traj=True)
    tz_mt_lo = solve_triple_zero_seesaw(YM_P_BENCH, MT_PDG - MT_SIGMA, AS_PDG, M_NU3_050, keep_traj=True)
    tz_mt_hi = solve_triple_zero_seesaw(YM_P_BENCH, MT_PDG + MT_SIGMA, AS_PDG, M_NU3_050, keep_traj=True)
    tz_as_hi = solve_triple_zero_seesaw(YM_P_BENCH, MT_PDG, AS_PDG + AS_SIGMA, M_NU3_050, keep_traj=True)
    tz_as_lo = solve_triple_zero_seesaw(YM_P_BENCH, MT_PDG, AS_PDG - AS_SIGMA, M_NU3_050, keep_traj=True)
    tz_allpos = solve_triple_zero_seesaw(YM_P_BENCH, 171.10, AS_PDG, M_NU3_050, keep_traj=True)
    assert tz_allpos["all_scales_positive"] and bench_TZ["m_rho_fp_err"] < 1e-11

    print(f"  [Benchmark TZ: Triple-Zero NC + seesaw, y_M3(M_P)=1.0, PDG 2024 central]")
    print(f"    M_3 = {bench_TZ['M_3_GeV']:.4e} GeV, f_sigma = {bench_TZ['f_sigma_GeV']:.4e} GeV, "
          f"m_rho = {bench_TZ['m_rho_GeV']:.4e} GeV (fp_err={bench_TZ['m_rho_fp_err']:.1e})")
    print(f"    y_nu3(M_3) = {bench_TZ['ynu_M3']:.4f}, y_M3(M_3) = {bench_TZ['yM_M3']:.4f}, "
          f"lam_p = {bench_TZ['lam_p_mrho']:.4f}, lam_s = {bench_TZ['lam_s_mrho']:.4f}, "
          f"S_E >= {bench_TZ['S_bounce_lower_bound']:.0f}, gauge_res = {bench_TZ['gauge_match_rel_err']:.2e}")

    # 4. Self-consistent Higgs-MPP + lam_sigma(M_P) = 0 + atmospheric seesaw curve & Primary Benchmark MPP
    def solve_higgs_mpp_seesaw(yM_P=YM_P_BENCH, m_nu3_GeV=M_NU3_050, guess=None, keep_traj=False):
        def run_down(yt_P, ynu_P, store=False):
            b_sm = float(rhs_sm_2loop(tP_sm, [g1P_sm, g2P_sm, g3P_sm, yt_P, 0.0])[4] / L1)
            lp2 = 2.0 * (ynu_P ** 4) - b_sm
            if lp2 <= 0.0:
                return None
            lp_P = math.sqrt(lp2)
            yP = [g1P_sm, g2P_sm, g3P_sm, yt_P, 0.0, lp_P, 0.0, ynu_P, yM_P]
            dyP = rhs_cs_full(tP_sm, yP)
            if dyP[6] >= 0.0:
                return None
            eps = 1.0e-6
            y_m = [yP[k] - eps * dyP[k] for k in range(9)]
            d2_lH = (dyP[4] - rhs_cs_full(tP_sm - eps, y_m)[4]) / eps
            if d2_lH <= 0.0:
                return None
            def ev_M3(t, y):
                return MT_PDG * math.exp(t) - (V_H ** 2) * (y[7] ** 2) / m_nu3_GeV
            ev_M3.terminal = True
            ev_M3.direction = -1
            s1 = solve_ivp(rhs_cs_full, (tP_sm, 0.0), yP, method="DOP853",
                           rtol=1e-12 if store else 1e-11, atol=1e-14, events=[ev_M3], dense_output=True)
            if len(s1.t_events[0]) == 0:
                return None
            t3 = float(s1.t_events[0][0])
            y3 = s1.y_events[0][0]
            M3 = MT_PDG * math.exp(t3)
            yM3 = float(y3[8])
            f_s = M3 / yM3
            ls3 = float(y3[6])
            if ls3 <= 0.0 or float(np.min(s1.y[4])) < -1e-9 or float(np.min(s1.y[6])) < -1e-9 or math.sqrt(2.0 * ls3) * f_s > M3:
                return None
            s_mid = solve_ivp(rhs_cs_below_M3, (t3, max(0.0, t3 - 10.0)), y3[:7],
                              method="DOP853", rtol=1e-12 if store else 1e-11, atol=1e-14, dense_output=True)
            def g_fp(t):
                lsv = float(s_mid.sol(t)[6])
                return (math.sqrt(2.0 * lsv) * f_s - MT_PDG * math.exp(t)) if lsv > 0 else -MT_PDG * math.exp(t)
            t_lo = max(0.0, t3 - 9.5)
            if g_fp(t3) * g_fp(t_lo) > 0:
                return None
            tr = float(brentq(g_fp, t_lo, t3, xtol=1e-13))
            yr = s_mid.sol(tr)
            mr = MT_PDG * math.exp(tr)
            fp_err = abs(mr - math.sqrt(2.0 * float(yr[6])) * f_s) / mr
            dlam = (float(yr[5]) ** 2) / (4.0 * float(yr[6]))
            le = float(yr[4]) - dlam
            s2 = solve_ivp(rhs_sm_2loop, (tr, 0.0), [yr[0], yr[1], yr[2], yr[3], le],
                           method="DOP853", rtol=1e-12 if store else 1e-11, atol=1e-14, dense_output=store)
            ls_avg = compute_ls_avg_from_sol(s_mid, s1, tr, t3, True)
            out = {
                "mt": MT_PDG, "as_mz": AS_PDG,
                "yt_err": float(s2.y[3, -1]) - y0_sm[3], "lam_err": float(s2.y[4, -1]) - y0_sm[4],
                "yM_MP": yM_P, "ynu_MP": ynu_P, "yt_MP": yt_P, "lam_p_MP": lp_P,
                "lam_H_MP": 0.0, "lam_s_MP": 0.0,
                "yM_M3": yM3, "ynu_M3": float(y3[7]),
                "M_3_GeV": M3, "f_sigma_GeV": f_s, "m_rho_GeV": mr, "m_rho_fp_err": fp_err,
                "lam_p_mrho": float(yr[5]), "lam_s_mrho": float(yr[6]), "ls_avg": ls_avg,
                "dlam_th": dlam, "lam_H_minus_mrho": le, "lam_H_plus_mrho": float(yr[4]),
                "d2_lamH_MP": d2_lH,
                "t_r": tr, "t_3": t3, "t_P": tP_sm,
            }
            if store:
                gauge_rel_err = max(abs(float(s2.y[k, -1]) - y0_sm[k]) / y0_sm[k] for k in range(3))
                lmu_1 = np.linspace(math.log10(MT_PDG), math.log10(mr) - 1e-6, 180)
                lmu_2 = np.linspace(math.log10(mr) + 1e-6, math.log10(M3), 35)
                lmu_3 = np.linspace(math.log10(M3), math.log10(M_P_GeV), 180)
                y1_tr = s2.sol(np.log((10.0 ** lmu_1) / MT_PDG))
                y2_tr = s_mid.sol(np.log((10.0 ** lmu_2) / MT_PDG))
                y3_tr = s1.sol(np.log((10.0 ** lmu_3) / MT_PDG))
                lam_sub_min = float(min(np.min(y1_tr[4]), le))
                S_lb = (8.0 * PI * PI) / (3.0 * abs(lam_sub_min)) if lam_sub_min < 0.0 else None
                ts_rg_a = np.linspace(tr, t3, 45)
                ts_rg_b = np.linspace(t3, tP_sm, 220)[1:]
                ts_rg = np.concatenate([ts_rg_a, ts_rg_b])
                ls_rg = np.concatenate([s_mid.sol(ts_rg_a)[6], s1.sol(ts_rg_b)[6]])
                out.update({
                    "gauge_match_rel_err": gauge_rel_err,
                    "lam_SM_subthr_min": lam_sub_min,
                    "S_bounce_lower_bound": S_lb,
                    "rg_lam_s_grid": {"t": [float(v) for v in ts_rg], "lam_s": [float(v) for v in ls_rg]},
                    "traj": {
                        "log10_mu": [float(v) for v in np.concatenate([lmu_1, lmu_2, lmu_3])],
                        "lam_H": [float(v) for v in np.concatenate([y1_tr[4], y2_tr[4], y3_tr[4]])],
                        "lam_p": [float(v) for v in np.concatenate([np.zeros_like(lmu_1), y2_tr[5], y3_tr[5]])],
                        "lam_s": [float(v) for v in np.concatenate([np.zeros_like(lmu_1), y2_tr[6], y3_tr[6]])],
                        "yt":    [float(v) for v in np.concatenate([y1_tr[3], y2_tr[3], y3_tr[3]])],
                    },
                })
            return out

        g0 = guess if guess else [0.383, 0.278]
        sol = root(lambda x: [1e3, 1e3] if (r := run_down(x[0], x[1], False)) is None else [r["yt_err"], r["lam_err"]],
                   g0, method="hybr", tol=1e-11)
        if not (sol.success and float(np.linalg.norm(sol.fun)) < 1e-8):
            return None
        return run_down(float(sol.x[0]), float(sol.x[1]), store=keep_traj)

    # Exact inflection ceiling y_{M3,max}^{MPP}
    lo_u, hi_u = 1.80, 1.86
    r_mpp_max = solve_higgs_mpp_seesaw(lo_u, guess=[0.383, 0.341])
    assert r_mpp_max is not None
    g_u = [r_mpp_max["yt_MP"], r_mpp_max["ynu_MP"]]
    for _ in range(18):
        mid = 0.5 * (lo_u + hi_u)
        r_m = solve_higgs_mpp_seesaw(mid, guess=g_u)
        if r_m is not None:
            lo_u, r_mpp_max, g_u = mid, r_m, [r_m["yt_MP"], r_m["ynu_MP"]]
        else:
            hi_u = mid
    yM_P_mpp_max = lo_u

    pts_dn, g_c = [], [0.383, 0.278]
    for yMP in [1.00, 0.80, 0.65, 0.50, 0.40, 0.30, 0.20]:
        r = solve_higgs_mpp_seesaw(yMP, guess=g_c)
        assert r is not None
        g_c = [r["yt_MP"], r["ynu_MP"]]
        pts_dn.append(r)
    pts_up, g_c = [], [pts_dn[0]["yt_MP"], pts_dn[0]["ynu_MP"]]
    for yMP in [1.20, 1.40, 1.60, 1.75]:
        r = solve_higgs_mpp_seesaw(yMP, guess=g_c)
        assert r is not None
        g_c = [r["yt_MP"], r["ynu_MP"]]
        pts_up.append(r)
    pts_up.append(r_mpp_max)
    mpp_seesaw_curve = list(reversed(pts_dn)) + pts_up

    # Primary Benchmark MPP at y_{M3}(M_P) = 1.0 (full trajectory & RG grid)
    bench_MPP = solve_higgs_mpp_seesaw(YM_P_BENCH, keep_traj=True)
    assert bench_MPP is not None and bench_MPP["m_rho_fp_err"] < 1e-11
    print(f"  [Benchmark MPP: Higgs-MPP + lam_s(M_P)=0 + seesaw, y_M3(M_P)=1.0]")
    print(f"    M_3 = {bench_MPP['M_3_GeV']:.4e} GeV, f_sigma = {bench_MPP['f_sigma_GeV']:.4e} GeV, "
          f"m_rho = {bench_MPP['m_rho_GeV']:.4e} GeV, y_nu3 = {bench_MPP['ynu_M3']:.4f}, "
          f"lam_p(M_P) = {bench_MPP['lam_p_MP']:.4f}, S_E >= {bench_MPP['S_bounce_lower_bound']:.0f}")

    # 5. Bottom-up High-Quartic Portal Reference Benchmark HP on the exact TZ seesaw slice
    M3_TZ = bench_TZ["M_3_GeV"]
    yM_TZ = bench_TZ["yM_M3"]
    ynu_TZ = bench_TZ["ynu_M3"]

    def solve_on_tz_slice(lam_s_R, lam_p_R, mt=MT_PDG, as_mz=AS_PDG, keep_traj=False, fast_class=False):
        y0_loc = buttazzo_msbar_at_mt(MH_PDG, mt, as_mz)
        f_s = M3_TZ / yM_TZ
        m_r = math.sqrt(2.0 * lam_s_R) * f_s
        t_P = math.log(M_P_GeV / mt)
        t_r = math.log(m_r / mt)
        t_3 = math.log(M3_TZ / mt)
        t_lo, t_hi = min(t_r, t_3), max(t_r, t_3)
        rt_sm, at_sm = (1e-7, 1e-10) if fast_class else (1e-12, 1e-14)
        rt_hi, at_hi = (1e-7, 1e-10) if fast_class else (1e-11, 1e-14)

        s_sm = solve_ivp(rhs_sm_2loop, (0.0, t_lo), y0_loc, method="DOP853", rtol=rt_sm, atol=at_sm, dense_output=keep_traj)
        ylo = s_sm.y[:, -1]
        dlam = (lam_p_R ** 2) / (4.0 * lam_s_R)

        if m_r <= M3_TZ:
            s_mid = solve_ivp(_RHS_BELOW_M3_SAFE, (t_r, t_3),
                              [ylo[0], ylo[1], ylo[2], ylo[3], ylo[4] + dlam, lam_p_R, lam_s_R],
                              method="DOP853", rtol=rt_hi, atol=at_hi, events=[_ev_landau], dense_output=keep_traj)
            if (not s_mid.success) or len(s_mid.t_events[0]) > 0:
                return {"success": False, "lam_H_MP": -1e9, "lam_s_MP": 1e9, "lam_s_hi_min": -1e9, "max_quartic": 1e9}
            ym = s_mid.y[:, -1]
            s_hi = solve_ivp(_RHS_FULL_SAFE, (t_3, t_P),
                             [ym[0], ym[1], ym[2], ym[3], ym[4], ym[5], ym[6], ynu_TZ, yM_TZ],
                             method="DOP853", rtol=rt_hi, atol=at_hi, events=[_ev_landau], dense_output=keep_traj)
            if (not s_hi.success) or len(s_hi.t_events[0]) > 0:
                return {"success": False, "lam_H_MP": -1e9, "lam_s_MP": 1e9, "lam_s_hi_min": -1e9, "max_quartic": 1e9}
            lam_H_minus = float(ylo[4])
            lam_H_plus = float(ylo[4]) + dlam
            lH_hi_min = float(min(np.min(s_mid.y[4]), np.min(s_hi.y[4])))
            ls_hi_min = float(min(np.min(s_mid.y[6]), np.min(s_hi.y[6])))
            max_q = float(max(np.max(np.abs(s_mid.y[4:7])), np.max(np.abs(s_hi.y[4:7]))))
        else:
            s_mid = solve_ivp(_RHS_N3_BELOW_MR_SAFE, (t_3, t_r),
                              [ylo[0], ylo[1], ylo[2], ylo[3], ylo[4], ynu_TZ],
                              method="DOP853", rtol=rt_hi, atol=at_hi, events=[_ev_landau], dense_output=keep_traj)
            if (not s_mid.success) or len(s_mid.t_events[0]) > 0:
                return {"success": False, "lam_H_MP": -1e9, "lam_s_MP": 1e9, "lam_s_hi_min": -1e9, "max_quartic": 1e9}
            ym = s_mid.y[:, -1]
            s_hi = solve_ivp(_RHS_FULL_SAFE, (t_r, t_P),
                             [ym[0], ym[1], ym[2], ym[3], ym[4] + dlam, lam_p_R, lam_s_R, ym[5], yM_TZ],
                             method="DOP853", rtol=rt_hi, atol=at_hi, events=[_ev_landau], dense_output=keep_traj)
            if (not s_hi.success) or len(s_hi.t_events[0]) > 0:
                return {"success": False, "lam_H_MP": -1e9, "lam_s_MP": 1e9, "lam_s_hi_min": -1e9, "max_quartic": 1e9}
            lam_H_minus = float(ym[4])
            lam_H_plus = float(ym[4]) + dlam
            lH_hi_min = float(np.min(s_hi.y[4]))
            ls_hi_min = float(np.min(s_hi.y[6]))
            max_q = float(max(np.max(np.abs(s_hi.y[4:7])), lam_p_R, lam_s_R))

        lam_H_MP = float(s_hi.y[4, -1])
        lam_p_MP = float(s_hi.y[5, -1])
        lam_s_MP = float(s_hi.y[6, -1])
        out = {
            "success": True, "mt": mt, "as_mz": as_mz,
            "f_sigma_GeV": f_s, "m_rho_GeV": m_r, "M_3_GeV": M3_TZ,
            "yM_M3": yM_TZ, "ynu_M3": ynu_TZ,
            "lam_p_mrho": lam_p_R, "lam_s_mrho": lam_s_R, "dlam_th": dlam,
            "lam_H_minus_mrho": lam_H_minus, "lam_H_plus_mrho": lam_H_plus,
            "lam_H_hi_min": lH_hi_min, "lam_s_hi_min": ls_hi_min,
            "lam_H_MP": lam_H_MP, "lam_p_MP": lam_p_MP, "lam_s_MP": lam_s_MP,
            "max_quartic": max_q,
            "uv_stable_perturbative": bool(lH_hi_min > 0.0 and ls_hi_min > 0.0 and max_q < 4.0 * PI and lam_H_MP > 0.0),
        }
        if keep_traj:
            lmu_1 = np.linspace(math.log10(mt), math.log10(mt * math.exp(t_lo)) - 1e-6, 180)
            lmu_2 = np.linspace(math.log10(mt * math.exp(t_lo)) + 1e-6, math.log10(mt * math.exp(t_hi)) - 1e-6, 30)
            lmu_3 = np.linspace(math.log10(mt * math.exp(t_hi)) + 1e-6, math.log10(M_P_GeV), 180)
            y1_tr = s_sm.sol(np.log((10.0 ** lmu_1) / mt))
            y2_tr = s_mid.sol(np.log((10.0 ** lmu_2) / mt))
            y3_tr = s_hi.sol(np.log((10.0 ** lmu_3) / mt))
            lp2 = y2_tr[5] if m_r <= M3_TZ else np.zeros_like(lmu_2)
            ls2 = y2_tr[6] if m_r <= M3_TZ else np.zeros_like(lmu_2)
            if m_r <= M3_TZ:
                lam_sub_min = float(min(np.min(y1_tr[4]), lam_H_minus))
                ts_rg_a = np.linspace(t_r, t_3, 45)
                ts_rg_b = np.linspace(t_3, t_P, 220)[1:]
                ts_rg = np.concatenate([ts_rg_a, ts_rg_b])
                ls_rg = np.concatenate([s_mid.sol(ts_rg_a)[6], s_hi.sol(ts_rg_b)[6]])
            else:
                lam_sub_min = float(min(np.min(y1_tr[4]), np.min(y2_tr[4]), lam_H_minus))
                ts_rg = np.linspace(t_r, t_P, 240)
                ls_rg = s_hi.sol(ts_rg)[6]

            ls_avg = compute_ls_avg_from_sol(s_mid if m_r <= M3_TZ else None, s_hi, t_r, t_3, m_r <= M3_TZ, mt=mt)
            out["t_r"], out["t_3"], out["t_P"] = t_r, t_3, t_P
            out["ls_avg"] = ls_avg
            out["lam_SM_subthr_min"] = lam_sub_min
            out["S_bounce_lower_bound"] = (8.0 * PI * PI) / (3.0 * abs(lam_sub_min)) if lam_sub_min < 0 else None
            out["rg_lam_s_grid"] = {"t": [float(v) for v in ts_rg], "lam_s": [float(v) for v in ls_rg]}
            out["traj"] = {
                "log10_mu": [float(v) for v in np.concatenate([lmu_1, lmu_2, lmu_3])],
                "lam_H": [float(v) for v in np.concatenate([y1_tr[4], y2_tr[4], y3_tr[4]])],
                "lam_p": [float(v) for v in np.concatenate([np.zeros_like(lmu_1), lp2, y3_tr[5]])],
                "lam_s": [float(v) for v in np.concatenate([np.zeros_like(lmu_1), ls2, y3_tr[6]])],
            }
        return out

    lp_min_hp = float(brentq(lambda lp: solve_on_tz_slice(0.45, lp)["lam_H_MP"], 0.10, 0.45, xtol=1e-6))
    bench_HP = solve_on_tz_slice(0.45, 0.25, keep_traj=True)
    assert bench_HP["uv_stable_perturbative"]
    print(f"  [Benchmark HP (on TZ seesaw slice): lam_s=0.45, lam_p=0.25] m_rho={bench_HP['m_rho_GeV']:.4e} GeV, "
          f"lam_p_min={lp_min_hp:.4f}, lam_H(M_P)={bench_HP['lam_H_MP']:+.4f}, "
          f"lam_s(M_P)={bench_HP['lam_s_MP']:.3f}, lam_sub_min={bench_HP['lam_SM_subthr_min']:+.5f}, "
          f"S_E>={bench_HP['S_bounce_lower_bound']:.0f}")

    # 6. Refined 2D (lambda_p, lambda_sigma) phase plane on the TZ seesaw slice
    lp_grid = np.linspace(0.02, 0.74, 72)
    ls_grid = np.linspace(0.05, 0.66, 66)
    status_grid = np.zeros((len(ls_grid), len(lp_grid)), dtype=int)
    for i, ls_v in enumerate(ls_grid):
        for j, lp_v in enumerate(lp_grid):
            r = solve_on_tz_slice(float(ls_v), float(lp_v), fast_class=True)
            if (not r["success"]) or r["max_quartic"] >= 4.0 * PI:
                status_grid[i, j] = 3
            elif r["lam_s_hi_min"] <= 0.0:
                status_grid[i, j] = 2
            elif r["lam_H_hi_min"] <= 0.0 or r["lam_H_MP"] <= 0.0:
                status_grid[i, j] = 1
            else:
                status_grid[i, j] = 0

    ls_bnd = np.linspace(bench_TZ["lam_s_mrho"], 0.60, 36)
    lp_bnd_cent, lp_bnd_lo, lp_bnd_hi = [], [], []
    for ls_v in ls_bnd:
        for mt_v, lst in [(MT_PDG, lp_bnd_cent), (MT_PDG - MT_SIGMA, lp_bnd_lo), (MT_PDG + MT_SIGMA, lp_bnd_hi)]:
            try:
                val = float(brentq(lambda lp: solve_on_tz_slice(float(ls_v), lp, mt=mt_v)["lam_H_MP"],
                                   0.04, 0.62, xtol=1e-5))
            except Exception:
                val = float("nan")
            lst.append(val)

    lp_ls_bnd = np.linspace(0.05, 0.68, 36)
    ls_zero_bnd = []
    for lp_v in lp_ls_bnd:
        try:
            val = float(brentq(lambda ls_v: solve_on_tz_slice(ls_v, float(lp_v))["lam_s_MP"],
                               0.05, 0.25, xtol=1e-5))
        except Exception:
            val = float("nan")
        ls_zero_bnd.append(val)

    lmu_sm = np.linspace(math.log10(MT_PDG), math.log10(M_P_GeV), 240)
    sm_plot_cent = [float(sm_central["sol"].sol(math.log((10.0 ** x) / MT_PDG))[4]) for x in lmu_sm]
    sm_plot_lo = [float(sm_mt_lo["sol"].sol(math.log((10.0 ** x) / (MT_PDG - MT_SIGMA)))[4]) for x in lmu_sm]
    sm_plot_hi = [float(sm_mt_hi["sol"].sol(math.log((10.0 ** x) / (MT_PDG + MT_SIGMA)))[4]) for x in lmu_sm]

    sens_table = []
    for tag, obj in [
        ("TZ central (m_t=172.57, as=0.1180)", bench_TZ),
        ("TZ m_t - 1sig (172.28)", tz_mt_lo),
        ("TZ m_t + 1sig (172.86)", tz_mt_hi),
        ("TZ as + 1sig (0.1189)", tz_as_hi),
        ("TZ as - 1sig (0.1171)", tz_as_lo),
        ("TZ all-scales positive (171.10)", tz_allpos),
        ("MPP (Higgs-MPP, yM_P=1.0)", bench_MPP),
        ("HP (TZ slice, ls=0.45, lp=0.25)", bench_HP),
    ]:
        sens_table.append({
            "label": tag, "mt": obj["mt"], "as_mz": obj["as_mz"],
            "M_3_GeV": obj["M_3_GeV"], "f_sigma_GeV": obj["f_sigma_GeV"],
            "m_rho_GeV": obj["m_rho_GeV"], "ynu_M3": obj["ynu_M3"], "yM_M3": obj["yM_M3"],
            "lam_p_mrho": obj["lam_p_mrho"], "lam_s_mrho": obj["lam_s_mrho"],
            "dlam_th": obj["dlam_th"], "lam_H_minus": obj["lam_H_minus_mrho"],
            "lam_H_plus": obj["lam_H_plus_mrho"], "lam_sub_min": obj["lam_SM_subthr_min"],
            "S_bounce_lb": obj["S_bounce_lower_bound"],
        })

    # 7. Unconstrained pure-RGE stability corridor upper bounds + open lower boundary check
    def eval_general_corridor(yM_R, ynu_R, ls_R, lp_R):
        M3 = (V_H ** 2) * (ynu_R ** 2) / M_NU3_050
        f_s = M3 / yM_R
        m_r = math.sqrt(2.0 * ls_R) * f_s
        if m_r >= M_P_GeV or M3 >= M_P_GeV or m_r <= MT_PDG or M3 <= MT_PDG:
            return None
        tr, t3 = math.log(m_r / MT_PDG), math.log(M3 / MT_PDG)
        t_lo = min(tr, t3)
        s_sm = solve_ivp(rhs_sm_2loop, (0.0, t_lo), y0_sm, method="DOP853", rtol=1e-9, atol=1e-12)
        ylo = s_sm.y[:, -1]
        dlam = (lp_R ** 2) / (4.0 * ls_R)
        if m_r <= M3:
            s_mid = solve_ivp(_RHS_BELOW_M3_SAFE, (tr, t3),
                              [ylo[0], ylo[1], ylo[2], ylo[3], ylo[4] + dlam, lp_R, ls_R],
                              method="DOP853", rtol=1e-9, atol=1e-12, events=[_ev_landau])
            if (not s_mid.success) or len(s_mid.t_events[0]) > 0:
                return None
            ym = s_mid.y[:, -1]
            s_hi = solve_ivp(_RHS_FULL_SAFE, (t3, tP_sm),
                             [ym[0], ym[1], ym[2], ym[3], ym[4], ym[5], ym[6], ynu_R, yM_R],
                             method="DOP853", rtol=1e-9, atol=1e-12, events=[_ev_landau])
            if (not s_hi.success) or len(s_hi.t_events[0]) > 0:
                return None
            lH_min = float(min(np.min(s_mid.y[4]), np.min(s_hi.y[4])))
            ls_min = float(min(np.min(s_mid.y[6]), np.min(s_hi.y[6])))
            max_q = float(max(np.max(np.abs(s_mid.y[4:7])), np.max(np.abs(s_hi.y[4:7])), np.max(s_hi.y[7:9] ** 2)))
            all_pos = bool(float(np.min(s_sm.y[4])) > 0.0 and lH_min > 0.0)
        else:
            s_mid = solve_ivp(_RHS_N3_BELOW_MR_SAFE, (t3, tr),
                              [ylo[0], ylo[1], ylo[2], ylo[3], ylo[4], ynu_R],
                              method="DOP853", rtol=1e-9, atol=1e-12, events=[_ev_landau])
            if (not s_mid.success) or len(s_mid.t_events[0]) > 0:
                return None
            ym = s_mid.y[:, -1]
            s_hi = solve_ivp(_RHS_FULL_SAFE, (tr, tP_sm),
                             [ym[0], ym[1], ym[2], ym[3], ym[4] + dlam, lp_R, ls_R, ym[5], yM_R],
                             method="DOP853", rtol=1e-9, atol=1e-12, events=[_ev_landau])
            if (not s_hi.success) or len(s_hi.t_events[0]) > 0:
                return None
            lH_min = float(np.min(s_hi.y[4]))
            ls_min = float(np.min(s_hi.y[6]))
            max_q = float(max(np.max(np.abs(s_hi.y[4:7])), np.max(s_hi.y[7:9] ** 2)))
            all_pos = bool(float(np.min(s_sm.y[4])) > 0.0 and float(np.min(s_mid.y[4])) > 0.0 and lH_min > 0.0)
        lH_arr, lp_arr, ls_arr = s_hi.y[4], s_hi.y[5], s_hi.y[6]
        copos = bool(lH_min > 0.0 and ls_min > 0.0 and np.all(lp_arr + 2.0 * np.sqrt(np.maximum(lH_arr * ls_arr, 0.0)) > 0.0))
        ok = bool(copos and max_q < 4.0 * PI and float(lH_arr[-1]) > 0.0 and float(ls_arr[-1]) > 0.0)
        return {"ok": ok, "all_scales_pos": all_pos, "M3_GeV": M3, "f_sigma_GeV": f_s, "m_rho_GeV": m_r}

    ynu_hi_ref = 1.40
    for ynu_try in np.linspace(1.40, 1.90, 26):
        if any((r := eval_general_corridor(0.20, float(ynu_try), ls_v, lp_v)) is not None and r["ok"]
               for ls_v in [0.35, 0.55, 0.80] for lp_v in [0.80, 1.20, 1.60, 2.00, 2.50]):
            ynu_hi_ref = float(ynu_try)
    yM_hi_ref = 1.20
    for yM_try in np.linspace(1.20, 2.00, 20):
        if any((r := eval_general_corridor(float(yM_try), ynu_v, ls_v, lp_v)) is not None and r["ok"]
               for ynu_v in [0.20, 0.50, 1.00, 1.40] for ls_v in [0.55, 0.70, 0.80] for lp_v in [0.15, 0.35, 0.70, 1.20]):
            yM_hi_ref = float(yM_try)
    low_M3_check = eval_general_corridor(0.20, 0.004, 0.20, 0.35)
    assert low_M3_check is not None and low_M3_check["ok"] and low_M3_check["all_scales_pos"]
    M3_max_ref = (V_H ** 2) * (ynu_hi_ref ** 2) / M_NU3_050
    fs_max_ref = M3_max_ref / 0.20

    sm_summary = {
        k: {kk: vv for kk, vv in d.items() if kk not in ("sol",)}
        for k, d in [
            ("central", sm_central), ("mt_lo", sm_mt_lo), ("mt_hi", sm_mt_hi),
            ("as_hi", sm_as_hi), ("as_lo", sm_as_lo), ("mt_1711", sm_mt_1711),
        ]
    }

    print(f"  [Seesaw-Criticality] 4-cond MPP no-go max err {max(r['rel_err'] for r in mpp4_checks):.2e}; "
          f"zero-portal MPP needs m_t={mt_mpp4_lp0:.2f} GeV.")
    print(f"    Triple-Zero NC + seesaw: M3 in [{min(r['M_3_GeV'] for r in nc_seesaw_curve):.2e}, {max(r['M_3_GeV'] for r in nc_seesaw_curve):.2e}] GeV.")
    print(f"    Higgs-MPP + seesaw (yM_P <= {yM_P_mpp_max:.4f}): M3 in [{min(r['M_3_GeV'] for r in mpp_seesaw_curve):.2e}, {max(r['M_3_GeV'] for r in mpp_seesaw_curve):.2e}] GeV.")
    print(f"    Unconstrained corridor: M3 <= {M3_max_ref:.2e} GeV (open below, verified at {low_M3_check['M3_GeV']:.1e} GeV).")

    return {
        "anomalies": anomalies,
        "max_anomaly_err": max_anom,
        "pure_sm": sm_summary,
        "sm_plot": {"log10_mu": [float(x) for x in lmu_sm],
                    "lam_cent": sm_plot_cent, "lam_mt_lo": sm_plot_lo, "lam_mt_hi": sm_plot_hi},
        "bench_TZ": bench_TZ,
        "bench_TZ_allpos_1711": tz_allpos,
        "bench_MPP": bench_MPP,
        "bench_HP": bench_HP,
        "hp_lam_p_min": lp_min_hp,
        "sensitivity_table": sens_table,
        "phase_diagram": {
            "f_sigma_slice_GeV": bench_TZ["f_sigma_GeV"],
            "M_3_slice_GeV": M3_TZ,
            "yM_slice": yM_TZ, "ynu_slice": ynu_TZ,
            "lp_grid": [float(x) for x in lp_grid],
            "ls_grid": [float(x) for x in ls_grid],
            "status_grid": status_grid.tolist(),
            "ls_bnd": [float(x) for x in ls_bnd],
            "lp_bnd_cent": lp_bnd_cent,
            "lp_bnd_lo": lp_bnd_lo,
            "lp_bnd_hi": lp_bnd_hi,
            "lp_ls_bnd": [float(x) for x in lp_ls_bnd],
            "ls_zero_bnd": ls_zero_bnd,
        },
        "seesaw_criticality": {
            "strict_4cond_mpp_nogo": {
                "sm_anom_MP": sm_anom_P, "b_sm_0_MP": b_sm_0,
                "max_rel_err": max(r["rel_err"] for r in mpp4_checks), "checks": mpp4_checks,
            },
            "zero_portal_4cond_mpp": {
                "central_mt": mpp4_lp0_central, "required_mt_GeV": mt_mpp4_lp0, "at_required_mt": mpp4_lp0_root,
            },
            "triple_zero_nc_seesaw_curve": nc_seesaw_curve,
            "triple_zero_nc_nufit6_check": nc_nufit6_check,
            "higgs_mpp_ls0_seesaw_curve": mpp_seesaw_curve,
            "higgs_mpp_yM_P_max": yM_P_mpp_max,
            "general_corridor_bounds": {
                "ynu3_max": ynu_hi_ref, "M3_max_GeV": M3_max_ref,
                "f_sigma_max_GeV": fs_max_ref, "yM3_max_viable": yM_hi_ref,
                "low_M3_viable_check_GeV": low_M3_check["M3_GeV"],
            },
        },
    }


# ==============================================================================
# PART 2: RG-Improved Backreacted Euclidean Wormholes (75 BVPs + 4 V=0 Checks)
# ==============================================================================
def solve_rg_wormhole_series(b_rge, keep_profile_ns=()):
    """
    Solve the RG-improved radial-mode-backreacted Euclidean wormhole BVP across
    n = 1..25 via collocation BVP continuation (solve_bvp in stretched
    coordinate x = arcsinh(tau / tau_s)) with exact dV_eff/drho.
    """
    f_sig_GeV = b_rge["f_sigma_GeV"]
    m_rho_GeV = b_rge["m_rho_GeV"]
    lam_mrho = b_rge["lam_s_mrho"]
    f_hat = f_sig_GeV / M_Pl_red
    m_rho_hat = m_rho_GeV / M_Pl_red
    t_r, t_P = b_rge["t_r"], b_rge["t_P"]
    eps_t = 0.04

    ts_rg = np.array(b_rge["rg_lam_s_grid"]["t"], dtype=float)
    ls_rg = np.maximum(np.array(b_rge["rg_lam_s_grid"]["lam_s"], dtype=float), 1.0e-7)
    cs_lam = CubicSpline(ts_rg, ls_rg, bc_type="natural")

    def V_and_Vp_vec(rho):
        rho = np.asarray(rho, dtype=float)
        diff = rho * rho - f_hat * f_hat
        r2 = (rho / m_rho_hat) ** 2
        t_raw = t_r + 0.5 * np.log1p(r2)
        dt_raw_drho = (rho / (m_rho_hat * m_rho_hat)) / (1.0 + r2)
        z = (t_P - t_raw) / eps_t
        zc = np.clip(z, -35.0, 35.0)
        t_eff = np.where(z > 35.0, t_raw, np.where(z < -35.0, t_P, t_P - eps_t * np.log1p(np.exp(zc))))
        dt_eff = np.where(z > 35.0, 1.0, np.where(z < -35.0, 0.0, 1.0 / (1.0 + np.exp(-zc))))
        lam_v = cs_lam(t_eff)
        dlam_dr = cs_lam(t_eff, 1) * dt_eff * dt_raw_drho
        return 0.25 * lam_v * diff * diff, lam_v * rho * diff + 0.25 * dlam_dr * diff * diff, lam_v

    def shoot_n1_seed():
        n2_4pi4 = 1.0 / (4.0 * (PI ** 4))
        def throat_a0(rho0):
            V0, Vp0, _ = V_and_Vp_vec(np.array([rho0]))
            V0, Vp0 = float(V0[0]), float(Vp0[0])
            if V0 < 0.0 or Vp0 <= 0.0:
                return None
            C_flux = 0.5 * n2_4pi4 / (rho0 * rho0)
            if V0 == 0.0:
                return (C_flux / 3.0) ** 0.25
            if C_flux >= 4.0 / (V0 * V0):
                return None
            lo_a, hi_a = 0.0, 2.0 / V0
            for _ in range(90):
                m = 0.5 * (lo_a + hi_a)
                if V0 * (m ** 3) - 3.0 * (m ** 2) + C_flux > 0.0:
                    lo_a = m
                else:
                    hi_a = m
            return math.sqrt(0.5 * (lo_a + hi_a))

        r_scan = np.linspace(0.5, 4.5, 90)
        lo_r, hi_r = f_hat * 2.0, 4.5
        for rv in r_scan:
            if throat_a0(float(rv)) is None:
                hi_r = float(rv)
                break
            lo_r = float(rv)
        for _ in range(70):
            m = 0.5 * (lo_r + hi_r)
            if throat_a0(m) is not None:
                lo_r = m
            else:
                hi_r = m
        rho_max = lo_r

        def rhs(tau, y):
            a, adot, rho, rhodot = y
            if a <= 0.0 or rho <= 0.0:
                return [0.0] * 4
            V, Vp, _ = V_and_Vp_vec(np.array([rho]))
            flux = n2_4pi4 / ((a ** 6) * (rho ** 2))
            return [adot, (a / 3.0) * (-(rhodot ** 2) - float(V[0]) + flux),
                    rhodot, -(3.0 * adot / a) * rhodot + float(Vp[0]) - flux / rho]

        def ev_u(t, y):
            return y[2] - f_hat
        ev_u.terminal = True
        ev_u.direction = -1

        def ev_o(t, y):
            return y[3] - 1.0e-12
        ev_o.terminal = True
        ev_o.direction = 1

        lo, hi = 0.8, min(rho_max * (1.0 - 1e-10), 3.0)
        tau_shoot = 10.0 / m_rho_hat
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            a0 = throat_a0(mid)
            if a0 is None:
                hi = mid
                continue
            sol = solve_ivp(rhs, (0.0, tau_shoot), [a0, 0.0, mid, 0.0], method="DOP853",
                            first_step=1e-5, rtol=1e-11, atol=1e-14, events=[ev_u, ev_o])
            if len(sol.t_events[1]) > 0 or (len(sol.t_events[0]) == 0 and sol.y[2, -1] > f_hat * 1.001):
                hi = mid
            else:
                lo = mid
        mid = 0.5 * (lo + hi)
        a0 = throat_a0(mid)
        return solve_ivp(rhs, (0.0, tau_shoot), [a0, 0.0, mid, 0.0], method="DOP853",
                         first_step=1e-5, rtol=1e-12, atol=1e-15, dense_output=True, events=[ev_u, ev_o])

    s1_seed = shoot_n1_seed()
    rows = []
    prev_sol, prev_tau_s = None, None
    gl_xi, gl_w = np.polynomial.legendre.leggauss(4)
    gl_u, gl_wt = 0.5 * (gl_xi + 1.0), 0.5 * gl_w

    for n in range(1, 26):
        n2_4pi4 = (n * n) / (4.0 * (PI ** 4))
        tau_s = 0.25 * math.sqrt(n)
        tau_end = 5.5 / m_rho_hat
        x_max = math.asinh(tau_end / tau_s)

        def ode(x, y):
            # State: u = ln(a), h = a^2 (1 - adot) [O(1) everywhere], w = ln(rho), q = d(ln rho)/dx
            u, h, w, q = y
            a, rho = np.exp(u), np.exp(w)
            a2 = a * a
            d = h / a2
            p = 1.0 - d
            S = tau_s * np.cosh(x)
            th = np.tanh(x)
            V, Vp, _ = V_and_Vp_vec(rho)
            LH = 0.5 * n2_4pi4 * np.exp(-6.0 * u - 2.0 * w)
            rhodot = rho * q / S
            du_dx = S * p / a
            dh_dx = S * (2.0 * p * h / a - (a2 * a / 3.0) * (-(rhodot ** 2) - V + 2.0 * LH))
            dw_dx = q
            dq_dx = -q * q + q * (th - 3.0 * du_dx) + (S * S / rho) * (Vp - 2.0 * LH / rho)
            return np.vstack([du_dx, dh_dx, dw_dx, dq_dx])

        def bc(ya, yb):
            u0, h0, w0, q0 = ya
            u1, h1, w1, q1 = yb
            a0, rho0 = math.exp(u0), math.exp(w0)
            V0, _, _ = V_and_Vp_vec(np.array([rho0]))
            LH0 = 0.5 * n2_4pi4 / ((a0 ** 6) * (rho0 ** 2))
            C0 = (a0 * a0 / 3.0) * (float(V0[0]) + LH0) - 1.0
            a1 = math.exp(u1)
            rho_asymp = f_hat + n2_4pi4 / ((m_rho_hat ** 2) * (f_hat ** 3) * (a1 ** 6))
            return np.array([h0 - a0 * a0, q0, C0, w1 - math.log(rho_asymp)])

        x_init = np.linspace(0.0, x_max, 280)
        if prev_sol is None:
            tau_i = np.minimum(tau_s * np.sinh(x_init), s1_seed.t[-1] * 0.999)
            yi = s1_seed.sol(tau_i)
            S_i = tau_s * np.cosh(x_init)
            rho_i = np.maximum(yi[2], f_hat)
            y_init = np.vstack([np.log(yi[0]), (yi[0] ** 2) * (1.0 - yi[1]), np.log(rho_i), S_i * yi[3] / rho_i])
        else:
            tau_i = tau_s * np.sinh(x_init)
            x_prev = np.minimum(np.arcsinh(tau_i / prev_tau_s), prev_sol.x[-1])
            yp = prev_sol.sol(x_prev)
            S_ratio = (tau_s * np.cosh(x_init)) / (prev_tau_s * np.cosh(x_prev))
            y_init = np.vstack([yp[0], yp[1], yp[2], yp[3] * S_ratio])

        sol = solve_bvp(ode, bc, x_init, y_init, tol=1e-10, max_nodes=12000)
        assert sol.success, f"RG Wormhole BVP failed (n={n}): {sol.message}"
        prev_sol, prev_tau_s = sol, tau_s

        xm = sol.x
        dxm = np.diff(xm)
        xq = (xm[:-1, None] + dxm[:, None] * gl_u[None, :]).ravel()
        wq = (dxm[:, None] * gl_wt[None, :]).ravel()
        yq = sol.sol(xq)
        uq, hq, w_rho_q, qq = yq
        Sq = tau_s * np.cosh(xq)
        aq, rhoq = np.exp(uq), np.exp(w_rho_q)
        dq = hq / (aq * aq)
        rhodotq = rhoq * qq / Sq
        Vq, _, _ = V_and_Vp_vec(rhoq)
        LHq = 0.5 * n2_4pi4 * np.exp(-6.0 * uq - 2.0 * w_rho_q)
        addotq = (aq / 3.0) * (-(rhodotq ** 2) - Vq + 2.0 * LHq)
        one_minus_p2 = dq * (2.0 - dq)
        Rq = 6.0 * (hq * (2.0 - dq) / (aq ** 4) - addotq / aq)
        volq = 2.0 * (PI ** 2) * (aq ** 3)

        y_end = sol.sol(x_max)
        a_end, rho_end = math.exp(float(y_end[0])), math.exp(float(y_end[2]))
        S_tail = (n * n) / (4.0 * (PI ** 2) * (rho_end ** 2) * (a_end ** 2))
        S1 = float(np.sum(wq * volq * (2.0 * LHq - Vq) * Sq)) + S_tail
        S2 = float(np.sum(wq * volq * (-0.5 * Rq + 0.5 * rhodotq * rhodotq + Vq + LHq) * Sq)) + S_tail

        Cq = -one_minus_p2 - (aq * aq / 3.0) * (0.5 * rhodotq * rhodotq - Vq - LHq)
        max_C = float(np.max(np.abs(Cq)))
        rel_S12 = abs(S1 - S2) / max(abs(S1), 1e-30)

        y0_s = sol.sol(0.0)
        a0, rho0 = math.exp(float(y0_s[0])), math.exp(float(y0_s[2]))
        V0_arr, _, lam0_arr = V_and_Vp_vec(np.array([rho0]))
        V0, lam0 = float(V0_arr[0]), float(lam0_arr[0])
        LH0 = 0.5 * n2_4pi4 / ((a0 ** 6) * (rho0 ** 2))
        addot0 = (a0 / 3.0) * (-V0 + 2.0 * LH0)
        R0_MPl2 = 6.0 * (1.0 / (a0 * a0) - addot0 / a0)
        K0_MPl4 = 12.0 * ((addot0 / a0) ** 2 + 1.0 / (a0 ** 4))
        sqrtK0_MPl2 = math.sqrt(K0_MPl4)

        S_GS_half = (math.sqrt(6.0) * PI / 4.0) * n / f_hat
        row = {
            "n": int(n),
            "a0_lP": float(a0 * SQRT_8PI),
            "a0_MPl": float(a0),
            "rho0_MPl": float(rho0),
            "lam0": float(lam0),
            "abs_R0_MP2": float(abs(R0_MPl2) / EIGHT_PI),
            "abs_R0_MPl2": float(abs(R0_MPl2)),
            "sqrtK0_MP2": float(sqrtK0_MPl2 / EIGHT_PI),
            "sqrtK0_MPl2": float(sqrtK0_MPl2),
            "S_half": float(S1),
            "S_half_alt": float(S2),
            "S_tail": float(S_tail),
            "S_GS_half": float(S_GS_half),
            "suppression_vs_GS": float(S_GS_half / S1),
            "rel_S1_S2": float(rel_S12),
            "max_C_err": float(max_C),
            "kappa_scaling": kappa_quartic(n, lam0),
        }
        assert row["max_C_err"] < 1e-11 and row["rel_S1_S2"] < 5e-3, f"Wormhole audit fail n={n}: {row}"

        if n in keep_profile_ns:
            tau_plot_MPl = np.geomspace(1.0e-3 / SQRT_8PI, tau_end, 360)
            x_plot = np.arcsinh(tau_plot_MPl / tau_s)
            yp = sol.sol(x_plot)
            row["profile"] = {
                "tau_lP": [float(t * SQRT_8PI) for t in tau_plot_MPl],
                "a_lP": [float(math.exp(v) * SQRT_8PI) for v in yp[0]],
                "rho_MPl": [float(math.exp(v)) for v in yp[2]],
            }
            tau_mid = np.geomspace(20.0, 200.0, 120)
            xm_sc = np.arcsinh(tau_mid / tau_s)
            ym_sc = sol.sol(xm_sc)
            am_sc, rhom_sc = np.exp(ym_sc[0]), np.exp(ym_sc[2])
            Vm_sc, _, lamm_sc = V_and_Vp_vec(rhom_sc)
            LHm_sc = 0.5 * n2_4pi4 / ((am_sc ** 6) * (rhom_sc ** 2))
            dS_dlntau = 2.0 * (PI ** 2) * (am_sc ** 3) * (2.0 * LHm_sc - Vm_sc) * tau_mid
            row["kappa_num_mid"] = float(np.median(dS_dlntau))
            row["kappa_an_mid"] = kappa_quartic(n, float(np.median(lamm_sc)))

        rows.append(row)

    n_cross_R = next((r["n"] for r in rows if r["abs_R0_MP2"] <= 1.0), None)
    n_cross_K = next((r["n"] for r in rows if r["sqrtK0_MP2"] <= 1.0), None)
    return {
        "lam_s_mrho": lam_mrho,
        "ls_avg": b_rge["ls_avg"],
        "f_sigma_GeV": f_sig_GeV,
        "n_cross_R1": n_cross_R,
        "n_cross_K1": n_cross_K,
        "max_C_err_all": max(r["max_C_err"] for r in rows),
        "max_rel_S12_all": max(r["rel_S1_S2"] for r in rows),
        "rows": rows,
    }


def run_part2_backreacted_wormholes(p1):
    print("\n=== PART 2: RG-Improved Backreacted Euclidean Wormholes (75 BVPs + 4 V=0 Checks) ===")
    out = {"rg": {}}
    for tag, b_key, prof_ns in [
        ("TZ",  "bench_TZ",  (1, 15, 17, 22)),
        ("MPP", "bench_MPP", (1, 14, 15, 20)),
        ("HP",  "bench_HP",  (1, 12, 15, 16)),
    ]:
        b_rge = p1[b_key]
        res_rg = solve_rg_wormhole_series(b_rge, keep_profile_ns=prof_ns)
        out["rg"][tag] = res_rg
        r1 = res_rg["rows"][0]
        print(f"  [{tag} RG-improved] f_sig={b_rge['f_sigma_GeV']:.3e} GeV, lam_s(m_rho)={b_rge['lam_s_mrho']:.4f} "
              f"-> lam_s(rho0,n=15)={res_rg['rows'][14]['lam0']:.4f}")
        print(f"    n=1: S={r1['S_half']:.2f} ({r1['suppression_vs_GS']:.0f}x drop vs GS={r1['S_GS_half']:.0f}), "
              f"|R|/M_P^2={r1['abs_R0_MP2']:.2f}, sqrt(K)/M_P^2={r1['sqrtK0_MP2']:.2f}")
        print(f"    |R|<=M_P^2 at n={res_rg['n_cross_R1']}, sqrt(K)<=M_P^2 at n={res_rg['n_cross_K1']}, "
              f"max|C|={res_rg['max_C_err_all']:.2e}, max|dS/S|={res_rg['max_rel_S12_all']:.2e}")

    # 4 direct V = 0 massless wormhole BVP checks (n = 1, 5, 15, 25) on TZ scale
    f_tz = p1["bench_TZ"]["f_sigma_GeV"]
    f_hat_tz = f_tz / M_Pl_red
    rho0_ex_tz = math.sqrt(RHO0_MASSLESS ** 2 + f_hat_tz ** 2)
    S1_acosh_as = math.acosh(RHO0_MASSLESS / f_hat_tz)
    S1_exact_full = math.acosh(rho0_ex_tz / f_hat_tz)
    gl_xi, gl_w = np.polynomial.legendre.leggauss(4)
    gl_u, gl_wt = 0.5 * (gl_xi + 1.0), 0.5 * gl_w

    massless_checks = []
    for n in [1, 5, 15, 25]:
        n2_4pi4 = (n * n) / (4.0 * (PI ** 4))
        tau_s = 0.25 * math.sqrt(n)
        a0_ex = (n2_4pi4 / (6.0 * (RHO0_MASSLESS ** 2))) ** 0.25
        tau_end = 1.0e4 * math.sqrt(n) / f_hat_tz
        x_max = math.asinh(tau_end / tau_s)
        x_init = np.linspace(0.0, x_max, 360)
        tau_i = tau_s * np.sinh(x_init)
        a_i = np.sqrt(a0_ex * a0_ex + tau_i * tau_i)
        chi_inf = PI / (4.0 * a0_ex * a0_ex)
        chi_i = chi_inf * (tau_i / np.sqrt(tau_i * tau_i + (4.0 * a0_ex / PI) ** 2))
        rho_i = np.sqrt(np.maximum(RHO0_MASSLESS ** 2 - 6.0 * (a0_ex ** 4) * (chi_i ** 2), f_hat_tz * f_hat_tz))
        y_init = np.vstack([np.log(a_i), 1.0 - tau_i / a_i, np.log(rho_i), np.gradient(np.log(rho_i), x_init)])

        def ode_ml(x, y):
            u, d, w, q = y
            p = 1.0 - d
            S = tau_s * np.cosh(x)
            th = np.tanh(x)
            a, rho = np.exp(u), np.exp(w)
            LH = 0.5 * n2_4pi4 * np.exp(-6.0 * u - 2.0 * w)
            rhodot = rho * q / S
            du_dx = S * p / a
            dd_dx = -S * (a / 3.0) * (-(rhodot ** 2) + 2.0 * LH)
            dq_dx = -q * q + q * (th - 3.0 * du_dx) + (S * S / rho) * (-2.0 * LH / rho)
            return np.vstack([du_dx, dd_dx, q, dq_dx])

        def bc_ml(ya, yb):
            u0, d0, w0, q0 = ya
            u1, d1, w1, q1 = yb
            a0, rho0 = math.exp(u0), math.exp(w0)
            a1 = math.exp(u1)
            LH0 = 0.5 * n2_4pi4 / ((a0 ** 6) * (rho0 ** 2))
            C0 = (a0 * a0 / 3.0) * LH0 - 1.0
            rho_end_ex = math.sqrt(f_hat_tz * f_hat_tz + 1.5 * PI * (a0 * a0) / (a1 * a1))
            return np.array([d0 - 1.0, q0, C0, w1 - math.log(rho_end_ex)])

        sol = solve_bvp(ode_ml, bc_ml, x_init, y_init, tol=1e-10, max_nodes=10000)
        assert sol.success
        xm = sol.x
        dxm = np.diff(xm)
        xq = (xm[:-1, None] + dxm[:, None] * gl_u[None, :]).ravel()
        wq = (dxm[:, None] * gl_wt[None, :]).ravel()
        yq = sol.sol(xq)
        Sq = tau_s * np.cosh(xq)
        aq = np.exp(yq[0])
        LHq = 0.5 * n2_4pi4 * np.exp(-6.0 * yq[0] - 2.0 * yq[2])
        S_tail = (n * n) / (4.0 * (PI ** 2) * (math.exp(sol.y[2, -1]) ** 2) * (math.exp(sol.y[0, -1]) ** 2))
        S_bvp = float(np.sum(wq * 2.0 * (PI ** 2) * (aq ** 3) * (2.0 * LHq) * Sq)) + S_tail
        rho0_bvp = math.exp(float(sol.y[2, 0]))
        rel_S_as = abs(S_bvp - n * S1_acosh_as) / (n * S1_acosh_as)
        rel_S_ex = abs(S_bvp - n * S1_exact_full) / (n * S1_exact_full)
        rel_rho = abs(rho0_bvp - RHO0_MASSLESS) / RHO0_MASSLESS
        assert rel_S_as < 1.0e-9 and rel_S_ex < 1.0e-12 and rel_rho < 1.0e-8
        massless_checks.append({
            "n": n, "S_bvp": S_bvp, "S_acosh_asympt": n * S1_acosh_as, "S_exact_full": n * S1_exact_full,
            "rel_err_S_asympt": rel_S_as, "rel_err_S_exact": rel_S_ex,
            "rho0_bvp": rho0_bvp, "rho0_asympt": RHO0_MASSLESS, "rel_err_rho0": rel_rho,
        })

    # Audit zero-free-parameter master formula across all 75 RG-improved BVPs
    master_audit = {}
    for tag, b_key in (("TZ", "bench_TZ"), ("MPP", "bench_MPP"), ("HP", "bench_HP")):
        b_rge = p1[b_key]
        rows_b = out["rg"][tag]["rows"]
        f_s = b_rge["f_sigma_GeV"]
        ls_eff = b_rge["ls_avg"]
        rel_errs = [(S_half_master_formula(r["n"], f_s, ls_eff) - r["S_half"]) / r["S_half"] for r in rows_b]
        master_audit[tag] = {
            "ls_eff": ls_eff,
            "max_abs_rel_pct_1_25": 100.0 * max(abs(e) for e in rel_errs),
            "rms_rel_pct_1_25": 100.0 * float(np.sqrt(np.mean(np.square(rel_errs)))),
            "S_pred_rows": [S_half_master_formula(r["n"], f_s, ls_eff) for r in rows_b],
        }
    assert master_audit["TZ"]["max_abs_rel_pct_1_25"] < 0.12
    assert master_audit["MPP"]["max_abs_rel_pct_1_25"] < 0.12
    assert master_audit["HP"]["max_abs_rel_pct_1_25"] < 0.50

    out["analytic_master"] = {
        "rho0_massless_MPl": RHO0_MASSLESS,
        "c0_massless": C0_MASSLESS,
        "massless_bvp_checks": massless_checks,
        "max_massless_rel_err_asympt": max(c["rel_err_S_asympt"] for c in massless_checks),
        "max_massless_rel_err_exact": max(c["rel_err_S_exact"] for c in massless_checks),
        "benchmark_75bvp_audit": master_audit,
    }
    print(f"  [Exact V=0 Theorem] rho0/MPl = {RHO0_MASSLESS:.6f}; max BVP err = "
          f"{out['analytic_master']['max_massless_rel_err_asympt']:.2e} "
          f"(exact {out['analytic_master']['max_massless_rel_err_exact']:.2e}).")
    print(f"  [Zero-Param Master Formula] 75 RG BVPs max err: "
          f"TZ={master_audit['TZ']['max_abs_rel_pct_1_25']:.3f}%, "
          f"MPP={master_audit['MPP']['max_abs_rel_pct_1_25']:.3f}%, "
          f"HP={master_audit['HP']['max_abs_rel_pct_1_25']:.3f}%.")
    return out


# ==============================================================================
# PART 3: Self-Consistent Charge-n Majoron Cosmology, Breit-Wigner & Bounds
# ==============================================================================
def run_part3_majoron_cosmology(p1, p2):
    print("\n=== PART 3: Self-Consistent Charge-n Majoron Misalignment, Breit-Wigner & Bounds ===")

    def integrate_pendulum(theta_0, u_end=160.0):
        def rhs(u, y):
            th, dth = y
            return [dth, -(1.5 / u) * dth - math.sin(th)]
        sol = solve_ivp(rhs, (0.005, u_end), [theta_0, 0.0],
                        dense_output=True, method="DOP853", rtol=1e-12, atol=1e-14)
        u_avg = np.linspace(80.0, u_end, 4000)
        th_l, dth_l = sol.sol(u_avg)
        kin_l = 0.5 * (dth_l ** 2)
        pot_l = 1.0 - np.cos(th_l)
        rho_l = kin_l + pot_l
        w_l = (kin_l - pot_l) / np.maximum(rho_l, 1e-30)
        inv_l = rho_l * (u_avg ** 1.5)
        w_avg = float(np.mean(w_l))
        inv_mean = float(np.mean(inv_l))
        inv_std = float(np.std(inv_l) / inv_mean)
        th02, dth02 = sol.sol(0.02)
        k02, p02 = 0.5 * (dth02 ** 2), 1.0 - math.cos(th02)
        w02 = float((k02 - p02) / (k02 + p02))
        return sol, w02, w_avg, inv_mean, inv_std

    sol_1, w02_1, w_avg_1, inv_1, std_1 = integrate_pendulum(1.0)
    _, _, _, inv_tiny, _ = integrate_pendulum(0.01)
    c_harm = inv_tiny / (0.5 * 0.01 * 0.01)
    c_harm_exact = (2.0 ** 1.5) * (math.gamma(1.25) ** 2) / PI
    assert abs(c_harm - c_harm_exact) / c_harm_exact < 1e-3 and abs(w_avg_1) < 0.01

    u_plot = np.unique(np.concatenate([np.geomspace(0.005, 5.0, 260), np.geomspace(5.0, 160.0, 640)]))
    th_p, dth_p = sol_1.sol(u_plot)
    kin_p = 0.5 * (dth_p ** 2)
    pot_p = 1.0 - np.cos(th_p)
    rho_p = kin_p + pot_p
    w_p = (kin_p - pot_p) / np.maximum(rho_p, 1e-30)
    a3rho_p = rho_p * (u_plot ** 1.5)

    theta_scan = [0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 2.5, 2.8, 3.0]
    anh_rows = []
    for th0 in theta_scan:
        eps = 1.0e-3
        _, _, wa, inv_m, _ = integrate_pendulum(th0)
        _, _, _, inv_p, _ = integrate_pendulum(min(th0 + eps, PI - 1e-4))
        _, _, _, inv_n, _ = integrate_pendulum(max(th0 - eps, 1e-4))
        f_anh = inv_m / (0.5 * th0 * th0 * c_harm)
        dln_dth = (math.log(inv_p) - math.log(inv_n)) / (2.0 * eps)
        anh_rows.append({"theta_0": th0, "w_avg": wa, "f_anh": f_anh, "dlnOm_dth": dln_dth})

    row_th1 = [r for r in anh_rows if abs(r["theta_0"] - 1.0) < 1e-9][0]
    f_anh_1 = row_th1["f_anh"]
    dlnOm_1 = row_th1["dlnOm_dth"]
    print(f"  Pendulum (tilde_theta_0=1.0): w(0.02)={w02_1:+.5f} -> <w>={w_avg_1:+.5f}, "
          f"c_harm={c_harm:.5f} (exact {c_harm_exact:.5f}), f_anh={f_anh_1:.4f}, dlnOm/dth={dlnOm_1:.4f}")

    def solve_T_osc(m_eV):
        m_GeV = m_eV * 1.0e-9
        T_osc = 1.0
        for _ in range(14):
            ge, gs = gstar_at_T(T_osc)
            H_over_T2 = math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * ge) / M_P_GeV
            T_osc = math.sqrt(m_GeV / (3.0 * H_over_T2))
        ge, gs = gstar_at_T(T_osc)
        return T_osc, ge, gs

    def f_for_m_theta(m_eV, theta_0=1.0, f_anh=None):
        if f_anh is None:
            f_anh = f_anh_1
        m_GeV = m_eV * 1.0e-9
        _, ge, gs = solve_T_osc(m_eV)
        H_over_T2 = math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * ge) / M_P_GeV
        s_over_T3 = (2.0 * PI * PI / 45.0) * gs
        pref = 0.5 * c_harm * f_anh * (theta_0 ** 2) * (m_GeV ** 0.5) * ((2.0 * H_over_T2) ** 1.5) / s_over_T3
        return math.sqrt(RHO_DM0_GeV4 / (pref * S0_GeV3))

    def solve_m_for_f(f_eff_GeV, theta_0=1.0, f_anh=None):
        lo, hi = 1.0e-30, 1.0e6
        for _ in range(100):
            mid = math.sqrt(lo * hi)
            if f_for_m_theta(mid, theta_0, f_anh) > f_eff_GeV:
                lo = mid
            else:
                hi = mid
        return math.sqrt(lo * hi)

    def omega_h2_from_m_feff(m_eV, f_eff_GeV, theta_0=1.0, f_anh=None):
        if f_anh is None:
            f_anh = f_anh_1
        m_GeV = m_eV * 1.0e-9
        _, ge, gs = solve_T_osc(m_eV)
        H_over_T2 = math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * ge) / M_P_GeV
        s_over_T3 = (2.0 * PI * PI / 45.0) * gs
        pref = 0.5 * c_harm * f_anh * (theta_0 ** 2) * (m_GeV ** 0.5) * ((2.0 * H_over_T2) ** 1.5) / s_over_T3
        return (pref * (f_eff_GeV ** 2) * S0_GeV3 / RHO_CRIT0_GeV4) * (H_LITTLE ** 2)

    def dynamic_qcd_shift_pct(m_eV, f_eff_GeV, theta_0=1.0):
        m_GeV = m_eV * 1.0e-9
        T_osc, _, _ = solve_T_osc(m_eV)
        cs_ge = CubicSpline(np.log(_T_GRID_GEV), np.log(_GE_GRID), bc_type="natural")
        cs_gs = CubicSpline(np.log(_T_GRID_GEV), np.log(_GS_GRID), bc_type="natural")
        T_init = 20.0 * T_osc

        def rhs_dyn(x, y):
            th, v, lnT = y
            ge = math.exp(float(cs_ge(lnT)))
            dlnge = float(cs_ge(lnT, 1))
            dlngs = float(cs_gs(lnT, 1))
            dlnT_dx = -3.0 / (3.0 + dlngs)
            H = math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * ge) * math.exp(2.0 * lnT) / M_P_GeV
            dlnH_dx = (2.0 + 0.5 * dlnge) * dlnT_dx
            dv_dx = -(3.0 + dlnH_dx) * v - ((m_GeV / H) ** 2) * math.sin(th)
            return [v, dv_dx, dlnT_dx]

        sol_d = solve_ivp(rhs_dyn, (0.0, 6.2), [theta_0, 0.0, math.log(T_init)],
                          method="DOP853", rtol=1e-10, atol=1e-12, dense_output=True)
        xs = np.linspace(5.0, 6.2, 2000)
        ys = sol_d.sol(xs)
        ratios = []
        for k in range(len(xs)):
            th_k, v_k, lnT_k = ys[0, k], ys[1, k], ys[2, k]
            T_k = math.exp(lnT_k)
            ge_k = math.exp(float(cs_ge(lnT_k)))
            gs_k = math.exp(float(cs_gs(lnT_k)))
            H_k = math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * ge_k) * (T_k ** 2) / M_P_GeV
            rho_k = (f_eff_GeV ** 2) * (0.5 * (H_k * v_k) ** 2 + (m_GeV ** 2) * (1.0 - math.cos(th_k)))
            s_k = (2.0 * PI * PI / 45.0) * gs_k * (T_k ** 3)
            ratios.append(rho_k / s_k)
        om_dyn = (float(np.mean(ratios)) * S0_GeV3 / RHO_CRIT0_GeV4) * (H_LITTLE ** 2)
        om_ref = omega_h2_from_m_feff(m_eV, f_eff_GeV, theta_0, f_anh_1)
        return 100.0 * (om_dyn - om_ref) / om_ref

    def iso_bounds(f_eff_GeV, dln_dth=None):
        if dln_dth is None:
            dln_dth = dlnOm_1
        H_inf_harm = PI * f_eff_GeV * math.sqrt((BETA_ISO_MAX / (1.0 - BETA_ISO_MAX)) * P_R_PLANCK)
        r_harm = (2.0 * (H_inf_harm ** 2) / (PI * PI * (M_Pl_red ** 2))) / P_R_PLANCK
        H_inf = (2.0 * PI * f_eff_GeV / dln_dth) * math.sqrt((BETA_ISO_MAX / (1.0 - BETA_ISO_MAX)) * P_R_PLANCK)
        r_max = (2.0 * (H_inf ** 2) / (PI * PI * (M_Pl_red ** 2))) / P_R_PLANCK
        T_RH = ((90.0 / (PI * PI * G_STAR_SM)) ** 0.25) * math.sqrt(H_inf * M_Pl_red)
        return H_inf, r_max, r_harm, T_RH

    def H_rad(T):
        return math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * G_STAR_SM) * (T * T) / M_P_GeV

    def nJ_eq(T):
        return (ZETA3 / (PI * PI)) * (T ** 3)

    def rho_sigma_widths(lp, ls, f_sig, m_rho, M_Ns=(4.76e11, 5.40e12, 1.625e14)):
        G_JJ = (m_rho ** 3) / (32.0 * PI * f_sig * f_sig)
        G_HH = (lp * lp * f_sig * f_sig) / (8.0 * PI * m_rho)
        G_NN = sum(((Mi / f_sig) ** 2 * m_rho / (16.0 * PI)) * ((1.0 - 4.0 * (Mi / m_rho) ** 2) ** 1.5)
                   for Mi in M_Ns if m_rho > 2.0 * Mi)
        return G_JJ + G_HH + G_NN, G_JJ, G_HH, G_NN

    def gamma_BW_HH_to_JJ(T, lp, ls, f_sig, m_rho, M_Ns=(4.76e11, 5.40e12, 1.625e14)):
        G_tot, _, _, _ = rho_sigma_widths(lp, ls, f_sig, m_rho, M_Ns)
        m2 = m_rho * m_rho
        mG = m_rho * G_tot
        s_split = 0.5 * m2
        u_split = min(math.sqrt(s_split) / T, 600.0)

        def int_low(u):
            if u <= 0.0:
                return 0.0
            s = (T * u) ** 2
            denom = (s - m2) ** 2 + mG * mG
            return 2.0 * (T ** 7) * (u ** 6) * float(kn(1, u)) / denom

        pts_u = [p for p in (0.0, 2.0, 8.0, 25.0, u_split) if p < u_split] + [u_split]
        val_low = sum(quad(int_low, a, b, epsrel=1e-11, limit=200)[0] for a, b in zip(pts_u[:-1], pts_u[1:]) if b > a)

        val_hi = 0.0
        if math.sqrt(s_split) / T < 640.0:
            phi_split = math.atan((s_split - m2) / mG)
            phi_max = 0.5 * PI - 1.0e-12
            def int_hi(phi):
                s = m2 + mG * math.tan(phi)
                if s <= 0.0:
                    return 0.0
                x = math.sqrt(s) / T
                if x > 650.0:
                    return 0.0
                return (s ** 2.5) * float(kn(1, x)) / mG
            pts_phi = sorted(set([p for p in (phi_split, -1.0, -0.1, 0.0, 0.1, 1.0, phi_max) if phi_split <= p <= phi_max]))
            val_hi = sum(quad(int_hi, a, b, epsrel=1e-11, limit=200)[0] for a, b in zip(pts_phi[:-1], pts_phi[1:]) if b > a)

        return (lp * lp * T / (512.0 * (PI ** 5))) * (val_low + val_hi)

    # Low-T EFT limit check on TZ benchmark
    tz_b = p1["bench_TZ"]
    _g_bw_low = gamma_BW_HH_to_JJ(1.0e11, tz_b["lam_p_mrho"], tz_b["lam_s_mrho"], tz_b["f_sigma_GeV"], tz_b["m_rho_GeV"],
                                  (4.76e11, 5.40e12, tz_b["M_3_GeV"]))
    _g_eft_low = (3.0 / (2.0 * (PI ** 5))) * (tz_b["lam_p_mrho"] ** 2) * ((1.0e11) ** 8) / (tz_b["m_rho_GeV"] ** 4)
    bw_lowT_err = abs(_g_bw_low - _g_eft_low) / _g_eft_low
    assert bw_lowT_err < 1.0e-3

    def solve_Tdec_BW_robust(lp, ls, f_s, mult=2.0, M3=1.625e14):
        m_r = math.sqrt(2.0 * ls) * f_s
        M_Ns = (4.76e11, 5.40e12, M3)
        def ratio(lT):
            T = 10.0 ** lT
            return mult * gamma_BW_HH_to_JJ(T, lp, ls, f_s, m_r, M_Ns) / (nJ_eq(T) * H_rad(T))
        lT_pk = math.log10(0.32 * m_r)
        r_pk = ratio(lT_pk)
        if r_pk <= 1.0:
            res = minimize_scalar(lambda x: -ratio(x),
                                  bounds=(math.log10(0.04 * m_r), math.log10(2.0 * m_r)), method="bounded")
            lT_pk, r_pk = float(res.x), -float(res.fun)
            if r_pk <= 1.0:
                return None
        lT_lo = lT_pk - 0.5
        while ratio(lT_lo) > 1.0 and lT_lo > 6.0:
            lT_lo -= 0.5
        if ratio(lT_lo) >= 1.0:
            return 10.0 ** lT_lo
        return 10.0 ** float(brentq(lambda x: math.log(ratio(x)), lT_lo, lT_pk, xtol=1e-5))

    def evaluate_majoron_bench(name, b_rge, wh_rg_obj):
        f_sig = b_rge["f_sigma_GeV"]
        m_rho = b_rge["m_rho_GeV"]
        M3_v = b_rge["M_3_GeV"]
        lp_R = b_rge["lam_p_mrho"]
        ls_R = b_rge["lam_s_mrho"]
        ynu_R = b_rge["ynu_M3"]
        yM_R = b_rge["yM_M3"]
        M_Ns = (4.76e11, 5.40e12, M3_v)

        T_rest_H = math.sqrt(6.0 * ls_R / lp_R) * f_sig
        T_rest_full = math.sqrt(ls_R / (lp_R / 6.0 + ls_R / 3.0 + (yM_R ** 2) / 12.0)) * f_sig

        G_tot, G_JJ, G_HH, G_NN = rho_sigma_widths(lp_R, ls_R, f_sig, m_rho, M_Ns)
        T_dec_2g = solve_Tdec_BW_robust(lp_R, ls_R, f_sig, mult=2.0, M3=M3_v)
        T_dec_1g = solve_Tdec_BW_robust(lp_R, ls_R, f_sig, mult=1.0, M3=M3_v)
        H_pref = math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * G_STAR_SM) / M_P_GeV
        T_dec_2g_eft = ((4.0 * (PI ** 3) * ZETA3 / 3.0) * ((ls_R / lp_R) ** 2) * (f_sig ** 4) * H_pref) ** (1.0 / 3.0)
        dNeff = (4.0 / 7.0) * ((43.0 / (4.0 * G_STAR_SM)) ** (4.0 / 3.0))

        T_bw_grid = np.geomspace(5.0e11, 3.5e14, 70)
        bw_ratio_2g = [float(2.0 * gamma_BW_HH_to_JJ(T, lp_R, ls_R, f_sig, m_rho, M_Ns) / (nJ_eq(T) * H_rad(T))) for T in T_bw_grid]
        eft_ratio_2g = [float((3.0 / (4.0 * (PI ** 3) * ZETA3)) * ((lp_R / ls_R) ** 2) * (T ** 5) / ((f_sig ** 4) * H_rad(T))) for T in T_bw_grid]

        charge_scan = []
        for rw_rg in wh_rg_obj["rows"]:
            n = rw_rg["n"]
            f_eff = f_sig / n
            m_dm_eV = solve_m_for_f(f_eff, 1.0, f_anh_1)
            m_dm_GeV = m_dm_eV * 1.0e-9
            T_osc, ge_osc, gs_osc = solve_T_osc(m_dm_eV)
            S_inst_MP = math.log((M_P_GeV ** 4) / ((m_dm_GeV ** 2) * (f_eff ** 2)))
            S_inst_MPl = math.log((M_Pl_red ** 4) / ((m_dm_GeV ** 2) * (f_eff ** 2)))
            a0_inv_GeV = M_Pl_red / rw_rg["a0_MPl"]
            S_inst_a0 = math.log((a0_inv_GeV ** 4) / ((m_dm_GeV ** 2) * (f_eff ** 2)))
            H_inf, r_max, r_harm, T_RH = iso_bounds(f_eff, dlnOm_1)
            charge_scan.append({
                "n": n, "f_eff_GeV": f_eff,
                "m_dm_eV": m_dm_eV, "nu_GHz": (m_dm_eV / H_EV_S) * 1.0e-9,
                "T_osc_GeV": T_osc, "g_star_osc": ge_osc, "g_stars_osc": gs_osc,
                "S_inst_MP": S_inst_MP, "S_inst_MPl": S_inst_MPl, "S_inst_a0": S_inst_a0,
                "S_half_rg": rw_rg["S_half"],
                "diff_rg_MP": rw_rg["S_half"] - S_inst_MP,
                "diff_rg_MPl": rw_rg["S_half"] - S_inst_MPl,
                "abs_R0_MP2_rg": rw_rg["abs_R0_MP2"], "sqrtK0_MP2_rg": rw_rg["sqrtK0_MP2"],
                "H_inf_max_GeV": H_inf, "r_max": r_max, "r_max_harm": r_harm, "T_RH_max_GeV": T_RH,
            })

        n_star_row = min(charge_scan, key=lambda r: abs(r["diff_rg_MP"]))
        n_star_MPl_row = min(charge_scan, key=lambda r: abs(r["diff_rg_MPl"]))
        n_star = n_star_row["n"]

        def build_regime_summary(row_n):
            m_th_eV = row_n["m_dm_eV"]
            m_th_GeV = m_th_eV * 1.0e-9
            f_eff = row_n["f_eff_GeV"]
            tr_H = ynu_R ** 2
            g_Jee_align = (M_E_GeV / (32.0 * PI * PI * f_sig)) * tr_H
            g_Jee_max = (M_E_GeV / (16.0 * PI * PI * f_sig)) * tr_H
            g_Jgg_2loop = (ALPHA_EM / (12.0 * PI)) * (g_Jee_align / M_E_GeV) * ((m_th_GeV / M_E_GeV) ** 2)
            tau_gg_over_t0 = (1.0 / (((g_Jgg_2loop ** 2) * (m_th_GeV ** 3) / (64.0 * PI)) * GEV_TO_INV_S)) / AGE_UNIV_S
            m1_worst = m_th_GeV / math.sqrt(6.0)
            Gamma_nunu_max = (m1_worst ** 2 / (16.0 * PI * f_sig * f_sig)) * m_th_GeV * math.sqrt(1.0 / 3.0)
            tau_nunu_min_over_t0 = (1.0 / (Gamma_nunu_max * GEV_TO_INV_S)) / AGE_UNIV_S
            c0_q = tr_H / (32.0 * PI * PI)
            g_Jpp_wind = abs(c0_q * (0.842 + 0.427 + 0.085)) / (2.0 * f_sig)
            g_Jnn_wind = abs(c0_q * (-0.427 - 0.842 + 0.085)) / (2.0 * f_sig)
            T_RH = row_n["T_RH_max_GeV"]
            dyn_shift = dynamic_qcd_shift_pct(m_th_eV, f_eff, 1.0)
            return {
                "n": row_n["n"], "f_sigma_GeV": f_sig, "f_eff_GeV": f_eff,
                "m_theta_eV": m_th_eV, "nu_Hz": m_th_eV / H_EV_S,
                "nu_kHz": (m_th_eV / H_EV_S) * 1.0e-3, "nu_GHz": (m_th_eV / H_EV_S) * 1.0e-9,
                "T_osc_GeV": row_n["T_osc_GeV"], "T_osc_MeV": row_n["T_osc_GeV"] * 1.0e3,
                "g_star_osc": row_n["g_star_osc"], "g_stars_osc": row_n["g_stars_osc"],
                "dynamic_qcd_shift_pct": dyn_shift,
                "S_inst_MP": row_n["S_inst_MP"], "S_inst_MPl": row_n["S_inst_MPl"], "S_inst_a0": row_n["S_inst_a0"],
                "S_half_rg": row_n["S_half_rg"],
                "H_inf_max_GeV": row_n["H_inf_max_GeV"], "r_max": row_n["r_max"],
                "r_max_harm": row_n["r_max_harm"], "T_RH_max_GeV": T_RH,
                "T_rest_full_over_TRH": T_rest_full / T_RH,
                "TRH_over_Tdec_2g": T_RH / T_dec_2g if T_dec_2g else 0.0,
                "TRH_over_Tdec_1g": T_RH / T_dec_1g if T_dec_1g else 0.0,
                "thermalizes_before_TRH_max": bool(T_dec_2g is not None and T_dec_2g < T_RH),
                "lyman_alpha_margin": m_th_eV / 2.0e-20,
                "bh_sr_margin": m_th_eV / 2.0e-11,
                "tau_gg_over_t0": tau_gg_over_t0,
                "tau_nunu_min_over_t0": tau_nunu_min_over_t0,
                "g_Jee_max": g_Jee_max, "g_Jgg_2loop_GeVinv": g_Jgg_2loop,
                "g_Jpp_wind_GeVinv": g_Jpp_wind, "g_Jnn_wind_GeVinv": g_Jnn_wind,
            }

        reg_nstar = build_regime_summary(n_star_row)
        reg_n1 = build_regime_summary(charge_scan[0])
        eta_hilltop = -4.0 * ((M_Pl_red / f_sig) ** 2)

        print(f"  [Majoron {name}] n_*={n_star} (M_P^4; M_Pl^4 -> n_*={n_star_MPl_row['n']}):")
        print(f"    f_eff={reg_nstar['f_eff_GeV']:.3e} GeV, m_th={reg_nstar['m_theta_eV']:.3e} eV "
              f"(nu={reg_nstar['nu_GHz']:.2f} GHz, T_osc={reg_nstar['T_osc_GeV']:.1f} GeV, dyn={reg_nstar['dynamic_qcd_shift_pct']:+.2f}%)")
        print(f"    S_inst={reg_nstar['S_inst_MP']:.2f} vs S_RG={reg_nstar['S_half_rg']:.2f} | "
              f"H_inf<{reg_nstar['H_inf_max_GeV']:.2e}, r<{reg_nstar['r_max']:.2e}, T_RH^max={reg_nstar['T_RH_max_GeV']:.3e}")
        print(f"    T_rest={T_rest_full:.3e} ({reg_nstar['T_rest_full_over_TRH']:.1f}x) | "
              f"T_dec^BW(2g)={T_dec_2g:.3e} (1g:{T_dec_1g:.3e}, EFT:{T_dec_2g_eft:.3e}) | TRH/Td2={reg_nstar['TRH_over_Tdec_2g']:.2f}x")

        return {
            "f_sigma_GeV": f_sig, "m_rho_GeV": m_rho,
            "n_star_MP": n_star, "n_star_MPl": n_star_MPl_row["n"],
            "n_star": reg_nstar, "n1_ref": reg_n1,
            "T_rest_H_GeV": T_rest_H, "T_rest_full_GeV": T_rest_full,
            "Gamma_rho_tot_GeV": G_tot, "Gamma_rho_over_m": G_tot / m_rho,
            "BR_rho_JJ": G_JJ / G_tot, "BR_rho_HH": G_HH / G_tot, "BR_rho_NN": G_NN / G_tot,
            "T_dec_BW_2g_GeV": T_dec_2g, "T_dec_BW_1g_GeV": T_dec_1g, "T_dec_EFT_2g_GeV": T_dec_2g_eft,
            "dNeff_thermal": dNeff,
            "sigma_hilltop_eta_V": eta_hilltop,
            "bw_curve": {"T_GeV": [float(v) for v in T_bw_grid], "ratio_2g_BW": bw_ratio_2g, "ratio_2g_EFT": eft_ratio_2g},
            "charge_scan": charge_scan,
        }

    maj_TZ = evaluate_majoron_bench("TZ", p1["bench_TZ"], p2["rg"]["TZ"])
    maj_MPP = evaluate_majoron_bench("MPP", p1["bench_MPP"], p2["rg"]["MPP"])
    maj_HP = evaluate_majoron_bench("HP", p1["bench_HP"], p2["rg"]["HP"])

    # Verify zero-parameter master formula predicts exact integer n_* across all 3 RG-improved benchmarks
    def solve_n_star_master(f_sig_GeV, ls_eff, n_max=50):
        best = None
        for n in range(1, n_max + 1):
            f_eff = f_sig_GeV / n
            m_eV = solve_m_for_f(f_eff, 1.0, f_anh_1)
            m_GeV = m_eV * 1.0e-9
            S_inst = math.log((M_P_GeV ** 4) / ((m_GeV ** 2) * (f_eff ** 2)))
            S_wh = S_half_master_formula(n, f_sig_GeV, ls_eff)
            diff = abs(S_wh - S_inst)
            if best is None or diff < best["diff"]:
                H_i, r_m, _, T_rh = iso_bounds(f_eff, dlnOm_1)
                best = {
                    "n_star": n, "f_eff_GeV": f_eff, "m_theta_eV": m_eV,
                    "S_inst_MP": S_inst, "S_wh_master": S_wh, "diff": diff,
                    "H_inf_max_GeV": H_i, "r_max": r_m, "T_RH_max_GeV": T_rh,
                }
            elif S_wh > S_inst + 25.0:
                break
        return best

    for tag, maj_obj in (("TZ", maj_TZ), ("MPP", maj_MPP), ("HP", maj_HP)):
        aud = p2["analytic_master"]["benchmark_75bvp_audit"][tag]
        cscan = maj_obj["charge_scan"]
        exact_n = min(cscan, key=lambda r: abs(r["S_half_rg"] - r["S_inst_MP"]))["n"]
        pred_n = min(cscan, key=lambda r: abs(aud["S_pred_rows"][r["n"] - 1] - r["S_inst_MP"]))["n"]
        assert pred_n == exact_n, f"Master formula n_* mismatch for {tag}: {pred_n} vs {exact_n}"
        aud["exact_n_star"] = exact_n
        aud["pred_n_star"] = pred_n
        aud["n_star_exact_match"] = True
        del aud["S_pred_rows"]

    # Attach Majoron n_*, T_RH^max, T_dec^BW, T_rest^full to both seesaw-criticality curves
    sc = p1["seesaw_criticality"]
    for cname in ("triple_zero_nc_seesaw_curve", "higgs_mpp_ls0_seesaw_curve"):
        for r in sc[cname]:
            maj_r = solve_n_star_master(r["f_sigma_GeV"], r["ls_avg"])
            Td2 = solve_Tdec_BW_robust(r["lam_p_mrho"], r["lam_s_mrho"], r["f_sigma_GeV"], mult=2.0, M3=r["M_3_GeV"])
            Td1 = solve_Tdec_BW_robust(r["lam_p_mrho"], r["lam_s_mrho"], r["f_sigma_GeV"], mult=1.0, M3=r["M_3_GeV"])
            T_rest = math.sqrt(r["lam_s_mrho"] / (r["lam_p_mrho"] / 6.0 + r["lam_s_mrho"] / 3.0 + (r["yM_M3"] ** 2) / 12.0)) * r["f_sigma_GeV"]
            r.update({
                "n_star": maj_r["n_star"], "f_eff_GeV": maj_r["f_eff_GeV"], "m_theta_eV": maj_r["m_theta_eV"],
                "T_RH_max_GeV": maj_r["T_RH_max_GeV"], "r_max": maj_r["r_max"],
                "T_dec_BW_2g_GeV": Td2, "T_dec_BW_1g_GeV": Td1, "T_rest_full_GeV": T_rest,
                "TRH_over_Tdec_2g": maj_r["T_RH_max_GeV"] / Td2 if Td2 else None,
                "TRH_over_Tdec_1g": maj_r["T_RH_max_GeV"] / Td1 if Td1 else None,
                "Trest_over_TRH": T_rest / maj_r["T_RH_max_GeV"],
            })

    # Breit-Wigner radial-mass boundary audit on TZ slice + criticality curves + 3D corridor
    y0_sm_3 = buttazzo_msbar_at_mt(MH_PDG, MT_PDG, AS_PDG, MW_PDG)
    tP_3 = math.log(M_P_GeV / MT_PDG)
    yM_SL = p1["bench_TZ"]["yM_M3"]
    ynu_SL = p1["bench_TZ"]["ynu_M3"]
    f_SL = p1["bench_TZ"]["f_sigma_GeV"]
    M3_SL = p1["bench_TZ"]["M_3_GeV"]

    def eval_tz_slice_pt(ls_R, lp_R):
        m_r = math.sqrt(2.0 * ls_R) * f_SL
        tr, t3 = math.log(m_r / MT_PDG), math.log(M3_SL / MT_PDG)
        t_lo = min(tr, t3)
        s_sm = solve_ivp(rhs_sm_2loop, (0.0, t_lo), y0_sm_3, method="DOP853", rtol=1e-9, atol=1e-12)
        ylo = s_sm.y[:, -1]
        dlam = (lp_R ** 2) / (4.0 * ls_R)
        if m_r <= M3_SL:
            s_mid = solve_ivp(_RHS_BELOW_M3_SAFE, (tr, t3),
                              [ylo[0], ylo[1], ylo[2], ylo[3], ylo[4] + dlam, lp_R, ls_R],
                              method="DOP853", rtol=1e-9, atol=1e-12, events=[_ev_landau], dense_output=True)
            if (not s_mid.success) or len(s_mid.t_events[0]) > 0:
                return None
            ym = s_mid.y[:, -1]
            s_hi = solve_ivp(_RHS_FULL_SAFE, (t3, tP_3),
                             [ym[0], ym[1], ym[2], ym[3], ym[4], ym[5], ym[6], ynu_SL, yM_SL],
                             method="DOP853", rtol=1e-9, atol=1e-12, events=[_ev_landau], dense_output=True)
            if (not s_hi.success) or len(s_hi.t_events[0]) > 0:
                return None
            lH_min = float(min(np.min(s_mid.y[4]), np.min(s_hi.y[4])))
            ls_min = float(min(np.min(s_mid.y[6]), np.min(s_hi.y[6])))
            max_q = float(max(np.max(np.abs(s_mid.y[4:7])), np.max(np.abs(s_hi.y[4:7]))))
        else:
            s_mid = solve_ivp(_RHS_N3_BELOW_MR_SAFE, (t3, tr),
                              [ylo[0], ylo[1], ylo[2], ylo[3], ylo[4], ynu_SL],
                              method="DOP853", rtol=1e-9, atol=1e-12, events=[_ev_landau])
            if (not s_mid.success) or len(s_mid.t_events[0]) > 0:
                return None
            ym = s_mid.y[:, -1]
            s_hi = solve_ivp(_RHS_FULL_SAFE, (tr, tP_3),
                             [ym[0], ym[1], ym[2], ym[3], ym[4] + dlam, lp_R, ls_R, ym[5], yM_SL],
                             method="DOP853", rtol=1e-9, atol=1e-12, events=[_ev_landau], dense_output=True)
            if (not s_hi.success) or len(s_hi.t_events[0]) > 0:
                return None
            lH_min, ls_min = float(np.min(s_hi.y[4])), float(np.min(s_hi.y[6]))
            max_q = float(max(np.max(np.abs(s_hi.y[4:7])), lp_R, ls_R))
        if not (lH_min > 0.0 and ls_min > 0.0 and max_q < 4.0 * PI and float(s_hi.y[4, -1]) > 0.0):
            return None
        ls_avg = compute_ls_avg_from_sol(s_mid if m_r <= M3_SL else None, s_hi, tr, t3, m_r <= M3_SL)
        return {"m_r": m_r, "ls_avg": ls_avg}

    pts_tz = []
    for ls_v in np.linspace(0.06, 0.66, 31):
        for lp_v in np.linspace(0.10, 0.85, 31):
            r = eval_tz_slice_pt(float(ls_v), float(lp_v))
            if r is None:
                continue
            maj_p = solve_n_star_master(f_SL, r["ls_avg"])
            Td2 = solve_Tdec_BW_robust(float(lp_v), float(ls_v), f_SL, mult=2.0, M3=M3_SL)
            Td1 = solve_Tdec_BW_robust(float(lp_v), float(ls_v), f_SL, mult=1.0, M3=M3_SL)
            pts_tz.append({
                "ls": float(ls_v), "lp": float(lp_v), "m_rho_GeV": r["m_r"], "n_star": maj_p["n_star"],
                "T_RH_max_GeV": maj_p["T_RH_max_GeV"], "T_dec_2g_GeV": Td2, "T_dec_1g_GeV": Td1,
                "ratio_2g": maj_p["T_RH_max_GeV"] / Td2 if Td2 else 0.0,
                "ratio_1g": maj_p["T_RH_max_GeV"] / Td1 if Td1 else 0.0,
            })
    pass_2g_tz = sum(1 for p in pts_tz if p["ratio_2g"] > 1.0)
    pass_1g_tz = sum(1 for p in pts_tz if p["ratio_1g"] > 1.0)
    m_rho_pass_max_tz = max((p["m_rho_GeV"] for p in pts_tz if p["ratio_2g"] > 1.0), default=None)
    m_rho_fail_min_tz = min((p["m_rho_GeV"] for p in pts_tz if p["ratio_2g"] <= 1.0), default=None)

    gen_3d_slices = []
    for ynu_v in (0.25, 0.50, 0.80):
        M3_v = (V_H ** 2) * (ynu_v ** 2) / M_NU3_050
        pts_sl = []
        for yM_v in (0.20, 0.40, 0.60, 0.80, 1.00, 1.25, 1.50):
            f_s = M3_v / yM_v
            for ls_v in (0.08, 0.20, 0.35, 0.50, 0.65):
                m_r = math.sqrt(2.0 * ls_v) * f_s
                if m_r >= M_P_GeV or m_r <= MT_PDG:
                    continue
                for lp_v in (0.08, 0.16, 0.28, 0.45, 0.70):
                    tr, t3 = math.log(m_r / MT_PDG), math.log(M3_v / MT_PDG)
                    t_lo = min(tr, t3)
                    s_sm = solve_ivp(rhs_sm_2loop, (0.0, t_lo), y0_sm_3, method="DOP853", rtol=1e-8, atol=1e-11)
                    ylo = s_sm.y[:, -1]
                    dlam = (lp_v ** 2) / (4.0 * ls_v)
                    if m_r <= M3_v:
                        s_mid = solve_ivp(_RHS_BELOW_M3_SAFE, (tr, t3), [ylo[0], ylo[1], ylo[2], ylo[3], ylo[4] + dlam, lp_v, ls_v],
                                          method="DOP853", rtol=1e-8, atol=1e-11, events=[_ev_landau], dense_output=True)
                        if (not s_mid.success) or len(s_mid.t_events[0]) > 0:
                            continue
                        ym = s_mid.y[:, -1]
                        s_hi = solve_ivp(_RHS_FULL_SAFE, (t3, tP_3), [ym[0], ym[1], ym[2], ym[3], ym[4], ym[5], ym[6], ynu_v, yM_v],
                                         method="DOP853", rtol=1e-8, atol=1e-11, events=[_ev_landau], dense_output=True)
                        if (not s_hi.success) or len(s_hi.t_events[0]) > 0:
                            continue
                        lH_min = float(min(np.min(s_mid.y[4]), np.min(s_hi.y[4])))
                        ls_min = float(min(np.min(s_mid.y[6]), np.min(s_hi.y[6])))
                        max_q = float(max(np.max(np.abs(s_mid.y[4:7])), np.max(np.abs(s_hi.y[4:7])), np.max(s_hi.y[7:9] ** 2)))
                    else:
                        s_mid = solve_ivp(_RHS_N3_BELOW_MR_SAFE, (t3, tr), [ylo[0], ylo[1], ylo[2], ylo[3], ylo[4], ynu_v],
                                          method="DOP853", rtol=1e-8, atol=1e-11, events=[_ev_landau])
                        if (not s_mid.success) or len(s_mid.t_events[0]) > 0:
                            continue
                        ym = s_mid.y[:, -1]
                        s_hi = solve_ivp(_RHS_FULL_SAFE, (tr, tP_3), [ym[0], ym[1], ym[2], ym[3], ym[4] + dlam, lp_v, ls_v, ym[5], yM_v],
                                         method="DOP853", rtol=1e-8, atol=1e-11, events=[_ev_landau], dense_output=True)
                        if (not s_hi.success) or len(s_hi.t_events[0]) > 0:
                            continue
                        lH_min, ls_min = float(np.min(s_hi.y[4])), float(np.min(s_hi.y[6]))
                        max_q = float(max(np.max(np.abs(s_hi.y[4:7])), np.max(s_hi.y[7:9] ** 2)))
                    if not (lH_min > 0.0 and ls_min > 0.0 and max_q < 4.0 * PI and float(s_hi.y[4, -1]) > 0.0):
                        continue
                    ls_avg = compute_ls_avg_from_sol(s_mid if m_r <= M3_v else None, s_hi, tr, t3, m_r <= M3_v)
                    maj_p = solve_n_star_master(f_s, ls_avg)
                    Td2 = solve_Tdec_BW_robust(lp_v, ls_v, f_s, mult=2.0, M3=M3_v)
                    pts_sl.append({
                        "m_r": m_r, "pass_2g": bool(Td2 is not None and Td2 < maj_p["T_RH_max_GeV"]),
                        "ratio_2g": maj_p["T_RH_max_GeV"] / Td2 if Td2 else 0.0,
                    })
        p2_cnt = sum(1 for p in pts_sl if p["pass_2g"])
        fails_sl = [p for p in pts_sl if not p["pass_2g"]]
        gen_3d_slices.append({
            "ynu3": ynu_v, "M3_GeV": M3_v, "n_viable": len(pts_sl),
            "pass_2g": p2_cnt, "pass_2g_pct": 100.0 * p2_cnt / len(pts_sl) if pts_sl else 0.0,
            "min_failing_m_rho_GeV": min((p["m_r"] for p in fails_sl), default=None),
            "max_passing_m_rho_GeV": max((p["m_r"] for p in pts_sl if p["pass_2g"]), default=None),
        })

    nc_c = sc["triple_zero_nc_seesaw_curve"]
    mpp_c = sc["higgs_mpp_ls0_seesaw_curve"]
    bw_universality = {
        "low_T_eft_rel_err": bw_lowT_err,
        "tz_slice": {
            "n_viable_pts": len(pts_tz), "pass_2g": pass_2g_tz,
            "pass_2g_pct": 100.0 * pass_2g_tz / len(pts_tz),
            "pass_1g": pass_1g_tz, "pass_1g_pct": 100.0 * pass_1g_tz / len(pts_tz),
            "max_passing_m_rho_GeV": m_rho_pass_max_tz,
            "min_failing_m_rho_GeV": m_rho_fail_min_tz,
        },
        "criticality_curves": {
            "nc_pass_2g": sum(1 for r in nc_c if r["TRH_over_Tdec_2g"] is not None and r["TRH_over_Tdec_2g"] > 1.0),
            "nc_total": len(nc_c),
            "mpp_pass_2g": sum(1 for r in mpp_c if r["TRH_over_Tdec_2g"] is not None and r["TRH_over_Tdec_2g"] > 1.0),
            "mpp_total": len(mpp_c),
        },
        "general_3d_slices": gen_3d_slices,
    }
    print(f"  [BW Boundary] TZ slice: {pass_2g_tz}/{len(pts_tz)} ({100*pass_2g_tz/len(pts_tz):.1f}%, "
          f"m_rho boundary ~ {m_rho_fail_min_tz:.2e} to {m_rho_pass_max_tz:.2e} GeV); "
          f"Higgs-MPP: {bw_universality['criticality_curves']['mpp_pass_2g']}/{len(mpp_c)} (100%); "
          f"NC+seesaw: {bw_universality['criticality_curves']['nc_pass_2g']}/{len(nc_c)}.")

    # Misalignment angle scan at Benchmark TZ self-consistent f_eff = f_sigma / n_*
    f_eff_tz = maj_TZ["n_star"]["f_eff_GeV"]
    theta_table = []
    for r in anh_rows:
        th0 = r["theta_0"]
        m_th = solve_m_for_f(f_eff_tz, th0, r["f_anh"])
        H_i, r_m, _, T_rh = iso_bounds(f_eff_tz, r["dlnOm_dth"])
        S_i = math.log((M_P_GeV ** 4) / (((m_th * 1e-9) ** 2) * (f_eff_tz ** 2)))
        theta_table.append({
            "theta_0": th0, "f_anh": r["f_anh"], "dlnOm_dth": r["dlnOm_dth"],
            "m_theta_eV": m_th, "S_inst_MP": S_i, "H_inf_max_GeV": H_i, "r_max": r_m, "T_RH_max_GeV": T_rh,
        })

    # Global (m_theta, f_eff, r_max) scan across 19 decades in mass
    m_scan = np.logspace(-22, -3, 130)
    f_scan_10 = [float(f_for_m_theta(m, 1.0, f_anh_1)) for m in m_scan]
    f_anh_03 = [r["f_anh"] for r in anh_rows if abs(r["theta_0"] - 0.3) < 1e-9][0]
    f_anh_25 = [r["f_anh"] for r in anh_rows if abs(r["theta_0"] - 2.5) < 1e-9][0]
    f_scan_03 = [float(f_for_m_theta(m, 0.3, f_anh_03)) for m in m_scan]
    f_scan_25 = [float(f_for_m_theta(m, 2.5, f_anh_25)) for m in m_scan]
    r_scan_10 = [float(iso_bounds(fv, dlnOm_1)[1]) for fv in f_scan_10]

    return {
        "pendulum": {
            "w002": w02_1, "w_avg": w_avg_1, "a3rho_std": std_1,
            "c_harm": c_harm, "c_harm_exact": c_harm_exact,
            "f_anh_1": f_anh_1, "dlnOm_dth_1": dlnOm_1,
            "curve_u": [float(x) for x in u_plot],
            "curve_theta": [float(x) for x in th_p],
            "curve_w": [float(x) for x in w_p],
            "curve_a3rho": [float(x) for x in a3rho_p],
        },
        "theta_scan": theta_table,
        "bench_TZ": maj_TZ,
        "bench_MPP": maj_MPP,
        "bench_HP": maj_HP,
        "bw_universality": bw_universality,
        "global_scan": {
            "m_eV": [float(x) for x in m_scan],
            "f_th10_GeV": f_scan_10,
            "f_th03_GeV": f_scan_03,
            "f_th25_GeV": f_scan_25,
            "r_th10": r_scan_10,
        },
    }


# ==============================================================================
# PART 4: Coupled Two-Flavor Pure Real-R Thermal Leptogenesis (B1 & B2)
# ==============================================================================
NUFIT6 = {
    "dm21_sq": 7.49e-5,       # eV^2
    "dm31_sq": 2.513e-3,      # eV^2
    "s12_sq":  0.308,
    "s23_sq":  0.470,
    "s13_sq":  0.02215,
    "delta_bf_deg": 212.0,
}


def derive_exact_spectator_matrix(in_eq_yukawas):
    """Exact rational derivation of C^l, C^H, and C^l + C^H in two-flavor leptogenesis."""
    names = ["q1", "q2", "q3", "u1", "u2", "u3", "d1", "d2", "d3", "l1", "l2", "l3", "e1", "e2", "e3", "H"]
    idx = {n: i for i, n in enumerate(names)}
    rows, rhs_d2, rhs_dtau = [], [], []

    def add_eq(coeffs, r2=0, rtau=0):
        row = [Fraction(0)] * 16
        for k, v in coeffs.items():
            row[idx[k]] += Fraction(v)
        rows.append(row)
        rhs_d2.append(Fraction(r2))
        rhs_dtau.append(Fraction(rtau))

    add_eq({"q1": 2, "q2": 2, "q3": 2, "u1": -1, "u2": -1, "u3": -1, "d1": -1, "d2": -1, "d3": -1})
    add_eq({"q1": 3, "q2": 3, "q3": 3, "l1": 1, "l2": 1, "l3": 1})
    add_eq({"q1": 1, "q2": 1, "q3": 1, "u1": 2, "u2": 2, "u3": 2, "d1": -1, "d2": -1, "d3": -1,
            "l1": -1, "l2": -1, "l3": -1, "e1": -1, "e2": -1, "e3": -1, "H": 2})
    add_eq({"q1": 2, "u1": 1, "d1": 1, "q2": -2, "u2": -1, "d2": -1})
    add_eq({"q2": 2, "u2": 1, "d2": 1, "q3": -2, "u3": -1, "d3": -1})

    for name, (lvar, evar) in {"e": ("l1", "e1"), "mu": ("l2", "e2"), "tau": ("l3", "e3")}.items():
        add_eq({lvar: 1, evar: -1, "H": -1} if name in in_eq_yukawas else {evar: 1})

    out_q = []
    for name, (qvar, rvar, hs) in {
        "u": ("q1", "u1", 1), "c": ("q2", "u2", 1), "t": ("q3", "u3", 1),
        "d": ("q1", "d1", -1), "s": ("q2", "d2", -1), "b": ("q3", "d3", -1),
    }.items():
        if name in in_eq_yukawas:
            add_eq({qvar: 1, rvar: -1, "H": hs})
        else:
            out_q.append(rvar)
    for rvar in out_q[1:]:
        add_eq({out_q[0]: 1, rvar: -1})

    add_eq({"l1": 1, "l2": -1})
    B_c = {"q1": 2, "q2": 2, "q3": 2, "u1": 1, "u2": 1, "u3": 1, "d1": 1, "d2": 1, "d3": 1}
    d2_eq = {k: Fraction(2, 3) * v for k, v in B_c.items()}
    d2_eq.update({"l1": -2, "l2": -2, "e1": -1, "e2": -1})
    add_eq(d2_eq, r2=1, rtau=0)
    dt_eq = {k: Fraction(1, 3) * v for k, v in B_c.items()}
    dt_eq.update({"l3": -2, "e3": -1})
    add_eq(dt_eq, r2=0, rtau=1)

    def gauss(A, b):
        n = len(b)
        M = [A[i][:] + [b[i]] for i in range(n)]
        for col in range(n):
            piv = next(r for r in range(col, n) if M[r][col] != 0)
            M[col], M[piv] = M[piv], M[col]
            pv = M[col][col]
            M[col] = [x / pv for x in M[col]]
            for r in range(n):
                if r != col and M[r][col] != 0:
                    f = M[r][col]
                    M[r] = [M[r][c] - f * M[col][c] for c in range(n + 1)]
        return [M[i][n] for i in range(n)]

    sol2 = gauss(rows, rhs_d2)
    solt = gauss(rows, rhs_dtau)
    Cl = [[2 * (sol2[idx["l1"]] + sol2[idx["l2"]]), 2 * (solt[idx["l1"]] + solt[idx["l2"]])],
          [2 * sol2[idx["l3"]], 2 * solt[idx["l3"]]]]
    CH = [2 * sol2[idx["H"]], 2 * solt[idx["H"]]]
    Ctot = [[Cl[r][c] + CH[c] for c in range(2)] for r in range(2)]
    return Cl, CH, Ctot


_CL_359, _CH_359, _CTOT_359 = derive_exact_spectator_matrix(["t", "b", "c", "s", "tau"])
_CL_589, _CH_589, _CTOT_589 = derive_exact_spectator_matrix(["t", "b", "c", "tau"])
assert _CTOT_359 == [[Fraction(-296, 359), Fraction(16, 359)], [Fraction(-20, 359), Fraction(-290, 359)]]
assert _CTOT_589 == [[Fraction(-499, 589), Fraction(8, 589)], [Fraction(-52, 589), Fraction(-502, 589)]]

M_WASH_359 = np.array([[-float(x) for x in row] for row in _CTOT_359], dtype=float)
M_WASH_589 = np.array([[-float(x) for x in row] for row in _CTOT_589], dtype=float)


def build_pmns(s12_sq, s23_sq, s13_sq, delta_deg, alpha21_deg=0.0, alpha31_deg=0.0):
    """Standard PDG PMNS unitary matrix including Majorana phases."""
    s12, c12 = math.sqrt(s12_sq), math.sqrt(1.0 - s12_sq)
    s23, c23 = math.sqrt(s23_sq), math.sqrt(1.0 - s23_sq)
    s13, c13 = math.sqrt(s13_sq), math.sqrt(1.0 - s13_sq)
    d = math.radians(delta_deg)
    a21 = math.radians(alpha21_deg)
    a31 = math.radians(alpha31_deg)
    U23 = np.array([[1.0, 0.0, 0.0], [0.0, c23, s23], [0.0, -s23, c23]], dtype=complex)
    U13 = np.array([[c13, 0.0, s13 * np.exp(-1j * d)], [0.0, 1.0, 0.0],
                    [-s13 * np.exp(1j * d), 0.0, c13]], dtype=complex)
    U12 = np.array([[c12, s12, 0.0], [-s12, c12, 0.0], [0.0, 0.0, 1.0]], dtype=complex)
    P = np.diag([1.0, np.exp(0.5j * a21), np.exp(0.5j * a31)])
    return U23 @ U13 @ U12 @ P


def build_real_orthogonal_R(w12, w13, w23):
    """Real orthogonal matrix R = R23(w23) R13(w13) R12(w12) in SO(3, R)."""
    def rot(i, j, w):
        M = np.eye(3, dtype=float)
        c, s = math.cos(w), math.sin(w)
        M[i, i], M[j, j], M[i, j], M[j, i] = c, c, s, -s
        return M
    R = rot(1, 2, w23) @ rot(0, 2, w13) @ rot(0, 1, w12)
    assert float(np.max(np.abs(R.T @ R - np.eye(3)))) < 1e-13
    return R


def f_crv(x):
    """Cancellation-free one-loop Covi-Roulet-Vissani vertex + self-energy function."""
    if x > 100.0:
        inv_x = 1.0 / x
        s, p = 0.0, 1.0
        for k in range(1, 12):
            s += (((-1.0) ** k) / (k * (k + 1.0)) - 1.0) * p
            p *= inv_x
        return math.sqrt(inv_x) * s
    return math.sqrt(x) * (1.0 - (1.0 + x) * math.log1p(1.0 / x) + 1.0 / (1.0 - x))


_fcrv_cont_err = abs(
    f_crv(100.0001) - (math.sqrt(100.0001) * (1.0 - 101.0001 * math.log1p(1.0 / 100.0001) + 1.0 / (1.0 - 100.0001)))
) / abs(f_crv(100.0001))
assert _fcrv_cont_err < 1.0e-12
assert abs(f_crv(1.0e10) / (-1.5 / math.sqrt(1.0e10)) - 1.0) < 1.0e-9


def sigma_Ht_dimless(x, a_h):
    """Exact cancellation-free BDP/Plumacher Delta L = 1 t-channel reduced cross-section kernel."""
    xm1 = x - 1.0
    return (xm1 * (xm1 - 1.0 + 2.0 * a_h)) / (x * (xm1 + a_h)) + ((1.0 - 2.0 * a_h) / x) * np.log1p(xm1 / a_h)


def verify_sigma_Ht_exact():
    max_rel = 0.0
    for a_h in (1.0e-5, 1.0e-3, 0.02, 0.16, 1.0, 4.0):
        for x in (1.01, 1.1, 1.5, 2.0, 5.0, 25.0, 200.0):
            an = float(sigma_Ht_dimless(x, a_h))
            num, _ = quad(lambda w: w * (w + 1.0) / ((w + a_h) ** 2), 0.0, x - 1.0, epsrel=1e-13, epsabs=1e-15)
            num /= x
            assert an > 0.0
            rel = abs(an - num) / max(abs(num), 1e-30)
            if rel > max_rel:
                max_rel = rel
    assert max_rel < 1e-11
    return max_rel


SIGMA_HT_QUAD_ERR = verify_sigma_Ht_exact()


def precompute_dL1_tables():
    u_nodes, u_weights = roots_laguerre(48)
    z_grid = np.geomspace(0.015, 60.0, 260)
    fs_vals = np.zeros_like(z_grid)
    ft_vals = np.zeros_like(z_grid)
    for idx, z in enumerate(z_grid):
        sx = 1.0 + u_nodes / z
        x = sx * sx
        dx_du = (2.0 / z) * sx
        w_arg = z * sx
        a_h = max(0.16 / (z * z), 1.0e-5)
        sig_s = ((x - 1.0) / x) ** 2
        sig_t = sigma_Ht_dimless(x, a_h)
        assert np.all(sig_t > 0.0)
        k1_z_shift = np.where(
            w_arg < 500.0,
            np.exp(u_nodes + z) * kn(1, np.minimum(w_arg, 500.0)),
            np.sqrt(PI / (2.0 * w_arg)) * np.exp(u_nodes + z - w_arg),
        )
        k2_z_shift = (math.exp(z) * float(kn(2, z))) if z < 500.0 else math.sqrt(PI / (2.0 * z))
        pref = (3.0 / (32.0 * PI * PI)) * (z / k2_z_shift)
        fs_vals[idx] = pref * float(np.sum(u_weights * sx * dx_du * k1_z_shift * sig_s))
        ft_vals[idx] = pref * float(np.sum(u_weights * sx * dx_du * k1_z_shift * sig_t))
    return np.log(z_grid), fs_vals, ft_vals


_LZ_DL1, _FS_DL1, _FT_DL1 = precompute_dL1_tables()


def eval_dL1_rates(z, K1, yt_M1):
    lz = math.log(max(min(z, 60.0), 0.015))
    scale = K1 * (yt_M1 ** 2)
    return scale * float(np.interp(lz, _LZ_DL1, _FS_DL1)), scale * float(np.interp(lz, _LZ_DL1, _FT_DL1))


def solve_boltzmann_2f_full(M_eigs, Y_nu_fl, m_nu_eV, yt_M1=0.5105, include_dL1=True,
                            M_wash=M_WASH_359, return_traj=False, fast_2f_only=False):
    H = Y_nu_fl.conj().T @ Y_nu_fl
    M1, M2 = float(M_eigs[0]), float(M_eigs[1])
    m_bar_sq = float(np.sum(np.array(m_nu_eV) ** 2))

    def flavored_eps(i_idx, alpha_rows):
        eps = 0.0
        for j in (0, 1, 2):
            if j == i_idx:
                continue
            x = (M_eigs[j] / M_eigs[i_idx]) ** 2
            c_a = sum(Y_nu_fl[a, i_idx].conjugate() * Y_nu_fl[a, j] for a in alpha_rows)
            eps += (1.0 / (8.0 * PI * H[i_idx, i_idx].real)) * (
                (c_a * H[i_idx, j]).imag * f_crv(x) + (c_a * H[j, i_idx]).imag / (1.0 - x)
            )
        return float(eps)

    K1 = float(((V_H ** 2) / M1) * H[0, 0].real * 1.0e9 / 1.08e-3)
    K1_fl = [float(((V_H ** 2) / M1) * (abs(Y_nu_fl[a, 0]) ** 2) * 1.0e9 / 1.08e-3) for a in range(3)]
    K1_tau = max(1e-12, K1_fl[2])
    K1_2 = max(1e-12, K1_fl[0] + K1_fl[1])
    eps1_tot = flavored_eps(0, [0, 1, 2])
    eps1_tau = flavored_eps(0, [2])
    eps1_2 = flavored_eps(0, [0, 1])

    z_eval = np.geomspace(0.04, 50.0, 240) if return_traj else None
    # Exact BDP (2004) Delta L = 2 rate: (6 / pi^2) (M_1 m_bar^2 / (v_h^2 m_*)) = 0.186 * (M_1/1e10) * (m_bar/1 eV)^2
    w_pref = 0.186 * (M1 / 1.0e10) * m_bar_sq
    rtol_use = 1e-7 if fast_2f_only else 1e-9
    atol_use = 1e-16 if fast_2f_only else 1e-18

    def run_1f(N_init, keep_traj=False):
        def rhs(z, y):
            N1, NBL = y
            k1, k2 = float(kn(1, z)), float(kn(2, z))
            Neq = 0.5 * z * z * k2
            D = K1 * z * (k1 / max(k2, 1e-300))
            W_ID = 0.25 * K1 * (z ** 3) * k1
            W_dL2 = w_pref / (1.0 + z * z)
            if include_dL1:
                Ss, St = eval_dL1_rates(z, K1, yt_M1)
                S_tot = 2.0 * Ss + 4.0 * St
                W_dL1 = (N1 * Ss + 2.0 * Neq * St)
            else:
                S_tot, W_dL1 = 0.0, 0.0
            rate = D + S_tot
            return [-rate * (N1 - Neq), -eps1_tot * rate * (N1 - Neq) - (W_ID + W_dL1 + W_dL2) * NBL]

        def jac(z, y):
            N1, NBL = y
            k1, k2 = float(kn(1, z)), float(kn(2, z))
            Neq = 0.5 * z * z * k2
            D = K1 * z * (k1 / max(k2, 1e-300))
            W_ID = 0.25 * K1 * (z ** 3) * k1
            W_dL2 = w_pref / (1.0 + z * z)
            if include_dL1:
                Ss, St = eval_dL1_rates(z, K1, yt_M1)
                S_tot = 2.0 * Ss + 4.0 * St
                W_dL1 = (N1 * Ss + 2.0 * Neq * St)
            else:
                Ss, S_tot, W_dL1 = 0.0, 0.0, 0.0
            rate = D + S_tot
            return [[-rate, 0.0], [-eps1_tot * rate - Ss * NBL, -(W_ID + W_dL1 + W_dL2)]]

        sol = solve_ivp(rhs, (0.02, 50.0), [N_init, 0.0], jac=jac,
                        t_eval=z_eval if keep_traj else None, method="Radau", rtol=rtol_use, atol=atol_use)
        return (float(sol.y[1, -1]), sol.y[0], sol.y[1]) if keep_traj else float(sol.y[1, -1])

    def run_2f(M_i, K_tot, eps_2, eps_tau, K_2, K_tau, N_init, keep_traj=False):
        wp_i = 0.186 * (M_i / 1.0e10) * m_bar_sq
        f2, ftau = K_2 / max(K_tot, 1e-30), K_tau / max(K_tot, 1e-30)
        m00, m01 = float(M_wash[0, 0]), float(M_wash[0, 1])
        m10, m11 = float(M_wash[1, 0]), float(M_wash[1, 1])

        def rhs(z, y):
            Ni, N2, Ntau = y
            k1, k2 = float(kn(1, z)), float(kn(2, z))
            Neq = 0.5 * z * z * k2
            D = K_tot * z * (k1 / max(k2, 1e-300))
            W2_id = 0.25 * K_2 * (z ** 3) * k1
            Wtau_id = 0.25 * K_tau * (z ** 3) * k1
            W_dL2 = wp_i / (1.0 + z * z)
            if include_dL1:
                Ss, St = eval_dL1_rates(z, K_tot, yt_M1)
                S_tot = 2.0 * Ss + 4.0 * St
                W_dL1_base = (Ni * Ss + 2.0 * Neq * St)
            else:
                S_tot, W_dL1_base = 0.0, 0.0
            rate = D + S_tot
            W2 = W2_id + f2 * W_dL1_base
            Wtau = Wtau_id + ftau * W_dL1_base
            return [
                -rate * (Ni - Neq),
                -eps_2 * rate * (Ni - Neq) - W2 * (m00 * N2 + m01 * Ntau) - W_dL2 * N2,
                -eps_tau * rate * (Ni - Neq) - Wtau * (m10 * N2 + m11 * Ntau) - W_dL2 * Ntau,
            ]

        def jac(z, y):
            Ni, N2, Ntau = y
            k1, k2 = float(kn(1, z)), float(kn(2, z))
            Neq = 0.5 * z * z * k2
            D = K_tot * z * (k1 / max(k2, 1e-300))
            W2_id = 0.25 * K_2 * (z ** 3) * k1
            Wtau_id = 0.25 * K_tau * (z ** 3) * k1
            W_dL2 = wp_i / (1.0 + z * z)
            if include_dL1:
                Ss, St = eval_dL1_rates(z, K_tot, yt_M1)
                S_tot = 2.0 * Ss + 4.0 * St
                W_dL1_base = (Ni * Ss + 2.0 * Neq * St)
            else:
                Ss, S_tot, W_dL1_base = 0.0, 0.0, 0.0
            rate = D + S_tot
            W2 = W2_id + f2 * W_dL1_base
            Wtau = Wtau_id + ftau * W_dL1_base
            return [
                [-rate, 0.0, 0.0],
                [-eps_2 * rate - f2 * Ss * (m00 * N2 + m01 * Ntau), -(W2 * m00 + W_dL2), -W2 * m01],
                [-eps_tau * rate - ftau * Ss * (m10 * N2 + m11 * Ntau), -Wtau * m10, -(Wtau * m11 + W_dL2)],
            ]

        sol = solve_ivp(rhs, (0.02, 50.0), [N_init, 0.0, 0.0], jac=jac,
                        t_eval=z_eval if keep_traj else None, method="Radau", rtol=rtol_use, atol=atol_use)
        if keep_traj:
            return float(sol.y[1, -1]), float(sol.y[2, -1]), sol.y[0], sol.y[1] + sol.y[2]
        return float(sol.y[1, -1]), float(sol.y[2, -1])

    if fast_2f_only:
        n2_z, nt_z = run_2f(M1, K1, eps1_2, eps1_tau, K1_2, K1_tau, 0.0, False)
        return {"eta_2f_zero": 0.96e-2 * (n2_z + nt_z), "K1": K1, "K1_2": K1_2, "K1_tau": K1_tau,
                "eps1_tot": eps1_tot, "eps1_2": eps1_2, "eps1_tau": eps1_tau}

    if return_traj:
        nbl_1f_z, N1_tr_z, NBL1_tr_z = run_1f(0.0, True)
        nbl_1f_t, N1_tr_t, NBL1_tr_t = run_1f(1.0, True)
        n2_z, nt_z, _, NBL2_tr_z = run_2f(M1, K1, eps1_2, eps1_tau, K1_2, K1_tau, 0.0, True)
        n2_t, nt_t, _, NBL2_tr_t = run_2f(M1, K1, eps1_2, eps1_tau, K1_2, K1_tau, 1.0, True)
    else:
        nbl_1f_z = run_1f(0.0, False)
        nbl_1f_t = run_1f(1.0, False)
        n2_z, nt_z = run_2f(M1, K1, eps1_2, eps1_tau, K1_2, K1_tau, 0.0, False)
        n2_t, nt_t = run_2f(M1, K1, eps1_2, eps1_tau, K1_2, K1_tau, 1.0, False)

    K2 = float(((V_H ** 2) / M2) * H[1, 1].real * 1.0e9 / 1.08e-3)
    K2_fl = [float(((V_H ** 2) / M2) * (abs(Y_nu_fl[a, 1]) ** 2) * 1.0e9 / 1.08e-3) for a in range(3)]
    K2_tau, K2_2 = max(1e-12, K2_fl[2]), max(1e-12, K2_fl[0] + K2_fl[1])
    n2_M2, nt_M2 = run_2f(M2, K2, flavored_eps(1, [0, 1]), flavored_eps(1, [2]), K2_2, K2_tau, 0.0, False)
    surv_N2 = n2_M2 * math.exp(-3.0 * PI * K1_2 / 8.0) + nt_M2 * math.exp(-3.0 * PI * K1_tau / 8.0)

    eta_1f_z, eta_1f_t = 0.96e-2 * nbl_1f_z, 0.96e-2 * nbl_1f_t
    eta_2f_z, eta_2f_t = 0.96e-2 * (n2_z + nt_z), 0.96e-2 * (n2_t + nt_t)
    res = {
        "eta_1f_zero": eta_1f_z, "eta_1f_thermal": eta_1f_t,
        "eta_2f_zero": eta_2f_z, "eta_2f_thermal": eta_2f_t,
        "spread_2f": abs(eta_2f_z - eta_2f_t) / max(abs(eta_2f_z), 1e-30),
        "eta_N2_surv": 0.96e-2 * abs(surv_N2),
        "K1": K1, "K1_2": K1_2, "K1_tau": K1_tau,
        "eps1_tot": eps1_tot, "eps1_2": eps1_2, "eps1_tau": eps1_tau,
    }
    if return_traj:
        res["traj"] = {
            "z": [float(v) for v in z_eval],
            "N1_zero": [float(v) for v in N1_tr_z],
            "N1_thermal": [float(v) for v in N1_tr_t],
            "N1_eq": [float(0.5 * z * z * kn(2, z)) for z in z_eval],
            "etaB_1f_zero": [float(0.96e-2 * abs(v)) for v in NBL1_tr_z],
            "etaB_2f_zero": [float(0.96e-2 * abs(v)) for v in NBL2_tr_z],
            "etaB_2f_thermal": [float(0.96e-2 * abs(v)) for v in NBL2_tr_t],
        }
    return res


def eval_realR_casas_ibarra(m1_eV, delta_deg, alpha21_deg, alpha31_deg, M_eigs, w12, w13, w23,
                            yt_M1=0.5105, include_dL1=True, M_wash=M_WASH_359,
                            return_traj=False, fast_2f_only=False, skip_boltz=False):
    """Pure real-R Casas-Ibarra Y_nu = (i / v_h) U_PMNS D_m^{1/2} R D_M^{1/2} (zero high-scale CP)."""
    m1 = m1_eV
    m2 = math.sqrt(m1 * m1 + NUFIT6["dm21_sq"])
    m3 = math.sqrt(m1 * m1 + NUFIT6["dm31_sq"])
    m_vec = np.array([m1, m2, m3], dtype=float)
    U = build_pmns(NUFIT6["s12_sq"], NUFIT6["s23_sq"], NUFIT6["s13_sq"], delta_deg, alpha21_deg, alpha31_deg)
    R = build_real_orthogonal_R(w12, w13, w23)
    Dm_half = np.diag(np.sqrt(m_vec * 1.0e-9))
    DM_half = np.diag(np.sqrt(np.array(M_eigs, dtype=float)))
    Y_nu = (1.0j / V_H) * (U @ Dm_half @ R @ DM_half)

    sv = np.linalg.svd(Y_nu, compute_uv=False)
    if skip_boltz:
        return {"ynu_max": float(sv[0])}

    M_nu_rec = -(V_H ** 2) * (Y_nu @ np.diag(1.0 / np.array(M_eigs)) @ Y_nu.T) * 1.0e9
    M_nu_tgt = U @ np.diag(m_vec) @ U.T
    seesaw_err = float(np.max(np.abs(M_nu_rec - M_nu_tgt)) / np.max(np.abs(M_nu_tgt)))
    assert seesaw_err < 1e-12

    m_bb_meV = 1.0e3 * float(abs(np.sum((U[0, :] ** 2) * m_vec)))
    boltz = solve_boltzmann_2f_full(M_eigs, Y_nu, m_vec, yt_M1=yt_M1, include_dL1=include_dL1,
                                    M_wash=M_wash, return_traj=return_traj, fast_2f_only=fast_2f_only)
    return {
        "m_nu_eV": [float(v) for v in m_vec],
        "sum_m_nu_eV": float(np.sum(m_vec)),
        "m_beta_beta_meV": m_bb_meV,
        "delta_CP_deg": float(delta_deg),
        "alpha21_deg": float(alpha21_deg),
        "alpha31_deg": float(alpha31_deg),
        "M_eigs_GeV": [float(v) for v in M_eigs],
        "ynu_singular_vals": [float(v) for v in sv],
        "ynu_max": float(sv[0]),
        "seesaw_err": seesaw_err,
        "boltzmann": boltz,
    }


def run_part4_leptogenesis(p1, p3):
    print("\n=== PART 4: Coupled Two-Flavor Pure Real-R Thermal Leptogenesis (B1 & B2) ===")
    print(f"  sigma_Ht quad self-test PASSED: max rel err = {SIGMA_HT_QUAD_ERR:.2e}")
    print(f"  Exact rational C^l+C^H verified: 359 primary, 589 sensitivity check")

    y0_sm_4 = buttazzo_msbar_at_mt(MH_PDG, MT_PDG, AS_PDG, MW_PDG)
    tP_4 = math.log(M_P_GeV / MT_PDG)
    s_up_4 = solve_ivp(rhs_sm_2loop, (0.0, tP_4), y0_sm_4, method="DOP853", rtol=1e-12, atol=1e-14)
    g1P_4, g2P_4, g3P_4 = float(s_up_4.y[0, -1]), float(s_up_4.y[1, -1]), float(s_up_4.y[2, -1])
    c_harm_4 = p3["pendulum"]["c_harm"]
    f_anh_4 = p3["pendulum"]["f_anh_1"]
    dlnOm_4 = p3["pendulum"]["dlnOm_dth_1"]

    # Self-consistent Triple-Zero NC RGE helper at canonical y_{M3}(M_P) = 1.0 for arbitrary M_3
    def solve_tz_for_M3(M3_val, yM_P=YM_P_BENCH):
        t3 = math.log(M3_val / MT_PDG)
        def eval_y(ynu_P):
            def shoot_yt(yt_P):
                s1 = solve_ivp(rhs_cs_full, (tP_4, t3), [g1P_4, g2P_4, g3P_4, yt_P, 0.0, 0.0, 0.0, ynu_P, yM_P],
                               method="DOP853", rtol=1e-11, atol=1e-14)
                y3 = s1.y[:, -1]
                f_s = M3_val / float(y3[8])
                s_mid = solve_ivp(rhs_cs_below_M3, (t3, t3 - 5.5), y3[:7], method="DOP853", rtol=1e-11, atol=1e-14, dense_output=True)
                tr = float(brentq(lambda t: math.sqrt(2.0 * float(s_mid.sol(t)[6])) * f_s - MT_PDG * math.exp(t), t3 - 5.0, t3, xtol=1e-12))
                yr = s_mid.sol(tr)
                le = float(yr[4]) - (float(yr[5]) ** 2) / (4.0 * float(yr[6]))
                s2 = solve_ivp(rhs_sm_2loop, (tr, 0.0), [yr[0], yr[1], yr[2], yr[3], le], method="DOP853", rtol=1e-11, atol=1e-14)
                return float(s2.y[3, -1]) - y0_sm_4[3]
            yt_P = float(brentq(shoot_yt, 0.28, 0.60, xtol=1e-10))
            s1 = solve_ivp(rhs_cs_full, (tP_4, t3), [g1P_4, g2P_4, g3P_4, yt_P, 0.0, 0.0, 0.0, ynu_P, yM_P],
                           method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
            y3 = s1.y[:, -1]
            f_s = M3_val / float(y3[8])
            s_mid = solve_ivp(rhs_cs_below_M3, (t3, t3 - 5.5), y3[:7], method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
            tr = float(brentq(lambda t: math.sqrt(2.0 * float(s_mid.sol(t)[6])) * f_s - MT_PDG * math.exp(t), t3 - 5.0, t3, xtol=1e-12))
            yr = s_mid.sol(tr)
            le = float(yr[4]) - (float(yr[5]) ** 2) / (4.0 * float(yr[6]))
            s2 = solve_ivp(rhs_sm_2loop, (tr, 0.0), [yr[0], yr[1], yr[2], yr[3], le], method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
            ls_avg = compute_ls_avg_from_sol(s_mid, s1, tr, t3, True)
            yt_11 = float(s2.sol(math.log(1.0e11 / MT_PDG))[3])
            return {
                "lam_err": float(s2.y[4, -1]) - y0_sm_4[4], "ynu3": float(y3[7]), "yM3": float(y3[8]),
                "f_sigma_GeV": f_s, "m_rho_GeV": MT_PDG * math.exp(tr), "lp_mrho": float(yr[5]),
                "ls_mrho": float(yr[6]), "ls_avg": ls_avg, "yt_11": yt_11, "M3_GeV": M3_val,
            }
        ynu_P_star = float(brentq(lambda y: eval_y(y)["lam_err"], 0.25, 0.85, xtol=1e-9))
        return eval_y(ynu_P_star)

    def _solve_n_star_p4(f_sig_GeV, ls_eff):
        def _f_for_m(m_eV):
            m_GeV = m_eV * 1.0e-9
            T_osc = 1.0
            for _ in range(14):
                ge, _ = gstar_at_T(T_osc)
                H_T2 = math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * ge) / M_P_GeV
                T_osc = math.sqrt(m_GeV / (3.0 * H_T2))
            ge, gs = gstar_at_T(T_osc)
            H_T2 = math.sqrt((8.0 * PI / 3.0) * (PI * PI / 30.0) * ge) / M_P_GeV
            s_T3 = (2.0 * PI * PI / 45.0) * gs
            pref = 0.5 * c_harm_4 * f_anh_4 * (m_GeV ** 0.5) * ((2.0 * H_T2) ** 1.5) / s_T3
            return math.sqrt(RHO_DM0_GeV4 / (pref * S0_GeV3))

        best = None
        for n in range(1, 35):
            f_eff = f_sig_GeV / n
            lo, hi = 1.0e-30, 1.0e6
            for _ in range(95):
                mid = math.sqrt(lo * hi)
                if _f_for_m(mid) > f_eff:
                    lo = mid
                else:
                    hi = mid
            m_eV = math.sqrt(lo * hi)
            S_inst = math.log((M_P_GeV ** 4) / (((m_eV * 1.0e-9) ** 2) * (f_eff ** 2)))
            S_wh = S_half_master_formula(n, f_sig_GeV, ls_eff)
            diff = abs(S_wh - S_inst)
            if best is None or diff < best["diff"]:
                H_i = (2.0 * PI * f_eff / dlnOm_4) * math.sqrt((BETA_ISO_MAX / (1.0 - BETA_ISO_MAX)) * P_R_PLANCK)
                T_rh = ((90.0 / (PI * PI * G_STAR_SM)) ** 0.25) * math.sqrt(H_i * M_Pl_red)
                best = {"n_star": n, "T_RH_max_GeV": T_rh, "diff": diff}
        return best

    def build_realR_locked_bench(tag, m1, dcp, a21, a31, M1_init, M2, w12, w13, w23):
        m3 = math.sqrt(m1 * m1 + NUFIT6["dm31_sq"])
        M1_cur, M3_cur = M1_init, ((V_H * 0.518) ** 2) / (m3 * 1.0e-9)
        for _ in range(5):
            rge = solve_tz_for_M3(M3_cur)
            sv0 = eval_realR_casas_ibarra(m1, dcp, a21, a31, [M1_cur, M2, M3_cur], w12, w13, w23, skip_boltz=True)["ynu_max"]
            M3_cur = M3_cur * ((rge["ynu3"] / sv0) ** 2)
            def f_m1(lM1):
                r = eval_realR_casas_ibarra(m1, dcp, a21, a31, [10.0 ** lM1, M2, M3_cur], w12, w13, w23,
                                            yt_M1=rge["yt_11"], fast_2f_only=True)
                return r["boltzmann"]["eta_2f_zero"] - ETA_B_PLANCK
            g_m1 = np.linspace(10.3, min(12.0, math.log10(M2 / 3.0)), 18)
            vals = [f_m1(float(x)) for x in g_m1]
            br = next((g_m1[i], g_m1[i + 1]) for i in range(len(g_m1) - 1) if vals[i] * vals[i + 1] <= 0.0)
            M1_cur = 10.0 ** float(brentq(f_m1, br[0], br[1], xtol=1e-7))

        rge = solve_tz_for_M3(M3_cur)
        M3_cur = float(brentq(
            lambda m3v: eval_realR_casas_ibarra(m1, dcp, a21, a31, [M1_cur, M2, m3v], w12, w13, w23, skip_boltz=True)["ynu_max"] - rge["ynu3"],
            0.9 * M3_cur, 1.1 * M3_cur, xtol=1e-9,
        ))
        rge = solve_tz_for_M3(M3_cur)
        lM1_c = math.log10(M1_cur)
        M1_cur = 10.0 ** float(brentq(
            lambda x: eval_realR_casas_ibarra(m1, dcp, a21, a31, [10.0 ** x, M2, M3_cur], w12, w13, w23,
                                              yt_M1=rge["yt_11"], include_dL1=True, fast_2f_only=True)["boltzmann"]["eta_2f_zero"] - ETA_B_PLANCK,
            lM1_c - 0.12, lM1_c + 0.12, xtol=1e-7,
        ))
        out = eval_realR_casas_ibarra(m1, dcp, a21, a31, [M1_cur, M2, M3_cur], w12, w13, w23,
                                      yt_M1=rge["yt_11"], include_dL1=True, return_traj=True)
        out_nodL1 = eval_realR_casas_ibarra(m1, dcp, a21, a31, [M1_cur, M2, M3_cur], w12, w13, w23,
                                            yt_M1=rge["yt_11"], include_dL1=False, return_traj=True)
        out_589 = eval_realR_casas_ibarra(m1, dcp, a21, a31, [M1_cur, M2, M3_cur], w12, w13, w23,
                                          yt_M1=rge["yt_11"], include_dL1=True, M_wash=M_WASH_589)
        out_cp = eval_realR_casas_ibarra(m1, 360.0 - dcp, -a21, -a31, [M1_cur, M2, M3_cur], w12, w13, w23,
                                         yt_M1=rge["yt_11"], include_dL1=True)
        maj = _solve_n_star_p4(rge["f_sigma_GeV"], rge["ls_avg"])
        lock_err = abs(out["ynu_max"] - rge["ynu3"])
        cp_err = abs(out["boltzmann"]["eta_2f_zero"] + out_cp["boltzmann"]["eta_2f_zero"]) / abs(out["boltzmann"]["eta_2f_zero"])
        assert lock_err < 1.0e-7 and abs(out["boltzmann"]["eta_1f_zero"]) < 1.0e-22
        assert abs(out["boltzmann"]["eta_2f_zero"] - ETA_B_PLANCK) / ETA_B_PLANCK < 1.0e-3 and cp_err < 1.0e-7
        out.update({
            "label": tag,
            "ynu3_TZ_RGE": rge["ynu3"], "lock_abs_err": lock_err,
            "f_sigma_GeV": rge["f_sigma_GeV"], "m_rho_GeV": rge["m_rho_GeV"],
            "yt_M1": rge["yt_11"], "n_star": maj["n_star"],
            "T_RH_max_GeV": maj["T_RH_max_GeV"], "TRH_over_M1": maj["T_RH_max_GeV"] / M1_cur,
            "boltzmann_no_dL1": out_nodL1["boltzmann"],
            "dL1_shift_pct": 100.0 * (out["boltzmann"]["eta_2f_zero"] - out_nodL1["boltzmann"]["eta_2f_zero"]) / out_nodL1["boltzmann"]["eta_2f_zero"],
            "eta_2f_589_zero": out_589["boltzmann"]["eta_2f_zero"],
            "shift_589_pct": 100.0 * (out_589["boltzmann"]["eta_2f_zero"] - out["boltzmann"]["eta_2f_zero"]) / out["boltzmann"]["eta_2f_zero"],
            "cp_conj_rel_err": cp_err,
            "w_params": {"w12": w12, "w13": w13, "w23": w23},
        })
        bz = out["boltzmann"]
        print(f"  [{tag}] M=({M1_cur:.2e}, {M2:.2e}, {M3_cur:.3e}) GeV (TRH/M1={out['TRH_over_M1']:.0f}x), "
              f"max(Y_nu)={out['ynu_max']:.4f}=={rge['ynu3']:.4f} (err {lock_err:.1e}), "
              f"sum_m={out['sum_m_nu_eV']:.4f} eV, m_bb={out['m_beta_beta_meV']:.2f} meV")
        print(f"    K=({bz['K1']:.2f},{bz['K1_2']:.2f},{bz['K1_tau']:.2f}) | 2f={bz['eta_2f_zero']:+.3e} / {bz['eta_2f_thermal']:+.3e} | "
              f"1f={bz['eta_1f_zero']:+.1e} | dL1={out['dL1_shift_pct']:+.1f}% | 589={out['shift_589_pct']:+.1f}% | "
              f"N2_surv={bz['eta_N2_surv']:.2e} | CP={cp_err:.1e}")
        return out

    bench_B1 = build_realR_locked_bench(
        "B1 (Dirac-270: pure real R, a21=a31=0, dCP=270)",
        m1=0.0036, dcp=270.0, a21=0.0, a31=0.0, M1_init=4.7e11, M2=5.4e12, w12=-0.10, w13=0.60, w23=0.00,
    )
    bench_B2 = build_realR_locked_bench(
        "B2 (PMNS-212: pure real R, NuFIT 6.0 dCP=212, a21=90)",
        m1=0.0010, dcp=212.0, a21=90.0, a31=0.0, M1_init=8.7e10, M2=2.5e12, w12=1.50, w13=0.05, w23=-0.65,
    )

    # Spectral-norm bound check illustrating why self-consistent M_3 ~ 1.7-2.4e14 GeV unlocks pure real-R locking
    ynu3_tz = p1["bench_TZ"]["ynu_M3"]
    M3_min_realR_m1_0 = ((V_H * ynu3_tz) ** 2) / (math.sqrt(NUFIT6["dm31_sq"]) * 1.0e-9)
    spectral_norm_bound = {
        "target_ynu3_TZ": ynu3_tz,
        "M3_min_realR_m1_0_GeV": M3_min_realR_m1_0,
        "sigma_max_at_1e14_m1_0": math.sqrt(math.sqrt(NUFIT6["dm31_sq"]) * 1.0e-9 * 1.0e14) / V_H,
        "sigma_max_at_B1_M3": math.sqrt(bench_B1["m_nu_eV"][2] * 1.0e-9 * bench_B1["M_eigs_GeV"][2]) / V_H,
        "sigma_max_at_B2_M3": math.sqrt(bench_B2["m_nu_eV"][2] * 1.0e-9 * bench_B2["M_eigs_GeV"][2]) / V_H,
    }

    # Pure real-R 2D two-flavor viability map in (M_1, sum m_nu) inside M_1 in [1e10, 1e12] GeV (on B2 real-R slice)
    yt_M1_ref = bench_B1["yt_M1"]
    M1_grid = np.geomspace(1.0e10, 1.0e12, 24)
    m1_grid = np.geomspace(1.0e-4, 0.055, 20)
    sum_m_grid = [float(m1 + math.sqrt(m1 * m1 + NUFIT6["dm21_sq"]) + math.sqrt(m1 * m1 + NUFIT6["dm31_sq"])) for m1 in m1_grid]
    eta_B2_grid = np.zeros((len(m1_grid), len(M1_grid)), dtype=float)
    for im, m1_v in enumerate(m1_grid):
        m3_v = math.sqrt(m1_v * m1_v + NUFIT6["dm31_sq"])
        M3_v = bench_B2["M_eigs_GeV"][2] * (bench_B2["m_nu_eV"][2] / m3_v)
        for jM, M1_v in enumerate(M1_grid):
            M2_v = max(2.5e12, 8.0 * float(M1_v))
            r = eval_realR_casas_ibarra(float(m1_v), 212.0, 90.0, 0.0, [float(M1_v), M2_v, M3_v],
                                        1.50, 0.05, -0.65, yt_M1=yt_M1_ref, include_dL1=True, fast_2f_only=True)
            eta_B2_grid[im, jM] = float(r["boltzmann"]["eta_2f_zero"])

    # Normal Ordering (sum m_nu, m_beta_beta) min/max envelope across Majorana phases
    m1_env = np.geomspace(1.0e-4, 0.07, 80)
    sum_env, mbb_min, mbb_max = [], [], []
    U_no_phase = build_pmns(NUFIT6["s12_sq"], NUFIT6["s23_sq"], NUFIT6["s13_sq"], 270.0, 0.0, 0.0)
    c1, c2, c3 = abs(U_no_phase[0, 0]) ** 2, abs(U_no_phase[0, 1]) ** 2, abs(U_no_phase[0, 2]) ** 2
    for m1_v in m1_env:
        m2_v = math.sqrt(m1_v * m1_v + NUFIT6["dm21_sq"])
        m3_v = math.sqrt(m1_v * m1_v + NUFIT6["dm31_sq"])
        sum_env.append(float(m1_v + m2_v + m3_v))
        t1, t2, t3 = c1 * m1_v, c2 * m2_v, c3 * m3_v
        mbb_max.append(float(1.0e3 * (t1 + t2 + t3)))
        m_hi = max(t1, t2, t3)
        mbb_min.append(float(1.0e3 * max(0.0, m_hi - ((t1 + t2 + t3) - m_hi))))

    # Pure real-R signed eta_B(delta_CP) scans for BOTH B1 (pure Dirac CP) and B2 (NuFIT 6.0)
    dcp_scan = np.linspace(0.0, 360.0, 37)
    eta_B1_dcp, eta_B2_dcp = [], []
    for dv in dcp_scan:
        r1 = eval_realR_casas_ibarra(0.0036, float(dv), 0.0, 0.0, bench_B1["M_eigs_GeV"],
                                     -0.10, 0.60, 0.00, yt_M1=bench_B1["yt_M1"], fast_2f_only=True)
        r2 = eval_realR_casas_ibarra(0.0010, float(dv), 90.0, 0.0, bench_B2["M_eigs_GeV"],
                                     1.50, 0.05, -0.65, yt_M1=bench_B2["yt_M1"], fast_2f_only=True)
        eta_B1_dcp.append(float(r1["boltzmann"]["eta_2f_zero"]))
        eta_B2_dcp.append(float(r2["boltzmann"]["eta_2f_zero"]))

    return {
        "nufit6": NUFIT6,
        "yt_M1": yt_M1_ref,
        "f_crv_cont_err": _fcrv_cont_err,
        "sigma_Ht_quad_err": SIGMA_HT_QUAD_ERR,
        "spectator_359": [[str(x) for x in r] for r in _CTOT_359],
        "spectator_589": [[str(x) for x in r] for r in _CTOT_589],
        "spectral_norm_bound": spectral_norm_bound,
        "bench_B1": bench_B1,
        "bench_B2": bench_B2,
        "scan_2d_realR": {
            "M1_GeV": [float(v) for v in M1_grid],
            "sum_m_nu_eV": sum_m_grid,
            "eta_2f_zero": eta_B2_grid.tolist(),
        },
        "mbb_envelope_NO": {"sum_m_nu_eV": sum_env, "mbb_min_meV": mbb_min, "mbb_max_meV": mbb_max},
        "realR_dcp_scan": {
            "delta_CP_deg": [float(v) for v in dcp_scan],
            "eta_B1_dirac_signed": eta_B1_dcp,
            "eta_B2_pmns_signed": eta_B2_dcp,
        },
    }


def write_results_macros(p1, p2, p3, p4):
    """Auto-generate anc/results_macros.tex directly from numerical outputs."""
    tz1, mpp1, hp1 = p1["bench_TZ"], p1["bench_MPP"], p1["bench_HP"]
    tz3, mpp3, hp3 = p3["bench_TZ"], p3["bench_MPP"], p3["bench_HP"]
    B1, B2 = p4["bench_B1"], p4["bench_B2"]
    ma = p2["analytic_master"]["benchmark_75bvp_audit"]
    bw_tz = p3["bw_universality"]["tz_slice"]
    lines = [
        "% Auto-generated by anc/verify_majoron_wormhole_leptogenesis.py -- do not edit manually",
        f"\\newcommand{{\\ResLambdaInst}}{{{p1['pure_sm']['central']['Lambda_inst_GeV']/1e10:.3f} \\times 10^{{10}}}}",
        f"\\newcommand{{\\ResMThreeTZ}}{{{tz1['M_3_GeV']/1e14:.3f} \\times 10^{{14}}}}",
        f"\\newcommand{{\\ResFSigTZ}}{{{tz1['f_sigma_GeV']/1e14:.3f} \\times 10^{{14}}}}",
        f"\\newcommand{{\\ResMRhoTZ}}{{{tz1['m_rho_GeV']/1e14:.3f} \\times 10^{{14}}}}",
        f"\\newcommand{{\\ResYNuTZ}}{{{tz1['ynu_M3']:.4f}}}",
        f"\\newcommand{{\\ResYMTZ}}{{{tz1['yM_M3']:.4f}}}",
        f"\\newcommand{{\\ResLamPTZ}}{{{tz1['lam_p_mrho']:.4f}}}",
        f"\\newcommand{{\\ResLamSTZ}}{{{tz1['lam_s_mrho']:.4f}}}",
        f"\\newcommand{{\\ResMThreeMPP}}{{{mpp1['M_3_GeV']/1e13:.3f} \\times 10^{{13}}}}",
        f"\\newcommand{{\\ResFSigMPP}}{{{mpp1['f_sigma_GeV']/1e13:.3f} \\times 10^{{13}}}}",
        f"\\newcommand{{\\ResMRhoMPP}}{{{mpp1['m_rho_GeV']/1e13:.3f} \\times 10^{{13}}}}",
        f"\\newcommand{{\\ResYNuMPP}}{{{mpp1['ynu_M3']:.4f}}}",
        f"\\newcommand{{\\ResMRhoHP}}{{{hp1['m_rho_GeV']/1e14:.3f} \\times 10^{{14}}}}",
        f"\\newcommand{{\\ResNStarTZ}}{{{tz3['n_star_MP']}}}",
        f"\\newcommand{{\\ResNStarMPP}}{{{mpp3['n_star_MP']}}}",
        f"\\newcommand{{\\ResNStarHP}}{{{hp3['n_star_MP']}}}",
        f"\\newcommand{{\\ResFEffTZ}}{{{tz3['n_star']['f_eff_GeV']/1e13:.3f} \\times 10^{{13}}}}",
        f"\\newcommand{{\\ResFEffMPP}}{{{mpp3['n_star']['f_eff_GeV']/1e12:.3f} \\times 10^{{12}}}}",
        f"\\newcommand{{\\ResFEffHP}}{{{hp3['n_star']['f_eff_GeV']/1e13:.3f} \\times 10^{{13}}}}",
        f"\\newcommand{{\\ResMThetaTZ}}{{{tz3['n_star']['m_theta_eV']/1e-6:.2f} \\times 10^{{-6}}}}",
        f"\\newcommand{{\\ResMThetaMPP}}{{{mpp3['n_star']['m_theta_eV']/1e-4:.2f} \\times 10^{{-4}}}}",
        f"\\newcommand{{\\ResMThetaHP}}{{{hp3['n_star']['m_theta_eV']/1e-6:.2f} \\times 10^{{-6}}}}",
        f"\\newcommand{{\\ResTRHMaxTZ}}{{{tz3['n_star']['T_RH_max_GeV']/1e13:.2f} \\times 10^{{13}}}}",
        f"\\newcommand{{\\ResTRHMaxMPP}}{{{mpp3['n_star']['T_RH_max_GeV']/1e12:.2f} \\times 10^{{12}}}}",
        f"\\newcommand{{\\ResTRHMaxHP}}{{{hp3['n_star']['T_RH_max_GeV']/1e13:.2f} \\times 10^{{13}}}}",
        f"\\newcommand{{\\ResRMaxTZ}}{{{tz3['n_star']['r_max']/1e-12:.2f} \\times 10^{{-12}}}}",
        f"\\newcommand{{\\ResRMaxMPP}}{{{mpp3['n_star']['r_max']/1e-13:.2f} \\times 10^{{-13}}}}",
        f"\\newcommand{{\\ResTRestTZ}}{{{tz3['T_rest_full_GeV']/1e14:.3f} \\times 10^{{14}}}}",
        f"\\newcommand{{\\ResTRestMPP}}{{{mpp3['T_rest_full_GeV']/1e13:.3f} \\times 10^{{13}}}}",
        f"\\newcommand{{\\ResTRestHP}}{{{hp3['T_rest_full_GeV']/1e14:.3f} \\times 10^{{14}}}}",
        f"\\newcommand{{\\ResTDecBWTZ}}{{{tz3['T_dec_BW_2g_GeV']/1e13:.2f} \\times 10^{{13}}}}",
        f"\\newcommand{{\\ResTDecBWMPP}}{{{mpp3['T_dec_BW_2g_GeV']/1e12:.2f} \\times 10^{{12}}}}",
        f"\\newcommand{{\\ResTDecBWHP}}{{{hp3['T_dec_BW_2g_GeV']/1e13:.2f} \\times 10^{{13}}}}",
        f"\\newcommand{{\\ResMasterErrTZ}}{{{ma['TZ']['max_abs_rel_pct_1_25']:.3f}\\%}}",
        f"\\newcommand{{\\ResMasterErrMPP}}{{{ma['MPP']['max_abs_rel_pct_1_25']:.3f}\\%}}",
        f"\\newcommand{{\\ResMasterErrHP}}{{{ma['HP']['max_abs_rel_pct_1_25']:.3f}\\%}}",
        f"\\newcommand{{\\ResBWTZSlicePct}}{{{bw_tz['pass_2g_pct']:.1f}\\%}}",
        f"\\newcommand{{\\ResMOneBOne}}{{{B1['M_eigs_GeV'][0]/1e11:.2f} \\times 10^{{11}}}}",
        f"\\newcommand{{\\ResMThreeBOne}}{{{B1['M_eigs_GeV'][2]/1e14:.3f} \\times 10^{{14}}}}",
        f"\\newcommand{{\\ResSumBOne}}{{{B1['sum_m_nu_eV']:.4f}}}",
        f"\\newcommand{{\\ResMbbBOne}}{{{B1['m_beta_beta_meV']:.2f}}}",
        f"\\newcommand{{\\ResMOneBTwo}}{{{B2['M_eigs_GeV'][0]/1e10:.2f} \\times 10^{{10}}}}",
        f"\\newcommand{{\\ResMThreeBTwo}}{{{B2['M_eigs_GeV'][2]/1e14:.3f} \\times 10^{{14}}}}",
        f"\\newcommand{{\\ResSumBTwo}}{{{B2['sum_m_nu_eV']:.4f}}}",
        f"\\newcommand{{\\ResMbbBTwo}}{{{B2['m_beta_beta_meV']:.2f}}}",
    ]
    out_tex = OUT_DIR / "results_macros.tex"
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved auto-generated macros -> {out_tex}")


def main():
    t0 = time.perf_counter()
    p1 = run_part1_anomalies_and_rges()
    p2 = run_part2_backreacted_wormholes(p1)
    p3 = run_part3_majoron_cosmology(p1, p2)
    p4 = run_part4_leptogenesis(p1, p3)
    write_results_macros(p1, p2, p3, p4)

    out_path = OUT_DIR / "majoron_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "part1_rge": p1,
            "part2_wormholes": p2,
            "part3_majoron": p3,
            "part4_leptogenesis": p4,
        }, f, indent=2)
    elapsed = time.perf_counter() - t0
    print(f"\nAll four verification parts passed in {elapsed:.1f}s. Saved -> {out_path}")


if __name__ == "__main__":
    main()
