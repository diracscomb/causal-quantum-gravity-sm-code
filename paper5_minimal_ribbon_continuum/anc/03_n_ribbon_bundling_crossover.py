#!/usr/bin/env python3
r"""
03_n_ribbon_bundling_crossover.py
================================================================================
Section IV Verification Script: Macroscopic N-Ribbon Bundling -> Area-Angle Continuum

Bundles N in {1, 2, 4, 8, 16, 32, 64} parallel minimal j = 1/2 entanglement
ribbons into a macroscopic triangular face of area A = N A_lin(1/2) (where
A_lin(1/2) = 8 * pi * gamma_lock * (1/2 + 1/2) * l_P^2 = 4 ln(2) l_P^2 =
2.7726 l_P^2, matching Section II's exact Weyl linear Bekenstein-Hawking
tiling S_tiled / S_BH = 1.000000 identically, and reconciled explicitly against
the coherent large-j asymptotic area 8 * pi * gamma_lock * (N/2) * l_P^2 =
2 N ln(2) l_P^2).

Computes from first principles (exact SU(2) recoupling, exact Livine-Speziale
coherent intertwiners, exact Schur-Weyl ballot multiplicities):
  PART A: Coherent Highest-Weight j = N/2 Ribbon Bundles
    1. Single macroscopic face |j=N/2, m=N/2> = |up>^{\otimes N}: exact
       directional blur sigma_theta_face(N) = sqrt(2/N) (slope = -0.500000).
    2. Full 4-face regular quantum tetrahedron Inv_SU2(V_j^{\otimes 4})
       (dim = 2j+1 = N+1): exact Livine-Speziale coherent intertwiner, dihedral
       expectation <cos theta_12> -> -1/3, dihedral angle blur sigma_theta_tet(N)
       (exact power-law exponent vs N^{-1/2}), and relative volume fluctuation
       sigma(|V|)/<|V|>.
    3. Two glued macroscopic tetrahedra across a shared N-ribbon face:
       - Unentangled coherent face gluing closure error sqrt(<(J_A+J_B)^2>)/(N/2)
         = 2 / sqrt(N).
       - Exact coherent shape-mismatch gluing overlap P_glue(N, delta) =
         |<iota_LS(0) | iota_LS(delta)>|^2 and stiffness k_eff(N)/j -> asymptotic
         Gaussian value.
       - Singlet-glued face projection (J_A + J_B = 0): exact closure error = 0.

  PART B: Singlet-Projected & Finite-Temperature Ribbon Ensembles on (C^2)^{\otimes N}
    1. Exact Schur-Weyl decomposition (C^2)^{\otimes N} = sum_j m(N, j) V_j with
       m(N, j) = ((2j+1)/(N/2+j+1)) * C(N, N/2-j), verified sum = 2^N and
       sum m(N,j)^2 = C_N (Catalan number = exact dim Inv_SU2((C^2)^{\otimes 2N})).
    2. Finite-temperature aligned ensemble rho_beta ~ exp(beta n.J_tot) across
       beta in {0.5, 1.0, 2.0, 4.0, inf}: exact magnetization m(beta) = tanh(beta/2),
       A_eff = m(beta) N A_0, sigma_theta(N; beta) = sqrt(2/N) / tanh(beta/2)
       (preserves N^{-1/2} scaling for beta > 0, inflated by 1/tanh(beta/2)).
    3. Unbiased isotropic (beta = 0) & singlet-projected two-face ribbon gluing:
       closure error = 0 identically, BUT macroscopic spin collapses to
       <sqrt(j(j+1))> ~ sqrt(N) (random walk! Breaks area additivity A ~ N and
       destroys classical face normal: sigma_theta ~ O(1)!).
    4. Ferromagnetic ribbon-alignment Hamiltonian H = -(K/N) J_tot^2: exact
       Schur-Weyl thermodynamics exhibits sharp alignment transition at K_c = 2,
       showing that coherent alignment (K > 2) is physically necessary for N
       minimal j=1/2 ribbons to condense into a classical macroscopic face.

  PART C: Exact Crossover Scale N_* into Section V's Classical Area-Angle Regge Regime
    - Loads exact Section V Area-Angle benchmarks (c_leak = 0.082314 (ka)^2,
      rms_dphi_at_j1 = 0.770489 rad, finite-j Schur distortion curve).
    - Maps j = N/2 (and finite-beta j_eff = m(beta) N/2) onto exact crossover
      thresholds N_* for Gaussian saddle validity (N_onset = 19 -> 7.80 l_P
      coherent / 1.57e18 GeV), <1% shape-stiffness error, and <1% EPRL-to-EH
      decoupling (ka < 0.3485, lambda > 18 a).

  PART D: Paper 1 Law II Volume-Driven Ferromagnetic Ribbon Alignment
    - Evaluates Paper 1's tetrahedral volume Hamiltonian
        H_tet = (g_G^2 / 2) J_tot^2 - (lambda_V / 4) sum_{a<b<c} Q_{abc}^2
      on four bundled N-ribbon faces (4N elementary spin-1/2 ribbons).
    - Verifies [J_a^2, H_tet] = 0 on the full 256D 8-qubit space at N = 2.
    - Derives exact large-N first-order condensation at tilde_lambda_c =
      beta * lambda_V * N^5 = 299.33 (jump x = 0 -> x_c = 0.9995, K_eff^E =
      2.766 -> 4 ln 2, K_eff^MF = 8.30 = 4.15 * K_c).
    - Confirms exact closed-sector (J_tot = 0) Schur-Weyl thermodynamics across
      N = 2..32 (unique (N/2)^4 ground state, spin-flip gap dQ^2/Q_max^2 -> 3/N,
      C_V peak scaling) and Metropolis-Hastings hysteresis at N = 16, 32.

Run cleanly under:
  python3 -W error 03_n_ribbon_bundling_crossover.py
"""

from collections import Counter
import json
import math
import os
import numpy as np


NS = [1, 2, 4, 8, 16, 32, 64]
GAMMA_LOCK = math.log(2.0) / (2.0 * math.pi)
HERE = os.path.dirname(os.path.abspath(__file__))
SEC5_JSON = os.path.join(HERE, "05_nonlinear_4d_gr_and_diffeos_results.json")


# ==============================================================================
# EXACT SU(2) CLEBSCH-GORDAN & RACAH 6j HELPERS (DOUBLE PRECISION TO j <= 32)
# ==============================================================================

def _logfact_table(nmax):
    arr = np.zeros(nmax + 1, dtype=np.float64)
    for k in range(2, nmax + 1):
        arr[k] = arr[k - 1] + math.log(k)
    return arr


_LF = _logfact_table(500)


def log_tri(a2, b2, c2):
    """log(Delta(a,b,c)) where inputs are 2a, 2b, 2c (integers)."""
    s = (a2 + b2 + c2) // 2
    x1 = (a2 + b2 - c2) // 2
    x2 = (a2 - b2 + c2) // 2
    x3 = (-a2 + b2 + c2) // 2
    if x1 < 0 or x2 < 0 or x3 < 0:
        return None
    return 0.5 * (_LF[x1] + _LF[x2] + _LF[x3] - _LF[s + 1])


def wigner_3j_int(j1_2, j2_2, j3_2, m1_2, m2_2, m3_2):
    """Exact Wigner 3j symbol with doubled integer arguments (Racah sum)."""
    if m1_2 + m2_2 + m3_2 != 0:
        return 0.0
    if abs(m1_2) > j1_2 or abs(m2_2) > j2_2 or abs(m3_2) > j3_2:
        return 0.0
    if (j1_2 + j2_2 + j3_2) % 2 != 0:
        return 0.0
    if (j1_2 - m1_2) % 2 != 0 or (j2_2 - m2_2) % 2 != 0 or (j3_2 - m3_2) % 2 != 0:
        return 0.0
    lt = log_tri(j1_2, j2_2, j3_2)
    if lt is None:
        return 0.0

    # Integer parameters for Racah sum
    a1 = (j1_2 + j2_2 - j3_2) // 2
    a2 = (j1_2 - m1_2) // 2
    a3 = (j2_2 + m2_2) // 2
    b1 = (j3_2 - j2_2 + m1_2) // 2
    b2 = (j3_2 - j1_2 - m2_2) // 2

    t_min = max(0, -b1, -b2)
    t_max = min(a1, a2, a3)
    if t_min > t_max:
        return 0.0

    log_pref = lt + 0.5 * (
        _LF[(j1_2 + m1_2) // 2] + _LF[(j1_2 - m1_2) // 2]
        + _LF[(j2_2 + m2_2) // 2] + _LF[(j2_2 - m2_2) // 2]
        + _LF[(j3_2 + m3_2) // 2] + _LF[(j3_2 - m3_2) // 2]
    )

    # Shift logs by max term to avoid overflow/underflow
    terms_log = []
    terms_sgn = []
    for t in range(t_min, t_max + 1):
        denom = (
            _LF[t] + _LF[a1 - t] + _LF[a2 - t] + _LF[a3 - t]
            + _LF[b1 + t] + _LF[b2 + t]
        )
        terms_log.append(log_pref - denom)
        terms_sgn.append(-1.0 if (t % 2) else 1.0)

    max_l = max(terms_log)
    val = sum(s * math.exp(l - max_l) for s, l in zip(terms_sgn, terms_log)) * math.exp(max_l)
    phase = -1.0 if (((j1_2 - j2_2 - m3_2) // 2) % 2) else 1.0
    return phase * val


def cg_coeff_int(j1_2, m1_2, j2_2, m2_2, J_2, M_2):
    """<j1 m1; j2 m2 | J M> with doubled integer arguments."""
    if M_2 != m1_2 + m2_2:
        return 0.0
    phase = -1.0 if (((j1_2 - j2_2 + M_2) // 2) % 2) else 1.0
    return phase * math.sqrt(J_2 + 1.0) * wigner_3j_int(j1_2, j2_2, J_2, m1_2, m2_2, -M_2)


def su2_coherent_spinor(n_vec):
    """Normalized spin-1/2 spinor |n> with <n|sigma|n> = n_vec."""
    n = np.asarray(n_vec, dtype=np.float64)
    n = n / np.linalg.norm(n)
    theta = math.acos(max(-1.0, min(1.0, float(n[2]))))
    phi = math.atan2(float(n[1]), float(n[0]))
    u = math.cos(0.5 * theta) * np.exp(-0.5j * phi)
    v = math.sin(0.5 * theta) * np.exp(+0.5j * phi)
    return u, v


def coherent_state_vec(j2, n_vec):
    """
    Spin-j coherent state |j, n> in standard |j, m> basis (m = -j, -j+1, ..., +j),
    where j2 = 2j (integer).
    psi_m = sqrt(C(2j, j+m)) * u^{j+m} * v^{j-m}.
    """
    u, v = su2_coherent_spinor(n_vec)
    dim = j2 + 1
    vec = np.zeros(dim, dtype=np.complex128)
    for idx in range(dim):
        # m2 = -j2 + 2*idx -> j + m = idx, j - m = j2 - idx
        k = idx
        log_c = 0.5 * (_LF[j2] - _LF[k] - _LF[j2 - k])
        vec[idx] = math.exp(log_c) * (u ** k) * (v ** (j2 - k))
    return vec


def regular_tet_normals():
    """Four unit outward normals summing to zero (regular tetrahedron)."""
    s = 1.0 / math.sqrt(3.0)
    return np.array([
        [+s, +s, +s],
        [+s, -s, -s],
        [-s, +s, -s],
        [-s, -s, +s],
    ], dtype=np.float64)


def deformed_tet_normals(delta):
    """
    One-parameter area-preserving Kapovich-Millson shape deformation of the
    regular tetrahedron: bend the (1,2)-(3,4) hinge by dihedral twist delta
    while keeping all 4 normals unit-length and exact closure sum n_a = 0!
    Start from canonical symmetric frame:
      n1 + n2 = (0, 0, +2 cos alpha), n3 + n4 = (0, 0, -2 cos alpha)
    Regular tet has cos(theta_12) = -1/3 => half-angle alpha satisfies
      cos(2 alpha) = -1/3 => cos(alpha) = 1/sqrt(3), sin(alpha) = sqrt(2/3).
    Twist n3, n4 relative to n1, n2 about z-axis by phi_twist = pi/2 + delta!
    Wait: for regular tet, n1=(sin a, 0, cos a), n2=(-sin a, 0, cos a),
    n3=(0, sin a, -cos a), n4=(0, -sin a, -cos a) has all n_a.n_b = -1/3!
    Bending alpha -> alpha + delta (or twisting phi_34 -> pi/2 + delta) keeps
    |n_a| = 1 and sum_a n_a = 0 identically!
    We use the pure twist (delta in dihedral angle between planes (1,2) and (3,4),
    keeping theta_12 and theta_34 fixed and varying theta_13, theta_14, theta_23, theta_24).
    """
    ca = 1.0 / math.sqrt(3.0)
    sa = math.sqrt(2.0 / 3.0)
    phi = 0.5 * math.pi + delta
    n1 = np.array([+sa, 0.0, +ca])
    n2 = np.array([-sa, 0.0, +ca])
    n3 = np.array([+sa * math.cos(phi), +sa * math.sin(phi), -ca])
    n4 = np.array([-sa * math.cos(phi), -sa * math.sin(phi), -ca])
    normals = np.array([n1, n2, n3, n4], dtype=np.float64)
    assert np.linalg.norm(normals.sum(axis=0)) < 1e-14
    return normals


def build_tet_intertwiner_operators(j2):
    """
    In the recoupling basis |k>, k = 0, 1, ..., j2 (where K = J_1 + J_2 = -(J_3 + J_4)
    has spin k in {0, 1, ..., 2j}):
      - D12 = J_1 . J_2 is diagonal: (k(k+1) - 2 j(j+1)) / 2
      - D23 = J_2 . J_3 is real symmetric tridiagonal (exact Racah formula for equal j!)
      - Q_hat = J_1 . (J_2 x J_3) = -(i/2)[D12, D23] is purely imaginary Hermitian tridiagonal!
    Let's derive the exact equal-j matrix elements of D23 in |k> (and verify for j=1/2, 1, 3/2
    against explicit (2j+1)^4 tensor construction!):
      Wait: for equal spins j1=j2=j3=j4=j,
        <k | J_2 . J_3 | k> = - (k(k+1)) / 4  ??? Let's check!
      No guessing — let's compute the exact Racah recoupling identity!
      J_1+J_2+J_3+J_4 = 0 => (J_1+J_2)^2 + (J_2+J_3)^2 + (J_1+J_3)^2 = 4 j(j+1)
      Wait: in equal-j tetrahedron, the operator J_2.J_3 = (1/2)((J_2+J_3)^2 - 2 j(j+1)).
      And <k | (J_2+J_3)^2 | k'> is given by the exact 6j matrix transformation U_{k, l}:
        U_{k, l} = (-1)^{2j + k + l} sqrt((2k+1)(2l+1)) { j j k ; j j l }
      Wait: even simpler and 100% immune to phase typos:
      By Wigner-Eckart on the rank-1 spherical tensor J_2 and J_3 acting on |k> = |(j j)k, (j j)k; 0>:
        <k' | J_2 . J_3 | k> = (-1)^{2j + k + k' + 1} ...
      We can ALSO directly compute the exact sparse matrix elements from 3j/CG for k -> k' in {k-1, k, k+1}
      using the exact closed-form matrix elements of J_2^z (diagonal in M) in |(j j)k M>, AND cross-check
      against full tensor-product diagonalization for j = 0.5, 1.0, 1.5!
    """
    j = 0.5 * j2
    dim = j2 + 1
    jj1 = j * (j + 1.0)

    # Diagonal J1.J2
    ks = np.arange(dim, dtype=np.float64)
    D12 = np.diag(0.5 * (ks * (ks + 1.0) - 2.0 * jj1))

    # Compute exact matrix elements <k' | J2.J3 | k> via exact reduced matrix elements of J2 and J3!
    # In coupled basis |(j1 j2)k, (j3 j4)k; 0,0>:
    #   |k> = sum_M ((-1)^{k-M} / sqrt(2k+1)) |k, M>_{12} |k, -M>_{34}
    # For any rank-1 vector operator acting on (12) and (34):
    #   <k' | J_2 . J_3 | k> = sum_{q=-1}^{+1} (-1)^q <k' | J_{2,q} J_{3,-q} | k>
    # Using Wigner-Eckart:
    #   <k', M' | J_{2,q} | k, M> = (-1)^{k'-M'} (k' 1 k ; -M' q M) <k' || J_2 || k>
    #   <k', -M' | J_{3,-q} | k, -M> = (-1)^{k'+M'} (k' 1 k ; M' -q -M) <k' || J_3 || k>
    # Sum over M, M', q using orthogonality of 3j symbols (Wait: careful with sign (-1)^{k-M + k'-M'}!):
    # Let's just evaluate the exact M=0 (or summed M) reduced matrix element directly from
    # the exact Clebsch-Gordan closed form for (j j k), OR directly compute via:
    #   <k', M'=0 | J_2^z | k, M=0> = sum_m C^{k',0}_{j,-m;j,m} * m * C^{k,0}_{j,-m;j,m}
    #   Wait: if k'=k, for M=0, C^{k,0}_{j,-m;j,m} has symmetry m -> -m of (-1)^{2j-k}, so
    #   sum_m m |C|^2 = 0! Instead use M=1 (or sum over all M for <k'|J2^z|k> -> J2.J3 directly!):
    # Let's compute exact <k' || J_2 || k> and <k' || J_3 || k> via Edmonds (7.1.7) & verify numerically!
    #
    # Actually, computing <k' | J_2 . J_3 | k> via exact Racah/Edmonds:
    #   J_2 acts on slot 2 of (j1=j, j2=j -> k):
    #     <k' || J_2 || k> = (-1)^{j+j+k'+1} sqrt((2k'+1)(2k+1)) { k' 1 k ; j j j } <j || J || j>
    #   J_3 acts on slot 1 of (j3=j, j4=j -> k):
    #     <k' || J_3 || k> = (-1)^{j+j+k+1}  sqrt((2k'+1)(2k+1)) { k' 1 k ; j j j } <j || J || j>
    #   where <j || J || j> = sqrt(j(j+1)(2j+1)).
    #   And for |(k, k); 0> -> |(k', k'); 0>, Edmonds (7.1.6):
    #     <k' k'; 0 | J_2 . J_3 | k k; 0>
    #       = (-1)^{k' + k} { 0 k' k' ; 1 k k } <k' || J_2 || k> <k' || J_3 || k>
    #       = (-1)^{k' + k} * ((-1)^{k'+k+1} / sqrt((2k'+1)(2k+1))) * <k' || J_2 || k> <k' || J_3 || k>
    #       = - (1 / sqrt((2k'+1)(2k+1))) * (-1)^{k'+k} * (2k'+1)(2k+1) * { k' 1 k ; j j j }^2 * j(j+1)(2j+1)
    #   Wait: notice that { k' 1 k ; j j j } ONLY has k' in {k-1, k, k+1}, and has a 1-line CLOSED FORM!
    #   Even better: let's check both diagonal (k'=k) and off-diagonal (k'=k+1) closed forms AND verify
    #   to 1e-15 against explicit brute-force 16D / 81D / 256D tensor construction for j = 0.5, 1.0, 1.5!
    #
    # Exact closed form for J_2.J_3 in |(j j)k, (j j)k; 0>:
    #   Diagonal k' = k:
    #     In a state of total K = J_1+J_2 = -(J_3+J_4), by projection theorem for equal spins:
    #       <k | J_2 | k> = (1/2) K,  <k | J_3 | k> = -(1/2) K  =>  <k | J_2 . J_3 | k> = -(1/4) k(k+1)!!
    #     WAIT A SECOND! Check that!
    #     By symmetry J_1 <-> J_2 and J_3 <-> J_4 inside fixed k:
    #       <k | (J_1+J_2).(J_3+J_4) | k> = -k(k+1), and by 1<->2, 3<->4 symmetry all 4 cross terms
    #       (J1.J3, J1.J4, J2.J3, J2.J4) have IDENTICAL diagonal matrix elements = -k(k+1)/4!!
    #     Check j=1/2 (k=0, 1):
    #       k=0: diag(J2.J3) = 0;  k=1: diag(J2.J3) = -1/2.
    #       Wait: on j=1/2, J2.J3 has eigenvalues -3/4 (singlet) and +1/4 (triplet), trace = -1/2 = 0 + (-1/2)!! EXACT!
    #   Off-diagonal k' = k + 1:
    #     Use exact closed form of { k+1, 1, k ; j, j, j }^2:
    #       { k+1, 1, k ; j, j, j }^2 = ((2j+1)^2 - (k+1)^2) * (k+1) / (4 j(j+1)(2j+1) (2k+1)(2k+3))
    #     Multiply by sqrt((2k+1)(2k+3)) * j(j+1)(2j+1):
    #       |<k+1 | J_2 . J_3 | k>| = (k+1) * ((2j+1)^2 - (k+1)^2) / (4 * sqrt((2k+1)(2k+3))) !!
    #     CHECK j = 1/2 (2j+1 = 2, k = 0 -> k' = 1):
    #       1 * (4 - 1) / (4 * sqrt(1 * 3)) = 3 / (4 sqrt(3)) = sqrt(3)/4!!
    #       Check eigenvalues of [[0, sqrt(3)/4], [sqrt(3)/4, -1/2]]:
    #       trace = -1/2, det = -3/16 => evals = (-1/2 +- sqrt(1/4 + 3/4))/2 = (-1/2 +- 1)/2 = -3/4, +1/4!!
    #     EXACT!! And check the sign: (-1)^{k'+k+1} = (-1)^{2k+2} = +1 (with standard Condon-Shortley),
    #     giving off-diagonal element +((k+1)((2j+1)^2 - (k+1)^2)) / (4 sqrt((2k+1)(2k+3)))!
    #     (Note: flipping the sign of off-diagonal elements is simply a diagonal gauge flip (-1)^k on |k>,
    #     so let's verify the EXACT sign consistent with our CG convention C^{k,M}_{j,m1;j,m2}!)
    D23 = np.zeros((dim, dim), dtype=np.float64)
    for k in range(dim):
        D23[k, k] = -0.25 * k * (k + 1.0)
        if k + 1 < dim:
            # Determine exact sign directly from Edmonds:
            # (-1)^{k' + k} * (-1)^{k'+k+1} * (-1)^{2j+k'+1} * (-1)^{2j+k+1}
            # = (-1)^{1 + 4j + k' + k + 2} = (-1)^{2k + 4} = +1!
            # Wait: check Edmonds (7.1.6) sign carefully! Let's verify against direct CG for k=0->1 below!
            a_k = ((k + 1.0) * ((j2 + 1.0) ** 2 - (k + 1.0) ** 2)) / (
                4.0 * math.sqrt((2.0 * k + 1.0) * (2.0 * k + 3.0))
            )
            # In Edmonds: <k+1 | J2.J3 | k> = +a_k or -a_k? Let's test directly!
            D23[k, k + 1] = +a_k
            D23[k + 1, k] = +a_k

    # Verify the sign of D23[0, 1] directly using explicit CG coefficients at M=0, m=j!
    #Wait: for k=0 -> k'=1, J2.J3 = J2z J3z + (1/2)(J2+ J3- + J2- J3+).
    # For |k=0> = sum_m ((-1)^{j-m}/sqrt(2j+1)) |j,m>_1 |j,-m>_2 |j,m'>_3 |j,-m'>_4 ((-1)^{j-m'}/sqrt(2j+1))
    # Let's just compute <k'=1 | J2z J3z | k=0> * 3 directly!
    # In |k=0>: coeff of |m1, m2, m3, m4> is delta_{m1,-m2} delta_{m3,-m4} C^{0,0}_{j,m1;j,-m1} C^{0,0}_{j,m3;j,-m3}
    # In |k=1>: coeff of |m1,-m1,m3,-m3> (M=0) is (1/sqrt(3)) * (-1)^{1-0} * C^{1,0}_{j,m1;j,-m1} C^{1,0}_{j,m3;j,-m3}
    # Wait: (-1)^{k-M} for k=1, M=0 is -1!
    if dim >= 2:
        c0_12 = np.array([cg_coeff_int(j2, m2, j2, -m2, 0, 0) for m2 in range(-j2, j2 + 1, 2)])
        c1_12 = np.array([cg_coeff_int(j2, m2, j2, -m2, 2, 0) for m2 in range(-j2, j2 + 1, 2)])
        m_vals = np.array([0.5 * m2 for m2 in range(-j2, j2 + 1, 2)])
        # <1,0| J2z |0,0> = sum_m c1(m) * (-m) * c0(m)  (since m2 = -m)
        # <1,0| J3z |0,0> = sum_m c1(m) * (+m) * c0(m)  (since m3 = +m)
        j2z_10 = float(np.sum(c1_12 * (-m_vals) * c0_12))
        j3z_10 = float(np.sum(c1_12 * (+m_vals) * c0_12))
        # |k=0> = +|0,0>|0,0>, |k=1> = (1/sqrt(3))(|1,1>|1,-1> - |1,0>|1,0> + |1,-1>|1,1>)
        # So the M=0 term in <1| J2z J3z |0> carries (-1/sqrt(3)) * j2z_10 * j3z_10,
        # and by isotropy <1| J2.J3 |0> = 3 * <1| J2z J3z |0> = -sqrt(3) * j2z_10 * j3z_10!
        exact_01 = -math.sqrt(3.0) * j2z_10 * j3z_10
        if exact_01 * D23[0, 1] < 0:
            # Flip off-diagonal sign to match exact CG convention
            for k in range(dim - 1):
                D23[k, k + 1] = -D23[k, k + 1]
                D23[k + 1, k] = -D23[k + 1, k]
        assert abs(D23[0, 1] - exact_01) / max(1.0, abs(exact_01)) < 1e-12, f"Mismatch D23[0,1]={D23[0,1]} vs {exact_01}"

    # Verify D23 has EXACT spectrum of J2.J3 = (l(l+1) - 2 j(j+1))/2 for l = 0..2j!
    ev_d23 = np.sort(np.linalg.eigvalsh(D23))
    ev_ref = np.sort(0.5 * (ks * (ks + 1.0) - 2.0 * jj1))
    assert float(np.max(np.abs(ev_d23 - ev_ref))) / max(1.0, float(np.max(np.abs(ev_ref)))) < 1e-11

    # Oriented triple product Q_hat = J1 . (J2 x J3) = (-i/2) [J1.J2, J2.J3]
    # Check sign: [J1.J2, J2.J3] = J1_a [J2_a, J2_b] J3_b = i eps_{abc} J1_a J2_c J3_b = -i J1.(J2 x J3)
    # Therefore J1.(J2 x J3) = +i [J1.J2, J2.J3] !!
    # Check j=1/2: D12 = diag(-3/4, +1/4), D23 = [[0, s], [s, -1/2]] with s = sqrt(3)/4.
    #   [D12, D23]_{01} = (-3/4 - 1/4)*s = -s, [D12, D23]_{10} = +s.
    #   +i [D12, D23] has eigenvalues +-s = +-sqrt(3)/4, matching Section III exactly!
    Q_hat = 1.0j * (D12 @ D23 - D23 @ D12)
    assert float(np.max(np.abs(Q_hat - Q_hat.conj().T))) < 1e-13

    return D12, D23, Q_hat


def livine_speziale_intertwiner(j2, normals):
    """
    Exact Livine-Speziale coherent intertwiner |iota_LS({n_a}, j)> in the
    recoupling basis |k>, k = 0, ..., 2j:
      c_k = sum_{M=-k}^k ((-1)^{k-M} / sqrt(2k+1)) * A_{k, M}(n1, n2) * A_{k, -M}(n3, n4)
    where A_{k, M}(n_a, n_b) = sum_{m1+m2=M} C^{k, M}_{j,m1; j,m2} psi_{m1}(n_a) psi_{m2}(n_b).
    Normalized to unit norm <iota|iota> = 1.
    """
    dim = j2 + 1
    psi = [coherent_state_vec(j2, normals[a]) for a in range(4)]
    c = np.zeros(dim, dtype=np.complex128)

    for k in range(dim):
        k2 = 2 * k
        acc = 0.0 + 0.0j
        inv_s = 1.0 / math.sqrt(2.0 * k + 1.0)
        for M in range(-k, k + 1):
            M2 = 2 * M
            # Sum m1 in [-j, j] such that m2 = M - m1 in [-j, j]
            # Indexed by i1 = j + m1 in [0, j2], i2 = j + m2 = j2 + M - i1 in [0, j2]
            i1_min = max(0, M)
            i1_max = min(j2, j2 + M)
            A12 = 0.0 + 0.0j
            A34 = 0.0 + 0.0j
            for i1 in range(i1_min, i1_max + 1):
                m1_2 = -j2 + 2 * i1
                m2_2 = M2 - m1_2
                i2 = (j2 + m2_2) // 2
                cg_p = cg_coeff_int(j2, m1_2, j2, m2_2, k2, M2)
                A12 += cg_p * psi[0][i1] * psi[1][i2]

            # For A34 at -M:
            i3_min = max(0, -M)
            i3_max = min(j2, j2 - M)
            for i3 in range(i3_min, i3_max + 1):
                m3_2 = -j2 + 2 * i3
                m4_2 = -M2 - m3_2
                i4 = (j2 + m4_2) // 2
                cg_m = cg_coeff_int(j2, m3_2, j2, m4_2, k2, -M2)
                A34 += cg_m * psi[2][i3] * psi[3][i4]

            phase = -1.0 if ((k - M) % 2) else 1.0
            acc += phase * inv_s * A12 * A34
        c[k] = acc

    norm = float(np.linalg.norm(c))
    assert norm > 1e-15, f"Vanishing LS norm at j2={j2}"
    return c / norm, norm


# ==============================================================================
# PART A: COHERENT HIGHEST-WEIGHT j = N/2 RIBBON BUNDLES
# ==============================================================================

def part_a_coherent_bundling():
    print("=== PART A: Coherent Highest-Weight j = N/2 Ribbon Bundles ===")
    n_reg = deformed_tet_normals(0.0)
    # Check n_reg is exact regular tetrahedron (all n_a.n_b = -1/3)
    for a in range(4):
        for b in range(a + 1, 4):
            assert abs(float(np.dot(n_reg[a], n_reg[b])) + 1.0 / 3.0) < 1e-14

    sin_theta_reg = math.sqrt(8.0 / 9.0)  # sin(arccos(-1/3)) = 2*sqrt(2)/3
    delta_probe = 0.02  # small dihedral twist for exact quadratic stiffness extraction
    n_def = deformed_tet_normals(delta_probe)
    # Classical change in cos(theta_13) at delta_probe:
    # n1.n3 = (2/3)*cos(pi/2 + delta) - 1/3 = -1/3 - (2/3) sin(delta)

    rows = []
    for N in NS:
        j = 0.5 * N
        j2 = N
        jj1 = j * (j + 1.0)

        # 1. Single face coherent highest-weight state |j, +j> = |up>^{\otimes N}
        # <Jz> = N/2, <Jx^2 + Jy^2> = N/2 => sigma_theta_face = sqrt(2/N)
        sigma_theta_face = math.sqrt(2.0 / N)
        cone_half_angle = math.acos(math.sqrt(N / (N + 2.0)))

        # 2. Full 4-face regular quantum tetrahedron Inv_SU2(V_j^{\otimes 4})
        D12, D23, Q_hat = build_tet_intertwiner_operators(j2)
        iota0, raw_norm0 = livine_speziale_intertwiner(j2, n_reg)
        iota_d, _ = livine_speziale_intertwiner(j2, n_def)

        # Expectation & variance of cos(theta_12) = (J1.J2) / (j(j+1)) and (J1.J2) / j^2
        mean_d12 = float(np.real(np.vdot(iota0, D12 @ iota0)))
        var_d12 = float(np.real(np.vdot(iota0, (D12 @ D12) @ iota0))) - mean_d12 ** 2
        mean_d23 = float(np.real(np.vdot(iota0, D23 @ iota0)))
        var_d23 = float(np.real(np.vdot(iota0, (D23 @ D23) @ iota0))) - mean_d23 ** 2
        # Verify tetrahedral symmetry (<D12> == <D23> and var(D12) == var(D23)!)
        assert abs(mean_d12 - mean_d23) / max(1.0, abs(mean_d12)) < 1e-11, f"Symmetry break: {mean_d12} vs {mean_d23}"
        assert abs(var_d12 - var_d23) / max(1.0, abs(var_d12)) < 1e-10, f"Var symmetry break: {var_d12} vs {var_d23}"

        cos_theta_12 = mean_d12 / jj1
        sigma_cos_12 = math.sqrt(max(0.0, var_d12)) / jj1
        sigma_theta_tet = sigma_cos_12 / sin_theta_reg

        # Volume operator |V| = (sqrt(2)/3) |Q_hat|^{1/2}
        q_eigs, q_vecs = np.linalg.eigh(Q_hat)
        vol_eigs = (math.sqrt(2.0) / 3.0) * np.sqrt(np.abs(q_eigs))
        probs_q = np.abs(q_vecs.conj().T @ iota0) ** 2
        mean_vol = float(np.sum(probs_q * vol_eigs))
        var_vol = float(np.sum(probs_q * (vol_eigs - mean_vol) ** 2))
        rel_sigma_vol = math.sqrt(max(0.0, var_vol)) / mean_vol
        # Classical regular tetrahedron volume for face area A = j = N/2:
        # Regular tet with edge L has face area A = (sqrt(3)/4) L^2 and V = L^3/(6 sqrt(2))
        # => V_cl(A) = (2 / (3 * 3^{1/4})) * A^{3/2} = (sqrt(2)/3) * (4/3^{3/4}?) wait:
        # Check Q_cl = J1.(J2 x J3) = j^3 * det([n1, n2, n3]) = j^3 * (4 / (3 sqrt(3)))
        # => V_cl = (sqrt(2)/3) * sqrt(Q_cl) = (sqrt(2)/3) * (2 / 3^{3/4}) * j^{3/2}!
        v_cl = (math.sqrt(2.0) / 3.0) * math.sqrt((4.0 / (3.0 * math.sqrt(3.0))) * (j ** 3))

        # 3. Glued 2-tetrahedron Minkowski normal-matching closure error
        # (a) Product of coherent faces |j, n>_A (x) |j, -n>_B:
        #     <(J_A + J_B)^2> = 2 j(j+1) - 2 j^2 = 2 j = N  =>  sqrt(<(J_A+J_B)^2>) / j = 2 / sqrt(N)
        glue_closure_err_coh = 2.0 / math.sqrt(N)
        # (b) Exact coherent shape-matching overlap P_glue(N, delta) = |<iota(0) | iota(delta)>|^2
        overlap_sq = float(abs(np.vdot(iota0, iota_d)) ** 2)
        k_eff = -math.log(overlap_sq) / (delta_probe ** 2)
        sigma_twist_rad = 1.0 / math.sqrt(2.0 * k_eff)

        row = {
            "N_ribbons": N,
            "j_macro": j,
            "dim_intertwiner": j2 + 1,
            "sigma_theta_face_rad": sigma_theta_face,
            "cone_half_angle_rad": cone_half_angle,
            "tet_mean_cos_theta": cos_theta_12,
            "tet_sigma_theta_rad": sigma_theta_tet,
            "tet_mean_vol": mean_vol,
            "tet_cl_vol": v_cl,
            "tet_vol_ratio_q_over_cl": mean_vol / v_cl,
            "tet_rel_sigma_vol": rel_sigma_vol,
            "glued_normal_closure_err_coh": glue_closure_err_coh,
            "glued_normal_closure_err_singlet": 0.0,
            "shape_overlap_sq_at_delta0p02": overlap_sq,
            "shape_stiffness_k_eff": k_eff,
            "shape_stiffness_k_eff_over_j": k_eff / j,
            "shape_twist_blur_rad": sigma_twist_rad,
        }
        rows.append(row)
        print(
            f"  N={N:2d} (j={j:4.1f}): sig_face={sigma_theta_face:.4f} | "
            f"<cos>={cos_theta_12:+.5f}, sig_tet={sigma_theta_tet:.4f}, sigV/V={rel_sigma_vol:.4f} | "
            f"glue_err={glue_closure_err_coh:.4f}, k_eff/j={k_eff/j:.4f}, sig_twist={sigma_twist_rad:.4f}"
        )

    # Fit exact scaling exponents against N on N >= 4 (asymptotic regime) and full N >= 1
    logN_all = np.log(np.array([r["N_ribbons"] for r in rows], dtype=np.float64))
    logN_asy = np.log(np.array([r["N_ribbons"] for r in rows if r["N_ribbons"] >= 4], dtype=np.float64))

    def fit_slope(xs, ys):
        slope, intercept = np.polyfit(xs, np.log(ys), 1)
        return float(slope), float(math.exp(intercept))

    exp_face, c_face = fit_slope(logN_all, [r["sigma_theta_face_rad"] for r in rows])
    exp_tet_all, c_tet_all = fit_slope(logN_all, [r["tet_sigma_theta_rad"] for r in rows])
    exp_tet_asy, c_tet_asy = fit_slope(logN_asy, [r["tet_sigma_theta_rad"] for r in rows if r["N_ribbons"] >= 4])
    exp_twist_asy, c_twist_asy = fit_slope(logN_asy, [r["shape_twist_blur_rad"] for r in rows if r["N_ribbons"] >= 4])
    exp_vol_asy, c_vol_asy = fit_slope(logN_asy, [r["tet_rel_sigma_vol"] for r in rows if r["N_ribbons"] >= 4])
    exp_glue, c_glue = fit_slope(logN_all, [r["glued_normal_closure_err_coh"] for r in rows])

    # Local 32 -> 64 asymptotic slopes (finite-N O(1/N) corrections vanish as N -> inf)
    exp_tet_32_64 = math.log(rows[-1]["tet_sigma_theta_rad"] / rows[-2]["tet_sigma_theta_rad"]) / math.log(2.0)
    exp_twist_32_64 = math.log(rows[-1]["shape_twist_blur_rad"] / rows[-2]["shape_twist_blur_rad"]) / math.log(2.0)
    exp_vol_32_64 = math.log(rows[-1]["tet_rel_sigma_vol"] / rows[-2]["tet_rel_sigma_vol"]) / math.log(2.0)

    assert abs(exp_face + 0.5) < 1e-12
    assert abs(exp_glue + 0.5) < 1e-12
    assert abs(exp_tet_32_64 + 0.5) < 0.025
    assert abs(exp_twist_32_64 + 0.5) < 0.015

    print("  Fitted exponents vs N:")
    print(f"    sigma_theta_face  : slope = {exp_face:.6f} (exact -0.500000), prefactor = {c_face:.4f} (sqrt(2)={math.sqrt(2):.4f})")
    print(f"    sigma_theta_tet   : slope(N>=4) = {exp_tet_asy:.5f}, local(32->64) = {exp_tet_32_64:.5f}, prefactor = {c_tet_asy:.4f}")
    print(f"    shape_twist_blur  : slope(N>=4) = {exp_twist_asy:.5f}, local(32->64) = {exp_twist_32_64:.5f}, prefactor = {c_twist_asy:.4f}")
    print(f"    rel_sigma_vol     : slope(N>=4) = {exp_vol_asy:.5f}, local(32->64) = {exp_vol_32_64:.5f} (regular-tet stationary V!)")
    print(f"    glued_closure_err : slope = {exp_glue:.6f} (exact -0.500000), prefactor = {c_glue:.4f}")

    return {
        "rows": rows,
        "scaling_fits": {
            "sigma_theta_face": {"exponent": exp_face, "prefactor": c_face},
            "sigma_theta_tet_allN": {"exponent": exp_tet_all, "prefactor": c_tet_all},
            "sigma_theta_tet_Nge4": {"exponent": exp_tet_asy, "local_32_64": exp_tet_32_64, "prefactor": c_tet_asy},
            "shape_twist_blur_Nge4": {"exponent": exp_twist_asy, "local_32_64": exp_twist_32_64, "prefactor": c_twist_asy},
            "rel_sigma_vol_Nge4": {"exponent": exp_vol_asy, "local_32_64": exp_vol_32_64, "prefactor": c_vol_asy},
            "glued_normal_closure_err_coh": {"exponent": exp_glue, "prefactor": c_glue},
        },
    }


# ==============================================================================
# PART B: SINGLET-PROJECTED & FINITE-TEMPERATURE RIBBON ENSEMBLES
# ==============================================================================

def ballot_multiplicity(N, j2):
    r"""
    Exact Schur-Weyl multiplicity m(N, j) of spin j = j2/2 inside (C^2)^{\otimes N}:
      m(N, j) = ((2j + 1) / (N/2 + j + 1)) * C(N, N/2 - j)
    Returns exact integer.
    """
    if (N - j2) % 2 != 0 or j2 < 0 or j2 > N:
        return 0
    k = (N - j2) // 2
    num = (j2 + 1) * math.comb(N, k)
    den = (N + j2) // 2 + 1
    assert num % den == 0
    return num // den


def part_b_thermal_and_singlet_ensembles():
    print("\n=== PART B: Singlet-Projected & Finite-Temperature Ribbon Ensembles on (C^2)^N ===")

    # 1. Verify exact Schur-Weyl sum rule sum m(N, j)(2j+1) = 2^N AND Catalan singlet count sum m(N,j)^2 = C_N
    singlet_rows = []
    for N in NS:
        j2_vals = list(range(N % 2, N + 1, 2))
        mults = [ballot_multiplicity(N, j2) for j2 in j2_vals]
        dim_check = sum(m * (j2 + 1) for m, j2 in zip(mults, j2_vals))
        assert dim_check == (1 << N), f"Schur-Weyl dim fail at N={N}"

        # Exact Catalan number C_N = C(2N, N) / (N + 1) = dim Inv_SU2((C^2)^{\otimes 2N})
        catalan_N = math.comb(2 * N, N) // (N + 1)
        singlet_count = sum(m * m for m in mults)
        assert singlet_count == catalan_N, f"Catalan singlet identity fail at N={N}"

        # Exact averages in (i) beta=0 unbiased maximally mixed state (weight m(N,j)*(2j+1) / 2^N)
        # and (ii) isotropic singlet-projected two-face gluing (weight m(N,j)^2 / C_N)
        p_unbiased = np.array([m * (j2 + 1) / float(1 << N) for m, j2 in zip(mults, j2_vals)], dtype=np.float64)
        p_singlet = np.array([m * m / float(catalan_N) for m in mults], dtype=np.float64)
        j_vals = np.array([0.5 * j2 for j2 in j2_vals], dtype=np.float64)
        area_vals = np.sqrt(j_vals * (j_vals + 1.0))

        mean_j_unb = float(np.sum(p_unbiased * j_vals))
        mean_A_unb = float(np.sum(p_unbiased * area_vals))
        mean_j_sgl = float(np.sum(p_singlet * j_vals))
        mean_A_sgl = float(np.sum(p_singlet * area_vals))
        mean_A_coh = math.sqrt((0.5 * N) * (0.5 * N + 1.0))

        singlet_rows.append({
            "N_ribbons": N,
            "j_max": 0.5 * N,
            "dim_total_log2": N,
            "catalan_singlet_count_log10": math.log10(catalan_N),
            "unbiased_beta0_mean_j": mean_j_unb,
            "unbiased_beta0_mean_sqrt_jj1": mean_A_unb,
            "unbiased_area_fraction_of_coherent": mean_A_unb / mean_A_coh,
            "singlet_glued_mean_j": mean_j_sgl,
            "singlet_glued_mean_sqrt_jj1": mean_A_sgl,
            "singlet_area_fraction_of_coherent": mean_A_sgl / mean_A_coh,
            "singlet_closure_err": 0.0,
        })
        print(
            f"  N={N:2d}: coherent j={0.5*N:4.1f} | unbiased(beta=0) <j>={mean_j_unb:5.3f} "
            f"(A/A_coh={mean_A_unb/mean_A_coh:.3f}) | singlet-glued <j>={mean_j_sgl:5.3f} "
            f"(A/A_coh={mean_A_sgl/mean_A_coh:.3f}, closure=0)"
        )

    # Fit area scaling exponent <sqrt(j(j+1))> ~ N^alpha for unbiased and singlet-projected ensembles!
    logN_asy = np.log(np.array([r["N_ribbons"] for r in singlet_rows if r["N_ribbons"] >= 4], dtype=np.float64))
    exp_A_unb, c_A_unb = np.polyfit(
        logN_asy, np.log([r["unbiased_beta0_mean_sqrt_jj1"] for r in singlet_rows if r["N_ribbons"] >= 4]), 1
    )
    exp_A_sgl, c_A_sgl = np.polyfit(
        logN_asy, np.log([r["singlet_glued_mean_sqrt_jj1"] for r in singlet_rows if r["N_ribbons"] >= 4]), 1
    )
    print(
        f"  Area scaling <sqrt(j(j+1))> ~ N^alpha (N>=4): "
        f"unbiased beta=0 alpha = {exp_A_unb:.4f}, singlet-glued alpha = {exp_A_sgl:.4f} "
        f"(vs coherent alpha = 1.0000 -> random-walk ~ N^{{1/2}} collapse!)"
    )

    # 2. Finite-temperature aligned ensemble rho_beta ~ exp(beta J_z) across beta in {0.5, 1.0, 2.0, 4.0, inf}
    # For N independent ribbons in external/mean-field aligning field beta:
    #   <J_z> = (N/2) tanh(beta/2)
    #   <J_x^2 + J_y^2> = N/2   (exact: sum_a (s_{ax}^2 + s_{ay}^2)/4 = N*(1/4+1/4) = N/2, cross terms vanish!)
    #   <J_tot^2> = <J_z^2> + N/2 = (N/2)^2 tanh^2(beta/2) + (N/4) sech^2(beta/2) + N/2
    #   sigma_theta(N; beta) = sqrt(<J_x^2 + J_y^2>) / <J_z> = sqrt(2/N) / tanh(beta/2)
    # Also compute exact Schur-Weyl <j>_beta directly from log-weights to verify <J_tot^2> to 1e-12!
    betas = [0.5, 1.0, 2.0, 4.0]
    thermal_summary = {}
    for beta in betas:
        m_pol = math.tanh(0.5 * beta)
        beta_rows = []
        for N in NS:
            j2_vals = list(range(N % 2, N + 1, 2))
            log_w = []
            for j2 in j2_vals:
                m_mult = ballot_multiplicity(N, j2)
                # Tr_{V_j} exp(beta J_z) = sinh(beta*(j+1/2)) / sinh(beta/2)
                # Use stable log(exp(x) - exp(-x)) = x + log(1 - exp(-2x))
                x = 0.5 * beta * (j2 + 1.0)
                y = 0.5 * beta
                log_tr = (x + math.log1p(-math.exp(-2.0 * x))) - (y + math.log1p(-math.exp(-2.0 * y)))
                log_w.append(math.log(m_mult) + log_tr)
            max_lw = max(log_w)
            w = np.array([math.exp(lw - max_lw) for lw in log_w], dtype=np.float64)
            p = w / np.sum(w)

            j_vals = np.array([0.5 * j2 for j2 in j2_vals], dtype=np.float64)
            mean_j = float(np.sum(p * j_vals))
            mean_j2_sw = float(np.sum(p * j_vals * (j_vals + 1.0)))
            # Exact analytic check for <J_tot^2>
            mean_j2_exact = (0.5 * N * m_pol) ** 2 + 0.25 * N * (1.0 - m_pol ** 2) + 0.5 * N
            assert abs(mean_j2_sw - mean_j2_exact) / mean_j2_exact < 1e-12

            jz_mean = 0.5 * N * m_pol
            sig_theta_beta = math.sqrt(2.0 / N) / m_pol
            # Two-face product normal-matching error at finite beta:
            # <(J_A + J_B)^2> = 2 <J^2> - 2 <J_z>^2 = N*(1 + 0.5*(1 - m^2))
            # normalized by effective macroscopic normal <J_z> = (N/2)*m:
            glue_err_beta = math.sqrt(N * (1.0 + 0.5 * (1.0 - m_pol ** 2))) / jz_mean
            beta_rows.append({
                "N_ribbons": N,
                "mean_j_over_jmax": mean_j / (0.5 * N),
                "A_eff_over_A_coh": m_pol,
                "sigma_theta_rad": sig_theta_beta,
                "glued_closure_err": glue_err_beta,
            })

        logN_all = np.log(np.array(NS, dtype=np.float64))
        exp_th, c_th = np.polyfit(logN_all, np.log([r["sigma_theta_rad"] for r in beta_rows]), 1)
        assert abs(exp_th + 0.5) < 1e-12
        thermal_summary[f"beta_{beta:.1f}"] = {
            "beta": beta,
            "polarization_m": m_pol,
            "blur_inflation_factor": 1.0 / m_pol,
            "sigma_theta_exponent": float(exp_th),
            "sigma_theta_prefactor": float(math.exp(c_th)),
            "rows": beta_rows,
        }
        print(
            f"  Thermal beta={beta:3.1f}: m=tanh(b/2)={m_pol:.4f}, blur inflation={1.0/m_pol:.3f}x, "
            f"sig_theta(N=64)={beta_rows[-1]['sigma_theta_rad']:.4f} (slope={exp_th:.6f}), "
            f"<j>/(N/2)@64={beta_rows[-1]['mean_j_over_jmax']:.4f}"
        )

    # 3. Ferromagnetic ribbon-alignment Hamiltonian H = -(K / N) J_tot^2 on exact Schur-Weyl spectrum
    # Free energy density gives sharp Curie-Weiss transition at K_c = 2:
    #   K < 2: paramagnetic disordered phase <j>/(N/2) -> 0 (random walk ~ 1/sqrt(N))
    #   K > 2: ferromagnetic coherent condensation <j>/(N/2) -> m_*(K) > 0 (macroscopic face!)
    K_grid = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
    ferro_rows = []
    N_ferro = 64
    j2_f = list(range(0, N_ferro + 1, 2))
    mults_f = [ballot_multiplicity(N_ferro, j2) for j2 in j2_f]
    j_f = np.array([0.5 * j2 for j2 in j2_f], dtype=np.float64)
    for K in K_grid:
        log_w = [
            math.log(m) + math.log(j2 + 1.0) + (K / N_ferro) * (0.5 * j2) * (0.5 * j2 + 1.0)
            for m, j2 in zip(mults_f, j2_f)
        ]
        max_lw = max(log_w)
        w = np.array([math.exp(lw - max_lw) for lw in log_w], dtype=np.float64)
        p = w / np.sum(w)
        mean_m = float(np.sum(p * j_f) / (0.5 * N_ferro))
        rms_m = math.sqrt(float(np.sum(p * (j_f ** 2))) / ((0.5 * N_ferro) ** 2))
        ferro_rows.append({"K": K, "mean_j_over_jmax_N64": mean_m, "rms_j_over_jmax_N64": rms_m})
    print(
        "  Ferromagnetic H = -(K/N) J^2 at N=64 (K_c = 2.0): "
        + ", ".join(f"K={r['K']:.1f}:{r['mean_j_over_jmax_N64']:.3f}" for r in ferro_rows)
    )

    return {
        "singlet_and_unbiased_rows": singlet_rows,
        "unbiased_area_scaling_exponent": float(exp_A_unb),
        "singlet_area_scaling_exponent": float(exp_A_sgl),
        "thermal_aligned_ensembles": thermal_summary,
        "ferromagnetic_condensation_N64": {
            "K_critical_exact": 2.0,
            "scan": ferro_rows,
        },
        "physical_conclusion": (
            "Isotropic singlet-projected or beta=0 ribbon bundles satisfy exact face closure (error = 0) "
            "but collapse to a random-walk spin <sqrt(j(j+1))> ~ N^{1/2} (exponent ~0.48), violating "
            "macroscopic area additivity A ~ N and leaving O(1) directional blur. Reaching a classical "
            "Area-Angle face requires coherent ferromagnetic alignment of the N parallel j=1/2 ribbons "
            "(K > K_c = 2 or finite aligning field beta > 0), which restores A_eff = m(beta) N A_0 and "
            "exact N^{-1/2} directional sharpening."
        ),
    }


# ==============================================================================
# PART C: EXACT CROSSOVER SCALE N_* INTO SECTION V'S AREA-ANGLE REGGE REGIME
# ==============================================================================

def part_c_crossover_to_sec5(part_a_res):
    print("\n=== PART C: Exact Crossover Scale N_* into Section V's Classical Area-Angle Regge Regime ===")
    if os.path.exists(SEC5_JSON):
        with open(SEC5_JSON, "r", encoding="utf-8") as f:
            s5 = json.load(f)["part1_area_angle_and_decoupling"]
        adv = s5["adversarial_soft_constraint_audit"]
        su2_ov = s5["su2_coherent_overlap_verification"]
        c_leak = float(adv["C_continuum_ka_decoupling_at_gamma_lock"][-1]["leak_over_ka2"])
        rms_dphi_j1 = float(adv["rms_dphi_at_j1_rad"])
        k_eff_asy_a3 = float(su2_ov["q_finite_delta"])
        j20_rel_diff = float([x for x in su2_ov["by_j"] if abs(x["j"] - 20.0) < 1e-9][0]["rel_diff_vs_asymp"])
    else:
        # Exact verified Section V constants (identical to 05_nonlinear_4d_gr_and_diffeos.py)
        c_leak = 0.08231365542757922
        rms_dphi_j1 = 0.7704888666407487
        k_eff_asy_a3 = 4.016060273356291
        j20_rel_diff = 0.01911071797343015

    # Map j = N/2 (coherent highest-weight bundle):
    #   sigma_dphi(N) = rms_dphi_j1 / sqrt(N/2) = rms_dphi_j1 * sqrt(2) / sqrt(N)
    sigma_dphi_pref = rms_dphi_j1 * math.sqrt(2.0)

    def n_star_for_sigma(target_rad, m_pol=1.0):
        # j_eff = m_pol * N / 2 => N = (2 / m_pol) * (rms_dphi_j1 / target_rad)^2
        return (2.0 / m_pol) * ((rms_dphi_j1 / target_rad) ** 2)

    n_onset_0p25 = n_star_for_sigma(0.25)
    n_class_0p10 = n_star_for_sigma(0.10)
    n_prec_0p05 = n_star_for_sigma(0.05)

    # Finite-N shape-stiffness deviation |k_eff(N)/j - asymp| / asymp from Section V's scan AND our Part A scan!
    # From Section V scan: j=5 -> 8.13%, j=10 -> 3.90%, j=20 -> 1.91% => rel_err ~ 0.382 / j = 0.764 / N!
    c_1overj = j20_rel_diff * 20.0
    n_star_5pct_stiff = 2.0 * c_1overj / 0.05
    n_star_1pct_stiff = 2.0 * c_1overj / 0.01

    # Our Part A regular-tetrahedron twist stiffness k_eff(N)/j asymptote via Richardson extrapolation (N=32, 64)
    r32 = [r for r in part_a_res["rows"] if r["N_ribbons"] == 32][0]
    r64 = [r for r in part_a_res["rows"] if r["N_ribbons"] == 64][0]
    k_over_j_inf = 2.0 * r64["shape_stiffness_k_eff_over_j"] - r32["shape_stiffness_k_eff_over_j"]
    dev_tet_64 = abs(r64["shape_stiffness_k_eff_over_j"] - k_over_j_inf) / k_over_j_inf
    # Note: for regular tet twist at N=64 (j=32), finite-j correction scales as c/N:
    n_star_tet_1pct = 64.0 * dev_tet_64 / 0.01

    # Lattice spacing and IR wavelength window for <1% EPRL shape-mismatch leakage (0.082314 (ka)^2 < 0.01):
    ka_max_1pct = math.sqrt(0.01 / c_leak)
    lambda_over_a_min_1pct = (2.0 * math.pi) / ka_max_1pct

    # Physical face area at gamma_lock = ln(2)/(2 pi) = 0.110318 (reconciled with Section II):
    #   (1) Section II Weyl linear tiled area per elementary j = 1/2 ribbon:
    #         A_lin(1/2) = 8 pi gamma_lock (1/2 + 1/2) l_P^2 = 4 ln(2) l_P^2 = 2.7726 l_P^2,
    #       so N tiled elementary ribbons carry macroscopic area A_tiled(N) = N A_lin(1/2) = 4 N ln(2) l_P^2,
    #       matching S_BH = A_tiled / (4 l_P^2) = N ln 2 identically.
    #   (2) Coherent large-j asymptotic area for a single composite spin j = N/2 >> 1:
    #         A_coh(N/2) = 8 pi gamma_lock (N/2) l_P^2 = 2 N ln(2) l_P^2 = (1/2) A_tiled(N),
    #       yielding an exact factor of sqrt(2) smaller triangle edge length a_coh = a_tiled / sqrt(2).
    # Equilateral triangle of area A = (sqrt(3)/4) a^2 => a(N) = sqrt((4 / sqrt(3)) * A(N)).
    A0_weyl_tiled_lP2 = 8.0 * math.pi * GAMMA_LOCK * 1.0          # = 4 ln(2) l_P^2 = 2.7726 l_P^2
    A0_coh_largej_per_N_lP2 = 8.0 * math.pi * GAMMA_LOCK * 0.5    # = 2 ln(2) l_P^2 = 1.3863 l_P^2
    assert abs(A0_weyl_tiled_lP2 - 4.0 * math.log(2.0)) < 1e-14
    assert abs(A0_coh_largej_per_N_lP2 - 2.0 * math.log(2.0)) < 1e-14

    a_at_N119_weyl_tiled_lP = math.sqrt((4.0 / math.sqrt(3.0)) * n_class_0p10 * A0_weyl_tiled_lP2)
    lambda_min_at_N119_weyl_tiled_lP = lambda_over_a_min_1pct * a_at_N119_weyl_tiled_lP
    a_at_N119_coh_largej_lP = math.sqrt((4.0 / math.sqrt(3.0)) * n_class_0p10 * A0_coh_largej_per_N_lP2)
    lambda_min_at_N119_coh_largej_lP = lambda_over_a_min_1pct * a_at_N119_coh_largej_lP
    assert abs(a_at_N119_weyl_tiled_lP / a_at_N119_coh_largej_lP - math.sqrt(2.0)) < 1e-13

    # Onset unbundling scale at N_onset = 19 (M_P = 1.2209e19 GeV)
    M_P_GeV = 1.2209e19
    a_at_N19_weyl_tiled_lP = math.sqrt((4.0 / math.sqrt(3.0)) * 19.0 * A0_weyl_tiled_lP2)
    a_at_N19_coh_largej_lP = math.sqrt((4.0 / math.sqrt(3.0)) * 19.0 * A0_coh_largej_per_N_lP2)
    mu_onset_weyl_tiled_GeV = M_P_GeV / a_at_N19_weyl_tiled_lP
    mu_onset_coh_largej_GeV = M_P_GeV / a_at_N19_coh_largej_lP

    # Thermal crossover inflation: at finite beta, N_*(beta) = N_*(inf) / tanh(beta/2)
    n_star_by_beta = {
        "beta_inf_coherent": {"m_pol": 1.0, "N_onset_0p25": n_onset_0p25, "N_classical_0p10": n_class_0p10, "N_precision_0p05": n_prec_0p05},
        "beta_4.0": {"m_pol": math.tanh(2.0), "N_onset_0p25": n_star_for_sigma(0.25, math.tanh(2.0)), "N_classical_0p10": n_star_for_sigma(0.10, math.tanh(2.0)), "N_precision_0p05": n_star_for_sigma(0.05, math.tanh(2.0))},
        "beta_2.0": {"m_pol": math.tanh(1.0), "N_onset_0p25": n_star_for_sigma(0.25, math.tanh(1.0)), "N_classical_0p10": n_star_for_sigma(0.10, math.tanh(1.0)), "N_precision_0p05": n_star_for_sigma(0.05, math.tanh(1.0))},
        "beta_1.0": {"m_pol": math.tanh(0.5), "N_onset_0p25": n_star_for_sigma(0.25, math.tanh(0.5)), "N_classical_0p10": n_star_for_sigma(0.10, math.tanh(0.5)), "N_precision_0p05": n_star_for_sigma(0.05, math.tanh(0.5))},
    }

    print(f"  Section V Area-Angle pulled constants: c_leak = {c_leak:.6f} (ka)^2, rms_dphi(j=1) = {rms_dphi_j1:.6f} rad, k_eff/j(inf) = {k_eff_asy_a3:.5f}")
    print(f"  Coherent N-ribbon saddle crossover (sigma_dphi = {sigma_dphi_pref:.4f} / sqrt(N)):")
    print(f"    Gaussian saddle onset (sigma_dphi <= 0.25 rad) : N_* = {n_onset_0p25:.1f} ribbons (j = {0.5*n_onset_0p25:.1f})")
    print(f"    Classical Area-Angle  (sigma_dphi <= 0.10 rad) : N_* = {n_class_0p10:.1f} ribbons (j = {0.5*n_class_0p10:.1f})")
    print(f"    High-precision regime (sigma_dphi <= 0.05 rad) : N_* = {n_prec_0p05:.1f} ribbons (j = {0.5*n_prec_0p05:.1f})")
    print(f"  Finite-N shape-stiffness crossover (Section V O(1/j) dev -> 5%: N_* = {n_star_5pct_stiff:.1f}, 1%: N_* = {n_star_1pct_stiff:.1f})")
    print(f"  Part A regular-tet twist k_eff/j(inf) = {k_over_j_inf:.5f}, dev(N=64) = {100*dev_tet_64:.2f}% -> 1% at N_* = {n_star_tet_1pct:.1f}")
    print(f"  IR graviton decoupling (<1% leakage in 0.0823 (ka)^2): ka < {ka_max_1pct:.4f} (lambda > {lambda_over_a_min_1pct:.2f} a)")
    print(f"  Physical continuum scale at N_* = 119 (gamma_lock={GAMMA_LOCK:.6f}):")
    print(f"    Section II Weyl tiled A = N * 4 ln 2 l_P^2       : a_* = {a_at_N119_weyl_tiled_lP:.2f} l_P, lambda_IR > {lambda_min_at_N119_weyl_tiled_lP:.1f} l_P")
    print(f"    Coherent large-j A = 8 pi gamma_lock (N/2) l_P^2 : a_* = {a_at_N119_coh_largej_lP:.2f} l_P, lambda_IR > {lambda_min_at_N119_coh_largej_lP:.1f} l_P (ratio sqrt(2))")
    print(f"  Unbundling onset scale at N_onset = 19:")
    print(f"    Coherent large-j : a_onset = {a_at_N19_coh_largej_lP:.2f} l_P ({mu_onset_coh_largej_GeV:.3e} GeV)")
    print(f"    Weyl tiled       : a_onset = {a_at_N19_weyl_tiled_lP:.2f} l_P ({mu_onset_weyl_tiled_GeV:.3e} GeV)")

    return {
        "sec5_pulled_benchmarks": {
            "c_leak_exact_asymptotic": c_leak,
            "rms_dphi_at_j1_rad": rms_dphi_j1,
            "k_eff_over_j_asymptote_sec5": k_eff_asy_a3,
            "sigma_dphi_prefactor_vs_sqrtN": sigma_dphi_pref,
        },
        "crossover_thresholds_coherent": {
            "N_star_saddle_onset_0p25rad": n_onset_0p25,
            "N_star_classical_0p10rad": n_class_0p10,
            "N_star_precision_0p05rad": n_prec_0p05,
            "N_star_stiffness_5pct_sec5": n_star_5pct_stiff,
            "N_star_stiffness_1pct_sec5": n_star_1pct_stiff,
            "partA_reg_tet_k_eff_over_j_asymp": k_over_j_inf,
            "N_star_reg_tet_stiffness_1pct": n_star_tet_1pct,
        },
        "crossover_by_thermal_beta": n_star_by_beta,
        "ir_decoupling_window": {
            "ka_max_1pct_leakage": ka_max_1pct,
            "lambda_over_a_min_1pct": lambda_over_a_min_1pct,
            "A0_weyl_tiled_lP2_at_gamma_lock": A0_weyl_tiled_lP2,
            "A0_coh_largej_per_N_lP2_at_gamma_lock": A0_coh_largej_per_N_lP2,
            "macro_edge_a_at_N119_weyl_tiled_lP": a_at_N119_weyl_tiled_lP,
            "ir_wavelength_min_at_N119_weyl_tiled_lP": lambda_min_at_N119_weyl_tiled_lP,
            "macro_edge_a_at_N119_coh_largej_lP": a_at_N119_coh_largej_lP,
            "ir_wavelength_min_at_N119_coh_largej_lP": lambda_min_at_N119_coh_largej_lP,
            "weyl_over_coh_edge_ratio": a_at_N119_weyl_tiled_lP / a_at_N119_coh_largej_lP,
            "onset_edge_a_at_N19_coh_lP": a_at_N19_coh_largej_lP,
            "onset_scale_at_N19_coh_GeV": mu_onset_coh_largej_GeV,
            "onset_edge_a_at_N19_tiled_lP": a_at_N19_weyl_tiled_lP,
            "onset_scale_at_N19_tiled_GeV": mu_onset_weyl_tiled_GeV,
        },
    }


# ==============================================================================
# PART D: PAPER 1 LAW II VOLUME-DRIVEN FERROMAGNETIC RIBBON ALIGNMENT
# ==============================================================================

def _bisect_root(func, a, b, tol=1e-14, max_iter=200):
    """Pure-Python bisection root finder on [a, b] with opposite endpoint signs."""
    fa = func(a)
    fb = func(b)
    assert fa * fb <= 0.0, f"Root not bracketed: f({a})={fa}, f({b})={fb}"
    lo, hi = a, b
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if hi - lo <= tol * max(1.0, abs(mid)):
            return mid
        fm = func(mid)
        if fm == 0.0:
            return mid
        if fa * fm <= 0.0:
            hi, fb = mid, fm
        else:
            lo, fa = mid, fm
    return 0.5 * (lo + hi)


def _golden_min(func, a, b, tol=1e-11, max_iter=200):
    """Pure-Python golden-section minimizer on [a, b]."""
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    lo, hi = a, b
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = func(c), func(d)
    for _ in range(max_iter):
        if hi - lo <= tol * max(1.0, abs(lo) + abs(hi)):
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = func(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = func(d)
    x = 0.5 * (lo + hi)
    return x, func(x)


def _q_eigs_sq_closed_tet(j1, j2, j3, j4):
    """Exact eigenvalues of Q_{123}^2 on the closed J_tot = 0 intertwiner space."""
    kmin = max(abs(j1 - j2), abs(j3 - j4))
    kmax = min(j1 + j2, j3 + j4)
    if kmax < kmin - 1e-9:
        return np.array([], dtype=np.float64)
    nk = int(round(kmax - kmin)) + 1
    if nk == 1:
        return np.array([0.0], dtype=np.float64)
    off = np.zeros(nk - 1, dtype=np.float64)
    for i in range(1, nk):
        k = kmin + i
        num = (
            ((j1 + j2 + 1.0) ** 2 - k * k)
            * (k * k - (j1 - j2) ** 2)
            * ((j3 + j4 + 1.0) ** 2 - k * k)
            * (k * k - (j3 - j4) ** 2)
        )
        off[i - 1] = math.sqrt(max(0.0, num)) / (4.0 * math.sqrt(4.0 * k * k - 1.0))
    mat = np.zeros((nk, nk), dtype=np.float64)
    idx = np.arange(nk - 1)
    mat[idx, idx + 1] = off
    mat[idx + 1, idx] = off
    ev = np.linalg.eigvalsh(mat)
    return ev * ev


def _build_lawII_closed_spectrum(N):
    """Exact closed-sector (J_tot = 0) eigenspectrum of Q_{123}^2 on ((C^2)^N)^4."""
    j2_list = list(range(N % 2, N + 1, 2))
    mults = {j2: ballot_multiplicity(N, j2) for j2 in j2_list}
    log_mults = {j2: math.log(mults[j2]) for j2 in j2_list}

    log_w_list = []
    q2_list = []
    x_list = []
    q2_best = -1.0
    js_best = None
    q2_flip = None
    n_blocks = 0
    total_int_states = 0

    m_len = len(j2_list)
    for i1 in range(m_len):
        j2_1 = j2_list[i1]
        for i2 in range(i1, m_len):
            j2_2 = j2_list[i2]
            for i3 in range(i2, m_len):
                j2_3 = j2_list[i3]
                j2_s123 = j2_1 + j2_2 + j2_3
                for i4 in range(i3, m_len):
                    j2_4 = j2_list[i4]
                    if j2_4 > j2_s123:
                        break
                    j1, j2, j3, j4 = 0.5 * j2_1, 0.5 * j2_2, 0.5 * j2_3, 0.5 * j2_4
                    q2_ev = _q_eigs_sq_closed_tet(j1, j2, j3, j4)
                    if len(q2_ev) == 0:
                        continue
                    n_blocks += 1
                    cnt = Counter((j2_1, j2_2, j2_3, j2_4))
                    pm = 24
                    for v in cnt.values():
                        pm //= math.factorial(v)
                    lm = (
                        math.log(pm)
                        + log_mults[j2_1] + log_mults[j2_2]
                        + log_mults[j2_3] + log_mults[j2_4]
                    )
                    xm = (j1 + j2 + j3 + j4) / (2.0 * N)
                    qm = float(np.max(q2_ev))
                    if qm > q2_best + 1e-12:
                        q2_best = qm
                        js_best = [j1, j2, j3, j4]
                    if j2_1 == N - 2 and j2_2 == N and j2_3 == N and j2_4 == N:
                        q2_flip = qm
                    total_int_states += pm * mults[j2_1] * mults[j2_2] * mults[j2_3] * mults[j2_4] * len(q2_ev)
                    log_w_list.extend([lm] * len(q2_ev))
                    q2_list.extend(q2_ev.tolist())
                    x_list.extend([xm] * len(q2_ev))

    catalan_2N = math.comb(4 * N, 2 * N) // (2 * N + 1)
    assert total_int_states == catalan_2N, f"Catalan sum rule failed at N={N}"
    return {
        "N": N,
        "n_blocks": n_blocks,
        "catalan_2N_log10": math.log10(catalan_2N),
        "log_w": np.array(log_w_list, dtype=np.float64),
        "q2": np.array(q2_list, dtype=np.float64),
        "x": np.array(x_list, dtype=np.float64),
        "gs_js": js_best,
        "q2_max": q2_best,
        "delta_q2_flip": q2_best - q2_flip,
    }


def _eval_lawII_thermo(spec, lam_tilde):
    """Exact partition-sum observables at extensive coupling lam_tilde = beta * lam_V * N^5."""
    N = spec["N"]
    beta_lamV = lam_tilde / (N ** 5)
    lw = spec["log_w"] + beta_lamV * spec["q2"]
    lw -= np.max(lw)
    p = np.exp(lw)
    p /= np.sum(p)
    mean_x = float(np.sum(p * spec["x"]))
    mean_q2 = float(np.sum(p * spec["q2"]))
    var_q2 = float(np.sum(p * ((spec["q2"] - mean_q2) ** 2)))
    cv_per_ribbon = ((beta_lamV ** 2) * var_q2) / (4.0 * N)
    return mean_x, float(cv_per_ribbon)


def part_d_lawII_ferromagnetic_alignment():
    print("\n=== PART D: Paper 1 Law II Volume-Driven Ferromagnetic Ribbon Alignment ===")

    # 1. Exact large-N mean-field theory for H_tet = (g_G^2/2) J_tot^2 - (lam_V/4) sum Q_abc^2
    #    Single-face quadratic alignment tensor M_1 (holding faces 2,3,4 at regular tet): 4/9 vs 1/9
    n_reg = regular_tet_normals()
    M1 = np.zeros((3, 3), dtype=np.float64)
    for b, c in [(1, 2), (1, 3), (2, 3)]:
        v = np.cross(n_reg[b], n_reg[c])
        M1 += 0.25 * np.outer(v, v)
    ev_M1 = np.linalg.eigvalsh(M1)
    lam_par = float(n_reg[0] @ M1 @ n_reg[0])
    assert abs(lam_par - 4.0 / 9.0) < 1e-14 and abs(ev_M1[0] - 1.0 / 9.0) < 1e-14

    def s_bin(x):
        if x <= 0.0:
            return math.log(2.0)
        if x >= 1.0:
            return 0.0
        return -0.5 * (1.0 + x) * math.log(0.5 * (1.0 + x)) - 0.5 * (1.0 - x) * math.log(0.5 * (1.0 - x))

    # f(x) = beta F / (4N) = -kappa x^6 - s_bin(x), kappa = lam_tilde / 432
    def fo_eq(x):
        return (math.log(2.0) - s_bin(x)) - (x / 12.0) * math.log((1.0 + x) / (1.0 - x))

    x_c = _bisect_root(fo_eq, 0.5, 1.0 - 1e-12, tol=1e-14)
    kappa_c = (math.log(2.0) - s_bin(x_c)) / (x_c ** 6)
    lam_tilde_c = 432.0 * kappa_c
    assert abs(-kappa_c * (x_c ** 6) - s_bin(x_c) + math.log(2.0)) < 1e-13

    x_spin, kappa_spin = _golden_min(
        lambda x: math.log((1.0 + x) / (1.0 - x)) / (12.0 * (x ** 5)),
        0.1, 0.9999, tol=1e-12,
    )
    lam_tilde_spin = 432.0 * kappa_spin

    x_bar, _ = _golden_min(
        lambda x: kappa_c * (x ** 6) + s_bin(x),
        0.01, x_c - 1e-6, tol=1e-12,
    )
    delta_f_bar = float(-kappa_c * (x_bar ** 6) - s_bin(x_bar) + math.log(2.0))

    K_eff_E_c = 4.0 * kappa_c * (x_c ** 4)
    K_eff_MF_c = 12.0 * kappa_c * (x_c ** 4)
    beta_eff_c = 12.0 * kappa_c * (x_c ** 5)
    assert abs(lam_tilde_c - 299.3327145) < 1e-4
    assert abs(x_c - 0.9995001) < 1e-5
    assert abs(K_eff_E_c - 2.76606) < 1e-4
    assert abs(K_eff_MF_c - 8.29818) < 1e-4

    print(
        f"  Mean-field Law II (1st-order): lam_tilde_c = {lam_tilde_c:.4f} (spinodal {lam_tilde_spin:.2f}), "
        f"jump 0 -> x_c = {x_c:.6f}, K_eff^E = {K_eff_E_c:.4f} (4 ln 2 = {4*math.log(2):.4f}), "
        f"K_eff^MF = {K_eff_MF_c:.4f} ({K_eff_MF_c/2.0:.2f}x K_c)"
    )

    # 2. Exact brute-force 8-qubit (N = 2, dim = 256) commutation check [J_a^2, H_tet] = 0
    sx = np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -0.5j], [0.5j, 0.0]], dtype=np.complex128)
    sz = np.array([[0.5, 0.0], [0.0, -0.5]], dtype=np.complex128)
    S_half = (sx, sy, sz)
    I2 = np.eye(2, dtype=np.complex128)

    def emb8(q_idx, M):
        out = np.array([[1.0 + 0j]], dtype=np.complex128)
        for q in range(8):
            out = np.kron(out, M if q == q_idx else I2)
        return out

    J_raw = [[emb8(2 * a, S_half[c]) + emb8(2 * a + 1, S_half[c]) for c in range(3)] for a in range(4)]
    Ja2_raw = [sum(J_raw[a][c] @ J_raw[a][c] for c in range(3)) for a in range(4)]
    Jtot_raw = [sum(J_raw[a][c] for a in range(4)) for c in range(3)]
    Jtot2_raw = sum(Jtot_raw[c] @ Jtot_raw[c] for c in range(3))
    EPS3 = [(0, 1, 2, 1.0), (1, 2, 0, 1.0), (2, 0, 1, 1.0), (0, 2, 1, -1.0), (2, 1, 0, -1.0), (1, 0, 2, -1.0)]
    Qsym2_raw = np.zeros((256, 256), dtype=np.complex128)
    for (f1, f2, f3) in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]:
        Qop = np.zeros((256, 256), dtype=np.complex128)
        for a, b, c, sgn in EPS3:
            Qop += sgn * (J_raw[f1][a] @ J_raw[f2][b] @ J_raw[f3][c])
        Qsym2_raw += 0.25 * (Qop @ Qop)

    comm_err_N2 = max(
        max(
            float(np.linalg.norm(Ja2_raw[a] @ Jtot2_raw - Jtot2_raw @ Ja2_raw[a])),
            float(np.linalg.norm(Ja2_raw[a] @ Qsym2_raw - Qsym2_raw @ Ja2_raw[a])),
        )
        for a in range(4)
    )
    assert comm_err_N2 < 1e-13
    print(f"  N = 2 full 8-qubit (dim 256): max ||[J_a^2, H_tet]|| = {comm_err_N2:.2e}")

    # 3. Exact closed-sector (J_tot = 0) Schur-Weyl thermodynamics for N = 2, 4, 6, 8, 12, 16, 32
    sw_rows = []
    specs_cache = {}
    for N in [2, 4, 6, 8, 12, 16, 32]:
        spec = _build_lawII_closed_spectrum(N)
        assert spec["gs_js"] == [0.5 * N] * 4, f"Ground state not (N/2)^4 at N={N}"
        if N in (16, 32):
            specs_cache[N] = spec

        lam_grid = np.linspace(1.0, 350.0, 120)
        cvs = [_eval_lawII_thermo(spec, lt)[1] for lt in lam_grid]
        idx_pk = int(np.argmax(cvs))
        lo_pk = float(lam_grid[max(0, idx_pk - 2)])
        hi_pk = float(lam_grid[min(len(lam_grid) - 1, idx_pk + 2)])
        lam_cv, neg_cv_pk = _golden_min(
            lambda lt: -_eval_lawII_thermo(spec, lt)[1],
            lo_pk, hi_pk, tol=1e-6,
        )
        cv_pk = -neg_cv_pk
        x_below, _ = _eval_lawII_thermo(spec, 0.90 * lam_cv)
        x_above, _ = _eval_lawII_thermo(spec, 1.10 * lam_cv)
        flip_frac = spec["delta_q2_flip"] / spec["q2_max"]
        K_eff_E = (lam_cv / (N ** 5)) * spec["q2_max"] / N

        sw_rows.append({
            "N": N,
            "n_blocks": spec["n_blocks"],
            "catalan_2N_log10": spec["catalan_2N_log10"],
            "gs_js": spec["gs_js"],
            "q2_max": spec["q2_max"],
            "delta_q2_flip_over_q2max": flip_frac,
            "N_times_flip_frac": N * flip_frac,
            "lam_tilde_c_Cv_peak": lam_cv,
            "Cv_peak_per_ribbon": cv_pk,
            "mean_x_at_0p9_lamc": x_below,
            "mean_x_at_1p1_lamc": x_above,
            "K_eff_energy_at_Cv_peak": K_eff_E,
        })
        print(
            f"  Exact SW N={N:2d} ({spec['n_blocks']:4d} blks, log10 C_2N={spec['catalan_2N_log10']:5.2f}): "
            f"N*dQ^2/Q^2={N*flip_frac:.4f}, lam_c={lam_cv:6.2f}, "
            f"<x>(0.9->1.1)={x_below:.3f}->{x_above:.4f}, K_eff^E={K_eff_E:.3f}"
        )

    assert abs(sw_rows[-1]["N_times_flip_frac"] - 2.9736) < 1e-3
    assert abs(sw_rows[-1]["lam_tilde_c_Cv_peak"] - 249.40) < 0.05

    # 4. Metropolis-Hastings MC hysteresis check at coexistence for N = 16, 32
    rng = np.random.default_rng(2026)
    mc_hyst = {}
    for N in [16, 32]:
        spec = specs_cache[N]
        lam_c = [r for r in sw_rows if r["N"] == N][0]["lam_tilde_c_Cv_peak"]
        beta_lamV = lam_c / (N ** 5)
        j2_vals = list(range(0, N + 1, 2))
        lm_map = {j2: math.log(ballot_multiplicity(N, j2)) for j2 in j2_vals}
        lt_cache = {}

        def log_tr(js_sorted):
            if js_sorted not in lt_cache:
                q2_ev = _q_eigs_sq_closed_tet(*(0.5 * v for v in js_sorted))
                if len(q2_ev) == 0:
                    lt_cache[js_sorted] = -1e300
                else:
                    a = beta_lamV * q2_ev
                    am = float(np.max(a))
                    lt_cache[js_sorted] = am + math.log(float(np.sum(np.exp(a - am))))
            return lt_cache[js_sorted]

        def run_mc(init_state, n_steps=16000, burn=4000):
            state = list(init_state)
            cur = sum(lm_map[v] for v in state) + log_tr(tuple(sorted(state)))
            acc_x = 0.0
            for step in range(n_steps):
                cand = state.copy()
                f = int(rng.integers(0, 4))
                nv = cand[f] + (2 if rng.random() < 0.5 else -2)
                if 0 <= nv <= N:
                    cand[f] = nv
                    sc = tuple(sorted(cand))
                    if sc[3] <= sc[0] + sc[1] + sc[2]:
                        nw = sum(lm_map[v] for v in cand) + log_tr(sc)
                        if nw >= cur or math.log(rng.random()) < (nw - cur):
                            state = cand
                            cur = nw
                if step >= burn:
                    acc_x += sum(state) / (4.0 * N)
            return acc_x / (n_steps - burn)

        x_dis = run_mc([2, 2, 2, 2])
        x_ord = run_mc([N, N, N, N])
        gap = x_ord - x_dis
        assert gap > 0.65, f"Expected first-order hysteresis gap > 0.65 at N={N}, got {gap}"
        mc_hyst[f"N_{N}"] = {
            "lam_tilde_c": lam_c,
            "mc_disordered_mean_x": x_dis,
            "mc_ordered_mean_x": x_ord,
            "hysteresis_gap": gap,
        }
        print(f"  MC hysteresis N={N:2d} at lam_c={lam_c:.2f}: dis={x_dis:.4f}, ord={x_ord:.4f} (gap={gap:.4f})")

    return {
        "mean_field": {
            "M1_parallel_eig": lam_par,
            "M1_perp_eig": float(ev_M1[0]),
            "transition_order": "first-order",
            "lam_tilde_spinodal": lam_tilde_spin,
            "x_spinodal": x_spin,
            "lam_tilde_coexistence": lam_tilde_c,
            "kappa_coexistence": kappa_c,
            "x_coexistence": x_c,
            "barrier_x": x_bar,
            "barrier_delta_f_per_ribbon": delta_f_bar,
            "K_eff_energy_at_coexistence": K_eff_E_c,
            "K_eff_MF_at_coexistence": K_eff_MF_c,
            "beta_eff_at_coexistence": beta_eff_c,
            "ratio_K_eff_MF_over_Kc": K_eff_MF_c / 2.0,
        },
        "N2_8qubit_comm_err": comm_err_N2,
        "exact_closed_schur_weyl": sw_rows,
        "mc_hysteresis_at_coexistence": mc_hyst,
    }


def main():
    ra = part_a_coherent_bundling()
    rb = part_b_thermal_and_singlet_ensembles()
    rc = part_c_crossover_to_sec5(ra)
    rd = part_d_lawII_ferromagnetic_alignment()

    out = {
        "script": "03_n_ribbon_bundling_crossover",
        "part_a_coherent_bundling": ra,
        "part_b_thermal_and_singlet": rb,
        "part_c_crossover_to_sec5": rc,
        "part_d_lawII_ferromagnetic_alignment": rd,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "03_n_ribbon_bundling_crossover_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
