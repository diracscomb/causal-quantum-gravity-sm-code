#!/usr/bin/env python3
"""
02_dynamical_lr_bimodule_separation.py
================================================================================
Self-contained audit of Connes Order-Zero, Connes Order-One, inner fluctuations,
Realization B color-gauge / J_{S^2} structural obstructions, coupled L (x) R
Noncommutative Perron-Frobenius ground states, and adversarial perturbation
scaling laws on H(S^2_F) (x) Lambda*(C^5).

Zero external repository imports or hardcoded paths. Runs cleanly under
`python3 -W error`.
"""

import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import fuzzy_s2_common as fsc

PI = fsc.PI
comm = fsc.comm
herm_inv_sqrt = fsc.herm_inv_sqrt


def build_zero_modes_kz_exact(j_L, q_flux=3):
    """Exact K_z-block construction of the 3 zero modes Vg4 of shape (nL, nR, 2, 3)."""
    j_R = j_L + 0.5 * q_flux
    mL_vals = np.arange(j_L, -j_L - 0.5, -1.0)
    mR_vals = np.arange(j_R, -j_R - 0.5, -1.0)
    mRt_of_iR = -mR_vals
    nL, nR = len(mL_vals), len(mR_vals)
    mRt_to_iR = {int(round(2 * v)): i for i, v in enumerate(mRt_of_iR)}
    off_L = 0.5 * np.sqrt(j_L * (j_L + 1.0) - mL_vals[1:] * (mL_vals[1:] + 1.0))
    off_R = 0.5 * np.sqrt(j_R * (j_R + 1.0) - mR_vals[1:] * (mR_vals[1:] + 1.0))

    Vg4 = np.zeros((nL, nR, 2, 3), dtype=complex)
    for kz_i, Kz in enumerate([-1.0, 0.0, +1.0]):
        basis, b_map = [], {}
        for iL, mL in enumerate(mL_vals):
            for s_idx, s_val in enumerate([+0.5, -0.5]):
                mRt = Kz - mL - s_val
                k = int(round(2 * mRt))
                if k in mRt_to_iR:
                    iR = mRt_to_iR[k]
                    b_map[(iL, iR, s_idx)] = len(basis)
                    basis.append((iL, iR, s_idx, mL, mRt, s_val))
        nb = len(basis)
        D = np.zeros((nb, nb), dtype=float)
        cL, cR = j_L + 0.5, j_R + 0.5
        for row, (iL, iR, s_idx, mL, mRt, s_val) in enumerate(basis):
            sgn = +1.0 if s_idx == 0 else -1.0
            D[row, row] = cL * ((mL * sgn + 0.5) / cL + (mRt * sgn + 0.5) / cR)
            if s_idx == 1:
                if iL + 1 < nL and (iL + 1, iR, 0) in b_map:
                    col = b_map[(iL + 1, iR, 0)]
                    amp = 2.0 * off_L[iL]
                    D[col, row] += amp
                    D[row, col] += amp
                if iR - 1 >= 0 and (iL, iR - 1, 0) in b_map:
                    col = b_map[(iL, iR - 1, 0)]
                    amp = -cL * (2.0 * off_R[iR - 1]) / cR
                    D[col, row] += amp
                    D[row, col] += amp
        evals, evecs = np.linalg.eigh(D)
        z_idx = int(np.argmin(np.abs(evals)))
        assert abs(evals[z_idx]) < 1e-11
        v0 = evecs[:, z_idx]
        if v0[np.argmax(np.abs(v0))] < 0:
            v0 = -v0
        for row, (iL, iR, s_idx, _, _, _) in enumerate(basis):
            Vg4[iL, iR, s_idx, kz_i] = v0[row]

    Lx, Ly, Lz = fsc.su2_reps(j_L)
    Rx, Ry, Rz = fsc.su2_reps(j_R)
    Rtx, Rty, Rtz = -Rx.T, -Ry.T, -Rz.T

    gram = np.einsum("arsp,arsq->pq", Vg4.conj(), Vg4)
    assert np.max(np.abs(gram - np.eye(3))) < 1e-13

    def apply_LR(M_L, M_R, psi4):
        tmp = np.einsum("ab,brsp->arsp", M_L, psi4)
        return np.einsum("rc,acsp->arsp", M_R, tmp)

    def apply_LdotR(psi4):
        out = np.zeros_like(psi4)
        for L_a, Rt_a in [(Lx, Rtx), (Ly, Rty), (Lz, Rtz)]:
            out += apply_LR(L_a, Rt_a, psi4)
        return out / (j_L * j_R)

    def apply_LdotSigma(psi4):
        s1 = np.array([[0, 1], [1, 0]], dtype=complex)
        s2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
        s3 = np.array([[1, 0], [0, -1]], dtype=complex)
        out = np.zeros_like(psi4)
        for L_a, sa in [(Lx, s1), (Ly, s2), (Lz, s3)]:
            tmp = np.einsum("ab,brsp->arsp", L_a, psi4)
            out += np.einsum("st,artp->arsp", sa, tmp)
        return out / j_L

    def apply_aniso_LR(a_vec, b_vec, psi4):
        La = (a_vec[0] * Lx + a_vec[1] * Ly + a_vec[2] * Lz) / j_L
        Rb = (b_vec[0] * Rtx + b_vec[1] * Rty + b_vec[2] * Rtz) / j_R
        return apply_LR(La, Rb, psi4)

    def apply_aniso_Lsigma(a_vec, b_vec, psi4):
        s1 = np.array([[0, 1], [1, 0]], dtype=complex)
        s2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
        s3 = np.array([[1, 0], [0, -1]], dtype=complex)
        La = (a_vec[0] * Lx + a_vec[1] * Ly + a_vec[2] * Lz) / j_L
        Sb = b_vec[0] * s1 + b_vec[1] * s2 + b_vec[2] * s3
        tmp = np.einsum("ab,brsp->arsp", La, psi4)
        return np.einsum("st,artp->arsp", Sb, tmp)

    def inner3(psiA, psiB):
        return np.einsum("arsp,arsq->pq", psiA.conj(), psiB)

    return {
        "j_L": j_L, "j_R": j_R, "nL": nL, "nR": nR,
        "L": (Lx, Ly, Lz), "Rt": (Rtx, Rty, Rtz),
        "IL": np.eye(nL, dtype=complex), "IR": np.eye(nR, dtype=complex),
        "Vg4": Vg4, "apply_LR": apply_LR, "apply_LdotR": apply_LdotR,
        "apply_LdotSigma": apply_LdotSigma, "apply_aniso_LR": apply_aniso_LR,
        "apply_aniso_Lsigma": apply_aniso_Lsigma, "inner3": inner3,
    }


def partA_connes_order0_order1_and_inner_fluct():
    """
    Exact full-matrix verification on H(S^2_F) (x) Lambda*(C^5) at j_L = 1, q = 3
    (nL = 3, nR = 6, dim_S2 = 36, dim_F = 32, dim_tot = 1152):
      (A1) All 2^3 = 8 (L, R) assignments to (C, H, M_3(C)) under Connes Order-Zero;
      (A2) Exact Connes First-Order selection rule on D_Y and O_Maj;
      (A3) Exact Connes s-wave inner fluctuations of Left-only D_0 (dim = 4);
      (A4) Exact pi_F vs pi_F^opp bimodule decomposition & Realization B color-gauge /
           J_{S^2} factor-swap structural obstruction audit.
    """
    print("=== PART A: Exact Connes Order-0, Order-1, Inner Fluctuations & Realization B Obstruction ===")
    c5, cd5, C, gamma_F, rep_AF, O_Maj, _ = fsc.build_ko6_triple()
    I32 = np.eye(32, dtype=complex)
    P_nc = {nc: np.diag([1.0 if sum((b >> (4 - k)) & 1 for k in range(3)) == nc else 0.0 for b in range(32)]).astype(complex) for nc in range(4)}
    P_nw = {nw: np.diag([1.0 if sum((b >> (4 - k)) & 1 for k in range(3, 5)) == nw else 0.0 for b in range(32)]).astype(complex) for nw in range(3)}

    j_L, q_flux = 1.0, 3
    j_R = j_L + 0.5 * q_flux
    nL, nR = int(round(2 * j_L + 1)), int(round(2 * j_R + 1))
    Lx, Ly, Lz = fsc.su2_reps(j_L)
    Rx, Ry, Rz = fsc.su2_reps(j_R)
    Rtx, Rty, Rtz = -Rx.T, -Ry.T, -Rz.T
    s1 = np.array([[0, 1], [1, 0]], dtype=complex)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    s3 = np.array([[1, 0], [0, -1]], dtype=complex)
    IL, IR, I2 = np.eye(nL, dtype=complex), np.eye(nR, dtype=complex), np.eye(2, dtype=complex)

    def k3(A, B, C_):
        return np.kron(np.kron(A, B), C_)

    IS2 = np.eye(nL * nR * 2, dtype=complex)
    GL = (k3(Lx, IR, s1) + k3(Ly, IR, s2) + k3(Lz, IR, s3) + 0.5 * IS2) / (j_L + 0.5)
    GR = (k3(IL, Rtx, s1) + k3(IL, Rty, s2) + k3(IL, Rtz, s3) + 0.5 * IS2) / (j_R + 0.5)
    D_S2 = (j_L + 0.5) * (GL + GR)
    gamma_S2 = 0.5 * (GL - GR)

    rng = np.random.default_rng(17)
    Z2, Z3 = np.zeros((2, 2), dtype=complex), np.zeros((3, 3), dtype=complex)

    def rand_AF_parts():
        lam = complex(rng.standard_normal(), rng.standard_normal())
        q0, q1, q2, q3 = rng.standard_normal(4)
        q_mat = np.array([[q0 + 1j * q3, q2 + 1j * q1], [-q2 + 1j * q1, q0 - 1j * q3]], dtype=complex)
        m_mat = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        return (
            rep_AF(lam, Z2, Z3),
            rep_AF(0.0, q_mat, Z3),
            rep_AF(0.0, Z2, m_mat),
        )

    def rand_mat(n):
        return rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))

    # (A1) Exhaustive test of ALL 2^3 = 8 assignments of (L, R) to (C, H, M_3(C)) under Order-Zero
    print("  (A1) Exhaustive Connes Order-Zero test across all 2^3 = 8 (L, R) assignments to (C, H, M_3(C)):")
    assign_results = []
    for sC in ["L", "R"]:
        for sH in ["L", "R"]:
            for sM in ["L", "R"]:
                max_o0_all = 0.0
                max_o0_quarks = 0.0
                P_quarks = np.kron(IS2, P_nc[1] + P_nc[2])
                for _ in range(4):
                    aC, aH, aM = rand_AF_parts()
                    bC, bH, bM = rand_AF_parts()
                    fL1, fL2 = k3(rand_mat(nL), IR, I2), k3(rand_mat(nL), IR, I2)
                    gR1, gR2 = k3(IL, rand_mat(nR), I2), k3(IL, rand_mat(nR), I2)
                    f_map = {"L": fL1, "R": gR1}
                    opp_map = {"L": gR2, "R": fL2}
                    A = np.kron(f_map[sC], aC) + np.kron(f_map[sH], aH) + np.kron(f_map[sM], aM)
                    Bopp = (
                        np.kron(opp_map[sC], C @ bC.T @ C)
                        + np.kron(opp_map[sH], C @ bH.T @ C)
                        + np.kron(opp_map[sM], C @ bM.T @ C)
                    )
                    C_ab = comm(A, Bopp)
                    max_o0_all = max(max_o0_all, float(np.max(np.abs(C_ab))))
                    max_o0_quarks = max(max_o0_quarks, float(np.max(np.abs(P_quarks @ C_ab @ P_quarks))))
                ok_all = max_o0_all < 1e-12
                assign_results.append({
                    "assignment": f"({sC},{sH},{sM})",
                    "order0_full": max_o0_all,
                    "order0_quarks_only": max_o0_quarks,
                    "passes_full": ok_all,
                })
                tag = "PASS" if ok_all else "FAIL"
                print(f"    (C={sC}, H={sH}, M3={sM}): ||[A, B^opp]|| full={max_o0_all:.2e}, quarks={max_o0_quarks:.2e} -> {tag}")

    passing_assigns = [r["assignment"] for r in assign_results if r["passes_full"]]
    assert passing_assigns == ["(L,L,L)", "(R,R,R)"]

    # (A2) Exact Connes First-Order Selection Rule on H(S^2_F) (x) Lambda*(C^5)
    H_vec = np.array([0.4 + 0.3j, 0.7 - 0.2j], dtype=complex)
    D_H = H_vec[0] * cd5[3] + np.conj(H_vec[0]) * c5[3] + H_vec[1] * cd5[4] + np.conj(H_vec[1]) * c5[4]
    up_step = P_nw[2] @ (H_vec[0] * cd5[3] + H_vec[1] * cd5[4]) @ P_nw[1]
    dn_step = P_nw[0] @ (np.conj(H_vec[0]) * c5[3] + np.conj(H_vec[1]) * c5[4]) @ P_nw[1]
    D_Hu_part = P_nc[1] @ up_step; D_Hu_part = D_Hu_part + D_Hu_part.conj().T
    D_Hd_part = P_nc[1] @ dn_step; D_Hd_part = D_Hd_part + D_Hd_part.conj().T
    D_Hu_anti = C @ D_Hu_part.conj() @ C
    D_Hd_anti = C @ D_Hd_part.conj() @ C
    D_Hnu_part = P_nc[3] @ up_step; D_Hnu_part = D_Hnu_part + D_Hnu_part.conj().T
    D_Hnu_anti = C @ D_Hnu_part.conj() @ C
    OM_ann = c5[0] @ c5[1] @ c5[2] @ c5[3] @ c5[4]
    OM_cre = OM_ann.conj().T

    BLu = expm(1.5 * (0.3 * Lx + 0.5 * Ly + 0.8 * Lz) / j_L)
    BLd = expm(1.2 * (-0.5 * Lx + 0.7 * Ly + 0.5 * Lz) / j_L)
    BRu = expm(1.5 * (-0.4 * Rtx + 0.6 * Rty + 0.7 * Rtz) / j_R)
    BRd = expm(1.2 * (0.6 * Rtx - 0.3 * Rty + 0.7 * Rtz) / j_R)
    LR_dot = (k3(Lx, Rtx, I2) + k3(Ly, Rty, I2) + k3(Lz, Rtz, I2)) / (j_L * j_R)

    pairs = []
    for _ in range(5):
        fL = k3(rand_mat(nL), IR, I2)
        gR = k3(IL, rand_mat(nR), I2)
        aC, aH, aM = rand_AF_parts()
        bC, bH, bM = rand_AF_parts()
        aF, bF = aC + aH + aM, bC + bH + bM
        pairs.append((np.kron(fL, aF), np.kron(gR, C @ bF.T @ C)))

    ord1_tests = [
        ("D_S2 (x) I_32 (exact fuzzy Dirac)", np.kron(D_S2, I32), True),
        ("I_S2 (x) D_H (flat universal Higgs)", np.kron(IS2, D_H), True),
        ("Quarks u/d: PART on L + ANTI on R",
         np.kron(k3(BLu, IR, I2), D_Hu_part) + np.kron(k3(BLd, IR, I2), D_Hd_part)
         + np.kron(k3(IL, BRu, I2), D_Hu_anti) + np.kron(k3(IL, BRd, I2), D_Hd_anti), True),
        ("Leptons nu: PART on L + ANTI on R",
         np.kron(k3(BLu, IR, I2), D_Hnu_part) + np.kron(k3(IL, BRu, I2), D_Hnu_anti), True),
        ("I_S2 (x) O_Maj (flat Majorana)", np.kron(IS2, O_Maj), True),
        ("O_Maj with L/R separated profiles",
         np.kron(k3(BLu, IR, I2), OM_ann) + np.kron(k3(IL, BRu, I2), OM_cre), True),
        ("EXCLUDED: PART on R (I_L (x) BRu) [Quarks]", np.kron(k3(IL, BRu, I2), D_Hu_part), False),
        ("EXCLUDED: ANTI on L (BLu (x) I_R) [Quarks]", np.kron(k3(BLu, IR, I2), D_Hu_anti), False),
        ("EXCLUDED: Factorized L x R in D_Y [Quarks]", np.kron(k3(BLu, BRu, I2), D_Hu_part), False),
        ("EXCLUDED: Non-sep L.R^T in D_Y [Quarks]", np.kron(LR_dot, D_Hu_part), False),
        ("EXCLUDED: Naive gamma_S2 (x) D_H at finite j_L", np.kron(gamma_S2, D_H), False),
        ("EXCLUDED: Factorized L x R in O_Maj", np.kron(k3(BLu, BRu, I2), O_Maj), False),
    ]
    print("\n  (A2) Exact Connes First-Order Selection Rule ||[[D, A], B^opp]||_max:")
    ord1_rows = []
    for label, D_op, expect_zero in ord1_tests:
        err = max(float(np.max(np.abs(comm(comm(D_op, A), Bopp)))) for A, Bopp in pairs)
        if expect_zero:
            assert err < 1e-12, f"Expected zero for {label}, got {err}"
        else:
            assert err > 1.0, f"Expected O(1+) violation for {label}, got {err}"
        ord1_rows.append({"operator": label, "max_violation": err, "allowed_by_order1": expect_zero})
        print(f"    {label:48s}: {err:.3e}  ({'ALLOWED' if expect_zero else 'EXCLUDED'})")

    # (A3) Connes s-wave inner fluctuations of Realization A (Order-One Left-only D_0)
    D0_up_part = P_nc[1] @ (P_nw[2] @ cd5[4] @ P_nw[1]); D0_up_part = D0_up_part + D0_up_part.conj().T
    D0_dn_part = P_nc[1] @ (P_nw[0] @ c5[4] @ P_nw[1]); D0_dn_part = D0_dn_part + D0_dn_part.conj().T
    D0_up_anti = C @ D0_up_part.conj() @ C
    D0_dn_anti = C @ D0_dn_part.conj() @ C
    D0_mechA = (
        np.kron(k3(BLu, IR, I2), D0_up_part) + np.kron(k3(BLd, IR, I2), D0_dn_part)
        + np.kron(k3(IL, BRu, I2), D0_up_anti) + np.kron(k3(IL, BRd, I2), D0_dn_anti)
    )
    P_part_big = np.kron(IS2, P_nc[1])
    fluct_swave = []
    for _ in range(30):
        aC, aH, aM = rand_AF_parts(); aF = aC + aH + aM
        bC, bH, bM = rand_AF_parts(); bF = bC + bH + bM
        A_s = np.kron(IS2, aF) @ comm(D0_mechA, np.kron(IS2, bF))
        Ah = P_part_big @ (A_s + A_s.conj().T) @ P_part_big
        fluct_swave.append(np.concatenate([Ah.real.ravel(), Ah.imag.ravel()]))
    sv_swave = np.linalg.svd(np.array(fluct_swave).T, compute_uv=False)
    dim_swave_higgs = int(np.sum(sv_swave > 1e-10))
    assert dim_swave_higgs == 4
    print(f"\n  (A3) Realization A s-wave inner fluctuations: exact real dim = {dim_swave_higgs} (single SM Higgs doublet)")

    # (A4) Exact pi_F vs pi_F^opp bimodule decomposition & Realization B color-gauge / J_{S^2} obstruction!
    a_probe = rep_AF(2.0 + 3.0j, np.array([[5 + 1j, 7 + 2j], [-7 + 2j, 5 - 1j]], dtype=complex),
                     np.array([[11, 13, 17], [19, 23, 29], [31, 37, 41]], dtype=complex))
    b_opp_probe = C @ a_probe.T @ C
    idx_qLu, idx_qLd = 0b10010, 0b10001
    idx_uR, idx_dR = 0b10011, 0b10000
    idx_uRc, idx_dRc = 0b01100, 0b01111
    # Verify ALL particle quarks (Q_L, u_R, d_R at nc=1) carry color M_3(C) on pi_F^opp (R)!
    assert abs(a_probe[idx_qLu, idx_qLu] - (5.0 + 1.0j)) < 1e-14 and abs(b_opp_probe[idx_qLu, idx_qLu] - 11.0) < 1e-14
    assert abs(a_probe[idx_uR, idx_uR] - (2.0 + 3.0j)) < 1e-14 and abs(b_opp_probe[idx_uR, idx_uR] - 11.0) < 1e-14
    assert abs(a_probe[idx_dR, idx_dR] - (2.0 - 3.0j)) < 1e-14 and abs(b_opp_probe[idx_dR, idx_dR] - 11.0) < 1e-14
    assert abs(a_probe[idx_uRc, idx_uRc] - 11.0) < 1e-14 and abs(b_opp_probe[idx_uRc, idx_uRc] - (2.0 + 3.0j)) < 1e-14
    assert abs(a_probe[idx_dRc, idx_dRc] - 11.0) < 1e-14 and abs(b_opp_probe[idx_dRc, idx_dRc] - (2.0 - 3.0j)) < 1e-14

    # Quantify the sharp Realization B color-gauge commutation obstruction on nc=1!
    # A local SU(3)_c gauge element on pi^opp(R): g_R in U(nR) inside A_R^opp tensored with color SU(3) on M_3(C)
    XR = (0.5 * Rtx - 0.7 * Rty + 0.3 * Rtz) / j_R
    gR_loc = expm(1j * XR)
    lam1 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=complex)
    b_color = rep_AF(0.0, Z2, expm(0.5j * lam1))
    G_color_opp = np.kron(k3(IL, gR_loc, I2), C @ b_color.T @ C)
    B_Ru_norm = BRu / float(np.max(np.linalg.eigvalsh(0.5 * (BRu + BRu.conj().T))))
    B_Ru_big = np.kron(k3(IL, B_Ru_norm, I2), I32)
    comm_BRu_gR_frob = float(np.linalg.norm(comm(BRu, gR_loc)))
    comm_BRu_gR_norm_op = float(np.linalg.norm(comm(B_Ru_norm, gR_loc), 2))
    comm_color_nc1 = P_part_big @ comm(B_Ru_big, G_color_opp) @ P_part_big
    comm_color_nc1_op = float(np.linalg.norm(comm_color_nc1, 2))
    comm_color_nc1_max = float(np.max(np.abs(comm_color_nc1)))

    # Also test same-factor non-commutativity when J_{S^2} maps Q_L (on A_L) onto A_R^opp alongside u_R^c, d_R^c:
    # Two non-collinear Hermitian boosts on the SAME factor A_R^opp fail to commute:
    BR_from_JQL = expm(1.5 * (0.3 * Rtx + 0.5 * Rty + 0.8 * Rtz) / j_R)
    BR_from_JQL /= float(np.max(np.linalg.eigvalsh(0.5 * (BR_from_JQL + BR_from_JQL.conj().T))))
    comm_Jswap_same_factor = float(np.linalg.norm(comm(BR_from_JQL, B_Ru_norm), 2))
    assert comm_BRu_gR_frob > 1.0 and comm_color_nc1_op > 0.1 and comm_Jswap_same_factor > 0.1

    print("  (A4) Realization B structural obstruction audit:")
    print(f"       On nc=1 particles (Q_L, u_R, d_R), color M_3(C) acts on pi_F^opp(R);")
    print(f"       placing B_{{R,u}} in A_R^opp violates local SU(3)_c gauge commutation:")
    print(f"         ||[B_{{R,u}}, g_R]||_F = {comm_BRu_gR_frob:.3f} (normalized ||.||_2 = {comm_BRu_gR_norm_op:.4f}),")
    print(f"         1152D quark particle sector ||[B_{{R,u}}, G_color^opp]||_2 = {comm_color_nc1_op:.4f} (max = {comm_color_nc1_max:.4f}),")
    print(f"         and Order-One violation for B_L (x) B_R in D_Y = {ord1_rows[8]['max_violation']:.1f}.")
    print(f"       Antiparticle escape (u_R^c, d_R^c at nc=2) also obstructed: J_{{S^2}} swaps L <-> R,")
    print(f"       placing J(Psi_{{Q_L}}) onto A_R^opp with ||[B_{{J Q_L}}, B_{{R,u}}]||_2 = {comm_Jswap_same_factor:.4f} != 0.")

    return {
        "order0_all8_assignments": assign_results,
        "order1_selection_rules": ord1_rows,
        "mechA_swave_higgs_real_dim": dim_swave_higgs,
        "realizationB_obstruction": {
            "comm_BRu_gR_frob_raw": comm_BRu_gR_frob,
            "comm_BRu_gR_op_norm": comm_BRu_gR_norm_op,
            "comm_color_nc1_op_norm": comm_color_nc1_op,
            "comm_color_nc1_max": comm_color_nc1_max,
            "order1_BLxBR_in_DY": ord1_rows[8]["max_violation"],
            "comm_Jswap_same_factor_op": comm_Jswap_same_factor,
        },
    }


def partB_perron_frobenius_coupled_LR():
    """
    Test Noncommutative Perron-Frobenius ground state on A_L (x) A_R^opp = M_{nL*nR}(C)
    at j_L = 1.0, j_R = 1.5 (nL = 3, nR = 4, N = 12, superoperator dim = 144).
    """
    print("\n=== PART B: Noncommutative Perron-Frobenius on Coupled A_L (x) A_R^opp (j_L=1, j_R=1.5) ===")
    j_L, j_R = 1.0, 1.5
    nL, nR = int(round(2 * j_L + 1)), int(round(2 * j_R + 1))
    N = nL * nR
    Lx, Ly, Lz = fsc.su2_reps(j_L)
    Rx, Ry, Rz = fsc.su2_reps(j_R)
    Rtx, Rty, Rtz = -Rx.T, -Ry.T, -Rz.T
    IL, IR, IN = np.eye(nL, dtype=complex), np.eye(nR, dtype=complex), np.eye(N, dtype=complex)

    def lmul(A): return np.kron(A, IN)
    def rmul(B): return np.kron(IN, B.T)
    def cop(A): return lmul(A) - rmul(A)

    gens_LR = [np.kron(L, IR) for L in (Lx, Ly, Lz)] + [np.kron(IL, R) for R in (Rtx, Rty, Rtz)]
    Delta_LR = sum(cop(G).conj().T @ cop(G) for G in gens_LR)
    assert np.linalg.norm(Delta_LR - Delta_LR.conj().T) < 1e-13

    rng = np.random.default_rng(101)

    def rand_real_pot(J_tuple, j_val):
        V = np.zeros_like(J_tuple[0])
        for _ in range(2):
            nv = rng.normal(0.0, 1.0, 3); nv /= np.linalg.norm(nv)
            eta = rng.uniform(1.0, 2.5)
            w = rng.uniform(-2.5, -0.8)
            V += w * expm((eta / j_val) * (nv[0] * J_tuple[0] + nv[1] * J_tuple[1] + nv[2] * J_tuple[2]))
        return 0.5 * (V + V.conj().T)

    VL = rand_real_pot((Lx, Ly, Lz), j_L)
    VR = rand_real_pot((Rtx, Rty, Rtz), j_R)
    V_sep = np.kron(VL, IR) + np.kron(IL, VR)
    V_int = sum(np.kron(La, Ra) for La, Ra in zip((Lx, Ly, Lz), (Rtx, Rty, Rtz))) / (j_L * j_R)

    pf_rows = []
    for eps_int in [0.0, 0.1, 0.5, 2.0]:
        V_tot = V_sep + eps_int * V_int
        H_op = Delta_LR + 0.5 * (lmul(V_tot) + rmul(V_tot))
        evals, evecs = np.linalg.eigh(H_op)
        gs = evecs[:, 0].reshape(N, N)
        gs_al = gs * np.exp(-1j * np.angle(np.trace(gs)))
        herm_err = float(np.linalg.norm(gs_al - gs_al.conj().T) / np.linalg.norm(gs_al))
        eigs_gs = np.linalg.eigvalsh(0.5 * (gs_al + gs_al.conj().T))
        gs_tens = gs_al.reshape(nL, nR, nL, nR).transpose(0, 2, 1, 3).reshape(nL * nL, nR * nR)
        schmidt = np.linalg.svd(gs_tens, compute_uv=False)
        schmidt_ratio = float(schmidt[1] / schmidt[0])
        assert herm_err < 1e-13 and eigs_gs[0] > 0.0
        if eps_int == 0.0:
            assert schmidt_ratio < 1e-13
        pf_rows.append({
            "eps_int": eps_int, "gap": float(evals[1] - evals[0]),
            "herm_err": herm_err, "min_eig": float(eigs_gs[0]),
            "schmidt_s2_over_s1": schmidt_ratio,
        })
        print(f"  eps_int={eps_int:4.1f}: gap={evals[1]-evals[0]:6.3f} | Herm err={herm_err:.2e} | "
              f"min_eig={eigs_gs[0]:+.3e} | Schmidt s2/s1={schmidt_ratio:.3e}")

    H_asym = Delta_LR + lmul(V_sep + 0.5 * V_int)
    _, evecs_a = np.linalg.eigh(H_asym)
    gs_a = evecs_a[:, 0].reshape(N, N)
    gs_a *= np.exp(-1j * np.angle(np.trace(gs_a)))
    asym_herm = float(np.linalg.norm(gs_a - gs_a.conj().T) / np.linalg.norm(gs_a))
    asym_det_ph = float(np.angle(np.linalg.det(gs_a)))
    print(f"  [Asym left-only V_LR] Herm err={asym_herm:.3e}, arg det={asym_det_ph:+.3e} rad (breaks Hermiticity)")
    return {"coupled_pf_rows": pf_rows, "asym_herm_err": asym_herm, "asym_det_phase": asym_det_ph}


def partC_adversarial_perturbations():
    """
    Adversarially inject cross-terms, same-factor bleed, higher multipoles,
    complex/magnetic phase twists, and spin-orbit perturbations into Realization B
    across eps in [1e-10, 1e-1] and j_L in {8, 16, 32, 64}.
    """
    print("\n=== PART C: Adversarial Perturbation Injection & Exact Induced |theta_bar| Scaling ===")
    eps_grid = [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1]
    j_grid = [8.0, 16.0, 32.0, 64.0]

    n_Q = np.array([0.0, 0.0, 1.0])
    n_u = np.array([0.45, 0.25, -0.85732141]); n_u /= np.linalg.norm(n_u)
    n_d = np.array([-0.55, 0.62, -0.55955339]); n_d /= np.linalg.norm(n_d)
    n_bleed_u = np.array([0.72, -0.48, 0.50119856]); n_bleed_u /= np.linalg.norm(n_bleed_u)
    n_bleed_Q = np.array([-0.38, -0.76, 0.52725705]); n_bleed_Q /= np.linalg.norm(n_bleed_Q)
    n_mag = np.array([0.61, -0.53, 0.58906706]); n_mag /= np.linalg.norm(n_mag)

    def eval_theta(psi_Q, psi_u, psi_d, inner3):
        GQ = inner3(psi_Q, psi_Q)
        Gu = inner3(psi_u, psi_u)
        Gd = inner3(psi_d, psi_d)
        Mu = inner3(psi_Q, psi_u)
        Md = inner3(psi_Q, psi_d)
        Yu = herm_inv_sqrt(GQ) @ Mu @ herm_inv_sqrt(Gu)
        Yd = herm_inv_sqrt(GQ) @ Md @ herm_inv_sqrt(Gd)
        return abs(float(np.angle(np.linalg.det(Yu) * np.linalg.det(Yd))))

    results_by_j = {}
    for j_L in j_grid:
        s = build_zero_modes_kz_exact(j_L, 3)
        Lx, Ly, Lz = s["L"]
        Rtx, Rty, Rtz = s["Rt"]
        IL, IR = s["IL"], s["IR"]
        Vg4 = s["Vg4"]
        apply_LR = s["apply_LR"]
        inner3 = s["inner3"]
        j_R = s["j_R"]

        def bL(eta, nv):
            M = expm((eta / j_L) * (nv[0] * Lx + nv[1] * Ly + nv[2] * Lz))
            return M / np.max(np.linalg.eigvalsh(0.5 * (M + M.conj().T)))

        def bR(eta, nv):
            M = expm((eta / j_R) * (nv[0] * Rtx + nv[1] * Rty + nv[2] * Rtz))
            return M / np.max(np.linalg.eigvalsh(0.5 * (M + M.conj().T)))

        BL = bL(4.0, n_Q)
        BRu = bR(4.0, n_u)
        BRd = bR(4.0, n_d)
        BL_bleed = bL(3.5, n_bleed_u)
        BR_bleed = bR(3.5, n_bleed_Q)

        psi_Q0 = apply_LR(BL, IR, Vg4)
        psi_u0 = apply_LR(IL, BRu, Vg4)
        psi_d0 = apply_LR(IL, BRd, Vg4)
        th_base = eval_theta(psi_Q0, psi_u0, psi_d0, inner3)
        assert th_base < 1e-13

        psi_u_bleed_term = apply_LR(BL_bleed, IR, Vg4)
        bleed_u_vals = {str(e): eval_theta(psi_Q0, psi_u0 + e * psi_u_bleed_term, psi_d0, inner3) for e in eps_grid}

        psi_Q_bleed_term = apply_LR(IL, BR_bleed, Vg4)
        bleed_Q_vals = {str(e): eval_theta(psi_Q0 + e * psi_Q_bleed_term, psi_u0, psi_d0, inner3) for e in eps_grid}

        LR_Vg = s["apply_LdotR"](Vg4)
        GQ0, Gu0, Gd0 = inner3(psi_Q0, psi_Q0), inner3(psi_u0, psi_u0), inner3(psi_d0, psi_d0)
        Mu0, Md0 = inner3(psi_Q0, psi_u0), inner3(psi_Q0, psi_d0)
        M_LR_cross = inner3(Vg4, LR_Vg)
        Yu_k = herm_inv_sqrt(GQ0) @ (Mu0 + 0.05 * M_LR_cross) @ herm_inv_sqrt(Gu0)
        Yd_k = herm_inv_sqrt(GQ0) @ Md0 @ herm_inv_sqrt(Gd0)
        th_LR_kernel = abs(float(np.angle(np.linalg.det(Yu_k) * np.linalg.det(Yd_k))))
        assert th_LR_kernel < 1e-13

        th_iso_LR_wf = eval_theta(psi_Q0, psi_u0 + 0.05 * LR_Vg, psi_d0, inner3)
        LdotS_Vg = s["apply_LdotSigma"](Vg4)
        th_iso_LS_wf = eval_theta(psi_Q0, psi_u0 + 0.05 * LdotS_Vg, psi_d0, inner3)
        assert th_iso_LR_wf < 1e-13 and th_iso_LS_wf < 1e-13

        aniso_LR_Vg = s["apply_aniso_LR"](n_bleed_u, n_mag, Vg4)
        aniso_LR_wf_vals = {str(e): eval_theta(psi_Q0, psi_u0 + e * aniso_LR_Vg, psi_d0, inner3) for e in eps_grid}

        Q2_L = ((0.6 * Lx + 0.8 * Ly) @ (0.6 * Lx + 0.8 * Ly)) / (j_L ** 2)
        Q2_R = ((0.7 * Rtx - 0.7 * Rtz) @ (0.7 * Rtx - 0.7 * Rtz)) / (j_R ** 2)
        O3_R = (Rtx @ Rty @ Rtz + Rtz @ Rty @ Rtx) / (j_R ** 3)
        H_L_mp = (4.0 / j_L) * (n_Q[0] * Lx + n_Q[1] * Ly + n_Q[2] * Lz) + 0.8 * Q2_L
        H_Ru_mp = (4.0 / j_R) * (n_u[0] * Rtx + n_u[1] * Rty + n_u[2] * Rtz) + 0.8 * Q2_R + 0.6 * O3_R
        BL_mp = expm(H_L_mp)
        BL_mp /= np.max(np.linalg.eigvalsh(0.5 * (BL_mp + BL_mp.conj().T)))
        BRu_mp = expm(H_Ru_mp)
        BRu_mp /= np.max(np.linalg.eigvalsh(0.5 * (BRu_mp + BRu_mp.conj().T)))
        assert np.linalg.eigvalsh(0.5 * (BL_mp + BL_mp.conj().T))[0] > 0.0
        assert np.linalg.eigvalsh(0.5 * (BRu_mp + BRu_mp.conj().T))[0] > 0.0
        th_multipole = eval_theta(apply_LR(BL_mp, IR, Vg4), apply_LR(IL, BRu_mp, Vg4), psi_d0, inner3)
        assert th_multipole < 1e-13

        mag_gen = (n_mag[0] * Rtx + n_mag[1] * Rty + n_mag[2] * Rtz) / j_R
        mag_vals = {}
        for e in eps_grid:
            BRu_mag = expm(1j * e * mag_gen) @ BRu
            mag_vals[str(e)] = eval_theta(psi_Q0, apply_LR(IL, BRu_mag, Vg4), psi_d0, inner3)

        aniso_LS_Vg = s["apply_aniso_Lsigma"](n_bleed_u, n_mag, Vg4)
        aniso_so_vals = {str(e): eval_theta(psi_Q0, psi_u0 + e * aniso_LS_Vg, psi_d0, inner3) for e in eps_grid}

        results_by_j[str(int(j_L))] = {
            "baseline_theta": th_base,
            "bleed_uR_to_L": bleed_u_vals,
            "bleed_QL_to_R": bleed_Q_vals,
            "LR_cross_in_kernel_eps0p05": th_LR_kernel,
            "isotropic_LR_casimir_wf_eps0p05": th_iso_LR_wf,
            "isotropic_Lsigma_casimir_wf_eps0p05": th_iso_LS_wf,
            "aniso_LR_cross_in_wavefunc": aniso_LR_wf_vals,
            "higher_multipole_hermitian_ell2_ell3": th_multipole,
            "magnetic_phase_twist_uR": mag_vals,
            "aniso_spin_orbit_in_wavefunc": aniso_so_vals,
        }

    print("  1) Symmetry-protected perturbations (ALL yield exact zero |theta_bar| ~ 1e-15 rad):")
    for j_str in ["8", "16", "32", "64"]:
        r = results_by_j[j_str]
        print(f"     j_L={int(j_str):2d}: base={r['baseline_theta']:.2e} | LR_kernel={r['LR_cross_in_kernel_eps0p05']:.2e} | "
              f"iso L.R^T={r['isotropic_LR_casimir_wf_eps0p05']:.2e} | iso L.sig={r['isotropic_Lsigma_casimir_wf_eps0p05']:.2e} | "
              f"real ell=2,3={r['higher_multipole_hermitian_ell2_ell3']:.2e}")

    def fit_scaling(key_name):
        r32 = results_by_j["32"][key_name]
        p_eps = math.log(r32["0.0001"] / r32["1e-06"]) / math.log(100.0)
        q_j = -math.log(results_by_j["64"][key_name]["0.0001"] / results_by_j["16"][key_name]["0.0001"]) / math.log(4.0)
        c64 = results_by_j["64"][key_name]["0.0001"] / (1e-4 ** p_eps)
        eps_max_64 = (1e-10 / c64) ** (1.0 / p_eps) if c64 > 0 else float("inf")
        return p_eps, q_j, results_by_j["8"][key_name]["0.0001"], results_by_j["64"][key_name]["0.0001"], eps_max_64

    print("\n  2) Adversarial perturbations breaking |theta_bar| = 0 (at eps = 1e-4, scaling ~ eps^p * j_L^-q):")
    scaling_summary = {}
    for key, label in [
        ("bleed_uR_to_L", "Same-factor bleed (u_R -> L)"),
        ("bleed_QL_to_R", "Same-factor bleed (Q_L -> R)"),
        ("aniso_LR_cross_in_wavefunc", "Anisotropic (a.L)(b.R^T) in wavefunction"),
        ("magnetic_phase_twist_uR", "Internal magnetic twist exp(i eps m.R^T/j)"),
        ("aniso_spin_orbit_in_wavefunc", "Anisotropic (a.L)(b.sigma) in wavefunction"),
    ]:
        p_eps, q_j, th8, th64, eps_max_64 = fit_scaling(key)
        eps_j220_linear = (eps_max_64 / 64.0) * 220.0 if q_j > 0.5 else eps_max_64
        scaling_summary[key] = {
            "p_eps": p_eps, "q_jL": q_j,
            "theta_j8_eps1e-4": th8, "theta_j64_eps1e-4": th64,
            "eps_max_for_1e-10_at_j64": eps_max_64,
            "eps_over_jL_bound_at_j64": eps_max_64 / 64.0,
            "eps_max_scaled_j220": eps_j220_linear,
        }
        print(f"     {label:42s}: |th|(j=8)={th8:.2e}, |th|(j=64)={th64:.2e} | "
              f"eps^{p_eps:.2f} * j_L^-{q_j:.2f} | bound eps < {eps_max_64:.2e} (j=64; j=220 -> {eps_j220_linear:.2e})")

    return {"by_jL": results_by_j, "scaling_summary": scaling_summary}


def main():
    rA = partA_connes_order0_order1_and_inner_fluct()
    rB = partB_perron_frobenius_coupled_LR()
    rC = partC_adversarial_perturbations()

    out_path = OUT_DIR / "02_dynamical_lr_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "partA_connes_order0_order1": rA,
            "partB_coupled_perron_frobenius": rB,
            "partC_adversarial_perturbations": rC,
        }, f, indent=2)
    print(f"\nSaved verified results -> {out_path}")


if __name__ == "__main__":
    main()
