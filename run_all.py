#!/usr/bin/env python3
"""End-to-end verification and figure runner for standalone preprints and extended suites.

Usage:
    python3 run_all.py --standalone  # Run all standalone preprint suites (S1, S2, S3, S4)
    python3 run_all.py --s1          # Run S1 (Oriented 4-Simplex Spectral Triple)
    python3 run_all.py --s2          # Run S2 (Lindblad Strong CP Protection)
    python3 run_all.py --s3          # Run S3 (Spin-1/2 Causal 4-Simplex Gravity)
    python3 run_all.py --s4          # Run S4 (Majoron Dark Matter, Wormholes & Leptogenesis)
    python3 run_all.py --flagship1   # Run extended Gravity suite + figures
    python3 run_all.py --flagship2   # Run extended Standard Model suite + figures
    python3 run_all.py --cosmic      # Run extended Cosmology suite + figures
    python3 run_all.py --paper4      # Run extended Strong CP suite + figures
    python3 run_all.py --paper5      # Run extended 4D Continuum suite + figures
    python3 run_all.py --all         # Run all standalone and extended suites
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

S1_SCRIPTS = [
    "verify_k5_spectral_triple.py",
    "make_figures.py",
]

S2_SCRIPTS = [
    "verify_lindblad_strong_cp.py",
    "make_figures.py",
]

S3_SCRIPTS = [
    "verify_jhalf_spinfoam.py",
    "make_figures.py",
]

S4_SCRIPTS = [
    "verify_majoron_wormhole_leptogenesis.py",
    "make_figures.py",
]

FLAGSHIP1_SCRIPTS = [
    "immirzi_parameter_lock.py",
    "quantum_tetrahedron_and_bounce.py",
    "sphere_binding_and_3d_crystal.py",
    "lorentzian_twistor_vertex.py",
    "causal_orientation_projector.py",
    "graviton_propagator_and_uv.py",
    "make_figures.py",
]

FLAGSHIP2_SCRIPTS = [
    "simplex_algebra_and_anomalies.py",
    "causal_split_and_higgs.py",
    "gauge_running_and_obstructions.py",
    "hodge_star_and_lattice_proca.py",
    "quantized_areas_and_flavor.py",
    "connes_geometry_and_causal_weights.py",
    "spectral_higgs_and_generations.py",
    "make_figures.py",
]

COSMIC_SCRIPTS = [
    "covariant_bounce_and_dark_energy.py",
    "clock_dark_matter_and_remnants.py",
    "fuzzy_s2_boltzmann_leptogenesis.py",
    "make_figures.py",
]

PAPER4_SCRIPTS = [
    "01_core_theorems_strong_cp.py",
    "02_dynamical_lr_bimodule_separation.py",
    "03_leptogenesis_phase_leakage_2loop.py",
    "04_simplex_theta_and_bridge_protection.py",
    "make_figures.py",
]

PAPER5_SCRIPTS = [
    "01_minimal_jhalf_entropy_and_cdt.py",
    "02_jhalf_simplex_to_sm32_and_k5.py",
    "03_n_ribbon_bundling_crossover.py",
    "04_graviton_masslessness_and_pachner.py",
    "05_nonlinear_4d_gr_and_diffeos.py",
    "06_frg_fixed_point_spectral_and_k0_audit.py",
    "make_figures.py",
]


def run_suite(name, subdir, scripts):
    anc_dir = os.path.join(ROOT, subdir, "anc")
    print(f"=== Running {name} ({len(scripts)} scripts, -W error) ===")
    t_suite = time.time()
    for script in scripts:
        t0 = time.time()
        print(f"  -> {script} ... ", end="", flush=True)
        subprocess.run(
            [sys.executable, "-W", "error", script],
            cwd=anc_dir,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        print(f"PASS ({time.time() - t0:.2f}s)")
    print(f"=== {name} PASSED in {time.time() - t_suite:.2f}s ===\n")


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce all numerical benchmarks and figures under Python -W error."
    )
    parser.add_argument("--standalone", action="store_true", help="Run all standalone preprint suites (S1, S2, S3, S4)")
    parser.add_argument("--s1", action="store_true", help="Run S1 (Oriented 4-Simplex Spectral Triple) suite")
    parser.add_argument("--s2", action="store_true", help="Run S2 (Lindblad Strong CP Protection) suite")
    parser.add_argument("--s3", action="store_true", help="Run S3 (Spin-1/2 Causal 4-Simplex Gravity) suite")
    parser.add_argument("--s4", action="store_true", help="Run S4 (Majoron Dark Matter, Wormholes & Leptogenesis) suite")
    parser.add_argument("--flagship1", action="store_true", help="Run extended Gravity suite")
    parser.add_argument("--flagship2", action="store_true", help="Run extended Standard Model suite")
    parser.add_argument("--cosmic", action="store_true", help="Run extended Cosmology suite")
    parser.add_argument("--paper4", action="store_true", help="Run extended Strong CP suite")
    parser.add_argument("--paper5", action="store_true", help="Run extended 4D Continuum suite")
    parser.add_argument("--all", action="store_true", help="Run all standalone and extended suites")
    args = parser.parse_args()

    if not (
        args.standalone or args.s1 or args.s2 or args.s3 or args.s4
        or args.flagship1 or args.flagship2 or args.cosmic or args.paper4 or args.paper5 or args.all
    ):
        args.all = True

    if args.all or args.standalone or args.s1:
        run_suite("S1: Finite Spectral Triples on an Oriented 4-Simplex", "standalone/01_oriented_simplex_spectral_triple", S1_SCRIPTS)
    if args.all or args.standalone or args.s3:
        run_suite("S3: Spin-1/2 Causal 4-Simplex Gravity", "standalone/03_jhalf_causal_spinfoam", S3_SCRIPTS)
    if args.all or args.standalone or args.s2:
        run_suite("S2: Positive-Definite SU(2) Lindblad Strong CP", "standalone/02_lindblad_strong_cp", S2_SCRIPTS)
    if args.all or args.standalone or args.s4:
        run_suite("S4: Majoron Dark Matter, Wormholes & Leptogenesis", "standalone/04_majoron_wormhole_leptogenesis", S4_SCRIPTS)
    if args.all or args.flagship1:
        run_suite("Extended Gravity Suite", "flagship1_quantum_gravity", FLAGSHIP1_SCRIPTS)
    if args.all or args.flagship2:
        run_suite("Extended Standard Model Suite", "flagship2_standard_model", FLAGSHIP2_SCRIPTS)
    if args.all or args.cosmic:
        run_suite("Extended Cosmology Suite", "paper3_cosmic_history", COSMIC_SCRIPTS)
    if args.all or args.paper4:
        run_suite("Extended Strong CP Suite", "paper4_strong_cp", PAPER4_SCRIPTS)
    if args.all or args.paper5:
        run_suite("Extended 4D Continuum Suite", "paper5_minimal_ribbon_continuum", PAPER5_SCRIPTS)


if __name__ == "__main__":
    main()
