#!/usr/bin/env python3
"""End-to-end verification and figure runner for the three companion papers.

Usage:
    python3 run_all.py --flagship1   # Run pure-gravity suite + figures
    python3 run_all.py --flagship2   # Run Standard Model suite + figures
    python3 run_all.py --cosmic      # Run Cosmic History suite + figures
    python3 run_all.py --all         # Run all three suites + all figures
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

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
    parser.add_argument("--flagship1", action="store_true", help="Run Causal Quantum Gravity suite")
    parser.add_argument("--flagship2", action="store_true", help="Run Standard Model suite")
    parser.add_argument("--cosmic", action="store_true", help="Run Cosmic History suite")
    parser.add_argument("--all", action="store_true", help="Run all three suites")
    args = parser.parse_args()

    if not (args.flagship1 or args.flagship2 or args.cosmic or args.all):
        args.all = True

    if args.all or args.flagship1:
        run_suite("Paper 1 (Gravity): Causal Quantum Gravity", "flagship1_quantum_gravity", FLAGSHIP1_SCRIPTS)
    if args.all or args.flagship2:
        run_suite("Paper 2 (SM): Standard Model from Causal Spacetime Geometry", "flagship2_standard_model", FLAGSHIP2_SCRIPTS)
    if args.all or args.cosmic:
        run_suite("Paper 3 (Cosmology): Cosmic History from Causal Quantum Gravity", "paper3_cosmic_history", COSMIC_SCRIPTS)


if __name__ == "__main__":
    main()
