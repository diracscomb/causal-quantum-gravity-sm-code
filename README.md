# Causal Quantum Gravity & Standard Model Geometry

Self-contained standalone preprint drafts, pure-NumPy/SciPy verification scripts, Computer Modern vector figure generators, and a browser-based 3D visualizer for discrete four-dimensional quantum gravity, finite noncommutative geometry on an oriented 4-simplex, positive-definite Yukawa Strong CP protection, and Higgs-stability-locked singlet Majoron dark matter and leptogenesis.

- **Published Preprint:** [arXiv:2612.16548](https://arxiv.org/abs/2612.16548) (*Fundamental Limits and Calibration-Free Spacetime Geometry of Gravitating Quantum Clocks*)
- **Interactive 3D Visualizer:** [Launch in Browser](https://diracscomb.github.io/causal-quantum-gravity-sm-code/) (runs locally in JavaScript, no install; source in [`docs/index.html`](docs/index.html))

---

## Standalone Preprints & Verification Code

Each standalone manuscript below is self-contained, targets a single specialist subfield, states its open boundaries upfront, and reproduces every theorem, table, and figure from a single script under `python3 -W error`.

| Paper | Title & Scope | Links |
| :--- | :--- | :--- |
| **Preprint** | *Fundamental Limits and Calibration-Free Spacetime Geometry of Gravitating Quantum Clocks* (operational gravitational clock bounds and relational geometry) | [arXiv:2612.16548](https://arxiv.org/abs/2612.16548) |
| **S1** *(Preprint Draft)* | *Finite Spectral Triples and Chiral Gauge Breaking on an Oriented 4-Simplex* (`hep-th` / `math-ph`, 12 pp.): $2 \to 3$ hypercharge identity $E_{\mathrm{tr}} = -\frac{12}{5}Y$, optimal $\llbracket 10, 4, 2 \rrbracket$ chiral generation code, KO-dimension 6 spectral triple with single-Higgs selection, glued-cell $\mathbb{Z}_2$ flux breaking without an adjoint scalar, parallelogram-law `8:7:5` gauge weights inside Hermitian $\mathfrak{su}(5)$, and an undirected-weight obstruction at $M_P$. | [PDF (Preprint Draft)](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/S1_Finite_Spectral_Triples_Oriented_4Simplex.pdf) \| [`verify_k5_spectral_triple.py`](standalone/01_oriented_simplex_spectral_triple/anc/verify_k5_spectral_triple.py) |
| **S3** *(Preprint Draft)* | *Volume-Driven Ferromagnetic Alignment and Graviton Mass Suppression in Spin-1/2 Causal 4-Simplex Models* (`gr-qc` / `hep-th`, 13 pp.): first-order volume-driven alignment of minimal $j = 1/2$ bundles ($N_* = 99$), forward causal orientation projection ($|C_-/C_+| \le 4.8 \times 10^{-6}$), $10^{13}$ to $10^{14}\times$ graviton-mass suppression via dynamical interior intertwiners ($\gamma$-independent), and $O(a^2)$ variational 4D Regge convergence. | [PDF (Preprint Draft)](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/S3_SpinHalf_Causal_4Simplex_Gravity.pdf) \| [`verify_jhalf_spinfoam.py`](standalone/03_jhalf_causal_spinfoam/anc/verify_jhalf_spinfoam.py) |
| **S2** *(Preprint Draft)* | *Strong CP Protection with Order-One CKM Violation from Positive-Definite SU(2) Lindblad Yukawa Operators* (`hep-ph` / `math-ph`, 13 pp.): positivity-improving $\mathrm{SU}(2)$ Lindblad heat semigroup locking $\bar{\theta}_q = 0$ (eliminating the $\bar{\theta}_q = \pi$ branch), universal single-axis mass-ratio floors, 9-parameter PDG 2024 quark/CKM fit within `1.96%`, perturbation breaking thresholds, and two-loop SM + Type-I seesaw RGE stability. | [PDF (Preprint Draft)](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/S2_Lindblad_Strong_CP_Protection.pdf) \| [`verify_lindblad_strong_cp.py`](standalone/02_lindblad_strong_cp/anc/verify_lindblad_strong_cp.py) |
| **S4** *(Preprint Draft)* | *Higgs-Stability-Locked Singlet Majoron Dark Matter, Backreacted Euclidean Wormholes, and Thermal Leptogenesis* (`hep-ph` / `astro-ph.CO`, 17 pp.): PDG 2024 two-threshold Higgs stability at $f_\sigma \simeq 1.24 \times 10^{14}\,\mathrm{GeV}$, RG-improved backreacted Euclidean wormholes ($n = 1$ to $25$) with self-consistent $\cos(n\theta)$ misalignment ($n_* = 14$ to $16$, $r < 8.8 \times 10^{-13}$), full Breit-Wigner $\Delta N_{\mathrm{eff}} = 0.0268$ thermalization, and coupled two-flavor Boltzmann leptogenesis with $C^\ell + C^H$ spectator washout. | [PDF (Preprint Draft)](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/S4_Majoron_Wormhole_Leptogenesis.pdf) \| [`verify_majoron_wormhole_leptogenesis.py`](standalone/04_majoron_wormhole_leptogenesis/anc/verify_majoron_wormhole_leptogenesis.py) |

---

## Reproducing Benchmarks and Figures

Requires Python 3.9+ with `numpy`, `scipy`, and `matplotlib` (plus a C compiler for the optional 4D triangulation benchmark in `paper5_minimal_ribbon_continuum/`).

```bash
pip install -r requirements.txt

# Run all four standalone preprint verification suites and regenerate their figures
python3 run_all.py --standalone

# Or run an individual standalone suite
python3 run_all.py --s1          # S1: Oriented 4-Simplex Spectral Triple
python3 run_all.py --s3          # S3: Spin-1/2 Causal 4-Simplex Gravity
python3 run_all.py --s2          # S2: Lindblad Strong CP Protection
python3 run_all.py --s4          # S4: Majoron Dark Matter, Wormholes & Leptogenesis

# Additional numerical suites in this repository
python3 run_all.py --flagship1   # Gravity & 4-Simplex Geometry
python3 run_all.py --flagship2   # 4-Simplex Standard Model Algebra
python3 run_all.py --cosmic      # Cosmology, Majoron & Leptogenesis
python3 run_all.py --paper4      # Strong CP & Fuzzy 2-Sphere Yukawas
python3 run_all.py --paper5      # Minimal-Spin 4D Continuum
```

Every verification and plotting script is self-contained, exits with zero warnings under `python3 -W error`, saves JSON result logs in its `anc/` directory, and regenerates Computer Modern vector PDF figures in `figures/`.

---

## Interactive 3D Browser Visualizer

The client-side visualizer at **[diracscomb.github.io/causal-quantum-gravity-sm-code](https://diracscomb.github.io/causal-quantum-gravity-sm-code/)** (`docs/index.html`) provides interactive numerical sandboxes across six tabs:

- **Start Here:** Guided walkthrough from a single quantum 2-sphere (rank `2` to `10`) to closed tetrahedra, face-locked links, 3D dual networks, the $2 \to 3$ Standard Model split, and horizon/Majoron dynamics.
- **Ribbon Space:** 35-node 3D network (`14/14` interior 4-valent junctions closed), 59 framed links, and 25 independent loops, with $720^\circ$ spin-$1/2$ twists, singlet entanglement (`Corr = -1.00`), transverse electromagnetic waves, and quadrupole gravitational strain.
- **4D: SM -> Einstein:** Three interactive panels covering the $2 \to 3$ gauge split (live boost decomposition and electroweak breaking), causal gluing with live face-closure residuals, and a 2D conical-deficit Regge analog ($N = 1$ to $N \ge 100$) paired with a live 4D Schlafli identity check.
- **Spin & Charges:** Single-junction comparison of Spin `0`, Spin `1/2` ($720^\circ$ untangling), Spin `1` (transverse wave triad), and Spin `2` (area-preserving quadrupole strain), plus a 2D topological charge sandbox and a live 3-generation fuzzy-sphere neutrino seesaw solver.
- **Fields & Double Slit:** Discrete 3D gravity and shortest-path lensing across 59 to 4,225 links, a 2D wave double-slit simulator (measurement and gravitational fringe shift), and a discrete Maxwell lab (Gauss solver, Lorentz orbits, magnetic flux loops, and radiation).
- **Cosmic History:** Quantum-bounce trajectories (radiation, scalar clock, or matter) compared against classical collapse, plus a Majoron dark matter oscillator inside a finite cosmic horizon.

---

## Repository Script Reference

<details>
<summary><strong>Standalone Preprint Scripts (<code>standalone/</code>)</strong></summary>

### S1: `standalone/01_oriented_simplex_spectral_triple/anc/`
| Script | What It Computes |
| :--- | :--- |
| `verify_k5_spectral_triple.py` | $E_{\mathrm{tr}} = -\frac{12}{5}Y$, $\mathbb{Z}_6$ global quotient, $\min\mathrm{Tr}(\Phi^4)=7/30$, $\llbracket 10, 4, 2 \rrbracket$ code & vertex equivalence, KO-dim 6 spectral triple, color-triplet exclusion, glued $\mathcal{C}_0 \mid \mathcal{C}_7$ breaking, parallelogram-law `8:7:5` unification, undirected-weight obstruction, and two-loop PDG 2024 inversion |
| `make_figures.py` | Generates `fig1` and `fig2` in `standalone/01_oriented_simplex_spectral_triple/figures/` |

### S3: `standalone/03_jhalf_causal_spinfoam/anc/`
| Script | What It Computes |
| :--- | :--- |
| `verify_jhalf_spinfoam.py` | Schur-Weyl ($N \le 32$) and coherent Livine-Speziale ($N \le 128$) volume-driven alignment, 21D Lorentzian boost saddle suppression, $4 \to 2$ and $5 \to 1$ dynamical intertwiner graviton-mass suppression at $\gamma_0$ and $\gamma_M$, and $O(a^2)$ Schwarzschild and Euclidean Kuhn $T^4$ Regge checks |
| `make_figures.py` | Generates `fig1` to `fig3` in `standalone/03_jhalf_causal_spinfoam/figures/` |

### S2: `standalone/02_lindblad_strong_cp/anc/`
| Script | What It Computes |
| :--- | :--- |
| `verify_lindblad_strong_cp.py` | Positivity-improving $\mathrm{SU}(2)$ Lindblad semigroup, 768D unitary spin-1/2 bath Lamb-shift cancellation, single-axis mass-ratio bounds, 9-parameter PDG 2024 quark/CKM fit, perturbation breaking thresholds, two-loop SM + Type-I seesaw RGE stability, and basis-invariant NDA phase-leakage estimates |
| `make_figures.py` | Generates `fig1` to `fig3` in `standalone/02_lindblad_strong_cp/figures/` |

### S4: `standalone/04_majoron_wormhole_leptogenesis/anc/`
| Script | What It Computes |
| :--- | :--- |
| `verify_majoron_wormhole_leptogenesis.py` | Two-loop SM + one-loop complex-singlet PDG 2024 RGEs, RG-improved backreacted Euclidean wormhole BVPs ($n = 1$ to $25$), self-consistent $\cos(n\theta)$ misalignment, full Breit-Wigner $HH^* \leftrightarrow \rho_\sigma \leftrightarrow JJ$ thermalization, and coupled two-flavor Casas-Ibarra Boltzmann leptogenesis with $C^\ell + C^H$ spectator washout |
| `make_figures.py` | Generates `fig1` to `fig3` in `standalone/04_majoron_wormhole_leptogenesis/figures/` |

</details>

<details>
<summary><strong>Extended Numerical Exploration Suites</strong></summary>

- `flagship1_quantum_gravity/anc/`: Horizon area matching, quantum tetrahedra, causal projection, single-simplex graviton, and condensate bounce (`7` scripts).
- `flagship2_standard_model/anc/`: $K_5$ algebra, $2 \to 3$ hypercharge split, 4D Hodge bound, $12^4$ lattice Proca propagator, spectral Higgs, and $q = 3$ fuzzy 2-sphere (`8` scripts).
- `paper3_cosmic_history/anc/`: Proper-4-volume radiation bounce, complex-$\sigma$ Majoron RGEs and radial-backreacted Euclidean wormhole ODEs, and two-flavor Boltzmann leptogenesis (`4` scripts).
- `paper4_strong_cp/anc/`: Shared-edge $\theta_{\mathrm{bare}} = 0$ across 50 deformed 4-simplices, Yukawa locality classification, and two-loop leptogenesis running (`6` scripts).
- `paper5_minimal_ribbon_continuum/anc/`: Standalone C99 4D $S^3 \times S^1$ triangulation Monte Carlo engine (`cdt_s3_100k.c`), minimal-$j$ horizon tiling, ferromagnetic bundling, Pachner/graviton masslessness, nonlinear 4D Regge gravity, and UV fixed-point audit (`9` scripts).

</details>

---

## Contact & License

- **Author:** Dillon Berger (New York, NY, USA; Ph.D., University of California, Irvine)
- **Email:** [dillonberger9@gmail.com](mailto:dillonberger9@gmail.com)
- **Issues & Discussion:** [GitHub Issues](https://github.com/diracscomb/causal-quantum-gravity-sm-code/issues)
- **License:** MIT License (see [`LICENSE`](LICENSE))
