# Causal Quantum Gravity & Standard Model Geometry

How much of four-dimensional gravity and particle physics grows out of discrete geometry, open-system heat diffusion, and one high-scale scalar threshold? This repository collects four standalone preprint drafts, their self-contained NumPy/SciPy verification scripts, Computer Modern vector figure generators, and a browser-based 3D visualizer exploring those mechanisms one at a time. Each paper isolates a concrete physical picture: fermions and gauge symmetry emerging on the oriented boundary of a single 4-simplex, minimal spin-$1/2$ ribbons condensing into rigid classical faces, heat diffusion locking Strong CP to zero without erasing CKM mixing, and Higgs vacuum stability fixing a singlet Majoron dark-matter and leptogenesis scale.

- **Published Preprints:** [arXiv:2612.16548](https://arxiv.org/abs/2612.16548) (*Fundamental Limits and Calibration-Free Spacetime Geometry of Gravitating Quantum Clocks*, v3) | [10.5281/zenodo.25793075](https://doi.org/10.5281/zenodo.25793075) (*The Finite Lifetime of Gravitating Clocks in de Sitter Space*, v4)
- **Interactive 3D Visualizer:** [Launch in Browser](https://diracscomb.github.io/causal-quantum-gravity-sm-code/) (runs locally in JavaScript, no install; source in [`docs/index.html`](docs/index.html))

---

## Standalone Preprints & Verification Code

Each standalone manuscript below targets a single specialist subfield, states its open boundaries upfront, and reproduces every calculation, table, and figure from one self-contained script under `python3 -W error`.

| Paper | Title & Physical Picture | Links |
| :--- | :--- | :--- |
| **Preprint** | *Fundamental Limits and Calibration-Free Spacetime Geometry of Gravitating Quantum Clocks* (14 pp.; operational bounds on gravitating quantum clocks, two-shell Birkhoff shielding, calibration-free 4D geometry, and QFT modular cavities) | [arXiv:2612.16548](https://arxiv.org/abs/2612.16548) |
| **Preprint** | *The Finite Lifetime of Gravitating Clocks in de Sitter Space* (17 pp.; nested Birkhoff clock walls, thermal two-shell telegraph dephasing at $32\,L_{\mathrm{dS}} S_{\mathrm{dS}}^2 / \ln^2 S_{\mathrm{dS}}$, exact 3+1D digamma graviton phase shifts capping Hubble clocks at $10^{255.5}\,\mathrm{yr}$, and concave-horizon breakdown of factorized Type $\mathrm{II}_1$ observer algebras) | [10.5281/zenodo.25793075](https://doi.org/10.5281/zenodo.25793075) |
| **S1** *(Preprint Draft)* | *Standard Model Geometry on an Oriented 4-Simplex* (`hep-th` / `math-ph`, 11 pp.): Take a single 4-simplex where 2 past tetrahedra split into 3 future wedges around a shared spine. That $2 \to 3$ partition fixes the hypercharge ratio $E_{\mathrm{tr}} = -\frac{12}{5}Y$; five binary switches across the five tetrahedra (stabilized by 10 edge qubits into an optimal $\llbracket 10, 4, 2 \rrbracket$ code) carry one anomaly-free chiral generation; adding one parity qubit yields a KO-dimension 6 spectral triple that selects a single Higgs doublet; a discrete $\mathbb{Z}_2$ boundary twist across glued cells breaks $\mathrm{SU}(5) \to G_{\mathrm{SM}}$ without an adjoint Higgs; and cell averaging obeys a parallelogram law giving bare `8:7:5` weights inside Hermitian $\mathfrak{su}(5)$ while exposing an undirected-weight obstruction at $M_P$. | [PDF (Preprint Draft)](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/S1_Finite_Spectral_Triples_Oriented_4Simplex.pdf) \| [`verify_k5_spectral_triple.py`](standalone/01_oriented_simplex_spectral_triple/anc/verify_k5_spectral_triple.py) |
| **S3** *(Preprint Draft)* | *Classical Geometry and Massless Gravitons from Spin-1/2 4-Simplices* (`gr-qc` / `hep-th`, 15 pp.): Standard LQG horizon ensembles favor minimal spin-$1/2$ quantum ribbons whose uncorrelated arrows wander like a random walk. Turning on tetrahedral volume attraction ($-\lambda_V \hat{Q}^2 \propto -V^4$; first-order condensation turning on above $V^{4/3}$, including $V^2$) drives ferromagnetic alignment ($N_* = 99$, closed-form $\tilde{\lambda}_c \approx 432\ln 2$) that locks fuzzy ribbons into classical tetrahedral dihedrals; parameter-free forward projection isolates one Lorentzian Regge saddle (order-6 residual `9.23e-14`) and removes folded multi-simplex saddles; and a 3-line discrete Palatini-to-metric Schur-complement identity eliminates real damping masses on metric modes analytically ($7.4 \times 10^{12}$ to $1.7 \times 10^{14}\times$ suppression to roundoff on flat and curved complexes), restores four diffeomorphism zero modes, and recovers the $\gamma$-independent $1/L^2$ single-simplex graviton propagator. | [PDF (Preprint Draft)](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/S3_SpinHalf_Causal_4Simplex_Gravity.pdf) \| [`verify_jhalf_spinfoam.py`](standalone/03_jhalf_causal_spinfoam/anc/verify_jhalf_spinfoam.py) |
| **S2** *(Preprint Draft)* | *Strong CP and CKM Mixing from Lindblad Flavor Diffusion* (`hep-ph` / `math-ph`, 16 pp.): Across the entire flavor $\mathrm{SU}(2)$- and icosahedral $A_5$-covariant GKSL generator cone ($\frac{3}{5} \le \gamma_2/\gamma_1 \le 3$), heat diffusion on a sphere eliminates Hamiltonian Lamb drift, pulls both $Y_u$ and $Y_d$ into the open positive-definite cone ($\bar{\theta}_q = 0$, removing the $\bar{\theta}_q = \pi$ branch), and enforces a universal single-axis mass-ratio floor $R > 1/2$ unified with the $1/3$ and $1/4$ bounds through one spherical-variance identity (narrowing to $1/2 < R < 1$ on the dipole edge $\alpha = 3$). Three non-coplanar flavor axes keep $\det(i[Y_u Y_u^\dagger, Y_d Y_d^\dagger]) \neq 0$ for order-one CKM CP violation and fit all six quark masses and four PDG 2024 CKM observables within `1.22%` worst-case error (`1.88%` L2) using one 9-parameter shared-$\alpha$ benchmark ($c_u = 0$), paired with breaking thresholds and two-loop SM plus Type-I seesaw RG stability. | [PDF (Preprint Draft)](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/S2_Lindblad_Strong_CP_Protection.pdf) \| [`verify_lindblad_strong_cp.py`](standalone/02_lindblad_strong_cp/anc/verify_lindblad_strong_cp.py) |
| **S4** *(Preprint Draft)* | *Majoron Dark Matter and Leptogenesis from Higgs Vacuum Stability* (`hep-ph` / `astro-ph.CO`, 16 pp.): Stabilizing the PDG 2024 Higgs vacuum together with a self-consistent Type-I atmospheric seesaw pins one complex $\mathrm{U}(1)_{B-L}$ Majoron scale along Planck-scale criticality bands ($f_\sigma \simeq 0.5\text{ to }2.5 \times 10^{14}\,\mathrm{GeV}$). Backreacted RG-improved Euclidean wormholes carrying $n$ units of charge repeat $n$ times around the phase circle ($\cos(n\theta)$, $f_{\mathrm{eff}} = f_\sigma/n$) and obey a zero-parameter closed-form action formula matching all 75 RG BVPs within `0.06%` to `0.38%`, selecting $n_* = 14$ to $17$ with $r < 2.02 \times 10^{-12}$; resonant Breit-Wigner scattering opens a $\Delta N_{\mathrm{eff}} = 0.0268$ window below $m_{\rho_\sigma} \approx 1.6 \times 10^{14}\,\mathrm{GeV}$; and coupled two-flavor Boltzmann equations with $C^\ell + C^H$ spectator washout match NuFIT 6.0 and $\eta_B = +6.12 \times 10^{-10}$ in strong washout (`9.1%` and `11.6%` zero-to-thermal spreads) using zero high-scale CP phases (pure real-$R$ benchmarks `B1` and `B2`, including Dirac-CP-only). | [PDF (Preprint Draft)](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/S4_Majoron_Wormhole_Leptogenesis.pdf) \| [`verify_majoron_wormhole_leptogenesis.py`](standalone/04_majoron_wormhole_leptogenesis/anc/verify_majoron_wormhole_leptogenesis.py) |

---

## Reproducing Benchmarks and Figures

Requires Python 3.9+ with `numpy`, `scipy`, and `matplotlib` (plus a C compiler for the optional 4D triangulation benchmark in `paper5_minimal_ribbon_continuum/`).

```bash
pip install -r requirements.txt

# Run all four standalone preprint verification suites and regenerate their figures
python3 run_all.py --standalone

# Or run an individual standalone suite
python3 run_all.py --s1          # S1: Standard Model Geometry on an Oriented 4-Simplex
python3 run_all.py --s3          # S3: Classical Geometry and Massless Gravitons from Spin-1/2 4-Simplices
python3 run_all.py --s2          # S2: Strong CP and CKM Mixing from Lindblad Flavor Diffusion
python3 run_all.py --s4          # S4: Majoron Dark Matter and Leptogenesis from Higgs Vacuum Stability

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

The client-side visualizer at **[diracscomb.github.io/causal-quantum-gravity-sm-code](https://diracscomb.github.io/causal-quantum-gravity-sm-code/)** (`docs/index.html`) turns these discrete models into live interactive sandboxes across six tabs:

- **Start Here:** Guided walkthrough starting from one fuzzy spin-$1/2$ quantum 2-sphere (rank `2` to `10`), closing four spheres into a rigid tetrahedron, locking touching faces into framed ribbons, weaving a 3D dual network, splitting 2 past tetrahedra into 3 future wedges, and rolling a Majoron phase inside a finite cosmic horizon.
- **Ribbon Space:** An isotropic 35-node 3D network (`14/14` interior 4-valent junctions Minkowski-closed), 59 framed ribbons, and 25 independent loops, where $720^\circ$ node twists carry spin-$1/2$ matter, entangled pairs hold `Corr = -1.00` along flat Wilson chains, link phases carry transverse electromagnetic waves, and volume-preserving link strains carry quadrupole gravity.
- **4D: SM -> Einstein:** Three interactive panels covering the $2 \to 3$ Standard Model boundary split (with live boost decomposition and electroweak breaking), gravitational causal gluing with live face-closure residuals, and an exaggerated 2D paper-cone deficit analog ($N = 1$ to $N \ge 100$) paired with a live 4D Schlafli cancellation check.
- **Spin & Charges:** Single-junction view showing why spin is geometric (Spin `0` breathes equally along all 4 ribbons, Spin `1/2` twists and untangles at $720^\circ$, Spin `1` drives an $\mathbf{E} \perp \mathbf{B}$ triad, and Spin `2` stretches the ribbon web every $180^\circ$), plus a 2D Hairy Ball flux analogy and a live 3-generation fuzzy-sphere mass and Type-I seesaw lab.
- **Fields & Double Slit:** Shortest-time lensing across 59 to 4,225 disordered links as clocks slow near a draggable mass, a grid-free 2D double-slit wave simulator (with observer dephasing and gravitational fringe tilt), and a discrete Maxwell lab (Gauss solver, Lorentz orbits, magnetic loop holonomy, and dipole radiation).
- **Cosmic History:** Quantum-bounce trajectories driven by a minimal area floor (radiation, scalar clock, or matter) compared against singular classical collapse, plus a Klein-Gordon Majoron phase rolling into cold dark matter inside a finite cosmic horizon.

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
| `verify_jhalf_spinfoam.py` | Standard LQG horizon random-walk ensembles, closed-form Landau universality & Schur-Weyl ($N \le 32$) / Livine-Speziale ($N \le 128$) volume alignment, parameter-free 21D forward causal projection (order-6 `9.2e-14`), Discrete Palatini-to-Metric Schur-complement checks across flat & curved complexes, and algebraic 114D single-simplex $1/L^2$ graviton scaling |
| `make_figures.py` | Generates `fig1` and `fig2` in `standalone/03_jhalf_causal_spinfoam/figures/` |

### S2: `standalone/02_lindblad_strong_cp/anc/`
| Script | What It Computes |
| :--- | :--- |
| `verify_lindblad_strong_cp.py` | Universal $\mathrm{SU}(2)$ and finite $A_5$ GKSL generator cone ($\frac{3}{5} \le \alpha \le 3$), unified spherical-variance single-axis floor proofs (`1/4`, `1/3`, `1/2`), 9-parameter shared-$\alpha$ pure-single-axis-$Y_u$ PDG 2024 quark/CKM fit (`1.22%` worst-case error) & Pareto frontier, perturbation breaking thresholds, two-loop SM + Type-I seesaw RGE stability, and basis-invariant NDA phase-leakage estimates |
| `make_figures.py` | Generates `fig1` to `fig3` in `standalone/02_lindblad_strong_cp/figures/` |

### S4: `standalone/04_majoron_wormhole_leptogenesis/anc/`
| Script | What It Computes |
| :--- | :--- |
| `verify_majoron_wormhole_leptogenesis.py` | Self-consistent atmospheric-seesaw + Planck-criticality two-threshold PDG 2024 RGEs (`TZ`, `MPP`, `HP`), 75 RG-improved backreacted Euclidean wormhole BVPs + exact $V = 0$ checks + zero-parameter closed-form action formula, self-consistent $\cos(n\theta)$ misalignment, full Breit-Wigner $HH^* \leftrightarrow \rho_\sigma \leftrightarrow JJ$ thermalization, and coupled two-flavor pure real-$R$ leptogenesis (`B1`, `B2`) with $C^\ell + C^H$ spectator washout |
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

## AI-Assistance Statement

The author's core background is in theoretical high-energy physics. Large language model assistants (Google Gemini / Antigravity) were used during the preparation of these drafts and codebases to help bridge into adjacent mathematical-physics formalisms (finite noncommutative geometry, open-system Lindblad semigroups, and discrete spin-foam / Regge calculus), isolate each problem to its core ingredients, assist with algebraic derivations and Python verification scripts, and edit the LaTeX exposition. All mathematical statements, finite-dimensional proofs, numerical solutions, and scripts were reviewed by the author and can be checked from the texts and accompanying code.

---

## Contact & License

- **Author:** Dillon Berger (New York, NY, USA; Ph.D., University of California, Irvine)
- **ORCID:** [0009-0001-2513-7156](https://orcid.org/0009-0001-2513-7156)
- **Email:** [dillonberger9@gmail.com](mailto:dillonberger9@gmail.com)
- **Issues & Discussion:** [GitHub Issues](https://github.com/diracscomb/causal-quantum-gravity-sm-code/issues)
- **License:** MIT License (see [`LICENSE`](LICENSE))
