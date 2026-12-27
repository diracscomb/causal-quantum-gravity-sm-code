# Causal Quantum Gravity & Standard Model Geometry

Reproducible Python and C99 numerical suites, vector figure generators, manuscripts, and a browser-based 3D visualizer accompanying five studies on discrete four-dimensional quantum gravity and Standard Model structure. The models build spacetime from minimal spin-$1/2$ area quanta (1-bit quantum 2-spheres) glued into causal 4-simplices, testing how much of General Relativity, chiral gauge structure, Strong CP conservation, and early-universe cosmology follows from finite-dimensional geometry and where open dynamical questions remain.

- **Companion arXiv Preprint:** [arXiv:2612.16548](https://arxiv.org/abs/2612.16548) (*Fundamental Limits and Calibration-Free Spacetime Geometry of Gravitating Quantum Clocks*)
- **Interactive 3D Visualizer:** [Launch in Browser](https://diracscomb.github.io/causal-quantum-gravity-sm-code/) (runs locally in JavaScript, no install; source in [`docs/index.html`](docs/index.html))
- **Overview Guides:** [4-Page Technical Summary (PDF)](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/00_Trilogy_Cheat_Sheet.pdf) | [6-Page Visual Intuition Guide (PDF)](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/00_Visual_Intuition_Guide.pdf)

---

## Manuscripts

| Paper | Title & Focus | Links |
| :--- | :--- | :--- |
| **Paper 0** | *Fundamental Limits and Calibration-Free Spacetime Geometry of Gravitating Quantum Clocks* (operational gravitational clock bounds and relational geometry) | [arXiv:2612.16548](https://arxiv.org/abs/2612.16548) |
| **Paper 1** | *Causal Quantum Gravity from Quantum 2-Spheres* (quantum tetrahedra, causal Lorentzian gluing, single-simplex graviton propagator, condensate bounce) | [PDF](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/01_Causal_Quantum_Gravity.pdf) \| [Zenodo v2](https://zenodo.org/records/25296940) (`10.5281/zenodo.25296940`) |
| **Paper 2** | *The Standard Model from Causal Spacetime Geometry* (4-simplex gauge breaking, 16 chiral fermions, single Higgs, Planck coupling weights, 3 generations) | [PDF](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/02_Standard_Model_Geometry.pdf) \| [Zenodo v2](https://zenodo.org/records/25297128) (`10.5281/zenodo.25297128`) |
| **Paper 3** *(Working Draft)* | *Cosmic History from Causal Quantum Gravity* (radiation bounce, finite-horizon dark energy, Majoron dark matter, thermal leptogenesis) | [Draft PDF](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/03_Cosmic_History.pdf) \| [Zenodo v5](https://zenodo.org/records/25387718) (`10.5281/zenodo.25387718`) |
| **Paper 4** *(Working Draft)* | *Strong Charge-Parity Protection Without an Axion from Fuzzy 2-Sphere Spectral Geometry* (shared-edge bare $\theta = 0$, positive-definite Yukawas, two-loop running) | [Draft PDF](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/04_Strong_CP_Protection.pdf) \| [Zenodo v3](https://zenodo.org/records/25337530) (`10.5281/zenodo.25337530`) |
| **Paper 5** *(Working Draft)* | *Emergent Four-Dimensional General Relativity and Chiral Matter from Minimal $j = 1/2$ Causal Entanglement Ribbons* (minimal-spin triangulations, ferromagnetic alignment, massless graviton, nonlinear 4D Regge gravity) | [Draft PDF](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/05_Minimal_Ribbon_4D_Continuum.pdf) \| [Zenodo v2](https://zenodo.org/records/25310401) (`10.5281/zenodo.25310401`) |

---

## Main Results and Open Questions

Each manuscript separates algebraic and numerical results reproduced by the code in this repository from dynamical and continuum questions that remain open.

| Paper | Main Results | Open Questions |
| :--- | :--- | :--- |
| **1. Gravity** | Matching horizon entropy to 1-bit quantized area fixes the Immirzi parameter to $\gamma = \ln(2)/(2\pi) \approx 0.1103$. Four quantum 2-spheres bind into a rigid regular tetrahedron (`0` floppy modes); forward causal projection removes time-reversed folded saddles; a single-simplex calculation reproduces the $1/L^2$ linearized Einstein graviton propagator to $3.3 \times 10^{-10}$; a finite-horizon quantum-group cutoff caps a one-loop test integral logarithmically; a tetrahedron condensate replaces the classical singularity with a bounce. | Factor-of-order-unity shifts in $\gamma$ across area-spectrum conventions; full multi-simplex Lorentzian spin-foam integration and multi-point scattering; degenerate spike zero modes and multi-loop renormalization; deriving a clock-independent cosmological constant directly from the microscopic model. |
| **2. Matter** | The 10 shared faces of one oriented 4-simplex carry an $\mathfrak{su}(5)$ algebra, and a forward $2 \to 3$ split breaks it to $(\mathrm{SU}(3)_c \times \mathrm{SU}(2)_L \times \mathrm{U}(1)_Y)/\mathbb{Z}_6$ ($\tau_p \sim 10^{48}\,\mathrm{yr}$). The same geometry yields one anomaly-free 16-state chiral generation with a right-handed neutrino, selects one Higgs doublet while excluding proton-decay color triplets (bare spectral $m_H \approx 129$ to $144\,\mathrm{GeV}$), rules out symmetric undirected face weights analytically while chiral projection gives bare Planck coupling ratios $8:7:5$, and yields 3 generations from 3 flux units on an internal fuzzy 2-sphere. | Dynamical reason why the path integral selects 3 flux units and sets the internal sphere radius; deriving the gauge splitting, Higgs selection, and chiral projection from one microscopic 4-simplex action; electroweak hierarchy ($v / M_P$ against $M_R \sim 10^{14}\,\mathrm{GeV}$); fermion mass and mixing textures. |
| **3. Cosmos** | Weighting vacuum energy by physical 4-volume removes spurious clock-momentum scaling ($7.4 \times 10^{-15}$), allowing Standard Model radiation alone to bounce at $6.2$ to $7.1 \times 10^{18}\,\mathrm{GeV}$ at $\gamma = \ln(2)/(2\pi)$ ($4.0 \times 10^{18}\,\mathrm{GeV}$ at the standard loop-cosmology value), and maps $\Omega_\Lambda = 0.6847$ to a finite horizon count $N_{\mathrm{hor}} = 3.09 \times 10^{61}$. Making the heavy-neutrino scalar complex yields a singlet Majoron dark matter candidate ($f_\sigma = 1.225 \times 10^{14}\,\mathrm{GeV}$, $m_\theta = 4.05 \times 10^{-10}\,\mathrm{eV}$, tensor-to-scalar ratio $r < 1.7 \times 10^{-10}$, wormhole boundary action $S_{\mathrm{half}} = 194.4$ to $207.3$). Two-flavor thermal leptogenesis matches the baryon asymmetry ($\eta_B = +6.12 \times 10^{-10}$) and NuFIT 6.0 lepton mixing. | Dynamical origin of $N_{\mathrm{hor}} \sim 10^{61}$ and post-bounce inflation; discrete spin-foam suppression of small ($n = 3$ to $15$) Euclidean wormholes below the continuum saddle; unified origin of quark and lepton flavor structure. |
| **4. Strong CP** | Inside a single $2 \to 3$ 4-simplex, all three color faces share one central edge, forcing the bare QCD vacuum angle $\theta_{\mathrm{bare}} = 0$ ($\le 4.05 \times 10^{-13}$ across 50 deformed shapes) while glued simplices keep ordinary QCD instantons and real heavy-boson decoupling. A chiral symmetry excludes a second active Higgs doublet, and positive-definite quark Yukawa matrices from the internal fuzzy 2-sphere fit all 10 quark masses and CKM observables with $\bar{\theta}_q(M_Z) = -2.87 \times 10^{-17}\,\mathrm{rad}$ and zero two-loop drift through leptogenesis. | Explaining why the bare overall up/down Yukawa phase vanishes; proving from multi-simplex dynamics that Yukawa couplings stay local to single faces (avoiding $25^\circ$ to $55^\circ$ multi-face twist loops); non-local multi-simplex phases. |
| **5. 4D Limit** | Minimal $j = 1/2$ punctures match horizon entropy without overcounting and place pure-entropic 4D causal triangulations (up to `116k` simplices) in the de Sitter phase. On one $2 \to 3$ 4-simplex, six flat loop constraints isolate one 16-state chiral generation. The tetrahedral volume interaction drives a first-order ferromagnetic alignment of bundled spin-$1/2$ ribbons ($\tilde{\lambda}_c = 299.33$, sharpening face angles as $N^{-1/2}$). Letting interior tetrahedral shapes fluctuate suppresses the spurious graviton mass by $2.57 \times 10^{13}\times$, restores 4D coordinate invariance, and matches nonlinear Schwarzschild observables and cubic graviton vertices at $O(a^2)$. A functional renormalization-group fixed point bounds generations to $N_{\mathrm{gen}} \le 3$, matches $m_H = 125.2\,\mathrm{GeV}$, and places a Weyl pole at $1.62 \times 10^{18}\,\mathrm{GeV}$. | Larger-volume ($N_4 \ge 160\mathrm{k}$) 4D triangulation equilibration; deriving the bare volume coupling $\lambda_V$, spin structure, and bare gauge stiffness ($K_0 \approx 6.80$) from microscopic dynamics; one-loop face weights under triangulation refinement. |

---

## Reproducing Benchmarks and Figures

Requires Python 3.9+ with `numpy`, `scipy`, and `matplotlib`, plus a C compiler (`cc`/`clang`/`gcc`) for Paper 5's standalone C99 4D triangulation engine (`cdt_s3_100k.c`, compiled automatically on first run).

```bash
pip install -r requirements.txt

# Run an individual manuscript suite and regenerate its vector PDF figures
python3 run_all.py --flagship1   # Paper 1: Causal Quantum Gravity
python3 run_all.py --flagship2   # Paper 2: Standard Model Geometry
python3 run_all.py --cosmic      # Paper 3: Cosmic History (~11s)
python3 run_all.py --paper4      # Paper 4: Strong CP Protection
python3 run_all.py --paper5      # Paper 5: Minimal Ribbon 4D Continuum

# Run all five suites end-to-end
python3 run_all.py --all
```

Every verification and plotting script is self-contained, runs under `python3 -W error`, saves JSON result logs in its `anc/` directory, and regenerates the Computer Modern vector PDF figures in `figures/`.

---

## Interactive 3D Browser Visualizer

The client-side visualizer at **[diracscomb.github.io/causal-quantum-gravity-sm-code](https://diracscomb.github.io/causal-quantum-gravity-sm-code/)** (`docs/index.html`) provides interactive numerical sandboxes across six tabs:

- **Start Here:** Guided walkthrough from a single quantum 2-sphere (rank `2` to `10`) to closed tetrahedra, face-locked links, 3D dual networks, the $2 \to 3$ Standard Model split, and cosmic density fractions.
- **Ribbon Space:** 35-node 3D network (`14/14` interior 4-valent junctions closed), 59 framed links, and 25 independent loops, with $720^\circ$ spin-$1/2$ twists, singlet entanglement (`Corr = -1.00`), transverse electromagnetic waves, and quadrupole gravitational strain.
- **4D: SM -> Einstein:** Three interactive panels covering the $2 \to 3$ gauge split (live boost decomposition and electroweak breaking), causal gluing with live face-closure residuals, and a 2D conical-deficit Regge analog ($N = 1$ to $N \ge 100$) paired with a live 4D Schlafli identity check.
- **Spin & Charges:** Single-junction comparison of Spin `0`, Spin `1/2` ($720^\circ$ untangling), Spin `1` (transverse wave triad), and Spin `2` (area-preserving quadrupole strain), plus a 2D topological charge sandbox and a live 3-generation fuzzy-sphere neutrino seesaw solver.
- **Fields & Double Slit:** Discrete 3D gravity and shortest-path lensing across 59 to 4,225 links, a 2D wave double-slit simulator (measurement and gravitational fringe shift), and a discrete Maxwell lab (Gauss solver, Lorentz orbits, magnetic flux loops, and radiation).
- **Cosmic History:** Quantum-bounce trajectories (radiation, scalar clock, or matter) compared against classical collapse, plus a Majoron dark matter oscillator inside a finite cosmic horizon.

---

## Script Reference

<details>
<summary><strong>Full File Manifest (Papers 1 to 5)</strong></summary>

### Paper 1: `flagship1_quantum_gravity/anc/`
| Script | What It Computes |
| :--- | :--- |
| `immirzi_parameter_lock.py` | 1-bit horizon area matching and $\gamma = \ln(2)/(2\pi)$ |
| `quantum_tetrahedron_and_bounce.py` | Four-sphere tetrahedron spectra and relational-clock quantum bounce |
| `sphere_binding_and_3d_crystal.py` | Four-sphere binding, face gluing, and 3D network assembly |
| `lorentzian_twistor_vertex.py` | Lorentzian 4-simplex amplitude and curved-ring continuum window |
| `causal_orientation_projector.py` | Forward causal projection removing folded-time interference |
| `graviton_propagator_and_uv.py` | Single-simplex linearized 4D graviton ($1/L^2$) and one-loop scaling |
| `make_figures.py` | Generates `fig0` to `fig2` in `flagship1_quantum_gravity/figures/` |

### Paper 2: `flagship2_standard_model/anc/`
| Script | What It Computes |
| :--- | :--- |
| `simplex_algebra_and_anomalies.py` | 5-cell $\mathfrak{su}(5)$ algebra, 16-state chiral generation, and anomaly cancellation |
| `causal_split_and_higgs.py` | $2 \to 3$ 4-simplex, hypercharge from time balance, charge quantization, and Higgs split |
| `gauge_running_and_obstructions.py` | Two-loop gauge running to $M_P$ and geometric weight obstructions |
| `hodge_star_and_lattice_proca.py` | 4D discrete Hodge bound and $12^4$ lattice massive-bridge propagator |
| `quantized_areas_and_flavor.py` | Quantized area triples, 4-volume extremum, and ring flavor obstructions |
| `connes_geometry_and_causal_weights.py` | 32-state finite geometry, neutrino seesaw, and $8:7:5$ chiral causal weights |
| `spectral_higgs_and_generations.py` | Color-triplet exclusion, Higgs stability ($129$ to $144\,\mathrm{GeV}$), and 3 generations |
| `make_figures.py` | Generates `fig0` to `fig2` in `flagship2_standard_model/figures/` |

### Paper 3: `paper3_cosmic_history/anc/`
| Script | What It Computes |
| :--- | :--- |
| `covariant_bounce_and_dark_energy.py` | Physical 4-volume bounce weighting, radiation bounce, and $\Omega_\Lambda$ horizon count |
| `clock_dark_matter_and_remnants.py` | Complex-$\sigma$ 2-loop running ($f_\sigma = 1.225 \times 10^{14}\,\mathrm{GeV}$), Majoron dark matter, $\mathrm{U}(1)_{B-L}$ protection, Euclidean wormhole ODEs, and remnant bounds |
| `fuzzy_s2_boltzmann_leptogenesis.py` | Fuzzy 2-sphere flavor solver, mass-ratio floor, NuFIT 6.0 mixing, and two-flavor Boltzmann leptogenesis |
| `make_figures.py` | Generates `fig0` to `fig2` in `paper3_cosmic_history/figures/` |

### Paper 4: `paper4_strong_cp/anc/`
| Script | What It Computes |
| :--- | :--- |
| `fuzzy_s2_common.py` | Shared $\mathrm{SU}(2)$ matrices, 32-state fermion algebra, SM generators, and 2-loop beta functions |
| `01_core_theorems_strong_cp.py` | Bare $\theta = 0$ trace symmetry, single-Higgs selection, ground-state positivity, CKM fit, and twist-loop boundary |
| `02_dynamical_lr_bimodule_separation.py` | Yukawa locality classification, Left-only selection, and perturbation scaling tests |
| `03_leptogenesis_phase_leakage_2loop.py` | Coupled 2-loop running through leptogenesis, Majoron/threshold cancellations, and higher-loop bounds |
| `04_simplex_theta_and_bridge_protection.py` | Single-simplex shared-edge lock (50 deformed shapes), 2-simplex instanton survival, and heavy-bridge decoupling |
| `make_figures.py` | Generates `fig1` to `fig4` in `paper4_strong_cp/figures/` |

### Paper 5: `paper5_minimal_ribbon_continuum/anc/`
| Script | What It Computes |
| :--- | :--- |
| `cdt_s3_100k.c` | Standalone C99 4D $S^3 \times S^1$ triangulation Monte Carlo engine (auto-compiled by Script 01) |
| `eprl_4d_common.py` | Shared 4D Minkowski, spinor, and Lorentzian 4-simplex utilities |
| `01_minimal_jhalf_entropy_and_cdt.py` | Minimal $j = 1/2$ horizon tiling and 4D de Sitter phase placement (`4k` to `116k` simplices) |
| `02_jhalf_simplex_to_sm32_and_k5.py` | Minimal $j = 1/2$ volume qubits mapped into 16 chiral Standard Model fermions |
| `03_n_ribbon_bundling_crossover.py` | Coherent $N$-ribbon bundling ($N^{-1/2}$ sharpening), tetrahedral volume interaction, and first-order alignment ($\tilde{\lambda}_c = 299.33$) |
| `04_graviton_masslessness_and_pachner.py` | 4D triangulation-move invariance, one-loop scaling, and graviton masslessness |
| `05_nonlinear_4d_gr_and_diffeos.py` | Nonlinear 4D Schwarzschild gravity, cubic graviton vertex, and curved diffeomorphisms |
| `06_frg_fixed_point_spectral_and_k0_audit.py` | UV fixed-point Higgs trajectory ($m_H = 125.2\,\mathrm{GeV}$), Weyl pole, curvature terms, and bare stiffness tests |
| `make_figures.py` | Generates `fig1` to `fig6` in `paper5_minimal_ribbon_continuum/figures/` |

</details>

---

## Contact & License

- **Author:** Dillon Berger (New York, NY, USA; Ph.D., University of California, Irvine)
- **Email:** [dillonberger9@gmail.com](mailto:dillonberger9@gmail.com)
- **Issues & Discussion:** [GitHub Issues](https://github.com/diracscomb/causal-quantum-gravity-sm-code/issues)
- **License:** MIT License (see [`LICENSE`](LICENSE))
