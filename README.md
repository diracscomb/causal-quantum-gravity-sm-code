# Causal Quantum Gravity, the Standard Model, and Cosmic History from Quantum 2-Spheres

Standalone Python verification scripts and figure generators for three companion papers by Dillon Berger (December 2026):

1. **Causal Quantum Gravity from Quantum 2-Spheres** ([Direct PDF](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/01_Causal_Quantum_Gravity.pdf) | [Zenodo DOI: 10.5281/zenodo.25164896](https://zenodo.org/records/25164896); submitted to *Phys. Rev. D*, arXiv `hep-th, gr-qc` scheduled January 2027)
2. **The Standard Model from Causal Spacetime Geometry** ([Direct PDF](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/02_Standard_Model_Geometry.pdf) | [Zenodo DOI: 10.5281/zenodo.25165889](https://zenodo.org/records/25165889); submitted to *Phys. Rev. D*, arXiv `hep-th, hep-ph, gr-qc` scheduled January 2027)
3. **Cosmic History from Causal Quantum Gravity** ([Direct PDF](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/03_Cosmic_History.pdf) | [Zenodo DOI: 10.5281/zenodo.25194264](https://zenodo.org/records/25194264); arXiv `astro-ph.CO, gr-qc, hep-ph` scheduled February 2027)
- **One-Page Overview:** [Trilogy Cheat Sheet (PDF)](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/00_Trilogy_Cheat_Sheet.pdf)

Built on the operational clock foundation of *Fundamental Limits and Calibration-Free Spacetime Geometry of Gravitating Quantum Clocks* ([arXiv:2612.16548](https://arxiv.org/abs/2612.16548)).

## Interactive 3D Browser Simulation

Launch the live standalone HTML/JS simulator (zero install, runs directly in your browser):

**[Launch Causal Pyramids & Fuzzy Quantum 2-Spheres Viewer](https://diracscomb.github.io/causal-quantum-gravity-sm-code/)** (source: [`docs/index.html`](docs/index.html))

- **Live `(2j+1) x (2j+1)` SU(2) Matrix Quantum 2-Sphere:** Exact noncommuting generators (`||[Jx, Jy] - i Jz|| ~ 1e-15`), unitary RK4 Schrödinger evolution under one-axis twisting, exact Hopf-spinor Husimi density `Q(n, t) = |<j, n | psi(t)>|^2` with finite-shot Born-rule noise, and live **Phase Flow** (wavefront crests `arg psi = 0` and tangent probability-current arrows).
- **Continuous 2-to-3 Causal Flip & Molecular View:** Watch the 6 persistent boundary quantum 2-spheres, equatorial cleaving from 1 vertical entanglement bridge into 3 radial bridges (`|c_2|^2 + |c_3|^2 = 1`), and exact area-weighted Minkowski closure (`|sum A_a n_a| ~ 1e-17`), with one-click `Show Bones` (dual spin-network molecular view) and `Show Edges` toggles.
- **Network View (10-Tube Web, Curvature Lab & 2D Disordered Regge/DEC Double Slit):** Explore flat 10-tube routing, an isotropic 4-valent spin-foam Curvature Lab scaling from `59` to `4,225` flux tubes (solving the discrete Einstein/Regge Poisson equation live as you drag Mass M with pure discrete tube-by-tube lensing paths), and a slow-motion top-down 2D disordered Regge/DEC Double Slit (`1,632` Lloyd-relaxed nodes, `4,748` active links, zero Cartesian grid, exact Hermitian cotangent DEC Laplacian RK4 `i d|psi>/dt = (H_DEC - i Gamma_screen)|psi>` with U(1) twist, Kraus dephasing observer, and gravitational fringe shift).
- **Interactive Hairy Ball Flow Field:** Drag the 2 past weak (`Y = +1/2`) and 3 future color (`Y = -1/3`) flux vortices live, or slide `Anomaly dY` away from `Tr(Y) = 0` to watch closed harmonic flow break open.
- **Spin & Belts (`0`, `1/2`, `1`, `2`) Lab:** Real `(2j+1) x (2j+1)` `SU(2)` Husimi fuzzy quantum 2-sphere rotated around the vertical Z axis with exact global coherent `S^3` Dirac-belt homotopy on 4 tetrahedral flux ribbons (`109.47 deg` separation guaranteed across `0` to `720 deg`, phase `-1` and tangled ribbons at `360 deg`, complete untangling and `+1` return at `720 deg`), plus Spin `0` isotropic scalar breathing, Spin `1` exact tetrahedral dipole projection `u_k . p(theta)` (`360 deg` return), and Spin `2` transverse-traceless graviton metric shear `h_+`, `h_x` across our real 3D 4-valent spin foam (`35` nodes, `59` flux tubes, `180 deg` return).
- **Quantum Bounce vs. Big Bang Singularity:** Exact modified Friedmann condensate bounce (`H^2 = (1/3) rho (1 - rho/rho_c)`) driving our real 3D isotropic 4-valent tetrahedral spin foam (`86` nodes, `156` flux tubes, zero cubic lattice) and live `a(t)` / `rho(t)` charts with `rho_c` ceiling line; drag `Area Floor` to `0` to watch the smooth bounce collapse strictly to `a(0) = 0.000`, `rho -> inf` in the Classical GR singularity.
- **Exact RK4 Majoron Pendulum & Cosmic Horizon:** Interactive 3D symmetry-breaking potential with live `theta(u)` and equation-of-state `w(u) -> 0` plots from Paper 3.

## Quick Start

Requires Python 3.9+ with `numpy`, `scipy`, and `matplotlib`:

```bash
pip install -r requirements.txt

# Run the Cosmic History verification suite + figures (~11 seconds)
python3 run_all.py --cosmic

# Run the Standard Model verification suite + figures (~15 seconds)
python3 run_all.py --flagship2

# Run the Causal Quantum Gravity verification suite + figures
python3 run_all.py --flagship1

# Run all three suites end-to-end under strict -W error
python3 run_all.py --all
```

Every script executes cleanly under `python3 -W error` and reproduces the exact numerical residuals, tables, and vector PDF figures reported in the three manuscripts.

## Repository Layout

### `flagship1_quantum_gravity/anc/`
| Script | Physical Benchmarks Verified |
| :--- | :--- |
| `immirzi_parameter_lock.py` | Horizon energy bijection, Barbero-Immirzi lock $\gamma = \ln(2)/(2\pi)$, Chern-Simons rank-level parity $k_{\mathrm{U}(1)}/N^2 = 1.000$, and grand-canonical face-sum stability |
| `quantum_tetrahedron_and_bounce.py` | Exact $\mathrm{SU}(2)$ four-sphere tetrahedron spectra, chiral parity, and relational-clock condensate quantum bounce ($\Lambda = 0$ and $\Lambda > 0$) |
| `sphere_binding_and_3d_crystal.py` | Unconstrained four-sphere binding, zero-frustration shared-link and Kostant-shell gluing, and auxiliary 3D flux-matrix crystallization |
| `lorentzian_twistor_vertex.py` | Penrose twistor $\mathrm{SL}(2,\mathbb{C})$ Casimirs, $1 \to 4$ Lorentzian 4-simplex Hessian, absence of vector-geometry saddles, and curved $K = 4$ ring continuum window |
| `causal_orientation_projector.py` | Engle's gauge-invariant proper-vertex projector $\Pi_+^{(v)}$, backward-branch suppression, and removal of folded spacetime interference |
| `graviton_propagator_and_uv.py` | Single-simplex $10 \times 10$ linearized 4D Regge/Einstein graviton propagator (at $\gamma = 1/2$ and locked $\gamma$), spike-vertex zero modes, and $\mathrm{SU}(2)_q$ one-loop UV/IR scaling |
| `make_figures.py` | Generates 600-DPI overview and vector PDF figures (`fig0`, `fig1`, `fig2`) in `flagship1_quantum_gravity/figures/` |

### `flagship2_standard_model/anc/`
| Script | Physical Benchmarks Verified |
| :--- | :--- |
| `simplex_algebra_and_anomalies.py` | Sparse 4096D $\mathrm{Cl}(24)$ $\mathfrak{su}(5)$ algebra and Kostant cubic Dirac operator $D_K^2 = 10 I$, chiral generation $\mathbf{16}_{\mathrm{even}}$ anomaly cancellation, and twistor chirality lock |
| `causal_split_and_higgs.py` | Explicit spacelike $2 \to 3$ Lorentzian 4-simplex, traceless past-minus-future hypercharge $Y_{\mathrm{SM}}$, global $\mathbb{Z}_6$ charge quantization, and Higgs doublet vs. color triplet split |
| `gauge_running_and_obstructions.py` | Two-loop SM gauge running to $M_P$, 2D primal/boost geometric weight obstructions, exact Model 4 null-boundary envelope, and single-cell three-generation audits |
| `hodge_star_and_lattice_proca.py` | Closed-form 4D Lorentzian DEC Hodge bound $c_{pf}/c_{pp} \ge 3/2$, $12^4$ periodic Euclidean lattice Proca/Landau FFT propagator, and $\Lambda^{\mathrm{even}}(\mathbb{C}^6)$ vector-like check |
| `quantized_areas_and_flavor.py` | Quantized coprime area triples, dimensionless four-volume extremum, and $\mathbb{Z}_3$ circulant ring obstructions |
| `connes_geometry_and_causal_weights.py` | Connes KO-dimension 6 spectral triple on $\Lambda^*(\mathbb{C}^5)$ (including distinct Yukawas), Type-I Majorana seesaw, chiral causal projector $\Pi_{\mathrm{causal}}$ ($8 : 7 : 5$), and two-loop SM/2HDM running |
| `spectral_higgs_and_generations.py` | Non-circular Connes first-order color-triplet exclusion, inner-fluctuation Higgs doublet, exact 1-loop BSM RGE vacuum stability ($m_H \approx 129$ to $144\,\mathrm{GeV}$), and $q = 3$ fuzzy 2-sphere Dirac index + complex-symmetric Autonne-Takagi mixing |
| `make_figures.py` | Generates 600-DPI overview and vector PDF figures (`fig0`, `fig1`, `fig2`) in `flagship2_standard_model/figures/` |

### `paper3_cosmic_history/anc/`
| Script | Physical Benchmarks Verified |
| :--- | :--- |
| `covariant_bounce_and_dark_energy.py` | Bare $|\phi|^6$ $Q^2$ scaling vs. direct relational-time GFT $\mu_6(Q)$ integration ($7.4 \times 10^{-15}$ spread across $Q = 50$ to $500$), zero-clock pure SM radiation LQC bounce ($T_{\mathrm{bounce}} = 4.01 \times 10^{18}\,\mathrm{GeV}$), and finite de Sitter horizon rank $N_{\mathrm{hor}} = 3.09 \times 10^{61}$ ($\Omega_\Lambda = 0.6847$) |
| `clock_dark_matter_and_remnants.py` | 32D complex-$\sigma$ KO-dim 6 & $\mathrm{U}(1)_{B-L}$ anomaly check, 2-loop complex-$\sigma$ RGEs ($m_H = 129.2\,\mathrm{GeV}$, locked $f_\sigma = 1.225 \times 10^{14}\,\mathrm{GeV}$), exact pendulum wakeup ($\langle w_\theta \rangle = +0.0018$), smooth-$g_*$ Majoron DM ($m_\theta = 4.05 \times 10^{-10}\,\mathrm{eV}$, $r < 1.69 \times 10^{-10}$, $T_{\mathrm{rest}} = 5.9\,T_{\mathrm{RH}}^{\max}$, $\Delta N_{\mathrm{eff}} = 0.0268$), dynamical Immirzi $\gamma(x)$ elimination, and full-SM Page $N_c = 2$ Kostant remnant bounds |
| `fuzzy_s2_boltzmann_leptogenesis.py` | Exact $K_z$-block Wigner $D^{(1)}$ covariance ($j_L = 8, 220$ to $< 3 \times 10^{-15}$), coupled 2-flavor Radau Boltzmann thermal leptogenesis with Nardi spectator matrix $A^{(2\mathrm{f})}$ and regulated $\Delta L = 2$ washout across $\eta_u = 18, 35, 400$ at locked $y_{\nu 3} = 0.445$ and $\eta_e = 55$ |
| `make_figures.py` | Generates 600-DPI overview and vector PDF figures (`fig0`, `fig1`, `fig2`) in `paper3_cosmic_history/figures/` |

## Contact & Critique

- **Author:** Dillon Berger (New York, NY, USA; Ph.D., University of California, Irvine)
- **Email:** [dillonberger9@gmail.com](mailto:dillonberger9@gmail.com)
- **Feedback:** Questions, adversarial pushback, and bug reports are welcome by email or via [GitHub Issues](https://github.com/diracscomb/causal-quantum-gravity-sm-code/issues).

## License

MIT License (see `LICENSE`).
