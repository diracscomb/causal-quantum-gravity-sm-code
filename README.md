# Causal Quantum Gravity, the Standard Model, and Cosmic History from Quantum 2-Spheres

Standalone Python and C verification scripts and figure generators for five companion papers by Dillon Berger (December 2026):

1. **Causal Quantum Gravity from Quantum 2-Spheres** ([Direct PDF](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/01_Causal_Quantum_Gravity.pdf) | [Zenodo v2 DOI: 10.5281/zenodo.25296940](https://zenodo.org/records/25296940) | submitted to *Phys. Rev. D*, `DZ14400`)
2. **The Standard Model from Causal Spacetime Geometry** ([Direct PDF](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/02_Standard_Model_Geometry.pdf) | [Zenodo v2 DOI: 10.5281/zenodo.25297128](https://zenodo.org/records/25297128) | submitted to *Phys. Rev. D*, `DZ14406`)
3. **Cosmic History from Causal Quantum Gravity** ([Direct PDF](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/03_Cosmic_History.pdf) | [Zenodo v4 DOI: 10.5281/zenodo.25297171](https://zenodo.org/records/25297171) | submitted to *Phys. Rev. D*, `es2026dec16_921`)
4. **Strong Charge-Parity Protection Without an Axion from Fuzzy 2-Sphere Spectral Geometry** ([Direct PDF](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/04_Strong_CP_Protection.pdf) | [Zenodo v3 DOI: 10.5281/zenodo.25337530](https://zenodo.org/records/25337530))
5. **Emergent Four-Dimensional General Relativity and Chiral Matter from Minimal $j = 1/2$ Causal Entanglement Ribbons** ([Direct PDF](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/05_Minimal_Ribbon_4D_Continuum.pdf) | [Zenodo v2 DOI: 10.5281/zenodo.25310401](https://zenodo.org/records/25310401))
- **Master Overview:** [Space as Entanglement & Causal Quantum Gravity Cheat Sheet (PDF)](https://diracscomb.github.io/causal-quantum-gravity-sm-code/papers/00_Trilogy_Cheat_Sheet.pdf)

Built on the operational clock foundation of *Fundamental Limits and Calibration-Free Spacetime Geometry of Gravitating Quantum Clocks* ([arXiv:2612.16548](https://arxiv.org/abs/2612.16548)).

## The Causal Chain at a Glance

1. **1 Bit -> Fuzzy Quantum 2-Sphere:** Measuring directions on the sky with finite energy hits a holographic entropy ceiling, fixing the smallest patch of area to a 1-bit quantum 2-sphere (`Rank 2`, $j = \tfrac{1}{2}$) and locking $\gamma = \ln(2)/(2\pi)$.
2. **4 Spheres -> 3D Space & Framed Ribbons:** Zero net spin ($\sum_{a=1}^4 \mathbf{J}_a = 0$) binds four quantum 2-spheres into a rigid 3D pyramid, and touching 2D faces lock head-to-head into framed $\mathrm{SU}(2)$ entanglement ribbons whose synchronized spin is flat space and whose $720^\circ$ node twists are Spin-$\tfrac{1}{2}$ matter.
3. **Closed Loops -> Gravity & Quantum Bounce:** Phase mismatch around closed ribbon loops bends discrete shortest-time hops into Einstein gravity, while the $1$-bit quantum area floor ($j_0 = \tfrac{1}{2}$) caps energy density at $\rho_c$ and turns the Big Bang singularity into a smooth bounce.
4. **One Tick of Time ($2 \to 3$) -> The Standard Model:** Swapping $2$ past pyramids for $3$ future pyramids inside $6$ fixed outer faces gives $\mathrm{SU}(3)_c \times \mathrm{SU}(2)_L$, exact hypercharge $\mathrm{Tr}(Y) = 2(+\tfrac{1}{2}) + 3(-\tfrac{1}{3}) = 0$ with zero extra GUT Higgs, and $16$ chiral fermions once one-way time removes the $16$ backward mirrors.
5. **Finite Horizon + Neutrino Scale -> Cosmic History:** The finite cosmic horizon ($N_{\mathrm{hor}} \approx 3.09 \times 10^{61}$) sets dark energy (`68.5%`), the heavy-neutrino scale ($f_\sigma = 1.225 \times 10^{14}\,\mathrm{GeV}$) leaves one oscillating Majoron phase for cold dark matter (`26.5%`), and those exact same heavy right-handed neutrinos generate ordinary matter (`4.9%`) via leptogenesis.

## Derived Benchmarks vs. Open Frontiers

| Domain | Derived Benchmarks & Falsifiable Tests | Open Frontiers |
| :--- | :--- | :--- |
| **Quantum Gravity & Bounce** | $\gamma = \ln(2)/(2\pi)$ from the 1-bit Weyl horizon bijection; exact $10 \times 10$ single-simplex 4D graviton propagator; proper-vertex causal projector removing folded spacetime interference; pure SM radiation bounce at $T_{\mathrm{bounce}} = 4.01 \times 10^{18}\,\mathrm{GeV}$. | Full non-perturbative 4D continuum limit at $N_4 \gg 10^5$ simplices and multi-loop radiative graviton renormalization. |
| **Standard Model & Flavor** | $(\mathrm{SU}(3)_c \times \mathrm{SU}(2)_L \times \mathrm{U}(1)_Y)/\mathbb{Z}_6$ from the $2 \to 3$ causal split with zero GUT Higgs; exact $16$-state chiral generation and anomaly cancellation; Connes KO-dim 6 spectral triple with first-order color-triplet exclusion; Higgs vacuum stability window $m_H \approx 129$ to $144\,\mathrm{GeV}$; $q = 3$ Dirac index for three generations. | First-principles derivation of all fermion Yukawa mass ratios, CKM/PMNS mixing angles, and the electroweak hierarchy ($v / M_P$). |
| **Cosmology & Observations** | Finite-horizon $\Omega_\Lambda = 0.6847$ ($N_{\mathrm{hor}} = 3.09 \times 10^{61}$); locked $f_\sigma = 1.225 \times 10^{14}\,\mathrm{GeV}$; Majoron cold dark matter ($m_\theta = 4.05 \times 10^{-10}\,\mathrm{eV}$, `98 kHz`, $\Delta N_{\mathrm{eff}} = 0.0268$); falsifiable CMB-S4 / LiteBIRD ceiling $r < 1.69 \times 10^{-10}$; 2-flavor thermal leptogenesis for $\Omega_b$. | Full post-bounce reheating dynamics and nonlinear small-scale structure for ultralight Majoron dark matter. |
| **Strong Charge-Parity (Paper 4)** | Parity-even 32D spectral action + vector-like 16D color trace; exact $2 \to 3$ shared-spine lock ($\theta_{\mathrm{bare}} = 0$ across 50 deformed simplices) with 2-simplex instanton survival and real heavy $X, Y$ decoupling; all-orders $J$-symmetric 2HDM $\mathrm{U}(1)_{\mathrm{PQ}}$ no-go; Noncommutative Perron-Frobenius positivity (Evans-Høegh-Krohn + symmetrized-root Lieb concavity); Order-One Left-only Realization A fitting all 10 quark observables at $j_L = 400$ ($\bar{\theta}_q(M_Z) = -2.87 \times 10^{-17}\,\mathrm{rad}$); exact coupled 2-loop RGE stability under leptogenesis and Majoron DM (3-loop ceiling $\le 5.53 \times 10^{-12}\,\mathrm{rad}$, 4-loop $\le 6.95 \times 10^{-15}\,\mathrm{rad}$). | Dynamical origin of single-face boost locality vs. $25^\circ$ to $55^\circ$ Wigner loops, UV origin of $\arg(y_{0u}y_{0d}^*) = 0$ in Realization A, and non-local multi-simplex spinfoam phases beyond bosonic $X, Y$ decoupling. |
| **4D Continuum & Minimal Ribbons (Paper 5)** | Minimal $j_0 = 1/2$ Bekenstein-Hawking tiling ($S_{\mathrm{EE}}/S_{\mathrm{BH}} = 1.000000$) and 4D $S^3 \times S^1$ CDT Phase C placement ($N_4 = 115{,}845$); 10-face $K_5$ Bravyi-Kitaev link-local bosonization ($2^{10-6} = 16_{\mathrm{even}}$, link-local $\mathfrak{su}(5)/\mathfrak{so}(10)$); coherent $N$-ribbon bundling ($K_c = 2.0$, $N_* = 119$); exact $4 \to 2$ and $5 \to 1$ dynamic-intertwiner graviton masslessness ($2.57 \times 10^{13}\times$ suppression, $4+1+5$ split); Area-Angle Regge equivalence, 4D Schwarzschild 1PN/2PN/perihelion, Kuhn $T^4$ cubic 3-graviton vertex, and $O(a^2 R^2)$ curved diffeomorphisms; exact $2N_D - 4N_V = 0$ FRG UV fixed point ($m_H = 125.20\,\mathrm{GeV}$ at $\rho = 1.423$). | Dynamical origin of ferromagnetic alignment ($K > K_c = 2$), flat $\mathbb{Z}_2$ holonomy / discrete spin structure, overall bare gauge stiffness $K_0 \approx 6.80$ ($0/39$ pre-registered candidates within $\pm 5\%$), and cluster-scale $10^5$-sweep 4D CDT de Sitter droplet thermalization ($N_4 \ge 160\mathrm{k}$). |

## Interactive 3D Browser Simulation

Launch the live standalone HTML/JS simulator (zero install, runs directly in your browser):

**[Launch Space as Entanglement: Quantum 2-Spheres & Framed Ribbons](https://diracscomb.github.io/causal-quantum-gravity-sm-code/)** (source: [`docs/index.html`](docs/index.html))

- **Start Here (6-Step Guided Tour):** Opens on the fundamental `Rank 2` ($j = \tfrac{1}{2}$, `1`-bit pixel) fuzzy quantum 2-sphere -> four spheres locking into a rigid 3D pyramid -> face-locked framed entanglement ribbons -> isotropic synchronized-vacuum `Ribbon Space` -> the forward $2 \to 3$ causal split (`Tr(Y) = 0`) -> the full cosmic pie (`68.5%` dark energy, `26.5%` dark matter, `4.9%` ordinary matter).
- **Ribbon Space (Isotropic Linked 2-Spheres & Smooth EPR Foam):** Real Lloyd-relaxed isotropic 3D Delaunay-dual 4-way foam (`35` nodes, `59` framed entanglement ribbons, `27` irregular closed loops, zero crystal axes) with `14/14` interior 4-way junctions satisfying exact positive Minkowski 4-sphere closure ($\sum_{a=1}^4 A_a \hat{n}_a = 0$, $A_a > 0$, residual $\le 1.82 \times 10^{-16}$). All `59` ribbons spin continuously in flat-vacuum phase lock ($U_e = I$) inside toggleable translucent glass `2-Spheres` shells. Freely combine `+ Matter #1`, `+ Matter #2`, `EPR Singlet (Opp)` / `Spin-1 Pair (Same)`, clickable 4-way nodes, smooth continuous `Send Apart` (`1.0` to `6.0` hops with phase-locked `Corr = -1.00`), transverse Spin-$1$ light, and volume-preserving Spin-$2$ gravity.
- **4D: SM -> Einstein (3-Act Exact Derivation):** Smooth `128x128` minimal $j = 1/2$ phase-locked quantum moons welded strictly surface-to-surface by framed ribbons (`railSurfErr <= 4e-17`, up to `6x` deep zoom) with toggleable `Hairy Ball` vectors and `Equators`:
  - **Act 1 (`1. Standard Model`):** Two incoming past pyramids ($\mathrm{SU}(2)_L$ doublet: $\nu_L, e_L$, $Y = +\tfrac{1}{2}$) dock and build three future RGB pyramids ($\mathrm{SU}(3)_c$ Red, Green, Blue, $Y = -\tfrac{1}{3}$) strictly forward into the unbuilt future, driving a live SM ledger ($\mathrm{Tr}(Y) = 0 \to (\mathrm{SU}(3)_c \times \mathrm{SU}(2)_L \times \mathrm{U}(1)_Y)/\mathbb{Z}_6$, $2^5 = 32 \to 16$ chiral fermions $+\nu_R$, `12` proton-decay modes at $M_P$, and `Strong CP (0° Boost)` pure $\mathrm{SL}(2,\mathbb{C})$ transport).
  - **Act 2 (`2. Causal Gluing`):** Event 1 builds shared gold `F3`, neighbor `N1` docks onto `F3`, and Event 2 builds `G1..G3` forward; contrasts Engle's `+1` causal projector ($e^{i(S_1+S_2)}$) against `Naive Folded (-1)` ($\cos S_1 \cos S_2$ clash) with dynamic shape matching ($C = 0$).
  - **Act 3 (`3. Einstein's Eq (EFE)`):** Five glued causal 4-simplices around a central 2D triangle hinge $h$ with live `Matter Twist` ($T_{\mu\nu}$ opening a real curvature deficit wedge $\varepsilon_h = 2\pi - \sum \theta_{h,\sigma}$ and rotating a parallel-transport holonomy probe by exact $\varepsilon_h$), `Bundle N` (`1..128` aligned ribbons sharpening $\sigma_\theta = \sqrt{2/N}$), `Dynamic Shapes (C=0)` vs. `Frozen Normals` (`+118.3` fake graviton mass), and a live $\mathbb{R}^4$ **4D Schläfli identity** solver ($|\sum_{f\subset\sigma} A_f \delta\theta_{f,\sigma}| \sim 10^{-13}$, discrete Stokes's theorem) stepping straight into $G_{\mu\nu} + \Lambda g_{\mu\nu} = 8\pi G\,T_{\mu\nu}$.
- **Spin & Charges (`0`, `1/2`, `1`, `2` + `Hairy Ball`):** Single-junction microscope zooming into one quantum 2-sphere and its `4` framed ribbons (Higgs breathing `Spin 0`, $360^\circ$ twist / $720^\circ$ untangling `Spin 1/2`, directed gauge current `Spin 1`, $180^\circ$ web shear `Spin 2`), plus the integrated interactive 2D `Hairy Ball (Charges)` topological closure sandbox ($\mathrm{Tr}(Y) = 0$).
- **Gravity & Double Slit (`10-Ribbon Tree`, `Curvature Lab` & `2D Double Slit`):** Slide `Ribbons` from `59` up to `4,225` across `27` to `2,126` closed curvature loops to watch purely discrete node-to-node Regge-Poisson hops converge into Einstein lensing, plus a grid-free top-down 2D Double Slit on `1,632` disordered nodes (`4,748` links) with $\mathrm{U}(1)$ phase twist, Kraus decoherence observer, and gravitational fringe shift.
- **Cosmic History (`1. Quantum Bounce` & `2. Cosmic Pie`):** Exact modified Friedmann bounce $H^2 = \frac{8\pi G}{3}\rho\,(1 - \rho/\rho_c)$ on an `86`-node, `156`-ribbon 4-way web ($T_{\mathrm{bounce}} = 4.01 \times 10^{18}\,\mathrm{GeV}$ for pure SM radiation, crashing back to $a(0) = 0$ as Area Floor $j_0 \to 0$), alongside Paper 3's exact RK4 Majoron pendulum $\theta'' + \frac{3}{2u}\theta' + \sin\theta = 0$ inside the finite cosmic horizon.

## Quick Start

Requires Python 3.9+ with `numpy`, `scipy`, and `matplotlib`:

```bash
pip install -r requirements.txt

# Run the Cosmic History verification suite + figures (~11 seconds)
python3 run_all.py --cosmic

# Run the Strong CP Protection verification suite + figures (Paper 4)
python3 run_all.py --paper4

# Run the Minimal Ribbon 4D Continuum verification suite + figures (Paper 5; compiles C99 CDT engine automatically)
python3 run_all.py --paper5

# Run the Standard Model verification suite + figures (~15 seconds)
python3 run_all.py --flagship2

# Run the Causal Quantum Gravity verification suite + figures
python3 run_all.py --flagship1

# Run all five suites end-to-end under -W error
python3 run_all.py --all
```

Every script executes under `python3 -W error` and reproduces the numerical residuals, tables, and vector PDF figures reported in the five manuscripts.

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

### `paper4_strong_cp/anc/`
| Script | Physical Benchmarks Verified |
| :--- | :--- |
| `fuzzy_s2_common.py` | Self-contained $\mathrm{SU}(2)$ irreps, 32D KO-dimension 6 triple, SM generators, Autonne-Takagi diagonalization, and unit-tested exact 2-loop SM beta functions |
| `01_core_theorems_strong_cp.py` | Theorem 1 (32D supertrace vs. 16D vector-like QCD, all-orders $J$-sym 2HDM $\mathrm{U}(1)_{\mathrm{PQ}}$ no-go, canonical 32D normalization & twisted custodial $\mathrm{SU}(2)_V'$), Theorem 2 (Noncommutative Perron-Frobenius + symmetrized-root Lieb concavity across 200 non-normal trials), Realization A ($j_L = 400$, 9 params / 10 obs) & Realization B ($j_L = 40$, $y_0 = 1.000$) 2-loop RGEs, and Theorem 4 (exact $2 \to 3$ 4-simplex Wigner-rotation obstruction & $\mathrm{SL}(2,\mathbb{C})$ spin lift) |
| `02_dynamical_lr_bimodule_separation.py` | Exhaustive Connes Order-Zero/Order-One classification ($15$-decade gap), $s$-wave inner fluctuations, $\mathrm{SU}(3)_c$ / $J_{S^2_F}$ Realization B obstruction, coupled $L \otimes R$ Perron-Frobenius ground states, and adversarial bleed / magnetic twist scaling laws |
| `03_leptogenesis_phase_leakage_2loop.py` | Exact 96-component coupled 2-loop SM + Type-I seesaw + complex-$\sigma$ matrix RGEs across all 3 Paper 3 leptogenesis benchmarks, exact 1/2-loop threshold & Heeck-Patel Majoron cancellations, complex 2HDM-$\sigma$ counterexample, and $\mathrm{U}(3)_{N_R}$ basis-invariant higher-loop bounds ($\mathcal{I}_4^{\mathrm{inv}}$, $\mathcal{I}_4^{\mathrm{poly}}$, $\mathcal{I}_6$) |
| `04_simplex_theta_and_bridge_protection.py` | Exact $2 \to 3$ 4-simplex shared-spine obstruction ($B_{ff} \wedge B_{ff'} = B^*_{ff} \wedge B^*_{ff'} = 0$ across 50 deformed simplices, zero adjoint opposite-bridge trace), 2-simplex macroscopic instanton survival ($0.547$, rank $3/6 \to 5/6$), and all-orders real bosonic heavy $X, Y$ bridge decoupling ($|\mathrm{Im}\ln\det\Delta| = 4.31 \times 10^{-20}$, parity $9.09 \times 10^{-13}$) |
| `make_figures.py` | Generates all 4 vector PDF figures (`fig1` to `fig4`) in `paper4_strong_cp/figures/` |

### `paper5_minimal_ribbon_continuum/anc/`
| Script | Physical Benchmarks Verified |
| :--- | :--- |
| `cdt_s3_100k.c` | Standalone C99 7-move combinatorial 4D $S^3 \times S^1$ CDT Monte Carlo engine (`cc -O3 -Wall -Werror`, auto-compiled by Script 01) with exact manifold & Dehn-Sommerville verification |
| `eprl_4d_common.py` | Self-contained Minkowski $\mathbb{R}^{1,3}$, $\mathrm{SL}(2,\mathbb{C})$ spinor, and 4D Lorentzian EPRL Hessian library |
| `01_minimal_jhalf_entropy_and_cdt.py` | Integer-$N_f$ minimal $j_0 = 1/2$ Bekenstein-Hawking tiling ($1.000000$), exact Dehn-Sommerville shifts $\Delta\kappa_0^{\mathrm{DS}}(j) = 2j(2j+1)\ln 2$, and 4D CDT phase placement ($j = 1/2, 1, 3/2$), FSS ($4\mathrm{k}$ to $32\mathrm{k}$), and $63\mathrm{k}$ to $116\mathrm{k}$ scaling |
| `02_jhalf_simplex_to_sm32_and_k5.py` | Minimal $j = 1/2$ tetrahedron chiral volume qubit ($\hat{Q} = \pm\sqrt{3}/4$), exact $(\mathbb{C}^2)^{\otimes 5}$ causal hypercharge & anomaly cancellation, bosonic failure vs. Jordan-Wigner CZ equivalence, and 10-face $K_5$ Bravyi-Kitaev link-local bosonization ($2^{10-6} = 16_{\mathrm{even}}$, $\pi$-flux defect) |
| `03_n_ribbon_bundling_crossover.py` | Coherent $N = 1$ to $64$ ribbon bundling ($N^{-1/2}$ sharpening), unbiased/singlet random-walk collapse, exact Schur-Weyl ferromagnetic threshold $K_c = 2.0$, and reconciled Area-Angle crossover scales ($N_* = 19, 77, 119$) |
| `04_graviton_masslessness_and_pachner.py` | Curved $K = 4$ flatness escape, exact 4D Lorentzian Pachner invariance ($3 \leftrightarrow 3$, $4 \to 2$, $5 \to 1$), numerically extracted one-loop scaling exponents ($\alpha^* = 3.625, 2.60 / 2.80$), exact $4+1+5$ $5 \to 1$ mode split, dynamic-intertwiner graviton masslessness ($2.57 \times 10^{13}\times$), and 1D Gaussian chain RG |
| `05_nonlinear_4d_gr_and_diffeos.py` | Area-Angle vs. Length Regge equivalence ($< 1.84 \times 10^{-15}$), single-star $0.082314\,(ka)^2$ shape decoupling, nonlinear 4D Schwarzschild 1PN/2PN/perihelion, Kuhn $T^4$ cubic 3-graviton vertex (geodesic & midpoint), and $O(a^2 R^2)$ curved diffeomorphisms |
| `06_frg_fixed_point_spectral_and_k0_audit.py` | Exact $2N_D - 4N_V = 0$ FRG UV fixed points, verified 2-loop Higgs trajectory ($m_H = 125.20\,\mathrm{GeV}$ at $\rho = 1.423$) with Paper 3 UV-boundary reconciliation, $S^4$/$S^2 \times S^2$ spectral action & Starobinsky exclusion, and 39-candidate pre-registered $K_0 = 6.80$ audit + exact $\{15j\}$ sum $7/18$ |
| `make_figures.py` | Generates all 6 vector PDF figures (`fig1` to `fig6`) in `paper5_minimal_ribbon_continuum/figures/` |

## Contact

- **Author:** Dillon Berger (New York, NY, USA; Ph.D., University of California, Irvine)
- **Email:** [dillonberger9@gmail.com](mailto:dillonberger9@gmail.com)
- **Feedback:** Questions, feedback, and bug reports are welcome by email or via [GitHub Issues](https://github.com/diracscomb/causal-quantum-gravity-sm-code/issues).

## License

MIT License (see `LICENSE`).
