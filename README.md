# Numerical leptogenesis in the minimal B−L model

This Python program solves the Boltzmann equations in Iso, Okada and Orikasa, [arXiv:1011.4769v3](https://arxiv.org/abs/1011.4769v3), and generates Figures 3 through 15. Figures 1 and 2 in the paper are Feynman diagrams. The curves here come from the equations. The horizontal observational lines are the historical inputs in the paper.

## Run

From this directory, using Python 3.10 or later:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

<!-- Each figure has a PNG, a vector PDF, and a CSV table in `plots/`. The full scan uses 61 coupling samples and 123 phase samples. To regenerate Figure 3 alone or choose a denser scan:

```sh
python reproduce.py --figures 3
python reproduce.py --figures 3 4 5 --points 121 --output fine-scan
```

| Figures | Calculation |
| --- | --- |
| 3 | Scan the Dirac coupling with all processes, with the gauge scattering disabled, and with both gauge and scalar pair reactions disabled. |
| 4 | Repeat the full calculation for heavy masses of 1, 1.5, 2 and 2.5 TeV. |
| 5 | Compare two heavy species to one with width ratios of 10, 100 and 1000. |
| 6–8 and 11–13 | Diagonalize the light-neutrino mass matrix to calculate two mass splittings and three mixing angles for normal and inverted ordering. |
| 9 and 14 | Evaluate the two CP asymmetries against the heavy mass splitting. |
| 10 and 15 | Combine the phase-dependent CP asymmetries with the two-species Boltzmann solution. |

For a single point in Python, the solver returns one signed response coefficient per heavy species. Multiply by the CP asymmetry as follows. -->

```python
from rates import Benchmark, ThermalRates
from boltzmann import baryon_response

rates = ThermalRates(Benchmark())
q = 1e-10  # y_D squared
epsilon1 = 0.01
yb = epsilon1 * baryon_response(rates, [q])[0]
print(yb, abs(yb))  # about -9.79e-10 and 9.79e-10
```

## Physics and implementation

- `rates.py` implements the Maxwell–Boltzmann yields and the thermal integrals in Eqs. (36)–(46). The defaults use GeV, two spin states per Majorana neutrino, two internal states per lepton doublet, a single Higgs doublet, and constant energy and entropy degrees of freedom. The benchmark uses an electroweak vacuum expectation value of 174 GeV, a top mass of 173 GeV, and a Higgs regulator mass of 125 GeV. The code retains the scalar Yukawa interaction when disabling the gauge scattering for the blue curve in Figure 3.
- `boltzmann.py` numerically integrates Eq. (8) using SciPy's implicit Radau method. It evolves the fractional departure of each heavy species from equilibrium to preserve precision in the source. Initial heavy abundances are thermal and the initial asymmetry is zero at z = 0.01. The endpoint is M₁/(150 GeV), with the sphaleron conversion factor 28/79.
- For two species, the code sums the individual scattering and washout terms of Eq. (8) in the common asymmetry equation. This implements the independent-species extension of Eq. (23) with nearly equal masses in the thermal rates. The text says the authors included the subleading scatterings, but prints only the dominant two-species equations. Phase scans need just two independent source responses per ordering because the widths are independent of phase and the asymmetry equation is linear in the CP sources.
- `neutrinos.py` implements Eqs. (10)–(13) and the textures in Eqs. (26)–(34). It uses a transpose in the seesaw matrix and a Hermitian product to extract masses and mixing angles. It evaluates the resonant propagator with r(2+r) for the squared mass splitting in units of M₁². This preserves nonzero splittings even below machine precision in 1+r.
- Figures 3 and 4 use the magnitude of the yield. The source sign printed in Eq. (8), together with Eqs. (10) and (21), gives negative baryon yield for small positive phase in these textures. Figures 10 and 15 in the paper show the opposite orientation. Their CSV files include both the signed equation output and the value used to draw the curve.

## Reproduction choices and checks

The default uses g* = 100 and removes the integrated narrow-width on-shell contribution from the scattering density in Eq. (39). In the printed squared real propagator the pole squared integrates to π/(2w), where w = Γ₁/M₁. With Eqs. (36), (37) and (39) this gives γ_D/8. The pole is integrated with a separate energy grid in the displacement from resonance before that term is subtracted. These choices give close agreement with Figure 3. The authors do not specify this subtraction or their exact g* for the numerical curves.

To compare the literal printed cross section and the Standard Model value of g*, or keep only decays and the two pair reactions:

```sh
python reproduce.py --figures 3 10 --keep-pole --gstar 106.75 --output literal
python reproduce.py --figures 3 --leading --output leading
```

With the default settings, all three Figure 3 curves are within about 3.1% of the published vector curves at the 61 scan points, using linear interpolation of their log yields. The normal-ordering benchmark at phase 0.35 gives a solar splitting of 7.392 × 10⁻⁵ eV², a reactor mixing parameter sin²θ₁₃ of 0.0001612, and a baryon yield magnitude of 8.92 × 10⁻¹¹. At inverted ordering and phase 0.43 the magnitude is 8.73 × 10⁻¹¹. The paper quotes 8.7 × 10⁻¹¹ for both phases. With the literal pole and g* = 106.75 the normal-ordering result becomes 7.88 × 10⁻¹¹.

There are visible differences in Figures 4 and 5. The 2 TeV curve in Figure 4 here is exactly the full curve from Figure 3 evaluated with the same inputs. The paper's two plotted curves differ at weak coupling. In Figure 5 the weak-coupling ratio approaches about three using the width and CP-asymmetry relation of Eq. (22), while the printed curves start near two. The code retains the stated relation across the scan. The phase benchmarks quoted in the text also agree more closely than the large-phase maxima in Figures 10 and 15. The default calculation peaks at 5.57 × 10⁻⁹ (NH) and 2.99 × 10⁻⁹ (IH), while the published curves peak near 3.8 × 10⁻⁹ and 1.8 × 10⁻⁹, respectively.

As a numerical check, halving the starting z, increasing the thermal grid from 180 to 320 points and the quadrature order from 12 to 22, and tightening the ODE relative tolerance from 2 × 10⁻⁶ to 10⁻⁸ changed five representative one- and two-species results by less than 0.002%. These are convergence checks at selected points. They do not measure the uncertainty in the physical approximations.
