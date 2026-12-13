"""Wykresy 3–15 z pracy Iso, Okady i Orikasy (arXiv:1011.4769v3).

Jeden punkt rys. 3 jest rozpisany w temp.py. Tutaj powtarzamy obliczenia
dla kolejnych wartości parametrów. Przykład: python3 reproduce.py --figures 3
"""
import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rates import Benchmark, ThermalRates, VEV
from boltzmann import baryon_response
from neutrinos import dirac_mass, cp_asymmetries, observables


def generate(args):
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    figures = set(args.figures)
    styles = [("tab:red", "-"), ("tab:green", "--"), ("tab:blue", ":"), ("black", "-.")]
    xlabel = r"$\log_{10}(y_D^2)$"
    phi_label = r"$\phi_3$ [rad]"

    # Dekorator lru_cache zapamiętuje wyniki. Dla tej samej masy potrzebujemy
    # tych samych całek termicznych, nawet jeśli zmieniamy sprzężenie q.
    @lru_cache(maxsize=4)
    def thermal(mass):
        return ThermalRates(
            Benchmark(mass=mass, gstar=args.gstar, keep_pole=args.keep_pole),
            args.z_start,
            args.grid,
            args.order,
        )

    @lru_cache(maxsize=None)
    def response(mass, qs, gauge=True, scalar=True):
        return baryon_response(
            thermal(mass), qs, gauge=gauge, scalar=scalar,
            full=not args.leading, rtol=args.rtol,
        )

    def finish(num, fig, columns):
        # Zapisujemy także liczby użyte do narysowania krzywych.
        base = dest / f"figure{num:02d}"
        np.savetxt(
            base.with_suffix(".csv"),
            np.column_stack(list(columns.values())),
            delimiter=",",
            header=",".join(columns),
            comments="",
        )
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(base.with_suffix("." + ext), dpi=180)
        plt.close(fig)
        print(f"Figure {num} saved", flush=True)

    def scan_plot(num, x, curves, ylabel, log_axis=True):
        fig, ax = plt.subplots(figsize=(6.5, 4.4))
        columns = {"log10_yD_squared": x}
        for values, label, key, style in curves:
            ax.plot(x, values, label=label, color=style[0], ls=style[1])
            columns[key] = values
        if log_axis:
            ax.set_yscale("log")
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.legend(frameon=False)
        finish(num, fig, columns)

    # Rys. 3 i 4. Parametry z (18)-(19). Użytkownik podaje liczbę punktów
    # na osi log10(y_D²), a solver potrzebuje samego q = y_D².
    epsilon1 = 0.01
    reference_mass = 2000.0  # w GeV
    log_q = np.linspace(-16.0, -8.0, args.points)
    couplings = 10**log_q

    if 3 in figures:
        curves = []
        for gauge, scalar, label, key, style in [
            (True, True, "Gauge and scalar reactions included", "full", styles[0]),
            (False, True, r"Without $Z\prime$", "no_gauge", styles[2]),
            (
                False,
                False,
                r"Without $Z\prime$ and $NN\to\Phi\Phi$",
                "no_gauge_or_scalar",
                styles[1],
            ),
        ]:
            # Trzy krzywe różnią się tylko obecnością dwóch reakcji par NN.
            y = []
            for q in couplings:
                # (q,) to krotka dla jednego N1. Wynik zawiera przeliczenie (21).
                coefficient = response(reference_mass, (q,), gauge, scalar)[0]
                baryon_yield = epsilon1 * coefficient
                y.append(abs(baryon_yield))
            curves.append((y, label, key, style))
        scan_plot(3, log_q, curves, r"$|Y_B|$")

    # Rys. 4. Dla każdej masy zmieniają się też z_sph i gęstości reakcji.
    if 4 in figures:
        curves = []
        for mass, style in zip((1000.0, 1500.0, 2000.0, 2500.0), styles):
            y = []
            for q in couplings:
                coefficient = response(mass, (q,))[0]
                y.append(np.log10(abs(epsilon1 * coefficient)))
            curves.append((y, f"{mass/1000:g} TeV", f"log10_abs_YB_{mass:g}GeV", style))
        scan_plot(4, log_q, curves, r"$\log_{10}|Y_B|$", False)

    # Rys. 5. Porównujemy wynik dla dwóch N z wynikiem dla samego N1.
    if 5 in figures:
        log_q5 = np.linspace(-18.0, -8.0, args.points)
        curves = []
        for ratio, style in zip((10, 100, 1000), styles):
            # (22) ratio = Γ2/Γ1. W ilorazie końcowym skraca się ε1.
            epsilon_ratio = 2 * ratio / (1 + ratio**2)
            y = []
            for q1 in 10**log_q5:
                q2 = q1 * ratio  # z (18) przy M2 ≈ M1
                single = response(reference_mass, (q1,))[0]
                first, second = response(reference_mass, (q1, q2))
                combined = first + epsilon_ratio * second
                y.append(combined / single)
            curves.append((y, rf"$\Gamma_2/\Gamma_1={ratio}$", f"ratio_{ratio}", style))
        scan_plot(5, log_q5, curves, r"$Y_B^{(2)}/Y_B^{(1)}$")

    # W każdej hierarchii mas powtarzamy pięć wykresów. Parametry w wierszu
    # to porządek mas, pierwszy numer rysunku, stała faza dla ε(r) i r dla Y_B(φ3).
    phases = np.linspace(-np.pi, np.pi, 2 * args.points + 1)
    for ordering, start, phase0, splitting in [("NH", 6, 0.5, 1e-14), ("IH", 11, 0.1, 1e-13)]:
        if not figures.intersection(range(start, start + 5)):
            continue
        # Rys. 6–8 i 11–13. W każdym punkcie zmieniamy fazę φ3 w (26).
        matrices = []
        oscillations = []
        for phase in phases:
            md = dirac_mass(ordering, phase)
            matrices.append(md)
            oscillations.append(observables(md, reference_mass, ordering))
        # Kolumny mają kolejność zwracaną przez observables w neutrinos.py.
        oscillations = np.array(oscillations)
        names = ["dm21_sq_eV2", "abs_dm31_sq_eV2", "sin2_theta12", "sin2_theta23", "sin2_theta13"]
        labels = [
            r"$\Delta m_{21}^2$ [eV$^2$]",
            r"$|\Delta m_{31}^2|$ [eV$^2$]",
            r"$\sin^2\theta_{12}$",
            r"$\sin^2\theta_{23}$",
            r"$\sin^2\theta_{13}$",
        ]
        # Poziome linie to przedziały użyte w pracy (24).
        bounds = [(7.25e-5, 8.11e-5), (2.18e-3, 2.64e-3), (0.27, 0.35), (0.39, 0.63), ()]
        # Dwa panele z masami, dwa z kątami, osobny wykres dla θ13.
        for offset, indices in enumerate([(0, 1), (2, 3), (4,)]):
            if start + offset not in figures:
                continue
            fig, axes = plt.subplots(
                1, len(indices), figsize=(4.8 * len(indices), 3.7), squeeze=False
            )
            columns = {"phase_rad": phases}
            for ax, j in zip(axes.flat, indices):
                ax.plot(phases, oscillations[:, j], color="tab:blue")
                for bound in bounds[j]:
                    ax.axhline(bound, color="tab:red", lw=0.9, ls="--")
                if ordering == "IH" and j == 0:
                    ax.set_ylim(0, 2e-4)  # przybliżenie z rys. 11, w CSV jest cała krzywa
                ax.set(xlabel=phi_label, ylabel=labels[j])
                columns[names[j]] = oscillations[:, j]
            finish(start + offset, fig, columns)

        # Rys. 9 i 14. Faza jest stała, zmienia się rozszczepienie mas r z (27).
        if start + 3 in figures:
            x_r = np.linspace(-17.0, -11.0, 2 * args.points + 1)
            md = dirac_mass(ordering, phase0)
            epsilon_values = []
            for r in 10**x_r:
                epsilon_values.append(cp_asymmetries(md, r))
            eps = np.array(epsilon_values).T  # osobny wiersz dla ε1 i ε2
            fig, ax = plt.subplots(figsize=(6, 4))
            for i, line in enumerate(eps):
                ax.plot(x_r, line, label=rf"$\epsilon_{i+1}$", ls=["-", "--"][i])
            ax.set(xlabel=r"$\log_{10}r$", ylabel=r"$\epsilon_i$")
            ax.legend(frameon=False)
            finish(start + 3, fig, {"log10_r": x_r, "epsilon1": eps[0], "epsilon2": eps[1]})

        # Rys. 10 i 15. Teraz r jest stałe, a zmienia się φ3.
        if start + 4 in figures:
            # Faza znika w |y_D|². Szerokości (13) i washout są więc takie
            # same dla wszystkich φ3. Równanie (23) rozwiązujemy tylko raz.
            yukawa = matrices[0] / VEV
            q1 = np.sum(abs(yukawa[0]) ** 2)
            q2 = np.sum(abs(yukawa[1]) ** 2)
            first, second = response(reference_mass, (q1, q2))
            yields = []
            for md in matrices:
                eps1, eps2 = cp_asymmetries(md, splitting)
                yields.append(eps1 * first + eps2 * second)
            yb = np.array(yields)

            # Rysunki w pracy mają przeciwny znak do wyniku z (8), (10) i (21).
            # Zachowujemy w CSV obie wersje, żeby dało się sprawdzić różnicę.
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(phases, -yb, color="tab:blue", label="Figure sign convention")
            ax.axhline(8.7e-11, color="tab:red", ls="--", label="Observed (paper)")
            ax.set(xlabel=phi_label, ylabel=r"$Y_B$")
            ax.legend(frameon=False)
            finish(start + 4, fig, {"phase_rad": phases, "YB_eq8": yb, "YB_figure": -yb})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures", nargs="+", type=int, choices=range(3, 16), default=list(range(3, 16))
    )
    parser.add_argument(
        "--points", type=int, default=61, help="Number of Yukawa samples; phase scans use 2N+1"
    )
    parser.add_argument("--output", type=Path, default=Path("plots"))
    parser.add_argument("--grid", type=int, default=180, help="Number of thermal grid points")
    parser.add_argument("--order", type=int, default=12, help="Quadrature order per energy panel")
    parser.add_argument("--rtol", type=float, default=2e-6)
    parser.add_argument("--z-start", type=float, default=0.01)
    parser.add_argument(
        "--gstar", type=float, default=100.0, help="Effective thermal degrees of freedom"
    )
    parser.add_argument(
        "--keep-pole", action="store_true", help="Use Eq. (39) including its on-shell peak"
    )
    parser.add_argument(
        "--leading", action="store_true", help="Keep only decays, scalar and gauge pair reactions"
    )
    options = parser.parse_args()
    if (
        options.points < 3
        or options.grid < 8
        or options.order < 3
        or options.gstar <= 0
        or options.rtol <= 0
        or not 0 < options.z_start < 6
    ):
        parser.error("Use points >= 3, grid >= 8, order >= 3, gstar > 0, rtol > 0 and 0 < z-start < 6.")
    generate(options)
