"""Równanie (8) Iso, Okady i Orikasy oraz wariant z dwoma neutrinami (23).

Czytaj najpierw funkcję rhs. Zwraca ona pochodne, a solve_ivp na ich
podstawie oblicza ewolucję od gorącej plazmy do wyłączenia sfaleronów.
"""
import numpy as np
from scipy.integrate import solve_ivp


def baryon_response(rates, couplings, gauge=True, scalar=True, full=True, rtol=2e-6):
    """Oblicz Y_B przypadające na jednostkową asymetrię CP każdego N_i.

    couplings zawiera q_i = (y_D y_D†)_ii. Dla jednego neutrina q = y_D².
    Dla dwóch neutrin zwracamy [B1, B2]. Wynik to ε1*B1 + ε2*B2.
    Oba neutrina uczestniczą w tłumieniu asymetrii w obu obliczeniach.
    """
    count = len(couplings)
    coefficients = rates.coefficients(couplings, gauge, scalar, full)
    z_start = rates.z[0]

    def terms(elapsed_z):
        # z = M1/T rośnie, gdy Wszechświat stygnie. Solver liczy od z_start.
        z = z_start + elapsed_z
        values = coefficients(z)
        bessel_ratio = values[0]  # K1(z)/K2(z)
        pair_loss = values[1]     # reakcje dwóch N przez Z' i skalar Φ

        # rates.py zapisuje cztery współczynniki równania (8) na każde N_i.
        # Każdy wiersz tabeli opisuje jedno neutrino, każda kolumna jeden proces
        # lub grupę procesów. Wszystkie kolumny mają długość count.
        table = values[2:].reshape(count, 4)
        single_loss = table[:, 0]
        decay_source = table[:, 1]
        washout_eq = table[:, 2]
        washout_hs = table[:, 3]
        return bessel_ratio, pair_loss, single_loss, decay_source, washout_eq, washout_hs

    def rhs(elapsed_z, state):
        bessel_ratio, pair_loss, single_loss, decay_source, washout_eq, washout_hs = terms(elapsed_z)

        # Dla dwóch neutrin state = [δ1, δ2, A1, A2].
        # δ_i = Y_Ni/Y_Ni^eq - 1 mierzy odchylenie od równowagi.
        # A_i to Y_(B-L) dla ε_i = 1 i pozostałych ε = 0.
        delta = state[:count]
        asymmetry = state[count:]

        # Pierwsza linia (8). Rozwiązujemy równanie dla δ, bo odejmowanie
        # prawie równych Y_N i Y_N^eq gubiłoby małe źródło asymetrii.
        # Y_N = (1 + δ) Y_N^eq, a d ln(Y_N^eq)/dz = -K1/K2.
        # Stąd dδ/dz = (dY_N/dz)/Y_N^eq + (1 + δ) K1/K2.
        # Dla par NN nawias w pracy daje (1 + δ)² - 1 = δ(2 + δ).
        equilibrium_change = bessel_ratio * (1 + delta)
        reaction_loss = delta * (single_loss + (2 + delta) * pair_loss)
        d_delta = equilibrium_change - reaction_loss

        # Druga linia (8). Rozpady poza równowagą tworzą asymetrię B-L.
        # Washout oznacza tłumienie już istniejącej asymetrii. Przy γ_h,s
        # stoi Y_N/Y_N^eq = 1 + δ. Część z 1 jest już w washout_eq.
        source = -decay_source * delta
        total_washout = np.sum(washout_eq + delta * washout_hs)
        d_asymmetry = source - total_washout * asymmetry

        # Pochodne muszą wrócić w tej samej kolejności co zmienne w state.
        return np.concatenate((d_delta, d_asymmetry))

    def jacobian(elapsed_z, state):
        """Pochodne prawej strony po zmiennych stanu, pomocnicze dla metody Radau."""
        bessel_ratio, pair_loss, single_loss, decay_source, washout_eq, washout_hs = terms(elapsed_z)
        delta = state[:count]
        asymmetry = state[count:]
        total_washout = np.sum(washout_eq + delta * washout_hs)

        # Wiersz i opisuje zmianę pochodnej i, gdy zmieniamy zmienną z kolumny j.
        matrix = np.zeros((2 * count, 2 * count))
        for i in range(count):
            matrix[i, i] = bessel_ratio - single_loss[i] - 2 * (1 + delta[i]) * pair_loss
            row = count + i
            matrix[row, row] = -total_washout
            for j in range(count):
                matrix[row, j] = -asymmetry[i] * washout_hs[j]
            matrix[row, i] -= decay_source[i]
        return matrix

    # (20) W równowadze δ_i = 0. Początkowa asymetria też jest zerowa.
    # Zamiast z = 0 zaczynamy tuż powyżej zera, domyślnie przy z = 0.01.
    initial_state = np.zeros(2 * count)
    duration = rates.z[-1] - z_start
    # Radau radzi sobie z reakcjami o bardzo różnych skalach czasu.
    # Mniejsze tolerancje bezwzględne dla A_i pozwalają śledzić słabe źródła.
    solution = solve_ivp(
        rhs,
        (0.0, duration),
        initial_state,
        method="Radau",
        jac=jacobian,
        rtol=rtol,
        atol=[1e-20] * count + [1e-24] * count,
        t_eval=[duration],
    )
    if not solution.success:
        raise RuntimeError(f"Błąd całkowania dla {couplings}: {solution.message}")

    # (21) Sfalerony przekształcają część B-L w liczbę barionową.
    # Bierzemy ostatnią kolumnę rozwiązania, czyli chwilę z_sph = M1/T_sph.
    final_asymmetry = solution.y[count:, -1]
    return (28 / 79) * final_asymmetry
