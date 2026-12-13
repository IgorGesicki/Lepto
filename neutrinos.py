"""Rys. 6–15 u Iso i in. Od macierzy mas Diraca do oscylacji i asymetrii CP."""
import numpy as np
from rates import VEV


def dirac_mass(ordering, phase, mass=2000.0):
    """Macierz m_D z (26) w GeV. Wiersze to N1, N2, kolumny to e, μ, τ."""
    # W (31) i (34) używamy mas lekkich neutrin w GeV (1 eV = 10^(-9) GeV).
    if ordering == "NH":
        # Porządek normalny (30)-(31). Dla fazy zerowej m1 = 0.
        m2 = 8.75e-12
        m3 = 4.90e-11
        row1 = np.array([1.0, 1.0, 1.0]) * np.sqrt(mass * m2 / 3)
        row2 = np.array([0.0, 1.0, -1.0]) * np.sqrt(mass * m3 / 2)
    elif ordering == "IH":
        # Porządek odwrócony (33)-(34). Dla fazy zerowej m3 = 0.
        m1 = 4.90e-11
        m2 = 4.98e-11
        row1 = np.array([1.0, 1.0, 1.0]) * np.sqrt(mass * m2 / 3)
        row2 = np.array([2.0, -1.0, -1.0]) * np.sqrt(mass * m1 / 6)
    else:
        raise ValueError("ordering musi mieć wartość NH albo IH")

    # W (26) ustawiamy φ1 = φ2 = 0. Zmieniamy wyłącznie φ3.
    # Python numeruje od zera, więc [0, 2] to pierwszy wiersz i trzecia kolumna.
    md = np.array([row1, row2], dtype=complex)
    md[0, 2] *= np.exp(1j * phase)  # 1j to jednostka urojona
    return md


def observables(md, mass, ordering):
    """Zwróć dwie różnice kwadratów mas w eV² i trzy sin²θ z (24)-(25)."""
    # (28) Dla M1 ≈ M2 mamy m_ν ≈ m_D^T m_D / M1. Operator @ mnoży macierze.
    # .T oznacza transpozycję, a mnożnik 10^9 zamienia GeV na eV.
    light = (md.T @ md) * (1e9 / mass)

    # .conj().T to sprzężenie hermitowskie. Macierz m_ν† m_ν ma rzeczywiste
    # wartości własne m_i² i wektory własne tworzące kolumny macierzy mieszania U.
    mass_squared, mixing = np.linalg.eigh(light.conj().T @ light)
    if ordering == "IH":
        # eigh sortuje od najmniejszej masy. W IH to kolejność 3, 1, 2.
        indices = [1, 2, 0]
        mass_squared = mass_squared[indices]
        mixing = mixing[:, indices]

    m1_sq, m2_sq, m3_sq = mass_squared
    delta_21 = m2_sq - m1_sq
    delta_31 = abs(m3_sq - m1_sq)
    # Odczytujemy kąty z elementów U w (25).
    probability = abs(mixing) ** 2
    sin2_13 = probability[0, 2]
    sin2_12 = probability[0, 1] / (1 - sin2_13)
    sin2_23 = probability[1, 2] / (1 - sin2_13)
    return delta_21, delta_31, sin2_12, sin2_23, sin2_13


def cp_asymmetries(md, r):
    """Oblicz ε1 i ε2 ze wzoru (10). r = (M2 - M1)/M1 jest parametrem z (27)."""
    # h = y_D y_D†. Masy i szerokości rozpadów wyrażamy w jednostkach M1.
    h = (md @ md.conj().T) / VEV**2
    masses = (1.0, 1.0 + r)
    widths = np.real(np.diag(h)) * masses / (8 * np.pi)  # (13)

    # (M2² - M1²)/M1² = (1+r)² - 1. Po rozwinięciu zachowujemy dokładność
    # również dla r tak małego, że komputer zaokrągla 1+r do 1.
    mass_difference = r * (2 + r)
    epsilon = []
    for i, j in [(0, 1), (1, 0)]:
        mi = masses[i]
        mj = masses[j]
        difference = mass_difference if i == 0 else -mass_difference
        ratio = (mj / mi) ** 2
        # Rys. 2 i (11)-(12). V_j poprawia wierzchołek rozpadu, S_j opisuje
        # mieszanie prawie równych stanów. Szerokość Γ_j ogranicza rezonans.
        vertex = 2 * ratio * ((1 + ratio) * np.log1p(1 / ratio) - 1)
        mixing = mj**2 * difference / (difference**2 + (mi * widths[j]) ** 2)
        # W (10) bierzemy część urojoną kwadratu h_ij. Dla rzeczywistych
        # sprzężeń jest zerowa i znika źródło asymetrii CP.
        cp_factor = np.imag(h[i, j] ** 2) / (h[i, i].real * h[j, j].real)
        epsilon_i = -mi * widths[j] / mj**2 * (vertex / 2 + mixing) * cp_factor
        epsilon.append(epsilon_i)
    return np.array(epsilon)
