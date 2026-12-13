"""Od przekrojów czynnych do współczynników równania (8) w pracy Iso i in.

Zacznij od metody coefficients na końcu pliku. Pozostałe metody
obliczają potrzebne jej gęstości reakcji γ.
Wszystkie energie podajemy w GeV. Y oznacza gęstość liczby cząstek n
podzieloną przez gęstość entropii s. γ liczy zdarzenia na objętość i czas.
"""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import kv, roots_legendre

PI = np.pi
VEV = 174.0  # wartość oczekiwana pola Higgsa, m_D = y_D * VEV
MPLANCK = 1.2209e19  # masa Plancka bez redukcji


@dataclass(frozen=True)
class Benchmark:
    """Domyślne masy i sprzężenie z (19). Pozostałe liczby to założenia obliczeń."""

    mass: float = 2000.0  # M1, masa ciężkiego neutrina
    mz: float = 3000.0    # masa nowego bozonu Z'
    alpha_bl: float = 0.006
    tsph: float = 150.0   # temperatura wyłączenia sfaleronów, (21)
    gstar: float = 100.0  # stałe g* dla energii i entropii
    keep_pole: bool = False  # True zachowuje cały pik z (39)
    mh: float = 125.0     # masa Higgsa regulująca rozpraszanie w (44)
    mt: float = 173.0     # masa kwarku top

    @property
    def z_end(self):
        return self.mass / self.tsph

    @cached_property
    def majorana_yukawa(self):
        # (3) i (5) wyznaczają sprzężenie y_N ze skalarem Φ.
        gauge_coupling = np.sqrt(4 * PI * self.alpha_bl)
        vbl = self.mz / (2 * gauge_coupling)
        return np.sqrt(2) * self.mass / vbl


def panels(edges, order):
    """Przybliż całkę sumą wartości funkcji w wybranych punktach razy wagi."""
    # Metoda Gaussa-Legendre'a podaje punkty i wagi na [-1, 1].
    # Przenosimy je na każdy przedział [left, right] i łączymy w dwie listy.
    nodes, weights = roots_legendre(order)
    edges = np.unique(edges)  # sortuje granice i usuwa powtórzenia
    all_nodes = []
    all_weights = []
    for left, right in zip(edges[:-1], edges[1:]):
        half_width = (right - left) / 2
        all_nodes.append(left + half_width * (1 + nodes))
        all_weights.append(half_width * weights)
    return np.concatenate(all_nodes), np.concatenate(all_weights)


class ThermalRates:
    """Oblicz γ dla wielu temperatur raz, przed rozwiązywaniem równania (8)."""

    def __init__(self, p, z_start=0.01, grid=200, order=14):
        self.p = p
        self.order = order
        # z = M1/T. Punkty rozmieszczamy równomiernie na osi log(z).
        self.z = np.geomspace(z_start, p.z_end, grid)
        self.logz = np.log(self.z)
        z = self.z
        temperature = p.mass / z
        entropy = (2 * PI**2 / 45) * p.gstar * temperature**3
        hubble_m = 1.66 * np.sqrt(p.gstar) * p.mass**2 / MPLANCK
        self.prefactor = z / (entropy * hubble_m)  # z / [s H(M1)] w (8)

        # kv(n, z) oblicza funkcję Bessela K_n(z). Rozkład Maxwella-Boltzmanna
        # daje poniższe Y_l^eq i Y_N^eq dla dwóch stanów wewnętrznych.
        self.k12 = kv(1, z) / kv(2, z)
        self.yl = 45 / (PI**4 * p.gstar)
        self.yn = self.yl * z**2 * kv(2, z) / 2

        # Diagram 1 na rys. 1. Z (36) γ_D = n_N^eq (K1/K2) Γ.
        # n_N^eq = s Y_N^eq, a z (18) Γ = q M1/(8π), gdzie q = y_D².
        # Czynnik q wstawiamy dopiero w coefficients, bo zmienia się na rys. 3.
        self.decay = entropy * self.yn * self.k12 * p.mass / (8 * PI)

        # W (37) litera s oznacza kwadrat energii zderzenia. Po podstawieniu
        # x = s/M1² mamy ds = M1² dx oraz sqrt(s)/T = z sqrt(x).
        self.thermal_norm = temperature * p.mass**3 / (64 * PI**4)
        self._prepare_scattering_grid(z_start)
        self._pair_reactions()
        self._other_scatterings()

    def _prepare_scattering_grid(self, z_start):
        p = self.p
        # (45)-(46) Rezonans Z' jest przy x = y. Rozpad Z' na NN jest
        # możliwy dopiero dla m_Z' > 2 M1, czyli y > 4.
        self.y = (p.mz / p.mass) ** 2
        phase_space = max(1 - 4 / self.y, 0) ** 1.5
        width_z = p.alpha_bl * p.mz / 6 * (13 + 3 * phase_space)
        self.pole_width = np.sqrt(self.y) * width_z / p.mass

        # Dodajemy granice przy progach reakcji i zagęszczamy siatkę wokół Z'.
        # Przy sqrt(s)/T > 50 wkład K1 jest już wykładniczo mały.
        max_x = (50 / z_start) ** 2
        energy_grid = np.geomspace(1e-7, max_x, 155)
        offsets = np.array([-64, -16, -4, -1, 0, 1, 4, 16, 64])
        pole_edges = self.y + self.pole_width * offsets
        edges = np.concatenate(([0.0, 0.5, 1.0, 1.5, 4.0], energy_grid, pole_edges[pole_edges > 0]))
        self.x, weights = panels(edges, self.order)
        self.weights = self.kernel(self.x, weights)

    def kernel(self, x, weights):
        """Wszystkie czynniki całki (37) oprócz przekroju zredukowanego σ̂."""
        root = np.sqrt(x)
        # Wiersz = ustalona temperatura, kolumna = ustalona energia zderzenia.
        # [:, None] tworzy kolumnę, aby pomnożyć każde z przez każde sqrt(x).
        argument = self.z[:, None] * root
        return self.thermal_norm[:, None] * kv(1, argument) * (root * weights)

    def _pair_reactions(self):
        # Diagramy 6 i 7. Na wejściu są dwa N, więc sqrt(s) musi przekraczać 2 M1.
        allowed = self.x > 4
        x = self.x[allowed]
        weights = self.weights[:, allowed]
        beta = np.sqrt(1 - 4 / x)
        # (42) log[(1-β)/(1+β)] w postaci dokładniejszej dla β bliskiego 1.
        log_ratio = -2 * np.arccosh(np.sqrt(x) / 2)
        bracket = (x - 4) / 2 + (x - 4) ** 2 / (x**2 * beta) * log_ratio
        sigma_scalar = self.p.majorana_yukawa**4 / (8 * PI) * beta**2 * bracket

        # (45) W mianowniku widać pik pochodzący od wymiany Z'.
        numerator = 104 * PI / 3 * self.p.alpha_bl**2 * np.sqrt(x) * (x - 4) ** 1.5
        sigma_gauge = numerator / ((x - self.y) ** 2 + self.pole_width**2)

        # Operator @ sumuje iloczyny wag i przekrojów po energiach.
        # Wynikiem każdej całki jest jedna wartość γ na temperaturę.
        self.scalar = weights @ sigma_scalar  # γ_N,t,Φ
        self.gauge = weights @ sigma_gauge    # γ_Z'

    def _other_scatterings(self):
        # Diagramy 2 i 3. Jedno N na wejściu oznacza próg x = 1.
        # (43)-(44) Używamy M_W = g_2 VEV/√2. Czynnik q dodamy później.
        allowed = self.x > 1
        x = self.x[allowed]
        weights = self.weights[:, allowed]
        coefficient = 3 / (4 * PI) * (self.p.mt / VEV) ** 2
        regulator = (self.p.mh / self.p.mass) ** 2  # y' z (44)
        sigma_hs = coefficient * (1 - 1 / x) ** 2
        # log1p(a) oblicza ln(1+a) dokładnie także dla małego a.
        sigma_ht = coefficient * ((x - 1) + np.log1p((x - 1) / regulator)) / x
        self.hs = weights @ sigma_hs
        self.ht = weights @ sigma_ht

        # Diagram 5, (41). Lekkie cząstki na wejściu, więc używamy całej siatki.
        x = self.x
        sigma_nt = (x / (2 * (x + 1)) + np.log1p(x) / (x + 2)) / (2 * PI)
        self.nt = self.weights @ sigma_nt  # γ_N,t bez czynnika q²

    @staticmethod
    def sigma_n(x, offset, width):
        """Diagram 4, (39)-(40). Przekrój σ̂_N bez wspólnego czynnika q²."""
        # offset = x - 1, width = Γ1/M1. Zapisujemy 1/D1 bez dzielenia przez x-1.
        inverse_d = offset / (offset**2 + width**2)
        log = np.log1p(x)
        regular = x - log
        interference = 2 * inverse_d * (x - (x + 1) * log)
        resonance = 0.5 * (x * inverse_d) ** 2
        return (regular + interference + resonance) / (2 * PI * x)

    def neutrino_s(self, q):
        """Całka (37) dla γ_N. Rozdzielamy okolice rezonansu i resztę."""
        width = q / (8 * PI)
        outside = (self.x < 0.5) | (self.x > 1.5)
        x = self.x[outside]
        total = self.weights[:, outside] @ self.sigma_n(x, x - 1, width)

        # Γ1/M1 może być rzędu 10^(-18). Komputer zaokrągla wtedy 1 + width
        # do 1. Dlatego osobno pamiętamy odległość od piku po obu stronach.
        points = max(4, int(np.log10(0.5 / width)) + 2)
        edges = np.concatenate(([0.0], np.geomspace(width, 0.5, points)))
        distance, weights = panels(edges, self.order)
        for offset in (-distance, distance):
            x = 1 + offset
            total += self.kernel(x, weights) @ self.sigma_n(x, offset, width)
        rate = q**2 * total

        # Wybór tej implementacji. Rzeczywiste pośrednie N uwzględniamy już
        # w rozpadach i reakcjach odwrotnych. W przybliżeniu wąskiego rezonansu
        # całka z (1/D1)² daje π/(2 width), czyli w (39) wkład γ_D/8 do γ_N.
        # Iso nie podaje tej procedury. Opcja --keep-pole zachowuje pełne (39).
        if not self.p.keep_pole:
            rate -= q * self.decay / 8
        return rate

    def coefficients(self, couplings, gauge, scalar, full):
        """Złóż współczynniki (8) i zwróć funkcję obliczającą je dla dowolnego z."""
        # Rys. 3. Niebieska krzywa pomija γ_Z', zielona pomija też γ_N,t,Φ.
        gamma_pair = np.zeros_like(self.z)
        if gauge:
            gamma_pair += self.gauge
        if scalar:
            gamma_pair += self.scalar
        pair_loss = self.prefactor * gamma_pair / self.yn
        channels = [self.k12, pair_loss]

        # Dla dwóch niemal równych mas używamy wspólnego Y_N^eq jak w (23).
        # Wydrukowane (23) zawiera rozpady i Z'. W tekście pod wzorem autorzy
        # uwzględniają wszystkie diagramy z rys. 1. Dlatego domyślnie dodajemy
        # każdemu N_i rozpraszania z (8). --leading zostawia rozpady i obie
        # reakcje par NN, w tym także skalar Φ, jeśli scalar=True.
        for q in couplings:
            gamma_d = q * self.decay
            gamma_hs = np.zeros_like(self.z)
            gamma_ht = np.zeros_like(self.z)
            gamma_n = np.zeros_like(self.z)
            gamma_nt = np.zeros_like(self.z)
            if full:
                # Diagramy 2 i 3: wymiana Higgsa, kanały s oraz t.
                gamma_hs = q * self.hs
                gamma_ht = q * self.ht
                # Diagramy 4 i 5: wymiana N między lekkimi cząstkami.
                # Zmieniają liczbę leptonową o 2 i nie zużywają zewnętrznego N.
                gamma_n = self.neutrino_s(q)
                gamma_nt = q**2 * self.nt

            # Pierwsza linia (8). Dzielimy przez Y_N^eq, bo w boltzmann.py
            # rozwiązujemy równanie dla δ = Y_N/Y_N^eq - 1.
            single_loss = self.prefactor * (gamma_d + 2 * gamma_hs + 4 * gamma_ht) / self.yn

            # Druga linia (8). Źródło to -ε_i δ_i decay_source.
            # Współczynnik przy Y_(B-L) rozbijamy na część dla δ = 0
            # i poprawkę δ * washout_hs, bo przed γ_h,s stoi (1 + δ).
            decay_source = self.prefactor * gamma_d
            washout_rates = gamma_d / 2 + 2 * (gamma_n + gamma_nt + gamma_ht) + gamma_hs
            washout_eq = self.prefactor * washout_rates / self.yl
            washout_hs = self.prefactor * gamma_hs / self.yl
            channels.extend([single_loss, decay_source, washout_eq, washout_hs])

        # Solver pyta też o z pomiędzy punktami siatki. Interpolujemy logarytmy,
        # bo współczynniki zmieniają się o wiele rzędów wielkości. Pomijamy
        # wyłączone kanały, żeby nie obliczać log(0).
        values = np.array(channels)
        active = np.any(values != 0, axis=1)
        spline = CubicSpline(self.logz, np.log(values[active]), axis=1)

        def evaluate(z):
            result = np.zeros(len(values))
            result[active] = np.exp(spline(np.log(z)))
            return result

        return evaluate
