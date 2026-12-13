"""Jeden punkt czerwonej krzywej z rys. 3. Uruchom: python3 temp.py."""
from rates import Benchmark, ThermalRates
from boltzmann import baryon_response

# 1. Wybieramy parametry z (19). Wszystkie masy są w GeV.
model = Benchmark(mass=2000.0, mz=3000.0, alpha_bl=0.006, tsph=150.0)
epsilon = 0.01  # ε1 z (9): przewaga rozpadów na leptony nad rozpadami na antyleptony
q = 1e-10       # q = y_D² z (18), więc na osi poziomej log10(q) = -10

# 2. Przygotowujemy całki termiczne (36)-(46) dla kolejnych temperatur.
# Zależność od q program dopisze podczas składania równania (8).
rates = ThermalRates(model)

# 3. Rozwiązujemy (8) z warunkami (20) aż do z_sph = M1/T_sph.
# [q] to lista sprzężeń dla jednego neutrina. [0] wybiera pierwszy wynik.
# Wynik zawiera już czynnik 28/79 z (21), a obliczono go dla ε1 = 1.
response = baryon_response(rates, [q])[0]

# 4. Źródło w (8) jest proporcjonalne do ε1, więc mnożymy przez właściwe ε1.
yb = epsilon * response
print(yb)       # Y_B ze znakiem z równania (8), około -9.79 * 10^(-10)
print(abs(yb))  # |Y_B| na osi logarytmicznej rys. 3
