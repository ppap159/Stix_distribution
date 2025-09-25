import matplotlib.pyplot as plt
import numpy as np
import math
import pandas as pd

def calc_distribution(power_input):
    # Constants
    k_B = 1.38e-16       # Boltzmann constant (erg/K)
    pi = math.pi
    coulomb_log = 17.0   # Coulomb logarithm
    epsilon = 2.0 / (3.0 * pi ** 0.5)

    # Electron parameters
    n_e = (5/3) * 1e13
    kT_e = 4e3 * 1.6e-12
    T_e = 4e3 * 11604
    m_e = 9.1e-28
    e_charge = -4.8e-10

    # D ion
    n_D = 2.5e12
    m_D = 2 * 1.674e-24
    z_D = 1.0

    # T ion
    n_T = 5.0e13
    kT_T = 4.0e3 * 1.6e-12
    T_T = 4.0e3 * 11604
    m_T = 3 * 1.674e-24
    z_T = 1.0
    # Dimensionless parameters
    l_T = (m_T / (2.0 * kT_T)) ** 0.5
    l_e = (m_e / (2.0 * kT_e)) ** 0.5
    R_T = n_T * z_T**2 * l_T / (n_e * l_e)

    ksi = (m_D * power_input) * ((2.0 * kT_e) / m_e)**0.5 / \
          (8 * pi**0.5 * n_e * n_D * z_D**2 * e_charge**4 * coulomb_log)

    E_j = (m_D * kT_T / m_T) * ((1.0 + R_T + ksi) / (2.0 * epsilon * (1.0 + ksi)))**(2.0/3.0)

    # Loop over energy values
    E_keV = np.arange(-0.999999999 + 1, 151, 1)
    Fv = []
    Teff = []

    for E in E_keV:
        E_cgs = E * 1.6e-12 * 1000
        x = E_cgs / E_j

        ekTeff = 1/(kT_e*(1+ksi))*(1+R_T*(T_e-T_T+ksi*T_e)/(T_T*(1+R_T+ksi))/(1+x**1.5))
        Teff.append(ekTeff)

        Hx = 2/x * ((1.0/6.0) * math.log((1 - x**0.5 + x) / (1 + 2*x**0.5 + x)) + 
                    (1/(3**0.5)) * ((pi/6.0) + math.atan((2*x**0.5 - 1)/(3**0.5))))

        lnFv = -(E_cgs / (kT_e * (1.0 + ksi))) * \
               (1.0 + (R_T * (T_e - T_T + ksi*T_e) * Hx / (T_T * (1.0 + R_T + ksi))))
        Fv.append(np.exp(lnFv))

    return E_keV, Fv, ksi

# ====== 绘图部分 ======
plt.figure(figsize=(8,6))

power_values = [0,
                4246174.2716167215/10,
                4246174.2716167215/10*3,
                4246174.2716167215]

labels = [r"$\xi=0$", r"$\xi=10$", r"$\xi=30$", r"$\xi=100$"]

for P, lbl in zip(power_values, labels):
    E_keV, Fv, ksi = calc_distribution(P)
    plt.semilogy(E_keV, Fv, label=lbl)

plt.ylim(5e-5, 2)
plt.xlim(0, 180)
plt.title("Distribution Function vs Energy", fontsize=16)
plt.xlabel("E (keV)", fontsize=14)
plt.ylabel("Fv", fontsize=14)
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.7)
plt.show()
