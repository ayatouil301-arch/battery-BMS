"""
Scénarios de simulation pour l'interface (sans Streamlit : testable seul).
"""
import numpy as np
from battery_sim import (Params, simulate, profile_variable, profile_fast_discharge,
                         profile_overheat, profile_charge)

DT = 10                          # pas de temps du BMS (secondes)
N = 4 * 3600 // DT               # 4 heures maximum


class PoorCooling(Params):
    rth = 12.0
    t_amb = 35.0


SCENARIOS = {
    "Décharge normale": "Courant variable (usage courant)",
    "Décharge rapide": "Courant élevé (4,5 A)",
    "Surchauffe": "Courant 6 A, mauvais refroidissement",
    "Charge": "Charge à 1,5 A depuis 10 % de SOC",
}


def mesures_scenario(nom, seed=0):
    """Retourne le DataFrame des mesures (voltage, current, temp, time_s...)."""
    if nom == "Décharge normale":
        return simulate(profile_variable(N, seed=seed), dt=DT, seed=seed)
    if nom == "Décharge rapide":
        return simulate(profile_fast_discharge(N, 4.5), dt=DT, seed=seed)
    if nom == "Surchauffe":
        return simulate(profile_overheat(N, i=6.0), t0=35.0, dt=DT,
                        p=PoorCooling, seed=seed)
    if nom == "Charge":
        return simulate(profile_charge(N, -1.5), soc0=0.1, dt=DT, seed=seed)
    raise ValueError(nom)