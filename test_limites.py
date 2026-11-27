"""
Phase 7 - Tests des cas limites du BMS virtuel.
Pour chaque scénario : erreur sur le SOC, température max et alertes générées.
"""
import numpy as np
import pandas as pd
from battery_sim import (Params, simulate, profile_constant, profile_variable,
                         profile_overheat)
from bms import BMS

DT = 10
N = 4 * 3600 // DT


def params(**kw):
    return type("P", (Params,), kw)


def spike_temperature(mesures, t_min, valeur):
    """Simule un capteur de température défaillant : un seul point aberrant."""
    m = mesures.copy()
    k = int(t_min * 60 / DT)
    m.loc[m.index[k], "temp"] += valeur
    return m


SCENARIOS = {
    "1. Référence (25 °C)": lambda: simulate(profile_variable(N, seed=5), dt=DT, seed=1),
    "2. Batterie presque vide": lambda: simulate(profile_constant(N, 1.0), soc0=0.08, dt=DT, seed=2),
    "3. Froid (0 °C)": lambda: simulate(profile_constant(N, 2.0), t0=0.0, dt=DT,
                                        p=params(t_amb=0.0), seed=3),
    "4. Chaleur (45 °C ambiant)": lambda: simulate(profile_constant(N, 2.0), t0=45.0, dt=DT,
                                                   p=params(t_amb=45.0), seed=4),
    "5. Capteurs 5x plus bruités": lambda: simulate(profile_variable(N, seed=5), dt=DT, seed=1,
                                                    p=params(noise_v=0.025, noise_i=0.10, noise_t=1.0)),
    "6. Capteur T défaillant (+25 °C)": lambda: spike_temperature(
        simulate(profile_variable(N, seed=5), dt=DT, seed=1), 30, 25.0),
    "7. Surchauffe": lambda: simulate(profile_overheat(N, i=6.0), t0=35.0, dt=DT,
                                      p=params(rth=12.0, t_amb=35.0), seed=2),
}

lignes = []
for nom, fabrique in SCENARIOS.items():
    mesures = fabrique()
    bms = BMS(dt_s=DT)
    for r in mesures.itertuples(index=False):
        bms.step(r.time_s, r.voltage, r.current, r.temp)
    h, a = bms.df_historique(), bms.df_alertes()

    erreur_soc = (h.soc.to_numpy() - mesures.soc_true.to_numpy()).__abs__().mean() * 100
    t_max = mesures.temp_true.max()
    crit = a[(a.type == "Température") & (a.niveau == "Critique")] if len(a) else a
    faux_critique = len(crit) > 0 and t_max < 58         # critique alors que T réelle < 58 °C
    manque_critique = t_max >= 62 and len(crit) == 0     # surchauffe réelle non détectée
    lignes.append({
        "Scénario": nom,
        "Durée (min)": round(mesures.time_s.iloc[-1] / 60),
        "Erreur SOC (%)": round(erreur_soc, 2),
        "T max (°C)": round(t_max, 1),
        "Nb alertes": len(a),
        "Faux critique": "OUI" if faux_critique else "non",
        "Critique manqué": "OUI" if manque_critique else "non",
    })

print(pd.DataFrame(lignes).to_string(index=False))