"""
Phase 2 - Génération du dataset
Étape 1 : générer UN cycle aléatoire avec des conditions variées.
"""
import numpy as np
import pandas as pd
from battery_sim import (Params, simulate, profile_constant, profile_variable,
                         profile_fast_discharge, profile_overheat, profile_charge)

SCENARIOS = ["decharge_constante", "decharge_variable", "decharge_rapide",
             "surchauffe", "charge"]


def random_cycle(rng, cycle_id):
    """Génère un cycle avec des conditions aléatoires. Retourne un DataFrame."""
    scenario = rng.choice(SCENARIOS)

    # Conditions aléatoires
    t_amb = rng.uniform(15, 40)          # température ambiante (°C)
    rth = rng.uniform(6, 14)             # qualité du refroidissement
    soc0 = rng.uniform(0.6, 1.0)         # SOC de départ (décharge)
    duration = 4 * 3600

    # Paramètres de cette batterie (copie de Params avec valeurs modifiées)
    p = type("P", (Params,), {"t_amb": t_amb, "rth": rth})

    # Profil de courant selon le scénario
    if scenario == "decharge_constante":
        current = profile_constant(duration, rng.uniform(0.5, 2.5))
    elif scenario == "decharge_variable":
        current = profile_variable(duration, seed=int(rng.integers(1_000_000)))
    elif scenario == "decharge_rapide":
        current = profile_fast_discharge(duration, rng.uniform(3.5, 5.0))
    elif scenario == "surchauffe":
        current = profile_overheat(duration, rng.uniform(5.0, 7.0))
        p = type("P", (Params,), {"t_amb": rng.uniform(30, 40),
                                  "rth": rng.uniform(10, 16)})
        t_amb = p.t_amb
    else:  # charge
        current = profile_charge(duration, -rng.uniform(0.5, 2.0))
        soc0 = rng.uniform(0.05, 0.5)

    df = simulate(current, soc0=soc0, t0=t_amb, p=p,
                  seed=int(rng.integers(1_000_000)))
    df.insert(0, "cycle_id", cycle_id)
    df.insert(1, "scenario", scenario)
    return df


def etat_thermique(temp_true):
    """Étiquette : 0 = normal, 1 = avertissement (>= 45 °C), 2 = critique (>= 60 °C)."""
    return np.select([temp_true >= 60, temp_true >= 45], [2, 1], default=0)


def generate_dataset(n_cycles=400, seed=2026, pas_s=10):
    """Génère n_cycles, garde 1 point sur `pas_s` secondes, ajoute l'étiquette."""
    rng = np.random.default_rng(seed)
    cycles = []
    for k in range(n_cycles):
        df = random_cycle(rng, cycle_id=k)
        df = df.iloc[::pas_s].copy()                 # allège le fichier
        df["etat_thermique"] = etat_thermique(df["temp_true"].to_numpy())
        cycles.append(df)
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{n_cycles} cycles générés")
    return pd.concat(cycles, ignore_index=True)


if __name__ == "__main__":
    data = generate_dataset(n_cycles=400)
    data = data.round(4)
    data.to_csv("dataset_bms.csv", index=False)

    print("\nDataset sauvegardé : dataset_bms.csv")
    print(f"Lignes : {len(data)} | Cycles : {data.cycle_id.nunique()}")
    print("\nCycles par scénario :")
    print(data.groupby("scenario").cycle_id.nunique().to_string())
    print("\nRépartition des états thermiques (% des lignes) :")
    print((data.etat_thermique.value_counts(normalize=True).sort_index() * 100).round(1).to_string())