"""
Phase 2 - Étape 3 : variables utiles (feature engineering)
Lit dataset_bms.csv et écrit dataset_features.csv
"""
import pandas as pd

PAS_S = 10                      # 1 ligne toutes les 10 s dans le dataset
W_1MIN = 60 // PAS_S            # 6 points  = 1 minute
W_5MIN = 300 // PAS_S           # 30 points = 5 minutes


def add_features(df):
    df = df.sort_values(["cycle_id", "time_s"]).copy()
    g = df.groupby("cycle_id")

    # Puissance instantanée (W) à partir des MESURES bruitées
    df["power_w"] = df["voltage"] * df["current"]

    # Moyennes glissantes (par cycle, pour ne pas mélanger deux cycles)
    df["i_moy_1min"] = g["current"].transform(lambda s: s.rolling(W_1MIN, min_periods=1).mean())
    df["i_moy_5min"] = g["current"].transform(lambda s: s.rolling(W_5MIN, min_periods=1).mean())
    df["v_moy_1min"] = g["voltage"].transform(lambda s: s.rolling(W_1MIN, min_periods=1).mean())

    # Température lissée puis dérivée (°C par minute)
    df["temp_lissee"] = g["temp"].transform(lambda s: s.rolling(W_1MIN, min_periods=1).mean())
    d = df.groupby("cycle_id")["temp_lissee"].diff() / (PAS_S / 60)
    df["dT_dt"] = d.fillna(0.0)

    return df


if __name__ == "__main__":
    data = pd.read_csv("dataset_bms.csv")
    out = add_features(data).round(4)
    out.to_csv("dataset_features.csv", index=False)

    print("Fichier créé : dataset_features.csv")
    print(f"Lignes : {len(out)} | Colonnes : {out.shape[1]}")
    print("\nNouvelles colonnes (résumé) :")
    cols = ["power_w", "i_moy_1min", "i_moy_5min", "v_moy_1min", "temp_lissee", "dT_dt"]
    print(out[cols].describe().loc[["mean", "min", "max"]].round(2).to_string())
    print("\nValeurs manquantes :", int(out.isna().sum().sum()))