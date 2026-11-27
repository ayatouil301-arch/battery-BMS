"""
Phase 3 - Modèle 1 : estimation du SOC
Comparaison : comptage de Coulomb (méthode classique) vs Random Forest (IA).
Évaluation sur val.csv (le test sera utilisé une seule fois, à la fin).
"""
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PAS_S = 10
CAPACITE_AH = 3.0
FEATURES = ["voltage", "current", "temp", "power_w",
            "v_moy_1min", "i_moy_1min", "i_moy_5min", "temp_lissee"]

train = pd.read_csv("train.csv")
val = pd.read_csv("val.csv")


# ---------------- 1. Méthode classique : comptage de Coulomb ----------------
def coulomb_counting(df, erreur_initiale=0.0):
    """SOC estimé en intégrant le courant MESURÉ (bruité), cycle par cycle."""
    soc = pd.Series(index=df.index, dtype=float)
    for _, c in df.groupby("cycle_id"):
        soc0 = c.soc_true.iloc[0] + erreur_initiale
        charge_ah = (c.current * PAS_S / 3600).cumsum() - c.current.iloc[0] * PAS_S / 3600
        soc.loc[c.index] = np.clip(soc0 - charge_ah / CAPACITE_AH, 0, 1)
    return soc


def metriques(nom, y_vrai, y_est):
    mae = mean_absolute_error(y_vrai, y_est) * 100
    rmse = np.sqrt(mean_squared_error(y_vrai, y_est)) * 100
    r2 = r2_score(y_vrai, y_est)
    print(f"{nom:42s} MAE = {mae:5.2f} %   RMSE = {rmse:5.2f} %   R2 = {r2:.4f}")


# ---------------- 2. Méthode IA : Random Forest ----------------
modele = RandomForestRegressor(n_estimators=60, min_samples_leaf=30,
                               n_jobs=-1, random_state=0)
modele.fit(train[FEATURES], train.soc_true)
joblib.dump(modele, "modele_soc.joblib", compress=3)

soc_rf = modele.predict(val[FEATURES])
soc_cc_ideal = coulomb_counting(val, erreur_initiale=0.0)
soc_cc_err = coulomb_counting(val, erreur_initiale=0.05)

print("=== SOC : comparaison sur l'ensemble de validation ===")
metriques("Coulomb (SOC initial connu)", val.soc_true, soc_cc_ideal)
metriques("Coulomb (SOC initial faux de +5 %)", val.soc_true, soc_cc_err)
metriques("Random Forest", val.soc_true, soc_rf)

print("\n=== Importance des variables (Random Forest) ===")
imp = pd.Series(modele.feature_importances_, index=FEATURES).sort_values(ascending=False)
print((imp * 100).round(1).to_string())

# ---------------- 3. Graphiques ----------------
fig, ax = plt.subplots(1, 2, figsize=(13, 5))

cid = val[val.scenario == "decharge_variable"].cycle_id.iloc[0]
m = val.cycle_id == cid
t = val.loc[m, "time_s"] / 60
ax[0].plot(t, val.loc[m, "soc_true"] * 100, "k", lw=2, label="SOC vrai")
ax[0].plot(t, soc_cc_err[m] * 100, "tab:orange", label="Coulomb (+5 % au départ)")
ax[0].plot(t, soc_rf[m] * 100, "tab:blue", lw=0.8, label="Random Forest")
ax[0].set_title(f"Estimation du SOC : cycle {cid} (décharge variable)")
ax[0].set_xlabel("Temps (min)")
ax[0].set_ylabel("SOC (%)")
ax[0].legend()

ax[1].scatter(val.soc_true * 100, soc_rf * 100, s=1, alpha=0.2)
ax[1].plot([0, 100], [0, 100], "r--")
ax[1].set_title("Random Forest : SOC estimé vs SOC vrai")
ax[1].set_xlabel("SOC vrai (%)")
ax[1].set_ylabel("SOC estimé (%)")

for a in ax:
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("resultats_soc.png", dpi=120)
plt.show()