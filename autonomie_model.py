"""
Phase 3 - Modèle 2 : prédiction de l'autonomie restante (en minutes)
Comparaison : formule classique (énergie restante / courant moyen) vs Random Forest.
Évaluation sur val.csv.
"""
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

CAPACITE_AH = 3.0
FEATURES = ["soc_true", "i_moy_1min", "i_moy_5min", "power_w",
            "v_moy_1min", "temp_lissee"]


def preparer(df):
    """Garde les décharges qui vont jusqu'au bout et calcule l'autonomie vraie."""
    parts = []
    for _, c in df.groupby("cycle_id"):
        fin = c.iloc[-1]
        est_decharge = c.current_true.mean() > 0
        va_jusqu_au_bout = fin.soc_true < 0.06 or fin.voltage_true < 2.9
        if est_decharge and va_jusqu_au_bout:
            c = c.copy()
            c["autonomie_min"] = (fin.time_s - c.time_s) / 60
            parts.append(c)
    return pd.concat(parts, ignore_index=True)


train = preparer(pd.read_csv("train.csv"))
val = preparer(pd.read_csv("val.csv"))
print(f"Cycles de décharge complets : train = {train.cycle_id.nunique()}, "
      f"val = {val.cycle_id.nunique()}")


# ---------------- 1. Méthode classique ----------------
def autonomie_classique(df):
    """Autonomie = capacité restante / courant moyen sur 5 min (en minutes)."""
    i = df.i_moy_5min.clip(lower=0.1)
    return df.soc_true * CAPACITE_AH / i * 60


# ---------------- 2. Random Forest ----------------
modele = RandomForestRegressor(n_estimators=60, min_samples_leaf=30,
                               n_jobs=-1, random_state=0)
modele.fit(train[FEATURES], train.autonomie_min)
joblib.dump(modele, "modele_autonomie.joblib", compress=3)

y = val.autonomie_min
est_cl = autonomie_classique(val)
est_rf = pd.Series(modele.predict(val[FEATURES]), index=val.index)


def metriques(nom, y_vrai, y_est):
    mae = mean_absolute_error(y_vrai, y_est)
    rmse = np.sqrt(mean_squared_error(y_vrai, y_est))
    r2 = r2_score(y_vrai, y_est)
    print(f"{nom:28s} MAE = {mae:6.2f} min   RMSE = {rmse:6.2f} min   R2 = {r2:.4f}")


print("\n=== AUTONOMIE : comparaison sur l'ensemble de validation ===")
metriques("Formule classique", y, est_cl)
metriques("Random Forest", y, est_rf)

print("\n=== MAE par scénario (minutes) ===")
tab = pd.DataFrame({
    "classique": (y - est_cl).abs().groupby(val.scenario).mean(),
    "random_forest": (y - est_rf).abs().groupby(val.scenario).mean(),
}).round(2)
print(tab.to_string())

# ---------------- 3. Graphiques ----------------
fig, ax = plt.subplots(1, 2, figsize=(13, 5))

cid = val[val.scenario == "decharge_variable"].cycle_id.iloc[0]
m = val.cycle_id == cid
t = val.loc[m, "time_s"] / 60
ax[0].plot(t, y[m], "k", lw=2, label="Autonomie vraie")
ax[0].plot(t, est_cl[m], "tab:orange", label="Formule classique")
ax[0].plot(t, est_rf[m], "tab:blue", lw=0.8, label="Random Forest")
ax[0].set_title(f"Autonomie restante : cycle {cid} (décharge variable)")
ax[0].set_xlabel("Temps (min)")
ax[0].set_ylabel("Autonomie restante (min)")
ax[0].legend()

ax[1].scatter(y, est_rf, s=1, alpha=0.2)
lim = [0, y.max()]
ax[1].plot(lim, lim, "r--")
ax[1].set_title("Random Forest : autonomie estimée vs vraie")
ax[1].set_xlabel("Autonomie vraie (min)")
ax[1].set_ylabel("Autonomie estimée (min)")

for a in ax:
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("resultats_autonomie.png", dpi=120)
plt.show()