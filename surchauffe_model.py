"""
Phase 3 - Modèle 3 : détection ANTICIPÉE de la surchauffe
Objectif : prédire l'état thermique dans 2 minutes (0 normal, 1 avertissement, 2 critique).
Comparaison : règle simple (température actuelle) vs extrapolation vs Random Forest.
Évaluation sur val.csv.
"""
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

PAS_S = 10
HORIZON_MIN = 2
DECALAGE = HORIZON_MIN * 60 // PAS_S          # 12 lignes = 2 minutes
FEATURES = ["temp", "temp_lissee", "dT_dt", "i_moy_1min", "i_moy_5min", "power_w"]
NOMS = ["Normal", "Avertissement", "Critique"]


def etat(temp):
    return np.select([temp >= 60, temp >= 45], [2, 1], default=0)


def preparer(df):
    """Ajoute l'état thermique réel dans 2 minutes (cible), cycle par cycle."""
    df = df.copy()
    df["etat_futur"] = df.groupby("cycle_id")["etat_thermique"].shift(-DECALAGE)
    df = df.dropna(subset=["etat_futur"])
    df["etat_futur"] = df["etat_futur"].astype(int)
    return df


train = preparer(pd.read_csv("train.csv"))
val = preparer(pd.read_csv("val.csv"))

# ---------------- 1. Méthodes de référence ----------------
pred_regle = etat(val.temp_lissee)                                   # état actuel
pred_extra = etat(val.temp_lissee + val.dT_dt * HORIZON_MIN)         # tendance linéaire

# ---------------- 2. Random Forest ----------------
modele = RandomForestClassifier(n_estimators=60, min_samples_leaf=20,
                                class_weight="balanced", n_jobs=-1, random_state=0)
modele.fit(train[FEATURES], train.etat_futur)
joblib.dump(modele, "modele_surchauffe.joblib", compress=3)
pred_rf = modele.predict(val[FEATURES])

# ---------------- 3. Résultats ----------------
y = val.etat_futur
print("=== Détection de l'état thermique dans 2 minutes (validation) ===")
print(f"{'Méthode':32s} {'F1 moyen':>9s} {'Rappel critique':>16s} {'Précision critique':>19s}")
for nom, p in [("Règle simple (température actuelle)", pred_regle),
               ("Extrapolation de la tendance", pred_extra),
               ("Random Forest", pred_rf)]:
    p = np.asarray(p)
    vrais_crit = (y == 2)
    rappel = ((p == 2) & vrais_crit).sum() / vrais_crit.sum()
    n_pred = (p == 2).sum()
    precision = ((p == 2) & vrais_crit).sum() / n_pred if n_pred else 0.0
    print(f"{nom:32s} {f1_score(y, p, average='macro'):9.3f} "
          f"{rappel*100:15.1f}% {precision*100:18.1f}%")

print("\n=== Random Forest : rapport détaillé ===")
print(classification_report(y, pred_rf, target_names=NOMS, digits=3))

# ---------------- 4. Graphiques ----------------
fig, ax = plt.subplots(1, 2, figsize=(13, 5))

cm = confusion_matrix(y, pred_rf, normalize="true") * 100
im = ax[0].imshow(cm, cmap="Blues", vmin=0, vmax=100)
ax[0].set_xticks(range(3), NOMS)
ax[0].set_yticks(range(3), NOMS)
for i in range(3):
    for j in range(3):
        ax[0].text(j, i, f"{cm[i, j]:.1f} %", ha="center", va="center",
                   color="white" if cm[i, j] > 50 else "black")
ax[0].set_title("Matrice de confusion (Random Forest, % par ligne)")
ax[0].set_xlabel("État prédit (dans 2 min)")
ax[0].set_ylabel("État réel (dans 2 min)")

cid = val[val.scenario == "surchauffe"].cycle_id.iloc[1]
c = val[val.cycle_id == cid]
p = modele.predict(c[FEATURES])
couleurs = {0: "tab:green", 1: "tab:orange", 2: "tab:red"}
ax[1].plot(c.time_s / 60, c.temp, "k", lw=0.8)
ax[1].scatter(c.time_s / 60, c.temp, c=[couleurs[k] for k in p], s=8)
ax[1].axhline(45, color="orange", ls="--")
ax[1].axhline(60, color="darkred", ls="--")
ax[1].set_title(f"Cycle {cid} : alerte prédite (couleur = état attendu dans 2 min)")
ax[1].set_xlabel("Temps (min)")
ax[1].set_ylabel("Température mesurée (°C)")
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("resultats_surchauffe.png", dpi=120)
plt.show()