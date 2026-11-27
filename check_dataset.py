"""
Phase 2 - Étape 5 : vérification du dataset (contrôles + graphiques)
Lit train.csv, val.csv, test.csv
"""
import pandas as pd
import matplotlib.pyplot as plt

train = pd.read_csv("train.csv")
val = pd.read_csv("val.csv")
test = pd.read_csv("test.csv")
data = pd.concat([train, val, test], ignore_index=True)

# ---------------- 1. Contrôles automatiques ----------------
print("=== CONTRÔLES ===")
controles = {
    "Aucune valeur manquante": data.isna().sum().sum() == 0,
    "SOC entre 0 et 1": data.soc_true.between(0, 1).all(),
    "Tension entre 2,5 et 4,6 V": data.voltage.between(2.5, 4.6).all(),
    "Température entre 0 et 100 °C": data.temp.between(0, 100).all(),
    "Courant entre -3 et 8 A": data.current.between(-3, 8).all(),
    "Étiquettes dans {0,1,2}": data.etat_thermique.isin([0, 1, 2]).all(),
    "Aucun cycle commun train/val/test":
        not (set(train.cycle_id) & set(val.cycle_id)
             or set(train.cycle_id) & set(test.cycle_id)
             or set(val.cycle_id) & set(test.cycle_id)),
}
for nom, ok in controles.items():
    print(("OK   " if ok else "ERREUR ") + nom)

print("\n=== BRUIT DE MESURE (mesure - valeur vraie) ===")
print(f"Tension     : écart-type = {(data.voltage - data.voltage_true).std()*1000:.1f} mV")
print(f"Courant     : écart-type = {(data.current - data.current_true).std()*1000:.1f} mA")
print(f"Température : écart-type = {(data.temp - data.temp_true).std():.2f} °C")

# ---------------- 2. Graphiques ----------------
noms = {0: "Normal", 1: "Avertissement", 2: "Critique"}
couleurs = {0: "tab:green", 1: "tab:orange", 2: "tab:red"}

fig, ax = plt.subplots(2, 2, figsize=(12, 8))

# a) Nombre de cycles par scénario
data.groupby("scenario").cycle_id.nunique().sort_values().plot.barh(ax=ax[0, 0], color="tab:blue")
ax[0, 0].set_title("Cycles par scénario")
ax[0, 0].set_xlabel("Nombre de cycles")
ax[0, 0].set_ylabel("")

# b) Distribution des températures par état
for e in (0, 1, 2):
    ax[0, 1].hist(data[data.etat_thermique == e].temp_true, bins=60,
                  color=couleurs[e], alpha=0.8, label=noms[e])
ax[0, 1].set_yscale("log")
ax[0, 1].set_title("Températures par état thermique")
ax[0, 1].set_xlabel("Température (°C)")
ax[0, 1].set_ylabel("Nombre de lignes (échelle log)")
ax[0, 1].legend()

# c) Tension en fonction du SOC (décharges)
dech = data[data.current_true > 0].sample(15000, random_state=0)
ax[1, 0].scatter(dech.soc_true * 100, dech.voltage, s=2, alpha=0.3, color="tab:blue")
ax[1, 0].set_title("Tension en fonction du SOC (décharge)")
ax[1, 0].set_xlabel("SOC (%)")
ax[1, 0].set_ylabel("Tension (V)")

# d) Un cycle de surchauffe coloré par état
cid = data[data.scenario == "surchauffe"].cycle_id.iloc[0]
c = data[data.cycle_id == cid]
for e in (0, 1, 2):
    p = c[c.etat_thermique == e]
    ax[1, 1].scatter(p.time_s / 60, p.temp, s=6, color=couleurs[e], label=noms[e])
ax[1, 1].set_title(f"Exemple : cycle de surchauffe n°{cid}")
ax[1, 1].set_xlabel("Temps (min)")
ax[1, 1].set_ylabel("Température mesurée (°C)")
ax[1, 1].legend()

for a in ax.flat:
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("verification_dataset.png", dpi=120)
plt.show()