# BMS intelligent : simulation d'un système de gestion de batterie Li-ion avec l'IA

Projet de génie électrique, d'automatique et d'intelligence artificielle, **100 % réalisable sur PC** (aucun matériel nécessaire).

Un BMS (*Battery Management System*) surveille et protège une batterie. Ce projet construit un **BMS virtuel** pour une cellule Li-ion de 3 Ah : il simule la batterie, génère un dataset, entraîne trois modèles d'IA, génère des alertes et affiche le tout dans un tableau de bord interactif.

![Tableau de bord](images/dashboard.png)

## Ce que fait le projet

| Fonction | Méthode IA | Comparée à |
|---|---|---|
| Estimation du **SOC** (état de charge) | Random Forest | Comptage de Coulomb |
| Prédiction de l'**autonomie** restante | Random Forest | Formule classique (capacité restante / courant moyen) |
| Détection **anticipée de surchauffe** (état dans 2 min) | Random Forest | Règle de seuil, extrapolation de la tendance |

Le BMS ne voit que les **mesures** (tension, courant, température), comme un vrai système. Il génère des alertes : SOC bas, température élevée ou critique, risque de surchauffe à 2 minutes, décharge rapide, autonomie faible.

## Architecture

```
Batterie simulée (circuit équivalent + thermique)
        |                                  
        +--> Dataset (400 cycles) --> Entraînement --> 3 modèles IA (.joblib)
        |                                                    |
        +--> Mesures bruitées (V, I, T, pas de 10 s) --> BMS virtuel --> Alertes --> Interface Streamlit
```

## Résultats (ensemble de test : 59 cycles jamais vus)

**SOC**

| Méthode | MAE | R² |
|---|---|---|
| Coulomb (SOC initial connu) | 0,05 % | 1,0000 |
| Coulomb (SOC initial faux de +5 %) | 4,96 % | 0,9625 |
| Random Forest | 0,59 % | 0,9987 |

**Autonomie** (48 cycles de décharge complets)

| Méthode | MAE | R² |
|---|---|---|
| Formule classique | 9,74 min | 0,6492 |
| Random Forest | 15,31 min | 0,5003 |

Le Random Forest est nettement meilleur quand le courant varie (5,9 min d'erreur contre 21,2 min), mais **moins bon à courant constant** (35,5 min contre 1,0 min), sur peu de cycles : une approche hybride serait préférable.

**Surchauffe** (état thermique dans 2 minutes)

| Méthode | F1 moyen | Rappel critique | Précision critique |
|---|---|---|---|
| Règle simple (température actuelle) | 0,881 | 79,7 % | 100,0 % |
| Extrapolation de la tendance | 0,971 | 97,1 % | 98,8 % |
| Random Forest | 0,966 | 97,8 % | 97,9 % |

Honnêtement : sur ce simulateur régulier, une simple extrapolation linéaire fait presque aussi bien que l'IA.

**Cas limites** (`test_limites.py`) : sur 7 scénarios (batterie presque vide, froid, chaleur, capteurs 5 fois plus bruités, capteur défaillant isolé, surchauffe), aucun faux critique et aucun critique manqué.

| Simulation | Dataset | SOC |
|---|---|---|
| ![Simulation](images/simulation_phase1.png) | ![Dataset](images/verification_dataset.png) | ![SOC](images/resultats_soc.png) |

| Autonomie | Surchauffe | BMS |
|---|---|---|
| ![Autonomie](images/resultats_autonomie.png) | ![Surchauffe](images/resultats_surchauffe.png) | ![BMS](images/demo_bms.png) |

## Structure du projet

| Fichier | Rôle |
|---|---|
| `battery_sim.py` | Simulateur de batterie (SOC, tension, température, bruit) |
| `generate_dataset.py` | Génère 400 cycles aléatoires, étiquette l'état thermique |
| `build_features.py` | Ajoute les variables (puissance, moyennes glissantes, dT/dt) |
| `split_dataset.py` | Sépare train / validation / test **par cycle entier** |
| `check_dataset.py` | Contrôles automatiques et graphiques du dataset |
| `soc_model.py` | Modèle 1 : SOC (Random Forest vs Coulomb) |
| `autonomie_model.py` | Modèle 2 : autonomie restante |
| `surchauffe_model.py` | Modèle 3 : surchauffe anticipée |
| `evaluation_test.py` | Évaluation finale sur l'ensemble de test |
| `bms.py` | Classe `BMS` : assemble les modèles et génère les alertes |
| `scenarios.py` | Scénarios de simulation pour l'interface |
| `app.py` | Interface Streamlit |
| `test_limites.py` | Tests des cas limites |

## Installation

Python 3.12 recommandé.

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate      Linux/Mac : source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation

**Lancer l'interface directement** (les modèles entraînés sont fournis) :

```bash
streamlit run app.py
```

**Refaire tout le pipeline** (les fichiers de données ne sont pas versionnés, ils se régénèrent) :

```bash
python generate_dataset.py     # dataset_bms.csv
python build_features.py       # dataset_features.csv
python split_dataset.py        # train.csv, val.csv, test.csv
python soc_model.py            # modele_soc.joblib
python autonomie_model.py      # modele_autonomie.joblib
python surchauffe_model.py     # modele_surchauffe.joblib
python evaluation_test.py      # évaluation finale sur le test
python test_limites.py         # cas limites du BMS
```

Les scripts qui tracent des graphiques ouvrent une fenêtre : fermez-la pour que le programme se termine.

Utilisation du BMS dans votre propre code :

```python
from bms import BMS

bms = BMS(dt_s=10)
etat = bms.step(temps_s, tension, courant, temperature)
print(etat["soc"], etat["autonomie_min"], etat["etat_prevu_2min"])
print(bms.df_alertes())
```

## Limites

- **Données simulées** : le simulateur est simplifié (pas de charge à tension constante, pas de vieillissement, paramètres constants, capteur de courant sans dérive). Les performances ne se transposent pas telles quelles à une vraie batterie.
- **Froid** : la capacité ne dépend pas de la température dans le simulateur, donc le test à 0 °C est trop optimiste.
- **Pannes de capteur** : seule une valeur aberrante isolée est testée, pas un capteur bloqué.
- **Autonomie** : le modèle est entraîné avec le SOC vrai, alors que le BMS lui fournit le SOC estimé ; l'effet n'est pas mesuré.
- **Seuils thermiques** (45 °C et 60 °C) choisis pour ce projet, pas des valeurs constructeur.
- **Sécurité** : une simulation ne remplace pas une protection matérielle. Un vrai BMS exige des mesures physiques et des coupures indépendantes.

## Perspectives

- Prédiction du vieillissement (SOH) avec le jeu de données NASA Li-ion Battery Aging.
- Modèle hybride Coulomb + IA (par exemple filtre de Kalman).
- Détection de capteurs défaillants.
- Amélioration du modèle d'autonomie (plus de cycles à courant constant, approche hybride).

## Auteur

Votre nom, projet personnel de génie électrique et IA.
