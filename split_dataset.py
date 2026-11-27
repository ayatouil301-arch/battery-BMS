"""
Phase 2 - Étape 4 : séparation train / validation / test PAR CYCLE ENTIER
Lit dataset_features.csv et écrit train.csv, val.csv, test.csv
"""
import numpy as np
import pandas as pd

FRAC_TRAIN, FRAC_VAL = 0.70, 0.15          # le reste (15 %) = test


def split_by_cycle(df, seed=7):
    """Répartit les cycles (pas les lignes) en gardant la même part de chaque scénario."""
    rng = np.random.default_rng(seed)
    split_of = {}
    cycles = df.groupby("cycle_id").scenario.first()   # 1 scénario par cycle

    for scenario, ids in cycles.groupby(cycles):
        ids = rng.permutation(ids.index.to_numpy())
        n_train = int(round(len(ids) * FRAC_TRAIN))
        n_val = int(round(len(ids) * FRAC_VAL))
        for i in ids[:n_train]:
            split_of[i] = "train"
        for i in ids[n_train:n_train + n_val]:
            split_of[i] = "val"
        for i in ids[n_train + n_val:]:
            split_of[i] = "test"

    return df["cycle_id"].map(split_of)


if __name__ == "__main__":
    data = pd.read_csv("dataset_features.csv")
    data["split"] = split_by_cycle(data)

    for name in ["train", "val", "test"]:
        part = data[data.split == name].drop(columns="split")
        part.to_csv(f"{name}.csv", index=False)

    print("Séparation par cycle entier :")
    resume = data.groupby("split").agg(cycles=("cycle_id", "nunique"), lignes=("cycle_id", "size"))
    print(resume.loc[["train", "val", "test"]].to_string())

    # Vérification : aucun cycle ne doit être dans deux ensembles
    n_par_cycle = data.groupby("cycle_id").split.nunique()
    print("\nCycles présents dans plusieurs ensembles :", int((n_par_cycle > 1).sum()))

    print("\nÉtats thermiques par ensemble (% des lignes) :")
    tab = pd.crosstab(data["split"], data["etat_thermique"], normalize="index") * 100
    print(tab.loc[["train", "val", "test"]].round(1).to_string())