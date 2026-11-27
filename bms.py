"""
Phase 4 - BMS virtuel : assemble les 3 modèles IA et génère des alertes.
À chaque pas de temps (10 s), reçoit (tension, courant, température) MESURÉS.
"""
from collections import deque
import joblib
import numpy as np
import pandas as pd

F_SOC = ["voltage", "current", "temp", "power_w",
         "v_moy_1min", "i_moy_1min", "i_moy_5min", "temp_lissee"]
F_AUTO = ["soc_true", "i_moy_1min", "i_moy_5min", "power_w", "v_moy_1min", "temp_lissee"]
F_SURCH = ["temp", "temp_lissee", "dT_dt", "i_moy_1min", "i_moy_5min", "power_w"]
NOMS_ETAT = ["Normal", "Avertissement", "Critique"]


class BMS:
    def __init__(self, dt_s=10, capacite_ah=3.0):
        self.dt_s = dt_s
        self.capacite_ah = capacite_ah
        self.m_soc = joblib.load("modele_soc.joblib")
        self.m_auto = joblib.load("modele_autonomie.joblib")
        self.m_surch = joblib.load("modele_surchauffe.joblib")
        for m in (self.m_soc, self.m_auto, self.m_surch):
            m.n_jobs = 1                      # plus rapide pour une seule ligne

        n1, n5 = 60 // dt_s, 300 // dt_s      # 1 min et 5 min en nombre de points
        self.v_buf = deque(maxlen=n1)
        self.i_buf1 = deque(maxlen=n1)
        self.i_buf5 = deque(maxlen=n5)
        self.t_buf = deque(maxlen=n1)
        self.tl_prec = None
        self.niveaux = {}                     # dernier niveau par type d'alerte
        self.historique = []                  # une ligne par pas de temps
        self.alertes = []                     # journal des alertes

    # ---------- une étape du BMS ----------
    def step(self, temps_s, v, i, t):
        self.v_buf.append(v)
        self.i_buf1.append(i)
        self.i_buf5.append(i)
        self.t_buf.append(t)

        power = v * i
        v1, i1, i5 = np.mean(self.v_buf), np.mean(self.i_buf1), np.mean(self.i_buf5)
        tl = np.mean(self.t_buf)
        dT = 0.0 if self.tl_prec is None else (tl - self.tl_prec) / (self.dt_s / 60)
        self.tl_prec = tl

        # 1) SOC
        x = pd.DataFrame([[v, i, t, power, v1, i1, i5, tl]], columns=F_SOC)
        soc = float(np.clip(self.m_soc.predict(x)[0], 0, 1))

        # 2) Autonomie (seulement en décharge)
        autonomie = None
        if i5 > 0.1:
            xa = pd.DataFrame([[soc, i1, i5, power, v1, tl]], columns=F_AUTO)
            autonomie = max(float(self.m_auto.predict(xa)[0]), 0.0)

        # 3) Surchauffe : état attendu dans 2 minutes
        xs = pd.DataFrame([[t, tl, dT, i1, i5, power]], columns=F_SURCH)
        etat_futur = int(self.m_surch.predict(xs)[0])
        etat_actuel = 2 if tl >= 60 else 1 if tl >= 45 else 0

        # 4) Alertes (une alerte n'est émise que lorsque le niveau change)
        self._alerte(temps_s, "SOC", 2 if soc < 0.10 else 1 if soc < 0.20 else 0,
                     {1: f"SOC bas ({soc*100:.0f} %)", 2: f"SOC critique ({soc*100:.0f} %)"})
        self._alerte(temps_s, "Température", etat_actuel,
                     {1: f"Température élevée ({tl:.0f} °C)", 2: f"SURCHAUFFE critique ({tl:.0f} °C)"})
        self._alerte(temps_s, "Prévision", etat_futur if etat_futur > etat_actuel else 0,
                     {1: "Risque : température élevée dans 2 min",
                      2: "Risque : surchauffe critique dans 2 min"})
        self._alerte(temps_s, "Courant", 1 if i > 4.0 else 0,
                     {1: f"Décharge rapide ({i:.1f} A)"})
        if autonomie is not None:
            self._alerte(temps_s, "Autonomie", 1 if autonomie < 10 else 0,
                         {1: f"Autonomie faible ({autonomie:.0f} min)"})

        etat = {"temps_s": temps_s, "voltage": v, "current": i, "temp": t,
                "soc": soc, "autonomie_min": autonomie,
                "etat_actuel": NOMS_ETAT[etat_actuel], "etat_prevu_2min": NOMS_ETAT[etat_futur]}
        self.historique.append(etat)
        return etat

    def _alerte(self, temps_s, type_, niveau, messages):
        if niveau != self.niveaux.get(type_, 0) and niveau > 0:
            self.alertes.append({"temps_min": round(temps_s / 60, 1), "type": type_,
                                 "niveau": NOMS_ETAT[min(niveau, 2)], "message": messages[niveau]})
        self.niveaux[type_] = niveau

    def df_historique(self):
        return pd.DataFrame(self.historique)

    def df_alertes(self):
        return pd.DataFrame(self.alertes)


# ---------------- Démonstration ----------------
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from battery_sim import Params, simulate, profile_overheat, profile_variable

    class PoorCooling(Params):
        rth = 12.0
        t_amb = 35.0

    DT = 10
    scenarios = {
        "Courant variable": simulate(profile_variable(4 * 360, seed=5), dt=DT, seed=1),
        "Surchauffe": simulate(profile_overheat(4 * 360, i=6.0), t0=35.0, dt=DT,
                               p=PoorCooling, seed=2),
    }

    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for k, (nom, mesures) in enumerate(scenarios.items()):
        bms = BMS(dt_s=DT)
        for _, r in mesures.iterrows():
            bms.step(r.time_s, r.voltage, r.current, r.temp)

        h, a = bms.df_historique(), bms.df_alertes()
        print(f"\n===== Scénario : {nom} ({len(h)} pas, {h.temps_s.iloc[-1]/60:.0f} min) =====")
        print(a.to_string(index=False) if len(a) else "Aucune alerte")

        t = h.temps_s / 60
        ax[k, 0].plot(t, mesures.soc_true * 100, "k", label="SOC vrai")
        ax[k, 0].plot(t, h.soc * 100, "tab:blue", lw=0.8, label="SOC estimé (IA)")
        ax[k, 0].set_ylabel("SOC (%)")
        ax[k, 0].legend()
        ax[k, 1].plot(t, h.temp, "tab:red")
        ax[k, 1].axhline(45, color="orange", ls="--")
        ax[k, 1].axhline(60, color="darkred", ls="--")
        ax[k, 1].set_ylabel("Température (°C)")
        ax[k, 2].plot(t, h.autonomie_min, "tab:green")
        ax[k, 2].set_ylabel("Autonomie estimée (min)")
        ax[k, 0].set_title(nom, loc="left", fontweight="bold")
        for j in range(3):
            ax[k, j].set_xlabel("Temps (min)")
            ax[k, j].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("demo_bms.png", dpi=120)
    plt.show()