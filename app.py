"""
Phase 5 - Interface Streamlit du BMS virtuel.
Lancer avec :  streamlit run app.py
"""
import random
import time

import pandas as pd
import streamlit as st

from bms import BMS
from scenarios import DT, SCENARIOS, mesures_scenario

st.set_page_config(page_title="BMS intelligent", layout="wide")
st.title("BMS virtuel : surveillance d'une batterie Li-ion")
st.caption("Simulation d'une cellule 3 Ah. Les modèles IA estiment le SOC, l'autonomie "
           "et le risque de surchauffe à partir des seules mesures (tension, courant, température).")

# ---------------- Barre latérale : boutons ----------------
st.sidebar.header("Scénarios")
choix = None
for nom, description in SCENARIOS.items():
    if st.sidebar.button(nom):
        choix = nom
    st.sidebar.caption(description)
vitesse = st.sidebar.slider("Vitesse de la simulation", 1, 20, 10)

# ---------------- Zones d'affichage (remplies pendant la simulation) ----------------
bandeau = st.empty()
c1, c2, c3, c4 = st.columns(4)
zone = {
    "soc": c1.empty(), "v": c2.empty(), "t": c3.empty(), "a": c4.empty(),
}
g1, g2 = st.columns(2)
zone["g_soc"] = g1.empty()
zone["g_temp"] = g2.empty()
st.subheader("Historique des alertes")
zone["alertes"] = st.empty()


def temps_hm(minutes):
    m = int(round(minutes))
    return f"{m // 60} h {m % 60:02d}"


def afficher(h, alertes, graphiques=True):
    d = h.iloc[-1]
    zone["soc"].metric("État de charge (SOC)", f"{d.soc * 100:.0f} %")
    zone["v"].metric("Tension", f"{d.voltage:.2f} V")
    zone["t"].metric("Température", f"{d.temp:.1f} °C")
    zone["a"].metric("Autonomie restante",
                      "—" if pd.isna(d.autonomie_min) else temps_hm(d.autonomie_min))

    if d.etat_actuel == "Critique":
        bandeau.error("SURCHAUFFE CRITIQUE : arrêt de la batterie recommandé")
    elif d.etat_actuel == "Avertissement" or d.etat_prevu_2min != "Normal":
        bandeau.warning(f"Attention : température {d.etat_actuel.lower()}, "
                        f"état prévu dans 2 min : {d.etat_prevu_2min.lower()}")
    else:
        bandeau.success("Fonctionnement normal : aucune anomalie")

    if graphiques:
        t_min = h.temps_s / 60
        zone["g_soc"].line_chart(pd.DataFrame({"SOC (%)": h.soc * 100}).set_index(t_min))
        zone["g_temp"].line_chart(pd.DataFrame({"Température (°C)": h.temp}).set_index(t_min))
    if len(alertes):
        zone["alertes"].dataframe(alertes.iloc[::-1], hide_index=True)
    else:
        zone["alertes"].info("Aucune alerte pour l'instant")


# ---------------- Simulation ----------------
if choix:
    mesures = mesures_scenario(choix, seed=random.randint(0, 10_000))
    bms = BMS(dt_s=DT)
    pause = 0.2 / vitesse
    for k, r in enumerate(mesures.itertuples(index=False)):
        bms.step(r.time_s, r.voltage, r.current, r.temp)
        if k % 5 == 0:
            afficher(bms.df_historique(), bms.df_alertes())
            time.sleep(pause)
    h, a = bms.df_historique(), bms.df_alertes()
    afficher(h, a)
    st.session_state["dernier"] = (choix, h, a)
elif "dernier" in st.session_state:
    nom, h, a = st.session_state["dernier"]
    st.sidebar.info(f"Dernière simulation : {nom}")
    afficher(h, a)
else:
    bandeau.info("Choisis un scénario dans la barre de gauche pour démarrer.")