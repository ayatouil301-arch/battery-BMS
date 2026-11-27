"""
Phase 1 - Simulation d'une batterie Li-ion (modèle de circuit équivalent)
Convention : courant I > 0 = décharge, I < 0 = charge.
"""
import numpy as np
import pandas as pd


# ---------------------------------------------------------------
# 1. Paramètres de la batterie (cahier des charges)
# ---------------------------------------------------------------
class Params:
    capacity_ah = 3.0        # 3000 mAh
    r0 = 0.05                # résistance interne (ohm)
    r1 = 0.02                # résistance de polarisation (ohm)
    c1 = 2000.0              # capacité de polarisation (F)
    # Thermique
    t_amb = 25.0             # température ambiante (°C)
    cth = 40.0               # capacité thermique (J/°C)
    rth = 8.0                # résistance thermique vers l'ambiant (°C/W)
    # Bruit de mesure
    noise_v = 0.005          # V
    noise_i = 0.02           # A
    noise_t = 0.2            # °C


# Courbe OCV(SOC) typique d'une cellule Li-ion (valeurs approximatives)
_SOC_PTS = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90, 1.0])
_OCV_PTS = np.array([3.00, 3.35, 3.50, 3.60, 3.68, 3.80, 3.95, 4.10, 4.20])


def ocv(soc):
    return np.interp(soc, _SOC_PTS, _OCV_PTS)


# ---------------------------------------------------------------
# 2. Profils de courant (A) : décharge > 0
# ---------------------------------------------------------------
def profile_constant(duration_s, i=1.0):
    return np.full(int(duration_s), i)


def profile_variable(duration_s, seed=0):
    """Courant variable type 'cycle de conduite' (paliers aléatoires)."""
    rng = np.random.default_rng(seed)
    n = int(duration_s)
    out = np.empty(n)
    k = 0
    while k < n:
        seg = rng.integers(60, 300)
        out[k:k + seg] = rng.uniform(0.3, 3.0)
        k += seg
    return out


def profile_fast_discharge(duration_s, i=4.5):
    return np.full(int(duration_s), i)


def profile_overheat(duration_s, i=6.0, t_amb_boost=0.0):
    """Courant très élevé pour provoquer un échauffement."""
    return np.full(int(duration_s), i)


def profile_charge(duration_s, i=-1.5):
    return np.full(int(duration_s), i)


# ---------------------------------------------------------------
# 3. Simulation
# ---------------------------------------------------------------
def simulate(current, soc0=1.0, t0=25.0, dt=1.0, p=Params, noise=True,
             stop_on_empty=True, seed=42):
    """
    Retourne un DataFrame : time_s, current_true, voltage_true, temp_true,
    soc_true, + mesures bruitées (voltage, current, temp).
    """
    rng = np.random.default_rng(seed)
    n = len(current)
    soc, temp, v_rc = soc0, t0, 0.0
    rows = []
    tau = p.r1 * p.c1

    for k in range(n):
        i = current[k]

        # SOC (comptage de Coulomb)
        soc -= i * dt / (p.capacity_ah * 3600.0)
        soc = min(max(soc, 0.0), 1.0)

        # Polarisation RC (intégration exacte sur dt)
        a = np.exp(-dt / tau)
        v_rc = v_rc * a + p.r1 * (1 - a) * i

        # Tension aux bornes
        v = ocv(soc) - p.r0 * i - v_rc

        # Thermique : échauffement Joule - échange avec l'ambiant
        q_joule = (p.r0 + p.r1) * i ** 2
        q_loss = (temp - p.t_amb) / p.rth
        temp += (q_joule - q_loss) * dt / p.cth

        rows.append((k * dt, i, v, temp, soc))

        if stop_on_empty and (soc <= 0.0 or v < 2.8) and i > 0:
            break
        if soc >= 1.0 and i < 0:   # fin de charge
            break

    df = pd.DataFrame(rows, columns=["time_s", "current_true", "voltage_true",
                                     "temp_true", "soc_true"])
    if noise:
        m = len(df)
        df["voltage"] = df["voltage_true"] + rng.normal(0, p.noise_v, m)
        df["current"] = df["current_true"] + rng.normal(0, p.noise_i, m)
        df["temp"] = df["temp_true"] + rng.normal(0, p.noise_t, m)
    else:
        df["voltage"], df["current"], df["temp"] = (
            df["voltage_true"], df["current_true"], df["temp_true"])
    return df


# ---------------------------------------------------------------
# 4. Test / visualisation
# ---------------------------------------------------------------
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    scenarios = {
        "Décharge constante (1 A)": profile_constant(4 * 3600, 1.0),
        "Courant variable": profile_variable(4 * 3600),
        "Décharge rapide (4,5 A)": profile_fast_discharge(4 * 3600),
        "Surchauffe (6 A)": profile_overheat(4 * 3600),
    }

    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for name, cur in scenarios.items():
        df = simulate(cur)
        print(f"{name:28s} durée = {df.time_s.iloc[-1]/60:6.1f} min | "
              f"T max = {df.temp_true.max():5.1f} °C | "
              f"V finale = {df.voltage_true.iloc[-1]:.2f} V")
        axes[0].plot(df.time_s / 60, df.soc_true * 100, label=name)
        axes[1].plot(df.time_s / 60, df.voltage, label=name, lw=0.6)
        axes[2].plot(df.time_s / 60, df.temp, label=name, lw=0.6)

    axes[0].set_ylabel("SOC (%)")
    axes[1].set_ylabel("Tension (V)")
    axes[2].set_ylabel("Température (°C)")
    axes[2].set_xlabel("Temps (min)")
    axes[0].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("simulation_phase1.png", dpi=120)

    # Export d'un exemple de dataset
    simulate(profile_variable(4 * 3600)).to_csv("exemple_decharge.csv", index=False)
    print("OK : simulation_phase1.png et exemple_decharge.csv générés")
    plt.show()
    # ===============================================================
# 5. Tests complémentaires : charge et surchauffe
# ===============================================================
def test_charge_et_surchauffe():
    import matplotlib.pyplot as plt

    # --- A. Test de la charge (SOC de 10 % vers 100 %) ---
    df_ch = simulate(profile_charge(4 * 3600), soc0=0.1)
    print("\n--- Test charge ---")
    print(f"Durée de charge : {df_ch.time_s.iloc[-1]/60:.1f} min")
    print(f"SOC : {df_ch.soc_true.iloc[0]*100:.0f} % -> {df_ch.soc_true.iloc[-1]*100:.0f} %")
    print(f"Tension : {df_ch.voltage_true.iloc[0]:.2f} V -> {df_ch.voltage_true.iloc[-1]:.2f} V")

    # --- B. Scénario de surchauffe (mauvais refroidissement) ---
    class PoorCooling(Params):
        rth = 12.0      # refroidissement dégradé
        t_amb = 35.0    # environnement chaud

    df_hot = simulate(profile_overheat(4 * 3600), t0=35.0, p=PoorCooling)
    t_max = df_hot.temp_true.max()
    print("\n--- Test surchauffe ---")
    print(f"T max = {t_max:.1f} °C")
    if t_max >= 60:
        print("Surchauffe atteinte (> 60 °C)")
    else:
        print("Pas assez chaud : augmente rth ou t_amb")

    # --- Graphiques ---
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))

    ax[0, 0].plot(df_ch.time_s / 60, df_ch.soc_true * 100)
    ax[0, 0].set_title("Charge : SOC")
    ax[0, 0].set_ylabel("SOC (%)")

    ax[0, 1].plot(df_ch.time_s / 60, df_ch.voltage, lw=0.6)
    ax[0, 1].set_title("Charge : tension")
    ax[0, 1].set_ylabel("Tension (V)")

    ax[1, 0].plot(df_hot.time_s / 60, df_hot.temp, color="red", lw=0.8)
    ax[1, 0].axhline(45, color="orange", ls="--", label="Avertissement (45 °C)")
    ax[1, 0].axhline(60, color="darkred", ls="--", label="Critique (60 °C)")
    ax[1, 0].set_title("Surchauffe : température")
    ax[1, 0].set_ylabel("Température (°C)")
    ax[1, 0].legend(fontsize=8)

    ax[1, 1].plot(df_hot.time_s / 60, df_hot.voltage, lw=0.6)
    ax[1, 1].set_title("Surchauffe : tension")
    ax[1, 1].set_ylabel("Tension (V)")

    for a in ax.flat:
        a.set_xlabel("Temps (min)")
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("tests_charge_surchauffe.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    test_charge_et_surchauffe()
