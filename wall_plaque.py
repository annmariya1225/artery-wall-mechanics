"""
Day 4 - Two-layer artery wall (plaque + artery) under a pulsatile blood-pressure waveform.
Uses neo_hookean() from your Day 3 file wall_neohookean.py (keep both files in the same folder).

Cases (all PLACEHOLDER values of the right order - find sources before the report):
  healthy      : lumen 3.0 mm, artery wall 3.0-3.7 mm
  stiff plaque : lumen 2.1 mm (30 % diameter reduction), fibrous plaque 2.1-3.0 mm, wall 3.0-3.7 mm
  soft plaque  : same geometry, lipid-rich (soft) plaque

You write TWO small functions marked TODO: material_of_element() and blood_pressure().
Run:  python wall_plaque.py      Outputs go to ./figures/
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from wall_neohookean import neo_hookean, lame_constants, gauss_pts

os.makedirs("figures", exist_ok=True)
mmHg = 133.322            # Pa

# ---------------- Geometry and materials (placeholders) ----------------
R_WALL_IN, R_WALL_OUT = 3.0e-3, 3.7e-3      # artery wall (media + adventitia lumped)
R_LUMEN_PLAQUE = 2.1e-3                     # lumen radius where plaque is present
E_WALL = 1.0e6                              # artery wall [Pa]
E_PLAQUE = {"stiff plaque": 3.0e6,          # fibrous plaque [Pa]
            "soft plaque": 0.2e6}           # lipid-rich plaque [Pa]
NU = 0.45

CASES = {
    "healthy":      dict(a=R_WALL_IN,      E_plaque=None),
    "stiff plaque": dict(a=R_LUMEN_PLAQUE, E_plaque=E_PLAQUE["stiff plaque"]),
    "soft plaque":  dict(a=R_LUMEN_PLAQUE, E_plaque=E_PLAQUE["soft plaque"]),
}


def material_of_element(r_mid, E_plaque):
    """
    Return (E, nu) for an element whose mid-point (reference radius) is r_mid.
    Elements inside r = R_WALL_IN belong to the plaque, the rest to the artery wall.
    For the healthy case E_plaque is None and every element is artery wall.
    """
    # TODO: if E_plaque is not None and r_mid < R_WALL_IN: return E_plaque, NU
    #       otherwise:                                      return E_WALL, NU
    raise NotImplementedError


def blood_pressure(t, HR, p_dia_mmHg, p_sys_mmHg):
    """
    Synthetic arterial pressure waveform [Pa]: fast systolic rise, a dicrotic notch, diastolic decay.
    Built from a fixed shape s(phase) in [0, 1] (phase = t/T, T = 60/HR), then scaled so that
        p = p_dia + (p_sys - p_dia) * s.
    """
    T = 60.0 / HR
    phase = (t % T) / T
    # Shape: 4 harmonics, then normalised to [0, 1]. PLACEHOLDER - replace with a measured waveform later.
    c = [(1.0, 0.0), (0.45, -0.35), (0.12, -0.25), (0.05, 0.08)]   # (cos, sin) amplitudes for n = 1..4
    ph = np.linspace(0, 1, 1000, endpoint=False)
    raw = lambda x: sum(ca * np.cos(2*np.pi*(n+1)*x) + sa * np.sin(2*np.pi*(n+1)*x)
                        for n, (ca, sa) in enumerate(c))
    lo, hi = raw(ph).min(), raw(ph).max()
    shift = ph[np.argmin(raw(ph))]            # start the beat at end-diastole (lowest pressure)
    s = (raw(phase + shift) - lo) / (hi - lo)
    # TODO: return the pressure in Pa:  (p_dia_mmHg + (p_sys_mmHg - p_dia_mmHg) * s) * mmHg
    raise NotImplementedError


def solve_layered(a, E_plaque, p_final, n_el=64, n_steps=10):
    """Same Newton solver as Day 3, but each element has its own material. Returns X, u, (lam, mu) per element."""
    b = R_WALL_OUT
    # put nodes exactly on the plaque/wall interface when a plaque is present
    if E_plaque is None:
        X = np.linspace(a, b, n_el + 1)
    else:
        n_p = n_el // 2
        X = np.concatenate([np.linspace(a, R_WALL_IN, n_p + 1), np.linspace(R_WALL_IN, b, n_el - n_p + 1)[1:]])
    mats = [lame_constants_E(*material_of_element(0.5 * (X[e] + X[e+1]), E_plaque)) for e in range(n_el)]
    u = np.zeros(n_el + 1)
    for p in np.linspace(0, p_final, n_steps + 1)[1:]:
        first = None
        for it in range(30):
            K = np.zeros((n_el + 1, n_el + 1)); F_int = np.zeros(n_el + 1)
            for e in range(n_el):
                R1, R2 = X[e], X[e+1]; L = R2 - R1; ue = u[e:e+2]; lam, mu = mats[e]
                for xi in gauss_pts:
                    N1, N2 = (1 - xi) / 2, (1 + xi) / 2
                    R = N1 * R1 + N2 * R2
                    B = np.array([[-1/L, 1/L], [N1/R, N2/R]])
                    lr = 1 + (ue[1] - ue[0]) / L
                    lt = 1 + (N1 * ue[0] + N2 * ue[1]) / R
                    P, C = neo_hookean(lr, lt, lam, mu)
                    F_int[e:e+2] += B.T @ P * R * L / 2
                    K[e:e+2, e:e+2] += B.T @ C @ B * R * L / 2
            F_ext = np.zeros(n_el + 1); F_ext[0] = p * (a + u[0]); K[0, 0] -= p
            res = F_ext - F_int; rn = np.linalg.norm(res)
            first = rn if first is None else first
            if rn < 1e-8 * first: break
            du = np.linalg.solve(K, res); u += du
            if np.linalg.norm(du) < 1e-12 * np.linalg.norm(u): break
        else:
            raise RuntimeError(f"Newton did not converge at p = {p:.0f} Pa")
    return X, u, mats


def lame_constants_E(E, nu):
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


def hoop_stress(X, u, mats):
    """Cauchy hoop stress at element mid-points, with deformed mid-point radii."""
    Xm = 0.5 * (X[:-1] + X[1:]); um = 0.5 * (u[:-1] + u[1:])
    lr = 1 + np.diff(u) / np.diff(X); lt = 1 + um / Xm
    st = np.array([neo_hookean(lr[i], lt[i], *mats[i])[0][1] / lr[i] for i in range(len(Xm))])
    return Xm, Xm + um, st


if __name__ == "__main__":
    # ---- Stress-pressure curves (elastic -> stress depends only on the current pressure) ----
    p_table = np.linspace(0, 170, 35) * mmHg
    curves = {}
    for name, cs in CASES.items():
        wall_max, plaque_max = [0.0], [0.0 if cs["E_plaque"] else np.nan]
        for p in p_table[1:]:
            X, u, mats = solve_layered(cs["a"], cs["E_plaque"], p)
            Xm, _, st = hoop_stress(X, u, mats)
            wall_max.append(st[Xm > R_WALL_IN].max())
            plaque_max.append(st[Xm < R_WALL_IN].max() if cs["E_plaque"] else np.nan)
        curves[name] = (np.array(wall_max), np.array(plaque_max))
        print(f"{name:13s}: max hoop stress in artery wall at 120 mmHg = "
              f"{np.interp(120*mmHg, p_table, curves[name][0])/1e3:6.1f} kPa"
              + (f",  in plaque = {np.interp(120*mmHg, p_table, curves[name][1])/1e3:6.1f} kPa" if cs["E_plaque"] else ""))

    # ---- Fig 1: hoop stress vs pressure ----
    plt.figure(figsize=(6, 4.5))
    for (name, (w, pl)), col in zip(curves.items(), ["k", "r", "b"]):
        plt.plot(p_table / mmHg, w / 1e3, color=col, ls="-", label=f"{name}: artery wall")
        if not np.all(np.isnan(pl)):
            plt.plot(p_table / mmHg, pl / 1e3, color=col, ls="--", label=f"{name}: plaque")
    plt.axvspan(80, 120, color="0.9", label="rest pressure range")
    plt.xlabel("blood pressure [mmHg]"); plt.ylabel("max hoop stress [kPa]")
    plt.title("Peak hoop stress vs pressure (neo-Hookean, placeholder properties)")
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig("figures/day4_stress_vs_pressure.png", dpi=200)

    # ---- Fig 2: through-wall hoop stress at 120 mmHg ----
    plt.figure(figsize=(6, 4.5))
    for (name, cs), col in zip(CASES.items(), ["k", "r", "b"]):
        X, u, mats = solve_layered(cs["a"], cs["E_plaque"], 120 * mmHg)
        Xm, _, st = hoop_stress(X, u, mats)
        plt.plot(Xm * 1e3, st / 1e3, color=col, marker=".", ls="-", label=name)
    plt.axvline(R_WALL_IN * 1e3, color="0.5", ls=":", label="plaque / wall interface")
    plt.xlabel("reference radius [mm]"); plt.ylabel("hoop stress [kPa]")
    plt.title("Hoop stress through the wall at 120 mmHg")
    plt.legend(); plt.tight_layout()
    plt.savefig("figures/day4_through_wall.png", dpi=200)

    # ---- Fig 3: one cardiac cycle at rest and at exercise ----
    # SCENARIOS (placeholders): rest 60 bpm, 120/80 mmHg; exercise 120 bpm, 160/85 mmHg
    scenarios = {"rest (60 bpm, 120/80)": (60, 80, 120), "exercise (120 bpm, 160/85)": (120, 85, 160)}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    print("\nCyclic hoop-stress range (max - min over one beat) [kPa]  and cycles per day")
    for (sname, (HR, pd, ps)), ls in zip(scenarios.items(), ["-", "--"]):
        T = 60 / HR
        t = np.linspace(0, T, 300, endpoint=False)
        p_t = blood_pressure(t, HR, pd, ps)
        ax[0].plot(t / T, p_t / mmHg, "k" + ls, label=sname)
        line = f"  {sname:28s}"
        for (name, (w, pl)), col in zip(curves.items(), ["k", "r", "b"]):
            s_w = np.interp(p_t, p_table, w)
            ax[1].plot(t / T, s_w / 1e3, color=col, ls=ls, label=f"{name}, {sname.split()[0]}")
            line += f" {name}: {np.ptp(s_w)/1e3:5.1f}"
        print(line + f"   | {HR*60*24:,} cycles/day")
    ax[0].set_xlabel("t / T [-]"); ax[0].set_ylabel("pressure [mmHg]"); ax[0].legend()
    ax[0].set_title("Blood-pressure waveform (synthetic shape)")
    ax[1].set_xlabel("t / T [-]"); ax[1].set_ylabel("max hoop stress in artery wall [kPa]")
    ax[1].set_title("Wall stress over one heartbeat"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig("figures/day4_cardiac_cycle.png", dpi=200)
    plt.show()
