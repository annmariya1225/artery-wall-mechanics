
import os
import numpy as np
from scipy.special import jv
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# ---------------- Fixed parameters ----------------
R = 3e-3            # radius [m]
rho = 1050.0        # density [kg/m^3]
mu = 3.45e-3       # dynamic viscosity [Pa.s]
HR = 72.0           # heart rate [bpm]
T = 60.0 / HR       # period [s]
omega = 2 * np.pi / T 

# ---------------- Flow waveform ----------------
# Q(t) = Q0 + Re( sum_n Qn * exp(i n omega t) )   [m^3/s]
Q0 = 6.0e-6
Qn = {1: 4.0e-6, 2: -1.5e-6j, 3: -1.0e-6, 4: 0.5e-6j}


def womersley_number(n):
    """
    Womersley number of harmonic n:  alpha_n = R * sqrt(n * omega * rho / mu)
    It compares unsteady inertia (n*omega) with viscous diffusion (mu/rho)
    over the radius R. Small alpha -> quasi-steady (Poiseuille-like);
    large alpha -> flat core with a thin viscous layer at the wall.
    """
    return R * np.sqrt(n * omega * rho / mu)


def pressure_gradient_coeffs():
    """
    Return A0 and a dict {n: An} such that
        -dp/dz = A0 + Re( sum_n An exp(i n omega t) ).

    We KNOW the flow rate (Q0 and the Qn), and we want the pressure gradient
    that produces it. So we take the formula Q(A) and solve it for A.
    """
    # ---- Steady part (n = 0): Poiseuille law  Q0 = pi R^4 A0 / (8 mu) ----
    A0 = 8 * mu * Q0 / (np.pi * R**4)

    # ---- Oscillating parts (n >= 1) ----
    # Womersley flow rate of harmonic n:
    #   Qn = pi R^2 * An / (i rho n omega) * F(Lambda_n)
    #   with F = 1 - 2 J1(Lambda) / (Lambda J0(Lambda)),  Lambda = i^(3/2) alpha_n
    # Solving for An:
    #   An = i rho n omega Qn / (pi R^2 F)
    An = {}
    for n, q in Qn.items():
        Lam = (1j ** 1.5) * womersley_number(n)   # complex number
        F = 1 - 2 * jv(1, Lam) / (Lam * jv(0, Lam))  # jv accepts complex input
        An[n] = 1j * rho * n * omega * q / (np.pi * R**2 * F)
    return A0, An


def velocity(r, t, A0, An):
    u = A0 * (R**2 - r**2) /(4 *mu) + 0j
    Un = {}
    for n, A in An.items():
        Lam = (1j ** 1.5) * womersley_number(n)
        Un = A /(1j * rho * n * omega) * (1 -jv(0, Lam*r/R) / jv(0, Lam))
        u = u + Un * np.exp(1j * n * omega * t)
            
    return np.real(u)


def shear_stress(r, t, A0, An):
    """tau_rz(r, t) = -mu du/dr. At r = R this is the wall shear stress."""
    tau = A0 * r / 2 + 0j                            # steady part: -mu * d/dr of the parabola
    for n, A in An.items():
        Lam = (1j ** 1.5) * womersley_number(n)
        tau_n = -mu * A / (1j * rho * n * omega) * (Lam / R) * jv(1, Lam * r / R) / jv(0, Lam)
        tau = tau + tau_n * np.exp(1j * n * omega * t)
    return np.real(tau)


def Q_input(t):
    return Q0 + np.real(sum(q * np.exp(1j * n * omega * t) for n, q in Qn.items()))


if __name__ == "__main__":
    A0, An = pressure_gradient_coeffs()
    r = np.linspace(0, R, 401)
    t = np.linspace(0, T, 400, endpoint=False)  # endpoint=False: do not count t=0 and t=T twice

    # ---- Check 1: integrate u to get Q back; must match Q_input ----
    Q_rec = np.array([np.trapezoid(2 * np.pi * r * velocity(r, tt, A0, An), r) for tt in t])
    print("max |Q_rec - Q_in| / max|Q_in| =",
          np.max(np.abs(Q_rec - Q_input(t))) / np.max(np.abs(Q_input(t))))

    # ---- Check 2: analytical WSS vs finite-difference slope of u at the wall ----
    tau_a = np.array([shear_stress(R, tt, A0, An) for tt in t])
    tau_fd = np.array([-mu * (velocity(r, tt, A0, An)[-1] - velocity(r, tt, A0, An)[-2]) / (r[1] - r[0])
                       for tt in t])
    print("max WSS mismatch (analytic vs FD) [Pa] =", np.max(np.abs(tau_a - tau_fd)))

    # ---- Check 3: steady WSS should equal 4 mu Q0 / (pi R^3) ----
    print("mean WSS [Pa] =", np.mean(tau_a), " Poiseuille estimate =", 4 * mu * Q0 / (np.pi * R**3))

   #Check 4: alpha -> 0 limit (e.g. temporarily set omega tiny) gives parabolic profiles.
    plt.figure()
    worst = 0.0
    for frac in [0.0, 0.25, 0.5, 0.75]:
        tt = frac * T
        u_prof = velocity(r, tt, A0, An)
        plt.plot(u_prof ,r * 1e3, label=f"t/T={frac:.2f}")
        
        # check parabolic profile: u(r) = u_max (1 - (r/R)^2)
        u_max = np.max(u_prof)
        u_parab = u_max * (1 - (r / R) ** 2)
        plt.plot(u_parab , r * 1e3, "k--", lw=1)
        worst = max(worst, np.max(np.abs(u_prof - u_parab)))
    plt.xlabel("axial velocity u [m/s]")
    plt.ylabel("radius r [mm]")
    plt.legend()
    plt.title("Check 5: alpha -> 0 (dashed = Parabola with same centreline velocity)")
    plt.show()
    #plt.savefig("figures/check4_low_alpha.png", dpi=200)
    # TODO Check 5: large alpha (~20) gives a flat core and a wall layer of thickness ~ R/alpha.

    # ---- Figures ----
   # ================= Main figures (72 bpm, real mu and omega) =================
    to_mLs = 1e6   # m^3/s -> mL/s

    # ---- Fig 1: input flow rate vs flow rate rebuilt from the velocity profile ----
    plt.figure(figsize=(6, 4))
    plt.plot(t, Q_input(t) * to_mLs, "b-", lw=2, label="Q input")
    plt.plot(t, Q_rec * to_mLs, "r--", label="Q rebuilt = integral of 2 pi r u dr")
    plt.axhline(0, color="k", lw=0.5)
    plt.xlabel("time t [s]")
    plt.ylabel("flow rate Q [mL/s]")
    plt.title("Fig 1: flow-rate waveform, 72 bpm (synthetic waveform)")
    plt.legend()
    plt.tight_layout()
    #plt.savefig("figures/fig1_flowrate.png", dpi=200)

    # ---- Fig 2: velocity profiles at 4 phases ----
    phases = [(0.14, "peak flow"), (0.25, "decelerating"),
              (0.36, "minimum flow"), (0.80, "late diastole")]   # read off Fig 1
    plt.figure(figsize=(5, 6))
    for frac, name in phases:
        u = velocity(r, frac * T, A0, An)
        line, = plt.plot(u, r * 1e3, label=f"{name}, t = {frac:.2f}T")
        plt.plot(u, -r * 1e3, color=line.get_color())          # mirror: lower half of the tube
    plt.axvline(0, color="k", lw=0.5)
    plt.xlabel("axial velocity u [m/s]")
    plt.ylabel("radial position [mm]")
    plt.title(f"Fig 2: Womersley profiles, 72 bpm, alpha = {womersley_number(1):.2f}")
    plt.legend(fontsize=8)
    plt.tight_layout()
   # plt.savefig("figures/fig2_profiles.png", dpi=200)

    # ---- Fig 3: wall shear stress over one cycle ----
    plt.figure(figsize=(6, 4))
    plt.plot(t, tau_a, "b-", lw=2, label="analytical")
    plt.plot(t, tau_fd, "r--", label="finite difference of u at the wall")
    plt.axhline(np.mean(tau_a), color="g", ls=":", label=f"time average = {np.mean(tau_a):.3f} Pa")
    plt.axhline(0, color="k", lw=0.5)
    plt.xlabel("time t [s]")
    plt.ylabel("wall shear stress [Pa]")
    plt.title("Fig 3: wall shear stress, 72 bpm")
    plt.legend()
    plt.tight_layout()
    #plt.savefig("figures/fig3_wss.png", dpi=200)

    # ---- Fig 4: same phase, three Womersley numbers (change mu to set alpha) ----
    mu_saved = mu
    alpha_real = womersley_number(1)
    plt.figure(figsize=(5, 6))
    for alpha_target in [0.5, 4.5, 20]:
        mu = mu_saved * (alpha_real / alpha_target) ** 2    # alpha ~ 1/sqrt(mu)
        A0_k, An_k = pressure_gradient_coeffs()
        u = velocity(r, 0.25 * T, A0_k, An_k)
        plt.plot(u / np.max(np.abs(u)), r * 1e3, label=f"alpha = {womersley_number(1):.1f}")
    mu = mu_saved                                              # IMPORTANT: restore
    plt.axvline(0, color="k", lw=0.5)
    plt.xlabel("u / max|u|  [-]")
    plt.ylabel("radius r [mm]")
    plt.title("Fig 4: profile shape vs Womersley number, t = 0.25T")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/fig4_alpha_effect.png", dpi=200)

    plt.show()