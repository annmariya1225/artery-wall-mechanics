"""
Day 3 - Nonlinear (large-deformation) FEM of a thick-walled artery.
Compressible neo-Hookean material, plane strain, axisymmetric, Newton-Raphson,
pressure applied as a follower load on the deformed inner surface.

Verification:
  (1) small pressure  -> must match the linear Lame solution (Day 2)
  (2) nearly incompressible (nu -> 0.5) -> must match the exact incompressible
      neo-Hookean inflation solution

You write ONE function: neo_hookean(). Everything else is done.
Run:  python wall_neohookean.py      Outputs go to ./figures/
"""
import os
import numpy as np
from scipy.integrate import quad
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# ---------------- Parameters ----------------
a = 3.0e-3      # inner radius, undeformed [m]
b = 3.7e-3      # outer radius, undeformed [m]
E = 1.0e6       # small-strain Young's modulus [Pa]
p_phys = 13.3e3 # 100 mmHg [Pa]

gauss_pts = np.array([-1 / np.sqrt(3), 1 / np.sqrt(3)])


def lame_constants(nu):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    return lam, mu


def neo_hookean(lr, lt, lam, mu):
    """
    Compressible neo-Hookean, plane strain. Principal stretches:
        lr = radial stretch = 1 + du/dR,   lt = hoop stretch = 1 + u/R,   axial stretch = 1
        J  = lr * lt  (volume ratio),  lnJ = log(J)
    Strain energy (reduces EXACTLY to linear elasticity with the same lam, mu at small strain):
        W = mu/2 (lr^2 + lt^2 + 1 - 3) - mu lnJ + lam/2 lnJ^2

    Return:
      P : numpy array [P_r, P_t], the first Piola-Kirchhoff stresses  P_i = dW/d(l_i)
            P_r = mu*lr - mu/lr + lam*lnJ/lr
            P_t = mu*lt - mu/lt + lam*lnJ/lt
      C : 2x2 numpy array, the tangent  C_ij = dP_i/d(l_j)
            C_rr = mu + mu/lr^2 + lam*(1 - lnJ)/lr^2
            C_tt = mu + mu/lt^2 + lam*(1 - lnJ)/lt^2
            C_rt = C_tr = lam/(lr*lt)
    Sanity check you can do by hand: at lr = lt = 1, C = [[lam+2mu, lam],[lam, lam+2mu]],
    i.e. the Day 2 D matrix.
    """
    lr = 1 + du/dR
    lt = 1 + u/R
    J  = lr * lt 
    lnJ = np.log(J)
    W = mu/2 * (lr**2 + lt**2 + 1 - 3) - mu * lnJ + lam/2 * lnJ**2
    P_r = mu * lr - mu / lr + lam * lnJ / lr
    P_t = mu * lt - mu / lt + lam * lnJ / lt
    C_rr = mu + mu / lr**2 + lam * (1 - lnJ) / lr**2
    C_tt = mu + mu / lt**2 + lam * (1 - lnJ) / lt**2
    C_rt = lam / (lr * lt)
    return np.array([P_r, P_t]), np.array([[C_rr, C_rt], [C_rt, C_tt]])
    raise NotImplementedError


def solve(nu, p_final, n_el, n_steps=10, tol=1e-8, record=False):
    """
    Load stepping + Newton-Raphson. Returns reference nodes X, displacement u,
    and (if record) the residual norms of the last load step.
    """
    lam, mu = lame_constants(nu)
    X = np.linspace(a, b, n_el + 1)
    u = np.zeros(n_el + 1)
    residual_history = []

    for p in np.linspace(0, p_final, n_steps + 1)[1:]:      # apply pressure in steps
        residual_history = []
        for it in range(30):
            K = np.zeros((n_el + 1, n_el + 1))
            F_int = np.zeros(n_el + 1)
            for e in range(n_el):
                R1, R2 = X[e], X[e + 1]
                L = R2 - R1
                ue = u[e:e + 2]
                for xi in gauss_pts:
                    N1, N2 = (1 - xi) / 2, (1 + xi) / 2
                    R = N1 * R1 + N2 * R2
                    B = np.array([[-1 / L, 1 / L], [N1 / R, N2 / R]])   # same B as Day 2
                    lr = 1 + (ue[1] - ue[0]) / L
                    lt = 1 + (N1 * ue[0] + N2 * ue[1]) / R
                    P, C = neo_hookean(lr, lt, lam, mu)
                    F_int[e:e + 2] += B.T @ P * R * L / 2
                    K[e:e + 2, e:e + 2] += B.T @ C @ B * R * L / 2

            # Follower load: pressure acts on the DEFORMED inner radius a + u0,
            # so the external force depends on u0:  F0 = p (a + u0),  dF0/du0 = p
            F_ext = np.zeros(n_el + 1)
            F_ext[0] = p * (a + u[0])
            K[0, 0] -= p

            res = F_ext - F_int
            res_norm = np.linalg.norm(res)
            residual_history.append(res_norm)
            # Converged when the residual has dropped by a factor tol, or when the
            # correction du is negligible (for nu -> 0.5 round-off stops the residual
            # from falling further, but the displacements have stopped changing).
            if res_norm < tol * residual_history[0]:
                break
            du = np.linalg.solve(K, res)
            u += du
            if np.linalg.norm(du) < 1e-12 * np.linalg.norm(u):
                break
        else:
            raise RuntimeError(f"Newton did not converge at p = {p:.0f} Pa")

    return (X, u, residual_history) if record else (X, u)


def cauchy_stress(X, u, nu):
    """True (Cauchy) stresses at element mid-points, plotted against DEFORMED radius."""
    lam, mu = lame_constants(nu)
    Xm = 0.5 * (X[:-1] + X[1:])
    um = 0.5 * (u[:-1] + u[1:])
    lr = 1 + np.diff(u) / np.diff(X)
    lt = 1 + um / Xm
    sr, st = [], []
    for i in range(len(Xm)):
        P, _ = neo_hookean(lr[i], lt[i], lam, mu)
        sr.append(P[0] / lt[i])        # sigma_r = P_r * lr / J = P_r / lt
        st.append(P[1] / lr[i])        # sigma_t = P_t / lr
    return Xm + um, np.array(sr), np.array(st)


def lame_u_inner(p, nu):
    C = p * a**2 / (b**2 - a**2)
    return (1 + nu) / E * ((1 - 2 * nu) * C * a + C * b**2 / a)


def incompressible_pressure(r_inner, nu):
    """
    Exact incompressible neo-Hookean tube (plane strain). Volume conservation gives
        r^2 = R^2 + c,  with c = r_inner^2 - a^2
    and equilibrium gives  p = integral from r_inner to r_outer of mu (lt^2 - lr^2) / r dr
    with lt = r/R, lr = R/r. Returns the pressure needed to reach this inner radius.
    """
    _, mu = lame_constants(nu)
    c = r_inner**2 - a**2
    r_outer = np.sqrt(b**2 + c)
    integrand = lambda r: mu * (r**2 / (r**2 - c) - (r**2 - c) / r**2) / r
    return quad(integrand, r_inner, r_outer)[0]


if __name__ == "__main__":
    # ---- Check 1: small pressure -> Lame ----
    p_small = p_phys * 1e-3
    X, u = solve(0.45, p_small, 16)
    print(f"Check 1: u_inner(FEM) / u_inner(Lame) at tiny pressure = {u[0] / lame_u_inner(p_small, 0.45):.6f}  (expect 1.0000)")

    # ---- Newton convergence at 100 mmHg ----
    X, u, hist = solve(0.45, p_phys, 16, record=True)
    print("Newton residuals, last load step:", ["%.1e" % h for h in hist], " (expect quadratic drop)")
    print(f"Inner-wall hoop strain at 100 mmHg: nonlinear {u[0]/a*100:.2f} %, linear {lame_u_inner(p_phys, 0.45)/a*100:.2f} %")

    # ---- Check 2: nearly incompressible vs exact solution (shows volumetric locking) ----
    p_test = 40e3
    n_list = [8, 16, 32, 64, 128]
    print("\nCheck 2: relative error vs exact incompressible solution, p = 40 kPa")
    errs = {}
    for nu in [0.499, 0.4999]:
        errs[nu] = []
        for n in n_list:
            X, u = solve(nu, p_test, n, n_steps=20)
            p_exact = incompressible_pressure(a + u[0], nu)
            errs[nu].append(abs(p_exact - p_test) / p_test)
        print(f"  nu = {nu}: " + "  ".join(f"n={n}: {e:.1e}" for n, e in zip(n_list, errs[nu])))

    # ---- Fig 1: pressure vs inner radius: linear, nonlinear, exact incompressible ----
    p_vals = np.linspace(0, 60e3, 13)[1:]
    r_lin = [a + lame_u_inner(p, 0.4999) for p in p_vals]
    r_nl = [a + solve(0.4999, p, 64, n_steps=20)[1][0] for p in p_vals]
    r_grid = np.linspace(a * 1.001, max(r_nl) * 1.02, 60)
    p_ex = [incompressible_pressure(r, 0.4999) for r in r_grid]
    plt.figure(figsize=(5.5, 4))
    plt.plot(np.array(r_lin) * 1e3, p_vals / 133.3, "b--", label="linear (Lame)")
    plt.plot(np.array(r_nl) * 1e3, p_vals / 133.3, "ro", label="neo-Hookean FEM (64 el.)")
    plt.plot(r_grid * 1e3, np.array(p_ex) / 133.3, "k-", label="exact incompressible")
    plt.xlabel("deformed inner radius [mm]"); plt.ylabel("pressure [mmHg]")
    plt.title("Inflation curve, nu = 0.4999 (test range beyond physiological)")
    plt.legend(); plt.tight_layout()
    plt.savefig("figures/day3_inflation_curve.png", dpi=200)

    # ---- Fig 2: Newton convergence ----
    plt.figure(figsize=(5, 4))
    plt.semilogy(range(len(hist)), hist, "o-")
    plt.xlabel("Newton iteration"); plt.ylabel("residual norm [N/rad]")
    plt.title("Newton convergence at 100 mmHg")
    plt.tight_layout()
    plt.savefig("figures/day3_newton.png", dpi=200)

    # ---- Fig 3: convergence vs exact incompressible solution (locking) ----
    h = (b - a) / np.array(n_list)
    plt.figure(figsize=(5, 4))
    for nu, mk in [(0.499, "o-"), (0.4999, "s-")]:
        plt.loglog(h * 1e3, errs[nu], mk, label=f"nu = {nu}")
    plt.loglog(h * 1e3, errs[0.4999][0] * (h / h[0]) ** 2, "k--", label="slope 2")
    plt.xlabel("element size h [mm]"); plt.ylabel("relative pressure error [-]")
    plt.title("Nonlinear FEM vs exact incompressible solution")
    plt.legend(); plt.tight_layout()
    plt.savefig("figures/day3_incompressible_convergence.png", dpi=200)

    # ---- Fig 4: hoop stress through the wall at 100 mmHg, linear vs nonlinear ----
    X, u = solve(0.45, p_phys, 32)
    r_def, sr, st = cauchy_stress(X, u, 0.45)
    r_ref = np.linspace(a, b, 100)
    Cl = p_phys * a**2 / (b**2 - a**2)
    plt.figure(figsize=(5.5, 4))
    plt.plot(r_ref * 1e3, Cl * (1 + b**2 / r_ref**2) / 1e3, "b--", label="hoop, linear (Lame)")
    plt.plot(r_def * 1e3, st / 1e3, "r-", label="hoop, neo-Hookean (Cauchy)")
    plt.xlabel("radius [mm] (deformed for nonlinear)"); plt.ylabel("hoop stress [kPa]")
    plt.title("Wall stress at 100 mmHg, nu = 0.45")
    plt.legend(); plt.tight_layout()
    plt.savefig("figures/day3_hoop_stress.png", dpi=200)

    plt.show()
