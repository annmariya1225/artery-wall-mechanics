import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# ---------------- Parameters ----------------
# Geometry and stiffness are PLACEHOLDERS of the right order for a carotid artery.
# Before the report, find a source for wall thickness and E and cite it.
a = 3.0e-3        # inner radius [m]
b = 3.7e-3        # outer radius [m]  (wall thickness 0.7 mm)
E = 1.0e6         # Young's modulus [Pa]
nu = 0.45         # Poisson's ratio [-] (not 0.5: lambda would be infinite)
p_i = 13.3e3      # inner pressure [Pa] = 100 mmHg
# outer pressure p_o = 0

# Lame constants and the plane-strain elasticity matrix D:
#   [sigma_r, sigma_theta] = D @ [eps_r, eps_theta]
lam = E * nu / ((1 + nu) * (1 - 2 * nu))
G = E / (2 * (1 + nu))
D = np.array([[lam + 2 * G, lam],
              [lam, lam + 2 * G]])

# 2-point Gauss quadrature on [-1, 1]
gauss_pts = np.array([-1 / np.sqrt(3), 1 / np.sqrt(3)])
gauss_wts = np.array([1.0, 1.0])


def lame_exact(r):
    """
    Exact plane-strain Lame solution for inner pressure p_i, outer pressure 0.
    With C = p_i a^2 / (b^2 - a^2):
        sigma_r     = C (1 - b^2 / r^2)
        sigma_theta = C (1 + b^2 / r^2)
        u           = (1 + nu) / E * ( (1 - 2 nu) C r + C b^2 / r )
    Return u, sigma_r, sigma_theta (r can be an array).
    """
    C = p_i * a**2 / (b**2 - a**2)
    sigma_r = C * (1 - b**2 / r**2)
    sigma_theta = C * (1 + b**2 / r**2)
    u = (1 + nu)/ E * ((1 - 2 * nu) * C * r + C * b**2 / r)

    return u, sigma_r, sigma_theta


def element_stiffness(r1, r2):
    """
    2x2 stiffness matrix of one linear element between radii r1 and r2.

        Ke = integral over the element of  B^T D B  r dr

    Inside the element, at local coordinate xi in [-1, 1]:
        shape functions   N1 = (1 - xi)/2,   N2 = (1 + xi)/2
        radius            r  = N1*r1 + N2*r2
        element length    L  = r2 - r1,      dr = (L/2) dxi
        strains:  eps_r = du/dr = (u2 - u1)/L
                  eps_theta = u/r = (N1*u1 + N2*u2)/r
        so  [eps_r, eps_theta] = B @ [u1, u2]  with
            B = [[-1/L,  1/L ],
                 [N1/r,  N2/r]]
    """
    L = r2 - r1
    Ke = np.zeros((2, 2))
    for xi, w in zip(gauss_pts, gauss_wts):
        # TODO 1: compute N1, N2 and r at this Gauss point
        N1 = (1 - xi) / 2
        N2 = (1 + xi) / 2
        r = N1 * r1 + N2 * r2
        # TODO 2: build B as a 2x2 numpy array
        B = np.array([[-1/L, 1/L],
                      [N1/r, N2/r]])
        # TODO 3: add this point's contribution:  Ke += B.T @ D @ B * r * w * L/2
        Ke += B.T @ D @ B * r * w * L/2
    return Ke


def solve(n_el):
    """Assemble, apply the pressure load, solve. Returns nodes, u, element mid-radii, stresses."""
    nodes = np.linspace(a, b, n_el + 1)
    K = np.zeros((n_el + 1, n_el + 1))
    F = np.zeros(n_el + 1)

    # Assembly: element e connects nodes e and e+1
    for e in range(n_el):
        K[e:e + 2, e:e + 2] += element_stiffness(nodes[e], nodes[e + 1])

    # Load: pressure p_i on the inner surface r = a pushes outward.
    # Work per radian = p_i * a * u(a), so the nodal force at node 0 is p_i * a.
    F[0] = p_i * a

    # No displacement BC is needed: the ring cannot move rigidly in the radial direction.
    u = np.linalg.solve(K, F)

    # Stresses at element mid-points
    r_mid = 0.5 * (nodes[:-1] + nodes[1:])
    L = np.diff(nodes)
    eps_r = np.diff(u) / L
    eps_t = 0.5 * (u[:-1] + u[1:]) / r_mid
    sig = D @ np.vstack([eps_r, eps_t])
    return nodes, u, r_mid, sig[0], sig[1]


if __name__ == "__main__":
    # ---- Solution with 16 elements vs Lame ----
    nodes, u, r_mid, sig_r, sig_t = solve(16)
    r_fine = np.linspace(a, b, 200)
    u_ex, sr_ex, st_ex = lame_exact(r_fine)
    print(f"inner-wall displacement u(a) = {u[0]*1e6:.2f} um,  strain u(a)/a = {u[0]/a*100:.2f} %")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(r_fine * 1e3, u_ex * 1e6, "k-", label="Lame (exact)")
    ax[0].plot(nodes * 1e3, u * 1e6, "ro", label="FEM, 16 elements")
    ax[0].set_xlabel("radius r [mm]"); ax[0].set_ylabel("radial displacement u [um]")
    ax[0].legend()
    ax[1].plot(r_fine * 1e3, st_ex / 1e3, "k-", label="sigma_theta, Lame")
    ax[1].plot(r_mid * 1e3, sig_t / 1e3, "ro", label="sigma_theta, FEM")
    ax[1].plot(r_fine * 1e3, sr_ex / 1e3, "b-", label="sigma_r, Lame")
    ax[1].plot(r_mid * 1e3, sig_r / 1e3, "bs", label="sigma_r, FEM")
    ax[1].set_xlabel("radius r [mm]"); ax[1].set_ylabel("stress [kPa]")
    ax[1].legend()
    fig.suptitle("Linear FEM vs Lame, p_i = 100 mmHg (placeholder wall properties)")
    fig.tight_layout()
    fig.savefig("figures/day2_fem_vs_lame.png", dpi=200)

    # ---- Convergence study ----
    n_list = [2, 4, 8, 16, 32, 64]
    err_u, err_s, h = [], [], []
    for n in n_list:
        nodes, u, r_mid, sig_r, sig_t = solve(n)
        u_ex_n, _, _ = lame_exact(nodes)
        _, _, st_ex_m = lame_exact(r_mid)
        err_u.append(np.max(np.abs(u - u_ex_n)) / np.max(np.abs(u_ex_n)))
        err_s.append(np.max(np.abs(sig_t - st_ex_m)) / np.max(np.abs(st_ex_m)))
        h.append((b - a) / n)
    err_u, err_s, h = map(np.array, (err_u, err_s, h))
    print(" n_el   rel. error u    rel. error sigma_theta")
    for n, eu, es in zip(n_list, err_u, err_s):
        print(f"{n:5d}   {eu:.3e}       {es:.3e}")
    print("observed order (u):          ", np.round(np.log2(err_u[:-1] / err_u[1:]), 3))
    print("observed order (sigma_theta):", np.round(np.log2(err_s[:-1] / err_s[1:]), 3))

    plt.figure(figsize=(5, 4))
    plt.loglog(h * 1e3, err_u, "o-", label="displacement")
    plt.loglog(h * 1e3, err_s, "s-", label="hoop stress (element mid-points)")
    plt.loglog(h * 1e3, err_u[0] * (h / h[0]) ** 2, "k--", label="slope 2")
    plt.xlabel("element size h [mm]"); plt.ylabel("max relative error [-]")
    plt.title("Mesh convergence vs Lame")
    plt.legend(); plt.tight_layout()
    plt.savefig("figures/day2_convergence.png", dpi=200)
    plt.show()
