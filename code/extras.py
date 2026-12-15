"""Helpers for the figures and tables of the tutorial that are not part of the program ksgrid.py itself:
a spherical atom on a fine radial grid (tests with added density), a small neural network as an exchange functional,
and derivatives from differences of energies."""
from types import SimpleNamespace as NS
import numpy as np
from scipy.special import expit
import ksgrid as ks

PI = np.pi


# ---------------------------------------------------------------------------------------------- differences of energies
def dE_dP_from_two_energies(f, P, d=1e-4):
    """derivative of the function f(P) with respect to the elements of a symmetric matrix: P_ij and P_ji are changed together"""
    n = len(P); out = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            D = np.zeros((n, n)); D[i, j] += 0.5; D[j, i] += 0.5
            out[i, j] = (f(P + d*D) - f(P - d*D))/(2*d)
    return out


def gradient_from_energies(sym, z, method, basis='6-31G', nr=60, na=30, charge=0, h=1e-3):
    """dE/dz_A from four complete calculations per nucleus (error of fourth order in h)"""
    out = []
    for A in range(len(z)):
        e = {}
        for s in (-2, -1, 1, 2):
            zz = np.array(z, float); zz[A] += s*h
            e[s] = ks.scf(ks.setup(ks.molecule(sym, zz, basis, charge), method, nr, na)).E
        out.append((e[-2] - 8*e[-1] + 8*e[1] - e[2])/(12*h))
    return np.array(out)


# ---------------------------------------------------------------------------------------------- an atom on a fine radial grid
def fine_atom(calc, r, parts, N=4000, RM=10.0):
    """The density of a finished calculation of an atom on N equally spaced radii up to RM, and the functional `parts`
    on it. v: the functional derivative de/drho - div(2 de/dsigma grad rho); vr: its first term alone.
    energy(eps, shell): E_xc of the density with eps electrons added in a shell; shell(r0, s): one electron in a thin
    spherical shell (a Gaussian in r of width s); mean(f, shell): integral of f times the shell."""
    h = RM/N; rs = (np.arange(N) + 0.5)*h; wt = 4*PI*rs*rs*h
    rho, dr, _ = ks.density(ks.basis_on_grid(calc.mol, rs, 0*rs), r.P)             # at (x, z) = (r, 0): d rho/dx = d rho/dr
    e, vr, vs = ks.evaluate(parts, rho, dr*dr); q = rs*rs*2*vs*dr
    v = vr - np.gradient(q, h)/(rs*rs)

    def energy(eps=0.0, sh=None):
        g, dg = (0, 0) if sh is None else sh
        return np.sum(wt*ks.evaluate(parts, rho + eps*g, (dr + eps*dg)**2)[0])

    def shell(r0, s):
        g = np.exp(-(rs - r0)**2/(2*s*s)); t = np.sum(wt*g)
        return g/t, -(rs - r0)/(s*s)*g/t
    return NS(rs=rs, wt=wt, rho=rho, v=v, vr=vr, energy=energy, shell=shell, mean=lambda f, sh: np.sum(wt*f*sh[0]))


def xc_matrix_two_forms(calc, P, n):
    """The exchange-correlation matrix of an atom for the density matrix P on a grid of n radii, obtained in three ways:
    chain: the sum over the points that the program uses (the derivative of the sum for E_xc);
    potential: v_xc = de/drho - (1/r^2) d/dr [r^2 2 de/dsigma drho/dr] evaluated at the points and integrated numerically;
    two: difference quotients of E_xc on the same grid."""
    mol = calc.mol; cn = ks.setup(mol, (calc.ax, calc.parts), nr=n); res = ks.energy(cn, P); f, wg = cn.bg[0], cn.grid.w

    def q(t):
        rho, d, _ = ks.density(ks.basis_on_grid(mol, t, 0*t), P); e, vr, vs = ks.evaluate(calc.parts, rho, d*d)
        return t*t*2*vs*d, vr
    x = cn.grid.x; hh = 1e-4*x; v = q(x)[1] - (q(x + hh)[0] - q(x - hh)[0])/(2*hh)/(x*x)
    return NS(Exc=res.xc, chain=res.Vxc, potential=(f*(wg*v)) @ f.T, two=dE_dP_from_two_energies(lambda Q: ks.energy(cn, Q).xc, P))


# ---------------------------------------------------------------------------------------------- a small network as a functional
KAPPA, MU = 0.804, 0.2195149727645171
FX_PBE = lambda s: 1 + KAPPA - KAPPA/(1 + MU*s*s/KAPPA)                       # the enhancement factor of PBE exchange
NET_START = np.array([1.0, 2.0, -3.0, 0.0, 3.0, -3.0, 0.0])                  # c, w1, b1, v1, w2, b2, v2
S_REF = np.arange(31)/10                                                     # the reference data: F_x of PBE at s = 0, 0.1, ..., 3


def net(p, x):
    """y = c + sum_j v_j g(w_j x + b_j) with the logistic function g; parameters p = [c, w1, b1, v1, w2, b2, v2, ...].
    Returns y, dy/dx and the derivatives of y with respect to all parameters."""
    y = p[0] + 0*x; dy = 0*x; dp = [1 + 0*x]
    for j in range(1, len(p), 3):
        h = expit(p[j]*x + p[j + 1]); y = y + p[j + 2]*h; dy = dy + p[j + 2]*p[j]*h*(1 - h)
        dp += [p[j + 2]*h*(1 - h)*x, p[j + 2]*h*(1 - h), h]
    return y, dy, np.array(dp)


def deviation(p):
    """D, the sum of the squared deviations of the network from the reference data, and dD/dp"""
    y, _, dp = net(p, S_REF); res = y - FX_PBE(S_REF)
    return np.sum(res*res), 2*dp @ res


def train(steps=100000, eta=0.01, p=NET_START, record=()):
    """gradient descent: p <- p - eta dD/dp. Returns the parameters and the parameters after the numbers of steps in record"""
    p = np.array(p, float); kept = {0: p.copy()}
    for k in range(1, steps + 1):
        p -= eta*deviation(p)[1]
        if k in record: kept[k] = p.copy()
    return p, kept


def x_net(p, deriv_p=None):
    """An exchange functional e = e_LDA(rho) F(s) whose enhancement factor is the network, in the form the program asks
    for: e, de/drho, de/dsigma. With deriv_p = k the first value is de/dp_k instead (for the training on energies)."""
    def f(rho, sig):
        ex = -ks.CX*rho**(4/3); r83 = rho**(8/3); s2 = sig/(ks.KF2*r83); s = np.sqrt(s2)
        F, dFds, dp = net(p, s)
        if deriv_p is not None: return ex*dp[deriv_p], 0*rho, 0*rho
        dF = dFds/(2*np.maximum(s, 1e-10))                                   # dF/d(s^2); the network has a slope at s = 0
        return ex*F, 4/3*ex/rho*F - 8/3*ex*dF*s2/rho, ex*dF/(ks.KF2*r83)
    return f


def net_method(p):
    """the method 'PBE with the network in place of the enhancement factor of exchange'"""
    return (0.0, [(x_net(p), 1.0), (ks.c_pbe, 1.0)])
