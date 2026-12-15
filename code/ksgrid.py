"""ksgrid.py: Kohn-Sham density functional theory on a grid, written as ordinary calculus.

Closed-shell Kohn-Sham and Hartree-Fock calculations for atoms and linear molecules. All nuclei lie on the z axis and
all basis functions are s-type Gaussians, so that every integral has a short closed formula and the density has
cylindrical symmetry: a point of space is given by (x, z), x being the distance from the axis.

The program is built around one function, energy(calc, P): the energy as a function of the density matrix P for a
fixed basis and a fixed grid. Everything else is a derivative of this function:
    the Kohn-Sham matrix          F = dE/dP                         (returned by energy)
    the forces                    dE/dz_A at fixed P, minus Tr(W dS/dz_A)   (gradient)
Atomic units throughout (hartree, bohr). Needs NumPy and SciPy.
"""
from types import SimpleNamespace as NS
import numpy as np
from scipy.linalg import eigh
from scipy.special import hyp1f1

PI = np.pi
Z_OF = {'H': 1, 'He': 2, 'Li': 3, 'Be': 4}
# for each element a list of contracted s functions (exponents, coefficients); only the s functions of each set
BASIS = {
    'STO-3G': {'H': [([3.42525091, 0.62391373, 0.16885540], [0.15432897, 0.53532814, 0.44463454])],
               'He': [([6.36242139, 1.15892300, 0.31364979], [0.15432897, 0.53532814, 0.44463454])]},
    '6-31G': {'H': [([18.7311370, 2.8253937, 0.6401217], [0.03349460, 0.23472695, 0.81375733]), ([0.1612778], [1.0])],
              'He': [([38.421634, 5.778030, 1.241774], [0.023766, 0.154679, 0.469630]), ([0.297964], [1.0])]},
    '6-311G': {'H': [([33.86500, 5.094790, 1.158790], [0.0254938, 0.190373, 0.852161]), ([0.325840], [1.0]), ([0.102741], [1.0])],
               'He': [([98.12430, 14.76890, 3.318830], [0.0287452, 0.208061, 0.837635]), ([0.874047], [1.0]), ([0.244564], [1.0])]},
}


def even_tempered(a0, ratio, n):
    """n uncontracted s functions whose exponents form a geometric series"""
    return [([a0*ratio**k], [1.0]) for k in range(n)]


def molecule(symbols, z, basis='6-31G', charge=0):
    """symbols: e.g. ['H', 'H']; z: positions of the nuclei on the axis; basis: a name from BASIS or {element: shells}"""
    shells = BASIS[basis] if isinstance(basis, str) else basis
    a, pa, fa, cols = [], [], [], []
    for A, el in enumerate(symbols):
        for exps, coefs in shells[el]:
            exps = np.asarray(exps, float); c = np.asarray(coefs, float)*(2*exps/PI)**0.75
            c = c/np.sqrt(np.sum(np.outer(c, c)*(PI/np.add.outer(exps, exps))**1.5))      # normalized contracted function
            cols.append((len(a), c)); a.extend(exps); pa.extend([A]*len(exps)); fa.append(A)
    C = np.zeros((len(a), len(cols)))                             # contraction matrix: primitives x basis functions
    for m, (start, c) in enumerate(cols):
        C[start:start + len(c), m] = c
    Z = np.array([Z_OF[el] for el in symbols], float)
    return NS(sym=list(symbols), Z=Z, z=np.asarray(z, float), a=np.array(a), pa=np.array(pa), fa=np.array(fa), C=C,
              n=len(cols), nocc=(int(Z.sum()) - charge)//2, shells=shells, charge=charge)


# ---------------------------------------------------------------------------------------------- integrals
def boys(m, t):
    """Boys function F_m(t) = integral over u from 0 to 1 of u^(2m) exp(-t u^2); dF_0/dt = -F_1"""
    return hyp1f1(m + 0.5, m + 1.5, -t)/(2*m + 1)


def nuclear_repulsion(mol):
    E, dE = 0.0, np.zeros(len(mol.z))
    for A in range(len(mol.z)):
        for B in range(A):
            d = mol.z[A] - mol.z[B]; E += mol.Z[A]*mol.Z[B]/abs(d)
            g = -mol.Z[A]*mol.Z[B]*np.sign(d)/d**2; dE[A] += g; dE[B] -= g
    return E, dE


def integrals(mol, znuc=None):
    """S overlap, T kinetic energy, V attraction to the nuclei, eri[i,j,k,l] = (ij|kl).
    For the forces: S1, T1, V1 and eri1 are the derivatives with respect to the position of the FIRST function
    (the nuclei stay where they are); VC[A] is the derivative of V when only nucleus A moves.
    znuc: positions of the nuclei if they differ from the centres of the basis functions (used in tests only)."""
    a, za, C, npr = mol.a, mol.z[mol.pa], mol.C, len(mol.a)
    znuc = mol.z if znuc is None else znuc
    A, B = a[:, None], a[None, :]
    p = A + B; mu = A*B/p; R = za[:, None] - za[None, :]
    K = np.exp(-mu*R*R); Pc = (A*za[:, None] + B*za[None, :])/p           # product of two Gaussians: factor and centre
    dK = -2*mu*R*K; dPc = A/p                                               # derivatives with respect to the first centre
    s = K*(PI/p)**1.5; s1 = dK*(PI/p)**1.5
    t = mu*(3 - 2*mu*R*R)*s; t1 = -4*mu*mu*R*s + mu*(3 - 2*mu*R*R)*s1
    v = np.zeros_like(s); v1 = np.zeros_like(s); vC = []
    for Zc, zc in zip(mol.Z, znuc):
        d = Pc - zc; f0 = boys(0, p*d*d); f1 = boys(1, p*d*d)
        v -= Zc*2*PI/p*K*f0
        v1 -= Zc*2*PI/p*(dK*f0 - K*f1*2*p*d*dPc)
        vC.append(-Zc*4*PI*K*d*f1)
    pf, Pf, Kf, dKf, dPf = p.ravel(), Pc.ravel(), K.ravel(), dK.ravel(), dPc.ravel()
    pq = pf[:, None] + pf[None, :]; rho = pf[:, None]*pf[None, :]/pq; D = Pf[:, None] - Pf[None, :]
    pre = 2*PI**2.5/(pf[:, None]*pf[None, :]*np.sqrt(pq)); f0 = boys(0, rho*D*D); f1 = boys(1, rho*D*D)
    g = pre*Kf[:, None]*Kf[None, :]*f0
    g1 = pre*Kf[None, :]*(dKf[:, None]*f0 - Kf[:, None]*f1*2*rho*D*dPf[:, None])
    c2 = lambda m: C.T @ m @ C
    c4 = lambda m: np.einsum('ai,bj,ck,dl,abcd->ijkl', C, C, C, C, m.reshape(npr, npr, npr, npr), optimize=True)
    return NS(S=c2(s), T=c2(t), V=c2(v), eri=c4(g), S1=c2(s1), T1=c2(t1), V1=c2(v1), eri1=c4(g1), VC=[c2(m) for m in vC])


# ---------------------------------------------------------------------------------------------- grid
def radial(n, R=1.0):
    """Gauss-Chebyshev points (second kind) mapped to r = R (1 + x)/(1 - x) (Becke 1988); the weights contain r^2"""
    th = np.arange(n, 0, -1)*PI/(n + 1); x = np.cos(th)
    r = R*(1 + x)/(1 - x)
    return r, PI/(n + 1)*np.sin(th)*2*R/(1 - x)**2*r*r


def becke(zat, x, z, k=3):
    """Becke's cell functions at the points (x, z): W[A] is 1 near nucleus A and 0 near the others, and the W[A] add
    up to 1 everywhere. dW[A, C] is the derivative of W[A] with respect to the position of nucleus C, point fixed."""
    m, ng = len(zat), len(x)
    d = np.hypot(x, z - zat[:, None]); dd = -(z - zat[:, None])/d              # distances to the nuclei, d d_A / d z_A
    p = np.ones((m, ng)); dp = np.zeros((m, m, ng))
    for A in range(m):
        for B in range(m):
            if A == B: continue
            RAB = abs(zat[A] - zat[B]); sg = np.sign(zat[A] - zat[B])
            f = (d[A] - d[B])/RAB; dmu = {A: dd[A]/RAB - f*sg/RAB, B: -dd[B]/RAB + f*sg/RAB}
            df = np.ones(ng)
            for _ in range(k):                                                  # the step is made sharper k times
                df = df*1.5*(1 - f*f); f = 1.5*f - 0.5*f**3
            s, ds = 0.5*(1 - f), -0.5*df
            dp[A] *= s                                                          # product rule
            for C, dm in dmu.items(): dp[A, C] += p[A]*ds*dm
            p[A] *= s
    tot = p.sum(0)
    return p/tot, dp/tot - p[:, None, :]*dp.sum(0)[None, :, :]/tot**2


def make_grid(mol, nr=60, na=30, k=3):
    """For every atom nr radial points times na directions (Gauss-Legendre in cos theta; the angle about the axis is
    integrated exactly and gives the factor 2 pi). The points of an atom move with its nucleus.
    w: weights; dw[C]: derivative of the weights with respect to the position of nucleus C; atom: owner of each point"""
    m = len(mol.z)
    u, wu = (np.zeros(1), np.array([2.0])) if m == 1 else np.polynomial.legendre.leggauss(na)
    r, wr = radial(nr)
    wq = (np.outer(wr, wu)*2*PI).ravel(); x0 = np.outer(r, np.sqrt(1 - u*u)).ravel(); z0 = np.outer(r, u).ravel()
    x, z, w, dw, atom = [], [], [], [], []
    for A in range(m):
        W, dW = becke(mol.z, x0, mol.z[A] + z0, k)
        own = (np.arange(m) == A)[:, None]
        x.append(x0); z.append(mol.z[A] + z0); atom.append(np.full(len(x0), A))
        w.append(wq*W[A]); dw.append(wq*(dW[A] - own*dW[A].sum(0)))             # moving A also moves its points
    return NS(x=np.concatenate(x), z=np.concatenate(z), w=np.concatenate(w), dw=np.concatenate(dw, axis=1),
              atom=np.concatenate(atom), nr=nr, na=na, k=k)


def basis_on_grid(mol, x, z):
    """values of the basis functions at the points and their derivatives: f, df/dx, df/dz, d2f/dxdz, d2f/dz2"""
    a = mol.a[:, None]; dz = z[None, :] - mol.z[mol.pa][:, None]; e = np.exp(-a*(x*x + dz*dz))
    return [mol.C.T @ q for q in (e, -2*a*x*e, -2*a*dz*e, 4*a*a*x*dz*e, (4*a*a*dz*dz - 2*a)*e)]


def density(bg, P):
    """density and its gradient at the grid points"""
    t = P @ bg[0]
    return np.sum(bg[0]*t, 0), 2*np.sum(bg[1]*t, 0), 2*np.sum(bg[2]*t, 0)


# ---------------------------------------------------------------------------------------------- density functionals
# Each function takes the density rho and sigma = |grad rho|^2 (arrays over the grid points; closed shell) and returns
# e, the energy per volume, de/drho and de/dsigma.
CX = 0.75*(3/PI)**(1/3)                                      # Dirac's constant
KF2 = 4*(3*PI*PI)**(2/3)                                     # s^2 = sigma/(KF2 rho^(8/3))


def x_slater(rho, sig):
    e = -CX*rho**(4/3)
    return e, 4/3*e/rho, 0*rho


def x_pbe(rho, sig, kappa=0.804, mu=0.2195149727645171):
    """exchange of Perdew, Burke and Ernzerhof (1996): e = e_LDA F(s), F = 1 + kappa - kappa/(1 + mu s^2/kappa)"""
    ex = -CX*rho**(4/3); r83 = rho**(8/3); s2 = sig/(KF2*r83)
    d = 1 + mu*s2/kappa; F = 1 + kappa - kappa/d; dF = mu/d**2
    return ex*F, 4/3*ex/rho*F - 8/3*ex*dF*s2/rho, ex*dF/(KF2*r83)


def ec_vwn(rs):
    """correlation energy per electron of the uniform gas and its derivative with respect to r_s: Vosko, Wilk, Nusair
    (1980), their fit to the Monte Carlo energies of Ceperley and Alder ('VWN5')"""
    A, x0, b, c = 0.0310907, -0.10498, 3.72744, 12.9352
    Q = np.sqrt(4*c - b*b); x = np.sqrt(rs); X = x*x + b*x + c; X0 = x0*x0 + b*x0 + c
    at = np.arctan(Q/(2*x + b)); q2 = Q*Q + (2*x + b)**2
    ec = A*(np.log(x*x/X) + 2*b/Q*at - b*x0/X0*(np.log((x - x0)**2/X) + 2*(b + 2*x0)/Q*at))
    dx = A*(2/x - (2*x + b)/X - 4*b/q2 - b*x0/X0*(2/(x - x0) - (2*x + b)/X - 4*(b + 2*x0)/q2))
    return ec, dx/(2*x)


def ec_pw92(rs):
    """Perdew and Wang (1992) with the constant A to seven digits, as it is used within PBE (Libxc: lda_c_pw_mod)"""
    A, a1, b1, b2, b3, b4 = 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294
    x = np.sqrt(rs); q0 = -2*A*(1 + a1*rs); q1 = 2*A*(b1*x + b2*rs + b3*rs*x + b4*rs*rs)
    q1p = A*(b1/x + 2*b2 + 3*b3*x + 4*b4*rs); lg = np.log(1 + 1/q1)
    return q0*lg, -2*A*a1*lg - q0*q1p/(q1*(q1 + 1))


def c_lda(ecf):
    def f(rho, sig):
        rs = (3/(4*PI*rho))**(1/3); ec, drs = ecf(rs)
        return rho*ec, ec - rs/3*drs, 0*rho
    return f


c_vwn, c_pw92 = c_lda(ec_vwn), c_lda(ec_pw92)
PBE_BETA, PBE_GAMMA = 0.06672455060314922, (1 - np.log(2))/PI**2


def c_pbe(rho, sig):
    """correlation of Perdew, Burke and Ernzerhof (1996): e = rho (ec_uniform + H)"""
    rs = (3/(4*PI*rho))**(1/3); ec, drs = ec_pw92(rs); bg = PBE_BETA/PBE_GAMMA; kF = (3*PI*PI*rho)**(1/3)
    ex = np.exp(-ec/PBE_GAMMA); A = bg/(ex - 1); t2f = PI/(16*kF*rho*rho); t2 = sig*t2f
    w = A*t2; den = 1 + w + w*w; Y = bg*t2*(1 + w)/den; H = PBE_GAMMA*np.log(1 + Y)
    dHdt2 = PBE_GAMMA/(1 + Y)*bg*(1 + 2*w)/den**2; dHdA = -PBE_GAMMA/(1 + Y)*bg*t2*t2*w*(2 + w)/den**2
    decdrho = -rs/(3*rho)*drs; dAdrho = A*A*ex/PBE_BETA*decdrho
    return rho*(ec + H), ec + H + rho*(decdrho + dHdA*dAdrho - 7/3*dHdt2*t2/rho), rho*dHdt2*t2f


# a method: the fraction of exact exchange and the parts of the density functional with their factors
METHODS = {'HF': (1.0, []), 'LDA': (0.0, [(x_slater, 1.0), (c_vwn, 1.0)]), 'LDAx': (0.0, [(x_slater, 1.0)]),
           'PBE': (0.0, [(x_pbe, 1.0), (c_pbe, 1.0)]), 'PBEx': (0.0, [(x_pbe, 1.0)]),
           'PBE0': (0.25, [(x_pbe, 0.75), (c_pbe, 1.0)])}


def evaluate(parts, rho, sig):
    """e, de/drho, de/dsigma of a functional at all points; no contribution where there is no density"""
    e, vr, vs = np.zeros_like(rho), np.zeros_like(rho), np.zeros_like(rho); ok = rho > 1e-14
    for f, c in parts:
        a = f(rho[ok], sig[ok]); e[ok] += c*a[0]; vr[ok] += c*a[1]; vs[ok] += c*a[2]
    return e, vr, vs


# ---------------------------------------------------------------------------------------------- the energy function
def setup(mol, method='LDA', nr=60, na=30, k=3):
    """everything that does not depend on the density matrix. method: a name from METHODS or (ax, parts)"""
    ax, parts = METHODS[method] if isinstance(method, str) else method
    calc = NS(mol=mol, ax=ax, parts=parts, ints=integrals(mol), grid=None, bg=None)
    calc.vnn, calc.dvnn = nuclear_repulsion(mol)
    if parts:
        calc.grid = make_grid(mol, nr, na, k); calc.bg = basis_on_grid(mol, calc.grid.x, calc.grid.z)
    return calc


def xc(calc, P):
    """E_xc = sum_g w_g e(rho_g, sigma_g) and its derivative with respect to the density matrix,
    V_ij = sum_g w_g [de/drho f_i f_j + 2 de/dsigma grad(rho).grad(f_i f_j)]"""
    f, fx, fz = calc.bg[:3]; w = calc.grid.w
    rho, gx, gz = density(calc.bg, P); e, vr, vs = evaluate(calc.parts, rho, gx*gx + gz*gz)
    G = ((gx*fx + gz*fz)*(w*vs)) @ f.T
    return np.sum(w*e), (f*(w*vr)) @ f.T + 2*(G + G.T), np.sum(w*rho)


def energy(calc, P):
    """the energy and its parts for the (symmetric) density matrix P, and F = dE/dP"""
    i = calc.ints; n = calc.mol.n
    J = np.einsum('ijkl,kl->ij', i.eri, P); K = np.einsum('ikjl,kl->ij', i.eri, P) if calc.ax else np.zeros((n, n))
    Exc, Vxc, nel = xc(calc, P) if calc.parts else (0.0, np.zeros((n, n)), np.nan)
    r = NS(T=np.sum(P*i.T), V=np.sum(P*i.V), J=0.5*np.sum(P*J), K=-0.25*calc.ax*np.sum(P*K), xc=Exc, nn=calc.vnn,
           Jm=J, Km=K, Vxc=Vxc, nel=nel, F=i.T + i.V + J - 0.5*calc.ax*K + Vxc)
    r.E = r.T + r.V + r.J + r.K + r.xc + r.nn
    return r


def scf(calc, P=None, tol=1e-11, maxit=1000, damp=0.0):
    """repeat: F = dE/dP, solve F C = S C eps, new P from the occupied orbitals; until P no longer changes"""
    n, nocc = calc.mol.n, calc.mol.nocc
    P = np.zeros((n, n)) if P is None else P
    for it in range(1, maxit + 1):
        r = energy(calc, P); eps, C = eigh(r.F, calc.ints.S)
        Pn = 2*C[:, :nocc] @ C[:, :nocc].T; dP = np.abs(Pn - P).max()
        if dP < tol: break
        P = Pn if it == 1 else (1 - damp)*Pn + damp*P
        if it == 60 and damp == 0: damp = 0.5                                   # a calculation that oscillates is damped
    r.P, r.eps, r.C, r.it, r.dP = P, eps, C, it, dP
    return r


# ---------------------------------------------------------------------------------------------- forces
def gradient(calc, r):
    """dE/dz_A for every nucleus A, from a finished calculation r, as a dictionary of parts (arrays over the nuclei):
       nn         repulsion between the nuclei
       hf         attraction of the density to the moved nucleus (basis functions not moved): Hellmann-Feynman
       h, J, K    the basis functions in the one-electron, Coulomb and exact-exchange energy move with the nucleus
       xc_basis   the basis functions in E_xc move, grid points and weights fixed
       xc_points  the grid points of the atom move with it
       xc_weights the weights of all points change
       S          -Tr(W dS/dz_A), W = 2 sum_i eps_i c_i c_i: the orbitals stay orthonormal
    Each part except the last is a partial derivative of energy(calc, P) at fixed P."""
    mol, i, P = calc.mol, calc.ints, r.P; m = len(mol.z); nocc = mol.nocc
    W = 2*(r.C[:, :nocc]*r.eps[:nocc]) @ r.C[:, :nocc].T
    g = {key: np.zeros(m) for key in ('nn', 'hf', 'h', 'J', 'K', 'xc_basis', 'xc_points', 'xc_weights', 'S')}
    g['nn'] = calc.dvnn.copy()
    J1 = np.einsum('ijkl,kl->ij', i.eri1, P)
    if calc.parts:
        gr = calc.grid; f, fx, fz, fxz, fzz = calc.bg
        rho, gx, gz = density(calc.bg, P); e, vr, vs = evaluate(calc.parts, rho, gx*gx + gz*gz)
        t, tx, tz = P @ f, P @ fx, P @ fz
        # change of rho, d(rho)/dx and d(rho)/dz at every point when basis function mu alone is moved by -dz
        a, bx, bz = 2*fz*t, 2*(fxz*t + fz*tx), 2*(fzz*t + fz*tz)
        q = gr.w*(vr*a + 2*vs*(gx*bx + gz*bz))
    for A in range(m):
        own = mol.fa == A
        g['hf'][A] = np.sum(P*i.VC[A])
        g['h'][A] = 2*np.sum(P[own]*(i.T1 + i.V1)[own])
        g['J'][A] = 2*np.sum(P[own]*J1[own])
        g['K'][A] = -calc.ax*np.einsum('ijkl,ik,jl->', i.eri1[own], P[own], P)
        g['S'][A] = -2*np.sum(W[own]*i.S1[own])
        if calc.parts:
            g['xc_basis'][A] = -np.sum(q[own])
            g['xc_points'][A] = np.sum(q[:, gr.atom == A])
            g['xc_weights'][A] = np.sum(gr.dw[A]*e)
    g['total'] = sum(g.values())
    return g


def run(symbols, z, method='LDA', basis='6-31G', nr=60, na=30, **kw):
    """a finished calculation in one call: returns (calc, result)"""
    calc = setup(molecule(symbols, z, basis), method, nr, na)
    return calc, scf(calc, **kw)


if __name__ == '__main__':
    calc, r = run(['He'], [0.0], 'LDA')
    print(f'He, LDA, 6-31G:  E = {r.E:.8f} Eh   ({r.it} cycles)')
    calc, r = run(['H', 'H'], [-1.0, 1.0], 'PBE', nr=50, na=24)
    g = gradient(calc, r)
    print(f'H2, PBE, 6-31G, R = 2.0:  E = {r.E:.8f} Eh   dE/dz of the second nucleus = {g["total"][1]:.8f} Eh/bohr')
