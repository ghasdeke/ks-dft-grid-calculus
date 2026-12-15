"""Tests of ksgrid.py by finite differences: every derivative the program uses is compared with a difference of two
values of the function it is the derivative of. Run:  python test_ksgrid.py"""
import numpy as np
from scipy.special import erf
import ksgrid as ks

np.set_printoptions(precision=8, suppress=True, linewidth=150)
worst = {}


def report(name, err, tol):
    worst[name] = (err, tol)
    print(f'  {"ok  " if err < tol else "FAIL"} {name:58s} {err:9.2e}   (limit {tol:.0e})')


def sigma(bg, P):
    rho, gx, gz = ks.density(bg, P)
    return rho, gx*gx + gz*gz


def displaced(mol, A, h):
    z = mol.z.copy(); z[A] += h
    return ks.molecule(mol.sym, z, mol.shells)


print('1. Boys function against the error function')
t = np.logspace(-6, 3, 400); f0 = 0.5*np.sqrt(np.pi/t)*erf(np.sqrt(t))
report('F0', np.abs(ks.boys(0, t)/f0 - 1).max(), 1e-13)
t = t[t > 0.1]; f0 = 0.5*np.sqrt(np.pi/t)*erf(np.sqrt(t))
report('F1 = (F0 - exp(-t))/(2t)', np.abs(ks.boys(1, t)/((f0 - np.exp(-t))/(2*t)) - 1).max(), 1e-12)
t = np.logspace(-6, 3, 400); h = 1e-4*np.maximum(t, 1e-2)
report('F1 = -dF0/dt', np.abs(ks.boys(1, t)/(-(ks.boys(0, t + h) - ks.boys(0, t - h))/(2*h)) - 1).max(), 1e-6)

print('2. integrals: derivatives with respect to the positions of the nuclei')
mol = ks.molecule(['H', 'He', 'H'], [-1.3, 0.2, 1.9], '6-31G'); I = ks.integrals(mol); h = 1e-4
for A in range(3):
    Ip, Im = ks.integrals(displaced(mol, A, h)), ks.integrals(displaced(mol, A, -h))
    own = (mol.fa == A).astype(float)
    for key in 'STV':
        first = getattr(I, key + '1')*own[:, None]; ana = first + first.T + (I.VC[A] if key == 'V' else 0)
        report(f'd{key}/dz_{A}', np.abs(ana - (getattr(Ip, key) - getattr(Im, key))/(2*h)).max(), 1e-7)
    first = I.eri1*own[:, None, None, None]
    ana = first + first.transpose(1, 0, 2, 3) + first.transpose(2, 3, 0, 1) + first.transpose(2, 3, 1, 0)
    report(f'd(ij|kl)/dz_{A}', np.abs(ana - (Ip.eri - Im.eri)/(2*h)).max(), 1e-7)

print('3. grid: derivatives of the weights (the points of an atom move with it)')
g = ks.make_grid(mol, 30, 12)
for A in range(3):
    num = (ks.make_grid(displaced(mol, A, h), 30, 12).w - ks.make_grid(displaced(mol, A, -h), 30, 12).w)/(2*h)
    report(f'dw/dz_{A}', np.abs(g.dw[A] - num).max()/np.abs(g.w).max(), 1e-7)
report('weights of a rigidly shifted molecule do not change', np.abs(g.dw.sum(0)).max()/np.abs(g.w).max(), 1e-13)

print('4. functionals: de/drho and de/dsigma against differences of e')
rho = np.array([0.3, 0.01, 2.0, 1e-4]); sig = np.array([0.5, 4e-4, 30.0, 1e-9])
for name, f in (('x_slater', ks.x_slater), ('x_pbe', ks.x_pbe), ('c_vwn', ks.c_vwn), ('c_pw92', ks.c_pw92), ('c_pbe', ks.c_pbe)):
    e, vr, vs = f(rho, sig); dr = 1e-5*rho; ds = 1e-5*sig
    report(f'{name}: de/drho', np.abs((f(rho + dr, sig)[0] - f(rho - dr, sig)[0])/(2*dr)/vr - 1).max(), 1e-8)
    if np.any(vs != 0):
        report(f'{name}: de/dsigma', np.abs((f(rho, sig + ds)[0] - f(rho, sig - ds)[0])/(2*ds)/vs - 1).max(), 1e-8)

print('5. F = dE/dP for a density matrix that is not self-consistent')
rng = np.random.default_rng(1)
for method in ('HF', 'LDA', 'PBE', 'PBE0'):
    calc = ks.setup(mol, method, 30, 12); n = mol.n
    c = rng.normal(size=(n, 2)); P = 2*c @ np.linalg.solve(c.T @ calc.ints.S @ c, c.T)       # four electrons in two orbitals
    F = ks.energy(calc, P).F; num = np.zeros((n, n)); d = 1e-5
    for i in range(n):
        for j in range(n):
            D = np.zeros((n, n)); D[i, j] += 0.5; D[j, i] += 0.5              # P stays symmetric
            num[i, j] = (ks.energy(calc, P + d*D).E - ks.energy(calc, P - d*D).E)/(2*d)
    report(f'{method}: F against differences of E', np.abs(F - num).max(), 1e-8)

print('6. forces: each part against a difference of the same part of the energy at fixed P; total against two SCF energies')
for label, sym, z, basis in (('H2', ['H', 'H'], [-1.0, 1.0], '6-31G'), ('HeH+', ['He', 'H'], [0.0, 1.5], '6-31G'),
                             ('H-He-H', ['H', 'He', 'H'], [-1.3, 0.2, 1.9], 'STO-3G')):
    charge = 1 if label == 'HeH+' else 0
    for method in ('HF', 'LDA', 'PBE', 'PBE0'):
        mol = ks.molecule(sym, z, basis, charge); calc = ks.setup(mol, method, 40, 16); r = ks.scf(calc); g = ks.gradient(calc, r)
        nocc = mol.nocc; W = 2*(r.C[:, :nocc]*r.eps[:nocc]) @ r.C[:, :nocc].T
        err_parts = err_tot = 0.0; h = 1e-4
        for A in range(len(z)):
            side = []
            for s in (+1, -1):
                zz = np.array(z, float); zz[A] += s*h; m2 = ks.molecule(sym, zz, basis, charge); c2 = ks.setup(m2, method, 40, 16)
                hf = np.sum(r.P*ks.integrals(mol, znuc=zz).V)                           # nuclei moved, functions not
                xb = xw = 0.0
                if calc.parts:
                    cb = ks.setup(m2, method, 40, 16); cb.grid = calc.grid; cb.bg = ks.basis_on_grid(m2, calc.grid.x, calc.grid.z)
                    xb = ks.energy(cb, r.P).xc                                           # functions moved, grid not
                    xw = np.sum(c2.grid.w*ks.evaluate(calc.parts, *sigma(calc.bg, r.P))[0])   # only the weights changed
                side.append((ks.energy(c2, r.P), hf, np.sum(W*c2.ints.S), ks.scf(c2).E, xb, xw))
            (ep, hfp, sp, Ep, xbp, xwp), (em, hfm, sm, Em, xbm, xwm) = side
            if calc.parts:
                err_parts = max(err_parts, abs(g['xc_basis'][A] - (xbp - xbm)/(2*h)), abs(g['xc_weights'][A] - (xwp - xwm)/(2*h)))
            num = {'nn': (ep.nn - em.nn)/(2*h), 'hf': (hfp - hfm)/(2*h), 'J': (ep.J - em.J)/(2*h), 'K': (ep.K - em.K)/(2*h),
                   'S': -(sp - sm)/(2*h), 'xc': (ep.xc - em.xc)/(2*h)}
            num['h'] = (ep.T + ep.V - em.T - em.V)/(2*h) - num['hf']
            ana = dict(g, xc=g['xc_basis'] + g['xc_points'] + g['xc_weights'])
            err_parts = max(err_parts, max(abs(ana[k][A] - num[k]) for k in num))
            err_tot = max(err_tot, abs(g['total'][A] - (Ep - Em)/(2*h)))
        report(f'{label:7s}{method:5s}: parts', err_parts, 2e-7)
        report(f'{label:7s}{method:5s}: total', err_tot, 2e-7)
        report(f'{label:7s}{method:5s}: forces add up to zero', abs(g['total'].sum()), 1e-9)

print('7. numbers of the web pages')
calc, r = ks.run(['He'], [0.0], 'LDA'); report('He, LDA, 6-31G: E = -2.826698', abs(r.E + 2.826698), 1e-6)
calc, r = ks.run(['H', 'H'], [-1.0, 1.0], 'PBE', nr=50, na=24); g = ks.gradient(calc, r)
web = {'nn': -0.25000, 'hf': 0.29213, 'h': 0.54130, 'J': -0.56550, 'xc': 0.19338, 'S': -0.12415, 'total': 0.08717}
ana = dict(g, xc=g['xc_basis'] + g['xc_points'] + g['xc_weights'])
report('H2, PBE, 6-31G, R = 2.0: parts of dE/dR', max(abs(ana[k][1] - v) for k, v in web.items()), 1e-5)
print('     ', {k: round(float(v[1]), 6) for k, v in g.items()})

bad = [k for k, (e, t) in worst.items() if not e < t]
print('\nall tests passed' if not bad else f'\nFAILED: {bad}')
