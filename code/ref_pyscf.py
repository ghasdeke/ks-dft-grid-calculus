"""Comparison of ksgrid.py with PySCF. Needs PySCF (with Libxc). Run:  python ref_pyscf.py ref_pyscf.json

A. Same basis, same grid: the points and weights of ksgrid are handed to PySCF, so that both programs evaluate the
   same function E(P). Compared: total energy, E_xc, orbital energies, and the forces. With a grid that is given
   from outside PySCF cannot include the response of the grid; its forces are compared with the sum of the parts of
   ksgrid that do not involve the grid (all parts except xc_points and xc_weights).
B. Each program with its own fine grid: energies and complete forces (PySCF with grid_response = True).
C. The functionals at single points against Libxc.
D. A molecule in a production setting (water, PBE, def2-SVP, PySCF's own grids of several sizes): forces without and
   with the response of the grid against differences of energies.
"""
import json, sys, time
import numpy as np
import pyscf
from pyscf import gto, scf, dft
from pyscf.dft import libxc
import ksgrid as ks

XC = {'LDA': 'lda,vwn', 'LDAx': 'lda,', 'PBE': 'pbe,pbe', 'PBEx': 'pbe,', 'PBE0': 'pbe0'}       # 'vwn' in PySCF is VWN5
out = {'pyscf': pyscf.__version__, 'A': {}, 'B': {}, 'C': {}, 'D': {}}
t0 = time.time()


def pyscf_mol(mol):
    basis = {el: [[0] + [[float(a), float(c)] for a, c in zip(ex, co)] for ex, co in sh] for el, sh in mol.shells.items() if el in mol.sym}
    atom = [[el, (0.0, 0.0, float(z))] for el, z in zip(mol.sym, mol.z)]
    return gto.M(atom=atom, basis=basis, unit='Bohr', charge=mol.charge, verbose=0)


def pyscf_run(pm, method, grid=None, level=9, grid_response=False, forces=True):
    if method == 'HF':
        mf = scf.RHF(pm)
    else:
        mf = dft.RKS(pm); mf.xc = XC[method]; mf.small_rho_cutoff = 0
        if grid is None:
            mf.grids.level = level; mf.grids.prune = None
        else:
            mf.grids.coords = np.stack([grid.x, 0*grid.x, grid.z], axis=1); mf.grids.weights = grid.w.copy()
    mf.conv_tol = 1e-13; mf.conv_tol_grad = 1e-9; mf.verbose = 0
    e = mf.kernel(); assert mf.converged
    res = {'E': float(e), 'eps': [float(x) for x in mf.mo_energy]}
    if method != 'HF':
        if grid is not None: assert len(mf.grids.weights) == len(grid.w), 'PySCF did not keep the grid'
        n, exc, _ = mf._numint.nr_rks(pm, mf.grids, mf.xc, mf.make_rdm1()); res['Exc'] = float(exc); res['N'] = float(n)
        res['npoints'] = int(len(mf.grids.weights))
    if forces and pm.natm > 1:
        g = mf.nuc_grad_method(); g.verbose = 0
        if method != 'HF': g.grid_response = grid_response
        res['dEdz'] = [float(x) for x in g.kernel()[:, 2]]
    return res


SYSTEMS = [('He', ['He'], [0.0], 0), ('H2 R=1.4', ['H', 'H'], [-0.7, 0.7], 0), ('H2 R=2.0', ['H', 'H'], [-1.0, 1.0], 0),
           ('HeH+ R=1.5', ['He', 'H'], [0.0, 1.5], 1), ('He2 R=3.0', ['He', 'He'], [-1.5, 1.5], 0)]

print('A. same basis and same grid (ksgrid points and weights given to PySCF)')
print(f'{"system":12s}{"basis":8s}{"method":6s}{"E (ksgrid)":>16s}{"dE":>10s}{"dExc":>10s}{"d eps":>10s}{"d force":>10s}')
for label, sym, z, charge in SYSTEMS:
    for basis in ('STO-3G', '6-31G', '6-311G'):
        for method in ('HF', 'LDA', 'PBE', 'PBE0'):
            for nr, na in ((60, 30), (20, 8)):
                if method == 'HF' and (nr, na) != (60, 30): continue
                mol = ks.molecule(sym, z, basis, charge); calc = ks.setup(mol, method, nr, na); r = ks.scf(calc)
                p = pyscf_run(pyscf_mol(mol), method, calc.grid)
                rec = {'E': float(r.E), 'E_pyscf': p['E'], 'dE': float(r.E - p['E']), 'deps': float(np.abs(r.eps - np.array(p['eps'])).max())}
                if method != 'HF': rec['dExc'] = float(r.xc - p['Exc']); rec['npoints'] = p['npoints']
                if len(sym) > 1:
                    g = ks.gradient(calc, r); nogrid = g['total'] - g['xc_points'] - g['xc_weights']
                    rec.update(force=[float(x) for x in g['total']], force_without_grid=[float(x) for x in nogrid], force_pyscf=p['dEdz'],
                               dforce=float(np.abs(nogrid - np.array(p['dEdz'])).max()))
                out['A'][f'{label}/{basis}/{method}/{nr}x{na}'] = rec
                if (nr, na) == (60, 30):
                    print(f'{label:12s}{basis:8s}{method:6s}{r.E:16.10f}{rec["dE"]:10.1e}{rec.get("dExc", 0):10.1e}{rec["deps"]:10.1e}{rec.get("dforce", 0):10.1e}')
worst = {k: max(abs(v.get(k, 0)) for v in out['A'].values()) for k in ('dE', 'dExc', 'deps', 'dforce')}
out['A_worst'] = worst; print('largest deviations:', worst)

print('\nB. each program with its own fine grid (PySCF: level 9, not pruned, response of the grid included)')
print(f'{"system":12s}{"method":6s}{"E (ksgrid)":>16s}{"dE":>10s}{"force (ksgrid)":>18s}{"d force":>10s}')
for label, sym, z, charge in SYSTEMS:
    for method in ('LDA', 'PBE', 'PBE0'):
        mol = ks.molecule(sym, z, '6-31G', charge); calc = ks.setup(mol, method, 150, 60); r = ks.scf(calc)
        p = pyscf_run(pyscf_mol(mol), method, None, 9, True)
        rec = {'E': float(r.E), 'E_pyscf': p['E'], 'dE': float(r.E - p['E'])}; f = df = float('nan')
        if len(sym) > 1:
            g = ks.gradient(calc, r); f = float(g['total'][-1]); df = float(np.abs(g['total'] - np.array(p['dEdz'])).max())
            rec.update(force=[float(x) for x in g['total']], force_pyscf=p['dEdz'], dforce=df)
        out['B'][f'{label}/{method}'] = rec
        print(f'{label:12s}{method:6s}{r.E:16.10f}{rec["dE"]:10.1e}{f:18.10f}{df:10.1e}')

print('\nC. functionals at single points against Libxc: largest relative deviation of e, de/drho, de/dsigma')
pts = [(0.3, 0.5), (0.01, 0.0004), (2.0, 30.0), (1e-4, 1e-9)]
rho = np.array([p[0] for p in pts]); sig = np.array([p[1] for p in pts])
for name, f, xc in (('x_slater', ks.x_slater, 'lda,'), ('c_vwn', ks.c_vwn, ',vwn'), ('c_pw92', ks.c_pw92, ',lda_c_pw_mod'),
                    ('x_pbe', ks.x_pbe, 'pbe,'), ('c_pbe', ks.c_pbe, ',pbe')):
    lda = libxc.xc_type(xc) == 'LDA'
    arg = rho if lda else np.array([rho, np.sqrt(sig), 0*rho, 0*rho])
    exc, vxc = libxc.eval_xc(xc, arg, spin=0, deriv=1)[:2]
    e, vr, vs = f(rho, sig)
    dev = [float(np.abs(e/(rho*exc) - 1).max()), float(np.abs(vr/vxc[0] - 1).max())] + ([] if lda else [float(np.abs(vs/vxc[1] - 1).max())])
    out['C'][name] = {'points': pts, 'e': e.tolist(), 'vrho': vr.tolist(), 'vsigma': vs.tolist(), 'libxc_e': (rho*exc).tolist(),
                      'libxc_vrho': np.asarray(vxc[0]).tolist(), 'libxc_vsigma': None if lda else np.asarray(vxc[1]).tolist(), 'dev': dev}
    print(f'  {name:10s}', '  '.join(f'{d:.1e}' for d in dev))

print('\nD. water, PBE, def2-SVP with PySCF: forces without and with the response of the grid against differences of energies')
ATOM = [['O', (0.0, 0.0, 0.0)], ['H', (1.81, 0.09, 0.0)], ['H', (-0.45, 1.76, 0.06)]]                 # bohr, no symmetry


def water(coords, level):
    m = gto.M(atom=[[a, tuple(c)] for (a, _), c in zip(ATOM, coords)], basis='def2-svp', unit='Bohr', verbose=0)
    mf = dft.RKS(m); mf.xc = 'pbe,pbe'; mf.grids.level = level; mf.small_rho_cutoff = 0
    mf.conv_tol = 1e-13; mf.conv_tol_grad = 1e-9; mf.verbose = 0; mf.kernel(); assert mf.converged
    return mf


x0 = np.array([c for _, c in ATOM]); h = 2e-3
print(f'{"level":>6s}{"points":>8s}{"E":>18s}{"max |g - fd|, no response":>28s}{"with response":>16s}{"|sum of forces|, no response":>30s}{"with response":>16s}')
for level in (0, 1, 2, 3, 4, 5, 7, 9):
    mf = water(x0, level)
    g = mf.nuc_grad_method(); g.verbose = 0; g0 = g.kernel()
    g = mf.nuc_grad_method(); g.verbose = 0; g.grid_response = True; g1 = g.kernel()
    fd = np.zeros((3, 3))
    for a in range(3):
        for k in range(3):
            e = {}
            for s in (-2, -1, 1, 2):
                x = x0.copy(); x[a, k] += s*h; e[s] = water(x, level).e_tot
            fd[a, k] = (e[-2] - 8*e[-1] + 8*e[1] - e[2])/(12*h)
    rec = {'npoints': int(len(mf.grids.weights)), 'E': float(mf.e_tot), 'g_noresp': g0.tolist(), 'g_resp': g1.tolist(), 'g_fd': fd.tolist(),
           'err_noresp': float(np.abs(g0 - fd).max()), 'err_resp': float(np.abs(g1 - fd).max()),
           'sum_noresp': float(np.linalg.norm(g0.sum(0))), 'sum_resp': float(np.linalg.norm(g1.sum(0)))}
    out['D'][str(level)] = rec
    print(f'{level:6d}{rec["npoints"]:8d}{rec["E"]:18.10f}{rec["err_noresp"]:28.2e}{rec["err_resp"]:16.2e}{rec["sum_noresp"]:30.2e}{rec["sum_resp"]:16.2e}', flush=True)

out['seconds'] = time.time() - t0
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
print(f'\ndone in {out["seconds"]:.0f} s')
