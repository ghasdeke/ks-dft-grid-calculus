"""Every number quoted in the tutorial, in the order of the text.
Run:  python make_numbers.py   -> ../numbers.txt (readable) and ../numbers.json
Needs ksgrid.py, extras.py and, for the comparison with other programs, the files in reference/."""
import json, os, re
import numpy as np
import ksgrid as ks
import extras as ex

PI = np.pi
HERE = os.path.dirname(os.path.abspath(__file__))
LINES, DATA = [], {}
e_x = lambda rho: -ks.CX*rho**(4/3)
v_x = lambda rho: -4/3*ks.CX*rho**(1/3)


def out(s=''):
    print(s); LINES.append(s)


def head(s):
    out(); out('=== ' + s)


def tri(M):
    return f'11: {M[0, 0]:.6f}   12: {M[0, 1]:.6f}   22: {M[1, 1]:.6f}'


# ------------------------------------------------------------------------------------------ Section 2 and 3: helium, LDA
head('Sections 2-4. Helium, LDA, 6-31G, 60 radii')
calc, r = ks.run(['He'], [0.0], 'LDA'); mol = calc.mol; S = calc.ints.S
out(f'E = {r.E:.8f}   cycles {r.it}   eps = {r.eps[0]:.6f}, {r.eps[1]:.6f}   electrons on the grid {r.nel:.10f}')
out(f'P  {tri(r.P)}      S12 = {S[0, 1]:.6f}     c = {r.C[0, 0]:.6f}, {r.C[1, 0]:.6f}')
out(f'parts: T {r.T:.6f}  V {r.V:.6f}  J {r.J:.6f}  xc {r.xc:.6f}')
rho_at = lambda rr: ks.density(ks.basis_on_grid(mol, rr, 0*rr), r.P)[0]
DATA['he_lda'] = {'E': r.E, 'eps': r.eps.tolist(), 'P': r.P.tolist(), 'cycles': r.it}

head('Figure 1 and Table S1. Exchange energy of this density on 12 radii')
out('   g       r_g         w_g       rho_g     w_g e_g   dEx/drho_g   (1/w_g) dEx/drho_g')
rr, w = ks.radial(12); w = 4*PI*w; rho = rho_at(rr); rows = []
for k in range(12):
    rows.append([k + 1, rr[k], w[k], rho[k], w[k]*e_x(rho[k]), w[k]*v_x(rho[k]), v_x(rho[k])])
    out(f'  {k + 1:2d} {rr[k]:10.4f} {w[k]:12.4f} {rho[k]:11.5f} {w[k]*e_x(rho[k]):11.5f} {w[k]*v_x(rho[k]):12.5f} {v_x(rho[k]):12.5f}')
DATA['table1'] = rows
out('  small values: ' + '   '.join(f'g = {k + 1}: rho {rho[k]:.1e}, w e {w[k]*e_x(rho[k]):.1e}' for k in (8, 9, 10, 11)))
for n in (12, 24, 48, 96):
    rr, w = ks.radial(n); w = 4*PI*w; rho = rho_at(rr)
    out(f'  {n:3d} radii: electrons {np.sum(w*rho):.8f}   Ex = {np.sum(w*e_x(rho)):.8f}')
out('  complete calculations (LDA) with n radii: ' + '   '.join(f'{n}: {ks.run(["He"], [0.0], "LDA", nr=n)[1].E:.8f}' for n in (12, 24, 48, 60, 96)))

head('Section 3. Electrons added in a thin shell (exchange, r0 = 1 bohr, width 0.08 bohr)')
F = ex.fine_atom(calc, r, ks.METHODS['LDAx'][1], 4000, 10); sh = F.shell(1.0, 0.08); slope = F.mean(F.v, sh); E0 = F.energy()
out(f'  mean of v_x over the shell: {slope:.6f}')
for eps in (0.1, 0.01, 0.001):
    out(f'  {eps:5.3f} electrons: first order {slope*eps:.6f}   from two energies {F.energy(eps, sh) - E0:.6f}')

head('Table S2. The matrices of helium (LDA) and the derivative of the energy from two energies')
num = ex.dE_dP_from_two_energies(lambda Q: ks.energy(calc, Q).E, r.P); numxc = ex.dE_dP_from_two_energies(lambda Q: ks.energy(calc, Q).xc, r.P)
h = calc.ints.T + calc.ints.V
for name, M in (('h', h), ('J', r.Jm), ('Vxc', r.Vxc), ('F = h + J + Vxc', r.F), ('dE/dP from two energies', num), ('dExc/dP from two energies', numxc)):
    out(f'  {name:28s} {tri(M)}')
out(f'  largest difference F - dE/dP: {np.abs(r.F - num).max():.1e}')
DATA['table2'] = {'h': h.tolist(), 'J': r.Jm.tolist(), 'Vxc': r.Vxc.tolist(), 'F': r.F.tolist(), 'num': num.tolist()}

head('Figure 3. The orbital with the share s of the second basis function')


def state(s, calc=calc):
    u = np.array([1 - s, s]); du = np.array([-1.0, 1.0]); n2 = u @ S @ u; n = np.sqrt(n2); dn = du @ S @ u/n
    c = u/n; dc = du/n - u*dn/n2; res = ks.energy(calc, 2*np.outer(c, c))
    return res.E, 4*dc @ res.F @ c, res.F @ c, S @ c, c


for s in (0.15, r.C[1, 0]/(r.C[0, 0] + r.C[1, 0])):
    E, sl, Fc, Sc, c = state(s); two = (state(s + 1e-4)[0] - state(s - 1e-4)[0])/2e-4
    out(f'  s = {s:.4f}: E = {E:.6f}  slope from F {sl:.6f}  from two energies {two:.6f}   (Fc)/(Sc) = {Fc[0]/Sc[0]:.6f}, {Fc[1]/Sc[1]:.6f}')

# ------------------------------------------------------------------------------------------ Section 5: PBE
head('Section 5. Helium, PBE, 6-31G, 60 radii')
calc2, r2 = ks.run(['He'], [0.0], 'PBE'); P2 = r2.P
out(f'E = {r2.E:.8f}   cycles {r2.it}   eps = {r2.eps[0]:.6f}   Exc = {r2.xc:.8f}   Vxc {tri(r2.Vxc)}')
F2 = ex.fine_atom(calc2, r2, ks.METHODS['PBE'][1], 5000, 10)
out('  electrons added in a thin shell (width 0.05 bohr), change of Exc per electron:')
for r0 in (0.5, 1.0, 1.5, 2.0):
    sh = F2.shell(r0, 0.05); e = 1e-5
    out(f'    r0 = {r0:.1f}: from two energies {(F2.energy(e, sh) - F2.energy(-e, sh))/(2*e):.4f}   both terms {F2.mean(F2.v, sh):.4f}   de/drho alone {F2.mean(F2.vr, sh):.4f}')


head('Figure 4c and Table S3. Exchange-correlation matrix of helium (PBE, density of the 60-radii calculation) on grids of n radii')
out('   n   form                          11          12          22       largest deviation from two energies')
rows = []
for n in (8, 12, 16, 24, 32, 48, 64, 96):
    res = ex.xc_matrix_two_forms(calc2, P2, n); two, pot = res.two, res.potential
    for name, M in (('sum of the chain rule', res.chain), ('potential, then quadrature', pot), ('two energies', two)):
        out(f'  {n:3d}  {name:27s} {M[0, 0]:11.6f} {M[0, 1]:11.6f} {M[1, 1]:11.6f}    {np.abs(M - two).max():.1e}')
    rows.append({'n': n, 'Exc': res.Exc, 'chain': res.chain.tolist(), 'potential': pot.tolist(), 'two': two.tolist()})
    out(f'       Exc = {res.Exc:.8f}')
DATA['table3'] = rows

# ------------------------------------------------------------------------------------------ Section 6: complete calculations
head('Figure 5 and Section S7. H2 (R = 2.0, PBE, 6-31G): the gradient term of sum P V in the two forms')
import figures
c = ks.setup(ks.molecule(['H', 'H'], [-1.0, 1.0], '6-31G'), 'PBE', 50, 24); q = ks.scf(c); rows = []
for nr, na in ((50, 24), (20, 8)):
    cg = ks.setup(c.mol, 'PBE', nr, na); gr = cg.grid; f = cg.bg[0]
    qa, qb, v2 = figures.h2_gga_terms(cg, q.P, gr.x, gr.z); qb5 = figures.h2_gga_terms(cg, q.P, gr.x, gr.z, 1e-5)[1]
    rho, gx, gz = ks.density(cg.bg, q.P); vr = ks.evaluate(cg.parts, rho, gx*gx + gz*gz)[1]
    Vpot = (f*(gr.w*(vr + v2))) @ f.T; Vch = ks.energy(cg, q.P).Vxc; two = ex.dE_dP_from_two_energies(lambda Q: ks.energy(cg, Q).xc, q.P)
    row = {'grid': [nr, na], 'a': float(gr.w @ qa), 'b': float(gr.w @ qb), 'b_step1e-5': float(gr.w @ qb5),
           'chain': float(np.abs(Vch - two).max()), 'potential': float(np.abs(Vpot - two).max())}; rows.append(row)
    out(f'  grid {nr} x {na}: sum of 2 e_sigma |grad rho|^2 {row["a"]:.10f}   of -rho div(2 e_sigma grad rho) {row["b"]:.10f}'
        f' (step 1e-5: {row["b_step1e-5"]:.10f})   difference {row["b"] - row["a"]:.2e}')
    out(f'      largest deviation from two energies: derivative of the sum {row["chain"]:.1e}   potential, then quadrature {row["potential"]:.1e}')
DATA['twoforms'] = rows

head('Section 6. The cycles of the calculation for helium (LDA), starting from P = 0')
P = np.zeros((2, 2))
for it in range(1, 40):
    res = ks.energy(calc, P); eps, C = ks.eigh(res.F, S); Pn = 2*C[:, :1] @ C[:, :1].T; dP = np.abs(Pn - P).max()
    if it <= 6 or dP < 1e-11: out(f'  cycle {it:2d}: E = {res.E:.8f}   largest change of P {dP:.1e}')
    if dP < 1e-11: break
    P = Pn

head('Table S9. Energies, 6-31G; this program (60 x 30) against PySCF (same grid; own grid, level 9) and ORCA (DefGrid3)')
SYSTEMS = (('He', ['He'], [0.0], 0), ('H2 R=1.4', ['H', 'H'], [-0.7, 0.7], 0), ('H2 R=2.0', ['H', 'H'], [-1.0, 1.0], 0), ('HeH+ R=1.5', ['He', 'H'], [0.0, 1.5], 1))
ref = json.load(open(os.path.join(HERE, 'reference', 'ref_pyscf.json'))); orca = json.load(open(os.path.join(HERE, 'reference', 'ref_orca.json')))
rows = []
for label, sym, z, charge in SYSTEMS:
    for method in ('HF', 'LDA', 'PBE', 'PBE0'):
        res = ks.scf(ks.setup(ks.molecule(sym, z, '6-31G', charge), method)); row = {'system': label, 'method': method, 'E': res.E}
        a = ref['A'].get(f'{label}/6-31G/{method}/60x30')
        b = ref['B'].get(f'{label}/{method}'); o = orca.get(label.replace(' R=', '_') + '_' + method)
        row['same_grid'] = a['dE'] if a else None; row['pyscf'] = b['E_pyscf'] - res.E if b else None; row['orca'] = o['E_orca'] - res.E if o else None
        rows.append(row)
        fmt = lambda x: '     -    ' if x is None else f'{x:10.1e}'
        out(f'  {label:11s} {method:5s} E = {res.E:.8f}   PySCF same grid {fmt(row["same_grid"])}   PySCF own grid {fmt(row["pyscf"])}   ORCA {fmt(row["orca"])}')
DATA['table4'] = rows
out('  PBE and PBE0 with the rounded parameters beta = 0.066725 and mu = 0.21952 in this program: ORCA - this work')
x_rounded = lambda rho, sig: ks.x_pbe(rho, sig, mu=0.21952); beta = ks.PBE_BETA; DATA['orca_rounded'] = {}
for label, sym, z, charge in SYSTEMS:
    for method, ax in (('PBE', 0.0), ('PBE0', 0.25)):
        ks.PBE_BETA = 0.066725                                    # c_pbe reads this constant when it is called
        res = ks.scf(ks.setup(ks.molecule(sym, z, '6-31G', charge), (ax, [(x_rounded, 1 - ax), (ks.c_pbe, 1.0)])))
        ks.PBE_BETA = beta
        DATA['orca_rounded'][f'{label}/{method}'] = d = orca[label.replace(' R=', '_') + '_' + method]['E_orca'] - res.E
        out(f'    {label:11s} {method:5s} E = {res.E:.8f}   ORCA - this work {d:10.1e}')
out(f'    largest: {max(abs(v) for v in DATA["orca_rounded"].values()):.1e}')
A = ref['A']; out(f'  PySCF on the same grid, all {len(A)} records: largest |dE| {max(abs(v["dE"]) for v in A.values()):.1e}; keys of a record: {sorted(next(iter(A.values())))}')
out(f'  worst of part A as stored: {ref.get("A_worst")}')

# ------------------------------------------------------------------------------------------ Section 7: forces
head('Figure 7. H2, PBE, 6-31G, grid 50 x 24: the mixing parameter t of R kept at R + delta, orbital renormalized')
h2 = lambda R: (lambda c: (c, ks.scf(c)))(ks.setup(ks.molecule(['H', 'H'], [-R/2, R/2], '6-31G'), 'PBE', 50, 24))
c1, r1 = h2(2.0); c0 = r1.C[:, 0]; share = lambda q: q.C[1, 0]/(q.C[0, 0] + q.C[1, 0])
for d in (0.4, 0.2, 0.1, 0.05, 0.025, 0.0125):
    cd, rd = h2(2.0 + d); keep = ks.energy(cd, 2*np.outer(c0, c0)/(c0 @ cd.ints.S @ c0)).E
    out(f'  delta = {d:6.4f}: change of the energy {rd.E - r1.E:+.6f}   cost of keeping t {keep - rd.E:.2e}   share {share(r1):.4f} -> {share(rd):.4f}')

head('Figure 8a and Table S4. Parts of dE/dz of the second nucleus (Eh/bohr), PBE, 6-31G')
KEYS = ('nn', 'hf', 'h', 'J', 'K', 'S', 'xc_basis', 'xc_points', 'xc_weights', 'total')
rows = []
for label, sym, z, charge in (('H2 R=2.0', ['H', 'H'], [-1.0, 1.0], 0), ('HeH+ R=1.5', ['He', 'H'], [0.0, 1.5], 1)):
    for nr, na in ((50, 24), (20, 8)):
        c = ks.setup(ks.molecule(sym, z, '6-31G', charge), 'PBE', nr, na); q = ks.scf(c); g = ks.gradient(c, q)
        fd = ex.gradient_from_energies(sym, z, 'PBE', '6-31G', nr, na, charge); nogrid = g['total'] - g['xc_points'] - g['xc_weights']
        out(f'  {label}, grid {nr} x {na} ({len(c.grid.w)} points): E = {q.E:.8f}')
        for k in KEYS: out(f'      {k:11s}' + ''.join(f'{x:14.8f}' for x in g[k]))
        out('      two energies' + ''.join(f'{x:14.8f}' for x in fd)[1:])
        out(f'      without the grid terms' + ''.join(f'{x:14.8f}' for x in nogrid) + f'   error {np.abs(nogrid - fd).max():.1e}   sum over the nuclei {nogrid.sum():.1e}')
        out(f'      complete: error {np.abs(g["total"] - fd).max():.1e}   sum over the nuclei {g["total"].sum():.1e}   points + weights {g["xc_points"][1] + g["xc_weights"][1]:.2e}')
        rows.append({'system': label, 'grid': [nr, na], 'E': q.E, 'fd': fd.tolist(), **{k: g[k].tolist() for k in KEYS}})
DATA['table5'] = rows

head('Figure 9 and Section S8. The two contributions of the grid as integrals (H2, R = 2.0, PBE, 6-31G, nucleus at z = +1)')
import figures
c = ks.setup(ks.molecule(['H', 'H'], [-1.0, 1.0], '6-31G'), 'PBE', 50, 24); q = ks.scf(c); g = ks.gradient(c, q)
out(f'  grid 50 x 24: (ii) points {g["xc_points"][1]:.6f}   (iii) weights {g["xc_weights"][1]:.6f}')
for hx in (0.02, 0.01):
    xs = np.arange(hx/2, 12, hx); zs = np.arange(-14, 14, hx); X, Z = np.meshgrid(xs, zs); x, z = X.ravel(), Z.ravel(); tot = np.zeros(2)
    for i in range(0, len(x), 400000):
        e, dez, WA, dWz = figures.h2_fields(c, q.P, x[i:i + 400000], z[i:i + 400000]); dv = 2*PI*x[i:i + 400000]*hx*hx
        tot += [np.sum(WA*dez*dv), np.sum(e*dWz*dv)]
    out(f'  rectangular mesh, spacing {hx} bohr, |z| < 14, x < 12: integral of W_A de/dz {tot[0]:.6f}   of e dW_A/dz {tot[1]:.6f}')
DATA['gridmap'] = {'points': float(g['xc_points'][1]), 'weights': float(g['xc_weights'][1]), 'mesh': tot.tolist()}
out('  on a finite grid: (iii) = field of Figure 9c on the points of A + (points of A - points of B) applied to e dW_A/dz_A')
DATA['gridmap']['split'] = {}
for nr, na in ((20, 8), (50, 24)):
    c = ks.setup(ks.molecule(['H', 'H'], [-1.0, 1.0], '6-31G'), 'PBE', nr, na); q = ks.scf(c); g = ks.gradient(c, q); gr = c.grid
    rho_g, gx, gz = ks.density(c.bg, q.P); e = ks.evaluate(c.parts, rho_g, gx*gx + gz*gz)[0]
    u, wu = np.polynomial.legendre.leggauss(na); rr, wr = ks.radial(nr); wq = np.tile((np.outer(wr, wu)*2*PI).ravel(), 2)  # radii x directions
    W, dW = ks.becke(c.mol.z, gr.x, gr.z, gr.k); onA = gr.atom == 1
    field = np.sum((wq*e*(-dW[1].sum(0)))[onA]); DA = wq*e*dW[1, 1]; rest = DA[onA].sum() - DA[~onA].sum()
    out(f'    {nr} x {na}: (iii) {g["xc_weights"][1]:.8f} = {field:.8f} + ({rest:+.2e});   (ii) + (iii) {g["xc_points"][1] + g["xc_weights"][1]:+.2e}, (ii) + field alone {g["xc_points"][1] + field:+.2e}')
    DATA['gridmap']['split'][f'{nr}x{na}'] = [float(field), float(rest)]

head('Figure 8b and Table S6. Deviation of the analytic gradient from energy differences against the size of the grid')
import figures
out('  H2 (this program): radii x directions, points, error without the grid terms, error of the complete derivative')
for q in figures.force_errors_h2(): out(f'    {q["nr"]:3d} x {q["na"]:2d} {q["points"]:6d}   {q["without"]:.1e}   {q["complete"]:.1e}')
out('  H2O, PBE/def2-SVP (PySCF 2.14.0): level, points, E, largest error without / with grid_response, |sum of forces| without / with')
for q in figures.force_errors_water(): out(f'    {q["level"]:2d} {q["points"]:7d}  {q["E"]:.8f}   {q["without"]:.2e}  {q["complete"]:.1e}   {q["sum_without"]:.2e}  {q["sum_complete"]:.0e}')
DATA['fig9'] = {'h2': figures.force_errors_h2(), 'water': figures.force_errors_water()}
X, miss, full = figures.water_missing(); nm = np.linalg.norm; ang = [float(np.degrees(np.arccos(miss[i] @ X[i]/(nm(miss[i])*nm(X[i]))))) for i in (1, 2)]
out('  Figure 10, H2O on level 0: part of the force that the default gradient leaves out, per nucleus (O, H, H), 1e-3 Eh/bohr: ' + ', '.join(f'{1e3*nm(v):.2f}' for v in miss)
    + '   share of the complete force: ' + ', '.join(f'{nm(v)/nm(f):.3f}' for v, f in zip(miss, full)))
out(f'    angle to the O-H bond at the H atoms: {ang[0]:.1f} and {ang[1]:.1f} degrees   largest component perpendicular to the plane of the nuclei: {1e3*np.abs(miss[:, 2]).max():.2f}   norm of the sum: {1e3*nm(miss.sum(0)):.2f}')
DATA['fig10'] = {'left_out': miss.tolist(), 'share': [float(nm(v)/nm(f)) for v, f in zip(miss, full)], 'angle_to_bond': ang, 'sum': float(nm(miss.sum(0)))}
out('  Table S10, H2O on level 0: gradient without / with grid_response per nucleus (O, H, H), Eh/bohr, in the axes of the input')
for a, g0, g1 in zip('OHH', ref['D']['0']['g_noresp'], ref['D']['0']['g_resp']): out(f'    {a}  ' + ' '.join(f'{v:+.6f}' for v in g0) + '     ' + ' '.join(f'{v:+.6f}' for v in g1))
c = ks.setup(ks.molecule(['H', 'H'], [-1.0, 1.0], '6-31G'), 'PBE', 80, 20); g = ks.gradient(c, ks.scf(c))
out(f'  H2 with 80 x 20 = 1600 points per atom (not in the sequence above): (ii) + (iii) {g["xc_points"][1] + g["xc_weights"][1]:+.1e}')

head('Section 7, Table S4 and Table S5. Consistency with the energy is not convergence with the grid (H2, R = 2.0, PBE, 6-31G)')
h2mol, conv = ks.molecule(['H', 'H'], [-1.0, 1.0], '6-31G'), []
for nr, na in ((20, 8), (50, 24), (150, 60), (250, 100)):
    c = ks.setup(h2mol, 'PBE', nr, na); g = ks.gradient(c, ks.scf(c)); grid = g['xc_points'][1] + g['xc_weights'][1]
    out(f'  {nr:3d} x {na:3d} = {nr*na:5d} per atom: complete {g["total"][1]:.9f}   without the grid terms {g["total"][1] - grid:.9f}')
    conv.append({'grid': [nr, na], 'complete': g['total'][1], 'without': g['total'][1] - grid})
out('  1200 points per atom, divided differently between radii and directions: (ii) + (iii) of the second nucleus')
for nr, na in ((30, 40), (40, 30), (50, 24), (60, 20), (75, 16), (100, 12)):
    c = ks.setup(h2mol, 'PBE', nr, na); g = ks.gradient(c, ks.scf(c)); grid = g['xc_points'][1] + g['xc_weights'][1]
    out(f'    {nr:3d} x {na:2d}: {grid: .2e}   complete {g["total"][1]:.9f}')
    conv.append({'grid': [nr, na], 'complete': g['total'][1], 'without': g['total'][1] - grid})
out('  refining radii and directions separately; G - G(250 x 100)')
G_ref = next(q['complete'] for q in conv if q['grid'] == [250, 100])
for nr, na in ((60, 20), (60, 100), (250, 20), (250, 100)):
    c = ks.setup(h2mol, 'PBE', nr, na); g = ks.gradient(c, ks.scf(c)); grid = g['xc_points'][1] + g['xc_weights'][1]
    out(f'    {nr:3d} x {na:3d}: (ii) + (iii) {grid: .2e}   G - G(250 x 100) {g["total"][1] - G_ref: .2e}')
    conv.append({'grid': [nr, na], 'complete': g['total'][1], 'without': g['total'][1] - grid})
DATA['convergence'] = conv

# ------------------------------------------------------------------------------------------ Section 8: a network as a functional
head('Section 8. A network with seven parameters in place of the enhancement factor of PBE exchange')
p, kept = ex.train(100000, record=(100, 1000, 10000)); fine = np.linspace(0, 3, 601)
for k in (0, 100, 1000, 10000): out(f'  after {k:6d} steps: D = {ex.deviation(kept[k])[0]:.3e}')
out(f'  after 100000 steps: D = {ex.deviation(p)[0]:.3e}   largest |dD/dp| {np.abs(ex.deviation(p)[1]).max():.1e}   largest deviation on [0, 3]: {np.abs(ex.net(p, fine)[0] - ex.FX_PBE(fine)).max():.4f}')
out('  parameters c, w1, b1, v1, w2, b2, v2: ' + ', '.join(f'{x:.6f}' for x in p))
dfd = np.array([(ex.deviation(p + 1e-6*np.eye(7)[k])[0] - ex.deviation(p - 1e-6*np.eye(7)[k])[0])/2e-6 for k in range(7)])
out(f'  dD/dp against two values of D at the start: {np.abs(ex.deviation(ex.NET_START)[1] - np.array([(ex.deviation(ex.NET_START + 1e-6*np.eye(7)[k])[0] - ex.deviation(ex.NET_START - 1e-6*np.eye(7)[k])[0])/2e-6 for k in range(7)])).max():.1e}')
DATA['network'] = {'p': p.tolist(), 'D': ex.deviation(p)[0]}
y0, dy0 = (float(x) for x in ex.net(p, np.array(0.0))[:2])
out(f'  at s = 0: F_x = {y0:.5f}, dF_x/ds = {dy0:.4f} (PBE: 1 and 0); de_x/dsigma = e_x(LDA) (dF_x/ds) s/(2 sigma) therefore grows like 1/sqrt(sigma)')
Ft = lambda t: float(ex.net(p, np.array(abs(t)))[0]); hh = 1e-4
out(f'  F_x(|t|) at t = 0, step 1e-4: one-sided quotients {(Ft(-hh) - Ft(0))/(-hh):+.5f} and {(Ft(hh) - Ft(0))/hh:+.5f}, central {(Ft(hh) - Ft(-hh))/(2*hh):.1e}')
for label, sym, z, nr, na in (('He', ['He'], [0.0], 60, 30), ('H2 R=1.4', ['H', 'H'], [-0.7, 0.7], 60, 30), ('H2 R=2.0', ['H', 'H'], [-1.0, 1.0], 60, 30)):
    c = ks.setup(ks.molecule(sym, z, '6-31G'), ex.net_method(p), nr, na); q = ks.scf(c)
    rho_g, gx, gz = ks.density(c.bg, q.P); sig = gx*gx + gz*gz; ok = rho_g > 1e-14
    s_g = np.sqrt(sig[ok]/(ks.KF2*rho_g[ok]**(8/3)))
    out(f'  {label} ({nr} x {na}): points with density {ok.sum()}, with sigma = 0 exactly {(sig[ok] == 0).sum()}, smallest s {s_g.min():.1e}, smallest sigma {sig[ok].min():.1e}')
m = ex.net_method(p); rows = []
out('  Table S8: the same program with the network')
for label, sym, z in (('He', ['He'], [0.0]), ('H2 R=1.4', ['H', 'H'], [-0.7, 0.7]), ('H2 R=2.0', ['H', 'H'], [-1.0, 1.0])):
    mo = ks.molecule(sym, z, '6-31G'); cp = ks.setup(mo, 'PBE'); rp = ks.scf(cp); cn = ks.setup(mo, m); rn = ks.scf(cn)
    two = ex.dE_dP_from_two_energies(lambda Q: ks.energy(cn, Q).E, rn.P); row = {'system': label, 'E_pbe': rp.E, 'E_net': rn.E, 'dF': float(np.abs(rn.F - two).max())}
    line = f'    {label:9s} E(PBE) = {rp.E:.6f}   E(network) = {rn.E:.6f}   difference {1e3*(rn.E - rp.E):+.3f} mEh   F against two energies {row["dF"]:.1e}'
    if len(z) > 1:
        gp, gn = ks.gradient(cp, rp)['total'][1], ks.gradient(cn, rn)['total'][1]; fd = ex.gradient_from_energies(sym, z, m)[1]
        row.update(g_pbe=gp, g_net=gn, dg=abs(gn - fd)); line += f'\n              dE/dz: PBE {gp:.6f}   network {gn:.6f}   against two energies {abs(gn - fd):.1e}'
    out(line); rows.append(row)
DATA['table7'] = rows
mo = ks.molecule(['He'], [0.0], '6-31G'); rn = ks.scf(ks.setup(mo, m))
fixed = np.array([ks.energy(ks.setup(mo, (0.0, [(ex.x_net(p, k), 1.0)])), rn.P).xc for k in range(7)])
scf2 = np.array([(ks.scf(ks.setup(mo, ex.net_method(p + 1e-4*np.eye(7)[k]))).E - ks.scf(ks.setup(mo, ex.net_method(p - 1e-4*np.eye(7)[k]))).E)/2e-4 for k in range(7)])
out('  helium: derivative of the energy with respect to the parameters')
out('    at fixed P:               ' + ' '.join(f'{x:10.6f}' for x in fixed))
out('    from two complete calculations: ' + ' '.join(f'{x:10.6f}' for x in scf2) + f'    largest difference {np.abs(fixed - scf2).max():.1e}')
DATA['dEdp'] = {'fixed': fixed.tolist(), 'scf': scf2.tolist()}

head('Section 8 and Section S9. Outside the data, and where the difference of the energies comes from')
for x in (3.0, 5.0, 1e4): out(f'  s = {x:g}: network {float(ex.net(p, np.array(x))[0]):.4f}   PBE {float(ex.FX_PBE(x)):.4f}')
out('  exchange energy of the network minus that of PBE at the converged PBE density (60 x 30), split at s = 3 (mEh)')
DATA['outside'] = {}
for label, sym, z in (('He', ['He'], [0.0]), ('H2 R=1.4', ['H', 'H'], [-0.7, 0.7]), ('H2 R=2.0', ['H', 'H'], [-1.0, 1.0])):
    c = ks.setup(ks.molecule(sym, z, '6-31G'), 'PBE', 60, 30); q = ks.scf(c); rho_g, gx, gz = ks.density(c.bg, q.P); ok = rho_g > 1e-14
    s_g = np.zeros_like(rho_g); s_g[ok] = np.sqrt((gx*gx + gz*gz)[ok]/(ks.KF2*rho_g[ok]**(8/3))); exl = np.where(ok, -ks.CX*np.abs(rho_g)**(4/3), 0)
    d = c.grid.w*exl*(ex.net(p, s_g)[0] - ex.FX_PBE(s_g)); lo, hi = d[s_g <= 3].sum(), d[s_g > 3].sum(); n_hi = np.sum((c.grid.w*rho_g)[s_g > 3])/np.sum(c.grid.w*rho_g)
    out(f'    {label:9s} s <= 3: {1e3*lo:+.3f}   s > 3: {1e3*hi:+.3f}   total {1e3*(lo + hi):+.3f}   share of s > 3: {hi/(lo + hi):.0%}   electrons at s > 3: {n_hi:.1%}')
    DATA['outside'][label] = {'inside': lo, 'outside': hi, 'electrons_outside': n_hi}
mo = ks.molecule(['H', 'H'], [-0.7, 0.7], '6-31G'); mix = lambda lam: (0.0, [(ks.x_pbe, 1 - lam), (ex.x_net(p), lam), (ks.c_pbe, 1.0)])
slope = (ks.scf(ks.setup(mo, mix(1e-3))).E - ks.scf(ks.setup(mo, mix(-1e-3))).E)/2e-3; ends = ks.scf(ks.setup(mo, mix(1.0))).E - ks.scf(ks.setup(mo, mix(0.0))).E
out(f'  H2 R=1.4, F_x = (1 - lambda) F_PBE + lambda F_net: dE/dlambda at 0 from two SCF energies {1e3*slope:.6f} mEh, E(1) - E(0) {1e3*ends:.6f} mEh')
DATA['outside']['slope'] = [slope, ends]

open(os.path.join(HERE, '..', 'numbers.txt'), 'w', encoding='utf-8').write('\n'.join(LINES) + '\n')
json.dump(DATA, open(os.path.join(HERE, '..', 'numbers.json'), 'w'), indent=1)
