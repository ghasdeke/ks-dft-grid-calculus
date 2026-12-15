"""Figures of the tutorial. Run:  python figures.py [name ...]   -> ../figures/<name>.pdf and .png
Text is set by LaTeX in Computer Modern, like the manuscript (needs latex and dvipng). Colours: blue, red and ochre of the
companion web pages; black and grey for reference curves. Widths: one column 3.25 in, two columns 7 in."""
import json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import AutoMinorLocator, NullLocator
import ksgrid as ks
import extras as ex
import molrender as mr

PI = np.pi
BLUE, RED, OCHRE, GREY, INK = '#1244b8', '#a80f18', '#c98500', '#7f7f7f', '#000000'
SHADE = '#e4e4e4'
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'figures'); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    'text.usetex': True, 'font.family': 'serif', 'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.fontsize': 9, 'text.latex.preamble': r'\usepackage{amsmath}\usepackage{bm}\newcommand{\Eh}{E_\mathrm{h}}\newcommand{\xc}{\mathrm{xc}}',
    'axes.linewidth': 0.6, 'axes.edgecolor': INK, 'axes.labelpad': 3,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 3.5, 'ytick.major.size': 3.5, 'xtick.minor.size': 2, 'ytick.minor.size': 2,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.45, 'ytick.minor.width': 0.45,
    'xtick.major.pad': 4, 'ytick.major.pad': 4, 'lines.linewidth': 1.2, 'lines.markersize': 4.5,
    'legend.frameon': False, 'legend.handlelength': 2.4, 'legend.borderaxespad': 0.7, 'legend.labelspacing': 0.35,
    'pdf.fonttype': 42, 'savefig.dpi': 600, 'pgf.texsystem': 'pdflatex', 'pgf.rcfonts': False})
plt.rcParams['pgf.preamble'] = plt.rcParams['text.latex.preamble']
COL1, COL2 = 3.25, 7.0
OPEN = {'mfc': 'white', 'mew': 0.9}
ARROW = {'arrowstyle': '-|>', 'lw': 0.8, 'color': INK, 'mutation_scale': 8, 'shrinkA': 0, 'shrinkB': 0}


def diverging(lim):
    """blue - white - red, with a colour scale proportional to the square root of the magnitude (maps of H2)"""
    from matplotlib.colors import FuncNorm, LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('bwr', [BLUE, '#7d9be0', '#ffffff', '#e08a8f', RED])
    return cmap, FuncNorm((lambda v: np.sign(v)*np.sqrt(np.abs(v)), lambda v: np.sign(v)*v*v), vmin=-lim, vmax=lim)


def h2_maps(titles, maps, notes, unit, ticks, name, lim, extra=None):
    """three panels in the plane through the nuclei of H2 (z from -3.5 to 3.5, x from -2.4 to 2.4 bohr) and a colour
    bar; maps: None for a panel that extra(axes) draws itself"""
    Z0, X0 = 3.5, 2.4; cmap, norm = diverging(lim)
    W_IN, GAP, L, FH = 1.74, 0.15, 0.47, 1.98; fig = plt.figure(figsize=(COL2, FH)); w = W_IN/COL2; h = W_IN*(2*X0)/(2*Z0)/FH; y0 = 0.4/FH
    axs = [fig.add_axes([(L + i*(W_IN + GAP))/COL2, y0, w, h]) for i in range(3)]
    for ax, m in zip(axs, maps):
        if m is not None: im = ax.imshow(m, extent=(-Z0, Z0, -X0, X0), origin='lower', cmap=cmap, norm=norm, interpolation='bilinear')
    if extra: extra(axs)
    for i, ax in enumerate(axs):
        ax.plot([-1, 1], [0, 0], ls='none', marker='o', ms=2.4, color=INK, zorder=4)
        ax.set_xlim(-Z0, Z0); ax.set_ylim(-X0, X0); ax.set_xticks([-3, -2, -1, 0, 1, 2, 3]); ax.set_yticks([-2, -1, 0, 1, 2])
        ax.set_xticklabels(['', '$-2$', '', '0', '', '2', '']); ax.set_xlabel('$z$ (bohr)')
        ax.set_yticklabels(['$-2$', '', '0', '', '2'] if i == 0 else [])
    axs[0].set_ylabel('$x$ (bohr)')
    for ax, title in zip(axs, titles): ax.set_title(title, fontsize=9, pad=5)
    for ax, note in zip(axs, notes):
        if note: ax.text(-3.2, 1.95, note, ha='left', va='top', zorder=5)
    cax = fig.add_axes([(L + 3*W_IN + 2*GAP + 0.09)/COL2, y0, 0.07/COL2, h])
    cb = fig.colorbar(im, cax=cax, ticks=ticks); cb.outline.set_linewidth(0.6)
    cb.ax.set_yticklabels([('0' if v == 0 else f'${v:g}$') for v in ticks]); cb.ax.tick_params(direction='in', length=2.5, width=0.5)
    cb.set_label(rf'per area ({unit})', labelpad=2)
    letters(fig, (axs[0], 'a'), (axs[1], 'b'), (axs[2], 'c')); save(fig, name)


def save(fig, name):
    # the PDF is typeset by pdflatex (pgf backend): the usetex route of matplotlib drops the minus sign of cmsy (code 0)
    fig.savefig(os.path.join(OUT, name + '.pdf'), backend='pgf'); fig.savefig(os.path.join(OUT, name + '.png'), dpi=300); plt.close(fig)
    print('written', name)


def minor(*axes):
    for ax in axes:
        if ax.get_xscale() == 'linear': ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        if ax.get_yscale() == 'linear': ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def letters(fig, *pairs, dy=5):
    """(a), (b), ... above the top left corner of each panel, flush with its leftmost label"""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    for ax, letter in pairs:
        x0 = inv.transform((ax.get_tightbbox(r).x0, 0))[0]
        fig.text(max(x0, 0.004), ax.get_position().y1 + dy/72/fig.get_figheight(), rf'\textbf{{({letter})}}', ha='left', va='bottom', fontsize=10)


def box(ax, x, y, text, w, h, shade=False, **kw):
    ax.add_patch(Rectangle((x - w/2, y - h/2), w, h, fc=SHADE if shade else 'white', ec=INK, lw=0.6, zorder=2))
    ax.text(x, y, text, ha='center', va='center', zorder=3, **kw)


def helium(method='LDA'):
    calc, r = ks.run(['He'], [0.0], method)
    return calc, r, (lambda rr: ks.density(ks.basis_on_grid(calc.mol, rr, 0*rr), r.P)[0])


e_x = lambda rho: -ks.CX*rho**(4/3)
v_x = lambda rho: -4/3*ks.CX*rho**(1/3)


# ---------------------------------------------------------------- 1. the energy as a function of twelve numbers
def twelve_variables():
    calc, r, rho_at = helium()
    rr, w = ks.radial(12); w = 4*PI*w; rho = rho_at(rr); ok = rr < 100; rf = np.logspace(-2, 2, 400)
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL1, 4.1), sharex=True, gridspec_kw={'left': 0.19, 'right': 0.955, 'bottom': 0.105, 'top': 0.94, 'hspace': 0.17})
    a.plot(rf, rho_at(rf), color=GREY, lw=0.8); a.plot(rr[ok], rho[ok], 'o', color=BLUE)
    a.set_ylabel(r'density $\rho_g$ (bohr$^{-3}$)'); a.set_ylim(-0.1, 3.1)
    b.axhline(0, color=INK, lw=0.5); b.vlines(rr[ok], 0, (w*e_x(rho))[ok], color=BLUE, lw=1.0); b.plot(rr[ok], (w*e_x(rho))[ok], 'o', color=BLUE)
    b.set_ylabel(r'contribution $w_g\,e_x(\rho_g)$ ($\Eh$)'); b.set_xscale('log'); b.set_xlim(0.01, 100); b.set_ylim(-0.29, 0.03)
    b.set_xlabel(r'distance from the nucleus $r_g$ (bohr)')
    b.text(0.96, 0.07, r'$E_x = \sum_g w_g\,e_x(\rho_g)$' + '\n' + rf'$\phantom{{E_x}} = {np.sum(w*e_x(rho)):.4f}\,\Eh$', transform=b.transAxes, ha='right', va='bottom')
    minor(a, b); letters(fig, (a, 'a'), (b, 'b')); save(fig, 'twelve_variables')


# ---------------------------------------------------------------- 2. the functional derivative: three grids, one curve, one test
def functional_derivative():
    calc, r, rho_at = helium()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(COL2, 2.75), gridspec_kw={'wspace': 0.44, 'left': 0.08, 'right': 0.975, 'bottom': 0.165, 'top': 0.89})
    rf = np.logspace(-2, 1, 400); b.plot(rf, v_x(rho_at(rf)), color=INK, lw=0.8, zorder=1, label=r'$v_x(r)$')
    for n, col, mk, ms in ((12, BLUE, 'o', 4.5), (24, RED, 's', 3.8), (48, OCHRE, '^', 4.2)):
        rr, w = ks.radial(n); w = 4*PI*w; rho = rho_at(rr); ok = (rr > 0.01) & (rr < 10)
        a.plot(rr[ok], (w*v_x(rho))[ok], color=col, lw=0.9, marker=mk, ms=ms, zorder=3, label=f'{n} radii')
        b.plot(rr[ok], v_x(rho)[ok], ls='none', color=col, marker=mk, ms=ms, zorder=3)
    for ax in (a, b):
        ax.set_xscale('log'); ax.set_xlim(0.01, 10); ax.set_xlabel('distance from the nucleus (bohr)')
    a.legend(loc='lower left'); b.legend(loc='upper left', handlelength=1.2)
    a.set_ylabel(r'$\partial E_x/\partial\rho_g$ ($\Eh$\,bohr$^3$)'); b.set_ylabel(r'$(1/w_g)\,\partial E_x/\partial\rho_g$ ($\Eh$)')
    # the test: electrons added in a thin shell
    F = ex.fine_atom(calc, r, ks.METHODS['LDAx'][1], 4000, 10); sh = F.shell(1.0, 0.08)
    eps = np.linspace(0, 0.2, 41); E0 = F.energy(); dE = np.array([F.energy(e, sh) - E0 for e in eps]); slope = F.mean(F.v, sh)
    c.plot(eps, 1e3*slope*eps, color=INK, lw=0.9, ls=(0, (4, 2)), label='prediction')
    c.plot(eps, 1e3*dE, color=BLUE, lw=1.3, marker='o', markevery=10, clip_on=False, zorder=3, label='two energies')
    c.set_xlim(0, 0.2); c.set_xticks([0, 0.1, 0.2]); c.set_xlabel('electrons added in the shell'); c.set_ylabel(r'change of $E_x$ (m$\Eh$)')
    c.legend(loc='lower left', handlelength=2.0)
    minor(a, b, c); letters(fig, (a, 'a'), (b, 'b'), (c, 'c')); save(fig, 'functional_derivative')


# ---------------------------------------------------------------- 3. the orbital of lowest energy
def stationarity():
    calc, r, _ = helium(); S = calc.ints.S

    def state(s):                                                 # orbital with the share s of the second basis function, normalized
        u = np.array([1 - s, s]); du = np.array([-1.0, 1.0]); n2 = u @ S @ u; n = np.sqrt(n2); dn = du @ S @ u/n
        c = u/n; dc = du/n - u*dn/n2; res = ks.energy(calc, 2*np.outer(c, c))
        return res.E, 4*dc @ res.F @ c
    ss = np.linspace(0, 1, 201); E = np.array([state(s)[0] for s in ss]); smin = r.C[1, 0]/(r.C[0, 0] + r.C[1, 0])
    fig, ax = plt.subplots(figsize=(COL1, 2.75), gridspec_kw={'left': 0.185, 'right': 0.955, 'bottom': 0.155, 'top': 0.965})
    ax.plot(ss, E, color=BLUE, lw=1.3)
    for s0, half in ((0.15, 0.13), (smin, 0.17)):
        E0, sl = state(s0); xs = np.array([s0 - half, s0 + half])
        ax.plot(xs, E0 + sl*(xs - s0), color=INK, lw=0.8); ax.plot(s0, E0, 'o', color=INK)
    ax.set_xlim(0, 1); ax.set_xlabel(r'mixing parameter $s$ of $\chi_2$'); ax.set_ylabel(r'energy $E$ ($\Eh$)')
    E0, sl = state(0.15)
    ax.text(0.2, E0 + 0.02, r'slope from $\mathbf{F}$' + '\n' + rf'$= {sl:.3f}\,\Eh$', ha='left', va='bottom')
    ax.text(smin, state(smin)[0] - 0.025, r'slope zero: $\mathbf{Fc}=\varepsilon\,\mathbf{Sc}$', ha='center', va='top'); ax.set_ylim(state(smin)[0] - 0.115, None)
    minor(ax); save(fig, 'stationarity')
    return {'s': 0.15, 'slope': sl, 'smin': smin}


# ---------------------------------------------------------------- 5. gradient-dependent functionals: scheme, test, two forms of the matrix
def gradients():
    fig = plt.figure(figsize=(COL2, 4.7))
    ax = fig.add_axes([0.0, 0.625, 1.0, 0.33]); ax.set_axis_off(); ax.set_xlim(0, 20); ax.set_ylim(0, 20*0.33*4.7/7.0)
    ax.plot([0.8, 19.2], [0.85, 0.85], color=INK, lw=0.6, zorder=1)
    for x, lab in zip((2, 6, 10, 14, 18), (r'$\rho_{k-2}$', r'$\rho_{k-1}$', r'$\rho_k$', r'$\rho_{k+1}$', r'$\rho_{k+2}$')):
        hot = x == 10
        ax.plot(x, 0.85, 'o', ms=6.5 if hot else 5.5, color=BLUE if hot else 'white', mec=BLUE if hot else INK, mew=0.8, zorder=3)
        ax.text(x, 0.3, lab, ha='center', va='center')
    ax.annotate('', (18, 1.3), (14, 1.3), arrowprops={'arrowstyle': '<->', 'lw': 0.6, 'color': INK, 'mutation_scale': 7, 'shrinkA': 0, 'shrinkB': 0})
    ax.text(16, 1.42, '$h$', ha='center', va='bottom')
    for x, lab in ((6, r"$h\,e(\rho_{k-1},\rho'_{k-1})$"), (10, r"$h\,e(\rho_k,\rho'_k)$"), (14, r"$h\,e(\rho_{k+1},\rho'_{k+1})$")):
        box(ax, x, 3.5, lab, 3.3, 0.8)
        ax.annotate('', (x, 3.1), (10, 1.1), arrowprops=dict(ARROW, color=BLUE))
    ax.text(7.7, 1.8, r"through $\rho'_{k-1}$", ha='right', va='center'); ax.text(12.3, 1.8, r"through $\rho'_{k+1}$", ha='left', va='center')
    ax.text(10.2, 2.6, r'through $\rho_k$', ha='left', va='center')
    ax.text(10, 4.4, r"$E=\sum_k h\,e(\rho_k,\rho'_k), \qquad \rho'_k=(\rho_{k+1}-\rho_{k-1})/2h$", ha='center', va='center')
    # (b) electrons added in a thin shell, PBE
    b = fig.add_axes([0.085, 0.085, 0.385, 0.43]); calc, r, _ = helium('PBE'); F = ex.fine_atom(calc, r, ks.METHODS['PBE'][1], 5000, 10)
    r0 = np.linspace(0.3, 3.0, 55); two, full, first = [], [], []
    for x in r0:
        sh = F.shell(x, 0.05); e = 1e-5
        two.append((F.energy(e, sh) - F.energy(-e, sh))/(2*e)); full.append(F.mean(F.v, sh)); first.append(F.mean(F.vr, sh))
    b.plot(r0[::6], two[::6], ls='none', marker='o', ms=5, color=INK, zorder=3, label='two energies', **OPEN)
    b.plot(r0, full, color=BLUE, lw=1.3, label='both terms'); b.plot(r0, first, color=RED, lw=1.3, ls=(0, (4, 2)), label='first term alone')
    b.set_xlim(0.2, 3.1); b.set_xticks([1, 2, 3]); b.set_xlabel('radius of the shell (bohr)'); b.set_ylabel(r'change of $E_\xc$ per electron ($\Eh$)')
    b.legend(loc='lower right')
    # (c) the two forms of the exchange-correlation matrix on grids of n radii
    c = fig.add_axes([0.6, 0.085, 0.385, 0.43]); ns = (8, 12, 16, 24, 32, 48, 64, 96); chain, pot = [], []
    for n in ns:
        q = ex.xc_matrix_two_forms(calc, r.P, n); chain.append(np.abs(q.chain - q.two).max()); pot.append(np.abs(q.potential - q.two).max())
    c.plot(ns, chain, color=BLUE, lw=1.0, marker='o', ms=4.2, label='derivative\nof the sum')
    c.plot(ns, pot, color=RED, lw=1.0, ls=(0, (4, 2)), marker='s', ms=5, label='potential,\nthen quadrature', **OPEN)
    c.set_xscale('log'); c.set_yscale('log'); c.set_ylim(2e-11, 3e-2); c.set_xlim(6.5, 120); c.set_xticks([8, 12, 24, 48, 96]); c.set_xticklabels(['8', '12', '24', '48', '96'])
    c.xaxis.set_minor_locator(NullLocator()); c.set_yticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2])
    c.set_xlabel('number of radii $n$'); c.set_ylabel(r'largest deviation of $\mathbf{V}^\xc$ ($\Eh$)'); c.legend(loc='lower left', bbox_to_anchor=(0.0, 0.16))
    minor(b); letters(fig, (b, 'b'), (c, 'c')); fig.text(0.004, 0.965, r'\textbf{(a)}', ha='left', va='bottom', fontsize=10)
    save(fig, 'gradients')
    return {'n': list(ns), 'chain': [float(x) for x in chain], 'potential': [float(x) for x in pot]}


# ---------------------------------------------------------------- 7. one cycle of the calculation (scheme)
def scf_scheme():
    W, H = COL1, 4.2
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_xlim(0, W); ax.set_ylim(0, H)
    xc, w, h = 1.2, 1.7, 0.36
    rows = [(3.9, r'density matrix $\mathbf{P}$', False), (3.15, r'$\rho_g$ and $\sigma_g$ at the points', True),
            (2.4, r'$e_g$, $(\partial e/\partial\rho)_g$, $(\partial e/\partial\sigma)_g$', True),
            (1.65, r'$E_\xc$ and $\partial E_\xc/\partial\mathbf{P}$', True), (0.9, r'$E$ and $\mathbf{F}=\partial E/\partial\mathbf{P}$', False)]
    steps = ['basis functions\non the grid', 'functional', 'weighted sum,\nchain rule', r'add $\mathbf{h}$, $\mathbf{J}$,' + '\nexact exchange']
    for y, lab, sh in rows: box(ax, xc, y, lab, w, h, shade=sh)
    for (ya, _, _), (yb, _, _), lab in zip(rows[:-1], rows[1:], steps):
        ax.annotate('', (xc, yb + h/2), (xc, ya - h/2), arrowprops=ARROW)
        ax.text(xc + w/2 + 0.1, (ya + yb)/2, lab, ha='left', va='center', linespacing=1.1)
    ya, yb, xl, yl = rows[-1][0], rows[0][0], 0.17, 0.5            # the feedback loop runs below the last box and up on the left
    ax.plot([xc, xc, xl, xl], [ya - h/2, yl, yl, yb], color=INK, lw=0.8, solid_capstyle='butt', solid_joinstyle='miter')
    ax.annotate('', (xc - w/2, yb), (xl - 0.004, yb), arrowprops=ARROW)
    ax.text(xc + 0.3, yl - 0.08, r'solve $\mathbf{FC}=\mathbf{SC}\bm{\varepsilon}$, occupy the lowest orbitals,' + '\n' + r'repeat until $\mathbf{P}$ no longer changes',
            ha='center', va='top', multialignment='center', linespacing=1.15)
    save(fig, 'scf_scheme')


# ---------------------------------------------------------------- 8. forces: the orbitals need not be differentiated
def orbital_relaxation():
    def h2(R):
        calc = ks.setup(ks.molecule(['H', 'H'], [-R/2, R/2], '6-31G'), 'PBE', 50, 24); return calc, ks.scf(calc)

    def E_share(calc, t):                                         # orbital with the share t of the wide functions, normalized
        v = np.array([1 - t, t, 1 - t, t]); return ks.energy(calc, 2*np.outer(v, v)/(v @ calc.ints.S @ v)).E
    share = lambda r: r.C[1, 0]/(r.C[0, 0] + r.C[1, 0])
    R, d0 = 2.0, 0.2; c1, r1 = h2(R); c2, r2 = h2(R + d0); t1, t2 = share(r1), share(r2); ts = np.linspace(0.3, 0.75, 46)
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.85), gridspec_kw={'wspace': 0.3, 'left': 0.095, 'right': 0.985, 'bottom': 0.16, 'top': 0.9})
    a.plot([t1, t1], [-1.2, -1.06], color=GREY, lw=0.6, ls=(0, (3, 2)))
    a.plot(ts, [E_share(c1, t) for t in ts], color=BLUE, lw=1.3, label=rf'$R = {R:.1f}$ bohr')
    a.plot(ts, [E_share(c2, t) for t in ts], color=OCHRE, lw=1.3, label=rf'$R+\delta = {R + d0:.1f}$ bohr')
    a.plot([t1, t2], [r1.E, r2.E], ls='none', marker='o', color=INK, label='minima')
    a.plot(t1, E_share(c2, t1), ls='none', marker='o', ms=5.2, color=INK, zorder=4, label=r'$t$ of $R$ kept', **OPEN)
    a.set_xlim(0.3, 0.75); a.set_xlabel('mixing parameter $t$ of the wide basis functions'); a.set_ylabel(r'energy $E$ ($\Eh$)')
    a.set_ylim(-1.135, -0.972); a.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.04)); a.legend(loc='upper center', ncol=2, columnspacing=1.2, handlelength=2.0)
    ds = np.array([0.4, 0.2, 0.1, 0.05, 0.025, 0.0125]); change, cost = [], []
    c0 = r1.C[:, 0]
    for d in ds:
        cd, rd = h2(R + d); keep = ks.energy(cd, 2*np.outer(c0, c0)/(c0 @ cd.ints.S @ c0)).E
        change.append(abs(rd.E - r1.E)); cost.append(keep - rd.E)
    b.plot(ds, change[-1]*(ds/ds[-1]), color=GREY, lw=0.6, zorder=1); b.plot(ds, cost[-1]*(ds/ds[-1])**2, color=GREY, lw=0.6, zorder=1)
    b.plot(ds, change, ls='none', color=INK, marker='o', label='change of the energy')
    b.plot(ds, cost, ls='none', color=RED, marker='s', ms=4.2, label='cost of keeping the orbital')
    b.set_xscale('log'); b.set_yscale('log'); b.set_xlabel(r'step $\delta$ (bohr)'); b.set_ylabel(r'energy ($\Eh$)'); b.set_xlim(0.009, 0.55)
    b.legend(loc='lower right', handlelength=1.0)
    b.text(ds[1]*1.15, change[1]*0.62, r'$\propto\delta$', ha='left', va='top'); b.text(ds[1]*1.15, cost[1]*0.5, r'$\propto\delta^2$', ha='left', va='top')
    minor(a); letters(fig, (a, 'a'), (b, 'b')); save(fig, 'orbital_relaxation')
    return {'delta': ds.tolist(), 'change': [float(x) for x in change], 'cost': [float(x) for x in cost], 'share': [float(t1), float(t2)]}


# ---------------------------------------------------------------- 9. forces: error against the number of grid points
def force_errors_h2():
    cache = os.path.join(OUT, 'force_errors_h2.json')
    if os.path.exists(cache): return json.load(open(cache))
    sym, z, rows = ['H', 'H'], [-1.0, 1.0], []
    for nr, na in ((10, 4), (14, 6), (20, 8), (28, 12), (40, 16), (56, 24), (80, 32), (110, 44), (150, 60)):
        calc = ks.setup(ks.molecule(sym, z, '6-31G'), 'PBE', nr, na); r = ks.scf(calc); g = ks.gradient(calc, r)
        fd = ex.force_from_energies(sym, z, 'PBE', '6-31G', nr, na)[1]
        rows.append({'nr': nr, 'na': na, 'points': len(calc.grid.w), 'complete': float(abs(g['total'][1] - fd)),
                     'without': float(abs(g['total'][1] - g['xc_points'][1] - g['xc_weights'][1] - fd)),
                     'points_part': float(g['xc_points'][1]), 'weights_part': float(g['xc_weights'][1])})
    json.dump(rows, open(cache, 'w'), indent=1); return rows


def force_errors_water():
    """from the log of ref_pyscf.py (part D)"""
    rows, on = [], False
    for line in open(os.path.join(HERE, 'reference', 'ref_1037135.log')):
        if line.startswith('D. water'): on = True
        m = re.match(r'\s*(\d+)\s+(\d+)\s+(-\d+\.\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$', line)
        if on and m: rows.append({'level': int(m[1]), 'points': int(m[2]), 'E': float(m[3]), 'without': float(m[4]), 'complete': float(m[5]), 'sum_without': float(m[6]), 'sum_complete': float(m[7])})
    return rows


def forces():
    fig = plt.figure(figsize=(COL2, 3.2))
    # (a) all parts of dE/dz for one nucleus of H2
    a = fig.add_axes([0.235, 0.145, 0.25, 0.775]); calc = ks.setup(ks.molecule(['H', 'H'], [-1.0, 1.0], '6-31G'), 'PBE', 50, 24); g = ks.gradient(calc, ks.scf(calc))
    rows = [('repulsion of the nuclei', 'nn', GREY), ('Hellmann--Feynman', 'hf', GREY), (r'basis functions in $\mathbf{h}$', 'h', GREY),
            (r'basis functions in $\mathbf{J}$', 'J', GREY), ('orthonormality', 'S', GREY),
            (r'$E_\xc$ (i): basis functions', 'xc_basis', BLUE), (r'$E_\xc$ (ii): grid points', 'xc_points', OCHRE), (r'$E_\xc$ (iii): weights', 'xc_weights', OCHRE),
            ('sum', 'total', INK)]
    y = [8.6, 7.6, 6.6, 5.6, 4.6, 3.4, 2.4, 1.4, 0.0]; val = [float(g[k][1]) for _, k, _ in rows]
    a.barh(y, val, height=0.6, color=[c for _, _, c in rows], zorder=2); a.axvline(0, color=INK, lw=0.6, zorder=3)
    a.axhline(0.7, color=INK, lw=0.4, ls=(0, (2, 2)))
    for yy, v in zip(y, val): a.text(v + (0.03 if v > 0 else -0.03), yy, rf'${v:+.3f}$', ha='left' if v > 0 else 'right', va='center')
    a.set_yticks(y); a.set_yticklabels([lab for lab, _, _ in rows]); a.tick_params(axis='y', which='both', left=False, right=False)
    a.set_xlim(-1.15, 1.08); a.set_ylim(-0.7, 9.3); a.set_xticks([-1, -0.5, 0, 0.5, 1]); a.set_xticklabels(['$-1$', '$-0.5$', '0', '0.5', '1'])
    a.set_xlabel(r'contribution to $\mathrm{d}E/\mathrm{d}z$ ($\Eh$/bohr)'); minor(a); a.yaxis.set_minor_locator(NullLocator())
    s = g['xc_points'][1] + g['xc_weights'][1]; m, e = f'{s:.1e}'.split('e')
    a.plot([1.12, 1.16, 1.16, 1.12], [2.6, 2.6, 1.2, 1.2], color=INK, lw=0.6, clip_on=False)
    a.text(1.21, 1.9, r'(ii) + (iii)' + '\n' + rf'$= {m}\times10^{{{int(e)}}}$', ha='left', va='center', clip_on=False)
    # (b) deviation of the gradient against the size of the grid
    b = fig.add_axes([0.695, 0.145, 0.29, 0.775]); h2, w = force_errors_h2(), force_errors_water()
    for rws, mk, ms, per in ((h2, 'o', 4.5, 2), (w, 's', 4.2, 3)):
        n = np.array([q['points'] for q in rws])/per
        b.plot(n, [q['without'] for q in rws], color=RED, marker=mk, ms=ms, lw=1.0, ls=(0, (4, 2)), **OPEN)
        b.plot(n, [q['complete'] for q in rws], color=BLUE, marker=mk, ms=ms, lw=1.0)
    b.set_xscale('log'); b.set_yscale('log'); b.set_ylim(3e-13, 10); b.set_xlim(25, 3e5)
    b.set_xlabel('grid points per atom'); b.set_ylabel(r'deviation ($\Eh$/bohr)'); b.set_yticks([1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1])
    b.plot([], [], color=RED, lw=1.0, ls=(0, (4, 2)), label='without grid response'); b.plot([], [], color=BLUE, lw=1.0, label='complete gradient')
    b.legend(loc='upper right', handlelength=2.2)
    b.annotate(r'H$_2$', (h2[0]['points']/2, h2[0]['without']), xytext=(3, 5), textcoords='offset points', ha='left', va='bottom')
    b.annotate(r'H$_2$O', (w[0]['points']/3, w[0]['without']), xytext=(-3, 5), textcoords='offset points', ha='right', va='bottom')
    letters(fig, (a, 'a'), (b, 'b')); save(fig, 'forces')
    return {k: float(g[k][1]) for _, k, _ in rows}


# ---------------------------------------------------------------- 9b. where the two contributions of the grid arise
def h2_fields(calc, P, x, z, A=1):
    """e, de/dz (point moved, basis functions fixed), the cell function W_A and dW_A/dz (point moved) at points (x, z)"""
    f, fx, fz, fxz, fzz = ks.basis_on_grid(calc.mol, np.abs(x), z); t, tz = P @ f, P @ fz
    rho, gx, gz = np.sum(f*t, 0), 2*np.sum(fx*t, 0), 2*np.sum(fz*t, 0)
    gxz, gzz = 2*np.sum(fxz*t + fx*tz, 0), 2*np.sum(fzz*t + fz*tz, 0)
    e, vr, vs = ks.evaluate(calc.parts, rho, gx*gx + gz*gz)
    W, dW = ks.becke(calc.mol.z, np.abs(x), z, calc.grid.k)
    return e, vr*gz + 2*vs*(gx*gxz + gz*gzz), W[A], -dW[A].sum(0)


def h2_gga_terms(calc, P, x, z, h=1e-4):
    """the gradient part of sum_{mu nu} P_{mu nu} V_{mu nu} as two integrands at the points (x, z):
    a = 2 e_sigma |grad rho|^2 (derivative of the sum), b = -rho div(2 e_sigma grad rho) (potential, divergence by differences);
    also the second term of the potential, -div(2 e_sigma grad rho), itself"""
    def q(xx, zz):
        f, fx, fz = ks.basis_on_grid(calc.mol, np.abs(xx), zz)[:3]; t = P @ f
        rho, gx, gz = np.sum(f*t, 0), 2*np.sum(fx*t, 0), 2*np.sum(fz*t, 0); vs = ks.evaluate(calc.parts, rho, gx*gx + gz*gz)[2]
        return rho, gx, gz, vs
    x = np.abs(x); rho, gx, gz, vs = q(x, z)
    div = ((x + h)*2*np.prod(q(x + h, z)[1::2], 0) - (x - h)*2*np.prod(q(x - h, z)[1::2], 0))/(2*h*x) \
        + (2*np.prod(q(x, z + h)[2:], 0) - 2*np.prod(q(x, z - h)[2:], 0))/(2*h)
    return 2*vs*(gx*gx + gz*gz), -rho*div, -div


def twoforms():
    calc = ks.setup(ks.molecule(['H', 'H'], [-1.0, 1.0], '6-31G'), 'PBE', 50, 24); r = ks.scf(calc)
    zs = np.linspace(-3.5, 3.5, 700); xs = np.linspace(-2.4, 2.4, 480); Z, X = np.meshgrid(zs, xs)
    a, b = [PI*np.abs(X)*q.reshape(Z.shape) for q in h2_gga_terms(calc, r.P, X.ravel(), Z.ravel())[:2]]
    sums = {}
    for nr, na in ((50, 24), (20, 8)):
        gr = ks.make_grid(calc.mol, nr, na); qa, qb, _ = h2_gga_terms(calc, r.P, gr.x, gr.z); sums[f'{nr}x{na}'] = (float(gr.w @ qa), float(gr.w @ qb))
    h2_maps([r'$2\,e_\sigma\,|\nabla\rho|^2$', r'$-\rho\,\nabla\cdot(2\,e_\sigma\nabla\rho)$', r'(b) $-$ (a)'], [a, b, b - a],
            [r'$\int = -0.0588$', r'$\int = -0.0588$', r'$\int = 0$'], r'$\Eh$/bohr$^2$', [-0.02, -0.005, 0, 0.005, 0.02], 'twoforms', 0.024)
    return sums


def gridmap():
    calc = ks.setup(ks.molecule(['H', 'H'], [-1.0, 1.0], '6-31G'), 'PBE', 50, 24); r = ks.scf(calc); g = ks.gradient(calc, r)
    zs = np.linspace(-3.5, 3.5, 700); xs = np.linspace(-2.4, 2.4, 480); Z, X = np.meshgrid(zs, xs)
    e, dez, WA, dWz = [q.reshape(Z.shape) for q in h2_fields(calc, r.P, X.ravel(), Z.ravel())]
    ring = PI*np.abs(X)                     # each half of the plane carries half of the ring about the axis

    def grid(axs):
        gr = calc.grid; area = gr.w/(2*PI*gr.x)
        for o, c in ((0, '#3a3a3a'), (1, OCHRE)):
            k = (gr.atom == o) & (np.abs(gr.z) < 3.8) & (gr.x < 2.7)
            for sg in (1, -1): axs[0].scatter(gr.z[k], sg*gr.x[k], s=np.minimum(22*area[k], 7), c=c, lw=0, zorder=2)
        for t, z in (('$B$', -1), ('$A$', 1)): axs[0].text(z, 1.55, t, ha='center', va='center', bbox=dict(fc='white', ec='none', pad=1.2), zorder=5)
        for ax in axs: ax.axvline(0, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=3)
    h2_maps(['grid points', r'(ii)\enspace$W_A\,\partial e/\partial z$', r'(iii)\enspace$e\,\partial W_A/\partial z$'],
            [None, ring*WA*dez, ring*e*dWz], [None] + [rf'$\int = {g[k][1]:+.3f}$' for k in ('xc_points', 'xc_weights')],
            r'$\Eh$/bohr$^3$', [-0.1, -0.02, 0, 0.02, 0.1], 'gridmap', 0.14, grid)
    return {k: float(g[k][1]) for k in ('xc_points', 'xc_weights')}


# ---------------------------------------------------------------- 9c. water: the forces that the default gradient leaves out
def water_missing(level='0'):
    """from the results of ref_pyscf.py (part D): the nuclei X (bohr), the part of the force on each nucleus that the default
    gradient of PySCF leaves out, and the complete force; x from H to H, y away from the hydrogens, z normal to their plane"""
    d = json.load(open(os.path.join(HERE, 'reference', 'ref_pyscf.json')))['D'][level]
    g0, g1, fd = (np.array(d[k]) for k in ('g_noresp', 'g_resp', 'g_fd')); assert np.abs(g1 - fd).max() < 2e-10
    R = np.array([(0.0, 0.0, 0.0), (1.81, 0.09, 0.0), (-0.45, 1.76, 0.06)]); u1, u2 = mr.unit(R[1] - R[0]), mr.unit(R[2] - R[0])
    t, up = mr.unit(u2 - u1), -mr.unit(u1 + u2); B = np.stack([t, up, np.cross(t, up)])
    return (R - R[0]) @ B.T, (g0 - g1) @ B.T, -g1 @ B.T


def water_forces(dpi=600):
    """ray-traced (molrender.py, about three minutes); arrows of 230 bohr per Eh/bohr"""
    X, miss, _ = water_missing(); K = 230.0; rad = [0.58, 0.40, 0.40]
    mO, mH, mA, mS = (mr.Material(c, k, n) for c, k, n in (('#cc1f1f', 0.45, 70), ('#f2f2f2', 0.40, 70), ('#d99a00', 0.45, 45), ('#2b2b30', 0.35, 45)))
    prims = [mr.Sphere(X[i], rad[i], m) for i, m in enumerate((mO, mH, mH))]
    for i in (1, 2):
        mid = 0.5*(X[0] + X[i]) + 0.09*mr.unit(X[i] - X[0])               # the colours meet halfway between the two surfaces
        prims += [mr.Cylinder(X[0], mid, 0.15, mO), mr.Cylinder(mid, X[i], 0.15, mH)]
    tails = np.array([x + (r + 0.07)*mr.unit(v) for x, v, r in zip(X, miss, rad)]); tips = tails + K*miss
    for a, b in zip(tails, tips): prims += mr.arrow(a, b, mA)
    x0, x1 = min(X[1, 0] - rad[1], tips[:, 0].min()) - 0.30, max(X[2, 0] + rad[2], tips[:, 0].max()) + 0.42
    y0, y1 = min(X[1:, 1].min() - rad[1], tips[:, 1].min()) - 0.32, max(rad[0], tips[:, 1].max()) + 0.30
    # the same three arrows joined head to tail, in the free corner at the top left; their sum (dark) in front of the corner
    rel = np.cumsum(np.vstack([np.zeros(3), K*miss]), axis=0)
    pts = np.array([x0 + 0.42 - rel[:, 0].min(), y1 - 0.34 - rel[:, 1].max(), 0.0]) + rel
    for a, b in zip(pts[:-1], pts[1:]): prims += mr.arrow(a, b - 0.05*mr.unit(b - a), mA, rs=0.042, rh=0.115, lh=0.30)
    L = np.linalg.norm(pts[-1] - pts[0]); up = np.array([0, 0, 0.12]); prims += mr.arrow(pts[0] + up, pts[-1] + up, mS, rs=0.045, rh=0.13, lh=0.60*L)
    S = COL1/(x1 - x0); img = mr.render(prims, x0, x1, y0, y1, ppb=S*dpi)
    fig = plt.figure(figsize=(COL1, (y1 - y0)*S)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.imshow(img, extent=(x0, x1, y0, y1), interpolation='none'); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    for a, b, v, side in zip(tails, tips, miss, (-1, 1, 1)):              # the numbers beside the shafts
        u = mr.unit(v); q = 0.5*(a + b) + side*0.40*np.array([-u[1], u[0], 0.0])
        ax.text(q[0], q[1], f'{1e3*np.linalg.norm(v):.1f}', ha='center', va='center')
    c = 0.5*(pts[0] + pts[-1]); ax.text(c[0] + 0.10, c[1] - 0.30, f'sum: {1e3*np.linalg.norm(miss.sum(0)):.1f}', ha='center', va='top')
    ax.text(0.5*(X[1, 0] + X[2, 0]), y0 + 0.13, r'in $10^{-3}\,\Eh$/bohr', ha='center', va='bottom'); save(fig, 'water_forces')
    return {'left out per nucleus': np.linalg.norm(miss, axis=1).tolist(), 'sum': float(np.linalg.norm(miss.sum(0)))}


# ---------------------------------------------------------------- 10. a small network in place of the enhancement factor
def network():
    p, kept = ex.train(100000, record=(100,)); s = np.linspace(0, 3, 301); S = np.linspace(0, 5, 501)
    # (a) runs on to s = 5, beyond the data; (b), the deviation on the data, is as wide as the interval 0 <= s <= 3 of (a)
    L, W = 0.19, 0.955 - 0.19
    fig = plt.figure(figsize=(COL1, 4.1)); a = fig.add_axes([L, 0.44, W, 0.50]); b = fig.add_axes([L, 0.105, W*3/5, 0.235])
    a.axvspan(3, 5, color='#efefef', lw=0, zorder=0); a.text(4, 1.715, 'no data', ha='center', va='top', color=GREY)
    a.plot(S, ex.net(kept[0], S)[0], color=GREY, lw=0.9, ls=(0, (3, 2)), label='start')
    a.plot(S, ex.net(kept[100], S)[0], color=GREY, lw=0.9, label='after 100 steps')
    a.plot(S, ex.FX_PBE(S), color=OCHRE, lw=0.9, zorder=2)
    a.plot(S, ex.net(p, S)[0], color=BLUE, lw=1.3, label=r'after $10^5$ steps', zorder=3)
    a.plot(ex.S_REF[::2], ex.FX_PBE(ex.S_REF[::2]), lw=0.9, marker='o', ms=4.2, color=OCHRE, label='PBE', zorder=4)
    a.set_xlim(0, 5); a.set_ylabel('enhancement factor $F_x$'); a.set_ylim(0.95, 1.75); a.legend(loc='upper left', handlelength=2.0)
    b.axhline(0, color=INK, lw=0.5); b.plot(s, 1e3*(ex.net(p, s)[0] - ex.FX_PBE(s)), color=BLUE, lw=1.3)
    b.set_xlim(0, 3); b.set_xlabel('reduced gradient $s$'); b.set_ylabel(r'$10^3\,(F_x^\mathrm{net}-F_x^\mathrm{PBE})$')
    d0 = 1e3*(ex.net(p, np.array(0.0))[0] - 1.0); b.plot(0, d0, 'o', color=BLUE, clip_on=False, zorder=4)
    b.text(0.17, d0, rf'$s=0$: ${d0:.1f}$', ha='left', va='center'); b.set_ylim(d0 - 0.8, None)
    minor(a, b); letters(fig, (a, 'a'), (b, 'b')); save(fig, 'network')
    return p


# ---------------------------------------------------------------- graphic for the table of contents (3.25 in x 1.75 in)
def toc():
    calc = ks.setup(ks.molecule(['H', 'H'], [-1.0, 1.0], '6-31G'), 'PBE', 50, 24); gr = calc.grid; area = gr.w/(2*PI*gr.x)
    fig = plt.figure(figsize=(3.25, 1.75))
    a = fig.add_axes([0.0, 0.0, 0.54, 1.0]); a.set_axis_off(); Z0 = 2.95; X0 = Z0*1.75/(0.54*3.25)
    a.set_xlim(-Z0, Z0); a.set_ylim(-X0, X0)
    for o, c in ((0, '#3a3a3a'), (1, OCHRE)):
        k = (gr.atom == o) & (np.abs(gr.z) < Z0 + 0.3) & (gr.x < X0 + 0.3)           # pgf cannot draw far outside the page
        for sg in (1, -1): a.scatter(gr.z[k], sg*gr.x[k], s=np.minimum(16*area[k], 5), c=c, lw=0, zorder=2)
    a.plot([-1, 1], [0, 0], ls='none', marker='o', ms=3, color=INK, zorder=4)
    a.annotate('', (1.95, 0), (1.0, 0), arrowprops=dict(ARROW, lw=1.1, mutation_scale=9), zorder=5)
    a.text(1.5, 0.22, r'$\mathrm{d}\mathbf{R}_A$', ha='center', va='bottom', fontsize=9, zorder=5,
           bbox=dict(fc='white', ec='none', pad=0.8, alpha=0.9))
    b = fig.add_axes([0.54, 0.0, 0.46, 1.0]); b.set_axis_off(); b.set_xlim(0, 1); b.set_ylim(0, 1)
    b.text(0.5, 0.80, r'$\displaystyle E_\xc = \sum_g w_g\,e(\rho_g,\sigma_g)$', ha='center', va='center', fontsize=10)
    b.text(0.5, 0.50, 'first discretize,\nthen differentiate', ha='center', va='center', fontsize=10, linespacing=1.25)
    b.text(0.5, 0.20, r'$\dfrac{\partial E}{\partial\mathbf{P}}$\quad $\dfrac{\mathrm{d}E}{\mathrm{d}\mathbf{R}}$\quad $\dfrac{\partial E}{\partial p}$',
           ha='center', va='center', fontsize=10, color=BLUE)
    save(fig, 'toc')


ALL = {f.__name__: f for f in (twelve_variables, functional_derivative, stationarity, gradients, twoforms, scf_scheme, orbital_relaxation, forces, gridmap, water_forces, network, toc)}
if __name__ == '__main__':
    for name in (sys.argv[1:] or ALL):
        out = ALL[name]()
        if out is not None: print('  ', out)
