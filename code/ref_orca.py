"""Comparison of ksgrid.py with ORCA (each program with its own grid). Run:  python ref_orca.py /path/to/orca ref_orca.json
The input files are written to the folder orca_inputs and kept there."""
import json, os, subprocess, sys
import numpy as np
import ksgrid as ks

ORCA = os.path.expanduser(sys.argv[1]) if len(sys.argv) > 1 else 'orca'
KEY = {'HF': 'HF', 'LDA': 'LDA', 'PBE': 'PBE', 'PBE0': 'PBE0'}                    # 'LDA' in ORCA: Slater exchange and VWN5
SYSTEMS = [('He', ['He'], [0.0], 0), ('H2_1.4', ['H', 'H'], [-0.7, 0.7], 0), ('H2_2.0', ['H', 'H'], [-1.0, 1.0], 0),
           ('HeH+_1.5', ['He', 'H'], [0.0, 1.5], 1), ('He2_3.0', ['He', 'He'], [-1.5, 1.5], 0)]
os.makedirs('orca_inputs', exist_ok=True); out = {}
print(f'{"system":10s}{"method":6s}{"E (ksgrid)":>16s}{"E (ORCA)":>16s}{"dE":>10s}{"force (ksgrid)":>16s}{"d force":>10s}')
for label, sym, z, charge in SYSTEMS:
    for method in ('HF', 'LDA', 'PBE', 'PBE0'):
        mol = ks.molecule(sym, z, '6-31G', charge); calc = ks.setup(mol, method, 150, 60); r = ks.scf(calc)
        name = f'{label}_{method}'; work = os.path.join('orca_inputs', name); os.makedirs(work, exist_ok=True)
        with open(os.path.join(work, 'job.inp'), 'w') as fh:
            fh.write(f'! {KEY[method]} 6-31G NoRI DefGrid3 VeryTightSCF Bohrs{" EnGrad" if len(sym) > 1 else ""}\n')
            fh.write(f'* xyz {charge} 1\n' + ''.join(f'{el} 0.0 0.0 {zz:.10f}\n' for el, zz in zip(sym, z)) + '*\n')
        with open(os.path.join(work, 'job.out'), 'w') as fh:
            subprocess.run([ORCA, 'job.inp'], cwd=work, stdout=fh, stderr=subprocess.STDOUT)
        text = open(os.path.join(work, 'job.out')).read()
        rec = {'E': float(r.E), 'terminated_normally': 'ORCA TERMINATED NORMALLY' in text}
        e = [l for l in text.splitlines() if 'FINAL SINGLE POINT ENERGY' in l]
        rec['E_orca'] = float(e[-1].split()[-1]) if e else None
        f = df = float('nan')
        if len(sym) > 1:
            g = ks.gradient(calc, r); f = float(g['total'][-1]); rec['force'] = [float(x) for x in g['total']]
            p = os.path.join(work, 'job.engrad')
            if os.path.exists(p):
                lines = [l.strip() for l in open(p) if l.strip() and not l.startswith('#')]
                n = int(lines[0]); rec['E_orca'] = float(lines[1]); go = np.array([float(x) for x in lines[2:2 + 3*n]]).reshape(n, 3)
                rec['force_orca'] = go[:, 2].tolist(); df = float(np.abs(g['total'] - go[:, 2]).max()); rec['dforce'] = df
        if rec['E_orca'] is not None: rec['dE'] = rec['E'] - rec['E_orca']
        out[name] = rec
        print(f'{label:10s}{method:6s}{r.E:16.10f}{rec["E_orca"] or float("nan"):16.10f}{rec.get("dE", float("nan")):10.1e}{f:16.10f}{df:10.1e}', flush=True)
        for junk in os.listdir(work):                                    # keep input, output and gradient only
            if junk not in ('job.inp', 'job.out', 'job.engrad'): os.remove(os.path.join(work, junk))
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], 'w'), indent=1)
ver = [l for l in text.splitlines() if 'Program Version' in l]
print(ver[0].strip() if ver else 'version line not found')
