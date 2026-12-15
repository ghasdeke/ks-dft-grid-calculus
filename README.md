# Kohn–Sham DFT on a grid — program and scripts of the tutorial

Code accompanying

> S. Ghassemi Tabrizi, *Kohn–Sham Density Functional Theory on a Grid Is Ordinary Calculus: From Quadrature Weights
> to Nuclear Forces* (submitted to The Journal of Physical Chemistry A, 2026).

`ksgrid.py` is a small closed-shell Kohn–Sham and Hartree–Fock program (about 300 lines, NumPy and SciPy) for atoms
and linear molecules with s-type Gaussian basis functions. It is built around one function, the energy for a given
density matrix on a fixed basis and a fixed quadrature grid. The Kohn–Sham matrix, the nuclear gradients (including
the motion of the grid points and the derivatives of their weights) and the derivatives with respect to the
parameters of a functional are ordinary derivatives of this function, and every one of them is tested against
differences of energies. Functionals: LDA (Slater + VWN5), PBE, PBE0, Hartree–Fock, and a seven-parameter neural
network in place of the PBE exchange enhancement factor.

Version 1.0.2 is the version described in the submitted manuscript. Every number in the article and its Supporting
Information is produced by `code/make_numbers.py`, every figure by `code/figures.py`. The program `code/ksgrid.py` and
all numbers are those of version 1.0.0. Version 1.0.1 added the picture of water, Figure 10, with its ray tracer
`code/molrender.py` and the numbers quoted with it. Version 1.0.2 gives `force_from_energies` in `code/extras.py` the
name of what it returns, `gradient_from_energies`, rewords the legend of Figure 7b, and prints the two gradients of
water behind Figure 10.

## Install

```
python -m pip install -r requirements.txt
```

The results were obtained with Python 3.12, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11. `figures.py` sets all text
with LaTeX (Computer Modern), so it needs a TeX installation with `latex`, `dvipng` and `pdflatex`. PySCF and ORCA are
needed only to rerun the reference calculations; their results are included in `code/reference/`.

## Run

From the folder `code`:

```
python -c "import ksgrid as ks; print(ks.run(['He'], [0.0], 'LDA')[1].E)"    # one second: -2.8266977407
python test_ksgrid.py      # every derivative against differences of energies; ends with "all tests passed"
python make_numbers.py     # every number of the article -> ../numbers.txt and ../numbers.json
python figures.py          # all figures -> ../figures/ (PDF and PNG); python figures.py network  draws one
```

Each of the last three takes a few minutes on a laptop (about three of them for the ray-traced picture of water).
`numbers.txt` and `numbers.json` in this repository are the output of `make_numbers.py` for version 1.0.2; after a new
run, `git diff` shows whether anything has changed.

| figure of the article | function in `figures.py` |
|---|---|
| 1 | `twelve_variables` |
| 2 | `functional_derivative` |
| 3 | `stationarity` |
| 4 | `gradients` |
| 5 | `twoforms` |
| 6 | `scf_scheme` |
| 7 | `orbital_relaxation` |
| 8 | `forces` |
| 9 | `gridmap` |
| 10 | `water_forces` |
| 11 | `network` |
| TOC graphic | `toc` |

## Files

| file | content |
|---|---|
| `code/ksgrid.py` | the program: integrals, grid (Becke cells), functionals, energy, SCF, Kohn–Sham matrix, nuclear gradients in nine parts |
| `code/extras.py` | fine radial grid for an atom, the network functional and its training, difference quotients |
| `code/test_ksgrid.py` | tests of every derivative against differences of energies |
| `code/make_numbers.py` | every number quoted in the article and in the Supporting Information, in the order of the text |
| `code/figures.py` | all figures and the TOC graphic |
| `code/molrender.py` | a small ray tracer (spheres, cylinders, cones; NumPy only) for the picture of water in Figure 10 |
| `code/ref_pyscf.py` | comparison with PySCF 2.14: same grid, own grids, functionals against Libxc, water with and without grid response |
| `code/ref_orca.py` | comparison with ORCA 6.1.1 |
| `code/run_ref.slurm`, `code/run_orca.slurm` | the batch scripts used for the two comparisons |
| `code/reference/` | inputs, logs and results of these comparisons (`make_numbers.py` and `figures.py` read them) |

## License

MIT, see `LICENSE`.
