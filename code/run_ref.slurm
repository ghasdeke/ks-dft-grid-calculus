#!/bin/bash
# Comparison with PySCF (code/ref_pyscf.py). Submit from the folder code:  sbatch run_ref.slurm
# Needs a Python environment with PySCF 2.14 (and NumPy, SciPy); adapt the partition and the environment.
#SBATCH --job-name=tut_ref
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=ref_%j.log
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$SLURM_SUBMIT_DIR"
python -c "import pyscf, numpy, scipy; print('pyscf', pyscf.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)"
python test_ksgrid.py | tail -3
python ref_pyscf.py ref_pyscf.json
