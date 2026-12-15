#!/bin/bash
# Comparison with ORCA (code/ref_orca.py). Submit from the folder code:  ORCA=/path/to/orca sbatch run_orca.slurm
#SBATCH --job-name=tut_orca
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=orca_%j.log
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
python ref_orca.py "${ORCA:-orca}" ref_orca.json
