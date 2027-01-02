#!/bin/bash
#SBATCH --job-name=sdfor_o2560
#SBATCH --output=sdfor_o2560_%j.out
#SBATCH --time=00:30:00
#SBATCH --mem=64G
#SBATCH --ntasks=1

module load ecmwf-toolbox/new
module load python3

[[ -f run.py ]] || { echo "Submit this job from the main folder of the repository (the one with run.py)"; exit 2; }
python3 -u diagnostics/climatology/create_sdfor_o2560_masks.py
