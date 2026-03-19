#!/bin/bash

sbatch --time=04:00:00 slurm_script_bridge.sh
sbatch --time=04:00:00 slurm_script_old_init.sh
sbatch --time=04:00:00 slurm_script_new_init.sh
sbatch --time=04:00:00 slurm_script_doc_masking.sh
