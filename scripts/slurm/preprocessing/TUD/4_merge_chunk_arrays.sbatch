#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=12:00:00
#SBATCH --output=/home/riru140e/rrutmann/logs/soofi_preprocessing/merge_chunking_parallel_nodes_%j.out
#SBATCH --error=/home/riru140e/rrutmann/logs/soofi_preprocessing/merge_chunking_parallel_nodes_%j.err
#SBATCH --mem=10G
## Array config: set the upper bound to NUM_CHUNKS-1
#SBATCH --array=0-19

# Paths (set these to real host locations before submitting):
SINGULARITY_IMAGE=/home/riru140e/rrutmann/container/nemo_25_09_nccl_2_29_2-1.sif	# Singularity image file.
SOOFI_TRAINING_DIR=/home/riru140e/rrutmann/projects/Modalities/SoofiTraining        	# Host repo path bind-mounted into container.
CHUNK_DIR=/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642/soofi_test_preprocessing/chunked_node_parallel_3/hplt3/ita_Latn/
echo "START TIME: $(date)"

FINAL_OUT="/home/riru140e/rrutmann/data/soofi/test_preprocessing/sample_data_processed/chunked_parallel_merged"
mkdir -p "$FINAL_OUT"

cat $CHUNK_DIR/task_*"/chunk_${SLURM_ARRAY_TASK_ID}.jsonl" \
    > "$FINAL_OUT/chunk_${SLURM_ARRAY_TASK_ID}.jsonl"

echo "END TIME: $(date)"
echo "=== FINISHED ==="
