#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=12:00:00
#SBATCH --output=/home/richard.rutmann/logs/soofi_preprocessing/4_merge_chunk_arrays_%j.out
#SBATCH --error=/home/richard.rutmann/logs/soofi_preprocessing/4_merge_chunk_arrays_%j.err
#SBATCH --mem=10G
## Array config: set the upper bound to NUM_CHUNKS-1
#SBATCH --array=0-19
#SBATCH --nodelist=node[01-10].soofi.otc

# Paths (set these to real host locations before submitting):
CHUNK_DIR=/data/preprocessing/preprocessed/full_test_shuffled_chunked
echo "START TIME: $(date)"

FINAL_OUT="/data/preprocessing/preprocessed/full_test_shuffled_chunked_merged"
mkdir -p "$FINAL_OUT"

cat $CHUNK_DIR/task_*"/chunk_${SLURM_ARRAY_TASK_ID}.jsonl" \
    > "$FINAL_OUT/chunk_${SLURM_ARRAY_TASK_ID}.jsonl"

echo "END TIME: $(date)"
echo "=== FINISHED ==="
