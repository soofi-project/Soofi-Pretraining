#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="/home/richard.rutmann/scripts/preprocessing"

submit() {
  local dep="${1:-}"
  local script="${2:?script required}"
  local jid
  if [[ -n "$dep" ]]; then
    jid="$(sbatch --parsable --dependency="afterany:${dep}" "$script")"
  else
    jid="$(sbatch --parsable "$script")"
  fi
  echo "$jid"
}

j1="$(submit ""    "${SCRIPTS_DIR}/1_filelist_soofi.sbatch")"
echo "1_filelist: $j1"

# 2a is a plain shell script; run it as a Slurm job so downstream can depend on it.
# It will only finish after all per-file shuffling jobs are finished (see modification above).
j2="$(sbatch --parsable --dependency="afterany:${j1}" --export=ALL,WAIT_FOR_CHILDREN=1 "${SCRIPTS_DIR}/2a_submit_jobs.sh")"
echo "2a_shuffling (submit+wait): $j2"

j3="$(submit "$j2" "${SCRIPTS_DIR}/3a_chunking_soofi_round_robin.sbatch")"
echo "3a_chunking: $j3"

j4="$(submit "$j3" "${SCRIPTS_DIR}/4_merge_chunk_arrays_soofi.sbatch")"
echo "4_merge: $j4"

j5="$(submit "$j4" "${SCRIPTS_DIR}/5_filelist_chunks_soofi.sbatch")"
echo "5_chunk_filelist: $j5"

j6="$(submit "$j5" "${SCRIPTS_DIR}/6_shuffling_chunks_soofi.sbatch")"
echo "6_shuffle_chunks: $j6"

j7="$(submit "$j6" "${SCRIPTS_DIR}/7_tokenize_chunks_soofi.sbatch")"
echo "7_tokenize: $j7"

echo "Pipeline submitted. Final job id: $j7"