#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Define pipeline base directories once and pass them to all jobs.
# INPUT_DIR: folder that contains raw jsonl files.
# OUTPUT_DIR: folder where preprocessing artifacts will be written.
PIPELINE_INPUT_DIR="/data/preprocessing/test/raw_data"
PIPELINE_OUTPUT_DIR="/data/preprocessing/test/preprocessed2"
PIPELINE_LOG_DIR="/data/preprocessing/logs/test"
mkdir -p "$PIPELINE_LOG_DIR"

COMMON_EXPORTS="ALL,PIPELINE_INPUT_DIR=${PIPELINE_INPUT_DIR},PIPELINE_OUTPUT_DIR=${PIPELINE_OUTPUT_DIR},PIPELINE_LOG_DIR=${PIPELINE_LOG_DIR},PIPELINE_SCRIPTS_DIR=${SCRIPTS_DIR}"

submit() {
  local dep="${1:-}"
  local script="${2:?script required}"
  local step_name
  step_name="$(basename "$script")"
  step_name="${step_name%.sbatch}"
  local jid
  if [[ -n "$dep" ]]; then
    jid="$(sbatch --parsable \
      --dependency="afterany:${dep}" \
      --output="${PIPELINE_LOG_DIR}/${step_name}_%j.out" \
      --error="${PIPELINE_LOG_DIR}/${step_name}_%j.err" \
      --export="$COMMON_EXPORTS" \
      "$script")"
  else
    jid="$(sbatch --parsable \
      --output="${PIPELINE_LOG_DIR}/${step_name}_%j.out" \
      --error="${PIPELINE_LOG_DIR}/${step_name}_%j.err" \
      --export="$COMMON_EXPORTS" \
      "$script")"
  fi
  echo "$jid"
}

echo "PIPELINE_INPUT_DIR:  $PIPELINE_INPUT_DIR"
echo "PIPELINE_OUTPUT_DIR: $PIPELINE_OUTPUT_DIR"
echo "PIPELINE_LOG_DIR:    $PIPELINE_LOG_DIR"

j1="$(submit ""    "${SCRIPTS_DIR}/1_filelist_soofi.sbatch")"
echo "1_filelist: $j1"

# 2a is a plain shell script; run it as a Slurm job so downstream can depend on it.
# It will only finish after all per-file shuffling jobs are finished (see modification above).
j2="$(sbatch --parsable \
  --dependency="afterany:${j1}" \
  --output="${PIPELINE_LOG_DIR}/2_submit_jobs_%j.out" \
  --error="${PIPELINE_LOG_DIR}/2_submit_jobs_%j.err" \
  --export="${COMMON_EXPORTS},WAIT_FOR_CHILDREN=1" \
  "${SCRIPTS_DIR}/2_submit_jobs.sh")"
echo "2a_shuffling (submit+wait): $j2"

j3="$(submit "$j2" "${SCRIPTS_DIR}/3_chunking_soofi.sbatch")"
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