#!/usr/bin/env bash
set -euo pipefail

# Pipeline submitter for the OTC preprocessing workflow.
#
# Usage:
#   bash 0_submit_pipeline.sh
#
# This script submits a dependency chain of Slurm jobs for:
#   1) file list creation
#   2) per-file shuffling submission + wait
#   3) chunking (array)
#   4) merging chunk arrays (array)
#   5) chunk file list creation
#   6) chunk shuffling (array)
#   7) sanitization (array)
#   8) tokenization (array)
#
# =========================
# User-configurable variables
# =========================
# PIPELINE_INPUT_DIR
#   Absolute path containing input *.jsonl files.
#
# PIPELINE_OUTPUT_DIR
#   Absolute path where all preprocessing artifacts are written.
#
# PIPELINE_LOG_DIR
#   Absolute path for Slurm stdout/stderr logs from all submitted jobs.
#
# PIPELINE_NODELIST
#   Optional Slurm nodelist constraint. Leave empty ("") to let Slurm decide.
#   Example: "nodeA,nodeB" or "gpu-[01-04]" depending on cluster config.
#
# PIPELINE_CONTAINER_RUNTIME
#   Container launcher to use inside downstream sbatch scripts.
#   Allowed values: "apptainer" or "singularity".
#
# CONTAINER_IMAGE
#   Absolute path to the container image (.sif) used by preprocessing jobs.
#
# SOOFI_TRAINING_DIR
#   Absolute path to the SoofiTraining repository/project root on cluster nodes.
#
# CHUNKING_FILES_PER_TASK
#   Number of shuffled input files processed by each array task in step 3 (chunking).
#   Must be a positive integer.
#
# SHUFFLING_FILES_PER_TASK
#   Number of source files grouped into each shuffling task in step 2.
#   Must be a positive integer.
#
# NUM_CHUNKS
#   Number of output chunk groups used by merge/shuffle/tokenize steps.
#   Must be a positive integer.
#
# CLEAN_INTERMEDIATE
#   Controls intermediate artifact cleanup after successful dependent steps:
#     1 = enable cleanup jobs
#     0 = keep intermediates (recommended for debugging)
#
SCRIPT_FROM_SOURCE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/1_filelist_soofi.sbatch" ]]; then
  SCRIPTS_DIR="${SLURM_SUBMIT_DIR}"
else
  SCRIPTS_DIR="${SCRIPT_FROM_SOURCE}"
fi

# Define pipeline base directories once and pass them to all jobs.
# OTC specific
PIPELINE_INPUT_DIR="/data/preprocessing/test/raw_data"
PIPELINE_OUTPUT_DIR="/data/preprocessing/test/preprocessed"
PIPELINE_LOG_DIR="/data/preprocessing/test/preprocessed/logs"
CONTAINER_IMAGE="/data/container/nemo_25_11.sif"
SOOFI_TRAINING_DIR="/data/user/richard.rutmann/repos/SoofiTraining"

# # TUD specific
# PIPELINE_INPUT_DIR="/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642/soofi/raw_data"
# PIPELINE_OUTPUT_DIR="/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642/soofi/preprocessed"
# PIPELINE_LOG_DIR="/data/horse/ws/s6690609-gptx_traindata/s6690609-gptx_traindata-1744239642/soofi/preprocessed/logs"
# CONTAINER_IMAGE="/data/octopus/p_gptx/rrutmann/container/nemo_25_09_nccl_2_29_2-1.sif"
# SOOFI_TRAINING_DIR="/data/octopus/p_gptx/rrutmann/projects/Modalities/SoofiTraining"

# common parameters
PIPELINE_NODELIST=""
PIPELINE_CONTAINER_RUNTIME="singularity"  # allowed: apptainer | singularity
CHUNKING_FILES_PER_TASK=100
SHUFFLING_FILES_PER_TASK=100
NUM_CHUNKS=600
CLEAN_INTERMEDIATE=0  # 1 => remove intermediates when safe, 0 => keep intermediates for debugging
mkdir -p "$PIPELINE_LOG_DIR"

if ! [[ "$CHUNKING_FILES_PER_TASK" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: CHUNKING_FILES_PER_TASK must be a positive integer (got: $CHUNKING_FILES_PER_TASK)" >&2
  exit 1
fi

if [[ ! -f "$CONTAINER_IMAGE" ]]; then
  echo "ERROR: Container image not found at $CONTAINER_IMAGE" >&2
  exit 1
fi

if ! [[ "$SHUFFLING_FILES_PER_TASK" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: SHUFFLING_FILES_PER_TASK must be a positive integer (got: $SHUFFLING_FILES_PER_TASK)" >&2
  exit 1
fi

if ! [[ "$NUM_CHUNKS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: NUM_CHUNKS must be a positive integer (got: $NUM_CHUNKS)" >&2
  exit 1
fi

if [[ "$PIPELINE_CONTAINER_RUNTIME" != "apptainer" && "$PIPELINE_CONTAINER_RUNTIME" != "singularity" ]]; then
  echo "ERROR: PIPELINE_CONTAINER_RUNTIME must be 'apptainer' or 'singularity' (got: $PIPELINE_CONTAINER_RUNTIME)" >&2
  exit 1
fi

TOTAL_FILES="$(find "$PIPELINE_INPUT_DIR" -type f -name '*.jsonl' | wc -l | tr -d '[:space:]')"
if ! [[ "$TOTAL_FILES" =~ ^[0-9]+$ ]]; then
  echo "ERROR: failed to determine total file count from $PIPELINE_INPUT_DIR" >&2
  exit 1
fi

if [[ "$TOTAL_FILES" -eq 0 ]]; then
  echo "ERROR: no .jsonl files found under $PIPELINE_INPUT_DIR" >&2
  exit 1
fi

CHUNK_ARRAY_TASKS=$(( (TOTAL_FILES + CHUNKING_FILES_PER_TASK - 1) / CHUNKING_FILES_PER_TASK ))
CHUNK_ARRAY_MAX=$(( CHUNK_ARRAY_TASKS - 1 ))
CHUNK_ARRAY_SPEC="0-${CHUNK_ARRAY_MAX}"
NUM_CHUNKS_ARRAY_SPEC="0-$((NUM_CHUNKS - 1))"
NUM_CHUNKS_ARRAY_SPEC_ONE_BASED="1-${NUM_CHUNKS}"

COMMON_EXPORTS="ALL,PIPELINE_INPUT_DIR=${PIPELINE_INPUT_DIR},PIPELINE_OUTPUT_DIR=${PIPELINE_OUTPUT_DIR},PIPELINE_LOG_DIR=${PIPELINE_LOG_DIR},PIPELINE_SCRIPTS_DIR=${SCRIPTS_DIR},PIPELINE_NODELIST=${PIPELINE_NODELIST},PIPELINE_CONTAINER_RUNTIME=${PIPELINE_CONTAINER_RUNTIME},CONTAINER_IMAGE=${CONTAINER_IMAGE},SOOFI_TRAINING_DIR=${SOOFI_TRAINING_DIR},CLEAN_INTERMEDIATE=${CLEAN_INTERMEDIATE},CHUNKING_FILES_PER_TASK=${CHUNKING_FILES_PER_TASK},SHUFFLING_FILES_PER_TASK=${SHUFFLING_FILES_PER_TASK},NUM_CHUNKS=${NUM_CHUNKS},TOTAL_FILES=${TOTAL_FILES},FILES_PER_JOB=${CHUNKING_FILES_PER_TASK},SHUFFLE_SOURCE_FILES_PER_JOB=${SHUFFLING_FILES_PER_TASK},SHUFFLE_FILES_PER_JOB=${SHUFFLING_FILES_PER_TASK}"

submit() {
  local dep="${1:-}"
  local script="${2:?script required}"
  local array_spec="${3:-}"
  local step_name
  step_name="$(basename "$script")"
  step_name="${step_name%.sbatch}"
  local nodelist_args=()
  local array_args=()
  if [[ -n "${PIPELINE_NODELIST:-}" ]]; then
    nodelist_args+=(--nodelist="${PIPELINE_NODELIST}")
  fi
  if [[ -n "$array_spec" ]]; then
    array_args+=(--array="$array_spec")
  fi
  local jid
  if [[ -n "$dep" ]]; then
    jid="$(sbatch --parsable \
      --dependency="afterok:${dep}" \
      --output="${PIPELINE_LOG_DIR}/${step_name}_%j.out" \
      --error="${PIPELINE_LOG_DIR}/${step_name}_%j.err" \
      "${nodelist_args[@]}" \
      "${array_args[@]}" \
      --export="$COMMON_EXPORTS" \
      "$script")"
  else
    jid="$(sbatch --parsable \
      --output="${PIPELINE_LOG_DIR}/${step_name}_%j.out" \
      --error="${PIPELINE_LOG_DIR}/${step_name}_%j.err" \
      "${nodelist_args[@]}" \
      "${array_args[@]}" \
      --export="$COMMON_EXPORTS" \
      "$script")"
  fi
  echo "$jid"
}

submit_cleanup() {
  if [[ "$CLEAN_INTERMEDIATE" != "1" ]]; then
    return 0
  fi

  local dep="${1:?dependency job id required}"
  local name="${2:?cleanup name required}"
  local target="${3:?cleanup target path required}"

  local nodelist_args=()
  if [[ -n "${PIPELINE_NODELIST:-}" ]]; then
    nodelist_args+=(--nodelist="${PIPELINE_NODELIST}")
  fi

  local jid
  jid="$(sbatch --parsable \
    --nodes=1 \
    --dependency="afterok:${dep}" \
    --output="${PIPELINE_LOG_DIR}/cleanup_${name}_%j.out" \
    --error="${PIPELINE_LOG_DIR}/cleanup_${name}_%j.err" \
    "${nodelist_args[@]}" \
    --export="${COMMON_EXPORTS},CLEAN_TARGET=${target}" \
    --wrap='set -eu; if [ -e "$CLEAN_TARGET" ]; then rm -rf -- "$CLEAN_TARGET"; echo "Removed: $CLEAN_TARGET"; else echo "Skip (not found): $CLEAN_TARGET"; fi' )"
  echo "cleanup_${name}: $jid (afterok:${dep})"
}

require_jid() {
  local jid="${1:-}"
  local step="${2:-unknown_step}"
  if [[ -z "$jid" ]]; then
    echo "ERROR: failed to submit ${step} (empty job id). Check Slurm errors above." >&2
    exit 1
  fi
}

echo "PIPELINE_INPUT_DIR:  $PIPELINE_INPUT_DIR"
echo "PIPELINE_OUTPUT_DIR: $PIPELINE_OUTPUT_DIR"
echo "PIPELINE_LOG_DIR:    $PIPELINE_LOG_DIR"
echo "PIPELINE_NODELIST:   $PIPELINE_NODELIST"
echo "CONTAINER_RUNTIME:   $PIPELINE_CONTAINER_RUNTIME"
echo "CONTAINER_IMAGE:     $CONTAINER_IMAGE"
echo "SOOFI_TRAINING_DIR:  $SOOFI_TRAINING_DIR"
echo "CHUNKING_FILES_PER_TASK:   $CHUNKING_FILES_PER_TASK"
echo "SHUFFLING_FILES_PER_TASK: $SHUFFLING_FILES_PER_TASK"
echo "NUM_CHUNKS:          $NUM_CHUNKS"
echo "TOTAL_FILES:         $TOTAL_FILES"
echo "STEP3_ARRAY:         $CHUNK_ARRAY_SPEC"
echo "STEP4_ARRAY:         $NUM_CHUNKS_ARRAY_SPEC"
echo "STEP6_ARRAY:         $NUM_CHUNKS_ARRAY_SPEC_ONE_BASED"
echo "STEP7_ARRAY:         $NUM_CHUNKS_ARRAY_SPEC"
echo "STEP8_ARRAY:         $NUM_CHUNKS_ARRAY_SPEC"
echo "CLEAN_INTERMEDIATE:  $CLEAN_INTERMEDIATE"

j1="$(submit ""    "${SCRIPTS_DIR}/1_filelist_soofi.sbatch")"
echo "1_filelist: $j1"
require_jid "$j1" "1_filelist"

# 2a is a plain shell script; run it as a Slurm job so downstream can depend on it.
# It will only finish after all per-file shuffling jobs are finished (see modification above).
nodelist_args=()
if [[ -n "${PIPELINE_NODELIST:-}" ]]; then
  nodelist_args+=(--nodelist="${PIPELINE_NODELIST}")
fi

j2="$(sbatch --parsable \
  --dependency="afterok:${j1}" \
  --output="${PIPELINE_LOG_DIR}/2_submit_jobs_%j.out" \
  --error="${PIPELINE_LOG_DIR}/2_submit_jobs_%j.err" \
  "${nodelist_args[@]}" \
  --export="${COMMON_EXPORTS},WAIT_FOR_CHILDREN=1" \
  "${SCRIPTS_DIR}/2_submit_jobs.sh")"
echo "2_shuffling (submit+wait): $j2"
require_jid "$j2" "2_shuffling"

j3="$(submit "$j2" "${SCRIPTS_DIR}/3_chunking_soofi.sbatch" "$CHUNK_ARRAY_SPEC")"
echo "3_chunking: $j3"
require_jid "$j3" "3_chunking"
submit_cleanup "$j3" "file_list" "${PIPELINE_OUTPUT_DIR}/file_list.txt"
submit_cleanup "$j3" "shuffled" "${PIPELINE_OUTPUT_DIR}/shuffled"

j4="$(submit "$j3" "${SCRIPTS_DIR}/4_merge_chunk_arrays_soofi.sbatch" "$NUM_CHUNKS_ARRAY_SPEC")"
echo "4_merge: $j4"
require_jid "$j4" "4_merge"
submit_cleanup "$j4" "chunked" "${PIPELINE_OUTPUT_DIR}/chunked"

j5="$(submit "$j4" "${SCRIPTS_DIR}/5_filelist_chunks_soofi.sbatch")"
echo "5_chunk_filelist: $j5"
require_jid "$j5" "5_chunk_filelist"

j6="$(submit "$j5" "${SCRIPTS_DIR}/6_shuffling_chunks_soofi.sbatch" "$NUM_CHUNKS_ARRAY_SPEC_ONE_BASED")"
echo "6_shuffle_chunks: $j6"
require_jid "$j6" "6_shuffle_chunks"
submit_cleanup "$j6" "chunked_merged" "${PIPELINE_OUTPUT_DIR}/chunked_merged"

j7="$(submit "$j6" "${SCRIPTS_DIR}/7_sanitize_chunks_soofi.sbatch" "$NUM_CHUNKS_ARRAY_SPEC")"
echo "7_sanitize: $j7"
require_jid "$j7" "7_sanitize"
submit_cleanup "$j7" "chunked_shuffled" "${PIPELINE_OUTPUT_DIR}/chunked_shuffled"

j8="$(submit "$j7" "${SCRIPTS_DIR}/8_tokenize_chunks_soofi.sbatch" "$NUM_CHUNKS_ARRAY_SPEC")"
echo "8_tokenize: $j8"
require_jid "$j8" "8_tokenize"
submit_cleanup "$j8" "chunked_sanitized" "${PIPELINE_OUTPUT_DIR}/chunked_sanitized"

echo "Pipeline submitted. Final job id: $j8"
