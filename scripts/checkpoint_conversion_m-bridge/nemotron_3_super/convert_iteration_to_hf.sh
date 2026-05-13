#!/usr/bin/env bash

#SBATCH --job-name=convert-super-to-hf
#SBATCH --partition=all
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=8
#SBATCH --mem=70G
##SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=/data/results/hf_exports/logs/%x-%j.out.log
##SBATCH --error=/data/results/hf_exports/logs/%x-%j.err.log

set -Eeuxo pipefail

# TODO
# trap 'ITERATION="${ITERATION:-}" bash teams_alert.sh' ERR

set_default_from_existing_file() {
  local variable_name="$1"
  shift
  local candidate_path

  if [[ -n "${!variable_name:-}" ]]; then
    return 0
  fi

  for candidate_path in "$@"; do
    if [[ -f "$candidate_path" ]]; then
      export "$variable_name=$candidate_path"
      return 0
    fi
  done

  return 1
}

set_default_executable() {
  local variable_name="$1"
  shift
  local candidate_path

  if [[ -n "${!variable_name:-}" ]]; then
    return 0
  fi

  for candidate_path in "$@"; do
    if [[ -x "$candidate_path" ]]; then
      export "$variable_name=$candidate_path"
      return 0
    fi
  done

  return 1
}

usage() {
  cat <<'USAGE'
Usage:
  sbatch convert_iteration_to_hf.sh <input_path> <output_path> <iteration> [hf_model_id]

Arguments:
  input_path   Checkpoint root containing iter_<iteration> directories.
  output_path  Output root for Hugging Face exports.
  iteration    Iteration number to convert.
  hf_model_id  Optional. Falls back to HF_MODEL_ID if omitted.

Environment variables:
  NEMO_CONTAINER_IMAGE   Container image used for conversion.
                         Default: /data/enroot/images/nemo-26.04.sqsh
  SRUN_BIN               Path to the `srun` binary.
                         Default: first existing path from common Slurm locations,
                         otherwise `srun`
  HF_HOME_ON_HOST        Host path mounted into the container as /hf_home.
                         Default: /data/cache/hf_home
  HF_MODEL_ID            Default HF model id if not passed as the 4th argument.
  STRICT_EXPORT          Set to true to pass --strict to the converter.
  TORCHRUN_NPROC_PER_NODE Number of local ranks to launch. Default: 8
  TP_SIZE                Runtime tensor parallel override. Default: 2
  PP_SIZE                Runtime pipeline parallel override. Default: 2
  CP_SIZE                Runtime context parallel override. Default: 1
  EP_SIZE                Runtime expert parallel override. Default: 2
  ETP_SIZE               Runtime expert tensor parallel override. Default: 1
  SEQUENCE_PARALLEL      One of: auto, true, false. Default: auto
  MASTER_PORT            Torchrun master port. Default: 29501
USAGE
}

if [[ $# -lt 3 || $# -gt 4 ]]; then
  usage >&2
  exit 1
fi

INPUT_PATH="$1"
OUTPUT_PATH="$2"
ITERATION="$3"
HF_MODEL_ID_ARG="${4:-${HF_MODEL_ID:-}}"

if [[ -z "$HF_MODEL_ID_ARG" ]]; then
  echo "Error: hf_model_id must be provided as argument 4 or via HF_MODEL_ID." >&2
  exit 1
fi

if [[ ! -d "$INPUT_PATH" ]]; then
  echo "Error: input path not found: $INPUT_PATH" >&2
  exit 1
fi

if [[ ! "$ITERATION" =~ ^[0-9]+$ ]]; then
  echo "Error: iteration must be an integer, got: $ITERATION" >&2
  exit 1
fi

if [[ -f "$HOME/.bashrc" ]]; then
  # shellcheck source=/dev/null
  source "$HOME/.bashrc"
fi

set_default_executable \
  SRUN_BIN \
  /cm/local/apps/slurm/current/bin/srun \
  /usr/bin/srun \
  /usr/local/bin/srun || true
SRUN_BIN="${SRUN_BIN:-srun}"

set_default_from_existing_file \
  SLURM_CONF \
  /cm/shared/apps/slurm/etc/slurm/slurm.conf \
  /cm/local/apps/slurm/var/etc/slurm.conf \
  /etc/slurm/slurm.conf \
  /etc/slurm-llnl/slurm.conf || true
set_default_from_existing_file \
  SLURMDBD_CONF \
  /cm/shared/apps/slurm/etc/slurm/slurmdbd.conf \
  /etc/slurm/slurmdbd.conf \
  /etc/slurm-llnl/slurmdbd.conf || true

REPO_ROOT="${SOOFI_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
HOST_SCRIPT_DIR="${REPO_ROOT}/scripts/checkpoint_conversion_m-bridge/nemotron_3_super"
CONTAINER_SCRIPT_DIR="/workspace/checkpoint_conversion_m-bridge"
CONVERTER_SCRIPT="${CONTAINER_SCRIPT_DIR}/convert_iteration_to_hf.py"
NEMO_CONTAINER_IMAGE="${NEMO_CONTAINER_IMAGE:-/data/enroot/images/nemo-26.04.sqsh}"
HF_HOME_ON_HOST="${HF_HOME_ON_HOST:-/data/cache/hf_home}"
USER_HOME_ON_HOST="/data/cache/user_homes_for_containers/$USER/m-bridge_hf_conversion"
STRICT_EXPORT="${STRICT_EXPORT:-false}"
TORCHRUN_NPROC_PER_NODE="${TORCHRUN_NPROC_PER_NODE:-8}"
TP_SIZE="${TP_SIZE:-2}"
PP_SIZE="${PP_SIZE:-2}"
CP_SIZE="${CP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-2}"
ETP_SIZE="${ETP_SIZE:-1}"
SEQUENCE_PARALLEL="${SEQUENCE_PARALLEL:-auto}"
MASTER_PORT="${MASTER_PORT:-29501}"

if [[ ! -f "${HOST_SCRIPT_DIR}/convert_iteration_to_hf.py" ]]; then
  echo "Error: converter script not found: ${HOST_SCRIPT_DIR}/convert_iteration_to_hf.py" >&2
  echo "Set SOOFI_REPO to the repo root or submit from the repo root." >&2
  exit 1
fi

mkdir -p "$OUTPUT_PATH" "$HF_HOME_ON_HOST" "$USER_HOME_ON_HOST"

MOUNTS=(
  "${HOST_SCRIPT_DIR}:${CONTAINER_SCRIPT_DIR}:ro"
  "${INPUT_PATH}:${INPUT_PATH}:ro"
  "${OUTPUT_PATH}:${OUTPUT_PATH}"
  "${HF_HOME_ON_HOST}:/hf_home"
  "${USER_HOME_ON_HOST}:/home/${USER}"
)

CONVERTER_ARGS=(
  "$CONVERTER_SCRIPT"
  "$INPUT_PATH"
  "$OUTPUT_PATH"
  "$ITERATION"
  --hf-model-id
  "$HF_MODEL_ID_ARG"
  --tp
  "$TP_SIZE"
  --pp
  "$PP_SIZE"
  --cp
  "$CP_SIZE"
  --ep
  "$EP_SIZE"
  --etp
  "$ETP_SIZE"
  --sequence-parallel
  "$SEQUENCE_PARALLEL"
)

if [[ "$STRICT_EXPORT" == "true" ]]; then
  CONVERTER_ARGS+=(--strict)
fi

export HF_HOME=/hf_home
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
echo "Submitting distributed AutoBridge conversion for iteration $ITERATION"
echo "Input root:       $INPUT_PATH"
echo "Output root:      $OUTPUT_PATH"
echo "HF model id:      $HF_MODEL_ID_ARG"
echo "Container:        $NEMO_CONTAINER_IMAGE"
echo "srun binary:      $SRUN_BIN"
echo "Local ranks:      $TORCHRUN_NPROC_PER_NODE"
echo "Runtime layout:   TP=$TP_SIZE PP=$PP_SIZE CP=$CP_SIZE EP=$EP_SIZE ETP=$ETP_SIZE SP=$SEQUENCE_PARALLEL"

"$SRUN_BIN" \
  --ntasks=1 \
  --container-image="$NEMO_CONTAINER_IMAGE" \
  --container-mounts="$(IFS=,; echo "${MOUNTS[*]}")" \
  --container-writable \
  bash -lc "cd ${CONTAINER_SCRIPT_DIR} && torchrun --standalone --nnodes=1 --nproc_per_node=${TORCHRUN_NPROC_PER_NODE} --master_port=${MASTER_PORT} ${CONVERTER_ARGS[*]}"

printf -v ITERATION_PADDED "%07d" "$ITERATION"
touch "${OUTPUT_PATH}/.finished_${ITERATION_PADDED}"

echo "Conversion for iteration $ITERATION completed successfully."
