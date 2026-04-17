#!/usr/bin/env bash

#SBATCH --job-name=convert-llama3-8b-to-hf
#SBATCH --partition=dev
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/data/results/hf_exports/logs/%x-%j.out.log
##SBATCH --error=/data/results/hf_exports/logs/%x-%j.err.log

set -Eeuo pipefail

trap 'ITERATION="${ITERATION:-}" bash "${SCRIPT_DIR}/teams_alert.sh"' ERR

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
  NEMO_CONTAINER_IMAGE  Container image used for conversion.
                        Default: /data/enroot/images/nemo-26.02.sqsh
  SRUN_BIN              Path to the `srun` binary.
                        Default: first existing path from common Slurm locations,
                        otherwise `srun`
  HF_HOME_ON_HOST       Host path mounted into the container as /hf_home.
                        Default: /data/cache/hf_home
  HF_MODEL_ID           Default HF model id if not passed as the 4th argument.
  STRICT_EXPORT         Set to true to pass --strict to the converter.
  PYTHON_BIN            Python executable inside the container. Default: python3
USAGE
}

if [[ $# -lt 3 || $# -gt 4 ]]; then
  usage >&2
  exit 1
fi

SCRIPT_DIR="$PWD"
MBRIDGE_SCRIPT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONTAINER_MBRIDGE_DIR="/workspace/checkpoint_conversion_m-bridge"
CONVERTER_SCRIPT="${CONTAINER_MBRIDGE_DIR}/convert_to_hf.py"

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

if [[ ! -f "${MBRIDGE_SCRIPT_DIR}/convert_to_hf.py" ]]; then
  echo "Error: converter script not found in container: ${CONVERTER_SCRIPT}" >&2
  exit 1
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

NEMO_CONTAINER_IMAGE="${NEMO_CONTAINER_IMAGE:-/data/enroot/images/nemo-26.02.sqsh}"
HF_HOME_ON_HOST="${HF_HOME_ON_HOST:-/data/cache/hf_home}"
STRICT_EXPORT="${STRICT_EXPORT:-false}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "$USER" == "root" ]]; then
  HOME_MOUNT_SOURCE="${ROOT_HOME_ON_HOST:-/data/cache/root_homes_for_containers/01}"
  HOME_MOUNT_TARGET="/root"
else
  HOME_MOUNT_SOURCE="${USER_HOME_ON_HOST:-/data/cache/user_homes_for_containers/$USER/m-bridge_hf_conversion}"
  HOME_MOUNT_TARGET="/home/${USER}"
fi

mkdir -p "$OUTPUT_PATH" "$HF_HOME_ON_HOST" "$HOME_MOUNT_SOURCE"
printf -v ITERATION_DIR_NAME 'iter_%07d' "$ITERATION"
MEGATRON_ITERATION_PATH="${INPUT_PATH}/${ITERATION_DIR_NAME}"
HF_EXPORT_PATH="${OUTPUT_PATH}/${ITERATION_DIR_NAME}"

if [[ ! -d "$MEGATRON_ITERATION_PATH" ]]; then
  echo "Error: checkpoint directory not found: $MEGATRON_ITERATION_PATH" >&2
  exit 1
fi

MOUNTS=(
  "${MBRIDGE_SCRIPT_DIR}:${CONTAINER_MBRIDGE_DIR}:ro"
  "${INPUT_PATH}:${INPUT_PATH}:ro"
  "${OUTPUT_PATH}:${OUTPUT_PATH}"
  "${HF_HOME_ON_HOST}:/hf_home"
  "${HOME_MOUNT_SOURCE}:${HOME_MOUNT_TARGET}"
)

CONVERTER_ARGS=(
  "$PYTHON_BIN"
  "$CONVERTER_SCRIPT"
  --iteration
  "$ITERATION"
  --hf-model-id
  "$HF_MODEL_ID_ARG"
  --megatron-path
  "$MEGATRON_ITERATION_PATH"
  --hf-export-path
  "$HF_EXPORT_PATH"
)

if [[ "$STRICT_EXPORT" == "true" ]]; then
  CONVERTER_ARGS+=(--strict)
fi

printf -v CONVERTER_CMD '%q ' "${CONVERTER_ARGS[@]}"

export HF_HOME=/hf_home
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"

echo "Submitting single-GPU llama conversion for iteration $ITERATION"
echo "Input checkpoint: $MEGATRON_ITERATION_PATH"
echo "Output export:    $HF_EXPORT_PATH"
echo "HF model id:      $HF_MODEL_ID_ARG"
echo "srun binary:      $SRUN_BIN"

"$SRUN_BIN" \
  --ntasks=1 \
  --container-image="$NEMO_CONTAINER_IMAGE" \
  --container-mounts="$(IFS=,; echo "${MOUNTS[*]}")" \
  bash -lc "export HF_HOME=/hf_home; cd ${CONTAINER_MBRIDGE_DIR}; ${CONVERTER_CMD}"

touch "${OUTPUT_PATH}/.finished_${ITERATION_DIR_NAME}"

echo "Conversion for iteration $ITERATION completed successfully."
