#!/usr/bin/env bash

#SBATCH --job-name=convert-modalities-to-hf
#SBATCH --partition=dev
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=40G
##SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=/data/results/hf_exports/logs/%x-%j.out.log
##SBATCH --error=/data/results/hf_exports/logs/%x-%j.err.log
##SBATCH --dependency=singleton

set -Eeuo pipefail

SCRIPT_DIR="$PWD"
trap 'bash "${SCRIPT_DIR}/teams_alert.sh"' ERR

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

is_parent_or_same_path() {
  local parent_path="$1"
  local child_path="$2"

  [[ "$child_path" == "$parent_path" || "$child_path" == "$parent_path"/* ]]
}

add_readonly_mount_if_safe() {
  local host_path="$1"

  if [[ ! -d "$host_path" ]]; then
    return
  fi

  if is_parent_or_same_path "$host_path" "$OUTPUT_ROOT"; then
    return
  fi

  MOUNTS+=("${host_path}:${host_path}:ro")
}

usage() {
  cat <<'USAGE'
Usage:
  sbatch convert_checkpoint_to_hf.sh <input_path> <output_root> <checkpoint> [config_path]

Arguments:
  input_path        A Modalities `checkpoints` directory, experiment directory, or run root.
  output_root       Output root for Hugging Face exports.
  checkpoint        Exact checkpoint directory name, numeric `seen_steps`, or `latest`.
  config_path       Optional Modalities config YAML path. Auto-detected when omitted.

Environment variables:
  MODALITIES_CONTAINER_IMAGE  Container image used for conversion.
                              Default: /data/enroot/images/nemo-custom+modalities.sqsh
  MODALITIES_SOURCE_ON_HOST   Host path mounted into the container as /opt/modalities.
                              Default: /data/cache/modalities_mounts/modalities_for_checkpoint_conversion
  SRUN_BIN                    Path to the `srun` binary.
                              Default: first existing path from common Slurm locations,
                              otherwise `srun`
  HF_HOME_ON_HOST             Host path mounted into the container as /hf_home.
                              Default: /data/cache/hf_home
  USER_HOME_ON_HOST           Host path mounted into the container as the container home.
                              Default: /data/cache/user_homes_for_containers/$USER/modalities_hf_conversion
  NUM_TESTRUNS                Optional verification run count. Default: 0
  DEVICE_ID_MODALITIES        CUDA device index for optional Modalities verification runs. Default: 0
  DEVICE_MODALITIES           Backward-compatible alias for DEVICE_ID_MODALITIES
  DEVICE_HF                   Device for optional HF verification runs. Default: cpu
  MODEL_KEY                   Modalities model key for DCP conversion. Default: model_raw
  MODALITIES_SRC_IN_CONTAINER Modalities mount point inside the container. Default: /opt/modalities
  PYTHON_BIN                  Python executable inside the container. Default: python
USAGE
}

if [[ $# -lt 3 || $# -gt 4 ]]; then
  usage >&2
  exit 1
fi

INPUT_PATH="$(realpath "$1")"
OUTPUT_ROOT="$(realpath -m "$2")"
CHECKPOINT_SELECTOR="$3"
CONFIG_PATH_ARG="${4:-}"

if [[ ! -d "$INPUT_PATH" ]]; then
  echo "Error: input path not found: $INPUT_PATH" >&2
  exit 1
fi

if [[ -n "$CONFIG_PATH_ARG" ]]; then
  CONFIG_PATH_ARG="$(realpath "$CONFIG_PATH_ARG")"
  if [[ ! -f "$CONFIG_PATH_ARG" ]]; then
    echo "Error: config path not found: $CONFIG_PATH_ARG" >&2
    exit 1
  fi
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

HOST_SCRIPT_DIR="$SCRIPT_DIR"
CONTAINER_SCRIPT_DIR="/workspace/checkpoint_conversion_modalities"
CONVERTER_SCRIPT="${CONTAINER_SCRIPT_DIR}/convert_checkpoint_to_hf.py"
INPUT_PARENT_ROOT="$(dirname "$INPUT_PATH")"
INPUT_GRANDPARENT_ROOT="$(dirname "$INPUT_PARENT_ROOT")"
MODALITIES_CONTAINER_IMAGE="${MODALITIES_CONTAINER_IMAGE:-/data/enroot/images/nemo-custom+modalities.sqsh}"
MODALITIES_SOURCE_ON_HOST="${MODALITIES_SOURCE_ON_HOST:-/data/cache/modalities_mounts/modalities_for_checkpoint_conversion}"
MODALITIES_SRC_IN_CONTAINER="${MODALITIES_SRC_IN_CONTAINER:-/opt/modalities}"
HF_HOME_ON_HOST="${HF_HOME_ON_HOST:-/data/cache/hf_home}"
USER_HOME_ON_HOST="${USER_HOME_ON_HOST:-/data/cache/user_homes_for_containers/$USER/modalities_hf_conversion}"
NUM_TESTRUNS="${NUM_TESTRUNS:-0}"
DEVICE_ID_MODALITIES="${DEVICE_ID_MODALITIES:-${DEVICE_MODALITIES:-0}}"
DEVICE_HF="${DEVICE_HF:-cpu}"
MODEL_KEY="${MODEL_KEY:-model_raw}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ ! "$DEVICE_ID_MODALITIES" =~ ^[0-9]+$ ]]; then
  echo "Error: DEVICE_ID_MODALITIES must be a non-negative integer, got: $DEVICE_ID_MODALITIES" >&2
  exit 1
fi

mkdir -p "$OUTPUT_ROOT" "$HF_HOME_ON_HOST" "$USER_HOME_ON_HOST"

if [[ ! -d "$MODALITIES_SOURCE_ON_HOST" ]]; then
  echo "Error: modalities source path not found: $MODALITIES_SOURCE_ON_HOST" >&2
  exit 1
fi

MOUNTS=(
  "${HOST_SCRIPT_DIR}:${CONTAINER_SCRIPT_DIR}:ro"
  "${INPUT_PATH}:${INPUT_PATH}:ro"
  "${OUTPUT_ROOT}:${OUTPUT_ROOT}"
  "${HF_HOME_ON_HOST}:/hf_home"
  "${USER_HOME_ON_HOST}:/home/${USER}"
  "${MODALITIES_SOURCE_ON_HOST}:${MODALITIES_SRC_IN_CONTAINER}:ro"
)

if [[ "$INPUT_PARENT_ROOT" != "$INPUT_PATH" ]]; then
  add_readonly_mount_if_safe "$INPUT_PARENT_ROOT"
fi

if [[ "$INPUT_GRANDPARENT_ROOT" != "$INPUT_PARENT_ROOT" ]]; then
  add_readonly_mount_if_safe "$INPUT_GRANDPARENT_ROOT"
fi

if [[ -n "$CONFIG_PATH_ARG" ]]; then
  MOUNTS+=("${CONFIG_PATH_ARG}:${CONFIG_PATH_ARG}:ro")
fi

CONVERTER_ARGS=(
  "$PYTHON_BIN"
  "$CONVERTER_SCRIPT"
  "$INPUT_PATH"
  "$OUTPUT_ROOT"
  "$CHECKPOINT_SELECTOR"
  --modalities-src
  "${MODALITIES_SRC_IN_CONTAINER}/src"
  --num-testruns
  "$NUM_TESTRUNS"
  --device-id-modalities
  "$DEVICE_ID_MODALITIES"
  --device-hf
  "$DEVICE_HF"
  --model-key
  "$MODEL_KEY"
)

if [[ -n "$CONFIG_PATH_ARG" ]]; then
  CONVERTER_ARGS+=(--config-path "$CONFIG_PATH_ARG")
fi

printf -v CONVERTER_CMD '%q ' "${CONVERTER_ARGS[@]}"

export HF_HOME=/hf_home

echo "Submitting Modalities conversion for checkpoint selector: $CHECKPOINT_SELECTOR"
echo "Input path:       $INPUT_PATH"
echo "Output root:      $OUTPUT_ROOT"
echo "Config path:      ${CONFIG_PATH_ARG:-auto}"
echo "Test runs:        $NUM_TESTRUNS"
echo "Devices:          modalities_cuda_index=$DEVICE_ID_MODALITIES hf=$DEVICE_HF"
echo "srun binary:      $SRUN_BIN"

"$SRUN_BIN" \
  --ntasks=1 \
  --container-image="$MODALITIES_CONTAINER_IMAGE" \
  --container-mounts="$(IFS=,; echo "${MOUNTS[*]}")" \
  bash -lc "cd ${CONTAINER_SCRIPT_DIR} && export PYTHONPATH=${MODALITIES_SRC_IN_CONTAINER}/src:\${PYTHONPATH:-} && ${CONVERTER_CMD}"

echo "Conversion request for selector '$CHECKPOINT_SELECTOR' completed successfully."