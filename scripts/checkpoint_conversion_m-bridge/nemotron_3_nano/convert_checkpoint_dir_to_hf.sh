#!/usr/bin/env bash

#SBATCH --job-name=convert-megatron-merge-to-hf
#SBATCH --partition=dev
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=8
#SBATCH --mem=70G
##SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=/data/results/hf_exports/logs/%x-%j.out.log
##SBATCH --error=/data/results/hf_exports/logs/%x-%j.err.log

set -Eeuxo pipefail

trap 'CHECKPOINT_NAME="${CHECKPOINT_NAME:-}" bash teams_alert.sh' ERR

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
  sbatch convert_checkpoint_dir_to_hf.sh <checkpoint_dir> <export_dir> [hf_model_id]

Arguments:
  checkpoint_dir  Direct Megatron checkpoint directory to convert.
  export_dir      Final Hugging Face export directory for this checkpoint.
  hf_model_id     Optional. Falls back to HF_MODEL_ID if omitted.

Environment variables:
  NEMO_CONTAINER_IMAGE    Container image used for conversion.
                          Default: /data/enroot/images/nemo-26.02.sqsh
  SRUN_BIN                Path to the `srun` binary.
                          Default: first existing path from common Slurm locations,
                          otherwise `srun`
  HF_HOME_ON_HOST         Host path mounted into the container as /hf_home.
                          Default: /data/cache/hf_home
  HF_MODEL_ID             Default HF model id if not passed as argument 3.
  STRICT_EXPORT           Set to true to pass --strict to the converter.
  TORCHRUN_NPROC_PER_NODE Number of local ranks to launch. Default: 8
  TP_SIZE                 Optional tensor parallel override.
  PP_SIZE                 Optional pipeline parallel override. Default: 1
  CP_SIZE                 Optional context parallel override. Default: 1
  EP_SIZE                 Optional expert parallel override.
  ETP_SIZE                Optional expert tensor parallel override.
  SEQUENCE_PARALLEL       One of: auto, true, false. Default: auto
USAGE
}

if [[ $# -lt 2 || $# -gt 3 ]]; then
  usage >&2
  exit 1
fi

CHECKPOINT_DIR="$1"
EXPORT_DIR="$2"
HF_MODEL_ID_ARG="${3:-${HF_MODEL_ID:-}}"
CHECKPOINT_NAME="$(basename "$CHECKPOINT_DIR")"

if [[ -z "$HF_MODEL_ID_ARG" ]]; then
  echo "Error: hf_model_id must be provided as argument 3 or via HF_MODEL_ID." >&2
  exit 1
fi

if [[ ! -d "$CHECKPOINT_DIR" ]]; then
  echo "Error: checkpoint directory not found: $CHECKPOINT_DIR" >&2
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

HOST_SCRIPT_DIR="$PWD"
CONTAINER_SCRIPT_DIR="/workspace/checkpoint_conversion_m-bridge"
CONVERTER_SCRIPT="${CONTAINER_SCRIPT_DIR}/convert_iteration_to_hf.py"
NEMO_CONTAINER_IMAGE="${NEMO_CONTAINER_IMAGE:-/data/enroot/images/nemo-26.02.sqsh}"
HF_HOME_ON_HOST="${HF_HOME_ON_HOST:-/data/cache/hf_home}"
USER_HOME_ON_HOST="/data/cache/user_homes_for_containers/$USER/m-bridge_hf_conversion"
STRICT_EXPORT="${STRICT_EXPORT:-false}"
TORCHRUN_NPROC_PER_NODE="${TORCHRUN_NPROC_PER_NODE:-8}"
TP_SIZE="${TP_SIZE:-}"
PP_SIZE="${PP_SIZE:-1}"
CP_SIZE="${CP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-}"
ETP_SIZE="${ETP_SIZE:-}"
SEQUENCE_PARALLEL="${SEQUENCE_PARALLEL:-auto}"
MASTER_PORT="${MASTER_PORT:-29501}"

mkdir -p "$EXPORT_DIR" "$HF_HOME_ON_HOST" "$USER_HOME_ON_HOST"

MOUNTS=(
  "${HOST_SCRIPT_DIR}:${CONTAINER_SCRIPT_DIR}:ro"
  "${CHECKPOINT_DIR}:${CHECKPOINT_DIR}:ro"
  "${EXPORT_DIR}:${EXPORT_DIR}"
  "${HF_HOME_ON_HOST}:/hf_home"
  "${USER_HOME_ON_HOST}:/home/${USER}"
)

CONVERTER_ARGS=(
  "$CONVERTER_SCRIPT"
  "$CHECKPOINT_DIR"
  "$EXPORT_DIR"
  --checkpoint-dir
  --hf-model-id
  "$HF_MODEL_ID_ARG"
  --pp
  "$PP_SIZE"
  --cp
  "$CP_SIZE"
  --sequence-parallel
  "$SEQUENCE_PARALLEL"
)

if [[ "$STRICT_EXPORT" == "true" ]]; then
  CONVERTER_ARGS+=(--strict)
fi
if [[ -n "$TP_SIZE" ]]; then
  CONVERTER_ARGS+=(--tp "$TP_SIZE")
fi
if [[ -n "$EP_SIZE" ]]; then
  CONVERTER_ARGS+=(--ep "$EP_SIZE")
fi
if [[ -n "$ETP_SIZE" ]]; then
  CONVERTER_ARGS+=(--etp "$ETP_SIZE")
fi

export HF_HOME=/hf_home
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"

echo "Submitting single-node conversion for merged checkpoint $CHECKPOINT_NAME"
echo "Checkpoint dir: $CHECKPOINT_DIR"
echo "Export dir:     $EXPORT_DIR"
echo "HF model id:    $HF_MODEL_ID_ARG"
echo "Local ranks:    $TORCHRUN_NPROC_PER_NODE"
echo "srun binary:    $SRUN_BIN"
echo "Overrides:      TP=${TP_SIZE:-auto} PP=$PP_SIZE CP=$CP_SIZE EP=${EP_SIZE:-auto} ETP=${ETP_SIZE:-auto} SP=$SEQUENCE_PARALLEL"

"$SRUN_BIN" \
  --ntasks=1 \
  --container-image="$NEMO_CONTAINER_IMAGE" \
  --container-mounts="$(IFS=,; echo "${MOUNTS[*]}")" \
  bash -lc "cd ${CONTAINER_SCRIPT_DIR} && torchrun --standalone --nnodes=1 --nproc_per_node=${TORCHRUN_NPROC_PER_NODE} --master_port=${MASTER_PORT} ${CONVERTER_ARGS[*]}"

touch "${EXPORT_DIR}/.conversion_finished"

echo "Conversion for merged checkpoint $CHECKPOINT_NAME completed successfully."