#!/usr/bin/env bash

#SBATCH --job-name=convert-megatron-to-hf
#SBATCH --partition=dev
#SBATCH --qos=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=/data/results/hf_exports/logs/%x-%j.out.log
##SBATCH --error=/data/results/hf_exports/logs/%x-%j.err.log

set -Eeuxo pipefail

# trap "bash teams_alert.sh" ERR

usage() {
  cat <<'USAGE'
Usage:
  sbatch convert_iteration_to_hf.slurm <input_path> <output_path> <iteration> [hf_model_id]

Arguments:
  input_path   Checkpoint root containing iter_<iteration> directories.
  output_path  Output root for Hugging Face exports.
  iteration    Iteration number to convert.
  hf_model_id  Optional. Falls back to HF_MODEL_ID if omitted.

Environment variables:
  NEMO_CONTAINER_IMAGE  Container image used for conversion.
                        Default: /data/enroot/images/nemo-26.02.sqsh
  HF_HOME_ON_HOST       Host path mounted into the container as /hf_home.
                        Default: /data/cache/hf_home
  HF_MODEL_ID           Default HF model id if not passed as the 4th argument.
  STRICT_EXPORT         Set to true to pass --strict to the converter.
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

HOST_SCRIPT_DIR="$PWD"
CONTAINER_SCRIPT_DIR="/workspace/checkpoint_conversion_m-bridge"
CONVERTER_SCRIPT="${CONTAINER_SCRIPT_DIR}/convert_iteration_to_hf.py"
NEMO_CONTAINER_IMAGE="${NEMO_CONTAINER_IMAGE:-/data/enroot/images/nemo-26.02.sqsh}"
HF_HOME_ON_HOST="${HF_HOME_ON_HOST:-/data/cache/hf_home}"
USER_HOME_ON_HOST="/data/cache/user_homes_for_containers/$USER/m-bridge_hf_conversion"
STRICT_EXPORT="${STRICT_EXPORT:-false}"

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
)

if [[ "$STRICT_EXPORT" == "true" ]]; then
  CONVERTER_ARGS+=(--strict)
fi

export HF_HOME=/hf_home

echo "Submitting conversion for iteration $ITERATION"
echo "Input root:  $INPUT_PATH"
echo "Output root: $OUTPUT_PATH"
echo "HF model id: $HF_MODEL_ID_ARG"

srun \
  --ntasks=1 \
  --container-image="$NEMO_CONTAINER_IMAGE" \
  --container-mounts="$(IFS=,; echo "${MOUNTS[*]}")" \
  python "${CONVERTER_ARGS[@]}"
