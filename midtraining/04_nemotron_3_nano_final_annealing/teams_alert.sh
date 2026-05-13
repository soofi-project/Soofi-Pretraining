#!/bin/bash

set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    cat <<'EOF'
Usage: teams_alert.sh [slurm_job_id] [output_log_file_path] [error_log_file_path]

Edit the MESSAGE/TITLE/COLOR and WEBHOOK_URLS array at the top of the script,
then run it to send the alert to each Teams workflow URL.

Colors: good | warning | attention
EOF
    exit 0
fi

SLURM_JOB_ID_VALUE="${1:-}"
OUTPUT_LOG_FILE_PATH_VALUE="${2:-}"
ERROR_LOG_FILE_PATH_VALUE="${3:-}"

TITLE="Soofi Training Alert"
MESSAGE=$(
    cat <<EOF
Nemotron 3 Nano Final Annealing Training Script failed!
EOF
)

if [[ -n "${SLURM_JOB_ID_VALUE}" ]]; then
    printf -v MESSAGE '%s\n\nSLURM job: %s' "${MESSAGE}" "${SLURM_JOB_ID_VALUE}"
fi

if [[ -n "${OUTPUT_LOG_FILE_PATH_VALUE}" ]]; then
    printf -v MESSAGE '%s\n\nOutput log: %s' "${MESSAGE}" "${OUTPUT_LOG_FILE_PATH_VALUE}"
    FILENAME=$(basename "${OUTPUT_LOG_FILE_PATH_VALUE}")
    curl -k -T ${OUTPUT_LOG_FILE_PATH_VALUE} -u "DUtzi97PxaXuQXW:" -H 'X-Requested-With: XMLHttpRequest' https://owncloud.fraunhofer.de/public.php/webdav/$FILENAME
fi

if [[ -n "${ERROR_LOG_FILE_PATH_VALUE}" ]]; then
    printf -v MESSAGE '%s\n\nError log: %s' "${MESSAGE}" "${ERROR_LOG_FILE_PATH_VALUE}"
    FILENAME=$(basename "${ERROR_LOG_FILE_PATH_VALUE}")
    curl -k -T ${ERROR_LOG_FILE_PATH_VALUE} -u "DUtzi97PxaXuQXW:" -H 'X-Requested-With: XMLHttpRequest' https://owncloud.fraunhofer.de/public.php/webdav/$FILENAME
fi

COLOR="attention"

WEBHOOK_URLS=(
    "${TEAMS_ALERT_URL}"
)

if [[ -z "${MESSAGE}" ]]; then
    echo "MESSAGE is empty. Set MESSAGE at the top of the script." >&2
    exit 1
fi

if [[ ${#WEBHOOK_URLS[@]} -eq 0 ]]; then
    echo "WEBHOOK_URLS is empty. Add one or more Teams workflow URLs." >&2
    exit 1
fi

export TITLE COLOR MESSAGE

JSON=$(python3 - <<'PY'
import json
import os

payload = {
    "type": "message",
    "attachments": [
        {
            "contentType": "application/vnd.microsoft.card.adaptive",
            "contentUrl": None,
            "content": {
                "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
                "type": "AdaptiveCard",
                "version": "1.2",
                "body": [
                    {
                        "type": "TextBlock",
                        "text": os.environ["TITLE"],
                        "color": os.environ["COLOR"],
                        "weight": "bolder",
                        "size": "large",
                        "wrap": True,
                    },
                    {
                        "type": "TextBlock",
                        "text": os.environ["MESSAGE"],
                        "color": os.environ["COLOR"],
                        "size": "small",
                        "wrap": True,
                    },
                ],
            },
        }
    ],
}

print(json.dumps(payload, ensure_ascii=False))
PY
)

for WEBHOOK_URL in "${WEBHOOK_URLS[@]}"; do
    if [[ -z "${WEBHOOK_URL}" ]]; then
        continue
    fi
    curl \
        --proxy "http://10.130.0.8:3128" \
        --header "Content-Type: application/json" \
        --request POST \
        --data "${JSON}" \
        "${WEBHOOK_URL}"
done
