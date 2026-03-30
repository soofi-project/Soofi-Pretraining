#!/bin/bash

set -euo pipefail

TITLE="Soofi Training Alert"
MESSAGE=$(
    cat <<EOF
Modalities checkpoint backup job failed!

Job name: ${SLURM_JOB_NAME:-}
Job ID: ${SLURM_JOB_ID:-}
EOF
)
COLOR="attention"

WEBHOOK_URLS=(
    "${TEAMS_ALERT_URL}"
)


if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
	cat <<'EOF'
Usage: teams_alert.sh

Edit the MESSAGE/TITLE/COLOR and WEBHOOK_URLS array at the top of the script,
then run it without arguments to send the alert to each Teams workflow URL.

Colors: good | warning | attention
EOF
	exit 0
fi

if [[ -z "${MESSAGE}" ]]; then
	echo "MESSAGE is empty. Set MESSAGE at the top of the script." >&2
	exit 1
fi

if [[ -n "${CHECKPOINT_DIR_NAME:-}" ]]; then
    MESSAGE+=$'\n\nCheckpoint: '"${CHECKPOINT_DIR_NAME}"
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
