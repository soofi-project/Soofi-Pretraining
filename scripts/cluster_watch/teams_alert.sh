#!/bin/bash

set -euo pipefail

TITLE="${TITLE:-Soofi Training Alert}"
MESSAGE="${MESSAGE:-}"
COLOR="${COLOR:-attention}"

WEBHOOK_URLS=()
if [[ -n "${TEAMS_ALERT_URL:-}" ]]; then
  WEBHOOK_URLS+=("${TEAMS_ALERT_URL}")
fi

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
	cat <<'EOF'
Usage: teams_alert.sh

Environment variables:
  TITLE            Alert title. Default: `Soofi Training Alert`
  MESSAGE          Alert body text. Required.
  COLOR            Teams adaptive card color. Default: `attention`
  TEAMS_ALERT_URL  Teams workflow webhook URL.

Colors: good | warning | attention
EOF
	exit 0
fi

if [[ -z "$MESSAGE" ]]; then
	echo "MESSAGE is empty. Set the MESSAGE environment variable." >&2
	exit 1
fi

if [[ ${#WEBHOOK_URLS[@]} -eq 0 ]]; then
	echo "WEBHOOK_URLS is empty. Set TEAMS_ALERT_URL." >&2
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
	if [[ -z "$WEBHOOK_URL" ]]; then
		continue
	fi
	curl \
        --proxy "http://10.130.0.8:3128" \
		--header "Content-Type: application/json" \
		--request POST \
		--data "${JSON}" \
		"${WEBHOOK_URL}"
done
