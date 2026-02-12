#!/bin/bash

set -euo pipefail

TITLE="Soofi Training Alert"
MESSAGE=$(
    cat <<EOF
🔥 URGENT: CLUSTER ON FIRE 🔥

🚨 WAKE UP, WAKE UP, THE CLUSTER'S ABLAZE! 🚨

Twas the night of deployment, all quiet and still,
When suddenly Teams pinged with malevolent thrill,
The GPUs were smoking, the nodes were all dead,
And your training loss? NaN. Just like I said.

OH NO, OH NO, THE TRAINING HAS CRASHED!
YOUR LEARNING RATE'S CURSED, YOUR GRADIENTS THRASHED!
THE CLUSTER IS BURNING WITH CRIMSON-RED FLAME,
AND SOMEONE'S BAD CODE IS PROBABLY TO BLAME!

Your batch size was greedy, your memory leaked,
You forgot to torch.cuda.empty_cache() last week!
The logs are screaming in OOM despair,
While your model's exploding gradients fill the air!

The checkpoints are missing (you forgot to save),
Three weeks of training now sent to the grave,
The sysadmins weeping, the Slack channels rage,
As your "quick experiment" burnt down the stage!

SO RISE FROM YOUR SLUMBER, YOU SLEEPY CODE KNIGHTS!
GRAB YOUR LAPTOPS AND FIX THESE TERRIBLE PLIGHTS!
DEBUG YOUR LOOPS! PATCH YOUR SCRIPTS!
BEFORE THE WHOLE DATACENTER APOCALYPSE HITS!

Add a try-catch here, a validation there,
Test your dimensions with actual care,
Read the docs once (I know, what a thought!),
Before the entire pipeline gets overwrought!

THE CLUSTER IS BEGGING, THE GPUS CRY "PLEASE!"
"JUST ONE WORKING TRAINING RUN, WE'RE ON OUR KNEES!"
SO FIX IT! DEBUG IT! MAKE IT RUN RIGHT!
OR WE'LL ALL BE HERE DEBUGGING ALL NIGHT!

P.S. Check your indices (are they off-by-one?)
P.P.S. Your config file's borked, hun.
P.P.P.S. You're still on the wrong branch, Dave.

🔥 NOW GO SAVE US FROM THIS FIERY GRAVE! 🔥

— Sent from the Monitoring System at $(TZ=Europe/Berlin date +'%Y-%m-%d %H:%M:%S %Z')
Please respond ASAP or update your resume 😅
EOF
)
COLOR="attention"

WEBHOOK_URLS=(
    "https://example.webhook.office.com/webhookb2/your-url-1"
    "https://example.webhook.office.com/webhookb2/your-url-2"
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
		--header "Content-Type: application/json" \
		--request POST \
		--data "${JSON}" \
		"${WEBHOOK_URL}"
done
