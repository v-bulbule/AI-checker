#!/usr/bin/env bash
# Powers THIS instance off when the AI has done no real work for IDLE_LIMIT_SECONDS (default 600 = 10 minutes).
# Run every minute by proctth-idle.timer. With instance-initiated-shutdown-behavior=stop the instance is STOPPED (not terminated):
# the disk, models and Docker images stay, so the next start is fast and compute billing stops.
set -u
LIMIT="${IDLE_LIMIT_SECONDS:-600}"
URL="${AI_URL:-http://127.0.0.1:8080}"
ENV_FILE="${ENV_FILE:-/opt/proctth/.env}"
[ -e /run/proctth-deploy.lock ] && exit 0                       # a deployment is running: never power off under it
KEY="$(grep -E '^AI_API_ADMIN_KEYS=' "$ENV_FILE" | head -1 | cut -d= -f2- | cut -d, -f1 | sed 's/^[^:]*://')"
if ! resp="$(curl -fsS -m 5 -H "X-API-Key: $KEY" "$URL/v1/activity")"; then
  up="$(cut -d. -f1 /proc/uptime)"
  if [ "$up" -gt 1800 ]; then logger -t proctth-idle "AI service not answering for 30+ minutes after boot: powering off to avoid cost"; systemctl poweroff; fi
  exit 0
fi
read -r busy idle <<EOF2
$(printf '%s' "$resp" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(int(bool(d["busy"])), int(d["idleSeconds"]))')
EOF2
if [ "$busy" -eq 0 ] && [ "$idle" -ge "$LIMIT" ]; then
  logger -t proctth-idle "no AI work for ${idle}s (limit ${LIMIT}s): powering off"
  systemctl poweroff
fi
