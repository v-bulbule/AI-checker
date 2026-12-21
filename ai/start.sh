#!/usr/bin/env sh
set -e
cd "$(dirname "$0")"
if [ ! -f .env ]; then
  key() { od -An -N32 -tx1 /dev/urandom | tr -d ' \n'; }
  printf 'ENV=production\nDOCS_ENABLED=true\nAI_API_KEYS=backend:%s\nAI_API_ADMIN_KEYS=admin:%s\nAI_RESULT_SIGNING_KEY=%s\n' "$(key)" "$(key)" "$(key)" > .env
  echo "Created .env with new keys."
fi
docker compose up -d --build
echo "First start downloads about 3.6 GB. Watch: docker compose logs -f"
