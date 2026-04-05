#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/frontend"

# Load .env from project root if present
if [[ -f ../.env ]]; then
    set -a; source ../.env; set +a
fi

PORT="${IDP_UI_PORT:-8001}"

echo "Starting Chainlit UI on port ${PORT} …"
echo "Backend expected at ${IDP_API_URL:-http://localhost:${IDP_API_PORT:-8000}}"
exec uv run chainlit run app.py --port "$PORT"
