#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Load .env if present
if [[ -f .env ]]; then
    set -a; source .env; set +a
fi

PORT="${IDP_API_PORT:-8000}"
export IDP_LOG_LEVEL="${IDP_LOG_LEVEL:-debug}"

echo "Starting backend on port ${PORT} …"
exec uv run uvicorn idp_azure.api.app:app --host 127.0.0.1 --port "$PORT" --reload
