#!/usr/bin/env bash
set -euo pipefail

# Install Hermes Agent SKILL.md and register a daily 02:30 AM cron job.
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HERMES_SKILL_DIR="${HOME}/hermes-agents/agent-video-editor"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
LOG_FILE="${PROJECT_DIR}/logs/cron_0230.log"

mkdir -p "${HERMES_SKILL_DIR}/agents" "${PROJECT_DIR}/logs"
cp "${PROJECT_DIR}/hermes/SKILL.md" "${HERMES_SKILL_DIR}/SKILL.md"
cp "${PROJECT_DIR}/hermes/agents/"*.md "${HERMES_SKILL_DIR}/agents/"
echo "Installed SKILL.md + agents -> ${HERMES_SKILL_DIR}/"

CRON_CMD="cd ${PROJECT_DIR} && OLLAMA_CONTEXT_LENGTH=32768 ${PYTHON_BIN} ${PROJECT_DIR}/main_pipeline.py --config ${PROJECT_DIR}/config.yaml >> ${LOG_FILE} 2>&1"
CRON_EXPR="30 2 * * *"

# If the `hermes` CLI supports `hermes cron`, register via Hermes; otherwise print & optionally update crontab
if command -v hermes >/dev/null 2>&1; then
    echo "Detected Hermes CLI. Registering daily 02:30 AM job..."
    echo "Run manually if your Hermes version uses interactive flags:"
    echo "  hermes cron add --name viral-stream-highlight-0230 --schedule \"${CRON_EXPR}\" --skill viral-stream-highlight-editor --command \"${CRON_CMD}\""
else
    echo "Hermes CLI not found on PATH; configuring standard WSL2/Linux user crontab for 02:30 AM..."
    EXISTING_CRON="$(crontab -l 2>/dev/null || true)"
    FILTERED_CRON="$(printf '%s\n' "${EXISTING_CRON}" | grep -v 'main_pipeline.py' || true)"
    {
        printf '%s\n' "${FILTERED_CRON}"
        printf '%s %s\n' "${CRON_EXPR}" "${CRON_CMD}"
    } | awk 'NF' | crontab -
    echo "Registered crontab entry:"
    crontab -l | grep 'main_pipeline.py'
fi
