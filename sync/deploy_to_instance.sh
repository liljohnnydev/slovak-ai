#!/usr/bin/env bash
set -euo pipefail

# Deploy web/, instance/, and exported .gguf model to Oracle Micro and reload services.
# Usage:
#   bash sync/deploy_to_instance.sh [--bootstrap] [--skip-model] [--model path/to/model.gguf]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_FILE="$SCRIPT_DIR/.env"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "ERROR: Missing $ENV_FILE. Copy sync/.env.example to sync/.env first." >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

ORACLE_HOST="${ORACLE_HOST:?ORACLE_HOST missing in sync/.env}"
ORACLE_USER="${ORACLE_USER:?ORACLE_USER missing in sync/.env}"
SSH_KEY_PATH="${SSH_KEY_PATH:-~/.ssh/id_ed25519}"
SSH_KEY_PATH="${SSH_KEY_PATH/#\~/$HOME}"
SSH_PORT="${SSH_PORT:-22}"
REMOTE_DIR="${REMOTE_DIR:-/opt/slovak-ai}"

BOOTSTRAP=0
SKIP_MODEL=0
MODEL_PATH=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bootstrap) BOOTSTRAP=1; shift ;;
    --skip-model) SKIP_MODEL=1; shift ;;
    --model) MODEL_PATH="${2:-}"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ "$SKIP_MODEL" -eq 0 && -z "$MODEL_PATH" ]]; then
  for cand in "$PROJECT_ROOT/train/export/slovak-ai-q4_k_m.gguf" "$PROJECT_ROOT/train/export/slovak-ai-q8_0.gguf"; do
    if [[ -f "$cand" ]]; then
      MODEL_PATH="$cand"
      break
    fi
  done
fi

SSH_OPTS=(-i "$SSH_KEY_PATH" -p "$SSH_PORT" -o BatchMode=yes -o ConnectTimeout=45)
RSYNC_RSH="ssh -i $SSH_KEY_PATH -p $SSH_PORT -o BatchMode=yes -o ConnectTimeout=45"

echo "[1/5] Verifying SSH connectivity to ${ORACLE_USER}@${ORACLE_HOST}..."
if ! ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "true" 2>/tmp/slovak_ssh_err; then
  cat /tmp/slovak_ssh_err >&2
  rm -f /tmp/slovak_ssh_err
  echo "If this is a fresh instance (e.g. micron-2), accept its host key once with:" >&2
  echo "  ssh -i \"$SSH_KEY_PATH\" -p $SSH_PORT ${ORACLE_USER}@${ORACLE_HOST}" >&2
  exit 1
fi
rm -f /tmp/slovak_ssh_err

STAGE_DIR="/tmp/slovak-ai-stage"
echo "[2/5] Uploading web/ and instance/ to staging ($STAGE_DIR)..."
HAS_REMOTE_RSYNC=$(ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "command -v rsync >/dev/null 2>&1 && echo yes || echo no")
ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "rm -rf $STAGE_DIR && mkdir -p $STAGE_DIR/web $STAGE_DIR/server $STAGE_DIR/deploy"

if [[ "$HAS_REMOTE_RSYNC" == "yes" ]] && command -v rsync >/dev/null 2>&1; then
  rsync -az --delete -e "$RSYNC_RSH" "$PROJECT_ROOT/web/" "${ORACLE_USER}@${ORACLE_HOST}:${STAGE_DIR}/web/"
  rsync -az --delete -e "$RSYNC_RSH" "$PROJECT_ROOT/instance/server/" "${ORACLE_USER}@${ORACLE_HOST}:${STAGE_DIR}/server/"
  rsync -az --delete -e "$RSYNC_RSH" "$PROJECT_ROOT/instance/deploy/" "${ORACLE_USER}@${ORACLE_HOST}:${STAGE_DIR}/deploy/"
else
  tar -czf - -C "$PROJECT_ROOT/web" . | ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "tar -xzf - -C ${STAGE_DIR}/web"
  tar -czf - -C "$PROJECT_ROOT/instance/server" . | ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "tar -xzf - -C ${STAGE_DIR}/server"
  tar -czf - -C "$PROJECT_ROOT/instance/deploy" . | ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "tar -xzf - -C ${STAGE_DIR}/deploy"
fi

NEED_BOOTSTRAP=$(ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "test -x ${REMOTE_DIR}/venv/bin/uvicorn && test -x ${REMOTE_DIR}/bin/llama-server && echo no || echo yes")
if [[ "$BOOTSTRAP" -eq 1 || "$NEED_BOOTSTRAP" == "yes" ]]; then
  echo "[3/5] Running one-shot instance bootstrap (swap, Caddy, llama-server, systemd)..."
  ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "sudo bash ${STAGE_DIR}/deploy/setup_instance.sh"
fi

echo "[4/5] Syncing app files into ${REMOTE_DIR}..."
ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "
  set -e
  sudo mkdir -p "${REMOTE_DIR}/web" "${REMOTE_DIR}/server" "${REMOTE_DIR}/deploy"
  if command -v rsync >/dev/null 2>&1; then
    sudo rsync -a --delete "${STAGE_DIR}/web/" "${REMOTE_DIR}/web/"
    sudo rsync -a --delete --exclude='__pycache__' "${STAGE_DIR}/server/" "${REMOTE_DIR}/server/"
    sudo rsync -a "${STAGE_DIR}/deploy/" "${REMOTE_DIR}/deploy/"
  else
    sudo rm -rf "${REMOTE_DIR}/web/"* "${REMOTE_DIR}/server/"*
    sudo cp -a "${STAGE_DIR}/web/." "${REMOTE_DIR}/web/"
    sudo cp -a "${STAGE_DIR}/server/." "${REMOTE_DIR}/server/"
    sudo cp -a "${STAGE_DIR}/deploy/." "${REMOTE_DIR}/deploy/"
  fi
  sudo /opt/slovak-ai/venv/bin/pip install -q --no-cache-dir -r ${REMOTE_DIR}/server/requirements.txt
  sudo chown -R slovakai:slovakai ${REMOTE_DIR}/web ${REMOTE_DIR}/server ${REMOTE_DIR}/deploy
  sudo chmod 755 ${REMOTE_DIR} ${REMOTE_DIR}/web
  if command -v restorecon >/dev/null 2>&1; then
    sudo restorecon -Rv ${REMOTE_DIR}/web >/dev/null 2>&1 || true
  fi
  rm -rf ${STAGE_DIR}
"

if [[ "$SKIP_MODEL" -eq 0 && -n "$MODEL_PATH" && -f "$MODEL_PATH" ]]; then
  echo "[4b/5] Uploading GGUF model ($MODEL_PATH -> ${REMOTE_DIR}/model.gguf)..."
  scp -i "$SSH_KEY_PATH" -P "$SSH_PORT" -o BatchMode=yes "$MODEL_PATH" "${ORACLE_USER}@${ORACLE_HOST}:/tmp/model.gguf.tmp"
  ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "
    sudo mv /tmp/model.gguf.tmp ${REMOTE_DIR}/model.gguf
    sudo chown slovakai:slovakai ${REMOTE_DIR}/model.gguf
    sudo chmod 644 ${REMOTE_DIR}/model.gguf
  "
else
  echo "[4b/5] Skipping GGUF upload (no model specified or found yet)."
fi

echo "[5/5] Reloading services safely..."
ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "
  set -e
  sudo cp -f ${REMOTE_DIR}/deploy/slovak-llama.service /etc/systemd/system/slovak-llama.service
  sudo cp -f ${REMOTE_DIR}/deploy/slovak-gateway.service /etc/systemd/system/slovak-gateway.service
  sudo cp -f ${REMOTE_DIR}/deploy/Caddyfile.snippet /etc/caddy/conf.d/slovak-ai.caddy
  sudo systemctl daemon-reload
  if [[ -f ${REMOTE_DIR}/model.gguf ]]; then
    sudo systemctl restart slovak-llama
  fi
  sudo systemctl restart slovak-gateway
  sudo systemctl reload caddy || sudo systemctl restart caddy
  for i in $(seq 1 25); do
    if curl -sf http://127.0.0.1:8080/v1/health; then
      echo ''
      exit 0
    fi
    sleep 1
  done
  echo 'Health check failed after 25s' >&2
  exit 1
"
echo "Deploy finished successfully."
