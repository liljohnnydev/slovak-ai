#!/usr/bin/env bash
set -euo pipefail

# Pull a full safety mirror of the Oracle Micro instance into timestamped + latest
# folders on this PC using rsync over SSH.
# Usage:
#   bash sync/backup_from_instance.sh [--install-cron] [--keep N]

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
LOCAL_BACKUP_DIR="${LOCAL_BACKUP_DIR:-./backups}"
if [[ "$LOCAL_BACKUP_DIR" != /* ]]; then
  LOCAL_BACKUP_DIR="$PROJECT_ROOT/${LOCAL_BACKUP_DIR#./}"
fi

KEEP_SNAPSHOTS=14
INSTALL_CRON=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install-cron) INSTALL_CRON=1; shift ;;
    --keep) KEEP_SNAPSHOTS="${2:-14}"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ "$INSTALL_CRON" -eq 1 ]]; then
  mkdir -p "$LOCAL_BACKUP_DIR"
  CRON_CMD="0 3 * * * cd \"$PROJECT_ROOT\" && /usr/bin/env bash \"$SCRIPT_DIR/backup_from_instance.sh\" >> \"$LOCAL_BACKUP_DIR/backup.log\" 2>&1"
  EXISTING="$(crontab -l 2>/dev/null | grep -v "backup_from_instance.sh" || true)"
  printf "%s\n%s\n" "$EXISTING" "$CRON_CMD" | sed '/^$/d' | crontab -
  echo "Registered daily cron job (03:00):"
  crontab -l | grep "backup_from_instance.sh"
  exit 0
fi

SSH_OPTS=(-i "$SSH_KEY_PATH" -p "$SSH_PORT" -o BatchMode=yes -o ConnectTimeout=10)
RSYNC_RSH="ssh -i $SSH_KEY_PATH -p $SSH_PORT -o BatchMode=yes -o ConnectTimeout=10"

if ! ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "true" 2>/tmp/slovak_ssh_err; then
  cat /tmp/slovak_ssh_err >&2
  rm -f /tmp/slovak_ssh_err
  echo "Verify SSH host key once interactively: ssh -i \"$SSH_KEY_PATH\" -p $SSH_PORT ${ORACLE_USER}@${ORACLE_HOST}" >&2
  exit 1
fi
rm -f /tmp/slovak_ssh_err

TS="$(date +%Y-%m-%d_%H%M%S)"
LATEST_DIR="$LOCAL_BACKUP_DIR/latest"
SNAP_DIR="$LOCAL_BACKUP_DIR/snapshots/$TS"
mkdir -p "$LATEST_DIR/opt_slovak-ai" "$LATEST_DIR/etc_caddy" "$LATEST_DIR/systemd" "$LATEST_DIR/logs" "$LATEST_DIR/configs"
mkdir -p "$LOCAL_BACKUP_DIR/snapshots"

META_TMP="/tmp/slovak-backup-meta"
echo "[1/4] Capturing logs, systemd units, and host configs on ${ORACLE_HOST}..."
ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "
  set -e
  rm -rf $META_TMP
  mkdir -p $META_TMP/systemd $META_TMP/logs $META_TMP/configs
  sudo journalctl -u slovak-llama -u slovak-gateway -u caddy -n 3000 --no-pager > $META_TMP/logs/journal_slovak_ai.log 2>&1 || true
  sudo cp -f /etc/systemd/system/slovak-*.service $META_TMP/systemd/ 2>/dev/null || true
  sudo cp -f /etc/systemd/system/caddy.service $META_TMP/systemd/ 2>/dev/null || true
  sudo cp -f /etc/sysctl.d/99-slovak-ai.conf $META_TMP/configs/ 2>/dev/null || true
  sudo cp -f /etc/fstab $META_TMP/configs/fstab 2>/dev/null || true
  cp -f /etc/os-release $META_TMP/configs/os-release 2>/dev/null || true
  sudo systemctl status slovak-llama slovak-gateway caddy --no-pager > $META_TMP/configs/systemctl_status.txt 2>&1 || true
  sudo chown -R ${ORACLE_USER}:${ORACLE_USER} $META_TMP
"

echo "[2/4] Pulling $REMOTE_DIR -> $LATEST_DIR/opt_slovak-ai..."
rsync -az --delete --rsync-path="sudo rsync" -e "$RSYNC_RSH" \
  --exclude='__pycache__' --exclude='*.tmp' \
  "${ORACLE_USER}@${ORACLE_HOST}:${REMOTE_DIR}/" "$LATEST_DIR/opt_slovak-ai/"

echo "[3/4] Pulling Caddy, systemd units, logs, and host configs..."
rsync -az --delete --rsync-path="sudo rsync" -e "$RSYNC_RSH" \
  "${ORACLE_USER}@${ORACLE_HOST}:/etc/caddy/" "$LATEST_DIR/etc_caddy/"
rsync -az --delete -e "$RSYNC_RSH" \
  "${ORACLE_USER}@${ORACLE_HOST}:${META_TMP}/systemd/" "$LATEST_DIR/systemd/"
rsync -az --delete -e "$RSYNC_RSH" \
  "${ORACLE_USER}@${ORACLE_HOST}:${META_TMP}/configs/" "$LATEST_DIR/configs/"
rsync -az -e "$RSYNC_RSH" \
  "${ORACLE_USER}@${ORACLE_HOST}:${META_TMP}/logs/" "$LATEST_DIR/logs/"
ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "
  if sudo test -d /var/log/caddy; then echo yes; else echo no; fi
" | grep -q yes && rsync -az --rsync-path="sudo rsync" -e "$RSYNC_RSH" \
  "${ORACLE_USER}@${ORACLE_HOST}:/var/log/caddy/" "$LATEST_DIR/logs/caddy/" || true

ssh "${SSH_OPTS[@]}" "${ORACLE_USER}@${ORACLE_HOST}" "rm -rf $META_TMP" || true

echo "[4/4] Creating hardlinked timestamped snapshot -> $SNAP_DIR..."
rsync -a --link-dest="$LATEST_DIR" "$LATEST_DIR/" "$SNAP_DIR/"

# Rotate old snapshots
mapfile -t SNAPS < <(ls -1dt "$LOCAL_BACKUP_DIR/snapshots"/* 2>/dev/null || true)
if [[ "${#SNAPS[@]}" -gt "$KEEP_SNAPSHOTS" ]]; then
  for old in "${SNAPS[@]:$KEEP_SNAPSHOTS}"; do
    rm -rf "$old"
  done
fi

echo "Backup complete:"
echo "  latest   : $LATEST_DIR"
echo "  snapshot : $SNAP_DIR"
