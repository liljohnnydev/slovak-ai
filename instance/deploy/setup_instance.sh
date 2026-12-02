#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/local/bin:$PATH"

# One-shot setup for Oracle Cloud Always Free Micro (Ubuntu or Oracle Linux)
# Creates 2GB swapfile (vm.swappiness=10), installs Python + Caddy + llama-server,
# configures systemd units (slovak-llama, slovak-gateway), and opens ports 80/443.

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run as root: sudo bash $0" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTANCE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
APP_DIR="/opt/slovak-ai"
ADMIN_USER="${SUDO_USER:-opc}"

echo "[1/7] Configuring 2GB swapfile and vm.swappiness=10..."
if ! swapon --show | grep -q "/swapfile"; then
  if [[ ! -f /swapfile ]]; then
    fallocate -l 2G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=2048 status=progress
    chmod 600 /swapfile
    mkswap /swapfile
  fi
  swapon /swapfile
fi
if ! grep -q "^/swapfile " /etc/fstab; then
  echo "/swapfile none swap sw 0 0" >> /etc/fstab
fi
cat >/etc/sysctl.d/99-slovak-ai.conf <<'EOF'
vm.swappiness=10
vm.vfs_cache_pressure=50
EOF
sysctl --system >/dev/null

echo "[2/7] Detecting OS and installing system packages + Caddy..."
source /etc/os-release
if command -v apt-get >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -y
  apt-get install -y curl tar git rsync caddy python3 python3-venv python3-pip \
    libxml2-dev libxslt1-dev
elif command -v dnf >/dev/null 2>&1; then
  # Oracle Linux Micro has ~500MB RAM; skip heavy dnf repo metadata unless core tools are missing
  MISSING_PKGS=""
  for bin in curl tar python3; do
    command -v "$bin" >/dev/null 2>&1 || MISSING_PKGS="$MISSING_PKGS $bin"
  done
  if [[ -n "$MISSING_PKGS" ]]; then
    dnf install -y --disablerepo='*' --enablerepo='ol*_baseos_latest' \
      --setopt=zchunk=False --setopt=install_weak_deps=False --setopt=max_parallel_downloads=1 \
      $MISSING_PKGS
  fi
  if ! command -v caddy >/dev/null 2>&1; then
    ARCH_DL="$(uname -m | sed 's/x86_64/amd64/;s/aarch64/arm64/')"
    curl -fsSL "https://caddyserver.com/api/download?os=linux&arch=${ARCH_DL}" -o /usr/local/bin/caddy
    chmod +x /usr/local/bin/caddy
    id caddy >/dev/null 2>&1 || useradd --system --home /var/lib/caddy --create-home --shell /sbin/nologin caddy
    cat >/etc/systemd/system/caddy.service <<'CADDYUNIT'
[Unit]
Description=Caddy
After=network.target network-online.target
Requires=network-online.target

[Service]
Type=notify
User=caddy
Group=caddy
ExecStart=/usr/local/bin/caddy run --environ --config /etc/caddy/Caddyfile
ExecReload=/usr/local/bin/caddy reload --config /etc/caddy/Caddyfile --force
TimeoutStopSec=5s
LimitNOFILE=1048576
AmbientCapabilities=CAP_NET_ADMIN CAP_NET_BIND_SERVICE

[Install]
WantedBy=multi-user.target
CADDYUNIT
    mkdir -p /etc/caddy
    touch /etc/caddy/Caddyfile
  fi
else
  echo "Unsupported OS package manager ($ID)." >&2
  exit 1
fi

echo "[3/7] Creating service user 'slovakai' and $APP_DIR layout..."
id slovakai >/dev/null 2>&1 || useradd --system --home "$APP_DIR" --shell /sbin/nologin slovakai
if id "$ADMIN_USER" >/dev/null 2>&1; then
  usermod -aG slovakai "$ADMIN_USER" || true
fi
mkdir -p "$APP_DIR/bin" "$APP_DIR/server" "$APP_DIR/web" "$APP_DIR/deploy"

if [[ -f "$INSTANCE_DIR/server/app.py" ]]; then
  cp -f "$INSTANCE_DIR/server/app.py" "$APP_DIR/server/app.py"
  cp -f "$INSTANCE_DIR/server/requirements.txt" "$APP_DIR/server/requirements.txt"
fi
if [[ -f "$SCRIPT_DIR/Caddyfile.snippet" ]]; then
  cp -f "$SCRIPT_DIR/"* "$APP_DIR/deploy/"
fi

echo "[4/7] Creating Python venv and installing gateway dependencies..."
export UV_PYTHON_INSTALL_DIR="$APP_DIR/python"
if [[ ! -x "$APP_DIR/venv/bin/pip" ]] || [[ "$(readlink -f "$APP_DIR/venv/bin/python" 2>/dev/null || true)" == /root/* ]]; then
  rm -rf "$APP_DIR/venv"
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
  fi
  uv python install 3.12
  uv venv --seed --python 3.12 "$APP_DIR/venv"
  chmod -R a+rX "$APP_DIR/python"
fi
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$APP_DIR/venv/bin/python" --no-cache -r "$APP_DIR/server/requirements.txt"
else
  "$APP_DIR/venv/bin/pip" install --no-cache-dir --upgrade pip
  "$APP_DIR/venv/bin/pip" install --no-cache-dir -r "$APP_DIR/server/requirements.txt"
fi

echo "[5/7] Installing llama-server binary..."
ARCH="$(uname -m)"
if [[ "$ARCH" == "x86_64" ]]; then
  ASSET_PATTERN="bin-ubuntu-x64.tar.gz"
elif [[ "$ARCH" == "aarch64" ]]; then
  ASSET_PATTERN="bin-ubuntu-arm64.tar.gz"
else
  echo "Unsupported CPU arch: $ARCH" >&2
  exit 1
fi

INSTALL_FROM_SOURCE=0
if [[ -f "$SCRIPT_DIR/llama-server-ol9" ]]; then
  cp -f "$SCRIPT_DIR/llama-server-ol9" "$APP_DIR/bin/llama-server"
  chmod +x "$APP_DIR/bin/llama-server"
  if "$APP_DIR/bin/llama-server" --version >/dev/null 2>&1; then
    echo "Installed bundled glibc-2.34 llama-server binary."
    DOWNLOAD_URL=""
  else
    rm -f "$APP_DIR/bin/llama-server"
    DOWNLOAD_URL="retry"
  fi
else
  DOWNLOAD_URL="retry"
fi

if [[ "$DOWNLOAD_URL" == "retry" ]]; then
  DOWNLOAD_URL="$(python3 -c '
import json, sys, urllib.request
pat = sys.argv[1]
req = urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10", headers={"User-Agent": "setup-script"})
for rel in json.loads(urllib.request.urlopen(req, timeout=15).read()):
    for asset in rel.get("assets", []):
        if asset["name"].endswith(pat) and "cuda" not in asset["name"] and "openvino" not in asset["name"]:
            print(asset["browser_download_url"])
            sys.exit(0)
' "$ASSET_PATTERN" || true)"
fi

if [[ -n "$DOWNLOAD_URL" ]]; then
  TMP_LLAMA="$(mktemp -d)"
  curl -fsSL "$DOWNLOAD_URL" -o "$TMP_LLAMA/llama.tar.gz"
  tar -xzf "$TMP_LLAMA/llama.tar.gz" -C "$TMP_LLAMA"
  FOUND_SRV="$(find "$TMP_LLAMA" -name "llama-server" -type f | head -n 1 || true)"
  if [[ -n "$FOUND_SRV" ]]; then
    cp -f "$(dirname "$FOUND_SRV")"/*.so* "$APP_DIR/bin/" 2>/dev/null || true
    cp -f "$FOUND_SRV" "$APP_DIR/bin/llama-server"
    chmod +x "$APP_DIR/bin/llama-server"
    if ! LD_LIBRARY_PATH="$APP_DIR/bin" "$APP_DIR/bin/llama-server" --version >/dev/null 2>&1; then
      echo "[warn] Prebuilt llama-server incompatible with host glibc; falling back to -j1 source build."
      INSTALL_FROM_SOURCE=1
    fi
  else
    INSTALL_FROM_SOURCE=1
  fi
  rm -rf "$TMP_LLAMA"
else
  INSTALL_FROM_SOURCE=1
fi

if [[ "$INSTALL_FROM_SOURCE" -eq 1 ]]; then
  if command -v apt-get >/dev/null 2>&1; then
    apt-get install -y build-essential cmake libcurl4-openssl-dev
  else
    dnf install -y gcc gcc-c++ cmake make libcurl-devel
  fi
  SRC_DIR="$(mktemp -d)"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$SRC_DIR/llama.cpp"
  cmake -B "$SRC_DIR/build" "$SRC_DIR/llama.cpp" -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF
  cmake --build "$SRC_DIR/build" --target llama-server -j1
  cp -f "$SRC_DIR/build/bin/llama-server" "$APP_DIR/bin/llama-server"
  chmod +x "$APP_DIR/bin/llama-server"
  rm -rf "$SRC_DIR"
fi

# Wrap llama-server library lookup cleanly if shared libs were placed in /opt/slovak-ai/bin
if ls "$APP_DIR/bin/"*.so* >/dev/null 2>&1; then
  echo "$APP_DIR/bin" >/etc/ld.so.conf.d/slovak-ai.conf
  ldconfig
fi

echo "[6/7] Installing systemd services and Caddy config..."
cp -f "$SCRIPT_DIR/slovak-llama.service" /etc/systemd/system/slovak-llama.service
cp -f "$SCRIPT_DIR/slovak-gateway.service" /etc/systemd/system/slovak-gateway.service

mkdir -p /etc/caddy/conf.d
cp -f "$SCRIPT_DIR/Caddyfile.snippet" /etc/caddy/conf.d/slovak-ai.caddy
if [[ ! -f /etc/caddy/Caddyfile ]]; then
  echo "import /etc/caddy/conf.d/*.caddy" >/etc/caddy/Caddyfile
elif ! grep -q "conf.d/\*.caddy" /etc/caddy/Caddyfile && ! grep -q "ai.liljohnny.xyz" /etc/caddy/Caddyfile; then
  printf "\nimport /etc/caddy/conf.d/*.caddy\n" >> /etc/caddy/Caddyfile
fi

chown -R slovakai:slovakai "$APP_DIR"
chmod -R g+rwX "$APP_DIR"
chmod 755 "$APP_DIR" "$APP_DIR/web"

if command -v sestatus >/dev/null 2>&1 && sestatus | grep -qi "enabled"; then
  semanage fcontext -a -t httpd_sys_content_t "$APP_DIR/web(/.*)?" 2>/dev/null || true
  restorecon -Rv "$APP_DIR/web" >/dev/null 2>&1 || true
fi

if command -v ufw >/dev/null 2>&1 && ufw status | grep -qi "active"; then
  ufw allow 80/tcp >/dev/null || true
  ufw allow 443/tcp >/dev/null || true
elif command -v firewall-cmd >/dev/null 2>&1 && systemctl is-active --quiet firewalld; then
  firewall-cmd --permanent --add-service=http >/dev/null || true
  firewall-cmd --permanent --add-service=https >/dev/null || true
  firewall-cmd --reload >/dev/null || true
fi

# Oracle Cloud Ubuntu images ship with an iptables REJECT rule blocking ports 80/443
if command -v iptables >/dev/null 2>&1; then
  for port in 80 443; do
    if ! iptables -C INPUT -p tcp --dport "$port" -j ACCEPT >/dev/null 2>&1; then
      iptables -I INPUT 1 -m state --state NEW -p tcp --dport "$port" -j ACCEPT || true
    fi
  done
  if command -v netfilter-persistent >/dev/null 2>&1; then
    netfilter-persistent save >/dev/null 2>&1 || true
  fi
fi

echo "[7/7] Enabling and starting services..."
systemctl daemon-reload
systemctl enable caddy slovak-llama slovak-gateway
systemctl restart caddy
systemctl restart slovak-gateway
if [[ -f "$APP_DIR/model.gguf" ]]; then
  systemctl restart slovak-llama
else
  echo "NOTE: /opt/slovak-ai/model.gguf not uploaded yet; slovak-llama will start after first deploy."
fi

echo "Instance setup complete!"
free -h
