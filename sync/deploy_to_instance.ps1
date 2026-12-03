[CmdletBinding()]
param(
    [switch]$Bootstrap,
    [switch]$SkipModel,
    [switch]$OraclePc,
    [string]$Model = ""
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
$EnvFile = Join-Path $ScriptDir ".env"

if (-not (Test-Path $EnvFile)) {
    throw "Missing $EnvFile. Copy sync/.env.example to sync/.env first."
}

$Cfg = @{}
foreach ($line in Get-Content $EnvFile) {
    $trim = $line.Trim()
    if (-not $trim -or $trim.StartsWith("#")) { continue }
    $idx = $trim.IndexOf("=")
    if ($idx -gt 0) {
        $k = $trim.Substring(0, $idx).Trim()
        $v = $trim.Substring($idx + 1).Trim().Trim('"').Trim("'")
        $Cfg[$k] = $v
    }
}

$OracleHost = $Cfg["ORACLE_HOST"]
$OracleUser = $Cfg["ORACLE_USER"]
$SshKey = $Cfg["SSH_KEY_PATH"]
$SshPort = if ($Cfg["SSH_PORT"]) { $Cfg["SSH_PORT"] } else { "22" }
$RemoteDir = if ($Cfg["REMOTE_DIR"]) { $Cfg["REMOTE_DIR"] } else { "/opt/slovak-ai" }
$TrainSyncToken = if ($Cfg["TRAIN_SYNC_TOKEN"]) { $Cfg["TRAIN_SYNC_TOKEN"] } else { "" }

if (-not $OracleHost -or -not $OracleUser) {
    throw "ORACLE_HOST and ORACLE_USER must be set in sync/.env"
}

if ($SshKey -and $SshKey.StartsWith("~")) {
    $SshKey = Join-Path $env:USERPROFILE $SshKey.Substring(1).TrimStart('\', '/')
}

if (-not $SkipModel -and -not $Model) {
    foreach ($cand in @(
        (Join-Path $ProjectRoot "train\export\slovak-ai-q4_k_m.gguf"),
        (Join-Path $ProjectRoot "train\export\slovak-ai-q8_0.gguf")
    )) {
        if (Test-Path $cand) {
            $Model = $cand
            break
        }
    }
}

$SshTarget = if ($OraclePc) { "oracle-pc" } else { "${OracleUser}@${OracleHost}" }
$SshArgs = if ($OraclePc) { @("-o", "BatchMode=yes", "-o", "ConnectTimeout=45") } else { @("-i", $SshKey, "-p", $SshPort, "-o", "BatchMode=yes", "-o", "ConnectTimeout=45") }
$ScpArgs = if ($OraclePc) { @("-o", "BatchMode=yes") } else { @("-i", $SshKey, "-P", $SshPort, "-o", "BatchMode=yes") }
if ($OraclePc) { $RemoteDir = "/var/oled/slovak-ai" }

Write-Host "[1/5] Verifying SSH connectivity to $SshTarget..."
& ssh @SshArgs $SshTarget "true"
if ($LASTEXITCODE -ne 0) {
    Write-Error "SSH connection failed. For a fresh host (e.g. micron-2), run once interactively to verify its host key:`n  ssh -i `"$SshKey`" -p $SshPort $SshTarget"
    exit 1
}

$StageDir = "/tmp/slovak-ai-stage"
Write-Host "[2/5] Streaming web/ and instance/ to staging ($StageDir)..."
& ssh @SshArgs $SshTarget "rm -rf $StageDir && mkdir -p $StageDir/web $StageDir/server $StageDir/deploy"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

function Push-DirViaTar {
    param([string]$LocalDir, [string]$RemoteDest)
    $TmpTar = [System.IO.Path]::ChangeExtension([System.IO.Path]::GetTempFileName(), ".tar.gz")
    try {
        & tar -czf $TmpTar -C $LocalDir .
        if ($LASTEXITCODE -ne 0) { throw "tar failed for $LocalDir" }
        & scp @ScpArgs $TmpTar "${SshTarget}:/tmp/push_dir.tar.gz"
        if ($LASTEXITCODE -ne 0) { throw "scp failed for $TmpTar" }
        & ssh @SshArgs $SshTarget "tar -xzf /tmp/push_dir.tar.gz -C $RemoteDest && rm -f /tmp/push_dir.tar.gz"
        if ($LASTEXITCODE -ne 0) { throw "remote extract failed for $RemoteDest" }
    } finally {
        Remove-Item -Force -ErrorAction SilentlyContinue $TmpTar
    }
}

Push-DirViaTar (Join-Path $ProjectRoot "web") "$StageDir/web"
Push-DirViaTar (Join-Path $ProjectRoot "instance\server") "$StageDir/server"
Push-DirViaTar (Join-Path $ProjectRoot "instance\deploy") "$StageDir/deploy"

$NeedBootstrap = (& ssh @SshArgs $SshTarget "test -x $RemoteDir/venv/bin/uvicorn && test -x $RemoteDir/bin/llama-server && echo no || echo yes").Trim()
if (-not $OraclePc -and ($Bootstrap -or $NeedBootstrap -eq "yes")) {
    Write-Host "[3/5] Running one-shot instance bootstrap (swap, Caddy, llama-server, systemd)..."
    & ssh @SshArgs $SshTarget "sed -i 's/\r$//' $StageDir/deploy/*.sh $StageDir/deploy/*.service $StageDir/deploy/Caddyfile.snippet && sudo bash $StageDir/deploy/setup_instance.sh"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "[4/5] Syncing app files into $RemoteDir..."
$RemoteSyncCmd = @"
set -e
sed -i 's/\r$//' $StageDir/deploy/*.sh $StageDir/deploy/*.service $StageDir/deploy/Caddyfile.snippet
sudo mkdir -p $RemoteDir/web $RemoteDir/server $RemoteDir/deploy
if command -v rsync >/dev/null 2>&1; then
  sudo rsync -a --delete $StageDir/web/ $RemoteDir/web/
  sudo rsync -a --delete --exclude='__pycache__' $StageDir/server/ $RemoteDir/server/
  sudo rsync -a $StageDir/deploy/ $RemoteDir/deploy/
else
  sudo rm -rf $RemoteDir/web/* $RemoteDir/server/*
  sudo cp -a $StageDir/web/. $RemoteDir/web/
  sudo cp -a $StageDir/server/. $RemoteDir/server/
  sudo cp -a $StageDir/deploy/. $RemoteDir/deploy/
fi
sudo $RemoteDir/venv/bin/pip install -q --no-cache-dir -r $RemoteDir/server/requirements.txt
sudo chown -R slovakai:slovakai $RemoteDir/web $RemoteDir/server $RemoteDir/deploy
sudo mkdir -p $RemoteDir/data
sudo chown -R slovakai:slovakai $RemoteDir/data
sudo chmod 755 $RemoteDir $RemoteDir/web $RemoteDir/data
if command -v restorecon >/dev/null 2>&1; then
  sudo restorecon -Rv $RemoteDir/web >/dev/null 2>&1 || true
fi
rm -rf $StageDir
"@
& ssh @SshArgs $SshTarget ($RemoteSyncCmd -replace "`r`n", "`n")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($TrainSyncToken -or $OraclePc) {
    $EnvLines = @("[Service]")
    if ($TrainSyncToken) { $EnvLines += "Environment=TRAIN_SYNC_TOKEN=$TrainSyncToken" }
    if ($OraclePc) {
        $EnvLines += "Environment=SLOVAK_DATA_DIR=/var/oled/slovak-ai/data"
        $EnvLines += "Environment=HELPER_URL=http://138.3.248.131"
    }
    $EnvConfText = ($EnvLines -join "`n") + "`n"
    $EnvConfB64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($EnvConfText))
    & ssh @SshArgs $SshTarget "sudo mkdir -p /etc/systemd/system/slovak-gateway.service.d && echo '$EnvConfB64' | base64 -d | sudo tee /etc/systemd/system/slovak-gateway.service.d/env.conf >/dev/null && sudo chmod 600 /etc/systemd/system/slovak-gateway.service.d/env.conf"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if (-not $SkipModel -and $Model -and (Test-Path $Model)) {
    Write-Host "[4b/5] Uploading GGUF model ($Model -> $RemoteDir/model.gguf)..."
    & scp @ScpArgs $Model "${SshTarget}:/tmp/model.gguf.tmp"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & ssh @SshArgs $SshTarget "sudo mv /tmp/model.gguf.tmp $RemoteDir/model.gguf && sudo chown slovakai:slovakai $RemoteDir/model.gguf && sudo chmod 644 $RemoteDir/model.gguf"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "[4b/5] Skipping GGUF upload (no model specified or exported yet)."
}

Write-Host "[5/5] Reloading services safely..."
if ($OraclePc) {
    $ReloadCmd = @"
set -e
sed 's|/opt/slovak-ai|/var/oled/slovak-ai|g; s|-t 2|-t 3|g; s|MemoryHigh=260M|MemoryHigh=16G|; s|MemoryMax=300M|MemoryMax=18G\nAllowedCPUs=0-2|' $RemoteDir/deploy/slovak-llama.service | sudo tee /etc/systemd/system/slovak-llama.service >/dev/null
sed 's|/opt/slovak-ai|/var/oled/slovak-ai|g; s|MemoryHigh=120M|MemoryHigh=512M|; s|MemoryMax=150M|MemoryMax=768M\nAllowedCPUs=0-2|' $RemoteDir/deploy/slovak-gateway.service | sudo tee /etc/systemd/system/slovak-gateway.service >/dev/null
sudo mkdir -p $RemoteDir/data/previews
sudo chown -R slovakai:slovakai $RemoteDir/data $RemoteDir/server $RemoteDir/web
sudo chcon -R -t usr_t $RemoteDir/venv $RemoteDir/server 2>/dev/null || true
sudo chcon -R -t bin_t $RemoteDir/bin $RemoteDir/venv/bin 2>/dev/null || true
sudo chcon -R -t httpd_sys_content_t $RemoteDir/web $RemoteDir/data/previews 2>/dev/null || true
sudo systemctl daemon-reload
if [ -f $RemoteDir/model.gguf ]; then
  sudo systemctl enable --now slovak-llama
  sudo systemctl restart slovak-llama
fi
sudo systemctl enable --now slovak-gateway
sudo systemctl restart slovak-gateway
sudo systemctl reload caddy || sudo systemctl restart caddy
for i in `$(seq 1 25); do
  if curl -sf http://127.0.0.1:8080/v1/health; then
    printf '\n'
    exit 0
  fi
  sleep 1
done
echo "Health check failed after 25s" >&2
exit 1
"@
} else {
    $ReloadCmd = @"
set -e
sudo cp -f $RemoteDir/deploy/slovak-llama.service /etc/systemd/system/slovak-llama.service
sudo cp -f $RemoteDir/deploy/slovak-gateway.service /etc/systemd/system/slovak-gateway.service
sudo cp -f $RemoteDir/deploy/Caddyfile.snippet /etc/caddy/conf.d/slovak-ai.caddy
sudo systemctl daemon-reload
if [ -f $RemoteDir/model.gguf ]; then
  sudo systemctl restart slovak-llama
fi
sudo systemctl restart slovak-gateway
sudo systemctl reload caddy || sudo systemctl restart caddy
for i in `$(seq 1 25); do
  if curl -sf http://127.0.0.1:8080/v1/health; then
    printf '\n'
    exit 0
  fi
  sleep 1
done
echo "Health check failed after 25s" >&2
exit 1
"@
}
& ssh @SshArgs $SshTarget ($ReloadCmd -replace "`r`n", "`n")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Deploy finished successfully."
