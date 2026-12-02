[CmdletBinding()]
param(
    [switch]$InstallSchedule,
    [string]$ScheduleTime = "03:00",
    [int]$KeepSnapshots = 14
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
$LocalBackupDir = if ($Cfg["LOCAL_BACKUP_DIR"]) { $Cfg["LOCAL_BACKUP_DIR"] } else { "./backups" }

if (-not [System.IO.Path]::IsPathRooted($LocalBackupDir)) {
    $LocalBackupDir = Join-Path $ProjectRoot ($LocalBackupDir -replace '^\.[\\/]+', '')
}
$LocalBackupDir = [System.IO.Path]::GetFullPath($LocalBackupDir)

if ($InstallSchedule) {
    $TaskName = "SlovakAI-Oracle-Backup"
    $ScriptPath = $MyInvocation.MyCommand.Path
    $Action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$ScriptPath`""
    $Trigger = New-ScheduledTaskTrigger -Daily -At $ScheduleTime
    $Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Description "Daily rsync safety backup of Slovak AI Oracle Micro instance" -Force | Out-Null
    Write-Host "Registered Windows Scheduled Task '$TaskName' daily at $ScheduleTime -> $LocalBackupDir"
    exit 0
}

if ($SshKey -and $SshKey.StartsWith("~")) {
    $SshKey = Join-Path $env:USERPROFILE $SshKey.Substring(1).TrimStart('\', '/')
}
if (-not (Test-Path $SshKey)) {
    throw "SSH key not found at: $SshKey"
}

$SshTarget = "${OracleUser}@${OracleHost}"
$SshArgs = @("-i", $SshKey, "-p", $SshPort, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10")

Write-Host "[1/4] Verifying SSH connectivity to $SshTarget..."
& ssh @SshArgs $SshTarget "true"
if ($LASTEXITCODE -ne 0) {
    Write-Error "SSH connection failed. Accept host key once interactively: ssh -i `"$SshKey`" -p $SshPort $SshTarget"
    exit 1
}

$Timestamp = Get-Date -Format "yyyy-MM-dd_HHmmss"
$LatestDir = Join-Path $LocalBackupDir "latest"
$SnapDir = Join-Path $LocalBackupDir "snapshots\$Timestamp"
New-Item -ItemType Directory -Force -Path $LatestDir, (Join-Path $LocalBackupDir "snapshots") | Out-Null

$MetaTmp = "/tmp/slovak-backup-meta"
Write-Host "[2/4] Capturing logs, systemd units, and configs on $OracleHost..."
$PrepCmd = @"
set -e
rm -rf $MetaTmp
mkdir -p $MetaTmp/systemd $MetaTmp/logs $MetaTmp/configs
sudo journalctl -u slovak-llama -u slovak-gateway -u caddy -n 3000 --no-pager > $MetaTmp/logs/journal_slovak_ai.log 2>&1 || true
sudo cp -f /etc/systemd/system/slovak-*.service $MetaTmp/systemd/ 2>/dev/null || true
sudo cp -f /etc/systemd/system/caddy.service $MetaTmp/systemd/ 2>/dev/null || true
sudo cp -f /etc/sysctl.d/99-slovak-ai.conf $MetaTmp/configs/ 2>/dev/null || true
sudo cp -f /etc/fstab $MetaTmp/configs/fstab 2>/dev/null || true
cp -f /etc/os-release $MetaTmp/configs/os-release 2>/dev/null || true
sudo systemctl status slovak-llama slovak-gateway caddy --no-pager > $MetaTmp/configs/systemctl_status.txt 2>&1 || true
if sudo test -d /var/log/caddy; then
  sudo cp -r /var/log/caddy $MetaTmp/logs/caddy 2>/dev/null || true
fi
sudo chown -R ${OracleUser}:${OracleUser} $MetaTmp
"@
& ssh @SshArgs $SshTarget ($PrepCmd -replace "`r`n", "`n")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$HasNativeRsync = [bool](Get-Command rsync -ErrorAction SilentlyContinue)
$HasWsl = [bool](Get-Command wsl -ErrorAction SilentlyContinue)
$WslHasRsync = $false
if (-not $HasNativeRsync -and $HasWsl) {
    $null = & wsl -e which rsync 2>$null
    $WslHasRsync = ($LASTEXITCODE -eq 0)
}

Write-Host "[3/4] Pulling safety mirror into $LatestDir..."
$SubDirs = @("opt_slovak-ai", "etc_caddy", "systemd", "logs", "configs")
foreach ($d in $SubDirs) {
    New-Item -ItemType Directory -Force -Path (Join-Path $LatestDir $d) | Out-Null
}

if ($HasNativeRsync) {
    $Rsh = "ssh -i `"$SshKey`" -p $SshPort -o BatchMode=yes -o ConnectTimeout=10"
    & rsync -az --delete --rsync-path="sudo rsync" -e $Rsh --exclude="__pycache__" --exclude="*.tmp" "${SshTarget}:${RemoteDir}/" (Join-Path $LatestDir "opt_slovak-ai")
    & rsync -az --delete --rsync-path="sudo rsync" -e $Rsh "${SshTarget}:/etc/caddy/" (Join-Path $LatestDir "etc_caddy")
    & rsync -az --delete -e $Rsh "${SshTarget}:${MetaTmp}/systemd/" (Join-Path $LatestDir "systemd")
    & rsync -az --delete -e $Rsh "${SshTarget}:${MetaTmp}/configs/" (Join-Path $LatestDir "configs")
    & rsync -az -e $Rsh "${SshTarget}:${MetaTmp}/logs/" (Join-Path $LatestDir "logs")
} elseif ($WslHasRsync) {
    $WslLatest = (& wsl -e wslpath -a $LatestDir).Trim()
    $WslKeySrc = (& wsl -e wslpath -a $SshKey).Trim()
    $KnownHosts = Join-Path $env:USERPROFILE ".ssh\known_hosts"
    $WslKnownHosts = if (Test-Path $KnownHosts) { (& wsl -e wslpath -a $KnownHosts).Trim() } else { "$HOME/.ssh/known_hosts" }

    $WslCmd = @"
set -e
TMP_KEY=`$(mktemp)
trap 'rm -f "`$TMP_KEY"' EXIT
cp "$WslKeySrc" "`$TMP_KEY"
chmod 600 "`$TMP_KEY"
RSH="ssh -i `$TMP_KEY -p $SshPort -o BatchMode=yes -o ConnectTimeout=10 -o UserKnownHostsFile=$WslKnownHosts"
rsync -az --delete --rsync-path="sudo rsync" -e "`$RSH" --exclude='__pycache__' --exclude='*.tmp' "${SshTarget}:${RemoteDir}/" "$WslLatest/opt_slovak-ai/"
rsync -az --delete --rsync-path="sudo rsync" -e "`$RSH" "${SshTarget}:/etc/caddy/" "$WslLatest/etc_caddy/"
rsync -az --delete -e "`$RSH" "${SshTarget}:${MetaTmp}/systemd/" "$WslLatest/systemd/"
rsync -az --delete -e "`$RSH" "${SshTarget}:${MetaTmp}/configs/" "$WslLatest/configs/"
rsync -az -e "`$RSH" "${SshTarget}:${MetaTmp}/logs/" "$WslLatest/logs/"
"@
    & wsl -e bash -lc ($WslCmd -replace "`r`n", "`n")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "  (rsync not found; using tar-over-SSH mirror fallback)"
    $TmpBundle = [System.IO.Path]::ChangeExtension([System.IO.Path]::GetTempFileName(), ".tar.gz")
    try {
        $TarCmd = "sudo tar -czf /tmp/slovak_backup.tar.gz --exclude='__pycache__' --exclude='*.tmp' -C / opt/slovak-ai etc/caddy && sudo chown ${OracleUser}:${OracleUser} /tmp/slovak_backup.tar.gz"
        & ssh @SshArgs $SshTarget $TarCmd
        & scp -i $SshKey -P $SshPort -o BatchMode=yes "${SshTarget}:/tmp/slovak_backup.tar.gz" $TmpBundle
        & tar -xzf $TmpBundle -C $LatestDir
    } finally {
        Remove-Item -Force -ErrorAction SilentlyContinue $TmpBundle
    }
}

& ssh @SshArgs $SshTarget "rm -rf $MetaTmp /tmp/slovak_backup.tar.gz" 2>$null

Write-Host "[4/4] Writing timestamped snapshot -> $SnapDir..."
New-Item -ItemType Directory -Force -Path $SnapDir | Out-Null
& robocopy $LatestDir $SnapDir /MIR /NFL /NDL /NJH /NJS /NC /NS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy snapshot failed with code $LASTEXITCODE" }
$global:LASTEXITCODE = 0

$OldSnaps = Get-ChildItem -Path (Join-Path $LocalBackupDir "snapshots") -Directory | Sort-Object Name -Descending | Select-Object -Skip $KeepSnapshots
foreach ($old in $OldSnaps) {
    Remove-Item -Recurse -Force $old.FullName
}

Write-Host "Backup complete:"
Write-Host "  latest   : $LatestDir"
Write-Host "  snapshot : $SnapDir"
