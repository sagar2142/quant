# Both dev servers, each reloading on its own changes (MASTER_PLAN §13.6, §13.7).
#
#     .\dev.ps1              # API + console
#     .\dev.ps1 -ApiOnly     # API alone, for CLI or endpoint work
#     .\dev.ps1 -Port 8010   # when something else holds 8000
#
# WHY A SCRIPT. Starting this by hand is two terminals, two working directories
# and two environment variables that must agree — and when they disagree the
# console loads normally and shows nothing, because the proxy is pointing at a
# port with no API behind it. That failure looks like a data problem and is not.
#
# WHAT RELOADS. Uvicorn watches the Python packages and restarts the process on
# a change; Vite already hot-reloads the console and needs no help. The watch
# list is explicit rather than the whole tree: `lake/` holds hundreds of Parquet
# files that a running ingest rewrites, and watching it would restart the API
# mid-request every evening.
#
# BINDING. 127.0.0.1 for both, never 0.0.0.0 (§13.7). This surface carries order
# entry and a kill switch; remote access is Tailscale's job.
#
# The API runs in a second window rather than the background, because a reload
# loop that fails to start prints its traceback once and then sits silent — and
# a hidden process cannot be read.

param(
    [int]$Port = 0,
    [switch]$ApiOnly,
    [switch]$WebOnly,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "No virtualenv at .venv — run: python -m venv .venv; .\.venv\Scripts\pip install -e '.[dev]'" -ForegroundColor Red
    exit 1
}

# The port is one value shared by two processes. Resolved once here so the
# console's proxy and the API can never be told different numbers.
if ($Port -eq 0) {
    $Port = if ($env:NEUTRON_API_PORT) { [int]$env:NEUTRON_API_PORT } else { 8000 }
}
$env:NEUTRON_API_PORT = "$Port"

# ORPHANED WORKERS. uvicorn --reload runs a parent that watches files and a
# child that serves them. Kill the parent alone -- a closed window, a Ctrl-C
# that only reached one of them -- and the child keeps the socket and stops
# reloading. It then serves whatever the code said when it started, for days,
# while every edit appears to do nothing. That has cost this project real
# hours, twice, and the second time the child was three days old.
#
# The socket's owner is reported as a pid with no process behind it in that
# state, so naming the owner is not enough: the workers are found by command
# line and named too.
function Get-UvicornProcesses {
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match 'uvicorn|spawn_main' }
}

$busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($busy -and -not $WebOnly) {
    $ownerPid = $busy[0].OwningProcess
    $owner = (Get-Process -Id $ownerPid -ErrorAction SilentlyContinue).ProcessName
    $workers = @(Get-UvicornProcesses)

    if ($Force) {
        foreach ($w in $workers) {
            Write-Host "  stopping uvicorn pid $($w.ProcessId)" -ForegroundColor Yellow
            Stop-Process -Id $w.ProcessId -Force -ErrorAction SilentlyContinue
        }
        if ($owner) { Stop-Process -Id $ownerPid -Force -ErrorAction SilentlyContinue }
        Start-Sleep -Seconds 2
        $busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    }

    if ($busy) {
        if ($owner) {
            Write-Host "Port $Port is held by $owner (pid $ownerPid)." -ForegroundColor Red
        } else {
            # The giveaway for an orphan: a listening socket whose owner has
            # already exited.
            Write-Host "Port $Port is held by pid $ownerPid, which no longer exists." -ForegroundColor Red
            Write-Host "That is an orphaned worker: it is still serving, and it stopped reloading." -ForegroundColor Red
        }
        foreach ($w in @(Get-UvicornProcesses)) {
            Write-Host "  uvicorn pid $($w.ProcessId), started $($w.CreationDate)" -ForegroundColor DarkGray
        }
        Write-Host ""
        Write-Host "Clear it and start:  .\dev.ps1 -Force" -ForegroundColor Cyan
        Write-Host "Or use another port: .\dev.ps1 -Port 8010" -ForegroundColor DarkGray
        exit 1
    }
}

Write-Host ""
Write-Host "  API      http://127.0.0.1:$Port" -ForegroundColor Cyan
Write-Host "  Console  http://127.0.0.1:5173" -ForegroundColor Cyan
# The API and the console's proxy both read the token from .env, so that is
# where to look. Checking the shell alone reported a configured token as unset.
$tokenInFile = (Test-Path ".env") -and
    (Select-String -Path ".env" -Pattern '^\s*NEUTRON_API_TOKEN\s*=\s*\S' -Quiet)
if (-not $env:NEUTRON_API_TOKEN -and -not $tokenInFile) {
    Write-Host "  NEUTRON_API_TOKEN unset — reads work, stopping trading and sending orders do not" -ForegroundColor DarkGray
}
Write-Host ""

# Only the source packages. `lake/`, `paper/` and `.venv/` are excluded by
# omission: a reload triggered by an ingest writing Parquet would restart the
# API in the middle of serving the screen you are looking at.
$watch = @("core", "data", "quant", "engine", "trading", "ops", "ai", "apps/api", "apps/cli")
$reloadArgs = $watch | ForEach-Object { "--reload-dir", $_ }

if (-not $WebOnly) {
    $api = {
        param($py, $port, $reloadArgs)
        & $py -m uvicorn apps.api.main:app --host 127.0.0.1 --port $port --reload @reloadArgs
    }
    if ($ApiOnly) {
        & $api.Invoke($py, $Port, $reloadArgs)
        exit $LASTEXITCODE
    }
    Start-Process powershell -ArgumentList @(
        "-NoExit", "-Command",
        "& '$py' -m uvicorn apps.api.main:app --host 127.0.0.1 --port $Port --reload $($reloadArgs -join ' ')"
    )
    Write-Host "API started in a second window. Close it to stop the API." -ForegroundColor DarkGray
}

if (-not $ApiOnly) {
    Push-Location .\apps\web
    try {
        if (-not (Test-Path node_modules)) {
            Write-Host "Installing console dependencies..." -ForegroundColor DarkGray
            npm install --no-fund --no-audit
        }
        npm run dev
    } finally {
        Pop-Location
    }
}
