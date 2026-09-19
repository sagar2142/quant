# The nightly ingest, as Windows Task Scheduler runs it -- MASTER_PLAN 13.4.
#
# Install with `ops\deploy\install_daily_task.ps1`. Run it by hand any time --
# it is the same command the scheduler uses, so testing it tests the real thing.
#
# WHY A SCRIPT RATHER THAN A SCHTASKS ONE-LINER. A scheduled task that fails
# silently is the failure this system keeps finding: the GitHub workflow was
# scheduled for fifteen days and produced nothing, and nothing anywhere said so.
# The one-liner has no log, so the only evidence of a failed run is a lake that
# quietly stops advancing. This appends every run to a file with its exit code,
# which makes "did it run last night?" a question with an answer.
#
# The log is trimmed rather than rotated. It gains a handful of lines a day and
# nobody is going to configure logrotate for it, so it keeps the last few
# thousand and forgets the rest.

$ErrorActionPreference = "Continue"

$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$python = Join-Path $repo ".venv\Scripts\python.exe"
$logDir = Join-Path $repo "logs"
$log = Join-Path $logDir "daily.log"

New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Write-Log($message) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $message
    Add-Content -Path $log -Value $line
    Write-Host $line
}

if (-not (Test-Path $python)) {
    Write-Log "FAILED  no virtualenv at $python"
    exit 1
}

Write-Log "start   ingest"
$env:PYTHONPATH = $repo
# 2>&1 because the exchanges' failures arrive on stderr and a log missing them
# would show a clean run that fetched nothing.
# Streamed, not collected. Assigning the output to a variable holds every
# line in memory until the command returns, so a run that is killed part way
# -- a laptop going to sleep at 19:20, which is the ordinary case here --
# writes nothing at all. The log then shows the start line and silence, which
# is indistinguishable from a run that hung. Tee-Object appends each line as
# it arrives, so whatever the run reached is on disk.
& $python -m apps.cli.daily --events --alerts --pause 1.0 2>&1 |
    ForEach-Object { "        " + $_ } | Tee-Object -FilePath $log -Append | Out-Null
$code = $LASTEXITCODE

if ($code -eq 0) {
    Write-Log "ok      ingest complete"

    # The simulation runs here and nowhere else. It was also in the GitHub
    # workflow, which committed its book back to the repo -- two machines
    # trading one account produce two different books and a merge conflict on
    # the next pull, so there is exactly one owner and this is it.
    #
    # Only after a clean ingest: a cycle on a stale panel would trade
    # yesterday's prices and record the result as today's.
    Write-Log "start   simulation cycle"
    & $python -m apps.cli.paper --top 30 2>&1 |
        ForEach-Object { "        " + $_ } | Tee-Object -FilePath $log -Append | Out-Null
    $cycleCode = $LASTEXITCODE

    if ($cycleCode -eq 2) {
        # A reconciliation halt. It survives restarts and only a human clears
        # it, so every later run will keep reporting this until someone does.
        Write-Log "HALTED  reconciliation break -- investigate, then: python -m apps.cli.paper --clear-halt"
    } elseif ($cycleCode -ne 0) {
        Write-Log "FAILED  cycle exit $cycleCode"
    } else {
        Write-Log "ok      cycle complete"

        # The drift measurement, appended to the same log as the cycle that
        # produced it. It is the metric M9 turns on (35), and a number nobody
        # looks at until the gate is due is a number nobody can explain when
        # it is. Recorded every night so the series exists rather than a
        # single reading taken at the end.
        #
        # Not gated on being measurable: "6 of 10 sessions" is the honest
        # state of a run in progress and belongs in the log too.
        Write-Log "start   drift vs backtest"
        & $python -m apps.cli.drift --top 30 2>&1 |
            ForEach-Object { "        " + $_ } | Tee-Object -FilePath $log -Append | Out-Null
        Write-Log "ok      drift recorded"
    }
} else {
    # Non-zero means a feed that was due went unfetched. Named rather than
    # swallowed: this is the line someone greps for when a screen looks stale.
    Write-Log "FAILED  ingest exit $code -- a due feed went unfetched"
}

# Keep the tail. Cheap, and it runs after the write so a crash mid-ingest still
# leaves the evidence of what it was doing.
if (Test-Path $log) {
    $kept = Get-Content $log -Tail 4000
    Set-Content -Path $log -Value $kept
}

exit $code
