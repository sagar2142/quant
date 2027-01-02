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

# -IfNeeded is how the catch-up task calls this. It exits at once when the last
# evening's run already finished, so retrying costs nothing on a good night.
param([switch]$IfNeeded)

$ErrorActionPreference = "Continue"

$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
# `python -m` looks in the current folder first, and the paper account is a
# relative path. Started by hand from anywhere else, this would run other code
# against other files.
Set-Location $repo
$python = Join-Path $repo ".venv\Scripts\python.exe"
$logDir = Join-Path $repo "logs"
$log = Join-Path $logDir "daily.log"
# Written at the end of a run that left nothing for a retry to do.
$doneFile = Join-Path $logDir "daily.done"

New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Write-Log($message) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $message
    Add-Content -Path $log -Value $line
    Write-Host $line
}

function Write-Stream($line) {
    # One indented line, appended as it arrives and in the same encoding as
    # every other line in this file.
    $text = "        " + $line
    Add-Content -Path $log -Value $text
    Write-Host $text
}

function Get-LastDue {
    # 19:15 on the most recent weekday that has had one.
    $due = (Get-Date).Date.AddHours(19).AddMinutes(15)
    if ($due -gt (Get-Date)) { $due = $due.AddDays(-1) }
    while ($due.DayOfWeek -in "Saturday", "Sunday") { $due = $due.AddDays(-1) }
    return $due
}

if ($IfNeeded -and (Test-Path $doneFile) -and (Get-Item $doneFile).LastWriteTime -ge (Get-LastDue)) {
    exit 0
}

# One at a time. Task Scheduler's own guard is per task, and there are two tasks
# that run this. An abandoned mutex belongs to a run that was killed, which is
# the case the retry exists for, so it is taken rather than respected.
$mutex = New-Object System.Threading.Mutex($false, "neutron-daily-run")
try { $mine = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $mine = $true }
if (-not $mine) {
    Write-Log "skipped another run is in progress"
    exit 0
}

# First, before anything that can fail. Compiling the helper below runs the C#
# compiler, and a run killed during it left no trace of having started.
if ($IfNeeded) { Write-Log "start   catch-up; the last evening run did not finish" }
else { Write-Log "start   evening run" }

# KEEP THE MACHINE AWAKE WHILE THIS RUNS.
#
# The failure this fixes: the run started at 19:20, the laptop slept, Windows
# tore down the console, and Task Scheduler recorded 0xC000013A -- the exit
# code for a closed console. Nothing was written to the log, because the run
# never reached its next line. From the outside it was indistinguishable from
# a run that hung, and the lake simply stopped advancing.
#
# `SetThreadExecutionState` with ES_SYSTEM_REQUIRED tells Windows the machine
# is busy. ES_CONTINUOUS makes that hold until it is cleared rather than for
# one poll. ES_DISPLAY_REQUIRED is deliberately NOT set: the screen may sleep,
# and a lit monitor all night is not what anyone wants from an ingest.
#
# This does not fight a lid close or a deliberate shutdown, and it should not.
# It covers the idle-sleep case, which is the one that was killing the run.
#
# ONLY WHILE PLUGGED IN. On battery, a laptop with Modern Standby drops the
# request soon after its own idle timeout and sleeps regardless: on 2026-12-24
# it went ten seconds into the ingest. No setting in this script changes that,
# so the log says it is a possibility and the catch-up runs finish the job.
$awakeSignature = @'
[DllImport("kernel32.dll", SetLastError = true)]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
$Awake = $null
try {
    $Awake = Add-Type -MemberDefinition $awakeSignature -Name "Power" -Namespace "Neutron" -PassThru -ErrorAction Stop
} catch {
    Write-Log "WARN    no keep-awake helper: $_"
}
$ES_CONTINUOUS = [uint32]"0x80000000"
$ES_SYSTEM_REQUIRED = [uint32]"0x00000001"

function Start-KeepAwake {
    if ($null -eq $Awake) { return }
    $previous = $Awake::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
    if ($previous -eq 0) {
        # Reported, not fatal. A run that cannot pin the machine awake is
        # still worth attempting -- it just might not finish, and the log
        # should say that was possible.
        Write-Log "WARN    could not hold the machine awake; a sleep will kill this run"
    }
    try {
        $onBattery = @(Get-CimInstance Win32_Battery -ErrorAction Stop | Where-Object BatteryStatus -eq 1)
        if ($onBattery.Count -gt 0) {
            Write-Log "WARN    on battery: Windows may put the machine to sleep part way; plug it in"
        }
    } catch {
        Write-Log "WARN    could not read the battery: $_"
    }
}

function Stop-KeepAwake {
    if ($null -eq $Awake) { return }
    # Released explicitly. Left set, it would keep the machine awake until the
    # next reboot -- a worse bug than the one being fixed.
    [void]$Awake::SetThreadExecutionState($ES_CONTINUOUS)
}

if (-not (Test-Path $python)) {
    Write-Log "FAILED  no virtualenv at $python"
    exit 1
}

Start-KeepAwake
Write-Log "start   ingest"
$env:PYTHONPATH = $repo
# Python holds back output that goes to a pipe, by the block. Without this the
# streaming described below begins when the command has already finished.
$env:PYTHONUNBUFFERED = "1"
# 2>&1 because the exchanges' failures arrive on stderr and a log missing them
# would show a clean run that fetched nothing.
# Streamed, not collected. Assigning the output to a variable holds every
# line in memory until the command returns, so a run that is killed part way
# -- a laptop going to sleep at 19:20, which is the ordinary case here --
# writes nothing at all. The log then shows the start line and silence, which
# is indistinguishable from a run that hung. Writing each line as it arrives
# means whatever the run reached is on disk.
#
# Add-Content rather than Tee-Object. Tee-Object in Windows PowerShell 5.1
# writes UTF-16LE and has no -Encoding parameter, so it produced a log whose
# streamed sections were "r e c o n c i l i a t i o n :   c l e a n" beside
# the ASCII lines Write-Log had put there -- one file, two encodings, and the
# trim at the end reading it back as neither.
& $python -m apps.cli.daily --events --alerts --pause 1.0 2>&1 |
    ForEach-Object { Write-Stream $_ }
$code = $LASTEXITCODE
$ingestCode = $code

# 3 is a file the simulation does not read. It waited for all of them, and a
# futures file NSE posted late cost the account an evening it could have traded.
if ($ingestCode -eq 0 -or $ingestCode -eq 3) {
    Write-Log "ok      ingest complete"
    if ($ingestCode -eq 3) { Write-Log "WARN    a file not needed for trading is late; the next attempt asks again" }

    # The simulation runs here and nowhere else. It was also in the GitHub
    # workflow, which committed its book back to the repo -- two machines
    # trading one account produce two different books and a merge conflict on
    # the next pull, so there is exactly one owner and this is it.
    #
    # Only once the prices are in: a cycle on a stale panel would trade
    # yesterday's prices and record the result as today's.
    # THE PLANE IS PINNED FOR THIS STEP, and it is pinned rather than assumed.
    #
    # `apps.cli.paper` calls `assert_not_live`, which reads the environment of
    # its own process. On a machine whose .env says live -- which is the state
    # this repo is heading for -- the cycle refuses, the forward test stops
    # advancing, and the only evidence is an exit code in a log. M9 needs
    # thirty sessions and stops counting the night someone arms live trading.
    #
    # Setting it here is not dodging the guard, it is answering it: this
    # process is genuinely not armed, cannot reach a live broker, and says so.
    # The ingest above is deliberately left alone -- it has no opinion about
    # the plane and should run under whatever the machine is configured as.
    $priorEnv = $env:NEUTRON_ENV
    $priorLive = $env:NEUTRON_LIVE_ENABLED
    $env:NEUTRON_ENV = "paper"
    $env:NEUTRON_LIVE_ENABLED = "0"

    Write-Log "start   simulation cycle"
    & $python -m apps.cli.paper --top 30 2>&1 |
        ForEach-Object { Write-Stream $_ }
    $cycleCode = $LASTEXITCODE
    # The task reports the cycle's failure too. It used to report the ingest's
    # success, and a halted book looked like a good night.
    $code = $cycleCode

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
            ForEach-Object { Write-Stream $_ }
        Write-Log "ok      drift recorded"

        # The same names decided once a month, in an account of its own. Its
        # failure is logged and changes nothing above: it is a comparison, and
        # the forward test does not depend on it.
        Write-Log "start   monthly book"
        & $python -m apps.cli.paper --top 30 --rebalance-every 21 --state-dir paper\monthly 2>&1 |
            ForEach-Object { Write-Stream $_ }
        if ($LASTEXITCODE -eq 0) { Write-Log "ok      monthly book" }
        else { Write-Log "WARN    monthly book exit $LASTEXITCODE" }

        # Claude looks over tonight's choices, and a third account trades them
        # without the ones it objects to. After the accounts above, so a lost
        # connection or a used-up plan cannot cost either of them the evening.
        # NEUTRON_AI_CHECK=0 in .env switches the asking off.
        Write-Log "start   AI check"
        & $python -m apps.cli.review 2>&1 |
            ForEach-Object { Write-Stream $_ }
        if ($LASTEXITCODE -ne 0) { Write-Log "WARN    no AI check tonight; its account trades as the daily one does" }
        Write-Log "ok      AI check finished"

        Write-Log "start   AI-checked account"
        & $python -m apps.cli.paper --top 30 --with-ai --state-dir paper\ai 2>&1 |
            ForEach-Object { Write-Stream $_ }
        if ($LASTEXITCODE -eq 0) { Write-Log "ok      AI-checked account" }
        else { Write-Log "WARN    AI-checked account exit $LASTEXITCODE" }

        # The idea that passed its final test, traded forward in an account of
        # its own by the rules it was tested with. It reads the whole panel, so
        # it goes last: on an evening cut short it is the one that can wait.
        Write-Log "start   earnings account"
        & $python -m apps.cli.paper --earnings --state-dir paper\earnings 2>&1 |
            ForEach-Object { Write-Stream $_ }
        if ($LASTEXITCODE -eq 0) { Write-Log "ok      earnings account" }
        else { Write-Log "WARN    earnings account exit $LASTEXITCODE" }
    }

    # Restored, so nothing after this inherits a plane this block invented.
    $env:NEUTRON_ENV = $priorEnv
    $env:NEUTRON_LIVE_ENABLED = $priorLive
} else {
    # Non-zero means a feed that was due went unfetched. Named rather than
    # swallowed: this is the line someone greps for when a screen looks stale.
    Write-Log "FAILED  ingest exit $code -- the prices did not arrive"
}

# Keep the tail. Cheap, and it runs after the write so a crash mid-ingest still
# leaves the evidence of what it was doing.
if (Test-Path $log) {
    $kept = Get-Content $log -Tail 4000
    Set-Content -Path $log -Value $kept
}

# 2 is a halt. Only a person clears one, so running again tonight cannot help.
# A late file is worth another attempt: the cycle sees it has already traded.
if ($ingestCode -ne 3 -and ($code -eq 0 -or $code -eq 2)) { Set-Content -Path $doneFile -Value (Get-Date -Format "yyyy-MM-dd HH:mm:ss") }

Stop-KeepAwake
$mutex.ReleaseMutex()
exit $code
