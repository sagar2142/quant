# Register the nightly ingest with Windows Task Scheduler -- MASTER_PLAN 13.4.
#
#     powershell -ExecutionPolicy Bypass -File ops\deploy\install_daily_task.ps1
#     powershell -ExecutionPolicy Bypass -File ops\deploy\install_daily_task.ps1 -Remove
#
# TIMING. NSE closes 15:30 IST and the bhavcopy publishes about two and a half
# hours later, so 19:15 IST leaves roughly forty-five minutes of slack. IST has
# no daylight saving, so this time is stable year-round -- unlike the GitHub
# workflow, which has to be expressed in UTC because cron there has no
# timezone.
#
# WEEKDAYS ONLY, AND HOLIDAYS ARE NOT HANDLED. The exchange calendar is not
# something Task Scheduler knows, so this fires on Diwali too. That is
# deliberate: the ingest's planner already treats an unpublished session as a
# no-op rather than a failure, so a holiday run costs one request and writes
# nothing. Encoding the holiday calendar in two places is how the two
# eventually disagree.
#
# MISSED RUNS. `StartWhenAvailable` catches the ordinary case of a laptop that
# was shut at 19:15 -- the task runs when the machine next wakes. The machine is
# not woken deliberately: a laptop that starts fetching bhavcopies at quarter
# past seven while shut in a bag is worse behaviour than a lake that catches up
# an hour later, and the planner fetches whatever is missing either way.
#
# THREE TASKS. `neutron-daily` is the evening run. `neutron-catchup` calls the
# same script at 20:30, 22:00 and 08:30 and exits at once when the evening run
# finished; Task Scheduler's own "restart on failure" covers a task that would
# not start, not one that ran and failed. `neutron-heartbeat` asks at 09:30 and
# 22:45 whether anything is overdue and says so on the desktop if it is: the
# evening run cannot report that it did not happen.
#
# Pass -Wake on a machine that stays put. It sets WakeToRun, which brings the
# box out of sleep at 19:15 rather than waiting for someone to open it. It does
# nothing for a machine that is shut down or hibernated, and nothing for a
# laptop in a bag except drain it, which is why it is opt-in.
#
# KILLED RUNS are a different failure and are fixed in daily_task.ps1, not
# here. A run that had started was being torn down when the machine slept --
# exit 0xC000013A, no log line, indistinguishable from a hang. The script now
# holds the system awake for its own duration. Waking the machine would not
# have helped that: it was already awake when it started.

param([switch]$Remove, [switch]$Wake)

$ErrorActionPreference = "Stop"
$names = "neutron-daily", "neutron-catchup", "neutron-heartbeat"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$script = Join-Path $repo "ops\deploy\daily_task.ps1"
$heartbeat = Join-Path $repo "ops\deploy\heartbeat_task.ps1"

if ($Remove) {
    foreach ($name in $names) {
        if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) {
            Unregister-ScheduledTask -TaskName $name -Confirm:$false
            Write-Host "removed scheduled task '$name'" -ForegroundColor Yellow
        } else {
            Write-Host "no scheduled task named '$name'" -ForegroundColor DarkGray
        }
    }
    exit 0
}

foreach ($needed in $script, $heartbeat) {
    if (-not (Test-Path $needed)) { throw "missing $needed" }
}

function New-Action($file, $more = "") {
    New-ScheduledTaskAction -Execute "powershell.exe" -WorkingDirectory $repo `
        -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$file`" $more".Trim()
}

$weekdays = "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"
# The morning after a weekday evening, so Friday's is caught on Saturday.
$mornings = "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"
function New-Trigger($days, $at) { New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At $at }

# No `-RunOnlyIfNetworkAvailable`: the check is for a *configured* network, not
# a reachable exchange, so it blocks on a VPN quirk while letting a genuinely
# offline run through. The ingest reports its own failure, which is the honest
# place for it.
# Battery settings are the ones that matter on a laptop, and both default the
# wrong way for this: Task Scheduler will not START a task on battery, and will
# KILL a running one the moment the charger comes out. Either way the run is
# skipped and nothing says so -- the lake simply stops advancing. An ingest is
# a minute of network, not a render farm.
$settingsArgs = @{
    StartWhenAvailable        = $true
    DontStopOnIdleEnd         = $true
    AllowStartIfOnBatteries   = $true
    DontStopIfGoingOnBatteries = $true
    ExecutionTimeLimit        = (New-TimeSpan -Hours 2)
    MultipleInstances         = "IgnoreNew"
}
if ($Wake) { $settingsArgs["WakeToRun"] = $true }
$settings = New-ScheduledTaskSettingsSet @settingsArgs

Register-ScheduledTask -TaskName "neutron-daily" -Settings $settings -Force `
    -Action (New-Action $script) -Trigger (New-Trigger $weekdays "19:15") `
    -Description "Neutron: fetch every feed's missing sessions" | Out-Null
Register-ScheduledTask -TaskName "neutron-catchup" -Settings $settings -Force `
    -Action (New-Action $script "-IfNeeded") `
    -Trigger (New-Trigger $weekdays "20:30"), (New-Trigger $weekdays "22:00"), (New-Trigger $mornings "08:30") `
    -Description "Neutron: run the evening job again if it did not finish" | Out-Null

# Never wakes the machine: there is nobody to read the notice.
$settingsArgs.Remove("WakeToRun")
$quiet = New-ScheduledTaskSettingsSet @settingsArgs
Register-ScheduledTask -TaskName "neutron-heartbeat" -Settings $quiet -Force `
    -Action (New-Action $heartbeat) `
    -Trigger (New-Trigger $mornings "09:30"), (New-Trigger $weekdays "22:45") `
    -Description "Neutron: say so if the evening job is overdue" | Out-Null

Write-Host ""
Write-Host "  registered 'neutron-daily' -- weekdays 19:15 IST" -ForegroundColor Green
Write-Host "  registered 'neutron-catchup' -- 20:30, 22:00 and 08:30, only if needed" -ForegroundColor Green
Write-Host "  registered 'neutron-heartbeat' -- 09:30 and 22:45, speaks only if overdue" -ForegroundColor Green
Write-Host "  runs on battery, and is not stopped by unplugging"
if ($Wake) {
    Write-Host "  asks Windows to wake the machine at 19:15 (-Wake)"
    # Windows has its own switch over the task's, and on a laptop it can be
    # off. The task then asks and nothing happens, silently.
    $timers = powercfg /q SCHEME_CURRENT SUB_SLEEP RTCWAKE | Select-String "Power Setting Index: 0x0+$"
    if (@($timers).Count -gt 0) {
        Write-Host "  BUT Windows has wake timers turned off, so it will stay asleep." -ForegroundColor Yellow
        Write-Host "  Allow them under Power Options > Sleep > Allow wake timers," -ForegroundColor Yellow
        Write-Host "  or leave it plugged in with the lid open." -ForegroundColor Yellow
    }
} else {
    Write-Host "  does not wake the machine; a missed run starts when it next wakes"
    Write-Host "  pass -Wake for a machine that sleeps but stays plugged in"
}
Write-Host "  a run that has started holds the machine awake while it is plugged in"
Write-Host "  log:    $(Join-Path $repo 'logs\daily.log')"
Write-Host "  run it: Start-ScheduledTask -TaskName neutron-daily"
Write-Host "  remove: ops\deploy\install_daily_task.ps1 -Remove"
Write-Host ""
