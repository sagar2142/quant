# Did the evening run happen? -- MASTER_PLAN 12.7.
#
# Separate from daily_task.ps1 because a job cannot report that it did not run.
# Installed beside it by `ops\deploy\install_daily_task.ps1`.
#
# It interrupts only when something is overdue. A desktop notice rather than a
# line in a log, because the log is exactly what nobody was reading on the
# nights that were missed.

$ErrorActionPreference = "Continue"

$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
# `python -m` looks in the current folder first, and the paper account is a
# relative path. Started by hand from anywhere else, this would run other code
# against other files.
Set-Location $repo
$python = Join-Path $repo ".venv\Scripts\python.exe"
$logDir = Join-Path $repo "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$env:PYTHONPATH = $repo
if (Test-Path $python) {
    $said = (& $python -m apps.cli.heartbeat 2>&1 | ForEach-Object { "$_" }) -join "`n"
    $code = $LASTEXITCODE
} else {
    $said = "no virtualenv at $python"
    $code = 1
}

$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path (Join-Path $logDir "heartbeat.log") -Value "$stamp  exit $code  $($said -replace "`n", ' | ')"
if ($code -eq 0) { exit 0 }

# The last lines: a traceback ends with the part worth reading.
$body = (($said -split "`n") | Select-Object -Last 4) -join "`n"
try {
    [void][Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime]
    $toast = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent(
        [Windows.UI.Notifications.ToastTemplateType]::ToastText02)
    $text = $toast.GetElementsByTagName("text")
    [void]$text.Item(0).AppendChild($toast.CreateTextNode("Neutron: the evening run is behind"))
    [void]$text.Item(1).AppendChild($toast.CreateTextNode($body))
    # PowerShell's own registered id. An unregistered one is dropped silently.
    $app = "{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
    [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show(
        [Windows.UI.Notifications.ToastNotification]::new($toast))
} catch {
    Add-Content -Path (Join-Path $logDir "heartbeat.log") -Value "$stamp  the notice could not be shown: $_"
}
exit $code
