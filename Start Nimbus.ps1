# Start Nimbus — the whole assistant, one double-click.
#
# This exists because the honest failure state was doing its job too well: the window
# opened, could not reach the assistant, and said "Nimbus isn't running" — which was
# true, and useless, because nothing said HOW to run it. A proper application has one
# entry point. This is it:
#
#   1. starts the assistant (voice loop + HUD data server) in its own console
#   2. waits until the data server actually answers — not a fixed sleep; model
#      loading takes a variable number of seconds and a guess is either slow or wrong
#   3. opens the mind-graph window (the built app if present, dev mode otherwise)
#
# Stop everything: say "bye Nimbus", or close the Nimbus console.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

# 1 · the assistant, in its own visible console (you talk to this; it talks back)
$live = Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
        Where-Object { $_.CommandLine -match "nimbus_live" }
if ($live) {
    Write-Host "Nimbus is already running (pid $($live[0].ProcessId))."
} else {
    Write-Host "Starting Nimbus..."
    Start-Process pwsh -ArgumentList @(
        "-NoExit", "-Command",
        "Set-Location '$root'; uv run python nimbus_live.py"
    ) -WindowStyle Minimized
}

# 2 · wait for the data server — the port file names whichever port it actually took
$port = 8787
$deadline = (Get-Date).AddSeconds(90)
Write-Host -NoNewline "Waiting for the brain to come up"
while ((Get-Date) -lt $deadline) {
    if (Test-Path "$root\data\hud_port") {
        $port = [int](Get-Content "$root\data\hud_port" -Raw).Trim()
    }
    try {
        $null = Invoke-RestMethod "http://127.0.0.1:$port/state" -TimeoutSec 2
        Write-Host "  up on $port."
        break
    } catch { Write-Host -NoNewline "."; Start-Sleep -Seconds 2 }
}

# 3 · the window: prefer the built app; fall back to dev mode
$exe = Join-Path $root "hud\src-tauri\target\release\Nimbus HUD.exe"
if (Test-Path $exe) {
    Start-Process $exe
    Write-Host "Mind-graph open. Say `"hey Nimbus`" — or `"go to sleep`" when you're done."
} else {
    Write-Host "No built window yet - starting dev mode (first run compiles, takes a minute)..."
    Set-Location "$root\hud"
    npm run tauri dev
}
