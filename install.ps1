# Install, update or remove Nimbus. No administrator rights needed.
#
# People double-click "Install Nimbus.cmd", which runs this. There is deliberately no
# "paste this line into PowerShell" install: that is how the ClickFix scam works, and
# Microsoft Defender blocks it on sight (found 2026-12-24, by being blocked).
#
# Everything goes in ONE folder, %LOCALAPPDATA%\Programs\Nimbus unless you choose another.
# Outside it there are only shortcuts, one PATH entry, and the line in Windows Settings >
# Apps. Removing Nimbus takes those away too.
#
# Written for Windows PowerShell 5.1, which is what every Windows PC has. Keep it ASCII.
param(
    [string]$Dir = $env:NIMBUS_DIR,
    [string]$Source,          # a zip or folder to install from
    [switch]$NoLaunch,        # ask nothing, open nothing
    [switch]$NoSystem,        # touch nothing outside the folder (tests)
    [switch]$Uninstall,
    [switch]$DeleteMyData     # with -Uninstall: also notes, memory, history and keys
)
$ErrorActionPreference = 'Stop'
# Started from PowerShell 7, 5.1 inherits its module folders and then cannot find even
# Get-FileHash. Only the modules that came with this PowerShell are needed here.
$env:PSModulePath = Join-Path $PSHOME 'Modules'
$ProgressPreference = 'SilentlyContinue'      # the 5.1 progress bar makes downloads crawl
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072

$Repo = 'vaishak-v-nair/Nimbus'
$UvVersion = '0.12.13'
$AppKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Nimbus'
if (-not $Dir) { $Dir = Join-Path $env:LOCALAPPDATA 'Programs\Nimbus' }
$Dir = [IO.Path]::GetFullPath($Dir).TrimEnd('\')
$App = Join-Path $Dir 'app'
$Cmd = Join-Path $Dir 'cmd'
$Mark = Join-Path $App '.installed.json'
$Menu = Join-Path ([Environment]::GetFolderPath('Programs')) 'Nimbus'
$Mine = '.env', 'data', 'brain', 'config', 'voices', 'recordings'      # the person's own

function Say([string]$text) { Write-Host "  $text" }

function Set-UserPath([bool]$present) {
    # Through the registry, unexpanded: [Environment]::SetEnvironmentVariable would turn
    # every %VARIABLE% already in this person's PATH into today's value, for good.
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    $old = [string]$key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
    $parts = @($old -split ';' | Where-Object { $_ -and $_.TrimEnd('\') -ne $Cmd })
    if ($present) { $parts += $Cmd }
    $new = $parts -join ';'
    if ($new -ne $old.TrimEnd(';')) {
        $key.SetValue('Path', $new, 'ExpandString')
        # Changing any variable this way tells open programs to read them again.
        [Environment]::SetEnvironmentVariable('NIMBUS_REFRESH', $null, 'User')
    }
    $key.Close()
}

function Invoke-Nimbus([string[]]$words) {
    $py = Join-Path $App '.venv\Scripts\python.exe'
    if ((Test-Path $py) -and (Test-Path (Join-Path $App 'nimbus\cli.py'))) {
        Push-Location $App
        try { & $py -m nimbus @words | ForEach-Object { Say "$_" } }
        catch { Say "nimbus $words did not finish: $_" }
        finally { Pop-Location }
    }
}

function Read-Mark {
    $files = @{}
    if (Test-Path $Mark) {
        (Get-Content $Mark -Raw | ConvertFrom-Json).files.PSObject.Properties |
            ForEach-Object { $files[$_.Name] = $_.Value }
    }
    $files
}

function Get-Hash([string]$path) { (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash }

# ---------------------------------------------------------------- remove
if ($Uninstall) {
    if (-not (Test-Path $Mark)) { throw "Nimbus is not installed in $Dir" }
    Write-Host "`nRemoving Nimbus from $Dir`n"
    $wipe = [bool]$DeleteMyData
    if (-not $wipe -and -not $NoLaunch) {
        $a = Read-Host '  Also delete your notes, memory, history and keys? This cannot be undone. [y/N]'
        $wipe = $a -match '^(y|yes)$'
    }
    Invoke-Nimbus 'stop'
    if (-not $NoSystem) {
        Invoke-Nimbus 'autostart', 'off'
        Set-UserPath $false
        foreach ($p in $Menu, $AppKey) { if (Test-Path $p) { Remove-Item $p -Recurse -Force } }
    }
    Set-Location $env:SystemRoot
    $files = Read-Mark
    foreach ($f in @($files.Keys)) {
        $p = Join-Path $App $f
        # A settings file you changed is yours, and stays unless you asked otherwise.
        if ((Test-Path -LiteralPath $p) -and ($wipe -or $f -notlike 'config\*' -or
            (Get-Hash $p) -eq $files[$f])) { Remove-Item -LiteralPath $p -Force }
    }
    $gone = @("$App\.venv", "$App\models", "$Dir\python", "$Dir\tools", "$Dir\cache", $Cmd)
    if ($wipe) { $gone += $Mine | ForEach-Object { Join-Path $App $_ } }
    foreach ($p in $gone) { if (Test-Path $p) { Remove-Item $p -Recurse -Force } }
    if (Test-Path $App) {
        Get-ChildItem $App -Recurse -Directory -Filter '__pycache__' | Remove-Item -Recurse -Force
        Remove-Item $Mark -Force
    }
    # Folders that are now empty, deepest first. One with anything in it stays.
    foreach ($d in @(Get-ChildItem $Dir -Recurse -Directory -Force |
                     Sort-Object { $_.FullName.Length } -Descending) + (Get-Item $Dir)) {
        if (-not (Get-ChildItem $d.FullName -Force)) { Remove-Item $d.FullName -Force }
    }
    if (Test-Path $App) {
        Say "Nimbus is removed. Your own files are still in $App"
        Say 'Installing again picks them up. To erase them, delete that folder.'
    } else { Say 'Nimbus is removed, and so is everything it remembered.' }
    return
}

# ---------------------------------------------------------------- install or update
if (-not [Environment]::Is64BitOperatingSystem) { throw 'Nimbus needs 64-bit Windows 10 or 11.' }
# Run from an unpacked download, that download is what gets installed. Run from the
# installed copy, it is an update, and the newest version is fetched.
if (-not $Source -and $PSScriptRoot -and $PSScriptRoot -ne $App -and
    (Test-Path (Join-Path $PSScriptRoot 'nimbus\cli.py'))) { $Source = $PSScriptRoot }
$updating = Test-Path $Mark
# Removing Nimbus deletes tools, python, cache and cmd here, so they must all be ours.
if (-not $updating -and (Test-Path $Dir) -and (
    (Get-ChildItem $Dir -Force | Where-Object { $_.Name -notin 'app', 'cmd' }) -or
    ((Test-Path $App) -and (Get-ChildItem $App -Force | Where-Object { $_.Name -notin $Mine })))) {
    throw "$Dir already has other files in it. Choose an empty folder."
}
$drive = [IO.Path]::GetPathRoot($Dir)
$free = (New-Object IO.DriveInfo $drive).AvailableFreeSpace
if (-not $updating -and $free -lt 4GB) {
    $short = 'Nimbus needs about 4 GB on {0} and there is {1:N1} GB free.' -f $drive, ($free / 1GB)
    if ($NoLaunch) { throw $short }
    Write-Host "`n  $short"
    $other = Read-Host '  Type a folder on another drive (for example D:\Nimbus), or press Enter to cancel'
    if (-not $other) { return }
    & $PSCommandPath -Dir $other -Source $Source
    return
}
Write-Host ("`n{0} Nimbus in {1}`n" -f $(if ($updating) { 'Updating' } else { 'Installing' }), $Dir)

$work = Join-Path $Dir ('cache\get-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force $work, $App, $Cmd | Out-Null
try {
    # 1. the program
    if ($Source -and (Test-Path $Source -PathType Container)) {
        $from = (Resolve-Path $Source).ProviderPath.TrimEnd('\')
    } else {
        $zip = Join-Path $work 'nimbus.zip'
        if ($Source) { Copy-Item $Source $zip }
        else {
            $rel = $null
            try { $rel = Invoke-RestMethod "https://api.github.com/repos/$Repo/releases/latest" }
            catch { if ([int]$_.Exception.Response.StatusCode -ne 404) { throw } }
            if ($rel) {
                Say "Downloading Nimbus $($rel.tag_name)"
                $asset = $rel.assets | Where-Object { $_.name -eq 'nimbus-windows.zip' }
                $sums = $rel.assets | Where-Object { $_.name -eq 'SHA256SUMS' }
                if (-not $asset -or -not $sums) { throw 'That release is incomplete. Try again later.' }
                $sumFile = Join-Path $work 'SHA256SUMS'
                Invoke-WebRequest $asset.browser_download_url -OutFile $zip -UseBasicParsing
                Invoke-WebRequest $sums.browser_download_url -OutFile $sumFile -UseBasicParsing
                $line = @(Get-Content $sumFile | Where-Object { $_ -match 'nimbus-windows\.zip$' })[0]
                if ((Get-Hash $zip) -ne ($line -split '\s+')[0]) { throw 'The download arrived damaged. Try again.' }
            } else {
                Say 'Downloading the newest Nimbus (there is no numbered release yet)'
                Invoke-WebRequest "https://github.com/$Repo/archive/refs/heads/main.zip" -OutFile $zip -UseBasicParsing
            }
        }
        $from = Join-Path $work 'out'
        Expand-Archive $zip $from
        $top = @(Get-ChildItem $from -Force)
        if ($top.Count -eq 1 -and $top[0].PSIsContainer) { $from = $top[0].FullName }
    }
    if (-not (Test-Path (Join-Path $from 'nimbus\cli.py'))) { throw 'That is not a copy of Nimbus.' }
    $toml = Get-Content (Join-Path $from 'pyproject.toml') -Raw
    $version = ([regex]'(?m)^version = "([^"]+)"').Match($toml).Groups[1].Value

    if ($updating) { Invoke-Nimbus 'stop' }
    $old = Read-Mark
    $new = [ordered]@{}
    $kept = @()
    # Only what git would ship. Walking the top level first keeps this out of the large
    # private folders of a developer's checkout, instead of filtering them afterwards.
    $skip = '.git', '.venv', '.env', '.praxis', '.claude', '.uv', '.gstack', 'data', 'models',
            'recordings', 'quarantine', 'logs', 'Nimbus Intelligence', '.installed.json'
    $files = Get-ChildItem $from -Force | Where-Object { $_.Name -notin $skip } | ForEach-Object {
        if ($_.PSIsContainer) { Get-ChildItem $_.FullName -Recurse -File -Force } else { $_ }
    }
    foreach ($item in $files) {
        $rel = $item.FullName.Substring($from.Length + 1)
        if ($rel -match '(^|\\)(__pycache__|node_modules|target)\\' -or $rel -like 'docs\research\*' -or
            ($rel -match '^(brain|voices\\clones)\\' -and $rel -notmatch 'README\.md$')) { continue }
        $dest = Join-Path $App $rel
        $hash = Get-Hash $item.FullName
        $new[$rel] = $hash
        if ($rel -like 'config\*' -and (Test-Path -LiteralPath $dest)) {
            $now = Get-Hash $dest
            # Changed by its owner since it was installed: theirs stays, ours goes beside it.
            if ($now -ne $hash -and $now -ne $old[$rel]) {
                Copy-Item -LiteralPath $item.FullName "$dest.new" -Force
                $kept += $rel
                continue
            }
        }
        New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
        Copy-Item -LiteralPath $item.FullName $dest -Force
    }
    foreach ($rel in $old.Keys) {
        $p = Join-Path $App $rel
        if (-not $new.Contains($rel) -and (Test-Path -LiteralPath $p) -and (Get-Hash $p) -eq $old[$rel]) {
            Remove-Item -LiteralPath $p -Force
        }
    }
    [ordered]@{ version = $version; files = $new } | ConvertTo-Json -Depth 3 | Set-Content $Mark -Encoding UTF8

    # 2. uv, which brings its own Python: nothing already on this PC is used or changed
    $uv = Join-Path $Dir 'tools\uv.exe'
    if (-not (Test-Path $uv) -or ((& $uv --version) -notlike "uv $UvVersion*")) {
        Say 'Getting the Python tools'
        $uvZip = Join-Path $work 'uv.zip'
        $url = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
        Invoke-WebRequest $url -OutFile $uvZip -UseBasicParsing
        Invoke-WebRequest "$url.sha256" -OutFile "$uvZip.sha256" -UseBasicParsing
        if ((Get-Hash $uvZip) -ne ((Get-Content "$uvZip.sha256" -Raw).Trim() -split '\s+')[0]) {
            throw 'The Python tools arrived damaged. Try again.'
        }
        Expand-Archive $uvZip (Join-Path $Dir 'tools') -Force
    }

    # 3. the libraries; the 1.2 GB for NVIDIA cards only where there is one to use them
    $extra = @()
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi -and $env:NIMBUS_NO_GPU -ne '1') {
        $mb = 0
        try { $mb = (& $smi.Source --query-gpu=memory.total '--format=csv,noheader,nounits' |
                     ForEach-Object { [int]$_ } | Measure-Object -Maximum).Maximum } catch { }
        if ($mb -ge 4000) { $extra = '--extra', 'cuda' }
    }
    Say $(if ($extra) { 'Installing, with support for your NVIDIA card. This takes a few minutes' }
          else { 'Installing. This takes a few minutes' })
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $Dir 'python'
    if (-not $env:UV_CACHE_DIR) { $env:UV_CACHE_DIR = Join-Path $Dir 'cache\uv' }
    Remove-Item Env:UV_PROJECT_ENVIRONMENT, Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
    # Not 'Stop' here: 5.1 turns every progress line uv prints into an error.
    $ErrorActionPreference = 'Continue'
    & $uv sync --project $App --frozen --no-dev --managed-python --quiet @extra 2>&1 | ForEach-Object { Say "$_" }
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($code -ne 0) { throw 'Installing the libraries failed. Check your connection and disk space, then try again.' }

    # 4. a way in
    "@echo off`r`ncall `"%~dp0..\app\nimbus.cmd`" %*" | Set-Content (Join-Path $Cmd 'nimbus.cmd') -Encoding ASCII
    if (-not $NoSystem) {
        Set-UserPath $true
        New-Item -ItemType Directory -Force $Menu | Out-Null
        $shell = New-Object -ComObject WScript.Shell
        $icon = Join-Path $App 'hud\src-tauri\icons\icon.ico'
        foreach ($s in @(@('Nimbus', 'start'), @('Stop Nimbus', 'stop'), @('Nimbus setup', 'setup'))) {
            $l = $shell.CreateShortcut((Join-Path $Menu "$($s[0]).lnk"))
            $l.TargetPath = Join-Path $App '.venv\Scripts\pythonw.exe'
            $l.Arguments = "-m nimbus $($s[1])"
            $l.WorkingDirectory = $App
            $l.IconLocation = $icon
            $l.Save()
        }
        New-Item $AppKey -Force | Out-Null
        foreach ($kv in @{ DisplayName = 'Nimbus'; DisplayVersion = $version; Publisher = 'Nimbus (open source)'
                           InstallLocation = $Dir; DisplayIcon = $icon; URLInfoAbout = "https://github.com/$Repo"
                           UninstallString = "`"$App\nimbus.cmd`" uninstall" }.GetEnumerator()) {
            Set-ItemProperty $AppKey $kv.Key $kv.Value
        }
        foreach ($n in 'NoModify', 'NoRepair') { Set-ItemProperty $AppKey $n 1 -Type DWord }
    }
} finally {
    Remove-Item (Join-Path $Dir 'cache') -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "`nNimbus $version is installed." -ForegroundColor Green
foreach ($k in $kept) { Say "You had changed $k, so yours was kept. The new one is beside it, ending in .new" }
if (-not $NoLaunch) {
    Say 'Opening it now. Later: the Start menu, or type  nimbus  in a new terminal.'
    Start-Process (Join-Path $App '.venv\Scripts\pythonw.exe') -ArgumentList '-m', 'nimbus', 'start' -WorkingDirectory $App
}
