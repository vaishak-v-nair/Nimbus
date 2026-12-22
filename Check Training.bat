@echo off
title Nimbus Training Status
color 0B
:loop
cls
echo ============================================================
echo    NIMBUS TRAINING  -  live status
echo ============================================================
echo.
type "E:\PA\data\nimbus_dataset\TRAINING_STATUS.txt" 2>nul
echo.
echo ------------------------------------------------------------
echo  CURRENT PROGRESS
echo ------------------------------------------------------------
powershell -NoProfile -Command ^
  "$sft='E:\PA\data\training_logs\sft.log'; $dpo='E:\PA\data\training_logs\dpo.log';" ^
  "$f = if (Test-Path $dpo) { $dpo } else { $sft };" ^
  "if (Test-Path $f) {" ^
  "  $round = if ($f -eq $dpo) {'DPO round'} else {'SFT round'};" ^
  "  $t = Get-Content $f -Tail 4000 -ErrorAction SilentlyContinue | Out-String;" ^
  "  $m = [regex]::Matches($t,'(\d+)/(\d+) \[([0-9:]+)<([0-9:]+)');" ^
  "  if ($m.Count -gt 0) { $x=$m[$m.Count-1];" ^
  "    $pct=[math]::Round(100*[int]$x.Groups[1].Value/[int]$x.Groups[2].Value,1);" ^
  "    Write-Host \"  $round : step $($x.Groups[1].Value) of $($x.Groups[2].Value)  ($pct%%)\";" ^
  "    Write-Host \"  elapsed $($x.Groups[3].Value)   remaining $($x.Groups[4].Value)\" }" ^
  "  else { Write-Host '  starting up...' } }" ^
  "else { Write-Host '  waiting for the first log...' }"
echo.
powershell -NoProfile -Command ^
  "$g = & 'C:\Windows\System32\nvidia-smi.exe' --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>$null;" ^
  "if ($g) { Write-Host \"  GPU: $g\" }"
echo.
findstr /C:"RESULT:" "E:\PA\data\nimbus_dataset\TRAINING_STATUS.txt" >nul 2>&1
if %errorlevel%==0 (
  echo ============================================================
  echo    RUN COMPLETE - see RESULT above
  echo ============================================================
  echo.
  echo Press any key to close.
  pause >nul
  exit
)
echo    refreshing every 30s   -   close this window any time
timeout /t 30 /nobreak >nul
goto loop
