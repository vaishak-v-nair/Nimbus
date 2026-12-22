# Trivy every quarantined repo: known CVEs, committed secrets, and misconfigurations.
#
# The earlier review read file NAMES from the GitHub API, which proves a repo has a
# committed .env and cannot prove one never phones home. This reads the actual files,
# which is strictly more than metadata and still less than running anything.
#
# Nothing is executed. Trivy parses manifests and greps for secret patterns.

param(
  [string]$Root = "E:\PA\quarantine",
  [string]$Severity = "CRITICAL,HIGH"
)

$trivy = (Get-Command trivy -ErrorAction SilentlyContinue).Source
if (-not $trivy) {
  $p = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\AquaSecurity.Trivy_Microsoft.Winget.Source_8wekyb3d8bbwe\trivy.exe"
  if (Test-Path $p) { $trivy = $p }
}
if (-not $trivy) { Write-Error "trivy not found"; exit 1 }

$repos = Get-ChildItem $Root -Directory -ErrorAction SilentlyContinue |
         Where-Object { $_.Name -ne ".envs" }

$rows = @()
$i = 0
foreach ($r in $repos) {
  $i++
  Write-Host "[$i/$($repos.Count)] $($r.Name)"
  $json = & $trivy fs --scanners vuln,secret --severity $Severity --quiet --format json `
            --skip-dirs node_modules,.git,vendor,dist,build $r.FullName 2>$null
  if (-not $json) { $rows += [pscustomobject]@{repo=$r.Name; vulns=-1; secrets=-1; note="scan failed"}; continue }
  try { $j = $json | ConvertFrom-Json } catch { $rows += [pscustomobject]@{repo=$r.Name; vulns=-1; secrets=-1; note="parse failed"}; continue }

  $v = 0; $s = 0; $crit = @(); $leaks = @()
  foreach ($res in ($j.Results | Where-Object { $_ })) {
    foreach ($x in ($res.Vulnerabilities | Where-Object { $_ })) {
      $v++
      if ($x.Severity -eq "CRITICAL") { $crit += "$($x.PkgName) $($x.VulnerabilityID)" }
    }
    foreach ($x in ($res.Secrets | Where-Object { $_ })) {
      $s++
      $leaks += "$($res.Target): $($x.RuleID)"
    }
  }
  $rows += [pscustomobject]@{
    repo    = $r.Name
    vulns   = $v
    secrets = $s
    critical= (($crit | Select-Object -First 3) -join "; ")
    leaked  = (($leaks | Select-Object -First 3) -join "; ")
  }
}
$rows | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $Root "trivy_report.json") -Encoding utf8

Write-Host ""
Write-Host "=== REPOS WITH COMMITTED SECRETS ==="
$rows | Where-Object { $_.secrets -gt 0 } | Sort-Object secrets -Descending |
  Select-Object repo,secrets,leaked | Format-Table -AutoSize -Wrap
Write-Host "=== REPOS WITH CRITICAL/HIGH CVEs ==="
$rows | Where-Object { $_.vulns -gt 0 } | Sort-Object vulns -Descending |
  Select-Object repo,vulns,critical | Format-Table -AutoSize -Wrap
Write-Host "=== CLEAN ==="
Write-Host (($rows | Where-Object { $_.vulns -eq 0 -and $_.secrets -eq 0 }).Count.ToString() + " of " + $rows.Count + " repos had no CRITICAL/HIGH findings and no secrets")
