# Start Nimbus from a source checkout. The installed copy has a Start menu entry instead.
# Both do the same thing: `nimbus start`.
& (Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) 'nimbus.cmd') start
Start-Sleep -Seconds 3
