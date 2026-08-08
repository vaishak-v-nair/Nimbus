# Shallow-clone every reviewed repo into an isolated quarantine tree.
#
# QUARANTINE MEANS: cloned, never installed into this project's environment, never
# executed. `git clone` itself is inert - it writes files and runs nothing. The danger
# in a repo is `pip install` / `npm install`, which execute setup.py and postinstall
# hooks BEFORE you have read a line. Those happen separately, in per-repo virtual
# environments, so nothing here can reach nimbus's venv.
#
# --depth 1: the working tree without the history. Roughly a third of the bytes and
# none of the value lost for reading code.

param(
  [string]$Root = "E:\PA\quarantine",
  [switch]$ApprovedOnly
)

$approved = @(
  "open-jarvis/OpenJarvis","microsoft/JARVIS","aquasecurity/trivy","khoj-ai/khoj",
  "Zulko/moviepy","modelscope/FunClip","nadermx/backgroundremover",
  "OpenTalker/video-retalking","RayVentura/ShortGPT","HKUDS/VideoAgent",
  "tmoroney/auto-subs","showlab/Awesome-Video-Diffusion",
  "backblaze-labs/awesome-video-generation","donnemartin/system-design-primer",
  "jwasham/coding-interview-university","EbookFoundation/free-programming-books",
  "vinta/awesome-python","public-apis/public-apis","codecrafters-io/build-your-own-x",
  "sindresorhus/awesome","PowerShell/PowerShell","beetbox/beets",
  "KlingAIResearch/LivePortrait","OpenShot/openshot-qt","zhouxiaoka/autoclip",
  "mutonby/openshorts","goauthentik/authentik","makeplane/plane","rustdesk/rustdesk",
  "nilbuild/developer-roadmap"
)
$rejected = @(
  "syedkaif131-max/instagram-reels-dataset-2025","Hunterdii/AN-ANIMATED-MASk",
  "IsCactus0/MatBox-Feedback","irazasyed/php-stock-media","pritamdas94/MotionNest",
  "WebFusionCode/Dynamic-MP3.MP4-Webpage","LTripleP/heoster-jarvis-ai-assistant",
  "Likhithsai2580/JARVIS-MARK5","Krish-Depani/Virtual-Voice-Assistant",
  "gia-guar/JARVIS-ChatGPT"
)
$other = @(
  "GauravSingh9356/J.A.R.V.I.S","kishanrajput23/Jarvis-Desktop-Voice-Assistant",
  "akshayaggarwal99/jarvis-ai-assistant","BolisettySujith/J.A.R.V.I.S",
  "codewithbro95/J.A.R.V.I.S","IRISX-AI/IRIS-AI","Likhithsai2580/JARVIS",
  "swetanklabs/educational-video-shape-assets","Mr-funny/hbg-free-material",
  "Anil-matcha/AI-B-roll","reinaldosimoes/design-resources",
  "Anil-matcha/AI-Youtube-Shorts-Generator","anonfaded/FadCam","trykimu/videoeditor",
  "kyleneideck/BackgroundMusic","NhanAZ-Plugins/BackgroundMusic",
  "scottschiller/SoundManager2","p1ngul1n0/blackbird"
)

$list = if ($ApprovedOnly) { $approved } else { $approved + $other + $rejected }

New-Item -ItemType Directory -Force -Path $Root | Out-Null
# Mark the whole tree so nothing here is ever mistaken for our own code.
@"
QUARANTINE — third-party code, not ours.

Cloned for reading and scanning. NOTHING here is installed into the Nimbus
environment and NOTHING here is executed by any Nimbus script.

Before running anything in this tree:
  1. read its network calls
  2. install ONLY inside its own venv (scripts/quarantine_install.ps1 does this)
  3. never `pip install` from here into E:\PA\.venv

Licence risk lives here too: AGPL repos (khoj, plane, rustdesk) may be READ but
their code must not be copied into Nimbus. See
'Nimbus Intelligence/02 Research/R7 - Fifty-Seven Repositories'.
"@ | Set-Content (Join-Path $Root "README-QUARANTINE.txt") -Encoding utf8

$log = @()
$i = 0
foreach ($r in $list) {
  $i++
  $name = $r.Replace("/", "__")
  $dst  = Join-Path $Root $name
  $tier = if ($approved -contains $r) { "approved" } elseif ($rejected -contains $r) { "rejected" } else { "other" }
  if (Test-Path $dst) { Write-Host "[$i/$($list.Count)] skip (exists) $r"; $log += [pscustomobject]@{repo=$r;tier=$tier;status="exists"}; continue }
  Write-Host "[$i/$($list.Count)] cloning $r ($tier)"
  git clone --depth 1 --quiet "https://github.com/$r.git" $dst 2>&1 | Out-Null
  if ($LASTEXITCODE -eq 0 -and (Test-Path $dst)) {
    $sz = (Get-ChildItem $dst -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
    $log += [pscustomobject]@{repo=$r;tier=$tier;status="ok";MB=[math]::Round($sz/1MB,1)}
  } else {
    $log += [pscustomobject]@{repo=$r;tier=$tier;status="FAILED"}
  }
}
$log | ConvertTo-Json -Depth 3 | Set-Content (Join-Path $Root "clone_log.json") -Encoding utf8
$total = ($log | Where-Object { $_.MB } | Measure-Object MB -Sum).Sum
Write-Host ""
Write-Host ("cloned {0}/{1}, {2:N1} GB" -f ($log | Where-Object status -eq 'ok').Count, $list.Count, ($total/1024))
