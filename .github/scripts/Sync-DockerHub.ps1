# TimXer publisher. Run the installed copy, never code from an incoming commit.
# Requires the signed-in user's gh CLI, Docker Desktop credential helper and crane.
param([switch]$Preview)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$env:GH_HOST = 'github.com'
$env:GH_PROMPT_DISABLED = '1'
$env:GH_DEBUG = $null
$repo = 'VuXuanSangdz/TimXer'
$source = 'ghcr.io/vuxuansangdz/timexer-dinov3-voice-age'
$target = 'docker.io/vuxuansang/timexer-dinov3-voice-age'
$releaseBranch = 'feat/voice-age-experiments'
$gh = 'C:\Program Files\GitHub CLI\gh.exe'
$crane = Join-Path $PSScriptRoot 'crane.exe'
$stateDir = Join-Path $PSScriptRoot 'state'
$anonymous = Join-Path $PSScriptRoot 'anonymous'
$log = Join-Path $PSScriptRoot 'delivery.log'
$env:PATH = 'C:\Program Files\Docker\Docker\resources\bin;C:\Program Files\GitHub CLI;'+$env:SystemRoot+'\System32;'+$env:SystemRoot
foreach ($dir in @($stateDir,$anonymous)) {
    if (!(Test-Path -LiteralPath $dir)) {New-Item -ItemType Directory -Path $dir | Out-Null}
}
if (@(Get-ChildItem -LiteralPath $anonymous -Force).Count -gt 0) {throw 'Expected empty Docker config'}
function Write-Delivery([string]$Message) {
    $line = [DateTime]::UtcNow.ToString('s')+'Z '+$Message
    if (!$Preview) {Add-Content -LiteralPath $log -Encoding UTF8 -Value $line}
    Write-Output $line
}
function Invoke-RegistryTool([string]$Program, [string[]]$Arguments, [string]$Operation) {
    # Suppress tool diagnostics so local logs cannot contain auth URLs.
    $ErrorActionPreference = 'Continue'
    $data = & $Program @Arguments 2>$null
    if ($LASTEXITCODE -ne 0) {throw "$Operation failed, exit $LASTEXITCODE"}
    return $data
}
function Read-GitHub([string]$Route) {
    $json=Invoke-RegistryTool $gh @('api',"repos/$repo/$Route") 'GitHub read'
    return ($json | ConvertFrom-Json)
}
function Read-PublicImage([string[]]$Arguments) {
    $original=$env:DOCKER_CONFIG
    try {
        $env:DOCKER_CONFIG=$anonymous
        return (Invoke-RegistryTool $crane $Arguments 'anonymous registry check')
    } finally { $env:DOCKER_CONFIG=$original }
}
function Publish-Receipt([string]$RunId,[string]$Sha,[string]$Digest,[string]$Mode,[string]$ReceiptId) {
    $done=Join-Path $stateDir ($ReceiptId+'.ok')
    if (Test-Path -LiteralPath $done) {return}
    $run=Read-GitHub "actions/runs/$RunId"
    if ($run.status -ne 'completed' -or $run.conclusion -ne 'success') {return}
    if ($run.path -ne '.github/workflows/dockerhub.yml' -or $run.event -notin @('push','workflow_dispatch') -or
        $run.head_repository.full_name -ne $repo -or $run.head_sha -ne $Sha) {return}
    $jobs=(Read-GitHub "actions/runs/$RunId/jobs?filter=latest&per_page=100").jobs
    foreach ($name in @('verify / tests','verify / image','ghcr / publish','queue')) {
        if (!($jobs | Where-Object { $_.name -eq $name -and $_.conclusion -eq 'success' })) {throw 'Missing required CI check'}
    }
    $srcRef="$source@$Digest"
    $dstRef="$target@$Digest"
    if ((Read-PublicImage @('digest',"$($source):$Sha")) -ne $Digest) {throw 'Source digest mismatch'}
    $cfg=Read-PublicImage @('config',$srcRef) | ConvertFrom-Json
    if ($cfg.config.Labels.'org.opencontainers.image.revision' -ne $Sha -or
        $cfg.config.Labels.'org.opencontainers.image.source' -ne "https://github.com/$repo" -or
        $cfg.os -ne 'linux' -or $cfg.architecture -ne 'amd64') {throw 'Source image identity mismatch'}
    if ($Preview) {Write-Delivery "ready $RunId $Sha $Digest";return}
    $tag="$($target):$Sha"
    Invoke-RegistryTool $crane @('copy','--no-clobber','--jobs','4',$srcRef,$tag) 'image copy' | Out-Null
    if ((Read-PublicImage @('digest',$tag)) -ne $Digest) {throw 'Public commit tag mismatch'}
    Read-PublicImage @('validate','--fast','--remote',$dstRef) | Out-Null
    $tags='commit'
    if ($Mode -eq 'latest' -and $run.head_branch -eq $releaseBranch) {
        $head=(Read-GitHub "git/ref/heads/$releaseBranch").object.sha
        if ($head -eq $Sha) {
            Invoke-RegistryTool $crane @('tag',$dstRef,'latest') 'latest tag' | Out-Null
            if ((Read-PublicImage @('digest',"$($target):latest")) -ne $Digest) {throw 'Public latest mismatch'}
            $tags='commit + latest'
        }
    }
    $url='https://hub.docker.com/r/vuxuansang/timexer-dinov3-voice-age/tags?name='+$Sha
    Invoke-RegistryTool $gh @('api','-X','POST',"repos/$repo/statuses/$Sha",'-f','state=success','-f','context=Docker Hub / publish','-f',"description=Verified public Docker Hub image ($tags)",'-f',"target_url=$url",'--silent') 'delivery status' | Out-Null
    [IO.File]::WriteAllText($done,$Sha+' '+$Digest+' '+$tags)
    Write-Delivery "published $RunId $Sha $Digest $tags"
}
$failed=$false
try {
    # Only numeric run/receipt IDs, Git SHA and digest are consumed. Never download or execute receipt contents.
    $route="repos/$repo/actions/artifacts?per_page=100"
    $query='.artifacts[] | select(.expired==false) | [.id,.name,.workflow_run.id,.workflow_run.head_sha] | @tsv'
    $rows=@(Invoke-RegistryTool $gh @('api',$route,'--paginate','--jq',$query) 'list receipts')
    [array]::Reverse($rows)
    foreach ($row in $rows) {
        $fields=$row -split "\t"
        if ($fields.Count -ne 4 -or $fields[0] -notmatch '^[0-9]+$' -or $fields[2] -notmatch '^[0-9]+$' -or $fields[3] -cnotmatch '^[a-f0-9]{40}$') {continue}
        if ($fields[1] -cmatch '^timxer-hub-(latest|commit)-([a-f0-9]{64})$') {
            $mode=$Matches[1]
            $digest='sha256:'+$Matches[2]
            try {
                Publish-Receipt -RunId $fields[2] -Sha $fields[3] -Digest $digest -Mode $mode -ReceiptId $fields[0]
            } catch {
                $failed=$true
                Write-Delivery "retry run $($fields[2]) at line $($_.InvocationInfo.ScriptLineNumber) - $($_.Exception.Message)"
            }
        }
    }
} catch {
    Write-Delivery "retry scan at line $($_.InvocationInfo.ScriptLineNumber) - $($_.Exception.Message)"
    exit 1
}
if ($failed) {exit 1}
