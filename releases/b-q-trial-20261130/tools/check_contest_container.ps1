#Requires -Version 7.3
[CmdletBinding()]
param (
    [string]$Image = 'xuheng-harness:contest',
    [string]$DataRoot = (Join-Path $PSScriptRoot '../data'),
    [switch]$SkipBuild,
    [Parameter(Mandatory)]
    [string]$Archive
)

$ErrorActionPreference = 'Stop'
$OutputEncoding = [Text.UTF8Encoding]::new($false)

function Invoke-Docker {
    param([Parameter(ValueFromRemainingArguments)][string[]]$Arguments)
    & docker @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Docker command failed: $($Arguments[0]) (exit code $LASTEXITCODE)"
    }
}

$engineRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$dataDirectory = (Resolve-Path -LiteralPath $DataRoot).Path
$archivePath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Archive)
if ([IO.Path]::GetExtension($archivePath) -ne '.tar' -or (Test-Path -LiteralPath $archivePath)) {
    throw 'Specify a new archive path ending in .tar.'
}
if (-not (Test-Path -PathType Container -LiteralPath (Split-Path -Parent $archivePath))) {
    throw 'The archive directory must exist.'
}

$taskSources = [ordered]@{
    'A' = 'contest_a/cpu-a-guide-20261110-v1'
    'B' = 'contest_b/cpu-b-rul-20261110-v1'
    'C' = 'contest_c/cpu-c-guide-20261110-v1'
}
$sandbox = @(
    '--rm', '--network', 'none', '--cpus', '2', '--memory', '4g', '--read-only',
    '--tmpfs', '/workspace:rw,noexec,nosuid,size=1g,uid=65534,gid=65534,mode=0700',
    '--tmpfs', '/tmp:rw,noexec,nosuid,size=256m,mode=1777'
)

Invoke-Docker version --format '{{.Server.Version}}'
if (-not $SkipBuild) {
    Invoke-Docker build --provenance=false --platform linux/amd64 -f (Join-Path $engineRoot 'Dockerfile.contest') -t $Image $engineRoot
}
$platform = Invoke-Docker image inspect --format '{{.Os}}/{{.Architecture}}' $Image
if ($platform -ne 'linux/amd64') {
    throw "Unexpected image platform: $platform"
}
$description = Invoke-Docker run @sandbox $Image describe | ConvertFrom-Json
if ($description.protocol -ne 'contest.harness.workspace.v2' -or
    $description.model_access -ne 'host_gateway_rpc' -or $description.sdk_version -ne '1.0.4' -or
    'classification' -notin $description.tasks -or 'regression' -notin $description.tasks) {
    throw 'Harness did not describe the required SDK interface.'
}

foreach ($dataset in $taskSources.Keys) {
    $bundle = Join-Path $dataDirectory $taskSources[$dataset]
    $checkpoint = (Resolve-Path -LiteralPath (Join-Path $bundle 'checkpoint.npz')).Path
    $taskType = if ($dataset -eq 'A') { 'classification' } else { 'regression' }
    $samples = Get-Content -LiteralPath (Join-Path $bundle 'public/validation.jsonl') -Encoding UTF8 -TotalCount 2
    $requests = $samples | ForEach-Object {
        $sample = ConvertFrom-Json -InputObject $_
        @{task = $taskType; inputs = $sample.inputs} | ConvertTo-Json -Depth 40 -Compress
    }
    $context = @{
        protocol = 'contest.predict-context.v1'
        dataset_key = $dataset
        task = $taskType
        artifact_id = "local-public-$dataset"
        artifact = @{
            checkpoint_paths = @('checkpoint.npz')
            code_paths = @()
            predict_argv = @('python3', '/app/harness.py', 'predict')
        }
    } | ConvertTo-Json -Depth 10 -Compress
    $mountSpec = "type=bind,src=$checkpoint,dst=/model/checkpoint.npz,readonly"
    $predictArgs = @('run') + $sandbox + @(
        '-i', '--mount', $mountSpec,
        '--env', 'CONTEST_ARTIFACT_PATH=/model/checkpoint.npz',
        '--env', "CONTEST_DATASET_KEY=$dataset", '--env', "CONTEST_TASK=$taskType",
        '--env', "CONTEST_PREDICTION_CONTEXT=$context", $Image, 'predict'
    )
    $predictions = $requests | & docker @predictArgs
    if ($LASTEXITCODE -ne 0 -or @($predictions).Count -ne 2) {
        throw "Prediction failed or count mismatch for $dataset"
    }
    $predictions | ForEach-Object {
        $prediction = $_ | ConvertFrom-Json
        if ($null -eq $prediction.outputs) {
            throw "Missing prediction outputs for $dataset"
        }
    }
    Write-Host "$dataset predict passed (two public validation inputs, labels omitted)."
}

$before = Invoke-Docker image inspect --format '{{.Id}}' $Image
Invoke-Docker save --output $archivePath $Image
Invoke-Docker load --input $archivePath
$after = Invoke-Docker image inspect --format '{{.Id}}' $Image
if ($before -ne $after) {
    throw 'The reloaded image has a different image ID.'
}
Get-Item -LiteralPath $archivePath | Select-Object FullName, Length
Get-FileHash -LiteralPath $archivePath -Algorithm SHA256
