#Requires -Version 7.3
[CmdletBinding()]
param(
    [string]$Image = 'xuheng-harness:contest',
    [string]$Archive = (Join-Path $PSScriptRoot '../../下一阶段提交/02_企业赛交付版/07_项目源代码_v2.zip'),
    [string]$DataRoot = (Join-Path $PSScriptRoot '../data'),
    [ValidateRange(2, 10)][int]$Rounds = 2,
    [Parameter(Mandatory)][string]$Output
)

$ErrorActionPreference = 'Stop'
$sourceZip = (Resolve-Path -LiteralPath $Archive).Path
$publicRoot = (Resolve-Path -LiteralPath $DataRoot).Path
$outputPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
if (Test-Path -LiteralPath $outputPath) {
    throw 'Specify a new output directory.'
}

$publicBundles = @(
    'contest_a/cpu-a-guide-20261110-v1',
    'contest_b/cpu-b-rul-20261110-v1',
    'contest_c/cpu-c-guide-20261110-v1'
)
$publicMounts = foreach ($bundle in $publicBundles) {
    $path = (Resolve-Path -LiteralPath (Join-Path $publicRoot $bundle)).Path
    '--mount'
    "type=bind,src=$path,dst=/public-data/$bundle,readonly"
}

& docker version --format '{{.Server.Version}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker engine is unavailable.' }
$platform = & docker image inspect --format '{{.Os}}/{{.Architecture}}' $Image
if ($LASTEXITCODE -ne 0 -or $platform -ne 'linux/amd64') {
    throw 'Build the linux/amd64 contest image before running the training verification.'
}

$runtimeUser = '65534:65534'
if (-not $IsWindows) {
    $runtimeUser = "$(& id -u):$(& id -g)"
}
$temporarySource = [IO.Directory]::CreateTempSubdirectory('xuheng-contest-source-').FullName
try {
    [IO.Compression.ZipFile]::ExtractToDirectory($sourceZip, $temporarySource)
    $localVerifier = Join-Path $temporarySource 'tools/verify_contest_sdk.py'
    if (-not (Test-Path -LiteralPath $localVerifier -PathType Leaf)) {
        throw 'The source archive does not contain tools/verify_contest_sdk.py.'
    }
    [void][IO.Directory]::CreateDirectory($outputPath)
    $dockerArgs = @(
        'run', '--rm', '--network', 'none', '--cpus', '2', '--memory', '4g', '--read-only',
        '--user', $runtimeUser, '--tmpfs', '/tmp:rw,noexec,nosuid,size=1g,mode=1777',
        '--mount', "type=bind,src=$temporarySource,dst=/verify,readonly",
        '--mount', "type=bind,src=$outputPath,dst=/result",
        '--env', 'VERIFY_INSTALLED_HARNESS=1', '--workdir', '/verify', '--entrypoint', 'python3'
    ) + $publicMounts + @(
        $Image, '-B', '-X', 'utf8', '/verify/tools/verify_contest_sdk.py',
        '--data-root', '/public-data', '--rounds', [string]$Rounds, '--output', '/result'
    )
    & docker @dockerArgs
    if ($LASTEXITCODE -ne 0) { throw "Container training validation failed (exit $LASTEXITCODE)." }

    $reportPath = Join-Path $outputPath 'verification.json'
    $report = Get-Content -LiteralPath $reportPath -Raw -Encoding UTF8 | ConvertFrom-Json -AsHashtable
    if ($report.rounds_per_dataset -ne $Rounds -or $report.datasets.Count -ne 3 -or
        -not $report.using_installed_image_entry -or $report.real_model_calls -ne 0 -or $report.platform_trial_attempts -ne 0) {
        throw 'The verification report does not match the requested offline run.'
    }
    Get-Item -LiteralPath $reportPath
} finally {
    $resolvedSource = (Resolve-Path -LiteralPath $temporarySource).Path
    $resolvedTemp = [IO.Path]::TrimEndingDirectorySeparator((Resolve-Path -LiteralPath ([IO.Path]::GetTempPath())).Path)
    if ($resolvedSource -eq $temporarySource -and
        [IO.Path]::GetDirectoryName($resolvedSource) -eq $resolvedTemp -and
        (Split-Path -Leaf $resolvedSource).StartsWith('xuheng-contest-source-')) {
        Remove-Item -LiteralPath $resolvedSource -Recurse -Force
    }
}
