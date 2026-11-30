#Requires -Version 7.3
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$DataRoot,
    [Parameter(Mandatory)][string]$Output,
    [string]$Image = 'xuheng-harness:b-bounded-c-native-research-20261128',
    [ValidateSet('fixed','evidence')][string]$Stub = 'evidence',
    [ValidateSet('B','ABC')][string]$Datasets = 'ABC',
    [switch]$Reference,
    [switch]$Installed
)
$ErrorActionPreference='Stop'
# Packaged location: <package>/research_tests/run_container.ps1.
$packageRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$dataPath = (Resolve-Path -LiteralPath $DataRoot).Path
$outputPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
if(Test-Path -LiteralPath $outputPath) { throw 'Use a new output directory.' }
$parent = Split-Path -Parent $outputPath
[void][IO.Directory]::CreateDirectory($parent)
$leaf = Split-Path -Leaf $outputPath
$source = if($Reference) {'/package/research_tests/reference_runtime'} else {'/package'}
$installedValue = if($Installed) {'1'} else {'0'}
$arguments = @('run','--rm','--network','none','--cpus','2','--memory','4g','--read-only',
    '--user','65534:65534','--tmpfs','/tmp:rw,noexec,nosuid,size=1g,mode=1777',
    '--mount',"type=bind,src=$packageRoot,dst=/package,readonly",
    '--mount',"type=bind,src=$dataPath,dst=/public-data,readonly",
    '--mount',"type=bind,src=$parent,dst=/result",
    '--env',"VERIFY_INSTALLED_HARNESS=$installedValue",'--entrypoint','python3',$Image,
    '-B','-X','utf8','/package/research_tests/run_functional.py','--source',$source,
    '--data-root','/public-data','--output',"/result/$leaf",'--stub',$Stub,'--datasets',$Datasets)
& docker @arguments
if($LASTEXITCODE -ne 0) { throw 'Functional suite failed; keep partial diagnostics.' }
