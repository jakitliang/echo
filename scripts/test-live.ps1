param(
    [int]$Port = 18080,
    [string]$ModelId = 'minicpm5-2b-npu',
    [switch]$VerifyThinking,
    [string]$OutputDir = (Join-Path ([IO.Path]::GetTempPath()) ('echo-live-' + [guid]::NewGuid()))
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$base = "http://127.0.0.1:$Port"
$evidence = $OutputDir
New-Item -ItemType Directory -Force $evidence | Out-Null
Write-Host "Results directory: $evidence"
# Bounded startup readiness is separate from the generation timeout.
$deadline = [DateTime]::UtcNow.AddMinutes(10)
do {
    try { $health = Invoke-RestMethod "$base/health" -TimeoutSec 2 } catch { $health = $null }
    if ($health.status -eq 'ready') { break }
    if ([DateTime]::UtcNow -gt $deadline) { throw 'Echo readiness deadline exceeded.' }
    [Threading.Tasks.Task]::Delay(1000).Wait()
} while ($true)

$connection = Get-NetTCPConnection -LocalPort $Port -State Listen | Select-Object -First 1
$process = Get-Process -Id $connection.OwningProcess
$preset = (Get-Content -Raw (Join-Path $root 'CMakePresets.json') | ConvertFrom-Json).configurePresets |
    Where-Object name -eq 'windows-release'
$build = $preset.binaryDir.Replace('${sourceDir}', $root)
if ([IO.Path]::GetFullPath($process.Path) -ne [IO.Path]::GetFullPath((Join-Path $build 'Release\elm.exe'))) {
    throw 'Port belongs to a different executable.'
}
$modules = @($process.Modules | Where-Object { $_.ModuleName -match 'openvino|tbb' } |
    Select-Object ModuleName,FileName)
$cmakeDir = $preset.cacheVariables.OpenVINOGenAI_DIR.Replace('${sourceDir}', $root)
$official = [IO.Path]::GetFullPath((Split-Path $cmakeDir -Parent)).TrimEnd('\') + '\'
$buildBin = [IO.Path]::GetDirectoryName($process.Path)
$driverRoot = [IO.Path]::GetFullPath("$env:SystemRoot\System32\DriverStore\FileRepository").TrimEnd('\') + '\'
foreach ($module in $modules) {
    # The installed NPU driver supplies its compiler and loader from DriverStore.
    $modulePath = [IO.Path]::GetFullPath($module.FileName)
    if ($module.ModuleName -in @('openvino_intel_npu_compiler_loader.dll','openvino_intel_npu_compiler.dll') -and
        $modulePath.StartsWith($driverRoot,[StringComparison]::OrdinalIgnoreCase)) { continue }
    if ($module.ModuleName -eq 'tbb12.dll' -and
        $modulePath.StartsWith($driverRoot,[StringComparison]::OrdinalIgnoreCase) -and
        (Split-Path (Split-Path $modulePath -Parent) -Leaf) -like 'npu.inf_*') { continue }
    if (-not $modulePath.StartsWith($official,[StringComparison]::OrdinalIgnoreCase)) {
        if ([IO.Path]::GetDirectoryName($module.FileName) -ne $buildBin) {
            throw "Unexpected inference module: $($module.FileName)"
        }
        # The build copies SDK DLLs beside elm.exe. Verify their contents against the SDK.
        $sdkSubdir = if ($module.ModuleName -like 'tbb*') { '3rdparty\tbb\bin' } else { 'bin\intel64\Release' }
        $sdkModule = Join-Path (Join-Path $official $sdkSubdir) $module.ModuleName
        if (-not (Test-Path -LiteralPath $sdkModule -PathType Leaf) -or
            (Get-FileHash -LiteralPath $module.FileName).Hash -ne (Get-FileHash -LiteralPath $sdkModule).Hash) {
            throw "Inference module does not match the official SDK: $($module.FileName)"
        }
    }
}
if (-not ($modules.ModuleName -contains 'openvino_intel_npu_plugin.dll')) { throw 'NPU plugin not loaded.' }
$modules | ConvertTo-Json -Depth 4 | Set-Content "$evidence/modules.json" -Encoding UTF8

$model = (Invoke-RestMethod "$base/v1/models" -TimeoutSec 5).data |
    Where-Object id -eq $ModelId | Select-Object -First 1
if (-not $model) { throw "Model is not served: $ModelId" }
if ($model.thinking_required) { throw "Model requires thinking and cannot run this smoke test: $ModelId" }
if ($VerifyThinking -and -not $model.supports_thinking) { throw "Model cannot enable thinking: $ModelId" }
$cases = if ($VerifyThinking) {
    @(
        @{ name='thinking-off'; thinking=$false },
        @{ name='thinking-on'; thinking=$true },
        @{ name='thinking-off-after-on'; thinking=$false }
    )
} else {
    @(@{ name='thinking-off'; thinking=$false })
}
$records = @()
foreach ($case in $cases) {
    $body = @{
        model=$ModelId
        messages=@(@{role='user';content='What is the capital of France?'})
        max_tokens=128
        temperature=0
        stream=$false
        chat_template_kwargs=@{enable_thinking=$case.thinking}
    }
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $response = Invoke-RestMethod "$base/v1/chat/completions" -Method Post -ContentType 'application/json' -Body ($body | ConvertTo-Json -Depth 12 -Compress) -TimeoutSec 180
    $watch.Stop()
    $record = @{name=$case.name;seconds=$watch.Elapsed.TotalSeconds;response=$response;pid=$process.Id}
    $records += $record
    $message = $response.choices[0].message
    if ($response.model -ne $ModelId -or $message.tool_calls -or
        $response.choices[0].finish_reason -ne 'stop' -or $message.content -notmatch '\bParis\b') {
        throw "Expected a completed answer containing Paris from $($ModelId): $($response.choices[0] | ConvertTo-Json -Depth 8 -Compress)"
    }
    $hasReasoning = -not [string]::IsNullOrWhiteSpace($message.reasoning_content)
    if ($case.thinking -and -not $hasReasoning) {
        throw "Expected reasoning: $($case.name)"
    }
    if (-not $case.thinking -and $hasReasoning) {
        throw "Unexpected reasoning: $($case.name)"
    }
    $records | ConvertTo-Json -Depth 16 | Set-Content "$evidence/switch-sequence.json" -Encoding UTF8
    Write-Host "$($case.name): $([Math]::Round($watch.Elapsed.TotalSeconds,2))s, finish=$($response.choices[0].finish_reason), answer=$($message.content)"
}
Write-Host 'Live sequence passed. This is not device-idle/cancellation evidence.' -ForegroundColor Green