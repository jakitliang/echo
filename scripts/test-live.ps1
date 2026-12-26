param([int]$Port = 18080)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$base = "http://127.0.0.1:$Port"
$evidence = Join-Path $root 'data/verification'
New-Item -ItemType Directory -Force $evidence | Out-Null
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
if ([IO.Path]::GetFullPath($process.Path) -ne [IO.Path]::GetFullPath((Join-Path $build 'Release\echo_server.exe'))) {
    throw 'Port belongs to a different executable.'
}
$modules = @($process.Modules | Where-Object { $_.ModuleName -match 'openvino|tbb' } |
    Select-Object ModuleName,FileName)
$cmakeDir = $preset.cacheVariables.OpenVINOGenAI_DIR.Replace('${sourceDir}', $root)
$official = [IO.Path]::GetFullPath((Split-Path $cmakeDir -Parent)).TrimEnd('\') + '\'
foreach ($module in $modules) {
    # The installed NPU driver supplies its compiler and loader from DriverStore.
    $driverRoot = [IO.Path]::GetFullPath("$env:SystemRoot/System32/DriverStore/FileRepository").TrimEnd('\') + '\'
    if ($module.ModuleName -in @('openvino_intel_npu_compiler_loader.dll','openvino_intel_npu_compiler.dll') -and
        [IO.Path]::GetFullPath($module.FileName).StartsWith($driverRoot,[StringComparison]::OrdinalIgnoreCase)) { continue }
    if (-not ([IO.Path]::GetFullPath($module.FileName).StartsWith($official,[StringComparison]::OrdinalIgnoreCase))) {
        throw "Unexpected inference module: $($module.FileName)"
    }
}
if (-not ($modules.ModuleName -contains 'openvino_intel_npu_plugin.dll')) { throw 'NPU plugin not loaded.' }
$modules | ConvertTo-Json -Depth 4 | Set-Content "$evidence/modules.json" -Encoding UTF8

$model = (Invoke-RestMethod "$base/v1/models" -TimeoutSec 5).data |
    Where-Object id -eq 'qwen3-4b-npu' | Select-Object -First 1
if (-not $model) { throw 'Default Qwen3-4B model is missing.' }
$cases = @(
    @{ name='initial-default'; thinking=$null; tools=$false },
    @{ name='thinking-on'; thinking=$true; tools=$false },
    @{ name='thinking-off'; thinking=$false; tools=$false },
    @{ name='default-after-on'; thinking=$null; tools=$false },
    @{ name='tools-on'; thinking=$false; tools=$true },
    @{ name='default-after-tools'; thinking=$null; tools=$false }
)
$records = @()
foreach ($case in $cases) {
    $body = @{
        model='qwen3-4b-npu'
        messages=@(@{role='user';content='What is 1+1? Reply with only the final number.'})
        max_tokens=128
        temperature=0
        stream=$false
    }
    if ($null -ne $case.thinking) { $body.chat_template_kwargs=@{enable_thinking=$case.thinking} }
    if ($model.thinking_required) {
        $body.max_tokens = 512
        if ($case.tools) { $body.Remove('chat_template_kwargs') }
    }
    if ($case.tools) {
        $body.tools=@(@{type='function';function=@{name='get_weather';description='Get weather for a city';parameters=@{type='object';properties=@{city=@{type='string'}};required=@('city')}}})
        $body.tool_choice='auto'
    }
    $watch = [Diagnostics.Stopwatch]::StartNew()
    try {
        $response = Invoke-RestMethod "$base/v1/chat/completions" -Method Post -ContentType 'application/json' -Body ($body | ConvertTo-Json -Depth 12 -Compress) -TimeoutSec 180
    } catch {
        if ($model.thinking_required -and $case.name -eq 'thinking-off' -and
            $_.Exception.Response -and [int]$_.Exception.Response.StatusCode -eq 400) {
            Write-Host 'thinking-off: rejected as expected (HTTP 400).'
            continue
        }
        throw
    }
    if ($model.thinking_required -and $case.name -eq 'thinking-off') {
        throw 'Required thinking was unexpectedly disabled.'
    }
    $watch.Stop()
    $record = @{name=$case.name;seconds=$watch.Elapsed.TotalSeconds;response=$response;pid=$process.Id}
    $records += $record
    $records | ConvertTo-Json -Depth 16 | Set-Content "$evidence/switch-sequence.json" -Encoding UTF8
    $message = $response.choices[0].message
    if ($model.thinking_required) {
        if (-not $message.reasoning_content -or $message.content -notmatch '\b2\b' -or $message.tool_calls) {
            throw "Expected reasoning and answer 2 without a tool call: $($case.name)"
        }
    } elseif ($case.thinking -ne $true) {
        if ($message.reasoning_content) { throw "Unexpected reasoning: $($case.name)" }
        if ($message.content.Trim() -ne '2') { throw "Expected answer 2: $($case.name)" }
        if ($message.tool_calls) { throw "Unexpected tool call: $($case.name)" }
    }
    Write-Host "$($case.name): $([Math]::Round($watch.Elapsed.TotalSeconds,2))s, finish=$($response.choices[0].finish_reason), answer=$($message.content)"
}
Write-Host 'Live sequence passed. This is not device-idle/cancellation evidence.' -ForegroundColor Green