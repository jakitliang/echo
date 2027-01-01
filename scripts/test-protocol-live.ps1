param(
    [int]$Port = 18080,
    [string]$ModelId = 'minicpm5-2b-npu',
    [string]$OutputDir = (Join-Path ([IO.Path]::GetTempPath()) ('echo-protocol-live-' + [guid]::NewGuid()))
)
$ErrorActionPreference = 'Stop'
$evidence = $OutputDir
New-Item -ItemType Directory -Force $evidence | Out-Null
Write-Host "Results directory: $evidence"
$base = "http://127.0.0.1:$Port"
$url = "$base/v1/chat/completions"
$model = (Invoke-RestMethod "$base/v1/models" -TimeoutSec 5).data |
    Where-Object id -eq $ModelId | Select-Object -First 1
if (-not $model) { throw "Model is not served: $ModelId" }
if ($model.thinking_required) { throw "Model requires thinking and cannot run this smoke test: $ModelId" }
$thinkingOff = @{enable_thinking=$false}
$records = @()

$streamBody = @{
    model=$ModelId;messages=@(@{role='user';content='What is the capital of France?'})
    stream=$true;max_tokens=128;temperature=0;chat_template_kwargs=$thinkingOff
}
$response = Invoke-WebRequest -UseBasicParsing $url -Method Post -ContentType 'application/json' -Body ($streamBody | ConvertTo-Json -Depth 12 -Compress) -TimeoutSec 120
$text = ''; $finished = $false; $done = $false; $reasoned = $false
foreach ($line in ($response.Content -split "`n")) {
    if (-not $line.StartsWith('data: ')) { continue }
    $payload = $line.Substring(6).Trim()
    if ($payload -eq '[DONE]') { $done = $true; continue }
    $event = $payload | ConvertFrom-Json
    if ($event.error) { throw 'SSE error event.' }
    if ($event.model -ne $ModelId) { throw 'Unexpected SSE model ID.' }
    if ($event.choices[0].delta.reasoning_content) { $reasoned = $true }
    $text += $event.choices[0].delta.content
    if ($event.choices[0].finish_reason -eq 'stop') { $finished = $true }
}
if ($text -notmatch '\bParis\b' -or -not $finished -or -not $done -or $reasoned) {
    throw "SSE completion validation failed: stop=$finished, done=$done, reasoning=$reasoned, answer=$text"
}
$records += @{name='stream';raw=$response.Content}
Write-Host 'SSE answer Paris, stop and DONE passed.'

$toolBody = @{
    model=$ModelId;stream=$false;max_tokens=128;temperature=0;chat_template_kwargs=$thinkingOff
    messages=@(@{role='user';content='Call get_weather with city Hangzhou. Do not invent weather or answer without the function.'})
    tools=@(@{type='function';function=@{name='get_weather';description='Get weather for a city';parameters=@{type='object';properties=@{city=@{type='string'}};required=@('city')}}})
    tool_choice='auto'
}
try {
    $toolResponse = Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body ($toolBody | ConvertTo-Json -Depth 12 -Compress) -TimeoutSec 180
} catch {
    if ($model.supports_tools -or -not $_.Exception.Response -or [int]$_.Exception.Response.StatusCode -ne 400) { throw }
    $toolResponse = $null
}
if ($model.supports_tools) {
    $records += @{name='tool-call';response=$toolResponse}
    if ($toolResponse.choices[0].finish_reason -ne 'tool_calls') { throw 'Expected tool_calls finish reason.' }
    $call = $toolResponse.choices[0].message.tool_calls[0]
    if ($call.function.name -ne 'get_weather' -or ($call.function.arguments | ConvertFrom-Json).city -ne 'Hangzhou') { throw 'Invalid generated function call.' }
    Write-Host 'Generated get_weather(Hangzhou) tool call passed.'
    $streamToolBody = $toolBody.Clone()
    $streamToolBody.stream = $true
    $streamTool = Invoke-WebRequest -UseBasicParsing $url -Method Post -ContentType 'application/json' -Body ($streamToolBody | ConvertTo-Json -Depth 12 -Compress) -TimeoutSec 180
    $streamCalls = @()
    $toolFinished = $false
    $toolDone = $false
    foreach ($line in ($streamTool.Content -split "`n")) {
        if (-not $line.StartsWith('data: ')) { continue }
        $payload = $line.Substring(6).Trim()
        if ($payload -eq '[DONE]') { $toolDone = $true; continue }
        $event = $payload | ConvertFrom-Json
        if ($event.error -or $event.model -ne $ModelId -or $event.choices[0].delta.reasoning_content) {
            throw 'Unexpected tool stream event.'
        }
        if ($event.choices[0].delta.tool_calls) { $streamCalls += $event.choices[0].delta.tool_calls }
        if ($event.choices[0].finish_reason -eq 'tool_calls') { $toolFinished = $true }
    }
    if (-not $toolFinished -or -not $toolDone -or $streamCalls.Count -ne 1 -or
        $streamCalls[0].function.name -ne 'get_weather' -or
        ($streamCalls[0].function.arguments | ConvertFrom-Json).city -ne 'Hangzhou') {
        throw 'Streamed tool call validation failed.'
    }
    $records += @{name='stream-tool-call';raw=$streamTool.Content}
    Write-Host 'Streamed tool call, tool_calls finish reason and DONE passed.'
    $continuation = @{
        model=$ModelId;stream=$false;max_tokens=64;temperature=0;chat_template_kwargs=$thinkingOff
        messages=@(
            $toolBody.messages[0]
            $toolResponse.choices[0].message
            @{role='tool';tool_call_id=$call.id;content='{"city":"Hangzhou","temperature_c":23,"condition":"sunny"}'}
            @{role='user';content='According to the tool result, what is the temperature in Celsius? Reply with only the number.'}
        )
        tools=$toolBody.tools
        tool_choice='none'
    }
    $continued = Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body ($continuation | ConvertTo-Json -Depth 16 -Compress) -TimeoutSec 180
    $records += @{name='tool-result-continuation';response=$continued}
    $message = $continued.choices[0].message
    if ($message.content.Trim() -ne '23' -or $message.tool_calls -or
        $message.reasoning_content) { throw 'Tool result continuation failed.' }
    Write-Host 'Tool result continuation returned 23 with tools disabled.'
} else {
    if ($null -ne $toolResponse) { throw 'Expected unsupported tool request to return HTTP 400.' }
    $records += @{name='tools-unsupported';status=400;model=$ModelId}
    Write-Host 'Unsupported tool request rejected with HTTP 400.'
}

$historyBody = @{
    model=$ModelId;stream=$false;max_tokens=128;temperature=0;chat_template_kwargs=$thinkingOff
    messages=@(
        @{role='user';content='My favorite city is Lisbon.'}
        @{role='assistant';content='Noted.';reasoning_content='PRIVATE_HISTORY_MARKER'}
        @{role='user';content='What is my favorite city?'}
    )
}
$history = Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body ($historyBody | ConvertTo-Json -Depth 12 -Compress) -TimeoutSec 120
$records += @{name='history-replay';response=$history}
$message = $history.choices[0].message
if ($history.model -ne $ModelId -or $history.choices[0].finish_reason -ne 'stop' -or
    $message.content -notmatch '\bLisbon\b' -or $message.tool_calls -or
    $message.reasoning_content -or $message.content -like '*PRIVATE_HISTORY_MARKER*') {
    throw "Historical request state isolation failed: $($history.choices[0] | ConvertTo-Json -Depth 8 -Compress)"
}
$records | ConvertTo-Json -Depth 16 | Set-Content (Join-Path $evidence 'protocol-live.json') -Encoding UTF8
Write-Host 'History replay recalled Lisbon without replaying private reasoning or emitting a tool call.' -ForegroundColor Green