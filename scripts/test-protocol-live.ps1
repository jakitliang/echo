param([int]$Port = 18080)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$evidence = Join-Path $root 'data\verification'
New-Item -ItemType Directory -Force $evidence | Out-Null
$url = "http://127.0.0.1:$Port/v1/chat/completions"
$records = @()

$streamBody = @{
    model='qwen3-4b-npu';messages=@(@{role='user';content='What is 1+1? Reply with only the final number.'})
    stream=$true;max_tokens=32;temperature=0;chat_template_kwargs=@{enable_thinking=$false}
}
$response = Invoke-WebRequest -UseBasicParsing $url -Method Post -ContentType 'application/json' -Body ($streamBody | ConvertTo-Json -Depth 12 -Compress) -TimeoutSec 120
$text = ''; $finished = $false; $done = $false
foreach ($line in ($response.Content -split "`n")) {
    if (-not $line.StartsWith('data: ')) { continue }
    $payload = $line.Substring(6).Trim()
    if ($payload -eq '[DONE]') { $done = $true; continue }
    $event = $payload | ConvertFrom-Json
    if ($event.error) { throw 'SSE error event.' }
    if ($event.choices[0].delta.reasoning_content) { throw 'Unexpected SSE reasoning.' }
    $text += $event.choices[0].delta.content
    if ($event.choices[0].finish_reason -eq 'stop') { $finished = $true }
}
if ($text.Trim() -ne '2' -or -not $finished -or -not $done) { throw 'SSE completion validation failed.' }
$records += @{name='stream';raw=$response.Content}
Write-Host 'SSE answer 2, stop and DONE passed.'

$toolBody = @{
    model='qwen3-4b-npu';stream=$false;max_tokens=128;temperature=0
    chat_template_kwargs=@{enable_thinking=$false}
    messages=@(@{role='user';content='Call get_weather with city Hangzhou. Do not invent weather or answer without the function.'})
    tools=@(@{type='function';function=@{name='get_weather';description='Get weather for a city';parameters=@{type='object';properties=@{city=@{type='string'}};required=@('city')}}})
    tool_choice='auto'
}
$toolResponse = Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body ($toolBody | ConvertTo-Json -Depth 12 -Compress) -TimeoutSec 180
$records += @{name='tool-call';response=$toolResponse}
if ($toolResponse.choices[0].finish_reason -ne 'tool_calls') { throw 'Expected tool_calls finish reason.' }
$call = $toolResponse.choices[0].message.tool_calls[0]
if ($call.function.name -ne 'get_weather' -or ($call.function.arguments | ConvertFrom-Json).city -ne 'Hangzhou') { throw 'Invalid generated function call.' }
Write-Host 'Generated get_weather(Hangzhou) tool call passed.'

$continuation = @{
    model='qwen3-4b-npu';stream=$false;max_tokens=64;temperature=0
    chat_template_kwargs=@{enable_thinking=$false}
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
$records | ConvertTo-Json -Depth 16 | Set-Content (Join-Path $evidence 'protocol-live.json') -Encoding UTF8
if ($continued.choices[0].message.content.Trim() -ne '23' -or $continued.choices[0].message.tool_calls -or $continued.choices[0].message.reasoning_content) { throw 'Tool result continuation failed.' }
Write-Host 'Tool result continuation returned 23 with tools disabled.'

$historyBody = @{
    model='qwen3-4b-npu';stream=$false;max_tokens=32;temperature=0
    messages=@(
        @{role='user';content='What is 1+1?'}
        @{role='assistant';content='2';reasoning_content='Previous private reasoning, not to replay.'}
        @{role='user';content='Now what is 2+3? Reply with only the final number.'}
    )
}
$history = Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body ($historyBody | ConvertTo-Json -Depth 12 -Compress) -TimeoutSec 120
$records += @{name='history-after-tools';response=$history}
if ($history.choices[0].message.content.Trim() -ne '5' -or $history.choices[0].message.reasoning_content -or $history.choices[0].message.tool_calls) { throw 'Historical request state isolation failed.' }
$records | ConvertTo-Json -Depth 16 | Set-Content (Join-Path $evidence 'protocol-live.json') -Encoding UTF8
Write-Host 'History replay after tools passed with answer 5; no reasoning or tool leakage.' -ForegroundColor Green