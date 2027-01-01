param(
    [int]$Port = 18080,
    [ValidateRange(1, 10000)][int]$AbortDelayMs = 100,
    [string]$OutputDir = (Join-Path ([IO.Path]::GetTempPath()) ('echo-disconnect-live-' + [guid]::NewGuid()))
)
$ErrorActionPreference = 'Stop'
$evidence = $OutputDir
New-Item -ItemType Directory -Force $evidence | Out-Null
Write-Host "Results directory: $evidence"
$model = 'minicpm5-2b-npu'
$thinkingOff = @{enable_thinking=$false}
$body = @{
    model=$model;stream=$true;max_tokens=512;temperature=0
    chat_template_kwargs=$thinkingOff
    messages=@(@{role='user';content='Count from 1 to 200, separated by spaces.'})
} | ConvertTo-Json -Depth 8 -Compress
$bytes = [Text.Encoding]::UTF8.GetBytes($body)
$header = "POST /v1/chat/completions HTTP/1.1`r`nHost: 127.0.0.1:$Port`r`nContent-Type: application/json`r`nContent-Length: $($bytes.Length)`r`nConnection: close`r`n`r`n"
$client = New-Object Net.Sockets.TcpClient
try {
    $client.Connect('127.0.0.1',$Port)
    $stream = $client.GetStream()
    $headerBytes = [Text.Encoding]::ASCII.GetBytes($header)
    $stream.Write($headerBytes,0,$headerBytes.Length)
    $stream.Write($bytes,0,$bytes.Length)
    $stream.Flush()
    # This fixture intentionally disconnects before waiting for generated output.
    if ($client.Client.Poll($AbortDelayMs * 1000, [Net.Sockets.SelectMode]::SelectRead)) {
        throw 'Output or EOF arrived before disconnect; not pre-output evidence.'
    }
    $abortUtc = [DateTime]::UtcNow.ToString('o')
    $client.Client.Shutdown([Net.Sockets.SocketShutdown]::Both)
} finally { $client.Dispose() }

$recovery = @{
    model=$model;stream=$false;max_tokens=128;temperature=0
    chat_template_kwargs=$thinkingOff
    messages=@(@{role='user';content='What is the capital of France?'})
} | ConvertTo-Json -Depth 8 -Compress
$watch = [Diagnostics.Stopwatch]::StartNew()
$answer = Invoke-RestMethod "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $recovery -TimeoutSec 120
$watch.Stop()
if ($answer.model -ne $model -or $answer.choices[0].finish_reason -ne 'stop' -or
    $answer.choices[0].message.content -notmatch '\bParis\b' -or $answer.choices[0].message.reasoning_content) {
    throw "Expected a completed recovery answer containing Paris without thinking: $($answer.choices[0] | ConvertTo-Json -Depth 8 -Compress)"
}
@{
    model=$model;abortDelayMs=$AbortDelayMs;abortUtc=$abortUtc
    recoverySeconds=$watch.Elapsed.TotalSeconds;response=$answer
    scope='Real pre-output socket shutdown and successful recovery only; no hardware-idle assertion.'
} | ConvertTo-Json -Depth 12 | Set-Content (Join-Path $evidence 'disconnect-live.json') -Encoding UTF8
Write-Host "Pre-output disconnect and recovery passed ($([Math]::Round($watch.Elapsed.TotalSeconds,2))s). Not instant NPU interruption evidence."