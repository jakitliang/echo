param([int]$Port = 18080)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$evidence = Join-Path $root 'data\verification'
New-Item -ItemType Directory -Force $evidence | Out-Null
$body = @{
    model='qwen3-4b-npu';stream=$true;max_tokens=512;temperature=0
    messages=@(@{role='user';content='Count from 1 to 200, separated by spaces.'})
    chat_template_kwargs=@{enable_thinking=$false}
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
    [Threading.Tasks.Task]::Delay(1000).Wait()
    if ($client.Available -ne 0) { throw 'Output arrived before disconnect; not pre-output evidence.' }
    $abortUtc = [DateTime]::UtcNow.ToString('o')
    $client.Client.Shutdown([Net.Sockets.SocketShutdown]::Both)
} finally { $client.Dispose() }

$recovery = @{
    model='qwen3-4b-npu';stream=$false;max_tokens=32;temperature=0
    messages=@(@{role='user';content='What is 1+1? Reply with only the final number.'})
} | ConvertTo-Json -Depth 8 -Compress
$watch = [Diagnostics.Stopwatch]::StartNew()
$answer = Invoke-RestMethod "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $recovery -TimeoutSec 120
$watch.Stop()
if ($answer.choices[0].message.content.Trim() -ne '2') { throw 'Recovery answer was not 2.' }
@{
    abortUtc=$abortUtc;recoverySeconds=$watch.Elapsed.TotalSeconds;response=$answer
    scope='Real pre-output socket shutdown and successful recovery only; no hardware-idle assertion.'
} | ConvertTo-Json -Depth 12 | Set-Content (Join-Path $evidence 'disconnect-live.json') -Encoding UTF8
Write-Host "Pre-output disconnect followed by recovery 2 passed ($([Math]::Round($watch.Elapsed.TotalSeconds,2))s). Not instant NPU interruption evidence."