param(
    [Parameter(Mandatory=$true)][string]$Output,
    [Parameter(Mandatory=$true)][int]$ServerPid,
    [ValidateRange(1,600)][int]$Samples=180
)
$ErrorActionPreference='Stop'
$sets=Get-Counter -ListSet * | Where-Object { $_.CounterSetName -match 'GPU Engine|NPU|Neural' }
$paths=@($sets | ForEach-Object {$_.Paths} | Where-Object {$_ -match 'Utilization Percentage$'} | Select-Object -Unique)
if (-not $paths.Count) { throw 'Device counters unavailable; idle cannot be verified.' }
$file=[IO.File]::Open($Output,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::ReadWrite)
$writer=New-Object IO.StreamWriter($file,(New-Object Text.UTF8Encoding($false)))
try {
    $writer.WriteLine((@{event='metadata';serverPid=$ServerPid;paths=$paths;intervalSeconds=1} | ConvertTo-Json -Compress))
    $writer.Flush()
    $ready=$false
    Get-Counter -Counter $paths -SampleInterval 1 -MaxSamples $Samples | ForEach-Object {
        $sample=$_
        $entries=@($sample.CounterSamples | Where-Object {$_.InstanceName -match "^pid_$($ServerPid)_"} | ForEach-Object {
            @{instance=$_.InstanceName;value=$_.CookedValue;status=$_.Status;path=$_.Path}
        })
        $writer.WriteLine((@{event='sample';utc=$sample.Timestamp.ToUniversalTime().ToString('o');counters=$entries} | ConvertTo-Json -Depth 4 -Compress))
        $writer.Flush()
        if (-not $ready) { [Console]::WriteLine('READY'); [Console]::Out.Flush(); $ready=$true }
    }
} finally { $writer.Dispose() }