param(
    [Parameter(Mandatory)][string]$Cmake,
    [Parameter(Mandatory)][string]$CrtDirectory,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [Parameter(Mandatory)][string]$Python,
    [switch]$Candidate
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$git = (Get-Command git -CommandType Application | Select-Object -First 1).Source

function Get-SourceState {
    $revision = & $git --no-pager -C $root rev-parse --verify --quiet HEAD
    if ($LASTEXITCODE -ne 0) { $revision = $null }
    $changes = @(& $git --no-pager -C $root status --porcelain=v1 --untracked-files=all)
    if ($LASTEXITCODE -ne 0) { throw 'Cannot determine source worktree status.' }
    return @{ revision = $revision; clean = [bool]($revision -and $changes.Count -eq 0) }
}

$source = Get-SourceState
if (-not $Candidate -and -not $source.clean) {
    throw 'Versioned packaging requires a clean Git commit. Use -Candidate for an unversioned or modified worktree.'
}
$preset = (Get-Content -Raw -LiteralPath (Join-Path $root 'CMakePresets.json') | ConvertFrom-Json).configurePresets |
    Where-Object name -eq 'windows-release'
$runtime = Split-Path ($preset.cacheVariables.OpenVINOGenAI_DIR.Replace('${sourceDir}', $root)) -Parent
$sdk = Split-Path $runtime -Parent
$tbb = Join-Path $runtime '3rdparty\tbb'
$output = [IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory))
if (Test-Path -LiteralPath $output) { throw "Expected a new package output directory: $output" }
$build = Join-Path $output 'build'
$cmakePath = (Resolve-Path -LiteralPath $Cmake).ProviderPath
$ctest = Join-Path (Split-Path $cmakePath -Parent) 'ctest.exe'
$pythonPath = (Resolve-Path -LiteralPath $Python).ProviderPath
$crtNames = @('concrt140.dll', 'msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll',
    'msvcp140_atomic_wait.dll', 'msvcp140_codecvt_ids.dll', 'vccorlib140.dll',
    'vcruntime140.dll', 'vcruntime140_1.dll', 'vcruntime140_threads.dll')
$crtFiles = @($crtNames | ForEach-Object { Join-Path $CrtDirectory $_ })
foreach ($file in @($cmakePath, $ctest, $pythonPath) + $crtFiles) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing package prerequisite: $file" }
}
$stage = Join-Path $output 'EchoLM'
$bin = Join-Path $stage 'bin'
$catalog = Get-Content -Raw -LiteralPath (Join-Path $root 'model_list.json') | ConvertFrom-Json
$info = Get-Content -Raw -LiteralPath (Join-Path $root 'model_info.json') | ConvertFrom-Json
$tags = @()
foreach ($family in $catalog.models.PSObject.Properties) {
    foreach ($variant in $family.Value.PSObject.Properties) {
        $tag = "$($family.Name):$($variant.Name)"
        $tags += $tag
        $entry = $variant.Value
        if ($entry.files -ccontains 'echo-metadata.json' -or $entry.files -ccontains 'echo-runtime.json' -or
            -not $entry.params -or -not $entry.default_context_length) {
            throw "Expected an original-export file list, default context and NPU params for $tag"
        }
        $records = $info.PSObject.Properties[$tag]
        if (-not $records -or ($entry.files.Count -ne $records.Value.Count) -or
            (Compare-Object ($entry.files | Sort-Object) ($records.Value.path | Sort-Object) -CaseSensitive)) {
            throw "model_list.json and model_info.json files differ for $tag"
        }
    }
}
if (Compare-Object ($tags | Sort-Object) ($info.PSObject.Properties.Name | Sort-Object) -CaseSensitive) {
    throw 'model_list.json and model_info.json variants differ'
}
$dependencyArgs = @()
foreach ($name in @('FETCHCONTENT_SOURCE_DIR_BOOST', 'FETCHCONTENT_SOURCE_DIR_JSON')) {
    $localSource = $preset.cacheVariables.$name.Replace('${sourceDir}', $root)
    if (-not (Test-Path -LiteralPath $localSource -PathType Container)) {
        $dependencyArgs += "-D${name}:PATH="
    }
}
$packageTests = @('core', 'protocol', 'model_metadata', 'transport', 'context_capacity', 'pull', 'model_list', 'repl')
$testFilter = '^(' + ($packageTests -join '|') + ')$'
Push-Location $root
try {
    & $cmakePath --preset $preset.name -B $build '-DECHO_BUILD_TESTS=ON' "-DPython3_EXECUTABLE=$pythonPath" @dependencyArgs
    if ($LASTEXITCODE -ne 0) { throw 'Clean Echo configuration failed.' }
    & $cmakePath --build $build --config Release --parallel 2 --target elm echo_core_tests `
        echo_protocol_tests echo_model_metadata_tests echo_transport_fixture echo_context_capacity_tests
    if ($LASTEXITCODE -ne 0) { throw 'Echo Release build failed.' }
    $testList = & $ctest --test-dir $build -C Release -R $testFilter --show-only=json-v1
    if ($LASTEXITCODE -ne 0) { throw 'Cannot enumerate the release tests.' }
    $tests = @(($testList | Out-String | ConvertFrom-Json).tests.name)
    foreach ($required in $packageTests) {
        if ($required -cnotin $tests) { throw "Required release test not registered: $required" }
    }
    & $ctest --test-dir $build -C Release -R $testFilter --output-on-failure --no-tests=error --timeout 90
    if ($LASTEXITCODE -ne 0) { throw 'Echo Release tests failed.' }
} finally {
    Pop-Location
}

$currentSource = Get-SourceState
if ($currentSource.revision -ne $source.revision -or (-not $Candidate -and -not $currentSource.clean)) {
    throw 'The source baseline changed during the build. Package from a fresh output directory.'
}

foreach ($path in @($bin, (Join-Path $stage 'licenses'))) {
    New-Item -ItemType Directory -Path $path | Out-Null
}
& $cmakePath --install $build --config Release --prefix $stage
if ($LASTEXITCODE -ne 0) { throw 'Echo staging install failed.' }

function Copy-NewFile($Source, $DestinationDirectory) {
    $name = Split-Path $Source -Leaf
    $destination = Join-Path $DestinationDirectory $name
    if (Test-Path -LiteralPath $destination) { throw "Duplicate package file: $destination" }
    Copy-Item -LiteralPath $Source -Destination $destination
}

foreach ($name in @('openvino_genai.dll', 'openvino_tokenizers.dll', 'tbb12.dll')) {
    if (-not (Test-Path -LiteralPath (Join-Path $bin $name) -PathType Leaf)) {
        throw "Echo staging install is missing $name"
    }
}
foreach ($dll in $crtFiles) { Copy-NewFile $dll $bin }
foreach ($file in (Get-ChildItem -LiteralPath (Join-Path $sdk 'docs\licensing') -File)) {
    Copy-NewFile $file.FullName (Join-Path $stage 'licenses')
}
Copy-NewFile (Join-Path $tbb 'TBB-LICENSE') (Join-Path $stage 'licenses')
$tokenizerNotices = New-Item -ItemType Directory -Path (Join-Path $stage 'licenses\openvino_tokenizers')
foreach ($name in @('LICENSE', 'third-party-programs.txt')) {
    Copy-NewFile (Join-Path $sdk "docs\openvino_tokenizers\$name") $tokenizerNotices.FullName
}
Copy-NewFile (Join-Path $root 'LICENSE') $stage
Copy-NewFile (Join-Path $root 'licenses\Boost-LICENSE.txt') (Join-Path $stage 'licenses')
foreach ($name in @('user-guide.md', 'user-guide_zh.md')) {
    Copy-NewFile (Join-Path $root "docs\$name") $stage
}

$oldPath = $env:PATH
Push-Location $output
try {
    $env:PATH = Join-Path $env:SystemRoot 'System32'
    $elm = Join-Path $bin 'elm.exe'
    $versionText = & $elm --version
    $productVersion = (Get-Item -LiteralPath $elm).VersionInfo.ProductVersion
    if ($LASTEXITCODE -ne 0 -or -not $productVersion -or
        ($versionText -join "`n") -cne "elm $productVersion") {
        throw 'Staged CLI version does not match the Windows product version.'
    }
    $helpText = & $elm serve --help
    if ($LASTEXITCODE -ne 0 -or ($helpText -join "`n") -notmatch 'Usage: elm serve') {
        throw 'Staged server CLI smoke check failed.'
    }
    $oldModelPath = $env:ECHO_MODEL_PATH
    try {
        $env:ECHO_MODEL_PATH = Join-Path $stage 'pull-smoke-library'
        $pullPlan = & $elm pull 'lfm2.5:1.2b' --dry-run
        if ($LASTEXITCODE -ne 0 -or ($pullPlan -join "`n") -notmatch 'Total download: up to ' -or
            (Test-Path -LiteralPath $env:ECHO_MODEL_PATH)) {
            throw 'Staged model pull preview smoke check failed.'
        }
    } finally {
        $env:ECHO_MODEL_PATH = $oldModelPath
    }
} finally {
    $env:PATH = $oldPath
    Pop-Location
}

$kind = if ($Candidate) { 'candidate' } else { 'versioned-build' }
[ordered]@{
    package_kind = $kind
    source_revision = $source.revision
    source_clean = $source.clean -and $currentSource.clean
    build_configuration = 'Release'
    cmake_version = (Get-Item -LiteralPath $cmakePath).VersionInfo.FileVersion
    sdk = Split-Path $sdk -Leaf
    ctest_suites = $tests
    staged_cli_smoke = 'passed'
    hardware_acceptance = 'not run'
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $stage 'build-info.json') -Encoding ASCII
$manifest = Join-Path $stage 'SHA256SUMS.txt'
Get-ChildItem -LiteralPath $stage -Recurse -File | Sort-Object FullName | ForEach-Object {
    '{0}  {1}' -f (Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant(),
        $_.FullName.Substring($stage.Length + 1).Replace('\', '/')
} | Set-Content -LiteralPath $manifest -Encoding ASCII
$zipName = if ($Candidate) { 'EchoLM-win-x64-candidate.zip' } else { 'EchoLM-win-x64.zip' }
$zip = Join-Path $output $zipName
$pendingZip = Join-Path $output 'EchoLM-pending.zip'
try {
    Compress-Archive -LiteralPath $stage -DestinationPath $pendingZip
    Move-Item -LiteralPath $pendingZip -Destination $zip
} finally {
    if (Test-Path -LiteralPath $pendingZip) { Remove-Item -LiteralPath $pendingZip }
}
Get-FileHash -LiteralPath $zip -Algorithm SHA256
