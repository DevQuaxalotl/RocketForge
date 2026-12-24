# Build ForgeTrainingTests and (optionally) ForgeGUI + ForgeConsoleTrainer in the forge preset's tree, then run the tests.
# Run from any directory — the script locates the repo root automatically.
# Requires Visual Studio 2022 (any edition, or Build Tools) with the C++ workload: tools/setup/install_build_tools.ps1 installs it.
# GUI build additionally requires Qt 6.10.2 at C:/Qt/6.10.2/msvc2022_64 (or wherever QTDIR points): tools/setup/install_qt.ps1 installs it.
#
# Usage (from repo root):
#   powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1                          # configure + build tests + run tests
#   powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -SkipConfig              # skip the forge configure (faster when no new files added)
#   powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -BuildGui                # also build ForgeGUI and its ForgeConsoleTrainer
#   powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -BuildGui -SkipConfig    # build GUI + skip the configure
#   powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -Filter GAE              # run only tests whose name contains "GAE"
#   powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -Shards 1                 # run the tests in one process (default: 4 parallel shards, or one process with -Filter)
#   powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -All                      # also run the slow suites, which a default run skips; do this before a commit
#   powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -CTest                   # run through CTest (per-test process + timeout; slower, catches hangs)
#   powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -CTest -Filter "^GAE\."  # with -CTest, -Filter is a CTest regex (-R)

param(
    [switch]$SkipConfig,
    [switch]$BuildGui,
    [string]$Filter = "",
    [switch]$CTest,
    [int]$Shards = 0,
    [switch]$All
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

. (Join-Path $PSScriptRoot "VsDevEnv.ps1")
$vcvarsPath = Get-VcvarsPath

$buildDir = Join-Path $repoRoot "out\build\forge"

# Run a command inside the VS2022 x64 developer environment.
# Output goes directly to the console; check $LASTEXITCODE in the caller.
function Invoke-VsCmd {
    param([string]$Command)
    cmd /c "`"$vcvarsPath`" && $Command"
}

# Prints the engines line CMake wrote at configure time, so a build that skips the configure still reports it.
function Write-EnginesLine {
    $enginesFile = Join-Path $buildDir "engines.txt"
    if (Test-Path $enginesFile) { Write-Host (Get-Content $enginesFile -TotalCount 1) -ForegroundColor Cyan }
}

function Test-GTestFilter {
    param([string]$Executable, [string]$Pattern)
    $selected = & $Executable --gtest_list_tests "--gtest_filter=$Pattern" | Where-Object { $_ -match '^\s{2}\S' }
    if ($LASTEXITCODE -ne 0) { throw "Listing tests in $Executable failed (exit $LASTEXITCODE)" }
    return [bool]$selected
}

# Suites that take a large share of the run and only matter when the learner's numbers or the param-test code change.
# A default run skips them; -All runs them.
$slowSuites = @("GoldenUpdate", "ParamTestRun")

# Splits the suites into contiguous blocks with about the same number of tests, and returns one gtest filter per block.
# Contiguous blocks keep each shard in the single-process order, which some CUDA tests depend on:
# gtest's own round-robin sharding put RecentPolicyEnsemble right before GroupStepGraph, and RecapturesReuseTheirMemory failed.
function Get-ShardFilters {
    param([string]$Executable, [int]$ShardCount)

    $suites = @()
    foreach ($line in (& $Executable --gtest_list_tests)) {
        if ($line -match '^(\S+)\.(\s+#.*)?$') {
            $suites += [pscustomobject]@{ Name = $Matches[1]; Tests = 0 }
        } elseif ($line -match '^\s{2}\S') {
            $suites[-1].Tests++
        }
    }

    if (-not $All) { $suites = @($suites | Where-Object { $slowSuites -notcontains $_.Name }) }

    $totalTests = ($suites | Measure-Object Tests -Sum).Sum
    $names = @(1..$ShardCount | ForEach-Object { New-Object System.Collections.Generic.List[string] })
    $shardIndex = 0
    $testsBefore = 0
    foreach ($suite in $suites) {
        $shardEnd = $totalTests * ($shardIndex + 1) / $ShardCount
        if ($testsBefore -ge $shardEnd -and $shardIndex -lt $ShardCount - 1) { $shardIndex++ }

        $names[$shardIndex].Add("$($suite.Name).*")
        $testsBefore += $suite.Tests
    }

    return $names | Where-Object { $_.Count -gt 0 } | ForEach-Object { $_ -join ":" }
}

# Runs the test exe as parallel shards, one log per shard, and returns the worst exit code.
# A failing shard's log is printed so the failure and its context are visible.
function Invoke-ShardedTests {
    param([string]$Executable, [string[]]$Arguments, [int]$ShardCount)

    $logDir = Join-Path $buildDir "test_shards"
    New-Item -ItemType Directory -Force $logDir | Out-Null

    $filters = @(Get-ShardFilters $Executable $ShardCount)
    $shards = foreach ($index in 0..($filters.Count - 1)) {
        $log = Join-Path $logDir "shard$index.log"
        $shardArguments = ($Arguments + "--gtest_filter=$($filters[$index])") -join " "

        $process = Start-Process $Executable -ArgumentList $shardArguments -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
        $null = $process.Handle
        [pscustomobject]@{ Index = $index; Process = $process; Log = $log }
    }

    $worstExitCode = 0
    foreach ($shard in $shards) {
        $shard.Process.WaitForExit()
        $exitCode = $shard.Process.ExitCode
        $summary = Get-Content $shard.Log | Where-Object { $_ -match '^\[  (PASSED|SKIPPED|FAILED)\s+\]' }
        Write-Host "Shard $($shard.Index + 1)/$($shards.Count): exit $exitCode"
        $summary | ForEach-Object { Write-Host "  $_" }

        if ($exitCode -ne 0) {
            Write-Host "`n--- Shard $($shard.Index + 1) log ---" -ForegroundColor Yellow
            Get-Content $shard.Log, "$($shard.Log).err" | Write-Host
            $worstExitCode = $exitCode
        }
    }

    return $worstExitCode
}

Push-Location $repoRoot
try {
    if (-not $SkipConfig) {
        Write-Host "`n==> Configuring forge preset..." -ForegroundColor Cyan
        Invoke-VsCmd "cmake --preset forge"
        if ($LASTEXITCODE -ne 0) { Write-Error "cmake configure (forge) failed (exit $LASTEXITCODE)"; exit $LASTEXITCODE }
    }
    Write-EnginesLine

    # --- Tests build ---

    $jobs = Get-BuildParallelism
    Write-Host "`n==> Building ForgeTrainingTests with $jobs parallel jobs, sized to free memory..." -ForegroundColor Cyan
    Invoke-VsCmd "cmake --build --preset build-tests --target ForgeTrainingTests --parallel $jobs"
    if ($LASTEXITCODE -ne 0) { Write-Error "Build (ForgeTrainingTests) failed (exit $LASTEXITCODE)"; exit $LASTEXITCODE }

    $testExe = Join-Path $buildDir "ForgeTrainingTests.exe"
    if (-not (Test-Path $testExe)) {
        Write-Error "Test executable not found: $testExe"
        exit 1
    }

    Write-Host "`n==> Running tests..." -ForegroundColor Cyan
    if ($CTest) {
        # The label limits the run to the target built above: bot test exes share this build tree but aren't built here.
        # The tests preset fails the run when -R matches nothing.
        $ctestCommand = "ctest --preset tests -L ForgeTrainingTests"
        if ($Filter) { $ctestCommand += " -R `"$Filter`"" }
        Invoke-VsCmd $ctestCommand
    } else {
        # Plain text matches as a substring of Suite.Test; text with gtest pattern syntax (*, ?, :, or a leading -) passes through as a gtest filter.
        $gtestFilter = if (-not $Filter) { "" } elseif ($Filter -match '[\*\?:]|^-') { $Filter } else { "*$Filter*" }

        $runMain = $true
        $runBoundary = $true
        $gtestArgs = @("--gtest_brief=1")
        if ($gtestFilter) {
            $runMain = Test-GTestFilter $testExe $gtestFilter
            $runBoundary = Test-GTestFilter (Join-Path $buildDir "ForgePythonBoundaryTests.exe") $gtestFilter
            if (-not ($runMain -or $runBoundary)) {
                Write-Error "Filter '$Filter' matched no tests."
                exit 1
            }
            $gtestArgs += "--gtest_filter=$gtestFilter"
        } elseif (-not $All) {
            $gtestArgs += "--gtest_filter=-" + (($slowSuites | ForEach-Object { "$_.*" }) -join ":")
        }

        if ($runMain) {
            # Four shards run the suite in about a third of the single-process time; a filtered run is short enough for one.
            $shardCount = if ($gtestFilter) { 1 } elseif ($Shards -gt 0) { $Shards } else { [math]::Min(4, [Environment]::ProcessorCount) }
            if ($shardCount -gt 1) {
                Write-Host "Running $shardCount shards in parallel$(if (-not $All) { ', without the slow suites (-All runs them)' })..."
                $shardExitCode = Invoke-ShardedTests $testExe @($gtestArgs | Where-Object { $_ -notlike "--gtest_filter=*" }) $shardCount
                if ($shardExitCode -ne 0) { exit $shardExitCode }
            } else {
                & $testExe @gtestArgs
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            }
        }
        if ($runBoundary) {
            # CTest supplies the isolated SDK and viewer environment for the adapter process.
            Invoke-VsCmd 'ctest --preset tests -R "^PythonBoundary$"'
        }
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    # --- GUI build (optional) ---

    if ($BuildGui) {
        if (-not (Test-Path (Join-Path $buildDir "ForgeGUI"))) {
            Write-Error "ForgeGUI isn't in this build because the configure didn't find Qt. Install it with tools/setup/install_qt.ps1 or set QTDIR, then rerun without -SkipConfig."
            exit 1
        }

        # When new files are added via GLOB, the AUTOMOC cache can go stale even after a fresh
        # configure — new Q_OBJECT classes compile fine but their moc symbols are never linked,
        # producing cryptic LNK2001 errors. Clearing the autogen dir forces a full AUTOMOC
        # re-scan (~1s overhead) and only runs on full-configure builds where new files may exist.
        if (-not $SkipConfig) {
            $autogenDir = Join-Path $buildDir "ForgeGUI\ForgeGUI_autogen"
            if (Test-Path $autogenDir) {
                Write-Host "`n==> Clearing AUTOMOC cache (new files may have been added)..." -ForegroundColor Cyan
                Remove-Item -Recurse -Force $autogenDir
            }
        }

        $jobs = Get-BuildParallelism
        Write-Host "`n==> Building ForgeGUI + ForgeConsoleTrainer with $jobs parallel jobs, sized to free memory..." -ForegroundColor Cyan
        Invoke-VsCmd "cmake --build --preset build-gui --target ForgeGUI ForgeConsoleTrainer --parallel $jobs"
        if ($LASTEXITCODE -ne 0) { Write-Error "Build (ForgeGUI + ForgeConsoleTrainer) failed (exit $LASTEXITCODE)"; exit $LASTEXITCODE }

        Write-Host "`n==> ForgeGUI + ForgeConsoleTrainer build succeeded." -ForegroundColor Green
    }
} finally {
    Pop-Location
}
