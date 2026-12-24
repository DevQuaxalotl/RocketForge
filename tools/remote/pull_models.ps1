<#
.SYNOPSIS
  Pull trained checkpoints from Cloudflare R2 back to the local Bots tree.

.DESCRIPTION
  The mirror of push_models.ps1.
  Loads R2 credentials from ~/.rocketforge_env and runs `rclone copy --update`
  (non-destructive: never deletes local files, never overwrites a newer local file).
  Safe to run repeatedly.

  A preset's settings file that exists here is never replaced:
  with -Agent, it only gets the progress a remote run recorded in R2's copy, and every other local edit stays.
  To take R2's queue instead, delete or rename the local file first.
  A checkpoint whose upload was cut off is skipped and named.

  With no arguments it pulls the entire Bots tree.
  -Agent pulls that agent's whole Models tree.
  -Agent -TrainingOnly pulls only what the agent's stage queue needs,
  as listed by the built ForgeConsoleTrainer (`sync-manifest`):
  the build's metadata, then the queue's segments,
  the lineage's recent-policy and skill-benchmark pools, and the static opponents.

  The preset is always named explicitly (-Preset, else main) rather than following the GUI's selection,
  and the settings file is whatever the trainer's `settings-path` reports for it.

.PARAMETER Agent
  Pull only this agent. Required with -TrainingOnly. Default: pull the whole Bots tree.

.PARAMETER Preset
  Training preset whose settings file and stage queue to pull. Default: main (forge_settings.json).
  Used with -Agent.

.PARAMETER TrainingOnly
  With -Agent: pull only the files the agent's stage queue needs
  (two passes: build metadata, then the full manifest).

.PARAMETER TempCheckpoints
  With -TrainingOnly: also pull the newest remote autosave (temp_checkpoints/) of each queue segment,
  so a running pod's latest model can be tested locally, or a crashed run recovered.
  The GUI (RLBot export, Debug tab, benchmark) and a local resume pick it up when it is newer than the durable checkpoint.

.PARAMETER AllTempCheckpoints
  With -TempCheckpoints: pull every remote autosave of each queue segment instead of only the newest,
  so an earlier timestep is available to roll back to.
  The GUI and a local resume still use the newest autosave;
  to fall back, delete the newer timestep folders from the segment's local temp_checkpoints/
  (a later -TempCheckpoints pull brings the newest one back).

.PARAMETER Build
  Optional build name to pull instead of the preset's buildName. With -Agent
  alone it narrows the Models pull to that build's folder + builds.json.

.PARAMETER Bucket
  R2 bucket. Default: $env:R2_BUCKET, else "rocketforge-checkpoints".

.PARAMETER PlainProgress
  Print rclone progress as periodic one-line stats instead of -P's in-place redraw,
  for output that is piped into a log (the GUI's Remote Sync panel).

.EXAMPLE
  ./tools/remote/pull_models.ps1
  ./tools/remote/pull_models.ps1 -Agent example-agent
  ./tools/remote/pull_models.ps1 -Agent example-agent -TrainingOnly
  ./tools/remote/pull_models.ps1 -Agent example-agent -TrainingOnly -Preset sweep
  ./tools/remote/pull_models.ps1 -Agent example-agent -TrainingOnly -TempCheckpoints
  ./tools/remote/pull_models.ps1 -Agent example-agent -TrainingOnly -TempCheckpoints -AllTempCheckpoints
  ./tools/remote/pull_models.ps1 -Agent example-agent -Build MyBuild
#>
param(
    [string]$Agent  = "",
    [string]$Preset = "",
    [string]$Build  = "",
    [string]$Bucket = "",
    [switch]$TrainingOnly,
    [switch]$TempCheckpoints,
    [switch]$AllTempCheckpoints,
    [switch]$PlainProgress
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

. (Join-Path $PSScriptRoot "SyncCommon.ps1")

# --stats lines log at INFO by default, below rclone's NOTICE log level, so raise them to NOTICE.
# The outer @() keeps a one-element result an array: an if returning @('-P') yields the string '-P', which splats as '-' and 'P'.
$RcloneProgress = @(if ($PlainProgress) { '--stats', '2s', '--stats-one-line', '--stats-log-level', 'NOTICE' } else { '-P' })

function ConvertTo-BuildFolderName {
    param([string]$Name)

    $builder = [System.Text.StringBuilder]::new()
    $lastWasSeparator = $false

    foreach ($ch in $Name.ToCharArray()) {
        if ([char]::IsLetterOrDigit($ch)) {
            [void]$builder.Append($ch)
            $lastWasSeparator = $false
        }
        elseif ($ch -eq [char]'.' -and $builder.Length -gt 0 -and -not $lastWasSeparator) {
            [void]$builder.Append($ch)
            $lastWasSeparator = $false
        }
        elseif (-not $lastWasSeparator) {
            [void]$builder.Append('_')
            $lastWasSeparator = $true
        }
    }

    $value = $builder.ToString().Trim([char[]]@('_', '.'))
    if ([string]::IsNullOrWhiteSpace($value)) { return "V1" }
    return $value
}

function Resolve-BuildFolder {
    param([string]$ModelsRel, [string]$BuildName)

    $registryPath = Join-Path $RepoRoot (("$ModelsRel/builds.json") -replace '/', '\')
    if (Test-Path $registryPath) {
        try {
            $registry = Get-Content $registryPath -Raw | ConvertFrom-Json
            foreach ($entry in @($registry.builds)) {
                $entryBuildName = [string]$entry.build_name
                $entryFolderName = [string]$entry.folder_name
                if ($entryBuildName -eq $BuildName -or $entryFolderName -eq $BuildName) {
                    if (-not [string]::IsNullOrWhiteSpace($entryFolderName)) {
                        return $entryFolderName
                    }
                    return ConvertTo-BuildFolderName $entryBuildName
                }
            }
        }
        catch {
            Write-Warning "Could not read $registryPath to resolve -Build '$BuildName': $($_.Exception.Message)"
        }
    }

    return ConvertTo-BuildFolderName $BuildName
}

# rclone filter patterns treat these characters as glob syntax.
function ConvertTo-RcloneGlobLiteral {
    param([string]$Path)

    return ($Path -replace '([\\*?\[\]{}])', '\$1')
}

# Lists the remote files the filter rules select, relative to Bots/.
function Get-RemoteFiles {
    param([string[]]$Rules)

    $filterFile = Write-RcloneListFile $Rules
    try {
        $files = @(rclone lsf -R --files-only --filter-from $filterFile "r2:$Bucket/Bots")
        if ($LASTEXITCODE -ne 0) { throw "rclone lsf failed (exit $LASTEXITCODE)." }
    }
    finally {
        Remove-Item -LiteralPath $filterFile -ErrorAction SilentlyContinue
    }

    return $files
}

# Returns the segment checkpoint folders in a remote listing whose upload was cut off.
function Get-IncompleteCheckpoints {
    param([string[]]$RemoteFiles)

    $complete = @{}
    foreach ($file in $RemoteFiles) {
        if ($file -notmatch '^(?<folder>.+/segments/[^/]+/(temp_)?checkpoints/\d+)/(?<name>.+)$') { continue }

        $complete[$matches.folder] = $complete[$matches.folder] -or $matches.name -eq $CheckpointLastFile
    }

    return @($complete.Keys | Where-Object { -not $complete[$_] } | Sort-Object)
}

# Copies the files the filter rules select from R2 to the local Bots folder, leaving out half-uploaded checkpoints,
# which training and the GUI would otherwise load.
function Invoke-FilteredPull {
    param([string[]]$Rules, [string]$Label)

    $localBots = Join-Path $RepoRoot "Bots"
    Write-Host "==> Pulling $Label`: r2:$Bucket/Bots -> $localBots" -ForegroundColor Cyan

    $remoteFiles = @(Get-RemoteFiles $Rules)
    $incomplete = @(Get-IncompleteCheckpoints $remoteFiles)
    foreach ($folder in $incomplete) { Write-Warning "Skipping half-uploaded checkpoint $folder" }

    $files = @($remoteFiles | Where-Object { $incomplete -notcontains ($_ -replace '/[^/]+$', '') })
    if (-not $files) { return }

    # Copies the files just checked: a checkpoint whose upload starts after the listing would otherwise slip in half-done.
    $listFile = Write-RcloneListFile $files
    try {
        rclone copy "r2:$Bucket/Bots" $localBots --files-from-raw $listFile --update --transfers 8 --checkers 16 @RcloneProgress
        if ($LASTEXITCODE -ne 0) { throw "rclone copy ($Label) failed (exit $LASTEXITCODE)." }
    }
    finally {
        Remove-Item -LiteralPath $listFile -ErrorAction SilentlyContinue
    }
}

function Get-NewestLocalCheckpoint {
    param([string]$CheckpointsRoot)

    if (-not (Test-Path -LiteralPath $CheckpointsRoot)) { return $null }

    $newest = Get-ChildItem -LiteralPath $CheckpointsRoot -Directory | Where-Object { $_.Name -match '^\d+$' } |
              ForEach-Object { [UInt64]$_.Name } | Sort-Object -Descending | Select-Object -First 1
    return $newest
}

# Groups autosave timesteps by temp_checkpoints root from `rclone lsf -R --files-only` output, each list ascending.
# Files, not directories: a folder only counts once its last file has landed,
# which skips folders the pod has only started uploading.
function Get-TempCheckpointsByRoot {
    param([string[]]$RemoteFiles)

    $timestepsByRoot = @{}
    foreach ($file in $RemoteFiles) {
        if ($file -notmatch '^(?<root>.+/temp_checkpoints)/(?<ts>\d+)/(?<name>[^/]+)$' -or $matches.name -ne $CheckpointLastFile) { continue }

        if (-not $timestepsByRoot.ContainsKey($matches.root)) {
            $timestepsByRoot[$matches.root] = [System.Collections.Generic.List[UInt64]]::new()
        }
        $timestepsByRoot[$matches.root].Add([UInt64]$matches.ts)
    }

    foreach ($root in @($timestepsByRoot.Keys)) {
        $timestepsByRoot[$root] = @($timestepsByRoot[$root] | Sort-Object)
    }

    return $timestepsByRoot
}

# Pulls the remote autosaves of each queue segment: only the newest unless $All,
# which keeps earlier timesteps available to roll back to.
function Invoke-TempCheckpointPull {
    param([string]$Exe, [string[]]$ManifestArgs, [bool]$All)

    $tempFilter = Get-SyncManifest $Exe ($ManifestArgs + "--temp-checkpoints")

    # The manifest escapes glob characters in ids; undo that to get the literal segment id.
    $segmentIds = @($tempFilter | ForEach-Object {
        if ($_ -match '/segments/(?<id>[^/]+)_\*/temp_checkpoints/') { $matches.id -replace '\\(.)', '$1' }
    })

    $timestepsByRoot = Get-TempCheckpointsByRoot (Get-RemoteFiles $tempFilter)

    if ($timestepsByRoot.Count -gt 0) {
        $rules = @($timestepsByRoot.Keys | Sort-Object | ForEach-Object {
            $root = $_
            $selected = if ($All) { $timestepsByRoot[$root] } else { @($timestepsByRoot[$root])[-1] }
            $selected | ForEach-Object { "+ /" + (ConvertTo-RcloneGlobLiteral "$root/$_") + "/**" }
        })
        $rules += "- **"
        $label = if ($All) { "all autosaves" } else { "newest autosaves" }
        Invoke-FilteredPull $rules $label
    }

    foreach ($segmentId in $segmentIds) {
        $root = $timestepsByRoot.Keys | Where-Object { $_ -match "/segments/$([regex]::Escape($segmentId))_[^/]+/temp_checkpoints$" } | Select-Object -First 1
        if (-not $root) {
            Write-Host "  ${segmentId}: no remote autosave" -ForegroundColor Yellow
            continue
        }

        $timesteps = @($timestepsByRoot[$root])
        $pulledText = if ($All -and $timesteps.Count -gt 1) {
            "$($timesteps.Count) autosaves $($timesteps[0])..$($timesteps[-1])"
        }
        else {
            "autosave $($timesteps[-1])"
        }

        $localCheckpoints = Join-Path $RepoRoot ((("Bots/" + $root) -replace '/temp_checkpoints$', '/checkpoints') -replace '/', '\')
        $durable = Get-NewestLocalCheckpoint $localCheckpoints
        $durableText = if ($null -ne $durable) { "$durable" } else { "none" }
        Write-Host "  ${segmentId}: $pulledText (durable $durableText)" -ForegroundColor Green
    }
}

Push-Location $RepoRoot
try {
    # Load R2 credentials from the env file (same convention as push_models.ps1).
    $envFile = Join-Path $env:USERPROFILE ".rocketforge_env"
    if (Test-Path $envFile) {
        Get-Content $envFile | ForEach-Object {
            if ($_ -match '^\s*([^#=]+)=(.*)$') {
                [Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), 'Process')
            }
        }
    }

    if ([string]::IsNullOrWhiteSpace($Bucket)) {
        $Bucket = if ($env:R2_BUCKET) { $env:R2_BUCKET } else { "rocketforge-checkpoints" }
    }

    if ($TrainingOnly -and [string]::IsNullOrWhiteSpace($Agent)) {
        throw "-TrainingOnly requires -Agent <name> so the narrow pull cannot target the wrong agent."
    }

    if ($TempCheckpoints -and -not $TrainingOnly) {
        throw "-TempCheckpoints requires -TrainingOnly: it extends the training-only pull with the queue segments' newest autosaves."
    }

    if ($AllTempCheckpoints -and -not $TempCheckpoints) {
        throw "-AllTempCheckpoints requires -TempCheckpoints: it widens the autosave pull from the newest to every remote timestep."
    }

    if ([string]::IsNullOrWhiteSpace($Agent)) {
        Invoke-FilteredPull @("- forge_settings.json", "- presets/*.json", "+ **") "all bots"

        $settingsFilter = Write-RcloneListFile @("+ forge_settings.json", "+ presets/*.json", "- **")
        try {
            rclone copy "r2:$Bucket/Bots" (Join-Path $RepoRoot "Bots") --filter-from $settingsFilter --ignore-existing @RcloneProgress
            if ($LASTEXITCODE -ne 0) { throw "rclone copy (settings files) failed (exit $LASTEXITCODE)." }
        }
        finally {
            Remove-Item -LiteralPath $settingsFilter -ErrorAction SilentlyContinue
        }

        Write-Host "Done. Local checkpoints updated for: Bots" -ForegroundColor Green
        Write-Host "Settings files that already existed here were left as they are; pull with -Agent to take over a remote run's progress."
        return
    }

    # Newest binary wins: a stale preset's exe may lack the subcommands this script needs.
    $exe = Get-ChildItem -Path (Join-Path $RepoRoot "out\build") -Recurse -Filter "ForgeConsoleTrainer.exe" -ErrorAction SilentlyContinue |
           Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $exe) {
        throw "ForgeConsoleTrainer.exe not found under out/build. Build the console first (cmake --preset forge, then cmake --build --preset build-console)."
    }

    $modelsRel = ([string](& $exe.FullName models-path --agent $Agent | Select-Object -Last 1)).Trim()
    if ([string]::IsNullOrWhiteSpace($modelsRel)) {
        throw "models-path did not return a Models path for agent '$Agent'."
    }

    # Always explicit: without --preset the trainer follows the GUI's selected preset, not main.
    $presetName = if ([string]::IsNullOrWhiteSpace($Preset)) { "main" } else { $Preset }
    $settingsRel = ([string](& $exe.FullName settings-path --agent $Agent --preset $presetName | Select-Object -Last 1)).Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($settingsRel)) {
        throw "settings-path did not return a settings file for agent '$Agent' preset '$presetName'."
    }
    $botsRelativeModels = $modelsRel -replace '^Bots/', ''

    # The settings file first: it names the segments a remote run created or continued,
    # and the merge stops the pull while a training run holds the preset.
    $localSettings = Join-Path $RepoRoot ($settingsRel -replace '/', '\')
    Write-Host "==> Pulling the progress recorded in r2:$Bucket/$settingsRel" -ForegroundColor Cyan
    $remoteSettings = Get-RemoteSettings $Bucket $settingsRel

    if (-not $remoteSettings) {
        Write-Warning "No remote $settingsRel; using the local settings."
    }
    elseif (Test-Path -LiteralPath $localSettings) {
        Merge-RemoteProgress $exe.FullName $Agent $presetName $remoteSettings
    }
    else {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $localSettings) | Out-Null
        Copy-Item -LiteralPath $remoteSettings -Destination $localSettings
        Merge-RemoteProgress $exe.FullName $Agent $presetName $remoteSettings -MarkSynced
    }

    if (-not $TrainingOnly) {
        $rules = @()
        if ([string]::IsNullOrWhiteSpace($Build)) {
            $rules += "+ /$botsRelativeModels/**"
        }
        else {
            # Registry first so a renamed-folder build still resolves (it may not exist remotely yet, so no hard-fail).
            $localRegistry = Join-Path $RepoRoot (("$modelsRel/builds.json") -replace '/', '\')
            rclone copyto "r2:$Bucket/$modelsRel/builds.json" $localRegistry --update @RcloneProgress
            $buildFolder = Resolve-BuildFolder $modelsRel $Build
            Write-Host "==> Using build override '$Build' -> folder '$buildFolder'" -ForegroundColor Cyan
            $rules += "+ /$botsRelativeModels/builds.json"
            $rules += "+ /$botsRelativeModels/$buildFolder/**"
        }
        $rules += "- **"

        Invoke-FilteredPull $rules "agent '$Agent'"
        Write-Host "Done. Local checkpoints updated for agent: $Agent" -ForegroundColor Green
        return
    }

    $manifestArgs = @("--agent", $Agent, "--preset", $presetName)
    if (-not [string]::IsNullOrWhiteSpace($Build)) {
        $manifestArgs += @("--build", $Build)
        Write-Host "==> Using build override '$Build'" -ForegroundColor Cyan
    }

    # The manifest follows the remote settings: the local queue may have been edited since the remote run started.
    if ($remoteSettings) { $manifestArgs += @("--file", $remoteSettings) }

    # Metadata pass first:
    # the full manifest walks parent chains through segment.json files a remote run may have created since the last pull.
    Invoke-FilteredPull (Get-SyncManifest $exe.FullName ($manifestArgs + @("--no-settings", "--metadata-only"))) "build metadata"
    Invoke-FilteredPull (Get-SyncManifest $exe.FullName ($manifestArgs + "--no-settings")) "training manifest"

    if ($TempCheckpoints) {
        Invoke-TempCheckpointPull $exe.FullName $manifestArgs $AllTempCheckpoints.IsPresent
    }

    Write-Host "Done. Local files updated for the stage queue of agent: $Agent" -ForegroundColor Green
}
finally {
    Remove-RemoteSettings $remoteSettings $settingsRel
    Pop-Location
}
