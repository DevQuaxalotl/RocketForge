<#
.SYNOPSIS
  Push the files the selected agent's stage queue needs to Cloudflare R2 so a
  training pod can seed (continue) from them.

.DESCRIPTION
  Resolves the agent (the -Agent override, else lastSelectedAgent from forge_app_state.json)
  and the preset (the -Preset override, else main)
  and asks the built ForgeConsoleTrainer (`sync-manifest`) which files its stage queue touches:
  build metadata, every segment.json, the segments the queue continues or creates,
  the lineage's recent-policy and skill-benchmark pools,
  and the model folders selected as static opponents (imported models and source segments alike).
  An autosave that is ahead of its segment's last saved checkpoint is pushed too, and named.
  Loads R2 credentials from ~/.rocketforge_env and uses --update
  (non-destructive: never deletes remote files, never overwrites a newer remote file).

  The preset's settings file is the exception, because a pod trains whatever R2's copy says:
  the segments a pod recorded there are first copied into the local file, which then replaces it.
  Safe to run repeatedly.

.PARAMETER Agent
  Agent name to push. Default: the GUI-selected agent in forge_app_state.json.

.PARAMETER Preset
  Training preset whose settings file (and so stage queue) to push for. Default: main,
  the forge_settings.json queue. The scripts always name the preset explicitly instead of following
  the GUI's selection, so a push never silently follows whatever preset the GUI last had open.

.PARAMETER Build
  Optional build name to push instead of the preset's buildName.

.PARAMETER Bucket
  R2 bucket. Default: $env:R2_BUCKET, else "rocketforge-checkpoints".

.PARAMETER ImportedModels
  Push the agent's whole "Imported Models" tree instead of a build. Use this to place
  a frozen model (an RLBotPack bot, say) on R2 for agents that have no build of their
  own. A build push already carries the imported models its static opponents name, so
  this is only needed to seed one ahead of that selection.

.PARAMETER PlainProgress
  Print rclone progress as periodic one-line stats instead of -P's in-place redraw,
  for output that is piped into a log (the GUI's Remote Sync panel).

.EXAMPLE
  ./tools/remote/push_models.ps1
  ./tools/remote/push_models.ps1 -Agent example-agent
  ./tools/remote/push_models.ps1 -Agent example-agent -Build MyBuild
  ./tools/remote/push_models.ps1 -Agent example-agent -Preset sweep
  ./tools/remote/push_models.ps1 -Agent Nexto -ImportedModels
#>
param(
    [string]$Agent  = "",
    [string]$Preset = "",
    [string]$Build  = "",
    [string]$Bucket = "",
    [switch]$ImportedModels,
    [switch]$PlainProgress
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

# --stats lines log at INFO by default, below rclone's NOTICE log level, so raise them to NOTICE.
# The outer @() keeps a one-element result an array: an if returning @('-P') yields the string '-P', which splats as '-' and 'P'.
$RcloneProgress = @(if ($PlainProgress) { '--stats', '2s', '--stats-one-line', '--stats-log-level', 'NOTICE' } else { '-P' })

. (Join-Path $PSScriptRoot "SyncCommon.ps1")

# Copies the files the filter rules select from the local Bots folder to R2, each checkpoint's last file last:
# the first pass leaves those files out, and a failed one stops the push before the second.
function Invoke-FilteredPush {
    param([string[]]$Rules, [string]$Label)

    $localBots = Join-Path $RepoRoot "Bots"
    Write-Host "==> Pushing $Label`: $localBots -> r2:$Bucket/Bots" -ForegroundColor Cyan

    foreach ($passRules in @(@("- $CheckpointLastFile") + $Rules), $Rules) {
        $filterFile = Write-RcloneListFile $passRules
        try {
            rclone copy $localBots "r2:$Bucket/Bots" --filter-from $filterFile --update --transfers 8 --checkers 16 @RcloneProgress
            if ($LASTEXITCODE -ne 0) { throw "rclone copy ($Label) failed (exit $LASTEXITCODE)." }
        }
        finally {
            Remove-Item -LiteralPath $filterFile -ErrorAction SilentlyContinue
        }
    }
}

Push-Location $RepoRoot
try {
    # Load R2 credentials from the env file (same convention as pull_models.ps1).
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

    # Newest binary wins: a stale preset's exe may lack the subcommands this script needs.
    $exe = Get-ChildItem -Path (Join-Path $RepoRoot "out\build") -Recurse -Filter "ForgeConsoleTrainer.exe" -ErrorAction SilentlyContinue |
           Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $exe) {
        throw "ForgeConsoleTrainer.exe not found under out/build. Build the console first (cmake --preset forge, then cmake --build --preset build-console)."
    }

    # models-path only needs the agent name, so it resolves agents that have no build
    # (and no forge_settings.json) at all — e.g. a public bot that only holds imported models.
    if ($ImportedModels) {
        $modelsRel = if ([string]::IsNullOrWhiteSpace($Agent)) {
            & $exe.FullName models-path
        } else {
            & $exe.FullName models-path --agent $Agent
        }
        $modelsRel = ([string]$modelsRel).Trim()
        if ([string]::IsNullOrWhiteSpace($modelsRel)) {
            throw "models-path did not return a Models path for agent '$Agent'."
        }

        $importedRel   = "$modelsRel/Imported Models"
        $localImported = Join-Path $RepoRoot ($importedRel -replace '/', '\')
        if (-not (Test-Path $localImported)) {
            throw "Local imported models path does not exist: $localImported"
        }

        Write-Host "==> Pushing $importedRel -> r2:$Bucket/$importedRel" -ForegroundColor Cyan
        rclone copy $localImported "r2:$Bucket/$importedRel" --update --transfers 8 @RcloneProgress
        if ($LASTEXITCODE -ne 0) { throw "rclone copy (imported models) failed (exit $LASTEXITCODE)." }

        # Loading a model checks the Models folder's save-format marker, which is outside the imported folder.
        $marker = "$modelsRel/save_format.json"
        $localMarker = Join-Path $RepoRoot ($marker -replace '/', '\')
        if (Test-Path $localMarker) {
            rclone copyto $localMarker "r2:$Bucket/$marker" --update @RcloneProgress
            if ($LASTEXITCODE -ne 0) { throw "rclone copyto (save_format.json) failed (exit $LASTEXITCODE)." }
        }

        Write-Host "Done. R2 now has the imported models for: $importedRel" -ForegroundColor Green
        return
    }

    # Always explicit: without --preset the trainer follows the GUI's selected preset, not main.
    $presetName = if ([string]::IsNullOrWhiteSpace($Preset)) { "main" } else { $Preset }
    Write-Host "==> Preset: $presetName" -ForegroundColor Cyan

    $manifestArgs = @()
    if (-not [string]::IsNullOrWhiteSpace($Agent)) { $manifestArgs += @("--agent", $Agent) }
    $manifestArgs += @("--preset", $presetName)

    $settingsRel = ([string](& $exe.FullName settings-path @manifestArgs | Select-Object -Last 1)).Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($settingsRel)) {
        throw "settings-path did not return a settings file for preset '$presetName'."
    }
    $localSettings = Join-Path $RepoRoot ($settingsRel -replace '/', '\')

    if (-not [string]::IsNullOrWhiteSpace($Build)) {
        $manifestArgs += @("--build", $Build)
        Write-Host "==> Using build override '$Build'" -ForegroundColor Cyan

        # -Build only changes what is pushed; a pod still trains the preset file's buildName.
        if (Test-Path $localSettings) {
            try {
                $settingsBuild = [string]((Get-Content $localSettings -Raw | ConvertFrom-Json).buildName)
                if (-not [string]::IsNullOrWhiteSpace($settingsBuild) -and $settingsBuild -ne $Build) {
                    Write-Warning "-Build '$Build' only overrides the build being pushed. $settingsRel still says buildName '$settingsBuild', so a pod will train that build, not '$Build'."
                }
            }
            catch {
                Write-Warning "Could not inspect buildName in ${settingsRel}: $($_.Exception.Message)"
            }
        }
    }

    # R2's copy may be the only record of the segments a pod trained, and this push replaces it.
    function Merge-RemoteSettings {
        $remoteSettings = Get-RemoteSettings $Bucket $settingsRel
        try {
            if ($remoteSettings) { Merge-RemoteProgress $exe.FullName $Agent $presetName $remoteSettings }
        }
        finally {
            Remove-RemoteSettings $remoteSettings $settingsRel
        }
    }

    # First, so the manifest lists the segments the pod recorded.
    Merge-RemoteSettings

    Invoke-FilteredPush (Get-SyncManifest $exe.FullName ($manifestArgs + "--no-settings")) "training manifest"

    # Autosaves are otherwise left behind, and after a local crash the newest one is ahead of anything else on R2.
    $autosaveRules = Get-SyncManifest $exe.FullName ($manifestArgs + "--unsaved-autosaves")
    $autosaves = @($autosaveRules | Where-Object { $_.StartsWith("+ ") } | ForEach-Object { $_ -replace '^\+ /(.+)/\*\*$', '$1' })
    if ($autosaves) {
        foreach ($autosave in $autosaves) {
            Write-Host "  Also pushing autosave $autosave, which is newer than its segment's last saved checkpoint" -ForegroundColor Yellow
        }
        Invoke-FilteredPush $autosaveRules "newest autosaves"
    }

    # Again, because a pod may have recorded more while the models were uploading.
    Merge-RemoteSettings

    # Last, so R2 never names segments that haven't arrived, and without --update, so R2 always gets this queue.
    Write-Host "==> Pushing $settingsRel" -ForegroundColor Cyan
    $uploaded = New-TemporaryFile
    try {
        # From a copy, so what is remembered as synced is exactly what was uploaded.
        Copy-Item -LiteralPath $localSettings -Destination $uploaded.FullName
        rclone copyto $uploaded.FullName "r2:$Bucket/$settingsRel" @RcloneProgress
        if ($LASTEXITCODE -ne 0) { throw "rclone copyto ($settingsRel) failed (exit $LASTEXITCODE), so R2 still has its old queue." }
        Merge-RemoteProgress $exe.FullName $Agent $presetName $uploaded.FullName -MarkSynced
    }
    finally {
        Remove-Item -LiteralPath $uploaded.FullName -ErrorAction SilentlyContinue
    }

    Write-Host "Done. R2 now has the latest local files for the selected build's stage queue." -ForegroundColor Green
}
finally {
    Pop-Location
}
