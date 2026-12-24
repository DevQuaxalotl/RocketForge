# Helpers shared by push_models.ps1 and pull_models.ps1. Dot-source this file; it runs nothing by itself.

# The learner writes this file into every checkpoint. Uploads send it after the checkpoint's other files,
# so a remote checkpoint without it is one whose upload was cut off.
$CheckpointLastFile = "RUNNING_STATS.json"

# Writes lines for rclone to a temp file and returns its path.
# rclone reads the file byte-for-byte, so it must be UTF-8 without a BOM.
function Write-RcloneListFile {
    param([string[]]$Lines)

    if (-not $Lines) { throw "Filter list is empty." }

    $path = Join-Path ([System.IO.Path]::GetTempPath()) ("rocketforge_sync_" + [System.IO.Path]::GetRandomFileName() + ".txt")
    [System.IO.File]::WriteAllText($path, (($Lines -join "`n") + "`n"), (New-Object System.Text.UTF8Encoding($false)))
    return $path
}

# Returns the trainer's rclone filter list as lines.
function Get-SyncManifest {
    param([string]$Exe, [string[]]$TrainerArgs)

    $lines = @(& $Exe sync-manifest @TrainerArgs)
    if ($LASTEXITCODE -ne 0) {
        throw "sync-manifest failed (exit $LASTEXITCODE). If ForgeConsoleTrainer.exe is older than these scripts, build it again."
    }
    if (-not $lines) { throw "sync-manifest printed an empty filter list." }

    return $lines
}

# Downloads R2's copy of a settings file into a new temp folder and returns its path, or nothing when R2 has none.
# The caller deletes the folder with Remove-RemoteSettings.
function Get-RemoteSettings {
    param([string]$Bucket, [string]$SettingsRel)

    $folder = Join-Path ([System.IO.Path]::GetTempPath()) ("rocketforge_settings_" + [System.IO.Path]::GetRandomFileName())
    $list = Write-RcloneListFile @($SettingsRel)
    try {
        # Asked for through a list, because rclone then treats a missing file as nothing to copy instead of as an error.
        rclone copy "r2:$Bucket" $folder --files-from-raw $list | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "Could not read r2:$Bucket/$SettingsRel (rclone exit $LASTEXITCODE)." }
    }
    finally {
        Remove-Item -LiteralPath $list -ErrorAction SilentlyContinue
    }

    $path = Join-Path $folder ($SettingsRel -replace '/', '\')
    if (Test-Path -LiteralPath $path -PathType Leaf) { return $path }

    return $null
}

# Deletes the temp folder that Get-RemoteSettings made for a copy.
function Remove-RemoteSettings {
    param([string]$Path, [string]$SettingsRel)

    if ([string]::IsNullOrWhiteSpace($Path)) { return }

    $folder = $Path.Substring(0, $Path.Length - $SettingsRel.Length - 1)
    Remove-Item -LiteralPath $folder -Recurse -Force -ErrorAction SilentlyContinue
}

# Gives the local settings file the progress that R2's copy recorded since the last sync, leaving every other local edit in place.
# With -MarkSynced, only remembers the copy as the one last synced, which the next merge compares against.
function Merge-RemoteProgress {
    param([string]$Exe, [string]$Agent, [string]$Preset, [string]$RemoteSettings, [switch]$MarkSynced)

    $mergeArgs = @("--preset", $Preset, "--from", $RemoteSettings)
    if (-not [string]::IsNullOrWhiteSpace($Agent)) { $mergeArgs += @("--agent", $Agent) }
    if ($MarkSynced) { $mergeArgs += "--mark-synced" }

    & $Exe merge-segment-ids @mergeArgs | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "merge-segment-ids failed (exit $LASTEXITCODE)." }
}
