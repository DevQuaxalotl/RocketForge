#!/usr/bin/env bash
# RocketForge training entrypoint.
#
# Runs ForgeConsoleTrainer, forwarding graceful-stop signals so the trainer's
# own save-and-exit runs, then exports the files its stage queue touches (see sync-manifest) to Cloudflare R2
# (skipped when R2 is not configured). The queue segments' periodic autosaves (temp_checkpoints/)
# ride along on every export as a crash backup: each launch pulls the newest one per segment,
# which the trainer promotes to a durable checkpoint, and the older ones are deleted after the run's first good export.
# See Documentation/RemoteTraining/RemoteTraining.md.
#
# NOTE: `set -e` is intentionally NOT used — a failed export must not prevent us
# from propagating the trainer's real exit code.
set -uo pipefail

SRC_ROOT="/workspace/RocketForge"
# Container-local capture target for the run log (see the exec-tee in main()).
# Uploaded to R2 as a single fixed-name object, overwritten every run.
LOG_FILE="/workspace/training.log"

# The trainer's own run log (Logs/) would copy what the tee above already captures, and the container's Logs/ is lost on exit anyway.
export ROCKETFORGE_DISABLE_RUN_LOG=1

# Cloudflare R2 API tokens are scoped to a bucket with *Object* Read & Write and
# CANNOT create buckets. rclone's default pre-upload step issues a CreateBucket call
# to "ensure the bucket exists", which R2 rejects with 403 AccessDenied and aborts
# the upload — even though the bucket already exists. Disabling that check makes every
# rclone upload in this container (both run_export and run_export_log) work with a
# scoped token. Harmless: the bucket is created once in the dashboard during setup, so
# there is never anything to auto-create. Matches the existing RCLONE_CONFIG_R2_* family
# so it binds to the `r2` remote.
export RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true

# Common flags for every manifest-driven copy. --update never clobbers a newer file.
# --fast-list is deliberately absent: it lists the whole tree before filtering,
# which is exactly the walk the manifest exists to avoid.
RCLONE_SYNC_FLAGS=(--update --transfers 8 --checkers 16 -P)

# The learner writes a temp checkpoint as several files over a few seconds;
# skipping anything this fresh keeps a half-written checkpoint off R2 (it goes up next cycle).
TEMP_CHECKPOINT_MIN_AGE=2m

# The learner writes this file into every checkpoint. Every copy sends it after the checkpoint's other files,
# so a checkpoint without it, on R2 or here, is one whose copy was cut off.
CHECKPOINT_LAST_FILE=RUNNING_STATS.json

# The remote autosave files that a good export makes safe to delete, one Bots-relative path per line.
SUPERSEDED_AUTOSAVES_FILE="/workspace/superseded_autosaves.txt"

# Any forge_app_state.json in the image is a build-time snapshot, not a live selection,
# so a run that names no preset trains this one.
DEFAULT_PRESET=main

# Prints the value of the start command's `--<name> X` (name given without dashes, e.g. agent or preset),
# or nothing when the command does not name it, with or without a leading `train` command word.
# The CLI has no --opt=value form, so only the separate-word form is recognised.
# $1 = option name, the rest = the start command's arguments.
resolve_option_arg() {
    local option="--$1"
    shift
    while [[ $# -gt 0 ]]; do
        if [[ "$1" == "$option" && $# -ge 2 ]]; then
            echo "$2"
            return 0
        fi
        shift
    done
}

# Prints the start command's --preset, or DEFAULT_PRESET when it names none.
# $@ = the start command's arguments.
resolve_preset() {
    local preset
    preset="$(resolve_option_arg preset "$@")"
    echo "${preset:-$DEFAULT_PRESET}"
}

# True when the start command trains, which it also does with no command word. $@ = the start command's arguments.
is_train_command() {
    [[ -z "${1:-}" || "$1" == train || "$1" == -* ]]
}

# Sets TRAINER_ARGS to the start command's arguments,
# plus `--preset DEFAULT_PRESET` for a train run that names neither --preset nor --file.
# Other commands are passed through unchanged, since not every command takes --preset.
# $@ = the start command's arguments.
build_trainer_args() {
    TRAINER_ARGS=("$@")
    if ! is_train_command "$@"; then
        return 0
    fi
    if [[ -n "$(resolve_option_arg preset "$@")" || -n "$(resolve_option_arg file "$@")" ]]; then
        return 0
    fi
    TRAINER_ARGS+=(--preset "$DEFAULT_PRESET")
}

# Refuses a train command whose queue the sync can't follow: every sync reads the preset's settings file,
# so a --stage or --file run would train one thing, back up another, and lose the run when the instance ends.
# Returns non-zero when the run must not start. $@ = the start command's arguments.
check_run_can_sync() {
    if [[ -z "${R2_BUCKET:-}" ]] || ! is_train_command "$@"; then
        return 0
    fi
    local option
    for option in stage file; do
        if [[ -n "$(resolve_option_arg "$option" "$@")" ]]; then
            echo "[entrypoint] ERROR: train --${option} can't be used with R2_BUCKET set: its checkpoints would not be backed up."
            echo "[entrypoint] Put the run in a preset and start it with --preset, or unset R2_BUCKET. Nothing was started."
            return 1
        fi
    done
}

# Writes the trainer's rclone filter list for the selected build to a temp file and prints its path.
# $1 = optional agent (empty = the trainer's default), $2 = optional preset (empty = DEFAULT_PRESET),
# $3 = optional extra sync-manifest flag (e.g. --metadata-only).
# Returns non-zero (and prints nothing) if the manifest could not be computed.
write_manifest() {
    local agent="${1:-}" preset="${2:-$DEFAULT_PRESET}" mode="${3:-}" file
    file="$(mktemp)" || return 1
    if ! ForgeConsoleTrainer sync-manifest ${agent:+--agent "$agent"} --preset "$preset" ${mode} > "$file"; then
        rm -f "$file"
        return 1
    fi
    if [[ ! -s "$file" ]]; then rm -f "$file"; return 1; fi
    echo "$file"
}

# Copies listed files between two Bots folders, each checkpoint's CHECKPOINT_LAST_FILE last.
# $1 = source, $2 = destination, $3 = file with one path per line. Returns non-zero when anything failed.
copy_last_files_last() {
    local rc=1
    grep -v "/${CHECKPOINT_LAST_FILE}\$" "$3" > "$3.first"
    grep "/${CHECKPOINT_LAST_FILE}\$" "$3" > "$3.last"
    rclone copy "$1" "$2" --files-from-raw "$3.first" "${RCLONE_SYNC_FLAGS[@]}" \
        && rclone copy "$1" "$2" --files-from-raw "$3.last" "${RCLONE_SYNC_FLAGS[@]}" \
        && rc=0
    rm -f "$3.first" "$3.last"
    return $rc
}

# Prints the segment checkpoint folders on this disk, autosaves included, one path per line.
list_local_checkpoints() {
    find "${SRC_ROOT}/Bots" -regextype posix-extended -type d \
        -regex '.*/segments/[^/]+/(temp_)?checkpoints/[0-9]+' 2>/dev/null
}

# Deletes the checkpoints whose seed was cut off, because the trainer would resume from them.
# $1 = what list_local_checkpoints printed before the seed; those folders are never touched.
remove_half_seeded_checkpoints() {
    local folder
    while IFS= read -r folder; do
        if [[ -f "$folder/$CHECKPOINT_LAST_FILE" ]] || grep -qxF -- "$folder" <<< "$1"; then continue; fi
        echo "[entrypoint] Removing half-downloaded checkpoint ${folder#"${SRC_ROOT}/"}"
        rm -rf "$folder"
    done < <(list_local_checkpoints)
}

# Copies the files a filter list selects from the local Bots folder to R2, each checkpoint's CHECKPOINT_LAST_FILE last.
# Both passes copy one file list, so a checkpoint saved in between waits for the next export instead of going up out of order.
# $1 = filter file, the rest = extra flags for the listing (e.g. --min-age).
# Returns non-zero when anything failed, without sending the last files.
upload_filtered() {
    local filter="$1" files rc=1
    shift
    files="$(mktemp)" || return 1
    if rclone lsf -R --files-only --filter-from "$filter" "$@" "${SRC_ROOT}/Bots" > "$files"; then
        copy_last_files_last "${SRC_ROOT}/Bots" "r2:${R2_BUCKET}/Bots" "$files" && rc=0
    fi
    rm -f "$files"
    return $rc
}

# Reads a remote file listing on stdin and prints it without the files of half-uploaded segment checkpoints,
# which the trainer would otherwise load. Names each one it drops on stderr.
drop_incomplete_checkpoints() {
    awk -v last="$CHECKPOINT_LAST_FILE" '
        {
            folder = ""
            if (match($0, /^.*\/segments\/[^\/]+\/(temp_)?checkpoints\/[0-9]+\//)) folder = substr($0, 1, RLENGTH)
            files[NR] = $0; folders[NR] = folder
            if (folder != "" && $0 == folder last) complete[folder] = 1
        }
        END {
            for (i = 1; i <= NR; i++) {
                if (folders[i] == "" || folders[i] in complete) { print files[i]; continue }
                if (!(folders[i] in named)) print "[entrypoint] Skipping half-uploaded checkpoint " folders[i] > "/dev/stderr"
                named[folders[i]] = 1
            }
        }'
}

# Export the files the selected build's stage queue touches to R2 (see sync-manifest):
# the segments it continues or created, the lineage's pools, and metadata.
# Uses `copy` (never deletes) + `--update` (never clobbers a newer remote file).
# Returns non-zero if the copy failed, so the caller can gate pod self-termination on a successful export.
# Recomputed on every call, so a queue that advanced to its next stage is picked up.
# $1 = optional agent, $2 = optional preset, $3 = "autosaves" when a failed autosave upload fails the export too.
run_export() {
    if [[ -z "${R2_BUCKET:-}" ]]; then
        echo "[entrypoint] R2_BUCKET not set — skipping checkpoint export."
        return 0
    fi
    local filter
    if ! filter="$(write_manifest "${1:-}" "${2:-}")"; then
        echo "[entrypoint] WARNING: could not compute the sync manifest — skipping export."
        return 1
    fi
    local rc=0
    echo "[entrypoint] Exporting training manifest to r2:${R2_BUCKET}/Bots ..."
    if ! upload_filtered "$filter"; then
        echo "[entrypoint]   WARNING: export failed."
        rc=1
    fi
    rm -f "$filter"
    if ! run_export_temp_checkpoints "${1:-}" "${2:-}" && [[ "${3:-}" == autosaves ]]; then
        rc=1
    fi
    if [[ $rc -eq 0 ]]; then
        prune_superseded_autosaves
    fi
    echo "[entrypoint] Export complete."
    return $rc
}

# Push the queue segments' temp checkpoints (the tsPerSave autosaves) to R2, so the next launch
# can resume a lost instance's run from its latest autosave.
# Returns non-zero if the copy failed, which matters only when an autosave may hold the run's last progress (see run_export).
# $1 = optional agent, $2 = optional preset.
run_export_temp_checkpoints() {
    local filter
    if ! filter="$(write_manifest "${1:-}" "${2:-}" --temp-checkpoints)"; then
        echo "[entrypoint] WARNING: could not compute the temp-checkpoint manifest — skipping."
        return 1
    fi
    local rc=0
    echo "[entrypoint] Exporting temp checkpoints to r2:${R2_BUCKET}/Bots ..."
    if ! upload_filtered "$filter" --min-age "$TEMP_CHECKPOINT_MIN_AGE"; then
        echo "[entrypoint]   WARNING: temp checkpoint export failed."
        rc=1
    fi
    rm -f "$filter"
    return $rc
}

# Pull each queue segment's newest remote autosave,
# so a run that ended without a durable save (a crash, preemption, or SIGKILL) resumes from it.
# The trainer promotes a resumed autosave to a durable checkpoint, which the regular export then carries.
# Also lists the older autosaves in SUPERSEDED_AUTOSAVES_FILE for prune_superseded_autosaves to delete later.
# Non-fatal: on failure the run resumes from the newest durable checkpoint.
# $1 = optional agent, $2 = optional preset.
run_seed_newest_temp_checkpoints() {
    if [[ -z "${R2_BUCKET:-}" ]]; then
        return 0
    fi
    local filter listing
    rm -f "$SUPERSEDED_AUTOSAVES_FILE"
    if ! filter="$(write_manifest "${1:-}" "${2:-}" --temp-checkpoints)"; then
        echo "[entrypoint] WARNING: could not compute the temp-checkpoint manifest — skipping autosave seed."
        return 0
    fi
    if ! listing="$(rclone lsf -R --files-only --filter-from "$filter" "r2:${R2_BUCKET}/Bots")"; then
        echo "[entrypoint] WARNING: could not list remote temp checkpoints — skipping autosave seed."
        rm -f "$filter"
        return 0
    fi
    rm -f "$filter"

    # Listed paths look like <segment>/temp_checkpoints/<timesteps>/<file>.
    # An autosave without CHECKPOINT_LAST_FILE is half-uploaded, so it is neither seeded nor counted as the newest.
    local newest checkpoint
    newest="$(sed -nE "s#^(.+/temp_checkpoints)/([0-9]+)/${CHECKPOINT_LAST_FILE}\$#\\1\\t\\2#p" <<< "$listing" \
        | sort -t $'\t' -k1,1 -k2,2n \
        | awk -F '\t' '{ newest[$1] = $2 } END { for (root in newest) print root "/" newest[root] }')"

    # Only autosaves older than a complete one are superseded, so the newest usable copy always stays.
    awk '
        match($0, /^.*\/temp_checkpoints\/[0-9]+/) {
            folder = substr($0, 1, RLENGTH)
            root = folder; sub(/\/[0-9]+$/, "", root)
            timesteps = substr(folder, length(root) + 2) + 0
            if (NR == FNR) kept[root] = timesteps
            else if (root in kept && timesteps < kept[root]) print
        }' <(echo "$newest") <(echo "$listing") > "$SUPERSEDED_AUTOSAVES_FILE"

    local files
    files="$(mktemp)" || return 0
    while IFS= read -r checkpoint; do
        [[ -n "$checkpoint" ]] || continue
        echo "[entrypoint] Seeding newest autosave ${checkpoint} from r2:${R2_BUCKET}/Bots ..."
        awk -v folder="${checkpoint}/" 'index($0, folder) == 1' <<< "$listing" > "$files"
        if ! copy_last_files_last "r2:${R2_BUCKET}/Bots" "${SRC_ROOT}/Bots" "$files"; then
            echo "[entrypoint] WARNING: autosave seed failed — resuming from the newest durable checkpoint."
        fi
    done <<< "$newest"
    rm -f "$files"
}

# Delete the earlier runs' older autosaves from R2, as run_seed_newest_temp_checkpoints listed them at launch.
# Exports never delete (copy --update), so this is the only thing that stops the
# autosaves from accumulating one checkpoint per tsPerSave forever.
# Runs after this run's first good export, and leaves each segment's newest autosave in place,
# so R2 always holds a copy to resume from.
# Non-fatal: a failure is retried after the next good export.
prune_superseded_autosaves() {
    if [[ ! -s "$SUPERSEDED_AUTOSAVES_FILE" ]]; then
        return 0
    fi
    echo "[entrypoint] Pruning earlier runs' older autosaves from r2:${R2_BUCKET}/Bots ..."
    if rclone delete "r2:${R2_BUCKET}/Bots" --files-from-raw "$SUPERSEDED_AUTOSAVES_FILE"; then
        rm -f "$SUPERSEDED_AUTOSAVES_FILE"
    else
        echo "[entrypoint] WARNING: autosave prune failed."
    fi
}

# Upload the most-recent run log to R2 as a single fixed-name object, overwriting
# any previous one. Non-critical: a failure warns and is ignored — it must never
# affect export_ok or the self-terminate gate (only checkpoint export does that).
# Uses `copyto` (not `copy`) because the local basename (training.log) differs from
# the remote name (latest-training.log); no `--update`, so it always overwrites.
run_export_log() {
    # Silent skip (no echo): on the final path run_export already prints the
    # R2-unset notice just above this, and a second one would be redundant noise.
    if [[ -z "${R2_BUCKET:-}" ]]; then
        return 0
    fi
    [[ -f "$LOG_FILE" ]] || return 0
    echo "[entrypoint] Uploading training log to r2:${R2_BUCKET}/latest-training.log ..."
    rclone copyto "$LOG_FILE" "r2:${R2_BUCKET}/latest-training.log" \
        || echo "[entrypoint] WARNING: training log upload failed."
}

# Pull what the selected agent's stage queue needs from R2 before training
# so a cloud run CONTINUES an in-progress stage instead of starting fresh.
# Three passes: the preset's settings file (it names the segment a previous run created, so a duplicate is never created),
# the build's metadata (segment.json files the lineage walk reads), then the full manifest.
# The pod disk starts empty (Models excluded from the image), so a plain `copy` is correct and non-destructive.
# Non-fatal: on any failure we simply start from scratch.
# Args: the start command's arguments, so `--agent <agent>` seeds <agent> and `--preset <preset>` its preset;
# a run that names no preset seeds DEFAULT_PRESET.
run_seed() {
    if [[ -z "${R2_BUCKET:-}" ]]; then
        echo "[entrypoint] R2_BUCKET not set — skipping checkpoint seed."
        return 0
    fi
    local seed_agent seed_preset
    seed_agent="$(resolve_option_arg agent "$@")"
    seed_preset="$(resolve_preset "$@")"

    # `settings-path` only checks the agent and preset names, not settings content, so it is safe to call
    # before the remote settings file has landed.
    local settings_rel
    settings_rel="$(ForgeConsoleTrainer settings-path ${seed_agent:+--agent "$seed_agent"} --preset "$seed_preset")" || settings_rel=""
    if [[ -n "$settings_rel" ]]; then
        echo "[entrypoint] Seeding settings ${settings_rel} from r2:${R2_BUCKET} ..."
        rclone copyto "r2:${R2_BUCKET}/${settings_rel}" "${SRC_ROOT}/${settings_rel}" --update \
            || echo "[entrypoint] (no remote ${settings_rel} yet — using baked-in defaults)"
    fi

    local mode label filter files
    for mode in --metadata-only ""; do
        if ! filter="$(write_manifest "$seed_agent" "$seed_preset" "$mode")"; then
            echo "[entrypoint] WARNING: could not compute the sync manifest — skipping seed."
            return 0
        fi
        if [[ -n "$mode" ]]; then label="build metadata"; else label="training manifest"; fi
        echo "[entrypoint] Seeding ${label} from r2:${R2_BUCKET}/Bots ..."
        mkdir -p "${SRC_ROOT}/Bots"
        files="$(mktemp)"
        if ! { rclone lsf -R --files-only --filter-from "$filter" "r2:${R2_BUCKET}/Bots" > "${files}.listed" \
            && drop_incomplete_checkpoints < "${files}.listed" > "$files" \
            && copy_last_files_last "r2:${R2_BUCKET}/Bots" "${SRC_ROOT}/Bots" "$files"; }; then
            echo "[entrypoint] WARNING: seed failed — training may start from scratch."
        fi
        rm -f "$filter" "$files" "${files}.listed"
    done
}

# Starts sshd if the host injected an authorized key. Entrypoint mode replaces
# Vast.ai's/RunPod's own SSH-setup script (see Documentation/RemoteTraining/VastAI.md),
# so without this nothing in the container ever listens on port 22. Both hosts use
# the same $PUBLIC_KEY convention for this; no-op (and no sshd) when it's unset, e.g.
# a local `docker run`.
start_sshd() {
    if [[ -z "${PUBLIC_KEY:-}" ]]; then
        return 0
    fi
    mkdir -p ~/.ssh
    chmod 700 ~/.ssh
    echo "$PUBLIC_KEY" >> ~/.ssh/authorized_keys
    chmod 600 ~/.ssh/authorized_keys
    echo "[entrypoint] PUBLIC_KEY set — starting sshd."
    /usr/sbin/sshd
}

# True when running on a recognized self-terminating cloud host. RunPod injects
# RUNPOD_POD_ID; Vast.ai injects CONTAINER_ID + CONTAINER_API_KEY (per-instance
# scoped key). Keyed on CONTAINER_API_KEY for Vast because CONTAINER_ID alone is
# too generic to be a reliable signal.
on_cloud_host() {
    [[ -n "${RUNPOD_POD_ID:-}" ]] && return 0
    [[ -n "${CONTAINER_ID:-}" && -n "${CONTAINER_API_KEY:-}" ]] && return 0
    return 1
}

# Destroy the current cloud instance to stop billing, selecting the host's CLI.
# Only called after a verified export, or when this disk never held a checkpoint of its own. A missing/failed CLI warns and leaves the
# instance up for manual termination (never silently strands the meter running
# without telling the operator).
self_terminate() {
    if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
        echo "[entrypoint] Nothing left to save. Self-terminating RunPod pod ${RUNPOD_POD_ID}."
        if command -v runpodctl >/dev/null 2>&1; then
            # The first is the older spelling, which works with the key RunPod puts in every pod.
            runpodctl remove pod "$RUNPOD_POD_ID" \
                || runpodctl pod delete "$RUNPOD_POD_ID" \
                || echo "[entrypoint] WARNING: self-terminate failed — terminate manually."
        else
            echo "[entrypoint] WARNING: runpodctl not found — cannot self-terminate. Terminate manually."
        fi
    elif [[ -n "${CONTAINER_ID:-}" && -n "${CONTAINER_API_KEY:-}" ]]; then
        echo "[entrypoint] Nothing left to save. Self-terminating Vast.ai instance ${CONTAINER_ID}."
        if command -v vastai >/dev/null 2>&1; then
            vastai destroy instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" --yes \
                || echo "[entrypoint] WARNING: self-terminate failed — terminate manually."
        else
            echo "[entrypoint] WARNING: vastai not found — cannot self-terminate. Terminate manually."
        fi
    else
        echo "[entrypoint] WARNING: no recognized cloud host — terminate manually."
    fi
}

# Periodically export the manifest's files to R2 while the trainer runs, so a lost instance
# costs at most one interval of progress. Reuses run_export verbatim, so a backup
# and the final export are byte-for-byte the same operation. Disabled when R2 is
# unconfigured or BACKUP_INTERVAL_SECONDS<=0. A failed cycle warns and retries;
# it never idles or self-terminates (only the FINAL export gates lifecycle).
backup_loop() {
    local agent="${1:-}" preset="${2:-}"
    local interval="${BACKUP_INTERVAL_SECONDS:-600}"
    # Disabled when R2 is unconfigured, or when the interval is not a positive
    # integer (treats a typo like "10m" as "off" instead of erroring on the
    # arithmetic test below).
    if [[ -z "${R2_BUCKET:-}" ]] || ! [[ "$interval" =~ ^[0-9]+$ ]] || [[ "$interval" -le 0 ]]; then
        return 0
    fi
    while true; do
        sleep "$interval"
        echo "[entrypoint] Periodic backup to R2 ..."
        run_export "$agent" "$preset" || echo "[entrypoint] WARNING: periodic backup had failures — retrying next interval."
        run_export_log   # mirror the final path: also push the latest log snapshot
    done
}

# The running trainer, and the setup step that runs before it; empty when there is none.
trainer_pid=""
step_pid=""

# 1 when a stop arrived before the trainer started.
stop_pending=0

# Runs a command in the background as the leader of its own process group, so stop_group also reaches the rclone it started,
# and a Control+C in an attached terminal reaches only this script. Its process id is left in $!.
run_in_group() {
    set -m
    "$@" < /dev/null &
    set +m
}

# Stops a process group that run_in_group started. $1 = its leader's process id.
stop_group() {
    kill -TERM -- "-$1" 2>/dev/null || true
}

# Waits until a process is gone and returns its exit code. $1 = process id.
wait_for_exit() {
    local exit_code final_code
    wait "$1"; exit_code=$?
    while kill -0 "$1" 2>/dev/null; do
        wait "$1"; exit_code=$?
    done

    # A trapped signal makes `wait` return early with the signal's code, even when the process ends at that moment.
    # Bash keeps the real code, and answers 127 only when it no longer knows the process.
    wait "$1" 2>/dev/null; final_code=$?
    if [[ $final_code -ne 127 ]]; then exit_code=$final_code; fi
    return $exit_code
}

# Passes a stop on to whatever is running. The trainer then saves a checkpoint and exits.
# A second TERM would kill it outright, so a stop that arrives before trainer_pid is set is held and sent once.
forward_term() {
    if [[ -n "$trainer_pid" ]]; then
        kill -TERM "$trainer_pid" 2>/dev/null || true
        return 0
    fi
    stop_pending=1
    if [[ -n "$step_pid" ]]; then stop_group "$step_pid"; fi
}

# USR1 (`docker kill -s USR1`) makes the trainer skip to its next queued stage.
forward_usr1() {
    if [[ -n "$trainer_pid" ]]; then kill -USR1 "$trainer_pid" 2>/dev/null || true; fi
}

# Runs a setup step that a stop can end early, or nothing when a stop has already arrived. $@ = the command.
run_step() {
    if [[ $stop_pending -eq 1 ]]; then return 0; fi
    run_in_group "$@"
    step_pid=$!

    # A stop between the check above and step_pid had nothing to end yet.
    if [[ $stop_pending -eq 1 ]]; then stop_group "$step_pid"; fi
    wait_for_exit "$step_pid"
    step_pid=""
}

# Exports what this disk holds, then ends the instance, or idles when the export failed. Never returns.
# $1 = exit code, $2 = "autosaves" when the last progress may be only in an autosave.
finish_run() {
    # Nothing is writing autosaves any more, so even the newest one can go up.
    TEMP_CHECKPOINT_MIN_AGE=0s

    local export_ok
    run_export "$seed_agent" "$seed_preset" "${2:-}"; export_ok=$?

    # Upload the run log too (non-critical — never folded into export_ok).
    run_export_log

    # Self-manage lifecycle ONLY on a recognized cloud host that has R2 configured.
    # Every other environment (local docker, other hosts) falls through to a normal exit.
    if [[ -n "${R2_BUCKET:-}" ]] && on_cloud_host; then
        if [[ $export_ok -ne 0 ]]; then
            echo "[entrypoint] Export FAILED — idling so you can recover checkpoints. Terminate manually."
            sleep infinity
        else
            self_terminate
        fi
    fi

    exit "$1"
}

# Ends a launch that trained nothing. Left up, the instance would bill or restart into the same thing.
# A disk that outlived an earlier launch may hold checkpoints that never reached R2, so those are exported first.
# $1 = exit code.
exit_without_training() {
    if [[ -n "$earlier_checkpoints" ]]; then finish_run "$1" autosaves; fi

    if [[ -n "${R2_BUCKET:-}" ]] && on_cloud_host; then
        run_export_log
        self_terminate
    fi
    exit "$1"
}

main() {
    # Installed first, because process 1 ignores a signal it has no handler for.
    trap forward_term TERM INT
    trap forward_usr1 USR1

    # Capture the entire entrypoint's output (trainer + [entrypoint] lines) to a
    # container-local log while still streaming live to the console. `tee` (no -a)
    # truncates LOG_FILE, so each run starts a fresh log. This does NOT disturb
    # trainer_pid below (process substitution and `exec` do not set $!; only the
    # backgrounded trainer does): the trainer is still a normal background job.
    # -i: a Control+C in an attached terminal must not end the log before the final export.
    exec > >(tee -i "$LOG_FILE") 2>&1

    # The seed/export agent and preset, derived the same way run_seed does.
    seed_agent="$(resolve_option_arg agent "$@")"
    seed_preset="$(resolve_preset "$@")"
    build_trainer_args "$@"
    earlier_checkpoints="$(list_local_checkpoints)"

    if ! check_run_can_sync "$@"; then
        exit_without_training 2
    fi

    start_sshd

    run_step run_seed "$@"
    run_step run_seed_newest_temp_checkpoints "$seed_agent" "$seed_preset"
    remove_half_seeded_checkpoints "$earlier_checkpoints"

    if [[ $stop_pending -eq 1 ]]; then
        echo "[entrypoint] Stopped before training started."
        exit_without_training 0
    fi

    # Launch the trainer in the background so we can trap signals and export after it exits.
    run_in_group ForgeConsoleTrainer "${TRAINER_ARGS[@]}"
    trainer_pid=$!
    if [[ $stop_pending -eq 1 ]]; then kill -TERM "$trainer_pid" 2>/dev/null || true; fi

    # Periodically back up the manifest's files to R2 while training runs (no-op
    # without R2 or with BACKUP_INTERVAL_SECONDS<=0). Killed before the final export
    # below so the two never run concurrently.
    run_in_group backup_loop "$seed_agent" "$seed_preset"
    backup_pid=$!

    wait_for_exit "$trainer_pid"; trainer_exit=$?

    # Stop the periodic backup, a running upload included, so it doesn't compete with the final export.
    stop_group "$backup_pid"
    wait_for_exit "$backup_pid"

    # A trainer that crashed may have left its last progress only in an autosave.
    autosaves=""
    if [[ $trainer_exit -ne 0 ]]; then autosaves=autosaves; fi
    finish_run "$trainer_exit" "$autosaves"
}

# Only run main when executed directly; sourcing (e.g. tests) just loads the helpers.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
