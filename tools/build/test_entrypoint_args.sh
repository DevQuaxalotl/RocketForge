#!/usr/bin/env bash
# Checks how entrypoint.sh derives the seed/export agent and preset, and the trainer arguments, from the pod start command,
# and how it seeds, exports and prunes checkpoints.
# Sources entrypoint.sh for its functions only (its main is guarded), so no training is launched.
# The sync checks need rclone and run against a temp folder that stands in for R2; without rclone they are skipped.
#
# Usage: bash tools/build/test_entrypoint_args.sh
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# shellcheck source=../../entrypoint.sh
source "$REPO_ROOT/entrypoint.sh"

failures=0

# $1 = label, $2 = option name, $3 = expected value, remaining = the start command's arguments.
expect_option() {
    local label="$1" option="$2" expected="$3" actual
    shift 3
    actual="$(resolve_option_arg "$option" "$@")"
    if [[ "$actual" == "$expected" ]]; then
        echo "PASS  $label"
    else
        echo "FAIL  $label: expected '$expected', got '$actual'"
        failures=$((failures + 1))
    fi
}

expect_option "no arguments" agent ""
expect_option "--agent example-agent" agent "example-agent" --agent example-agent
expect_option "train --agent example-agent --no-metrics" agent "example-agent" train --agent example-agent --no-metrics
expect_option "--no-metrics" agent "" --no-metrics
expect_option "preset: no arguments" preset ""
expect_option "preset: --preset sweep" preset "sweep" --preset sweep
expect_option "preset: train --agent example-agent --preset sweep" preset "sweep" train --agent example-agent --preset sweep
expect_option "preset: agent only" preset "" --agent example-agent
expect_option "agent beside preset" agent "example-agent" --preset sweep --agent example-agent
expect_option "preset: trailing option without a value" preset "" --preset

# $1 = label, $2 = expected preset, remaining = the start command's arguments.
expect_preset() {
    local label="$1" expected="$2" actual
    shift 2
    actual="$(resolve_preset "$@")"
    if [[ "$actual" == "$expected" ]]; then
        echo "PASS  $label"
    else
        echo "FAIL  $label: expected '$expected', got '$actual'"
        failures=$((failures + 1))
    fi
}

expect_preset "seed preset: no arguments" main
expect_preset "seed preset: agent only" main --agent example-agent
expect_preset "seed preset: --preset sweep" sweep train --preset sweep
expect_preset "seed preset: --file without --preset" main --file /tmp/settings.json

# $1 = label, $2 = expected trainer arguments joined by spaces, remaining = the start command's arguments.
expect_trainer_args() {
    local label="$1" expected="$2" actual
    shift 2
    build_trainer_args "$@"
    actual="${TRAINER_ARGS[*]}"
    if [[ "$actual" == "$expected" ]]; then
        echo "PASS  $label"
    else
        echo "FAIL  $label: expected '$expected', got '$actual'"
        failures=$((failures + 1))
    fi
}

expect_trainer_args "trainer: no arguments" "--preset main"
expect_trainer_args "trainer: options only" "--agent example-agent --no-metrics --preset main" --agent example-agent --no-metrics
expect_trainer_args "trainer: train command" "train --agent example-agent --preset main" train --agent example-agent
expect_trainer_args "trainer: preset named" "train --preset sweep" train --preset sweep
expect_trainer_args "trainer: --file named" "--file /tmp/settings.json" --file /tmp/settings.json
expect_trainer_args "trainer: other command untouched" "list agents" list agents

# $1 = label, $2 = expected exit code, $3 = R2_BUCKET, remaining = the start command's arguments.
expect_can_sync() {
    local label="$1" expected="$2" actual=0
    R2_BUCKET="$3"
    shift 3
    check_run_can_sync "$@" > /dev/null || actual=$?
    if [[ $actual -eq $expected ]]; then
        echo "PASS  $label"
    else
        echo "FAIL  $label: expected exit $expected, got $actual"
        failures=$((failures + 1))
    fi
}

expect_can_sync "sync check: preset run" 0 bucket train --preset sweep
expect_can_sync "sync check: --stage" 1 bucket train --stage example-stage
expect_can_sync "sync check: --file without train" 1 bucket --file /tmp/settings.json
expect_can_sync "sync check: --stage without R2" 0 "" train --stage example-stage
expect_can_sync "sync check: other command" 0 bucket training-benchmark --stage example-stage

# $1 = label, $2 = expected files, one per line and sorted, $3 = folder to list.
expect_files() {
    local label="$1" expected="$2" actual
    actual="$(cd "$3" && find . -type f | sed 's#^\./##' | LC_ALL=C sort)"
    if [[ "$actual" == "$expected" ]]; then
        echo "PASS  $label"
    else
        printf 'FAIL  %s: expected\n%s\ngot\n%s\n' "$label" "$expected" "$actual"
        failures=$((failures + 1))
    fi
}

# $1 = label, $2 = expected exit code, remaining = the command.
expect_exit() {
    local label="$1" expected="$2" actual=0
    shift 2
    "$@" > /dev/null 2>&1 || actual=$?
    if [[ $actual -eq $expected ]]; then
        echo "PASS  $label"
    else
        echo "FAIL  $label: expected exit $expected, got $actual"
        failures=$((failures + 1))
    fi
}

SEGMENT=bot/Models/V1/segments/v1.00_stage

# Writes the given files under a segment checkpoint. $1 = Bots folder, $2 = folder under the segment, remaining = file names.
make_checkpoint() {
    local folder="$1/$SEGMENT/$2" file
    shift 2
    mkdir -p "$folder"
    for file in "$@"; do echo "$file" > "$folder/$file"; done
}

# Runs main in a shell of its own with stand-ins for everything outside the container, and prints what they logged.
# The slow stand-ins do their work in a child process, as rclone does, so only stopping the whole group ends them.
# $1 = folder for the run's files, $2 = seconds the seed takes, $3 = trainer's exit code,
# $4 = the event that a stop follows, or empty for none, $5 = a checkpoint folder under the segment that an earlier launch left, or empty.
run_main_with_stand_ins() {
    local folder="$1"
    mkdir -p "$folder"
    touch "$folder/events.txt"
    if [[ -n "$5" ]]; then make_checkpoint "$folder/pod/Bots" "$5" POLICY.lt RUNNING_STATS.json; fi

    # shellcheck disable=SC2016
    SEED_SECONDS="$2" TRAINER_EXIT="$3" bash -c '
        source "$1/entrypoint.sh"
        LOG_FILE="$2/training.log"
        SRC_ROOT="$2/pod"
        events="$2/events.txt"
        R2_BUCKET=bucket BACKUP_INTERVAL_SECONDS=1
        on_cloud_host() { true; }
        start_sshd() { :; }
        self_terminate() { echo terminated >> "$events"; }
        run_export_log() { :; }
        # Logs "seeding" from the child, because Git Bash can lose a signal sent to a group while it starts a process.
        run_seed() { bash -c "echo seeding >> \"\$1\"; sleep $SEED_SECONDS; echo seeded >> \"\$1\"" _ "$events"; }
        run_seed_newest_temp_checkpoints() { :; }
        ForgeConsoleTrainer() {
            trap "echo saved >> \"$events\"; exit 0" TERM
            echo training >> "$events"
            sleep 2 & wait $!
            return "$TRAINER_EXIT"
        }
        run_export() {
            # Only a periodic backup waits for autosaves to settle. Its upload must not outlive the trainer.
            if [[ "$TEMP_CHECKPOINT_MIN_AGE" == 2m ]]; then
                bash -c "sleep 2; echo late backup >> \"\$1\"" _ "$events"
                return
            fi
            echo "exported min-age=$TEMP_CHECKPOINT_MIN_AGE ${3:-no autosaves}" >> "$events"
        }
        main train
    ' _ "$REPO_ROOT" "$folder" > /dev/null 2>&1 &
    local pid=$!
    if [[ -n "$4" ]]; then
        until grep -qx "$4" "$folder/events.txt" || ! kill -0 "$pid" 2>/dev/null; do sleep 0.1; done
        kill -TERM "$pid"
    fi
    wait "$pid"
    echo "exit $?" >> "$folder/events.txt"

    # Long enough for a seed or a backup that was left running to log its end.
    sleep 4
    cat "$folder/events.txt"
}

# $1 = label, $2 = expected events, one per line, remaining = run_main_with_stand_ins' arguments after the folder.
expect_run() {
    local label="$1" expected="$2" folder actual
    shift 2
    folder="$(mktemp -d)"
    actual="$(run_main_with_stand_ins "$folder" "$@")"
    rm -rf "$folder"
    if [[ "$actual" == "$expected" ]]; then
        echo "PASS  $label"
    else
        printf 'FAIL  %s: expected\n%s\ngot\n%s\n' "$label" "$expected" "$actual"
        failures=$((failures + 1))
    fi
}

expect_run "run: a finished run ends its backup, exports once and terminates" \
"seeding
seeded
training
exported min-age=0s no autosaves
terminated
exit 0" 0 0 "" ""

expect_run "run: a crashed run needs its autosaves" \
"seeding
seeded
training
exported min-age=0s autosaves
terminated
exit 3" 0 3 "" ""

expect_run "run: a stop while training saves and exports" \
"seeding
seeded
training
saved
exported min-age=0s no autosaves
terminated
exit 0" 0 0 training ""

expect_run "run: a stop during the seed ends it and trains nothing" \
"seeding
terminated
exit 0" 3 0 seeding ""

expect_run "run: a stop during the seed first exports what an earlier launch left" \
"seeding
exported min-age=0s autosaves
terminated
exit 0" 3 0 seeding checkpoints/900

run_sync_checks() {
    local root
    root="$(mktemp -d)"
    trap 'rm -rf "$root"' RETURN

    # A local folder stands in for the bucket.
    export RCLONE_CONFIG_R2_TYPE=alias RCLONE_CONFIG_R2_REMOTE="$root/remote"
    R2_BUCKET=bucket
    SRC_ROOT="$root/pod"
    SUPERSEDED_AUTOSAVES_FILE="$root/superseded.txt"
    RCLONE_SYNC_FLAGS=(--update -q)
    TEMP_CHECKPOINT_MIN_AGE=0s
    local remote_bots="$root/remote/bucket/Bots"
    mkdir -p "$SRC_ROOT/Bots" "$remote_bots"

    # Stands in for the trainer, whose manifest lists every checkpoint of the one segment.
    ForgeConsoleTrainer() {
        case "$*" in
            settings-path*) echo "Bots/bot/forge_settings.json" ;;
            *--temp-checkpoints*) printf '+ /%s/temp_checkpoints/**\n- **\n' "$SEGMENT" ;;
            *) printf -- '- temp_checkpoints/**\n+ /%s/**\n- **\n' "$SEGMENT" ;;
        esac
    }

    make_checkpoint "$remote_bots" checkpoints/100 POLICY.lt RUNNING_STATS.json
    make_checkpoint "$remote_bots" checkpoints/200 POLICY.lt
    make_checkpoint "$remote_bots" temp_checkpoints/90 POLICY.lt RUNNING_STATS.json
    make_checkpoint "$remote_bots" temp_checkpoints/1000 POLICY.lt RUNNING_STATS.json
    make_checkpoint "$remote_bots" temp_checkpoints/2000 POLICY.lt

    run_seed --agent bot > /dev/null 2>&1
    run_seed_newest_temp_checkpoints bot main > /dev/null 2>&1
    expect_files "seed: complete checkpoints and the newest complete autosave" \
"$SEGMENT/checkpoints/100/POLICY.lt
$SEGMENT/checkpoints/100/RUNNING_STATS.json
$SEGMENT/temp_checkpoints/1000/POLICY.lt
$SEGMENT/temp_checkpoints/1000/RUNNING_STATS.json" "$SRC_ROOT/Bots"

    expect_files "seed: deletes nothing online" \
"checkpoints/100/POLICY.lt
checkpoints/100/RUNNING_STATS.json
checkpoints/200/POLICY.lt
temp_checkpoints/1000/POLICY.lt
temp_checkpoints/1000/RUNNING_STATS.json
temp_checkpoints/2000/POLICY.lt
temp_checkpoints/90/POLICY.lt
temp_checkpoints/90/RUNNING_STATS.json" "$remote_bots/$SEGMENT"

    # A seed that was cut off leaves a checkpoint without its last file. The one that was here before stays.
    local earlier
    make_checkpoint "$SRC_ROOT/Bots" checkpoints/50 POLICY.lt
    earlier="$(list_local_checkpoints)"
    make_checkpoint "$SRC_ROOT/Bots" checkpoints/400 POLICY.lt
    make_checkpoint "$SRC_ROOT/Bots" temp_checkpoints/3000 POLICY.lt
    remove_half_seeded_checkpoints "$earlier" > /dev/null
    expect_files "cut-off seed: removes only the checkpoints it left half-downloaded" \
"checkpoints/100/POLICY.lt
checkpoints/100/RUNNING_STATS.json
checkpoints/50/POLICY.lt
temp_checkpoints/1000/POLICY.lt
temp_checkpoints/1000/RUNNING_STATS.json" "$SRC_ROOT/Bots/$SEGMENT"
    rm -rf "$SRC_ROOT/Bots/$SEGMENT/checkpoints/50"

    # The first copy of an export fails, so nothing may look complete and nothing may be pruned.
    make_checkpoint "$SRC_ROOT/Bots" checkpoints/300 POLICY.lt RUNNING_STATS.json
    rclone() {
        if [[ "$1" == copy ]]; then return 1; fi
        command rclone "$@"
    }
    run_export bot main > /dev/null 2>&1 && { echo "FAIL  export: a failed copy must fail the export"; failures=$((failures + 1)); }
    unset -f rclone
    expect_files "failed export: keeps every autosave" \
"1000/POLICY.lt
1000/RUNNING_STATS.json
2000/POLICY.lt
90/POLICY.lt
90/RUNNING_STATS.json" "$remote_bots/$SEGMENT/temp_checkpoints"

    # The last file goes up only after the checkpoint's other files.
    local copies="$root/copies.txt"
    rclone() {
        [[ "$1" == copy ]] && grep -h "checkpoints/300/" "$5" >> "$copies"
        command rclone "$@"
    }
    run_export bot main > /dev/null 2>&1 || { echo "FAIL  export: expected success"; failures=$((failures + 1)); }
    unset -f rclone

    # Only a run that crashed needs its autosaves up before the instance may go.
    make_checkpoint "$SRC_ROOT/Bots" temp_checkpoints/1500 POLICY.lt RUNNING_STATS.json
    rclone() {
        if [[ "$1" == copy ]] && grep -q "temp_checkpoints/1500/" "$5"; then return 1; fi
        command rclone "$@"
    }
    expect_exit "export: a failed autosave upload is only a warning" 0 run_export bot main
    expect_exit "export after a crash: a failed autosave upload fails it" 1 run_export bot main autosaves
    unset -f rclone
    rm -rf "$SRC_ROOT/Bots/$SEGMENT/temp_checkpoints/1500"

    if [[ "$(cat "$copies")" == "$SEGMENT/checkpoints/300/POLICY.lt"$'\n'"$SEGMENT/checkpoints/300/RUNNING_STATS.json" ]]; then
        echo "PASS  export: sends RUNNING_STATS.json last"
    else
        echo "FAIL  export order: $(cat "$copies")"
        failures=$((failures + 1))
    fi

    expect_files "good export: prunes only autosaves older than the newest complete one" \
"1000/POLICY.lt
1000/RUNNING_STATS.json
2000/POLICY.lt" "$remote_bots/$SEGMENT/temp_checkpoints"
}

if command -v rclone > /dev/null; then
    run_sync_checks
else
    echo "SKIP  sync checks: rclone is not installed"
fi

if [[ $failures -ne 0 ]]; then
    echo "$failures case(s) failed."
    exit 1
fi

echo "All cases passed."
