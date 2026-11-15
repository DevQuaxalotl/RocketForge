#!/usr/bin/env bash
# Checks how entrypoint.sh derives the seed/export agent and preset, and the trainer arguments, from the pod start command.
# Sources entrypoint.sh for its functions only (its main is guarded), so nothing is launched or synced.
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

if [[ $failures -ne 0 ]]; then
    echo "$failures case(s) failed."
    exit 1
fi

echo "All cases passed."
