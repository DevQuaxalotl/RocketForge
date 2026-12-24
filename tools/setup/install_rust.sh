#!/usr/bin/env bash
# Installs the Rust toolchain RocketForge needs to build RocketSim v3. Nothing is installed without a "yes".
#
#   ./tools/setup/install_rust.sh          # asks before installing
#   ./tools/setup/install_rust.sh --yes    # no prompt, for scripted use
#
# When rustup is already installed this only adds the pinned toolchain, after asking too.
set -euo pipefail

TOOLCHAIN="1.99.0"

YES=0
for arg in "$@"; do
  case "$arg" in
    --yes|-y) YES=1 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

# Exits unless the user agrees or passed --yes. $1 = question.
confirm_install() {
  if [ "$YES" -eq 1 ]; then return 0; fi
  if [ ! -t 0 ]; then
    echo "Nothing was installed: there is no terminal to confirm the install. Re-run with --yes to install without asking." >&2
    exit 1
  fi
  read -r -p "$1 [y/N] " answer
  case "$answer" in
    y|Y|yes|YES) ;;
    *) echo "Cancelled. Nothing was installed."; exit 1 ;;
  esac
}

if command -v rustup >/dev/null 2>&1; then
  installed="$(rustup toolchain list)"
  if grep -qF "$TOOLCHAIN-" <<< "$installed"; then
    echo "Rust $TOOLCHAIN is already installed."
    exit 0
  fi

  echo "rustup is already installed, but not Rust $TOOLCHAIN, which RocketSim v3 is built with."
  confirm_install "Add Rust $TOOLCHAIN (minimal profile) now?"
  rustup toolchain install "$TOOLCHAIN" --profile minimal
  exit 0
fi

if command -v cargo >/dev/null 2>&1; then
  echo "Rust is installed without rustup, which RocketForge needs to build with its pinned Rust $TOOLCHAIN."
  echo "Installing rustup leaves that Rust in place. Whichever is first on PATH is the one a terminal uses."
fi

echo "This will install:"
echo "  - rustup, from https://sh.rustup.rs"
echo "  - Rust $TOOLCHAIN (minimal profile)"
echo "  into $HOME/.rustup and $HOME/.cargo (about 300 MB)."

confirm_install "Install Rust now?"

curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "$TOOLCHAIN"

# rustup updates shell profiles, not this process's PATH.
"$HOME/.cargo/bin/cargo" --version

echo "Rust installed. Rebuild RocketForge (tools/build/build_and_test.sh) to enable RocketSim v3."
