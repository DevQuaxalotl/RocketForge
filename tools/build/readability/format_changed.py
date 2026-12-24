"""Runs clang-format on the code lines changed since a git revision.

Usage: python format_changed.py <base> [paths...] [--check]

Only changed code lines are formatted, so old code around them keeps its layout (CodeStandards.md, "Formatting with .clang-format").
A file indented with spaces, as most of ForgeGUI is, is formatted with spaces instead of the config's tabs.
--check lists the files that would change and exits 1 if any would, without writing.
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from changed_lines import changed_ranges, repo_root


def find_clang_format() -> str:
	from_env = os.environ.get("CLANG_FORMAT")
	if from_env:
		return from_env

	pattern = r"C:\Program Files*\Microsoft Visual Studio\2022\*\VC\Tools\Llvm\x64\bin\clang-format.exe"
	found = sorted(glob.glob(pattern))
	if found:
		return found[0]

	return "clang-format"


def indents_with_spaces(path: Path) -> bool:
	spaces = tabs = 0
	for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
		if line.startswith("    "):
			spaces += 1
		elif line.startswith("\t"):
			tabs += 1

	return spaces > tabs


def spaces_style(root: Path) -> str:
	"""Writes a copy of the repository config that indents with spaces, and returns its --style argument."""
	text = (root / ".clang-format").read_text(encoding="utf-8").replace("UseTab: Always", "UseTab: Never")
	folder = Path(tempfile.mkdtemp(prefix="rf-format-"))
	(folder / ".clang-format").write_bytes(text.encode("utf-8"))
	return f"file:{folder / '.clang-format'}"


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("base")
	parser.add_argument("paths", nargs="*")
	parser.add_argument("--check", action="store_true")
	args = parser.parse_args()

	root = repo_root()
	os.chdir(root)
	clang_format = find_clang_format()
	space_style = None
	pending = []

	for name, ranges in sorted(changed_ranges(args.base, args.paths).items()):
		path = root / name
		if not path.exists():
			continue

		style = "file"
		if indents_with_spaces(path):
			space_style = space_style or spaces_style(root)
			style = space_style

		command = [clang_format, f"--style={style}"] + [f"--lines={first}:{last}" for first, last in ranges]
		if args.check:
			before = path.read_bytes()
			after = subprocess.run(command + [str(path)], capture_output=True, check=True).stdout
			if after != before:
				pending.append(name)
		else:
			subprocess.run(command + ["-i", str(path)], check=True)
			print(name)

	if args.check:
		for name in pending:
			print(name)

		return 1 if pending else 0

	return 0


if __name__ == "__main__":
	sys.exit(main())
