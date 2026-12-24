"""Shared helpers: which C++ lines changed since a git revision.

Used by format_changed.py, check_layout.py and verify_tokens.py.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

CPP_SUFFIXES = {".cpp", ".h", ".hpp", ".cu", ".cuh", ".inl"}

# Code nobody here owns: vendored libraries and generated files.
EXCLUDED_PARTS = ("RocketSimV3/upstream/", "/pybind11/", "/third_party/", "/external/", "/libtorch/")

HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def repo_root() -> Path:
	output = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout
	return Path(output.strip())


def is_cpp(path: str) -> bool:
	return Path(path).suffix in CPP_SUFFIXES and not any(part in path for part in EXCLUDED_PARTS)


def is_comment_or_blank(line: str) -> bool:
	stripped = line.strip()
	return not stripped or stripped.startswith(("//", "/*", "*"))


def untracked_files(paths: list[str]) -> list[str]:
	"""New files that git doesn't track yet, which no diff shows. Ignored files are left out."""
	command = ["git", "ls-files", "--others", "--exclude-standard", "--full-name", "-z", "--"] + paths
	listed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=True).stdout
	return [name for name in listed.split("\0") if name]


def changed_files(base: str) -> list[str]:
	"""Every C++ file under the current folder that differs from base, also when lines were only removed or the whole file was."""
	command = ["git", "diff", "--name-only", "--no-renames", "-z", base, "--", "."]
	listed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=True).stdout
	return sorted(filter(is_cpp, {name for name in listed.split("\0") if name} | set(untracked_files(["."]))))


def changed_ranges(base: str, paths: list[str] | None = None, code_only: bool = True) -> dict[str, list[tuple[int, int]]]:
	"""
	Maps each changed C++ file to its changed line ranges (1-based, inclusive) in the working tree.
	A file that git doesn't track yet counts as changed from its first line to its last.
	With code_only, a hunk whose added lines are all comments or blank lines is left out,
	so a comment-only sweep doesn't pull old code into a pass.
	"""
	paths = paths or ["."]
	command = ["git", "diff", "-U0", "--no-color", "--no-ext-diff", base, "--"] + paths
	diff = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout

	ranges: dict[str, list[tuple[int, int]]] = {}
	current = None
	start = count = 0
	added: list[str] = []

	def flush():
		if current and count > 0 and (not code_only or not all(is_comment_or_blank(line) for line in added)):
			ranges.setdefault(current, []).append((start, start + count - 1))

	for line in diff.splitlines():
		if line.startswith("+++ "):
			flush()
			added = []
			count = 0
			name = line[4:].strip()
			current = name[2:] if name.startswith("b/") and is_cpp(name[2:]) else None
		elif line.startswith("@@"):
			flush()
			added = []
			match = HUNK_HEADER.match(line)
			start = int(match.group(1))
			count = int(match.group(2)) if match.group(2) is not None else 1
		elif line.startswith("+") and current:
			added.append(line[1:])

	flush()

	root = repo_root()
	for name in filter(is_cpp, untracked_files(paths)):
		lines = len((root / name).read_text(encoding="utf-8", errors="replace").splitlines())
		if lines:
			ranges[name] = [(1, lines)]

	return ranges


def line_in(ranges: list[tuple[int, int]], number: int) -> bool:
	return any(first <= number <= last for first, last in ranges)
