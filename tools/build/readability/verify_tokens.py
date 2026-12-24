"""Checks that a layout pass changed only whitespace, and optionally comments, in C++ files.

Usage:
  python verify_tokens.py --base <git-rev> [paths...]           compare the working tree with a revision
  python verify_tokens.py --before-dir <folder> [paths...]      compare with copies saved under <folder>
  add --keep-comments to also require identical comment text (blank-line and indent passes)

With no paths, every changed C++ file is checked.
Exits 1 and lists each file whose token stream differs, with the first differing token.
A file with no earlier version has nothing to compare with, so it is named as skipped.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from changed_lines import changed_files, repo_root

TOKEN = re.compile(
	r"""
	(?P<raw>R"(?P<delim>[^(\s]*)\(.*?\)(?P=delim)")
	| (?P<string>(?:u8|u|U|L)?"(?:\\.|[^"\\\n])*")
	| (?P<char>(?:u8|u|U|L)?'(?:\\.|[^'\\\n])*')
	| (?P<line_comment>//[^\n]*)
	| (?P<block_comment>/\*.*?\*/)
	| (?P<word>[A-Za-z_]\w*)
	| (?P<number>\.?\d(?:[\w.]|[eEpP][+-])*)
	| (?P<punct>::|->\*?|\+\+|--|<<=?|>>=?|<=>|[<>!=]=|&&|\|\||[-+*/%&|^]=|\.\.\.|\S)
	| (?P<space>\s+)
	""",
	re.VERBOSE | re.DOTALL,
)


# Stands for the line break that ends a preprocessor directive, the one place where a line break changes the code.
DIRECTIVE_END = "<end of directive>"

# A backslash that ends a line joins it to the next one everywhere but in a raw string.
RAW_STRING_OR_JOINED_LINES = re.compile(r'(R"([^(\s]*)\(.*?\)\2")|\\\r?\n', re.DOTALL)


def join_lines(text: str) -> str:
	return RAW_STRING_OR_JOINED_LINES.sub(lambda match: match.group(1) or "", text)


def tokens(text: str, keep_comments: bool) -> list[str]:
	result = []
	in_directive = False
	starts_line = True

	for match in TOKEN.finditer(join_lines(text)):
		kind = match.lastgroup
		if kind == "space":
			if "\n" in match.group():
				if in_directive:
					result.append(DIRECTIVE_END)
				in_directive = False
				starts_line = True
			continue

		if starts_line and match.group() == "#":
			in_directive = True
		if kind != "block_comment":
			starts_line = False

		if kind in ("line_comment", "block_comment"):
			if keep_comments:
				result.append(" ".join(match.group().split()))
			continue

		result.append(match.group())

	# The end of the file ends a directive too.
	if in_directive:
		result.append(DIRECTIVE_END)

	return result


def first_difference(before: list[str], after: list[str]) -> str:
	for index, (old, new) in enumerate(zip(before, after)):
		if old != new:
			context = " ".join(before[max(0, index - 6):index])
			return f"token {index}: '{old}' became '{new}' after: {context}"

	return f"lengths differ: {len(before)} tokens before, {len(after)} after"


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	source = parser.add_mutually_exclusive_group(required=True)
	source.add_argument("--base")
	source.add_argument("--before-dir")
	parser.add_argument("--keep-comments", action="store_true")
	parser.add_argument("paths", nargs="*")
	args = parser.parse_args()

	root = repo_root()
	paths = args.paths
	if not paths:
		if not args.base:
			parser.error("give paths when comparing with --before-dir")

		paths = changed_files(args.base)

	failures = 0
	skipped = []
	for name in paths:
		name = name.replace("\\", "/")
		if not (root / name).exists():
			failures += 1
			print(f"{name}: deleted")
			continue

		current = (root / name).read_text(encoding="utf-8", errors="replace")
		if args.base:
			shown = subprocess.run(["git", "show", f"{args.base}:{name}"], capture_output=True, cwd=root)
			if shown.returncode != 0:
				skipped.append(name)
				continue

			previous = shown.stdout.decode("utf-8", errors="replace")
		else:
			saved = Path(args.before_dir) / name
			if not saved.exists():
				skipped.append(name)
				continue

			previous = saved.read_text(encoding="utf-8", errors="replace")

		before = tokens(previous, args.keep_comments)
		after = tokens(current, args.keep_comments)
		if before != after:
			failures += 1
			print(f"{name}: {first_difference(before, after)}")

	for name in skipped:
		print(f"{name}: skipped, no earlier version to compare with")

	if failures:
		print(f"{failures} file(s) changed more than layout")
		return 1

	print(f"{len(paths) - len(skipped)} file(s) changed layout only, {len(skipped)} skipped")
	return 0


if __name__ == "__main__":
	sys.exit(main())
