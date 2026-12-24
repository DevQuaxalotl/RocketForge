"""Flags readability problems on the C++ lines changed since a git revision.

Usage: python check_layout.py <base> [paths...] [--json] [--include-tests] [--min-run N]

What it flags, with the CodeStandards.md rule each kind checks:
  comment-touches      SPACE-2  a comment that starts right after a statement
  block-spacing        SPACE-4  a multi-line if/for/while/switch/try block with a statement right before or after it
  wrapped-declaration  SPACE-7  a class member declared over several lines with no blank line above or below it
  member-spacing       SPACE-8  a header member comment with no blank line above it
  no-contract          HDR-3    a public function declared in a header with no comment above it (a prompt, not always a fault)
  long-line            LEN-1    a line over 140 columns (tabs count 4)
  dangling-qualifier   PARAM-2  a lone `const;` or `override {` left after a signature that only just overflowed
  dense-run            SPACE-1  only with --min-run N: more than N statements in a row with no blank line.
                                A prompt to look for steps; lines that do the same job stay together.

Test files (ForgeTrainingTests/, ForgeGUI/tests/) are skipped unless --include-tests is given.

clang-format handles signatures, one-liners and spacing between definitions; run format_changed.py first.
The output is a work list for a person or a model; it doesn't change files.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from changed_lines import changed_ranges, is_comment_or_blank, line_in, repo_root

CONTROL = re.compile(r"^\s*(?:\}\s*)?(?:if|for|while|switch|try|do)\b.*\{\s*$")
STATEMENT_END = re.compile(r"[;)]\s*$")
FUNCTION_DECLARATION = re.compile(r"^\s*(?:virtual\s+|static\s+|explicit\s+|inline\s+)*[\w:<>,\s*&~]+\s+[*&]?~?\w+\s*\(.*\)\s*(?:const\s*)?(?:override\s*)?(?:=\s*0\s*)?;\s*$")
DANGLING_QUALIFIER = re.compile(r"^\s*(?:const|override|noexcept|final)(?:\s+(?:const|override|noexcept|final))*\s*[;{]\s*$")
ACCESS = re.compile(r"^\s*(public|private|protected)\s*:")
RAW_STRING_START = re.compile(r'R"([^()\\\s]{0,16})\(')


def is_statement(line: str) -> bool:
	stripped = line.strip()
	return bool(stripped) and not is_comment_or_blank(line) and stripped not in ("{", "}", "};") and not stripped.startswith("#")


def is_comment_line(line: str) -> bool:
	return line.strip().startswith(("/**", "*", "//"))


def has_space_above(lines: list[str], start: int) -> bool:
	"""True when the declaration starting at index start, with any comment above it, follows a blank line or opens its scope."""
	index = start - 1

	while index >= 0 and is_comment_line(lines[index]):
		index -= 1

	above = lines[index].strip() if index >= 0 else ""
	return not above or above.endswith("{") or bool(ACCESS.match(above))


def has_space_below(following: str) -> bool:
	below = following.strip()
	return not below or below.startswith("}") or bool(ACCESS.match(below))


def is_test_path(name: str) -> bool:
	return name.startswith(("ForgeTrainingTests/", "ForgeGUI/tests/"))


def check_file(path: Path, ranges, min_run: int) -> list[dict]:
	lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
	findings = []
	header = path.suffix in (".h", ".hpp")

	def add(number: int, kind: str, text: str):
		if line_in(ranges, number):
			findings.append({"line": number, "kind": kind, "text": text})

	run_start = None
	run_length = 0
	wrapped_start = None
	# One entry per open brace: the access level when the brace opens a class or struct body, otherwise None.
	scopes: list[str | None] = []
	pending_class = None
	depth = 0
	raw_end = None
	for index, line in enumerate(lines):
		number = index + 1

		# The body of a multi-line raw string literal is text, not code, so none of the checks apply to it.
		if raw_end is not None:
			if raw_end in line:
				raw_end = None

			continue

		raw_start = RAW_STRING_START.search(line)
		if raw_start and f'){raw_start.group(1)}"' not in line[raw_start.end():]:
			raw_end = f'){raw_start.group(1)}"'
			line = line[:raw_start.start()] + '""'

		previous = lines[index - 1] if index > 0 else ""
		following = lines[index + 1] if index + 1 < len(lines) else ""
		stripped = line.strip()

		# Lines inside an open parenthesis, or ending with a comma, continue one wrapped statement rather than starting another.
		continues_statement = depth > 0 or stripped.endswith(",") or previous.rstrip().endswith(":")
		code = re.sub(r'"(?:\\.|[^"\\])*"|//.*$', "", line)
		depth_before = depth
		depth = max(0, depth + code.count("(") - code.count(")"))

		if len(line.expandtabs(4)) > 140:
			add(number, "long-line", f"{len(line.expandtabs(4))} columns")

		if continues_statement and run_length > 0:
			pass
		elif is_statement(line) and not stripped.endswith("{") and not stripped.startswith("}"):
			if run_length == 0:
				run_start = number

			run_length += 1
		else:
			if min_run and run_length > min_run and not header:
				add(run_start, "dense-run", f"{run_length} statements in a row (lines {run_start}-{number - 1})")

			run_length = 0

		if DANGLING_QUALIFIER.match(line) and previous.rstrip().endswith(")"):
			add(number, "dangling-qualifier", "qualifier left alone on its line; put one parameter per line and close with ') const'")

		if stripped.startswith("//") and STATEMENT_END.search(previous) and not previous.strip().startswith("//"):
			add(number, "comment-touches", "comment right after a statement")

		if CONTROL.match(line) and not stripped.startswith("}") and STATEMENT_END.search(previous) and not is_comment_or_blank(previous):
			add(number, "block-spacing", "no blank line before this block")

		if stripped == "}" and is_statement(following) and not following.strip().startswith(("else", "catch", "}", "while")):
			add(number + 1, "block-spacing", "no blank line after the block above")

		if header:
			# Only declarations directly in a class body count; calls inside inline bodies and nested private types don't.
			in_class_body = bool(scopes) and scopes[-1] is not None
			if ACCESS.match(line) and in_class_body:
				scopes[-1] = ACCESS.match(line).group(1)

			member_access = scopes[-1] if in_class_body else None

			class_head = re.match(r"^\s*(?:template\s*<.*>\s*)?(class|struct)\b[^;()]*$", code)
			if class_head:
				pending_class = "public" if class_head.group(1) == "struct" else "private"

			for character in code:
				if character == "{":
					scopes.append(pending_class)
					pending_class = None
				elif character == "}" and scopes:
					scopes.pop()

			if stripped.startswith("/**") and previous.strip() and not previous.strip().endswith("{") and not ACCESS.match(previous):
				add(number, "member-spacing", "member comment with no blank line above")

			if member_access is not None and depth_before == 0 and code.rstrip().endswith("("):
				wrapped_start = index
			elif wrapped_start is not None and depth == 0:
				if stripped.endswith(";") and not has_space_above(lines, wrapped_start):
					add(wrapped_start + 1, "wrapped-declaration", "no blank line above this multi-line declaration")

				if stripped.endswith(";") and not has_space_below(following):
					add(number + 1, "wrapped-declaration", "no blank line below the multi-line declaration above")

				wrapped_start = None

			if member_access == "public" and FUNCTION_DECLARATION.match(line) and not previous.strip().endswith("*/") and not previous.strip().startswith("//"):
				add(number, "no-contract", "public function with no comment")

	if min_run and run_length > min_run and not header:
		add(run_start, "dense-run", f"{run_length} statements in a row")

	return findings


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("base")
	parser.add_argument("paths", nargs="*")
	parser.add_argument("--json", action="store_true")
	parser.add_argument("--include-tests", action="store_true")
	parser.add_argument("--min-run", type=int, default=0, help="flag runs longer than N statements; 0 (the default) turns the check off")
	args = parser.parse_args()

	root = repo_root()
	report = {}
	for name, ranges in sorted(changed_ranges(args.base, args.paths).items()):
		path = root / name

		if is_test_path(name) and not args.include_tests:
			continue

		if path.exists():
			findings = check_file(path, ranges, args.min_run)
			if findings:
				report[name] = findings

	if args.json:
		print(json.dumps(report, indent=1))
	else:
		for name, findings in report.items():
			for finding in findings:
				print(f"{name}:{finding['line']}: {finding['kind']}: {finding['text']}")

	total = sum(len(findings) for findings in report.values())
	print(f"{total} finding(s) in {len(report)} file(s)", file=sys.stderr)
	return 0


if __name__ == "__main__":
	sys.exit(main())
