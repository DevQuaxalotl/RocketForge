# Readability tools

Scripts that bring changed C++ code up to the layout rules in [CodeStandards.md](../../../Documentation/CodeStandards.md)
without touching old code, and prove that a layout pass changed nothing else.
They need Python 3.9 or later and no packages.
Files that git doesn't track yet count as changed from their first line to their last.
Run them from anywhere in the repository.

| Script | What it does |
|---|---|
| `format_changed.py <base>` | Runs clang-format on the code lines changed since `<base>`, using the repository `.clang-format`. Comment-only hunks are skipped, so a comment sweep doesn't reformat old code. Files indented with spaces stay with spaces. `--check` only lists the files that would change. |
| `check_layout.py <base>` | Lists what clang-format can't judge on the changed lines, each kind tagged with the CodeStandards.md rule it checks: comments touching the statement above, blocks without a blank line around them, wrapped class declarations without a blank line around them, header members without spacing, public functions without a contract comment, and long lines. Test files are skipped unless `--include-tests` is given. `--min-run N` also lists runs of more than N statements, as prompts only: lines that do the same job stay together (SPACE-1). `--json` for a machine-readable list. |
| `verify_tokens.py --base <rev>` | Compares each changed file's C++ tokens with `<rev>`, ignoring comments and whitespace, except the line break that ends a preprocessor directive. New files have nothing to compare with, so it names them as skipped. `--keep-comments` also requires identical comment text. `--before-dir <folder>` compares with saved copies instead. Exits 1 on any difference. |

clang-format comes from the `CLANG_FORMAT` environment variable, or else the copy bundled with Visual Studio 2022, or else `PATH`.

## A layout pass

1. Save the starting point: commit, or copy the files to a folder.
2. `python tools/build/readability/format_changed.py <base>` formats the changed code.
3. `python tools/build/readability/check_layout.py <base>` lists what is left.
   Fix the findings by hand, or hand each file and its findings to an agent with the rule
   "add or remove blank lines and line breaks only".
   A `no-contract` finding is a prompt to consider a comment, not always a fault.
   Where a function's steps run together, add blank lines between steps, never inside a run of lines doing the same job.
4. `python tools/build/readability/verify_tokens.py --base HEAD --keep-comments` proves that only layout changed.
   Use it without `--keep-comments` when the pass also edited comments.
5. Build and run the tests.

`<base>` is the commit before the work being tidied, for example the commit a feature branch started from.
