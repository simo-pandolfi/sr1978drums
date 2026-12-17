# sr1978drums - PE 1978 drum machine in Rust
# Copyright (c) 2026 Simone Pandolfi
# Rust port of py78drums - see README.md
#
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Repository hygiene checks for sr1978drums.

Checks every file tracked by git (``git ls-files``):

* text files use LF line endings only (no CR), end with a newline and
  have no UTF-8 BOM;
* ``.rs`` files start with the ``//`` license header and ``.py`` files
  with the ``#`` license header.

Binary files (containing a NUL byte) are skipped. Run from anywhere
inside the repository:

    python3 -I scripts/check_repo.py

Exit status 0 if every check passes, 1 otherwise.
"""

import pathlib
import subprocess
import sys

HEADER = [
    "sr1978drums - PE 1978 drum machine in Rust",
    "Copyright (c) 2026 Simone Pandolfi",
    "Rust port of py78drums - see README.md",
    "",
    "SPDX-License-Identifier: MIT OR Apache-2.0",
]

COMMENT_PREFIX = {".rs": "//", ".py": "#"}


def expected_header(prefix):
    return [(prefix + " " + line).rstrip() for line in HEADER]


def check_file(path):
    """Return the list of problems found in one file."""
    data = path.read_bytes()
    if b"\0" in data:
        return []
    problems = []
    if data.startswith(b"\xef\xbb\xbf"):
        problems.append("UTF-8 BOM")
    cr_count = data.count(b"\r")
    if cr_count:
        problems.append(f"CR characters ({cr_count})")
    if data and not data.endswith(b"\n"):
        problems.append("no final newline")
    prefix = COMMENT_PREFIX.get(path.suffix)
    if prefix is not None:
        text = data.decode("utf-8", errors="replace")
        head = [line.rstrip() for line in text.splitlines()[: len(HEADER)]]
        if head != expected_header(prefix):
            problems.append("missing or wrong license header")
    return problems


def main():
    root = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    files = subprocess.run(
        ["git", "ls-files", "-z"],
        capture_output=True, text=True, check=True, cwd=root,
    ).stdout.split("\0")
    failed = 0
    checked = 0
    for name in filter(None, files):
        path = pathlib.Path(root, name)
        if not path.is_file():
            continue
        checked += 1
        for problem in check_file(path):
            print(f"{name}: {problem}")
            failed += 1
    print(f"{checked} files checked, {failed} problem(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
