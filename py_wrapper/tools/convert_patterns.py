# sr1978drums - PE 1978 drum machine in Rust
# Copyright (c) 2026 Simone Pandolfi
# Rust port of py78drums - see README.md
#
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Convert a py78drums pattern file (``sequencer/patterns.py`` or a file of
the same form) into the JSON file read by the ``sequencer`` example.

Run from the ``py_wrapper`` folder (no compiled module needed)::

    python -m tools.convert_patterns SOURCE.py OUTPUT.json

The source is read with ``ast``, without running it: the first top-level
assignment of a dict literal whose name starts with ``PATTERNS`` (for example
``PATTERNS``). Each rhythm is a dict with an optional
``steps`` (default 32) and one list of 0/1 per voice (``bd``, ``sd``, ``hb``,
``lb``, ``cd``, ``lc``, ``sc``, ``mr``, ``cl``); the script checks that every
list has ``steps`` values, all 0 or 1, and that the voices are known.

Output, in the order of the source::

    {
      "source": "patterns.py",
      "dict": "PATTERNS",
      "patterns": [
        {"name": "Vintage Rock", "steps": 32, "voices": {
          "bd": [1,0,0,0, ...],
          ...
        }},
        ...
      ]
    }
"""

import ast
import json
import pathlib
import sys

VOICES = ("bd", "sd", "hb", "lb", "cd", "lc", "sc", "mr", "cl")
STEPS_DEFAULT = 32


def load(path):
    tree = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id.startswith("PATTERNS")
                and isinstance(node.value, ast.Dict)):
            return node.targets[0].id, ast.literal_eval(node.value)
    sys.exit(f"{path}: no top-level PATTERNS... = {{...}} dict")


def check(name, rhythm):
    steps = rhythm.get("steps", STEPS_DEFAULT)
    if not isinstance(steps, int) or steps < 1:
        sys.exit(f"{name}: bad steps {steps!r}")
    voices = {}
    for key, value in rhythm.items():
        if key == "steps":
            continue
        if key not in VOICES:
            sys.exit(f"{name}: unknown voice {key!r}")
        if len(value) != steps:
            sys.exit(f"{name}/{key}: {len(value)} values, {steps} expected")
        if any(v not in (0, 1) for v in value):
            sys.exit(f"{name}/{key}: values must be 0 or 1")
        voices[key] = [int(v) for v in value]
    return steps, voices


def dump(source, dict_name, rhythms):
    """JSON with one line per voice, for reading and editing by hand."""
    out = ["{",
           f'  "source": {json.dumps(source)},',
           f'  "dict": {json.dumps(dict_name)},',
           '  "patterns": [']
    for i, (name, steps, voices) in enumerate(rhythms):
        out.append(f'    {{"name": {json.dumps(name)}, "steps": {steps}, "voices": {{')
        items = list(voices.items())
        for j, (v, seq) in enumerate(items):
            groups = ", ".join(",".join(str(x) for x in seq[k:k + 4]) for k in range(0, len(seq), 4))
            out.append(f'      "{v}": [{groups}]{"," if j < len(items) - 1 else ""}')
        out.append(f'    }}}}{"," if i < len(rhythms) - 1 else ""}')
    out += ["  ]", "}"]
    return "\n".join(out) + "\n"


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    dict_name, patterns = load(src)
    rhythms = [(name, *check(name, r)) for name, r in patterns.items()]
    text = dump(src.name, dict_name, rhythms)
    json.loads(text)  # the hand-made layout must still be valid JSON
    dst.write_text(text, encoding="utf-8", newline="\n")
    print(f"{dst}: {len(rhythms)} rhythms from {src.name} ({dict_name})")


if __name__ == "__main__":
    main()
