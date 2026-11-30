"""Redirected output on Windows uses cp1252, so printing a character it lacks stops the run."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _unprintable_strings(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    # Function and class docstrings are never printed.  Module docstrings are checked:
    # some scripts show theirs in --help.
    unprinted = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and ast.get_docstring(node) is not None
    }
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in unprinted:
            characters = sorted({char for char in node.value if not char.encode("cp1252", errors="ignore")})
            if characters:
                codes = ", ".join(f"U+{ord(char):04X}" for char in characters)
                found.append(f"{path.relative_to(ROOT).as_posix()}:{node.lineno} contains {codes}")
    return found


def test_strings_can_be_printed_with_the_windows_encoding() -> None:
    paths = [path for folder in ("src", "scripts") for path in sorted((ROOT / folder).rglob("*.py"))]
    assert paths
    found = [problem for path in paths for problem in _unprintable_strings(path)]
    assert not found, "\n".join(found)
