#!/usr/bin/env python3
"""Reject proof placeholders and every project-owned axiom declaration."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNED = [
    ROOT / "DRN.lean",
    *sorted((ROOT / "DRN").rglob("*.lean")),
    *sorted((ROOT / "Audit").rglob("*.lean")),
]
PLACEHOLDER = re.compile(r"\b(?:sorry|admit|by\?|exact\?)\b")
AXIOM_DECL = re.compile(
    r"(?m)^[ \t]*(?:(?:public|private|protected)\s+)?axioms?\b"
)


def strip_comments_and_strings(text: str) -> str:
    """Replace Lean comments and string/character contents with whitespace."""
    out: list[str] = []
    i = 0
    block_depth = 0
    line_comment = False
    string_quote: str | None = None
    while i < len(text):
        pair = text[i : i + 2]
        ch = text[i]
        if line_comment:
            if ch == "\n":
                line_comment = False
                out.append(ch)
            else:
                out.append(" ")
            i += 1
        elif block_depth:
            if pair == "/-":
                block_depth += 1
                out.extend("  ")
                i += 2
            elif pair == "-/":
                block_depth -= 1
                out.extend("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
        elif string_quote:
            if ch == "\\" and i + 1 < len(text):
                out.extend("  ")
                i += 2
            elif ch == string_quote:
                string_quote = None
                out.append(" ")
                i += 1
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
        elif pair == "--":
            line_comment = True
            out.extend("  ")
            i += 2
        elif pair == "/-":
            block_depth = 1
            out.extend("  ")
            i += 2
        elif ch in {'"', "'"}:
            string_quote = ch
            out.append(" ")
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def main() -> int:
    failures: list[str] = []
    for path in OWNED:
        clean = strip_comments_and_strings(path.read_text(encoding="utf-8"))
        patterns = [PLACEHOLDER, AXIOM_DECL]
        for pattern in patterns:
            for match in pattern.finditer(clean):
                line = clean.count("\n", 0, match.start()) + 1
                token = match.group(0).strip().split()[0]
                failures.append(f"{path.relative_to(ROOT)}:{line}: prohibited `{token}`")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print(f"Placeholder check passed ({len(OWNED)} Lean source files scanned).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
