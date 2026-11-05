"""Shared javalang parsing helpers for the MBL_CKG pipeline.

This module is the single Java-AST layer used by ``kg_builder.py`` (to extract
entities/relations from every ``.java`` file) and by ``evaluate.py`` (to resolve
ground-truth methods).  The public signatures here are load-bearing: other tasks
import them by name.
"""

from __future__ import annotations

import javalang
import javalang.tree
from javalang.parser import JavaSyntaxError
from javalang.tokenizer import LexerError


def strip_comments(src: str) -> str:
    """Remove ``//``, ``/* ... */`` and javadoc comments, plus string/char literals.

    Newlines are preserved (including newlines *inside* block comments) so that
    every remaining token keeps its original line number.  A hand-written scanner
    is used instead of a regex so that braces appearing inside comments or string
    literals (e.g. ``"{"`` or ``/** { brace } */``) do not confuse the result.
    String and char literal *contents* are dropped but the surrounding quotes are
    kept, so the output remains parseable.
    """
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]

        # Line comment: drop up to (but not including) the newline.
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i)
            if j == -1:
                break  # comment runs to end of input
            i = j  # keep the newline itself
            continue

        # Block / javadoc comment: drop contents but keep every newline.
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            j = i + 2
            while j < n and not (src[j] == "*" and j + 1 < n and src[j + 1] == "/"):
                if src[j] == "\n":
                    out.append("\n")
                j += 1
            i = j + 2 if j < n else n
            continue

        # String literal: keep the quotes, drop the contents (escape-aware).
        if c == '"':
            out.append('"')
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == '"':
                    break
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            if i < n:
                out.append('"')
                i += 1
            continue

        # Char literal: same treatment as strings.
        if c == "'":
            out.append("'")
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == "'":
                    break
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            if i < n:
                out.append("'")
                i += 1
            continue

        out.append(c)
        i += 1

    return "".join(out)


def parse_java(src: str):
    """Parse Java source into a ``javalang.tree.CompilationUnit``.

    Returns ``None`` whenever javalang cannot tokenize or parse the input:
    ``JavaSyntaxError`` (parser), ``LexerError`` (tokenizer, e.g. an unterminated
    block comment — javalang raises this *before* the parser runs) or
    ``TypeError`` (input is not a string).  Never raises, so callers can treat a
    ``None`` as a counted parse failure rather than a crash.
    """
    try:
        return javalang.parse.parse(src)
    except (JavaSyntaxError, LexerError, TypeError):
        return None


def _iter_nodes(node):
    """Yield ``node`` and every descendant (handling plain nodes and lists)."""
    if node is None:
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _iter_nodes(item)
        return
    if isinstance(node, javalang.tree.Node):
        yield node
        for value in node.children:
            yield from _iter_nodes(value)


def method_start_end(node) -> tuple[int, int]:
    """Return ``(start_line, end_line)`` for a method/constructor node.

    ``start_line`` comes from ``node.position``.  ``end_line`` is the **maximum**
    ``position.line`` among positioned nodes inside the node (body/local
    declarations/return), since javalang never positions the closing brace.
    Falls back to ``start_line`` when nothing inside is positioned.
    """
    start = node.position.line if node.position is not None else 0
    end = start
    for child in _iter_nodes(node):
        pos = getattr(child, "position", None)
        if pos is not None and pos.line and pos.line > end:
            end = pos.line
    return start, end


def param_type(p) -> str:
    """Best-effort type string for a single method parameter.

    Derived from ``p.type.name`` (works for ``BasicType``/``ReferenceType``);
    array dimensions are appended so ``IConsole[] consoles`` yields ``IConsole[]``.
    """
    t = getattr(p, "type", None)
    if t is None:
        return ""
    name = getattr(t, "name", None)
    if name is None:
        return "" if t.__class__.__name__ == "VoidType" else str(t)
    return name + "[]" * len(getattr(t, "dimensions", None) or [])


def method_signature(node) -> str:
    """Build a human-readable signature for a method or constructor.

    e.g. ``"public void consolesRemoved(IConsole, IConsole)"``.  Constructors
    omit the return type and use the class name (``node.name``).

    Modifiers are emitted in **sorted** order: javalang stores ``node.modifiers``
    as a Python ``set``, so joining it directly would make the signature depend on
    per-process hash order (``PYTHONHASHSEED``).  Sorting keeps the signature
    stable across the ``kg_builder`` and ``evaluate`` processes that must agree on
    it (and preserves the project's determinism goal).
    """
    modifiers = " ".join(sorted(node.modifiers)) if node.modifiers else ""
    params = ", ".join(param_type(p) for p in node.parameters)

    if isinstance(node, javalang.tree.ConstructorDeclaration):
        parts = [modifiers, f"{node.name}({params})"]
    else:
        return_type = ""
        if node.return_type is not None:
            return_type = getattr(node.return_type, "name", "") or ""
        parts = [modifiers, return_type, f"{node.name}({params})"]

    return " ".join(part for part in parts if part)


def parse_methods(src: str, file_path: str) -> list[dict]:
    """Return one dict per ``MethodDeclaration``/``ConstructorDeclaration``.

    Each dict has keys ``file``, ``name``, ``signature``, ``start_line`` and
    ``end_line``.  Returns an empty list when the source cannot be parsed.
    """
    cu = parse_java(src)
    if cu is None:
        return []

    results: list[dict] = []
    for node in _iter_nodes(cu):
        if isinstance(
            node, (javalang.tree.MethodDeclaration, javalang.tree.ConstructorDeclaration)
        ):
            start, end = method_start_end(node)
            results.append(
                {
                    "file": file_path,
                    "name": node.name,
                    "signature": method_signature(node),
                    "start_line": start,
                    "end_line": end,
                }
            )
    return results
