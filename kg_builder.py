"""Whole-project code knowledge graph builder.

Parses every ``.java`` file at a repository snapshot and extracts the six
entity types and seven relation types used by the MBL_CKG method-level defect
localizer.

Entities (``node["type"]``): ``Package``, ``Class``, ``Method``, ``Parameter``,
``Variable``, ``Comment``.
Relations (``triple[1]``): ``hasClass``, ``hasMethod``, ``Extend``,
``hasVariable``, ``hasParameter``, ``MethodCall``, ``hasComment``.
"""

from __future__ import annotations

import json
import os
import subprocess
import tarfile

import javalang
import javalang.tree

from config import Config, cache_path
from java_parse import (
    method_signature,
    method_start_end,
    parse_java,
    strip_comments,
)
from repo_manager import RepoManager

_TYPE_DECLARATIONS = (
    javalang.tree.ClassDeclaration,
    javalang.tree.InterfaceDeclaration,
    javalang.tree.EnumDeclaration,
    javalang.tree.AnnotationDeclaration,
)

#: Diagnostics only: ``(file, repr(exc))`` for the parse failures of the most
#: recent :func:`build_graph_from_sources` call (capped).  Not part of the graph.
LAST_PARSE_ERRORS: list[tuple[str, str]] = []


def _simple_type_name(type_node) -> str:
    """Return the simple name of a javalang type reference (``""`` if none)."""
    if type_node is None:
        return ""
    name = getattr(type_node, "name", None)
    if name:
        return name
    return type_node.__class__.__name__


def _clean_javadoc(raw_lines: list[str], start_line: int) -> str | None:
    """Return the text of the ``/** ... */`` block ending just before *start_line*.

    ``start_line`` is the 1-based line of the documented declaration.  Uses the
    *raw* source (``strip_comments`` blanks comment bodies).  Returns ``None``
    when no javadoc block immediately precedes the declaration.
    """
    i = start_line - 2  # 0-based index of the line just above the declaration
    while i >= 0 and raw_lines[i].strip() == "":
        i -= 1
    if i < 0 or not raw_lines[i].strip().endswith("*/"):
        return None
    end = i
    j = i
    while j >= 0 and "/*" not in raw_lines[j]:
        j -= 1
    if j < 0 or not raw_lines[j].strip().startswith("/**"):
        return None
    body = raw_lines[j : end + 1]
    cleaned = []
    for line in body:
        line = line.strip()
        if line.startswith("/**"):
            line = line[3:]
        if line.endswith("*/"):
            line = line[:-2]
        line = line.strip()
        if line.startswith("*"):
            line = line[1:].strip()
        if line:
            cleaned.append(line)
    text = "\n".join(cleaned).strip()
    return text or None


def _nested_types(decl):
    """Yield the type declarations directly nested inside *decl*."""
    for child in getattr(decl, "body", None) or []:
        if isinstance(child, _TYPE_DECLARATIONS):
            yield child


def build_graph_from_sources(sources) -> dict:
    """Build the knowledge graph from an iterable of ``(file, source)`` pairs.

    This is the pure, testable core: it never touches git or the network.
    """
    nodes: list[dict] = []
    triples = []
    method_index: dict[str, int] = {}
    node_ids: dict[tuple[str, str], int] = {}

    del LAST_PARSE_ERRORS[:]

    stats = {
        "files": 0,
        "entities": 0,
        "relations": 0,
        "parse_failures": 0,
        "ambiguous_calls": 0,
        "missing_files": 0,
        "snapshot": None,
        "unresolved_calls": 0,
    }

    # Global resolution state, filled while parsing.
    calls: list[dict] = []
    pending_extends: list[tuple[int, str, str]] = []  # (sub_id, super_simple, package)
    methods_by_name: dict[tuple[str, int], list[int]] = {}  # (name, arity) -> ids
    class_of_method: dict[int, int] = {}  # method_id -> class_id
    class_simple: dict[int, str] = {}  # class_id -> simple name
    class_by_simple: dict[str, list[tuple[int, str]]] = {}  # simple -> [(id, fq)]
    method_file: dict[int, str] = {}  # method_id -> file defining it
    method_fq: dict[int, str] = {}  # method_id -> fully-qualified class name

    def add_node(name, type_, file=None, start_line=None, end_line=None, signature=None):
        key = (type_, name)
        existing = node_ids.get(key)
        if existing is not None:
            return existing
        nid = len(nodes)
        nodes.append(
            {
                "id": nid,
                "name": name,
                "type": type_,
                "file": file,
                "start_line": start_line,
                "end_line": end_line,
                "signature": signature,
            }
        )
        node_ids[key] = nid
        return nid

    def add_edge(head, relation, tail):
        triples.append([head, relation, tail])

    def process_method(method, package, class_name, class_id, file, raw_lines, field_types):
        """Emit Method/Parameter/Variable/Comment entities and record calls."""
        simple = method.name
        sig = method_signature(method)
        start, end = method_start_end(method)
        # Dot-separated name: package.Class.method(paramTypes)  (R2)
        params_part = sig.split("(", 1)[1] if "(" in sig else ")"
        method_name = f"{package}.{class_name}.{simple}({params_part}"
        method_id = add_node(
            method_name,
            "Method",
            file=file,
            start_line=start,
            end_line=end,
            signature=sig,
        )
        add_edge(class_id, "hasMethod", method_id)
        method_index.setdefault(sig, method_id)
        method_index.setdefault(f"{file}::{simple}", method_id)
        methods_by_name.setdefault((simple, len(method.parameters)), []).append(method_id)
        class_of_method[method_id] = class_id
        method_file[method_id] = file
        method_fq[method_id] = f"{package}.{class_name}"

        # Parameters: 包.类.方法.参数
        scope_types = dict(field_types)
        for param in method.parameters:
            p_type = _simple_type_name(getattr(param, "type", None))
            scope_types[param.name] = p_type
            pname = f"{package}.{class_name}.{simple}.{param.name}"
            pid = add_node(pname, "Parameter")
            add_edge(method_id, "hasParameter", pid)

        # Local variables: 包.类.方法.变量
        for _, lvd in method.filter(javalang.tree.LocalVariableDeclaration):
            l_type = _simple_type_name(getattr(lvd, "type", None))
            for declarator in lvd.declarators:
                scope_types[declarator.name] = l_type
                vname = f"{package}.{class_name}.{simple}.{declarator.name}"
                vid = add_node(vname, "Variable")
                add_edge(method_id, "hasVariable", vid)

        # Javadoc immediately preceding the method (raw source).
        text = _clean_javadoc(raw_lines, start)
        if text:
            cid = add_node(text, "Comment")
            add_edge(method_id, "hasComment", cid)

        # Record invocations for global MethodCall resolution.
        for _, inv in method.filter(javalang.tree.MethodInvocation):
            calls.append(
                {
                    "member": inv.member,
                    "arity": len(inv.arguments or []),
                    "qualifier": inv.qualifier,
                    "from": method_id,
                    "owner_class": class_id,
                    "file": file,
                    "scope_types": dict(scope_types),
                }
            )

    def process_type(decl, prefix, package, file, raw_lines):
        class_name = f"{prefix}.{decl.name}" if prefix else decl.name
        fq = f"{package}.{class_name}"
        class_id = add_node(fq, "Class", file=file)
        simplify = decl.name
        class_simple[class_id] = simplify
        class_by_simple.setdefault(simplify, []).append((class_id, fq))

        package_id = add_node(package, "Package")
        add_edge(package_id, "hasClass", class_id)

        extends = getattr(decl, "extends", None)
        if extends is not None:
            # A ClassDeclaration's ``extends`` is one ReferenceType; an
            # InterfaceDeclaration's is a list of them.
            if isinstance(extends, (list, tuple)):
                for node in extends:
                    pending_extends.append(
                        (class_id, _simple_type_name(node), package)
                    )
            else:
                pending_extends.append(
                    (class_id, _simple_type_name(extends), package)
                )
        implements = getattr(decl, "implements", None) or []
        for iface in implements:
            pending_extends.append((class_id, _simple_type_name(iface), package))

        field_types: dict[str, str] = {}
        for field in getattr(decl, "fields", None) or []:
            f_type = _simple_type_name(getattr(field, "type", None))
            for declarator in field.declarators:
                field_types[declarator.name] = f_type
                vname = f"{package}.{class_name}.{declarator.name}"
                vid = add_node(vname, "Variable")
                add_edge(class_id, "hasVariable", vid)

        for method in getattr(decl, "methods", None) or []:
            process_method(method, package, class_name, class_id, file, raw_lines, field_types)
        for ctor in getattr(decl, "constructors", None) or []:
            process_method(
                ctor, package, class_name, class_id, file, raw_lines, field_types
            )

        for nested in _nested_types(decl):
            process_type(nested, class_name, package, file, raw_lines)

    for file, source in sources:
        stats["files"] += 1
        usable = source if isinstance(source, str) else str(source)
        raw_lines = usable.splitlines()
        try:
            stripped = strip_comments(usable)
            tree = parse_java(stripped)
        except Exception as exc:
            # javalang can raise LexerError/TokenError (not only JavaSyntaxError)
            # on malformed input — count it as a parse failure, never propagate.
            tree = None
            if len(LAST_PARSE_ERRORS) < 500:
                LAST_PARSE_ERRORS.append((file, repr(exc)))
        if tree is None:
            stats["parse_failures"] += 1
            continue
        try:
            package = tree.package.name if tree.package is not None else "<default>"
            for decl in tree.types or []:
                if isinstance(decl, _TYPE_DECLARATIONS):
                    process_type(decl, "", package, file, raw_lines)
        except Exception as exc:
            stats["parse_failures"] += 1
            if len(LAST_PARSE_ERRORS) < 500:
                LAST_PARSE_ERRORS.append((file, repr(exc)))

    # --- global resolution: Extend edges -----------------------------------
    for sub_id, super_simple, package in pending_extends:
        candidates = class_by_simple.get(super_simple)
        if not candidates:
            continue  # JDK / external type: not part of this project
        chosen = None
        for cid, fq in candidates:
            if fq == f"{package}.{super_simple}":
                chosen = cid
                break
        if chosen is None:
            chosen = candidates[0][0]
        add_edge(sub_id, "Extend", chosen)

    # --- global resolution: MethodCall edges (R10, precision-first) --------
    # Emit a MethodCall edge ONLY when the target is unambiguous:
    #   (a) the receiver's declared type narrows the global (name, arity)
    #       candidate set to exactly one method, or
    #   (b) the global candidate set is itself exactly one method.
    # Otherwise emit no edge and count the call as ambiguous.  Precision matters
    # more than recall: these edges feed TransH (Task 4) and the method-level
    # aggregation (Task 7); "connect all candidates" made MethodCall ~91% of all
    # relations (~35 per method) versus the paper's ~40% share.
    for call in calls:
        member = call["member"]
        if member is None:
            stats["unresolved_calls"] += 1
            continue
        candidates = methods_by_name.get((member, call["arity"]))
        if not candidates:
            stats["unresolved_calls"] += 1
            continue

        # Rank candidates closest-first (same file -> same package -> rest) so
        # that any narrowing / picking below prefers the nearest definition.
        qualifier = call["qualifier"]
        declared = call["scope_types"].get(qualifier) if qualifier else None
        call_fq = method_fq.get(call["from"], "")
        call_pkg = call_fq.rsplit(".", 1)[0] if "." in call_fq else ""
        scored = []
        for mid in candidates:
            same_file = method_file.get(mid) == call["file"]
            mid_fq = method_fq.get(mid, "")
            mid_pkg = mid_fq.rsplit(".", 1)[0] if "." in mid_fq else ""
            distance = 0 if same_file else (1 if mid_pkg == call_pkg else 2)
            scored.append((distance, mid))
        scored.sort(key=lambda pair: pair[0])
        candidates = [mid for _, mid in scored]

        # (a) receiver-type narrowing: keep only methods whose declaring class
        # simple name matches the qualifier's declared type.  Do not fall back to
        # the un-narrowed set — a candidate left after narrowing wins only if it
        # is then unique, otherwise the call stays ambiguous.
        if qualifier and declared:
            narrowed = [
                mid
                for mid in candidates
                if class_simple.get(class_of_method.get(mid)) == declared
            ]
            if len(narrowed) == 1:
                add_edge(call["from"], "MethodCall", narrowed[0])
                continue
            if len(narrowed) > 1:
                stats["ambiguous_calls"] += 1
                continue
            # narrowed is empty: fall through to rule (b) on the global set.

        # (b) globally unique candidate.
        if len(candidates) == 1:
            add_edge(call["from"], "MethodCall", candidates[0])
        else:
            stats["ambiguous_calls"] += 1

    stats["entities"] = len(nodes)
    stats["relations"] = len(triples)
    return {"nodes": nodes, "triples": triples, "method_index": method_index, "stats": stats}


def _iter_archive(proc):
    """Yield ``(member_name, raw_bytes)`` for every ``.java`` in *proc*'s tar stream."""
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".java"):
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            yield member.name, handle.read()


def snapshot_sources(repo_dir: str, snapshot: str):
    """Yield ``(repo_relative_path, source)`` for every ``.java`` at *snapshot*.

    Streams a single ``git archive`` through :mod:`tarfile` so no working tree
    is required (the AspectJ clone is a blobless partial clone).  Git's stderr
    is captured and its exit status checked, so a bad snapshot SHA or a missing
    repository raises a clear :class:`RuntimeError` instead of silently yielding
    nothing.
    """
    proc = subprocess.Popen(
        ["git", "-C", repo_dir, "archive", snapshot],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    error = None
    try:
        for name, data in _iter_archive(proc):
            yield name, data.decode("utf-8", "ignore")
    except BaseException as exc:  # noqa: BLE001 - re-raised after cleanup
        error = exc
        raise
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        stderr = b""
        if proc.stderr is not None:
            stderr = proc.stderr.read()
            proc.stderr.close()
        returncode = proc.wait()
        # A non-zero exit means git itself failed (bad snapshot SHA, missing repo,
        # unreadable object); surface its stderr rather than yielding nothing.
        # GeneratorExit is the consumer abandoning the stream early — not an error.
        if returncode != 0 and not isinstance(error, GeneratorExit):
            detail = stderr.decode("utf-8", "ignore").strip() or f"exit code {returncode}"
            raise RuntimeError(f"git archive failed for {snapshot}: {detail}") from error


class KnowledgeGraphBuilder:
    """Build and cache the whole-project knowledge graph for a dataset."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()

    def build(self) -> dict:
        repo_dir = RepoManager(self.cfg.repos_dir).ensure_cloned(self.cfg.dataset)
        sources = snapshot_sources(repo_dir, self.cfg.snapshot_commit)
        kg = build_graph_from_sources(sources)
        kg["stats"]["snapshot"] = self.cfg.snapshot_commit

        os.makedirs(self.cfg.cache_dir, exist_ok=True)
        out_path = cache_path(self.cfg, f"kg_{self.cfg.dataset.lower()}.json")
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(kg, handle, ensure_ascii=False)
        return kg


def load_kg(path: str) -> dict:
    """Load a knowledge graph previously written by :meth:`KnowledgeGraphBuilder.build`."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
