"""Ground-truth resolution and method-level ranking metrics for MBL_CKG (Task 8).

Two responsibilities:

1. :func:`resolve_ground_truth` — turn each bug report's dataset ``result`` column
   (``<number>:<repo_relative_path>``) into the set of *method node ids* in the
   snapshot knowledge graph that the fix touched.

   The ``<number>`` is **not** a line number in any revision — an investigation
   (``.superpowers/sdd/2026-10-11-mbl-ckg/result-field-investigation.md``) showed
   it is a monotone ordinal.  The real fix locations are the added (``+``) lines
   of the report's own fix commit (the ``commit`` field IS the fix commit), so the
   ground truth is derived from ``git diff``: each added new-file line is mapped
   to its containing method, and that method is resolved to a node id by
   **signature** first (robust to line drift between the bug commit and the graph
   snapshot), then ``"<file>::<name>"``, then a ``(basename, name)`` index that
   survives files moved or renamed in the repo's history.  Anything still
   unresolved is *counted*, never raised.  Added lines and parsed methods are
   cached per ``(commit, file)``.

2. The ranking metrics from the paper's formulas 2/4/5 — :func:`top_k`,
   :func:`average_precision`, :func:`reciprocal_rank` and the aggregating
   :func:`evaluate`.
"""

from __future__ import annotations

from java_parse import parse_methods


# --------------------------------------------------------------------------- #
# Ground-truth resolution
# --------------------------------------------------------------------------- #

DEFAULT_DATASET = "AspectJ"


def _result_paths(result: str):
    """Yield the file paths from a dataset ``result`` cell.

    Each non-empty line is ``<number>:<repo_relative_path>``.  The leading number
    is **not** a line number in any revision (see
    ``.superpowers/sdd/.../result-field-investigation.md``): it is a monotone
    ordinal, discarded here.  The paths themselves are exactly the files the fix
    commit modified and are kept.
    """
    for line in (result or "").split("\n"):
        line = line.strip()
        if not line or ":" not in line:
            continue
        file_path = line.split(":", 1)[1].strip()
        if file_path:
            yield file_path


def _report_files(report):
    """Candidate files for a report: the ``result`` paths, else ``files``."""
    paths = [p for p in _result_paths(report.get("result", ""))]
    if paths:
        return paths
    files = report.get("files", "")
    if isinstance(files, str):
        return [f.strip() for f in files.split("\n") if f.strip()]
    return [f for f in (files or []) if f]


def _containing_method(methods, line):
    """Return the most specific method covering ``line``, else ``None``.

    ``methods`` is the output of :func:`java_parse.parse_methods`, where a method
    covers ``[start_line, end_line]`` and ``end_line`` is the last positioned line
    inside it (a change exactly on the closing brace may fall outside — accepted).
    When methods nest, the innermost (largest ``start_line``) wins.
    """
    best = None
    for m in methods:
        start, end = m["start_line"], m["end_line"]
        if start <= line <= end:
            if best is None or start > best["start_line"]:
                best = m
    return best


def _basename_index(kg):
    """Map ``(basename(file), method_name) -> method node id`` from the graph.

    Rebuilt cheaply per call (36k methods) and used as the last-ditch match when
    a file was moved/renamed between the bug commit and the snapshot, so the
    dataset's relative path no longer matches the node's ``file``.
    """
    index: dict[tuple[str, str], int] = {}
    for node in (kg or {}).get("nodes", ()):
        if node.get("type") != "Method":
            continue
        file_path = node.get("file")
        name = node.get("name")
        if not file_path or not name:
            continue
        # Node names are ``package.Class.method(params)``; strip to the bare name
        # (cut the parameter list first so dots inside it cannot confuse us).
        simple = str(name).split("(", 1)[0].rsplit(".", 1)[-1]
        key = (file_path.replace("\\", "/").rsplit("/", 1)[-1], simple)
        index.setdefault(key, node["id"])
    return index


def _resolve_method_node(file_path, method, method_index, basename_index):
    """Resolve a parsed method dict to a node id, or ``None``.

    Chain: exact signature -> ``"<file>::<name>"`` -> ``(basename, name)``.
    """
    node_id = method_index.get(method["signature"])
    if node_id is not None:
        return node_id, "signature"

    node_id = method_index.get(f"{file_path}::{method['name']}")
    if node_id is not None:
        return node_id, "fallback"

    basename = file_path.replace("\\", "/").rsplit("/", 1)[-1]
    node_id = basename_index.get((basename, method["name"]))
    if node_id is not None:
        return node_id, "basename"

    return None, None


def resolve_ground_truth(reports, repo_manager, kg):
    """Resolve every report's fix location(s) to method node ids.

    The dataset's ``result`` number is ignored (it is an ordinal, not a line).
    The real fix locations are the added (``+``) lines of the report's own fix
    commit: for each modified file we ask
    ``repo_manager.get_added_lines_batch(dataset, commit, files)`` for the whole
    file list at once, read every file *at that commit* in one
    ``repo_manager.get_files_at_commit(dataset, commit, files)`` call, and map
    every added line to its containing method.  Each method is resolved to a node
    id through :func:`_resolve_method_node`.

    Parameters
    ----------
    reports:
        Iterable of dicts with ``bug_id``, ``commit``, ``result`` (and optionally
        ``files`` as a fallback file list, and ``dataset`` to override
        :data:`DEFAULT_DATASET`).
    repo_manager:
        Object exposing ``get_added_lines_batch(dataset_name, commit, file_paths)``
        and ``get_files_at_commit(dataset_name, commit, file_paths)``, each with
        its per-file counterpart (``get_added_lines`` / ``get_file_at_commit``) as
        the fallback when a stand-in manager lacks the batched form.
    kg:
        Knowledge-graph dict; ``kg["method_index"]`` maps method signatures and
        ``"<file>::<name>"`` keys to node ids, and ``kg["nodes"]`` backs the
        basename index.

    Returns
    -------
    (ground_truth, stats):
        ``ground_truth`` is ``{bug_id: {method_node_id, ...}}`` and ``stats`` is
        ``{"reports", "reports_with_gt", "pairs", "no_change", "unresolved"}``.
        Nothing raises: every failure is a counter.
    """
    method_index = kg.get("method_index", {}) if kg else {}
    basename_index = _basename_index(kg)

    # (commit, file) -> added lines, and -> parsed methods (None if unparsable).
    added_cache: dict[tuple[str, str], list] = {}
    parse_cache: dict[tuple[str, str], list | None] = {}

    def batch_call(name):
        """The batched repo-manager entry point *name*, or ``None``.

        The ``getattr`` keeps a plain stand-in repo manager (tests) working: when
        the batched entry point is missing the caller falls back to the per-file
        method.
        """
        return getattr(repo_manager, name, None)

    def prepare(commit, file_paths, dataset):
        """Fill ``added_cache`` for *file_paths* with one batched ``git diff``."""
        if not commit:
            return
        fn = batch_call("get_added_lines_batch")
        if fn is None:
            for path in file_paths:
                added_cache[(commit, path)] = repo_manager.get_added_lines(
                    dataset, commit, path
                )
            return
        for path, lines in fn(dataset, commit, file_paths).items():
            added_cache[(commit, path)] = lines

    def prepare_sources(commit, file_paths, dataset):
        """Fill ``parse_cache`` for *file_paths* with one ``git cat-file`` call.

        Only files with added lines are read: nothing is parsed for a file whose
        diff is empty (no parent, doc-only), which matches what the per-file path
        did and keeps both the fetch list and ``parse_cache`` down to the files
        that can actually yield a fix location.
        """
        if not commit:
            return
        pending = [
            p for p in file_paths
            if added_cache.get((commit, p)) and (commit, p) not in parse_cache
        ]
        if not pending:
            return
        fn = batch_call("get_files_at_commit")
        if fn is None:
            for path in pending:
                src = repo_manager.get_file_at_commit(dataset, commit, path)
                parse_cache[(commit, path)] = (
                    None if src is None else parse_methods(src, path)
                )
            return
        for path, src in fn(dataset, commit, pending).items():
            parse_cache[(commit, path)] = (
                None if src is None else parse_methods(src, path)
            )

    ground_truth: dict[str, set[int]] = {}
    stats = {
        "reports": 0,
        "reports_with_gt": 0,
        "pairs": 0,
        "no_change": 0,
        "unresolved": 0,
    }

    for report in reports:
        stats["reports"] += 1
        bug_id = report.get("bug_id")
        commit = report.get("commit")
        dataset = report.get("dataset") or DEFAULT_DATASET
        files = list(_report_files(report))
        resolved: set[int] = set()
        prepare(commit, files, dataset)
        prepare_sources(commit, files, dataset)

        for file_path in files:
            stats["pairs"] += 1
            if not commit:
                stats["no_change"] += 1
                continue

            lines = added_cache.get((commit, file_path), [])
            if not lines:
                # No parent / no diff / doc-only file: nothing to locate here.
                stats["no_change"] += 1
                continue

            methods = parse_cache.get((commit, file_path))
            if not methods:
                stats["unresolved"] += 1
                continue

            seen_signatures = set()
            for line in lines:
                method = _containing_method(methods, line)
                if method is None:
                    continue
                if method["signature"] in seen_signatures:
                    continue
                seen_signatures.add(method["signature"])
                node_id, _how = _resolve_method_node(
                    file_path, method, method_index, basename_index
                )
                if node_id is None:
                    stats["unresolved"] += 1
                else:
                    resolved.add(node_id)

        if resolved:
            stats["reports_with_gt"] += 1
        ground_truth[bug_id] = resolved

    return ground_truth, stats


# --------------------------------------------------------------------------- #
# Ranking metrics (paper formulas 2/4/5)
# --------------------------------------------------------------------------- #

def top_k(ranking, relevant, k: int) -> int:
    """1 if any of the first ``k`` ranked ids is relevant, else 0."""
    if k <= 0 or not relevant:
        return 0
    return 1 if any(item in relevant for item in ranking[:k]) else 0


def average_precision(ranking, relevant) -> float:
    """Average precision of ``ranking`` against ``relevant``.

    Mean, over the relevant items found, of (their index among the relevant hits
    seen so far) divided by (their 1-based rank position in the ranking).
    ``0.0`` when there are no relevant items.
    """
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, item in enumerate(ranking, start=1):
        if item in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def reciprocal_rank(ranking, relevant) -> float:
    """``1/rank`` of the first relevant item, or ``0.0`` if none is ranked."""
    for rank, item in enumerate(ranking, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def evaluate(rankings, ground_truth) -> dict:
    """Average Top-1/5/10, MAP and MRR over reports with non-empty ground truth.

    ``rankings`` maps ``bug_id -> [method_node_id, ...]`` (descending score) and
    ``ground_truth`` maps ``bug_id -> {method_node_id}``.  Reports whose ground
    truth is empty are skipped (they cannot be ranked and are not scored); a
    report with a non-empty ground truth but no ranking entry counts as a total
    miss.  ``n`` is the number of evaluated (non-skipped) reports.
    """
    n = 0
    top1 = top5 = top10 = 0.0
    ap_sum = rr_sum = 0.0

    for bug_id, relevant in ground_truth.items():
        if not relevant:
            continue
        ranking = rankings.get(bug_id, ())
        n += 1
        top1 += top_k(ranking, relevant, 1)
        top5 += top_k(ranking, relevant, 5)
        top10 += top_k(ranking, relevant, 10)
        ap_sum += average_precision(ranking, relevant)
        rr_sum += reciprocal_rank(ranking, relevant)

    if n == 0:
        return {"Top1": 0.0, "Top5": 0.0, "Top10": 0.0, "MAP": 0.0, "MRR": 0.0, "n": 0}

    return {
        "Top1": top1 / n,
        "Top5": top5 / n,
        "Top10": top10 / n,
        "MAP": ap_sum / n,
        "MRR": rr_sum / n,
        "n": n,
    }
