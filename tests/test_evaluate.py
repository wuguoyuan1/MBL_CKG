"""Tests for evaluate.py — ground-truth resolution and ranking metrics (Task 8)."""

from evaluate import (
    top_k,
    average_precision,
    reciprocal_rank,
    evaluate,
    resolve_ground_truth,
)


def test_top_k():
    r = [9, 3, 7, 1]
    assert top_k(r, {3}, 1) == 0
    assert top_k(r, {3}, 2) == 1


def test_ap_and_rr():
    assert abs(average_precision([1, 2, 3, 4], {2, 4}) - ((1 / 2) + (2 / 4)) / 2) < 1e-9
    assert abs(reciprocal_rank([5, 6, 7], {7}) - 1 / 3) < 1e-9
    assert reciprocal_rank([1, 2], set()) == 0.0


def test_evaluate_aggregates():
    rankings = {"a": [1, 2, 3], "b": [9, 8, 7]}
    gt = {"a": {1}, "b": {7}}
    m = evaluate(rankings, gt)
    assert m["Top1"] == 0.5 and m["n"] == 2
    assert 0 <= m["MAP"] <= 1 and 0 <= m["MRR"] <= 1


# --- resolver tests: fake repo_manager with fixed added-lines + source ---

# Line numbers matter: m() covers [3,4] and n(String) covers [6,7]; line 9 is
# the class closing brace, outside every method.
_SRC = (
    "package p;\n"
    "public class C {\n"
    "    public void m() {\n"
    "        int x = 1;\n"
    "    }\n"
    "    public void n(String s) {\n"
    "        int y = 2;\n"
    "    }\n"
    "}\n"
)


class _FakeRepo:
    """Fake repo_manager: fixed added lines + fixed source for (commit, file).

    ``added`` maps ``(commit, file)`` to the new-file line numbers the commit
    added; ``sources`` maps ``(commit, file)`` to file content.  Missing keys
    behave like git failures (empty additions / no source).
    """

    def __init__(self, added=None, sources=None):
        self.added = added or {}
        self.sources = sources or {}
        self.file_calls = []

    def get_added_lines(self, dataset_name, commit, file_path):
        return list(self.added.get((commit, file_path), []))

    def get_file_at_commit(self, dataset_name, commit, file_path):
        self.file_calls.append((commit, file_path))
        return self.sources.get((commit, file_path))


def test_resolve_ground_truth_by_added_lines_signature_and_fallback():
    # m() covers [3,4] and n(String) covers [6,7]; line 9 is the class brace.
    # Added lines: 4 -> m() (signature hit), 6 -> n() (fallback hit), 9 -> none.
    repo = _FakeRepo(
        added={("abc123", "C.java"): [4, 6, 9]},
        sources={("abc123", "C.java"): _SRC},
    )
    # kg index maps the signature of m() and the fallback key for n().
    kg = {"method_index": {"public m()": 42, "C.java::n": 43}, "nodes": []}
    reports = [
        {"bug_id": "b1", "commit": "abc123", "result": "52:C.java"},
        # same (commit, file): added lines and parsed methods must be cached.
        {"bug_id": "b2", "commit": "abc123", "result": "129:C.java"},
    ]

    gt, stats = resolve_ground_truth(reports, repo, kg)

    assert gt == {"b1": {42, 43}, "b2": {42, 43}}
    assert stats["reports_with_gt"] == 2
    assert stats["unresolved"] == 0
    # cache: the file is fetched once across both reports.
    assert repo.file_calls == [("abc123", "C.java")]


def test_resolve_ground_truth_reports_no_change():
    repo = _FakeRepo()  # no added lines for anything
    reports = [{"bug_id": "b1", "commit": "abc123", "result": "1:C.java"}]
    gt, stats = resolve_ground_truth(reports, repo, {"method_index": {}, "nodes": []})
    assert gt == {"b1": set()}
    assert stats["no_change"] == 1 and stats["reports_with_gt"] == 0


def test_resolve_ground_truth_basename_fallback_for_moved_file():
    # The dataset path is stale (the file moved in the snapshot), so the exact
    # "<file>::<name>" key misses; the basename index must still resolve it.
    repo = _FakeRepo(
        added={("abc123", "old/dir/Moved.java"): [4]},
        sources={("abc123", "old/dir/Moved.java"): _SRC},
    )
    kg = {
        "method_index": {"public m()": 7},  # signature still matches
        "nodes": [
            {"id": 7, "type": "Method", "name": "p.C.m()", "file": "new/dir/Moved.java"},
            {"id": 8, "type": "Method", "name": "p.C.n(String)", "file": "new/dir/Moved.java"},
        ],
    }
    gt, stats = resolve_ground_truth(
        [{"bug_id": "b1", "commit": "abc123", "result": "1:old/dir/Moved.java"}], repo, kg
    )
    assert gt == {"b1": {7}}
    assert stats["reports_with_gt"] == 1

    # Same, with the signature absent too: the basename key must carry it.
    kg2 = {"method_index": {}, "nodes": kg["nodes"]}
    gt2, _ = resolve_ground_truth(
        [{"bug_id": "b1", "commit": "abc123", "result": "1:old/dir/Moved.java"}], repo, kg2
    )
    assert gt2 == {"b1": {7}}


class _BatchRepo(_FakeRepo):
    """Same fixtures, but only the batched entry points exist.

    Mirrors ``RepoManager``: resolution must prefer ``get_added_lines_batch`` /
    ``get_files_at_commit``, so the per-file methods raise if they are consulted.
    """

    def __init__(self, added=None, sources=None):
        super().__init__(added, sources)
        self.batch_added_calls = []
        self.batch_source_calls = []

    def get_added_lines_batch(self, dataset_name, commit, file_paths):
        self.batch_added_calls.append((commit, tuple(file_paths)))
        return {p: list(self.added.get((commit, p), [])) for p in file_paths}

    def get_files_at_commit(self, dataset_name, commit, file_paths):
        self.batch_source_calls.append((commit, tuple(file_paths)))
        return {p: self.sources.get((commit, p)) for p in file_paths}

    def get_added_lines(self, dataset_name, commit, file_path):
        raise AssertionError("per-file get_added_lines used despite a batch method")

    def get_file_at_commit(self, dataset_name, commit, file_path):
        raise AssertionError("per-file get_file_at_commit used despite a batch method")


def test_resolve_ground_truth_uses_batched_calls_once_per_report():
    """One ``git diff`` and one ``git cat-file`` per report, not per file.

    Regression guard for the Eclipse_Platform_UI pass, where per-file calls meant
    16 000 separate ``git`` processes against a blob-less partial clone.
    """
    repo = _BatchRepo(
        added={("abc123", "C.java"): [4, 6]},
        sources={("abc123", "C.java"): _SRC},
    )
    kg = {"method_index": {"public m()": 42, "C.java::n": 43}, "nodes": []}
    reports = [
        {"bug_id": "b1", "commit": "abc123", "result": "52:C.java"},
        {"bug_id": "b2", "commit": "abc123", "result": "129:C.java"},
    ]

    gt, stats = resolve_ground_truth(reports, repo, kg)

    assert gt == {"b1": {42, 43}, "b2": {42, 43}}
    assert stats["unresolved"] == 0
    # One batched call for the whole report, and the parse cache keeps the second
    # report from re-reading source it already has.
    assert repo.batch_added_calls == [
        ("abc123", ("C.java",)), ("abc123", ("C.java",)),
    ]
    assert repo.batch_source_calls == [("abc123", ("C.java",))]


def test_resolve_ground_truth_batched_matches_per_file_path():
    """Batched and per-file managers must produce identical ground truth."""
    added = {("abc123", "C.java"): [4, 6, 9]}
    sources = {("abc123", "C.java"): _SRC}
    kg = {"method_index": {"public m()": 42, "C.java::n": 43}, "nodes": []}
    reports = [{"bug_id": "b1", "commit": "abc123", "result": "52:C.java"}]

    gt_per, stats_per = resolve_ground_truth(reports, _FakeRepo(added, sources), kg)
    gt_batch, stats_batch = resolve_ground_truth(
        reports, _BatchRepo(added, sources), kg
    )

    assert gt_per == gt_batch == {"b1": {42, 43}}
    assert stats_per == stats_batch

