"""Regression tests for :mod:`repo_manager`.

Bug reproduced 2026-10-12: ``get_added_lines`` / ``get_file_at_commit`` shell out
with ``subprocess.run(..., text=True)``, which decodes child output with the
*locale* codec (cp936/GBK on this box) and **no error handler**.  A source file
that is not valid in that locale (Eclipse_Platform_UI has several -- bug 314937's
``SharedScrolledComposite.java`` carries a 0x96 byte) makes the reader thread
raise ``UnicodeDecodeError``; ``subprocess`` then leaves ``stdout`` as ``None``
and the caller dies with ``AttributeError: 'NoneType' object has no attribute
'splitlines'``, aborting ground-truth resolution for the whole dataset.
"""
import os
import subprocess

from repo_manager import RepoManager, _is_promisor


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True,
                   capture_output=True)


def _make_repo_with_non_utf8_change(root):
    """Create ``root/swt`` (the dir ``REPO_MAP`` maps SWT to) with one commit
    that adds a line containing byte 0x96, which the locale codec cannot decode."""
    repo = root / "swt"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")

    target = repo / "Foo.java"
    target.write_bytes(b"class Foo {\n}\n")
    _git(repo, "add", "Foo.java")
    _git(repo, "commit", "-q", "-m", "base")

    # 0x96 is a stray byte that is not a valid lead byte in GBK or UTF-8.
    target.write_bytes(b"class Foo {\n    // name \x96 here\n}\n")
    _git(repo, "add", "Foo.java")
    _git(repo, "commit", "-q", "-m", "fix")
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                         capture_output=True, text=True,
                         check=True).stdout.strip()
    return sha, "Foo.java"


def test_get_added_lines_survives_undecodable_source(tmp_path):
    sha, path = _make_repo_with_non_utf8_change(tmp_path)
    manager = RepoManager(str(tmp_path))
    # Before the fix this raised AttributeError: 'NoneType' ... no 'splitlines'.
    added = manager.get_added_lines("SWT", sha, path)
    assert added == [2]


def test_get_file_at_commit_survives_undecodable_source(tmp_path):
    sha, path = _make_repo_with_non_utf8_change(tmp_path)
    manager = RepoManager(str(tmp_path))
    source = manager.get_file_at_commit("SWT", sha, path)
    assert source is not None and "class Foo" in source


def test_get_added_lines_missing_file_returns_empty(tmp_path):
    sha, _ = _make_repo_with_non_utf8_change(tmp_path)
    manager = RepoManager(str(tmp_path))
    assert manager.get_added_lines("SWT", sha, "NoSuch.java") == []


def _make_repo_with_three_changed_files(root):
    """``root/swt`` with one commit that adds lines to three tracked files."""
    repo = root / "swt"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")

    for name in ("A.java", "B.java", "C.java"):
        (repo / name).write_text("class X {\n}\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")

    # A: 2 added lines at 2..3, B: untouched, C: blank + field added at 2..3.
    (repo / "A.java").write_text("class X {\n    int a;\n    int b;\n}\n")
    (repo / "C.java").write_text("class X {\n\n    int c;\n}\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "fix")
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                         capture_output=True, text=True,
                         check=True).stdout.strip()
    return sha


def test_get_added_lines_batch_matches_per_file_calls(tmp_path):
    sha = _make_repo_with_three_changed_files(tmp_path)
    manager = RepoManager(str(tmp_path))
    paths = ["A.java", "B.java", "C.java"]
    per_file = {p: manager.get_added_lines("SWT", sha, p) for p in paths}
    batched = manager.get_added_lines_batch("SWT", sha, paths)
    assert batched == per_file
    assert batched["A.java"] == [2, 3] and batched["B.java"] == []
    assert batched["C.java"] == [2, 3]


def test_get_added_lines_batch_survives_undecodable_source(tmp_path):
    """The batch shares ``_parse_added_lines`` but not the decode path, so it
    needs the same non-locale-safe source as the per-file regression test."""
    sha, path = _make_repo_with_non_utf8_change(tmp_path)
    manager = RepoManager(str(tmp_path))
    assert manager.get_added_lines_batch("SWT", sha, [path]) == {path: [2]}


def test_selective_git_diff_accepts_many_paths(tmp_path):
    """One ``git diff`` call can carry a whole report's file list.

    The point of the batch: 28 605 GUI report-file pairs used to mean 28 605
    separate ``git`` processes on a blob-less partial clone, each lazily fetching
    from the remote.  This pins the multi-path invocation the batch relies on.
    """
    sha = _make_repo_with_three_changed_files(tmp_path)
    repo = tmp_path / "swt"
    result = subprocess.run(
        ["git", "-C", str(repo), "diff", "-U0", f"{sha}^", sha,
         "--", "A.java", "B.java", "C.java"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert "+++ b/A.java" in result.stdout
    assert "+++ b/C.java" in result.stdout


def _make_origin(root):
    """A local origin repository with one commit.

    Returns ``(url, commit, relative_path)`` where *url* is a ``file://`` URL --
    a plain path would make ``git clone`` take its ``--local`` shortcut, which is
    fine here (nothing needs a filter) but the URL form keeps the test honest
    about going through the transport.
    """
    origin = root / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    _git(origin, "config", "user.email", "t@example.com")
    _git(origin, "config", "user.name", "t")
    (origin / "Foo.java").write_text("class Foo {\n}\n")
    _git(origin, "add", "Foo.java")
    _git(origin, "commit", "-q", "-m", "base")
    sha = subprocess.run(["git", "-C", str(origin), "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=True).stdout.strip()
    return "file://" + str(origin).replace("\\", "/"), sha, "Foo.java"


def _as_partial(root, url):
    """A directory that looks like a partial clone of *url*.

    The filter state is what the code under test keys on, so it is written
    directly rather than produced by ``git clone --filter``: a local origin
    cannot serve a filter (git warns "filtering not recognized by server,
    ignoring"), and ``--filter-to`` cannot write a filtered pack on this
    platform.  ``remote.origin.promisor=true`` is exactly what a real partial
    clone records, which is what ``_is_promisor`` reads.
    """
    repo = root / "swt"          # REPO_MAP maps SWT here
    _git(root.parent, "init", "-q", "--bare", "-b", "main", str(repo))
    _git(repo, "config", "remote.origin.url", url)
    _git(repo, "config", "remote.origin.promisor", "true")
    _git(repo, "config", "remote.origin.partialclonefilter", "blob:none")
    return repo


def test_is_promisor_reads_the_clone_config(tmp_path):
    url, _, _ = _make_origin(tmp_path)
    repo = _as_partial(tmp_path, url)
    assert _is_promisor(str(repo)) is True
    _git(repo, "config", "--unset-all", "remote.origin.promisor")
    assert _is_promisor(str(repo)) is False
    assert _is_promisor(str(tmp_path / "does-not-exist")) is False


def test_ensure_complete_replaces_a_partial_clone_with_a_full_one(tmp_path, monkeypatch):
    """The prefetch: a partial clone must become a complete one.

    Regression guard for the Eclipse_Platform_UI ground-truth pass, where every
    per-file read was a remote round-trip (~3.9 s/file measured) and the pass
    projected to ~3.8 h.
    """
    url, commit, path = _make_origin(tmp_path)
    repo = _as_partial(tmp_path, url)
    manager = RepoManager(str(tmp_path))
    monkeypatch.setitem(RepoManager.REPO_MAP, "SWT", {"url": url, "dir": "swt"})

    manager.ensure_complete("SWT")

    # The replacement is a full clone: promisor marking gone, and it actually
    # serves the file's content.
    assert _is_promisor(str(repo)) is False
    assert manager.get_file_at_commit("SWT", commit, path) == "class Foo {\n}\n"
    # No staging directory left behind.
    assert not (tmp_path / "swt.complete").exists()

    # Idempotent: a complete repo is left alone (nothing to clone over).
    manager.ensure_complete("SWT")
    assert _is_promisor(str(repo)) is False


def test_ensure_complete_keeps_the_old_repo_when_the_clone_fails(tmp_path, monkeypatch):
    """A failed clone must leave the existing repository usable.

    The new clone is staged and swapped in only on success, so a network failure
    (or a bad URL) cannot destroy the repo that was working before.
    """
    url, _, _ = _make_origin(tmp_path)
    repo = _as_partial(tmp_path, url)
    marker = repo / "keep-me"
    marker.write_text("still here")
    manager = RepoManager(str(tmp_path))
    monkeypatch.setitem(RepoManager.REPO_MAP, "SWT",
                        {"url": "file:///nonexistent/nope.git", "dir": "swt"})

    try:
        manager.ensure_complete("SWT")
    except RuntimeError:
        pass
    else:  # pragma: no cover - the call must raise
        raise AssertionError("ensure_complete should have propagated the failure")

    assert marker.exists(), "the original repo must survive a failed clone"
    assert _is_promisor(str(repo)) is True
    assert not (tmp_path / "swt.complete").exists()
