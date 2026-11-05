import locale
import os
import shutil
import subprocess
import time

#: Codec ``subprocess`` uses for ``text=True`` when no encoding is given, so
#: paths here decode identically to the single-file ``git show`` they replace.
_TEXT_CODEC = locale.getpreferredencoding(False)


def _git_run(cmd, text=True, input=None, env=None):
    """Run *cmd*, never raising on undecodable child output.

    Source files in these repositories are not all valid in the locale codec
    (cp936/GBK on Windows); ``subprocess``'s default decoder has no error handler,
    so a single such file leaves ``stdout`` as ``None`` and blows up the caller
    (see ``tests/test_repo_manager.py``).  ``errors="replace"`` keeps the read
    total while tolerating undecodable bytes, so a stray byte degrades to a
    replacement character instead of aborting the whole dataset.

    ``input`` feeds a stream on stdin; with ``text=False`` it is encoded first, so
    callers can hand over paths as text and still talk to a binary protocol like
    ``git cat-file --batch``.  ``env`` overrides the child environment.
    """
    if input is not None and not text and isinstance(input, str):
        input = input.encode(_TEXT_CODEC, errors="replace")
    return subprocess.run(
        cmd,
        capture_output=True,
        text=text,
        errors="replace" if text else None,
        input=input,
        env=env,
    )


#: Paths per ``git diff`` call in :meth:`RepoManager.get_added_lines_batch`.
#: Bounded so the argument list stays well under the Windows ~32k command-line
#: limit (the longest paths here are ~130 characters).
_DIFF_CHUNK = 200

#: Objects per chunk in :meth:`RepoManager.get_files_at_commit`.  ``cat-file
#: --batch`` streams, so this only bounds how much is parsed at once; it is not
#: a command-line limit (the paths travel on stdin, one per line).
_CAT_BATCH_CHUNK = 2000

#: Clone attempts for :meth:`RepoManager.ensure_complete`.  A 190 MB transfer
#: over a real link does hit ``early EOF`` / ``unexpected disconnect``, and those
#: are transient.
_CLONE_ATTEMPTS = 3


def _is_git_repo(repo_path: str) -> bool:
    """True when *repo_path* already holds a clone (bare or with a work tree)."""
    return (os.path.exists(os.path.join(repo_path, "HEAD"))
            or os.path.exists(os.path.join(repo_path, ".git")))


def _rmtree(path: str) -> None:
    """Remove *path* if present, reporting a failure instead of hiding it.

    Deliberately not ``shutil.rmtree(..., ignore_errors=True)``: on Windows an
    open handle anywhere inside the tree (a concurrent ``git`` process, a shell
    sitting in the directory) makes the removal fail *part-way*, and swallowing
    that leaves a half-deleted repository that no later step can repair.  A swap
    that would silently truncate the repo is worth an exception.
    """
    if os.path.exists(path):
        shutil.rmtree(path)


def _is_promisor(repo_path: str) -> bool:
    """True when *repo_path* is a partial clone that fetches objects on demand.

    Blob-less partial clones (``--filter=blob:none``) resolve a missing blob by
    reaching out to the remote from *inside the read*: a plain ``git diff`` or
    ``cat-file`` for one file becomes a network round-trip.  Reading such a repo
    file by file is what made a ground-truth pass take hours, so
    :meth:`RepoManager.ensure_complete` replaces it with a full clone beforehand.

    Handles a bare clone, where the config sits at the repository root rather than
    under ``.git``.
    """
    if not _is_git_repo(repo_path):
        return False
    result = _git_run([
        "git", "-C", repo_path, "config", "--get", "remote.origin.promisor"
    ])
    return result.returncode == 0 and result.stdout.strip().lower() == "true"


def _parse_cat_batch(payload: bytes, names):
    """Split ``git cat-file --batch`` output into ``{name: source or None}``.

    The protocol is a stream of records: ``<resolved-sha> blob <size>\\n``
    followed by exactly *size* bytes of content and a newline, or
    ``<request-text> missing\\n`` when the object does not exist.  Because the
    header carries the *resolved* sha rather than the text asked for, the
    request list is walked in parallel; ``names`` keeps that order and maps each
    record back to the path that produced it.  Content is decoded with the same
    locale codec :func:`_git_run` uses for ``text=True``, so a caller cannot tell
    this apart from the per-file path.
    """
    out: dict[str, str | None] = {}
    pos = 0
    for name in names:
        if pos >= len(payload):
            out[name] = None
            continue
        end = payload.find(b"\n", pos)
        if end < 0:
            out[name] = None
            continue
        header = payload[pos:end].decode(_TEXT_CODEC, errors="replace")
        pos = end + 1
        parts = header.rsplit(" ", 2)
        if len(parts) == 2 and parts[1] == "missing":
            out[name] = None
            continue
        if len(parts) != 3 or parts[1] != "blob":
            # A tag/commit that is not a blob, or a header we do not recognise:
            # the caller wanted source text, so treat it as absent.
            out[name] = None
            continue
        size = int(parts[2])
        out[name] = payload[pos:pos + size].decode(_TEXT_CODEC, errors="replace")
        pos += size + 1                      # content, then its trailing newline
    return out


def _parse_added_lines(diff_text: str) -> dict[str, list[int]]:
    """Split a ``git diff -U0`` into ``{new_path: [added line numbers]}``.

    The new path comes from each section's ``+++`` line (so a rename is credited
    to its new name, and ``+++ /dev/null`` -- a deletion -- is skipped).  Each
    hunk header ``@@ -a,b +c,d @@`` contributes ``c .. c+d-1``; a ``d`` of 0 (a
    pure deletion) contributes nothing.
    """
    added: dict[str, list[int]] = {}
    path: str | None = None
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                path = None
            else:
                # ``b/<path>``; strip the prefix only, a path may contain spaces.
                path = target[2:] if target.startswith("b/") else target
                added.setdefault(path, [])
            continue
        if line.startswith("--- ") or not line.startswith("@@"):
            continue
        if path is None:
            continue
        try:
            new_part = line.split("+", 1)[1].split("@@", 1)[0].strip()  # "+c,d"
            if "," in new_part:
                start_text, count_text = new_part.split(",", 1)
            else:
                start_text, count_text = new_part, "1"
            start, count = int(start_text), int(count_text)
        except (IndexError, ValueError):
            continue
        added[path].extend(range(start, start + count))
    return added


class RepoManager:
    """Manage Git partial clones and on-demand file extraction."""

    REPO_MAP = {
        "AspectJ": {
            "url": "https://github.com/eclipse/org.aspectj.git",
            "dir": "aspectj"
        },
        "SWT": {
            "url": "https://github.com/eclipse-platform/eclipse.platform.swt.git",
            "dir": "swt"
        },
        "Eclipse_Platform_UI": {
            "url": "https://github.com/eclipse-platform/eclipse.platform.ui.git",
            "dir": "eclipse_platform_ui"
        }
    }

    def __init__(self, repos_dir):
        self.repos_dir = repos_dir

    def repo_path(self, dataset_name):
        """Filesystem path of *dataset*'s clone, or ``None`` if unknown."""
        info = self.REPO_MAP.get(dataset_name)
        if info is None:
            return None
        return os.path.join(self.repos_dir, info["dir"])

    def ensure_complete(self, dataset_name):
        """Replace a partial clone with a full one, so reads stay local.

        A blob-less partial clone resolves every missing blob with a remote
        round-trip *from inside the read*: a ``git diff`` or ``show`` for one file
        became ~3.9 s of network on Eclipse_Platform_UI, which is what turned a
        ground-truth pass into hours (measured ~0.26 reports/s, ~3.8 h projected).

        The fix is a **full clone**.  Filtering the fetch down to the objects we
        already know we need is not available: git cannot enumerate the blobs a
        rev walk will touch before walking it, and it will not build a pack from
        individually named oids -- ``fetch <oid>`` rejects them (``invalid
        refspec``), the promisor path only runs through ``fetch``'s negotiation
        (which ignores explicitly requested objects), and ``--refetch`` re-applies
        the stored filter, so it re-downloads only what is already there.  All
        three were tried against the real repo; none reduced the missing-object
        count.  An unfiltered clone does, and it is cheap: 190 MB in 30 s for
        Eclipse_Platform_UI, against hours of per-file lazy fetches.

        Clones bare (the pipeline only ever reads through git, never a work tree).
        Written to a sibling path and swapped in, so a failure mid-clone leaves the
        existing repository untouched.  Idempotent: a complete repo is a no-op.
        Returns the repo path, or ``None`` for an unknown dataset.
        """
        repo_path = self.repo_path(dataset_name)
        if repo_path is None:
            return None
        if not _is_git_repo(repo_path):
            self.ensure_cloned(dataset_name)
            repo_path = self.repo_path(dataset_name)
        if not _is_promisor(repo_path):
            return repo_path

        url = self.REPO_MAP[dataset_name]["url"]
        staging = repo_path + ".complete"
        retired = repo_path + ".old"
        print(f"[repo] {dataset_name}: partial clone; fetching a full clone "
              f"(one transfer, replaces per-file lazy fetches) ...")
        started = time.time()
        _rmtree(staging)
        try:
            for attempt in range(1, _CLONE_ATTEMPTS + 1):
                result = _git_run(["git", "clone", "--bare", "--quiet", url, staging])
                if result.returncode == 0:
                    break
                last = (result.stderr or "").strip()
                if attempt < _CLONE_ATTEMPTS:
                    print(f"[repo] clone attempt {attempt} failed "
                          f"({last.splitlines()[-1] if last else 'unknown'}); retrying")
                    time.sleep(2 * attempt)
                    _rmtree(staging)
            else:
                raise RuntimeError(
                    f"full clone failed after {_CLONE_ATTEMPTS} attempts: {last}"
                )
            # Retire the old repo by rename, never by delete: a rename is atomic
            # and fails loudly if anything still holds the directory, whereas an
            # rmtree that fails part-way leaves a half-deleted repository behind.
            _rmtree(retired)
            os.replace(repo_path, retired)
            try:
                os.replace(staging, repo_path)
            except OSError:
                # Put the working repo back before surfacing the failure.
                os.replace(retired, repo_path)
                raise
            _rmtree(retired)
        finally:
            _rmtree(staging)
        print(f"[repo] {dataset_name}: complete in {time.time() - started:.1f}s")
        return repo_path

    def ensure_cloned(self, dataset_name):
        """Clone the repo (bare, unfiltered) if there is nothing there yet.

        Unfiltered rather than ``--filter=blob:none``: a partial clone makes every
        later per-file read a network round-trip (see :meth:`ensure_complete`), and
        the full clone costs a single 190 MB / 30 s transfer.
        """
        if dataset_name not in self.REPO_MAP:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        info = self.REPO_MAP[dataset_name]
        target = os.path.join(self.repos_dir, info["dir"])

        if _is_git_repo(target):
            return target

        print(f"Cloning {dataset_name} from {info['url']} ...")
        cmd = ["git", "clone", "--bare", "--quiet", info["url"], target]
        result = _git_run(cmd)
        if result.returncode != 0:
            raise RuntimeError(f"Clone failed: {result.stderr}")
        print(f"Clone complete: {target}")
        return target

    def get_file_at_commit(self, dataset_name, commit, file_path):
        """Get file content at a specific commit via git show."""
        if dataset_name not in self.REPO_MAP:
            return None

        info = self.REPO_MAP[dataset_name]
        repo_path = os.path.join(self.repos_dir, info["dir"])

        cmd = [
            "git", "-C", repo_path,
            "show", f"{commit}:{file_path}"
        ]
        result = _git_run(cmd)
        if result.returncode != 0:
            return None  # File doesn't exist at this commit
        return result.stdout

    def get_files_at_commit(self, dataset_name, commit, file_paths):
        """``{file_path: source or None}`` for many files of one commit.

        Same result as calling :meth:`get_file_at_commit` per file, but the whole
        list travels on one ``git cat-file --batch`` process.  Ground-truth
        resolution reads every changed file of every report -- 16 000 separate
        ``git show`` calls for Eclipse_Platform_UI alone -- and on a blob-less
        partial clone each of those is a fresh process plus a lazy fetch from the
        remote, which dominated the pass.  ``cat-file --batch`` needs no working
        tree, tolerates paths containing spaces (it takes ``<rev>:<path>``
        verbatim, no shell involved), and streams the contents back.

        ``git cat-file --batch`` answers ``<object> missing`` for a path that does
        not exist at *commit* or is ambiguous (e.g. a path that is also a ref
        name), which is exactly the ``None`` :meth:`get_file_at_commit` returns.
        """
        out: dict[str, str | None] = {}
        if dataset_name not in self.REPO_MAP:
            return out

        info = self.REPO_MAP[dataset_name]
        repo_path = os.path.join(self.repos_dir, info["dir"])
        targets = list(dict.fromkeys(p for p in file_paths if p))

        for start in range(0, len(targets), _CAT_BATCH_CHUNK):
            chunk = targets[start:start + _CAT_BATCH_CHUNK]
            request = "".join(f"{commit}:{path}\n" for path in chunk)
            result = _git_run(
                ["git", "-C", repo_path, "cat-file", "--batch"],
                text=False,
                input=request,
            )
            if result.returncode != 0:
                # Nothing came back parseable; fall back per file so one odd
                # request cannot lose the whole chunk.
                for path in chunk:
                    out[path] = self.get_file_at_commit(dataset_name, commit, path)
                continue
            parsed = _parse_cat_batch(result.stdout, chunk)
            for path in chunk:
                out[path] = parsed.get(path)
        return out

    def get_added_lines(self, dataset_name, commit, file_path):
        """New-file line numbers added by ``commit`` in ``file_path``.

        Runs ``git diff -U0 <commit>^ <commit> -- <file_path>`` and expands each
        hunk's ``@@ -a,b +c,d @@`` header into its added range ``c..c+d-1``
        (a ``d`` of 0, i.e. pure deletion, contributes nothing).  Returns ``[]``
        for an unknown dataset, a missing parent, a non-diff-ed file, or any git
        failure — callers treat the empty list as "no change here".
        """
        if dataset_name not in self.REPO_MAP:
            return []

        info = self.REPO_MAP[dataset_name]
        repo_path = os.path.join(self.repos_dir, info["dir"])

        cmd = [
            "git", "-C", repo_path,
            "diff", "-U0", f"{commit}^", commit, "--", file_path
        ]
        result = _git_run(cmd)
        if result.returncode != 0:
            return []

        added = []
        for line in result.stdout.splitlines():
            if not line.startswith("@@"):
                continue
            try:
                new_part = line.split("+", 1)[1]  # "+c,d @@ ..."
                new_part = new_part.split("@@", 1)[0].strip()
                if "," in new_part:
                    start_text, count_text = new_part.split(",", 1)
                else:
                    start_text, count_text = new_part, "1"
                start = int(start_text)
                count = int(count_text)
            except (IndexError, ValueError):
                continue
            added.extend(range(start, start + count))
        return added

    def get_added_lines_batch(self, dataset_name, commit, file_paths):
        """``{file_path: [added line numbers]}`` for many files of one commit.

        Same result as calling :meth:`get_added_lines` per file, but one ``git``
        process per ``_DIFF_CHUNK`` paths instead of one per file.  That matters
        on the blob-less partial clones used here: every ``git diff`` lazily
        fetches the blobs it needs from the remote, and the per-file calls spent
        almost all their wall-clock in hundreds of separate process setups and
        round-trips (a full SWT/UI ground-truth pass was measurable in hours).
        A path absent from the returned mapping added nothing.
        """
        out: dict[str, list[int]] = {}
        if dataset_name not in self.REPO_MAP:
            return out

        info = self.REPO_MAP[dataset_name]
        repo_path = os.path.join(self.repos_dir, info["dir"])
        targets = [p for p in file_paths if p]

        for start in range(0, len(targets), _DIFF_CHUNK):
            chunk = targets[start:start + _DIFF_CHUNK]
            cmd = [
                "git", "-C", repo_path,
                "diff", "-U0", f"{commit}^", commit, "--", *chunk,
            ]
            result = _git_run(cmd)
            if result.returncode != 0:
                # One bad path (or a missing parent commit) must not lose the
                # rest of the chunk: retry the paths one at a time.
                for path in chunk:
                    out[path] = self.get_added_lines(dataset_name, commit, path)
                continue
            parsed = _parse_added_lines(result.stdout)
            for path in chunk:
                out[path] = parsed.get(path, [])
        return out

