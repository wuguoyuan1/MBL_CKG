# tests/test_ablation_heldout.py
"""Axis G: the time-based held-out protocol for the projection ``W``.

Everything here is unit-level: synthetic reports, ``tmp_path`` cache dirs, a
monkeypatched eval environment.  No real dataset, no network, no CodeBERT.
"""
import json
import os

import numpy as np
import pytest

from config import ALL_TAGS, AXES, Config, TAGS, artifact_path, variant_config


# --------------------------------------------------------------------------- #
# config surface
# --------------------------------------------------------------------------- #

def test_g_heldout_sets_only_the_train_fraction():
    c = variant_config("g_heldout", Config())
    assert c.w_train_frac == 0.7
    assert (c.ablate_query, c.qvec, c.rel_info, c.projection, c.aggregation) == (
        "full", "w2v", "on", "learned", "mean")


def test_axis_tables_stay_consistent_with_g():
    # The invariant the existing test pins still holds once G is added.
    assert AXES["G"] == ("full", "g_heldout")
    assert TAGS["g_heldout"] == "G"
    assert set(TAGS.values()) == set(AXES)
    for tag, axis in TAGS.items():
        assert tag in AXES[axis]
    assert ALL_TAGS == [t for a in sorted(AXES) for t in AXES[a] if t != "full"]
    assert "g_heldout" in ALL_TAGS


def test_axis_g_runs_align_and_eval():
    from run import axis_stages, axis_tags
    assert axis_stages("G") == ("align", "eval")
    assert axis_tags(Config(), "G") == ["g_heldout"]


def test_axis_g_owns_alignment_but_not_queries(tmp_path):
    from run import _align_path, _query_path
    base = Config(); base.cache_dir = str(tmp_path)
    g = variant_config("g_heldout", base)
    assert _align_path(g) == str(tmp_path / "h0.7" / "alignment_aspectj.g_heldout.npz")
    # queries are protocol-independent and shared by every tag
    assert _query_path(g) == str(tmp_path / "queries_aspectj.json")


# --------------------------------------------------------------------------- #
# path routing: default protocol untouched, held-out namespaced
# --------------------------------------------------------------------------- #

def test_default_protocol_paths_are_unchanged(tmp_path):
    from run import _align_path, _query_path
    base = Config(); base.cache_dir = str(tmp_path)
    assert artifact_path(base, "metrics_aspectj.json") == \
        str(tmp_path / "metrics_aspectj.json")
    assert artifact_path(base, "ablation_aspectj.json") == \
        str(tmp_path / "ablation_aspectj.json")
    assert _query_path(base) == str(tmp_path / "queries_aspectj.json")
    assert _align_path(base) == str(tmp_path / "alignment_aspectj.npz")
    # existing tag suffixes still go before the extension
    d = variant_config("d_max", base)
    assert artifact_path(d, "metrics_aspectj.json") == \
        str(tmp_path / "metrics_aspectj.d_max.json")
    a = variant_config("a_cb_only", base)
    assert _query_path(a) == str(tmp_path / "queries_aspectj.a_cb_only.json")
    assert _align_path(a) == str(tmp_path / "alignment_aspectj.a_cb_only.npz")


def test_heldout_protocol_is_namespaced_but_queries_are_not(tmp_path):
    from run import _align_path, _query_path
    base = Config(); base.cache_dir = str(tmp_path); base.w_train_frac = 0.7
    assert artifact_path(base, "metrics_aspectj.json") == \
        str(tmp_path / "h0.7" / "metrics_aspectj.json")
    assert artifact_path(base, "ablation_aspectj.json") == \
        str(tmp_path / "h0.7" / "ablation_aspectj.json")
    assert _align_path(base) == str(tmp_path / "h0.7" / "alignment_aspectj.npz")
    # queries never move: the protocol switch cannot touch them
    assert _query_path(base) == str(tmp_path / "queries_aspectj.json")
    # tag suffix + namespace compose in that order
    d = variant_config("d_max", base)
    assert artifact_path(d, "metrics_aspectj.json") == \
        str(tmp_path / "h0.7" / "metrics_aspectj.d_max.json")
    a = variant_config("a_cb_only", base)
    assert _query_path(a) == str(tmp_path / "queries_aspectj.a_cb_only.json")
    assert _align_path(a) == \
        str(tmp_path / "h0.7" / "alignment_aspectj.a_cb_only.npz")


def test_heldout_protocol_applies_to_eval_only_axes_too(tmp_path):
    """C/D never re-train ``W``, but under the held-out protocol they must read
    the *held-out* alignment, never the frozen one."""
    from run import _align_path, _query_path
    base = Config(); base.cache_dir = str(tmp_path); base.w_train_frac = 0.7
    for tag, axis in (("c_no_W", "C"), ("d_max", "D")):
        variant = variant_config(tag, base)
        # no tag suffix (axis does not own the artifact) but namespaced
        assert _align_path(variant) == \
            str(tmp_path / "h0.7" / "alignment_aspectj.npz"), tag
        assert _query_path(variant) == \
            str(tmp_path / "queries_aspectj.json"), tag


# --------------------------------------------------------------------------- #
# the split helper
# --------------------------------------------------------------------------- #

def test_split_is_chronological_not_list_order():
    from run import held_out_report_ids
    reports = [
        {"bug_id": "c", "report_timestamp": 300.0},
        {"bug_id": "a", "report_timestamp": 100.0},
        {"bug_id": "d", "report_timestamp": 400.0},
        {"bug_id": "b", "report_timestamp": 200.0},
    ]
    train, test = held_out_report_ids(reports, 0.5)
    assert train == {"a", "b"}          # chronologically first, not list-first
    assert test == {"c", "d"}
    assert train.isdisjoint(test)
    assert train | test == {"a", "b", "c", "d"}


def test_split_uses_a_count_fraction():
    from run import held_out_report_ids
    reports = [{"bug_id": str(i), "report_timestamp": float(i)} for i in range(10)]
    train, test = held_out_report_ids(reports, 0.7)
    assert len(train) == 7 and len(test) == 3
    assert train == {str(i) for i in range(7)}
    assert test == {"7", "8", "9"}


def test_split_frac_one_is_all_train_and_empty_test():
    from run import held_out_report_ids
    reports = [{"bug_id": str(i), "report_timestamp": float(i)} for i in range(5)]
    train, test = held_out_report_ids(reports, 1.0)
    assert train == {"0", "1", "2", "3", "4"}
    assert test == set()


def test_load_reports_carries_a_numeric_timestamp():
    from run import load_reports
    reports = load_reports(Config())
    assert reports
    assert all(isinstance(r["report_timestamp"], float) for r in reports)
    # the XML's declared order is not chronological, so the helper must sort.
    stamps = [r["report_timestamp"] for r in reports]
    assert stamps != sorted(stamps)


# --------------------------------------------------------------------------- #
# the held-out baseline row
# --------------------------------------------------------------------------- #

def test_full_metrics_reads_the_protocol_namespace(tmp_path):
    from run import _full_metrics
    (tmp_path / "h0.7").mkdir()
    (tmp_path / "h0.7" / "metrics_aspectj.json").write_text(json.dumps(
        {"Top1": 0.1, "Top5": 0.2, "Top10": 0.3, "MAP": 0.05, "MRR": 0.11, "n": 7}
    ), encoding="utf-8")
    cfg = Config(); cfg.cache_dir = str(tmp_path); cfg.w_train_frac = 0.7
    assert _full_metrics(cfg) == {
        "Top1": 0.1, "Top5": 0.2, "Top10": 0.3, "MAP": 0.05, "MRR": 0.11, "n": 7}


def test_full_metrics_reads_the_frozen_file_at_frac_one(tmp_path):
    from run import _full_metrics
    (tmp_path / "metrics_aspectj.json").write_text(json.dumps(
        {"Top1": 0.9, "n": 593}), encoding="utf-8")
    cfg = Config(); cfg.cache_dir = str(tmp_path)
    assert _full_metrics(cfg) == {"Top1": 0.9, "n": 593}


def test_ablation_summary_follows_the_protocol_namespace(tmp_path):
    from run import write_ablation_summary
    cfg = Config(); cfg.cache_dir = str(tmp_path); cfg.w_train_frac = 0.7
    path = write_ablation_summary(cfg, {"g_heldout": {"Top1": 0.0, "n": 1}})
    assert path == str(tmp_path / "h0.7" / "ablation_aspectj.json")
    assert os.path.exists(path)
    payload = json.loads(open(path, encoding="utf-8").read())
    assert payload["variants"]["g_heldout"]["axis"] == "G"


def test_cli_rejects_a_meaningless_train_fraction():
    from run import main
    for bad in ("0", "-0.5", "1.5"):
        with pytest.raises(SystemExit):
            main(["--ablate", "--axis", "G", "--w-train-frac", bad])


# --------------------------------------------------------------------------- #
# protocol consistency between the variant rows and the ``full`` baseline row
# --------------------------------------------------------------------------- #

def test_axis_g_refuses_the_base_protocol_it_did_not_run_under(tmp_path):
    """``--ablate --axis G`` with the default ``--w-train-frac 1.0`` must refuse.

    Its variants run at 0.7, so the ``full`` row would be read from the *frozen*
    all-data protocol while the variant row came from the held-out one -- a
    summary that silently compares two protocols and overwrites the
    default-protocol ``ablation_aspectj.json``.
    """
    from run import run_axis
    cfg = Config(); cfg.cache_dir = str(tmp_path)
    assert cfg.w_train_frac == 1.0
    with pytest.raises(ValueError, match="w_train_frac"):
        run_axis(cfg, "G")
    # it refused *before* doing any work, so nothing was written or overwritten
    assert list(tmp_path.iterdir()) == []


def test_axis_g_runs_when_the_base_protocol_matches(tmp_path, monkeypatch):
    """At ``--w-train-frac 0.7`` the guard is silent and both rows share a
    protocol, which is what makes the ``full`` baseline comparable."""
    import run
    cfg = Config(); cfg.cache_dir = str(tmp_path); cfg.w_train_frac = 0.7
    calls: list[str] = []
    monkeypatch.setattr(run, "stage_align",
                        lambda variant, rebuild_gt=False: calls.append("align"))
    monkeypatch.setattr(
        run, "stage_eval",
        lambda variant, rebuild_gt=False: (calls.append("eval"), {"n": 3})[1])
    monkeypatch.setattr(run, "_full_metrics", lambda cfg: {"n": 3})
    out = run.run_axis(cfg, "G", tag="g_heldout")
    assert calls == ["align", "eval"]
    assert out["full"]["n"] == out["g_heldout"]["n"] == 3


def test_eval_only_axes_are_not_protocol_guarded(tmp_path, monkeypatch):
    """C/D never re-train ``W``: their variants *are* the base config and only
    inherit its namespace, so the guard must not fire for them."""
    import run
    cfg = Config(); cfg.cache_dir = str(tmp_path); cfg.w_train_frac = 0.7
    monkeypatch.setattr(run, "stage_eval",
                        lambda variant, rebuild_gt=False: {"n": 5})
    monkeypatch.setattr(run, "_full_metrics", lambda cfg: {"n": 5})
    out = run.run_axis(cfg, "C", tag="c_no_W")
    assert out["c_no_W"]["n"] == 5


def test_axis_g_refuses_a_frac_other_than_its_own(tmp_path):
    """``g_heldout`` pins ``w_train_frac`` at 0.7, so a run at any other frac
    would label its row with a protocol its own variant never executed.

    Unlike the default-frac case the ``full`` row here *does* match (both come
    from ``h<frac>``), but the row's own tag would then contradict the directory
    it was written into, so it is refused rather than mislabelled.
    """
    from run import run_axis
    cfg = Config(); cfg.cache_dir = str(tmp_path); cfg.w_train_frac = 0.5
    with pytest.raises(ValueError, match="w_train_frac"):
        run_axis(cfg, "G")
    # refused before any stage ran, so nothing was written
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------- #
# eval restriction
# --------------------------------------------------------------------------- #

def test_eval_scores_only_the_held_out_reports(tmp_path, monkeypatch):
    """``stage_eval`` at frac 0.7 must score (and report ``n`` over) test ids only."""
    import run
    from run import stage_eval

    reports = [
        {"bug_id": "r1", "report_timestamp": 100.0, "files": "", "dataset": "AspectJ"},
        {"bug_id": "r2", "report_timestamp": 200.0, "files": "", "dataset": "AspectJ"},
        {"bug_id": "r3", "report_timestamp": 300.0, "files": "", "dataset": "AspectJ"},
    ]
    ground_truth = {"r1": {10}, "r2": {11}, "r3": {12}}
    kg = {"nodes": [{"id": i, "name": f"m{i}", "type": "Method", "file": "C.java"}
                    for i in (10, 11, 12)],
          "triples": [], "method_index": {}, "stats": {}}

    monkeypatch.setattr(run, "_load_kg", lambda cfg, stage="kg": kg)
    monkeypatch.setattr(run, "_triples_and_vectors",
                        lambda k, model, relation_info=True, rel_mode=None:
                        ([], np.zeros((3, 300))))
    monkeypatch.setattr(run, "_load_queries",
                        lambda cfg: {b: np.ones(300) for b in ("r1", "r2", "r3")})
    monkeypatch.setattr(run, "load_reports", lambda cfg: reports)
    monkeypatch.setattr(run, "load_ground_truth",
                        lambda cfg, reps, k, rebuild=False: (ground_truth, {}))
    monkeypatch.setattr(run, "require_artifact", lambda path, stage: path)
    monkeypatch.setattr(run, "_device", lambda: "cpu")

    import alignment
    import localizer
    import transh

    monkeypatch.setattr(transh.TransH, "load",
                        staticmethod(lambda path, device="cpu": object()))

    class _FakeAligner:
        @staticmethod
        def load(path, device="cpu"):
            return _FakeAligner()

        def project(self, triple_vecs):
            return triple_vecs

    monkeypatch.setattr(alignment.CrossModalAligner, "load",
                        staticmethod(_FakeAligner.load))

    class _FakeLocalizer:
        def __init__(self, kg, cfg, entity_vectors=None):
            pass

        def iter_scores(self, queries, projected):
            for _ in range(queries.shape[0]):
                yield np.arange(projected.shape[0], dtype=float)

        def rank_from_scores(self, scores):
            return [(int(i), float(s)) for i, s in enumerate(scores)]

    monkeypatch.setattr(localizer, "Localizer", _FakeLocalizer)

    cfg = Config(); cfg.cache_dir = str(tmp_path); cfg.w_train_frac = 0.7
    cfg.restrict_candidates = False
    metrics = stage_eval(cfg)

    # r1/r2 are the chronologically first 2 (train); only r3 is held out.
    assert metrics["n"] == 1
    path = tmp_path / "h0.7" / "metrics_aspectj.json"
    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8"))["n"] == 1
