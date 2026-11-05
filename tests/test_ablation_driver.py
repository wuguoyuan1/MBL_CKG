# tests/test_ablation_driver.py
import pytest

from config import Config, variant_config
from run import axis_stages, axis_tags


def test_each_axis_runs_only_the_stages_it_needs():
    assert axis_stages("D") == ("eval",)
    assert axis_stages("C") == ("eval",)
    assert axis_stages("A") == ("query", "align", "eval")
    assert axis_stages("E") == ("query", "align", "eval")
    assert axis_stages("B") == ("query", "align", "eval")
    assert axis_stages("F") == ("align", "eval")


def test_artifact_suffixes_match_the_stages_the_axis_runs():
    # An artifact may be variant-suffixed only if the stage that produces it is
    # in the axis's stage sequence (ruling R19): a suffixed name no stage writes
    # would die in ``require_artifact``.  Axis A now has a tag with a *narrower*
    # footprint than its axis (``a_decay`` changes only the aggregation weights,
    # like C/D), so the two directions are checked separately:
    #   * owning implies the stage is run (no dead suffix), and
    #   * every stage the axis runs is owned by at least one of its tags.
    from run import (
        _align_path, _query_path, _QUERY_OWNING_TAGS, _ALIGN_OWNING_TAGS,
    )
    base = Config()
    for axis in "ABCDEFG":
        stages = axis_stages(axis)
        tags = axis_tags(base, axis)
        for tag in tags:
            variant = variant_config(tag, base)
            owns_query = tag in _QUERY_OWNING_TAGS
            owns_align = tag in _ALIGN_OWNING_TAGS
            if owns_query:
                assert "query" in stages, tag
            if owns_align:
                assert "align" in stages, tag
            assert (f".{tag}.json" in _query_path(variant)) is owns_query, tag
            assert (f".{tag}.npz" in _align_path(variant)) is owns_align, tag
            assert owns_query or owns_align or "eval" in stages, tag
        for stage in ("query", "align"):
            if stage in stages:
                owning = (_QUERY_OWNING_TAGS if stage == "query"
                          else _ALIGN_OWNING_TAGS)
                assert any(tag in owning for tag in tags), (axis, stage)


def test_a_decay_is_eval_only_despite_riding_on_axis_a():
    # It reads full's queries and full's W (see its own test file), so axis A
    # must not have to write them on its behalf -- they are already on disk from
    # the protocol's ``full`` baseline and from the A tags that precede it.
    from run import _QUERY_OWNING_TAGS, _ALIGN_OWNING_TAGS
    assert "a_decay" in axis_tags(Config(), "A")
    assert "a_decay" not in _QUERY_OWNING_TAGS
    assert "a_decay" not in _ALIGN_OWNING_TAGS


def test_ablation_summary_records_the_axis_and_diff(tmp_path):
    import json
    base = Config(); base.cache_dir = str(tmp_path)
    from run import write_ablation_summary
    path = write_ablation_summary(base, {"a_cb_only": {
        "axis": "A", "Top1": 0.09, "Top5": 0.2, "Top10": 0.3,
        "MAP": 0.07, "MRR": 0.12, "n": 544}})
    payload = json.loads(open(path, encoding="utf-8").read())
    entry = payload["variants"]["a_cb_only"]
    assert entry["axis"] == "A" and entry["MAP"] == 0.07
    assert entry["config_diff"]["ablate_query"] == "cb_only"
