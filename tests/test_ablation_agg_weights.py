# tests/test_ablation_agg_weights.py
"""The class/package decay row of the paper's formula (3) vs (4).

``full`` is the paper's pure arithmetic mean (formula 3); ``a_decay`` adds the
class- and package-level decay terms (formula 4).  The row exists so the paper's
"decay hurts" claim (AspectJ MAP 0.180 -> 0.172) is measured in the same harness
and the same protocol as every other row.
"""
import numpy as np

from config import (
    Config, TAGS, AXES, ALL_TAGS, variant_config, attn_tag,
)
from localizer import Localizer


def _kg():
    """The toy graph of ``tests/test_localizer.py``: method 2 owns triples 1/3,
    method 3 owns triple 2, and class 1 is touched by triples 1 and 2."""
    nodes = [{"id": 0, "name": "p", "type": "Package"},
             {"id": 1, "name": "p.C", "type": "Class"},
             {"id": 2, "name": "p.C.m", "type": "Method", "file": "C.java",
              "start_line": 1, "end_line": 3, "signature": "void m()"},
             {"id": 3, "name": "p.C.n", "type": "Method", "file": "C.java",
              "start_line": 5, "end_line": 7, "signature": "void n()"},
             {"id": 4, "name": "p.C.m.v", "type": "Variable"}]
    triples = [[0, "hasClass", 1], [1, "hasMethod", 2], [1, "hasMethod", 3],
               [2, "hasVariable", 4]]
    return {"nodes": nodes, "triples": triples, "method_index": {}, "stats": {}}


_Q = np.array([1.0, 0.0])
# cosines 1.0 / 0.5 / 0.2 / 0.1 for triples 0..3
_PROJ = np.array([[1.0, 0.0], [0.5, 0.866025], [0.2, 0.979796], [0.1, 0.994988]])


def test_a_decay_sets_exactly_the_two_aggregation_weights():
    base = Config()
    v = variant_config("a_decay", base)
    assert (v.agg_class, v.agg_package) == (0.5, 0.25)
    # Nothing else moves: it is still a ``mean`` aggregation on the full query.
    assert (v.aggregation, v.attn_tau) == ("mean", base.attn_tau)
    assert (v.ablate_query, v.qvec, v.rel_info, v.projection) == (
        "full", "w2v", "on", "learned")
    assert v.kind == "a_decay"


def test_a_decay_does_not_mutate_the_base():
    base = Config()
    variant_config("a_decay", base)
    assert (base.agg_class, base.agg_package) == (0.0, 0.0)


def test_a_decay_belongs_to_axis_a_and_is_an_axis_a_tag():
    from run import axis_tags
    assert TAGS["a_decay"] == "A"
    assert "a_decay" in AXES["A"]
    # It runs last on axis A, so the shared queries/alignment it reads are
    # already on disk by the time it is reached (its stages reuse them).
    assert axis_tags(Config(), "A") == ["a_rule_only", "a_cb_only", "a_decay"]
    # Its own footprint is eval-only, which is what the ordering above buys: a
    # bare ``--ablate --axis A`` pass rebuilds the shared artifacts once, then
    # scores the decay row from them.
    from run import _tag_stages
    assert _tag_stages("a_decay", "A") == ("eval",)
    assert _tag_stages("a_rule_only", "A") == ("query", "align", "eval")
    # The derived tables pick it up; the ``d_attn<tau>`` family keeps its
    # declared place (it stays a placeholder in ALL_TAGS -- a concrete τ is
    # built with attn_tag and routed to axis D).
    assert ALL_TAGS == [
        t for a in sorted(AXES) for t in AXES[a] if t != "full"
    ]
    assert "d_attn<tau>" in ALL_TAGS
    assert attn_tag(0.1) not in ALL_TAGS


def test_a_decay_owns_neither_a_query_nor_an_alignment_artifact():
    # It changes only how the stored similarity vectors are reduced, exactly
    # like axis C/D: its eval must read full's queries and full's W.
    from run import _query_path, _align_path, _QUERY_OWNING_TAGS, \
        _ALIGN_OWNING_TAGS
    base = Config()
    v = variant_config("a_decay", base)
    assert "a_decay" not in _QUERY_OWNING_TAGS
    assert "a_decay" not in _ALIGN_OWNING_TAGS
    assert _query_path(v).endswith("queries_aspectj.json")
    assert _align_path(v).endswith("alignment_aspectj.npz")


def test_a_decay_under_the_held_out_protocol_reads_the_held_out_w():
    # The whole point of the paper's protocol switch: the decay row must be
    # scored with the W trained on the train split, never the frozen all-data W.
    from run import _align_path
    base = Config(w_train_frac=0.7)
    v = variant_config("a_decay", base)
    path = _align_path(v).replace("\\", "/")
    assert path.endswith("h0.7/alignment_aspectj.npz")


def test_config_diff_records_only_the_two_weights():
    from run import config_diff
    assert config_diff("a_decay", Config()) == {
        "agg_class": 0.5, "agg_package": 0.25,
    }


def test_a_decay_beats_full_on_the_toy_graph_where_decay_helps():
    # Same numbers as ``tests/test_localizer.py::test_mean_aggregation_and_decay``:
    # with decay, method 2 gains its class term (0.3 -> 0.475) and method 3
    # (0.2 -> 0.375), so the row is not a no-op.
    base = Config()
    full = dict(Localizer(_kg(), variant_config("full", base)).rank(_Q, _PROJ))
    decay = dict(Localizer(_kg(), variant_config("a_decay", base)).rank(_Q, _PROJ))
    assert abs(full[2] - 0.3) < 1e-4 and abs(full[3] - 0.2) < 1e-4
    assert abs(decay[2] - 0.475) < 1e-4 and abs(decay[3] - 0.375) < 1e-4
