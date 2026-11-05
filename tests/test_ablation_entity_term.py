# tests/test_ablation_entity_term.py
"""Axis H: give the method's *own* entity its own term in the score.

The entity-only control showed a method scored by its own entity vector beats
the mean over its triples on all three datasets.  That mean mixes the method's
embedding with its class's embedding and several relation vectors, so the
method's own semantics are diluted.  Axis H adds

    score(m) = agg_entity * cos(q, W E[m])
             + agg_direct * mean_j cos(q, W t_j) + ...

with ``agg_entity`` a *weight*, not a replacement: at the default ``0.0`` the
frozen path must be byte-identical.
"""
import numpy as np
import pytest

from config import ALL_TAGS, AXES, Config, TAGS, variant_config
from localizer import Localizer


def _kg():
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
# method 2's own entity -> cos 1.0; method 3's -> cos 0.25
_ENTITIES = np.array([[1.0, 0.0], [0.25, 0.968246]])


def _loc(tag, entities=_ENTITIES):
    return Localizer(_kg(), variant_config(tag, Config()), entity_vectors=entities)


# --------------------------------------------------------------------------- #
# tag surface
# --------------------------------------------------------------------------- #

def test_each_h_tag_sets_its_weights():
    base = Config()
    top = variant_config("h_entity", base)
    assert (top.agg_entity, top.agg_direct) == (1.0, 1.0)
    x2 = variant_config("h_entity_x2", base)
    assert (x2.agg_entity, x2.agg_direct) == (2.0, 1.0)
    half = variant_config("h_entity_x0.5", base)
    assert (half.agg_entity, half.agg_direct) == (0.5, 1.0)
    only = variant_config("h_entity_only", base)
    assert (only.agg_entity, only.agg_direct) == (1.0, 0.0)
    assert base.agg_entity == 0.0            # base untouched
    assert base.agg_direct == 1.0


def test_h_axis_rides_alone_and_is_eval_only():
    from run import axis_stages, axis_tags, _tag_stages, \
        _ALIGN_OWNING_TAGS, _QUERY_OWNING_TAGS
    assert AXES["H"] == ("full", "h_entity", "h_entity_x2",
                         "h_entity_x0.5", "h_entity_only")
    assert set(TAGS) >= {"h_entity", "h_entity_x2", "h_entity_x0.5",
                         "h_entity_only"}
    assert axis_stages("H") == ("eval",)
    assert axis_tags(Config(), "H") == ["h_entity", "h_entity_x2",
                                        "h_entity_x0.5", "h_entity_only"]
    for tag in axis_tags(Config(), "H"):
        assert _tag_stages(tag, "H") == ("eval",)
        assert tag not in _QUERY_OWNING_TAGS and tag not in _ALIGN_OWNING_TAGS
    assert ALL_TAGS == [
        t for a in sorted(AXES) for t in AXES[a] if t != "full"
    ]


def test_config_diff_records_the_weights_that_actually_moved():
    from run import config_diff
    # ``config_diff`` records changes from the base, so a tag that leaves
    # agg_direct at its default 1.0 reports only agg_entity.
    assert config_diff("h_entity", Config()) == {"agg_entity": 1.0}
    assert config_diff("h_entity_x2", Config()) == {"agg_entity": 2.0}
    # h_entity_only moves both: the entity term in, the triple mean out.
    assert config_diff("h_entity_only", Config()) == {
        "agg_entity": 1.0, "agg_direct": 0.0,
    }


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #

def test_default_weight_leaves_the_frozen_score_untouched():
    # agg_entity == 0 must be a no-op: same numbers as without the term.
    plain = Localizer(_kg(), Config())
    with_term = Localizer(_kg(), Config(), entity_vectors=_ENTITIES)
    assert np.array_equal(plain.scores(_Q, _PROJ), with_term.scores(_Q, _PROJ))
    # and the same as passing no vectors at all
    assert np.array_equal(with_term.scores(_Q, _PROJ), plain.scores(_Q, _PROJ))


def test_entity_term_enters_the_score_at_its_weight():
    # method 2: direct mean(0.5, 0.1) = 0.3, entity cos 1.0 -> 1.0*0.3 + 1.0*1.0
    # method 3: direct mean(0.2)      = 0.2, entity cos 0.25 -> 0.2 + 0.25
    got = dict(_loc("h_entity").rank(_Q, _PROJ))
    assert got[2] == pytest.approx(1.3, abs=1e-4)
    assert got[3] == pytest.approx(0.45, abs=1e-4)


def test_doubling_the_entity_weight_doubles_only_that_term():
    single = dict(_loc("h_entity").rank(_Q, _PROJ))
    double = dict(_loc("h_entity_x2").rank(_Q, _PROJ))
    assert double[2] == pytest.approx(0.3 + 2.0 * 1.0, abs=1e-4)
    assert double[2] - single[2] == pytest.approx(1.0, abs=1e-4)


def test_entity_only_drops_the_triple_term_entirely():
    got = dict(_loc("h_entity_only").rank(_Q, _PROJ))
    assert got[2] == pytest.approx(1.0, abs=1e-4)     # entity cos, nothing else
    assert got[3] == pytest.approx(0.25, abs=1e-4)


def test_a_nonzero_weight_without_entity_vectors_is_refused():
    # Silently dropping the term would misreport the comparison as "no change"
    # rather than "this variant cannot be scored".
    with pytest.raises(ValueError, match="agg_entity"):
        Localizer(_kg(), variant_config("h_entity", Config()))


def test_entity_vectors_of_the_wrong_length_are_refused():
    with pytest.raises(ValueError, match="entity"):
        Localizer(_kg(), variant_config("h_entity", Config()),
                  entity_vectors=np.zeros((1, 2)))


def test_entity_term_composes_with_the_other_reducers():
    # axis H may be combined with axis D's reducers: the entity term is a
    # separate additive contribution, so it does not care how the triple term
    # is reduced.
    cfg = variant_config("h_entity", Config())
    cfg.aggregation = "max"
    loc = Localizer(_kg(), cfg, entity_vectors=_ENTITIES)
    got = dict(loc.rank(_Q, _PROJ))
    assert got[2] == pytest.approx(0.5 + 1.0, abs=1e-4)   # max(0.5,0.1) + 1.0
