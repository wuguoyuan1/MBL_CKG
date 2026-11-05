# tests/test_ablation_entity_only.py
"""Axis F's real nRI: score every method by its own entity, with no relations.

``f_nri`` (the existing tag) only drops the relation term from the exported
triple vector; ``full`` is still h_perp + r, so the relation hyperplane geometry
survives and the method still borrows evidence from hasMethod/hasVariable/
MethodCall/Extend neighbours.  The paper's RQ3 asks about "只利用代码实体（无
相互关系）" -- entities with no inter-relations at all.  ``f_nri_entities`` is
that control: an entity-only graph (one self loop per method) whose vector is the
raw TransH entity embedding, so no neighbour evidence and no relation
composition reaches the localizer.
"""
import numpy as np
import pytest

from config import (
    AXES, ALL_TAGS, Config, TAGS, variant_config,
)


def test_f_nri_entities_sets_only_rel_info():
    base = Config()
    v = variant_config("f_nri_entities", base)
    assert v.rel_info == "entities"
    assert (v.ablate_query, v.qvec, v.projection, v.aggregation) == (
        "full", "w2v", "learned", "mean")
    assert v.kind == "f_nri_entities"
    # the base is untouched
    assert base.rel_info == "on"


def test_f_nri_entities_belongs_to_axis_f_after_the_weak_one():
    from run import axis_tags
    assert TAGS["f_nri_entities"] == "F"
    assert AXES["F"] == ("full", "f_nri", "f_nri_entities")
    assert axis_tags(Config(), "F") == ["f_nri", "f_nri_entities"]
    assert ALL_TAGS == [
        t for a in sorted(AXES) for t in AXES[a] if t != "full"
    ]


def test_f_nri_entities_is_align_owning_but_not_query_owning():
    from run import (
        _ALIGN_OWNING_TAGS, _QUERY_OWNING_TAGS, _tag_stages, _align_path,
        _query_path,
    )
    assert "f_nri_entities" in _ALIGN_OWNING_TAGS
    assert "f_nri_entities" not in _QUERY_OWNING_TAGS
    assert _tag_stages("f_nri_entities", "F") == ("align", "eval")
    v = variant_config("f_nri_entities", Config())
    assert _align_path(v).endswith("alignment_aspectj.f_nri_entities.npz")
    assert _query_path(v).endswith("queries_aspectj.json")


def test_config_diff_records_the_entities_mode():
    from run import config_diff
    assert config_diff("f_nri_entities", Config()) == {"rel_info": "entities"}


# --------------------------------------------------------------------------- #
# the entity-only graph
# --------------------------------------------------------------------------- #

def _kg():
    """Method 2 borrows triples 1/3 from its class and 3 from its variable."""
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


def test_entity_only_kg_keeps_every_node_and_one_self_loop_per_method():
    from run import entity_only_kg
    out = entity_only_kg(_kg())
    assert out["nodes"] == _kg()["nodes"]          # entities survive
    assert len(out["triples"]) == 2                # exactly the two methods
    for head, rel, tail in out["triples"]:
        assert head == tail and rel == "entity"
    assert {t[0] for t in out["triples"]} == {2, 3}
    # the source graph is not mutated
    assert len(_kg()["triples"]) == 4


def test_entity_only_kg_drops_every_structural_relation():
    from run import entity_only_kg
    relations = {t[1] for t in entity_only_kg(_kg())["triples"]}
    assert relations == {"entity"}


def test_a_method_scores_only_from_its_own_entity():
    # Under the entity-only graph method 2 owns one triple and class/package
    # terms are impossible: its score must equal its own vector's similarity,
    # not the mean it had in the graph (cf. test_localizer's 0.3 for mean).
    from localizer import Localizer
    from run import entity_only_kg
    q = np.array([1.0, 0.0])
    proj = np.array([[1.0, 0.0], [0.5, 0.866025]])   # method 2 -> cos 1.0, method 3 -> 0.5
    c = Config()
    loc = Localizer(entity_only_kg(_kg()), c)
    ranks = dict(loc.rank(q, proj))
    assert ranks[2] == pytest.approx(1.0, abs=1e-4)
    assert ranks[3] == pytest.approx(0.5, abs=1e-4)


# --------------------------------------------------------------------------- #
# the vector export
# --------------------------------------------------------------------------- #

def test_entity_vectors_are_the_raw_embeddings_with_no_relation_term():
    import torch
    from transh import TransH

    triples = [(0, 0, 1), (1, 0, 2), (2, 1, 3), (0, 1, 3)]
    ent = np.random.RandomState(0).randn(4, 16).astype("float32")
    m = TransH(dim=16, margin=1.0, lr=1e-2, seed=42, device="cpu")
    m.train(triples, 4, 2, ent, epochs=20, neg=3)

    ids = [0, 1, 2, 3]
    got = m.entity_vectors(ids)
    with torch.no_grad():
        want = m.entity_emb(torch.as_tensor(ids)).cpu().numpy()
    assert np.array_equal(got, want.astype("float32"))
    assert got.shape == (4, 16) and np.isfinite(got).all()
    # and it is genuinely not the relation-composed triple vector
    assert not np.allclose(got[0], m.triple_vectors([(0, 0, 1)])[0])
