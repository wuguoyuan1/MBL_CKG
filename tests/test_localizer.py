import numpy as np
from config import Config
from localizer import Localizer, triple_similarities

def _kg():
    # nodes: 0 Package, 1 Class, 2 Method, 3 Method, 4 Variable
    nodes = [{"id":0,"name":"p","type":"Package"},
             {"id":1,"name":"p.C","type":"Class"},
             {"id":2,"name":"p.C.m","type":"Method","file":"C.java","start_line":1,"end_line":3,"signature":"void m()"},
             {"id":3,"name":"p.C.n","type":"Method","file":"C.java","start_line":5,"end_line":7,"signature":"void n()"},
             {"id":4,"name":"p.C.m.v","type":"Variable"}]
    triples = [[0,"hasClass",1],[1,"hasMethod",2],[1,"hasMethod",3],[2,"hasVariable",4]]
    return {"nodes":nodes,"triples":triples,"method_index":{},"stats":{}}

def test_mean_aggregation_and_decay():
    kg = _kg()
    c = Config(); c.agg_class = 0.5; c.agg_package = 0.25
    loc = Localizer(kg, c)
    # unit vectors at 0deg, 60deg, 78.5deg, 84.3deg -> cos = 1, 0.5, 0.2, 0.1
    q = np.array([1.0, 0.0])
    proj = np.array([[1.0, 0.0], [0.5, 0.866025], [0.2, 0.979796], [0.1, 0.994988]])
    ranks = dict(loc.rank(q, proj))
    # m2 direct=mean(0.5,0.1)=0.3 ; class(1)=mean(0.5,0.2)*0.5=0.175 -> 0.475
    # m3 direct=mean(0.2)=0.2 ; class(1)=mean(0.5,0.2)*0.5=0.175 -> 0.375
    assert abs(ranks[2] - 0.475) < 1e-4
    assert abs(ranks[3] - 0.375) < 1e-4
    assert ranks[2] > ranks[3]

def test_zero_decay_is_pure_mean():
    # The class/package decay weights default to 0, i.e. the paper's formula (3).
    c = Config()
    assert (c.agg_class, c.agg_package) == (0.0, 0.0)
    kg = _kg()
    loc = Localizer(kg, c)
    q = np.array([1.0, 0.0])
    proj = np.array([[1.0, 0.0], [0.5, 0.866025], [0.2, 0.979796], [0.1, 0.994988]])
    ranks = dict(loc.rank(q, proj))
    # m2 touched directly by triples 1 and 3 (hasMethod hasMethod) -> mean(0.5,0.1)=0.3
    assert abs(ranks[2] - 0.3) < 1e-4
    # m3 touched directly by triple 2 only -> 0.2
    assert abs(ranks[3] - 0.2) < 1e-4

def test_iter_scores_matches_per_query_and_shares_row_norms():
    """The batched eval path must score identically to one query at a time.

    ``iter_scores`` exists so the eval stage computes the triple row norms once
    for the whole dataset instead of once per report (the dominant cost).  That
    shortcut is only safe if the numbers do not move, so pin both the values and
    the tie order against the per-query path.
    """
    kg = _kg()
    loc = Localizer(kg, Config())
    rng = np.random.default_rng(11)
    q = rng.normal(size=(3, 2))
    proj = np.array([[1.0, 0.0], [0.5, 0.866025], [0.2, 0.979796], [0.1, 0.994988]])

    batched = list(loc.iter_scores(q, proj))
    assert len(batched) == 3
    for row, single in zip(batched, q):
        assert np.array_equal(row, loc.scores(single, proj))
    # Ranking derived from a batched row equals the per-query ranking exactly.
    assert loc.rank_from_scores(batched[0]) == loc.rank(q[0], proj)


def test_rank_from_scores_rejects_wrong_shape():
    import pytest

    loc = Localizer(_kg(), Config())
    with pytest.raises(ValueError, match="scores must have shape"):
        loc.rank_from_scores(np.zeros(3))


def test_triple_similarities_range():
    q = np.array([1.0,1.0]); proj = np.array([[1.0,0.0],[0.0,1.0]])
    s = triple_similarities(q, proj)
    assert s.shape == (2,) and np.allclose(s, np.cos(np.pi/4))

def test_triple_similarities_matches_reference():
    """Pin the equivalence the optimization relies on.

    ``triple_similarities`` skips normalising each projected row before the
    matvec and divides by the row norm afterwards; that is exactly the cosine
    ``(P @ q) / (||P_row|| * ||q||)`` for every row of nonzero norm, and ``0``
    for an all-zero row.  Rows deliberately include a scaled copy of the query
    (cos = 1), an orthogonal row (cos = 0), an all-zero row, and a near-zero
    (but above ``_EPS``) row.
    """
    rng = np.random.default_rng(1234)
    d = 16
    q = rng.normal(size=d)

    P = rng.normal(size=(6, d))
    P[1] = 3.5 * q  # scaled copy of the query -> cos = 1
    P[2] = 0.0      # all-zero row -> cos guarded to 0
    a = rng.normal(size=d)
    P[3] = a - (a @ q / (q @ q)) * q  # orthogonal to q -> cos = 0
    P[4] = 1e-9 * rng.normal(size=d)  # near-zero but norm > _EPS
    P[5] = rng.normal(size=d) * 1e4   # large row

    norms = np.linalg.norm(P, axis=1)
    ref = np.zeros(P.shape[0], dtype="float64")
    np.divide(P @ q, norms * np.linalg.norm(q), out=ref, where=norms > 1e-12)

    got = triple_similarities(q, P)
    assert got.shape == (P.shape[0],)
    assert got.dtype == np.float64
    assert np.allclose(got, ref, atol=1e-10)
    assert np.isclose(got[1], 1.0, atol=1e-10)   # scaled copy
    assert np.isclose(got[2], 0.0, atol=1e-10)   # zero row
    assert abs(got[3]) < 1e-10                    # orthogonal row
    assert np.isclose(got[4], ref[4], atol=1e-10)  # near-zero row still matches

def test_triple_similarities_shape_guards():
    import pytest

    rng = np.random.default_rng(7)
    q = rng.normal(size=4)
    # 1-D projected is promoted to a single row.
    assert triple_similarities(q, rng.normal(size=4)).shape == (1,)
    # 3-D projected is rejected with the existing message.
    with pytest.raises(ValueError, match="projected must be 2-D"):
        triple_similarities(q, np.zeros((2, 2, 4)))
    # Row dim must match the query dim, with the existing message.
    with pytest.raises(ValueError, match="q has dim 4 but projected rows have dim 5"):
        triple_similarities(q, np.zeros((3, 5)))
    # Zero query -> all-zero similarities, matching the old behaviour.
    s = triple_similarities(np.zeros(4), rng.normal(size=(3, 4)))
    assert s.shape == (3,) and np.all(s == 0.0)
