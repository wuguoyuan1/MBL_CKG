import warnings

import numpy as np
import pytest

from config import Config, variant_config, attn_tag
from localizer import Localizer


def _kg():
    """Method 2 owns triples 2 and 3 (very different sims); method 3 owns triple 1."""
    nodes = [{"id": 0, "name": "p", "type": "Package"},
             {"id": 1, "name": "p.C", "type": "Class"},
             {"id": 2, "name": "p.C.m", "type": "Method", "file": "C.java",
              "start_line": 1, "end_line": 3, "signature": "void m()"},
             {"id": 3, "name": "p.C.n", "type": "Method", "file": "C.java",
              "start_line": 5, "end_line": 7, "signature": "void n()"},
             {"id": 4, "name": "p.C.m.v", "type": "Variable"},
             # Node 5 owns no triple of any kind: the empty-method case.
             {"id": 5, "name": "p.C.o", "type": "Method", "file": "C.java",
              "start_line": 9, "end_line": 11, "signature": "void o()"}]
    triples = [[0, "hasClass", 1], [1, "hasMethod", 2], [1, "hasMethod", 3],
               [2, "hasVariable", 4]]
    return {"nodes": nodes, "triples": triples, "method_index": {}, "stats": {}}


_Q = np.array([1.0, 0.0])
# cosines 1.0 / 0.5 / 0.2 / 0.1 for triples 0..3.  The y components are the
# exact sqrt(1 - c**2) for each cosine: the literal 0.866025 is a 6-digit
# truncation whose cosine is 0.50000017, ~1.7e-7 off, which would fail the
# abs=1e-12 convergence assertions below.
_PROJ = np.array([[1.0, 0.0], [0.5, np.sqrt(0.75)], [0.2, np.sqrt(0.96)],
                  [0.1, np.sqrt(0.99)]])


def _score(tag, q=_Q, tau=None):
    cfg = variant_config(tag, Config())
    if tau is not None:
        cfg.attn_tau = tau
    return dict(Localizer(_kg(), cfg).rank(q, _PROJ))


def test_max_beats_mean_for_a_method_with_one_strong_triple():
    # method 2 owns triples 1 (0.5) and 3 (0.1): mean 0.3, max 0.5
    assert _score("full")[2] == pytest.approx(0.3, abs=1e-4)
    assert _score("d_max")[2] == pytest.approx(0.5, abs=1e-4)


def test_attention_sits_between_mean_and_max():
    # tau=0.1 weights the stronger of the two triples far more heavily
    attn = _score("d_attn0.1")[2]
    assert 0.3 < attn < 0.5


def test_attention_converges_to_mean_as_tau_grows():
    # A huge tau drives sim/tau into the subnormal range, where numpy can emit
    # a "divide by zero" RuntimeWarning; that is a fixture artifact of the
    # convergence check, so it is ignored for this one assertion only.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert _score("d_attn0.1", tau=1e6)[2] == pytest.approx(0.3, abs=1e-6)


def test_attention_converges_to_max_as_tau_shrinks():
    assert _score("d_attn0.1", tau=1e-6)[2] == pytest.approx(0.5, abs=1e-12)


def test_attention_survives_tied_strongest_triples():
    # triples 1 and 3 both at cos 0.5: no 0/0 at tau -> 0
    proj = np.array([[1.0, 0.0], [0.5, np.sqrt(0.75)], [0.2, np.sqrt(0.96)],
                     [0.5, np.sqrt(0.75)]])
    cfg = variant_config("d_attn0.1", Config())
    cfg.attn_tau = 1e-6
    got = dict(Localizer(_kg(), cfg).rank(_Q, proj))[2]
    assert got == pytest.approx(0.5, abs=1e-12)


def test_methods_with_no_triples_stay_zero_under_every_reducer():
    for tag in ("full", "d_max", "d_attn0.1"):
        loc = Localizer(_kg(), variant_config(tag, Config()))
        scores = loc.scores(_Q, _PROJ)
        assert np.isfinite(scores).all()
        assert scores[loc._method_pos[3]] >= 0.0
        # node 5 owns no triple under any reducer: exactly 0, never NaN.
        assert scores[loc._method_pos[5]] == 0.0


def test_attn_tag_round_trips_its_tau():
    assert attn_tag(0.1) == "d_attn0.1"
    assert variant_config(attn_tag(0.1), Config()).attn_tau == 0.1
    # the :g-form guard rejects a tag whose τ rewrites to a different spelling:
    # "1e-3" is 0.001, whose :g form is "0.001", so the tag cannot round-trip.
    with pytest.raises(ValueError, match="unknown ablation tag"):
        variant_config("d_attn1e-3", Config())
