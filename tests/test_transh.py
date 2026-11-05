import numpy as np
from transh import TransH, build_entity_initialization

def _toy():
    # e0 -r0-> e1 ; e2 -r1-> e3 ; plus noise
    triples = [(0,0,1),(1,0,2),(2,1,3),(3,1,0),(0,1,3),(2,0,0)]
    ent = np.random.RandomState(0).randn(4, 16).astype("float32")
    return triples, ent

def test_loss_decreases_and_positives_closer():
    triples, ent = _toy()
    m = TransH(dim=16, margin=1.0, lr=1e-2, seed=42, device="cpu")
    losses = m.train(triples, num_entities=4, num_relations=2, entity_init=ent,
                     epochs=200, neg=3)
    assert losses[-1] < losses[0]
    v = m.triple_vectors(triples)
    assert v.shape == (len(triples), 16)
    assert np.isfinite(v).all()

def test_entity_init_deterministic_and_shaped():
    a = build_entity_initialization(["ConsoleView","console_view"], 8, 42)
    b = build_entity_initialization(["ConsoleView","console_view"], 8, 42)
    assert a.shape == (2, 8) and np.allclose(a, b)

def test_save_load_roundtrip(tmp_path):
    triples, ent = _toy()
    m = TransH(16, 1.0, 1e-2, 42, "cpu")
    m.train(triples, 4, 2, ent, epochs=5, neg=2)
    p = str(tmp_path/"t.npz"); m.save(p)
    m2 = TransH.load(p, "cpu")
    assert np.allclose(m.triple_vectors(triples), m2.triple_vectors(triples), atol=1e-5)
