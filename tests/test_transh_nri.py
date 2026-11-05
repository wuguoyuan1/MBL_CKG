import numpy as np
import torch
from transh import TransH


def _trained():
    triples = [(0, 0, 1), (1, 0, 2), (2, 1, 3), (0, 1, 3)]
    ent = np.random.RandomState(0).randn(4, 16).astype("float32")
    m = TransH(dim=16, margin=1.0, lr=1e-2, seed=42, device="cpu")
    m.train(triples, 4, 2, ent, epochs=20, neg=3)
    return m, triples


def test_without_relation_info_the_relation_term_is_absent():
    m, triples = _trained()
    full = m.triple_vectors(triples)
    nri = m.triple_vectors(triples, relation_info=False)
    assert nri.shape == full.shape and np.isfinite(nri).all()
    # h_perp is the full vector minus the relation embedding
    with torch.no_grad():
        data = torch.as_tensor(np.asarray(triples, dtype="int64")).reshape(-1, 3)
        r = m.relation_emb(data[:, 1]).cpu().numpy()
    assert np.allclose(nri, full - r, atol=1e-5)
    assert not np.allclose(nri, full)  # the relation term is actually nonzero


def test_relation_info_defaults_to_true_and_is_bit_identical():
    m, triples = _trained()
    assert np.array_equal(m.triple_vectors(triples),
                          m.triple_vectors(triples, relation_info=True))
