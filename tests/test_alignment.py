import numpy as np
import torch

from alignment import CrossModalAligner, segment_mean


def test_segment_mean_matches_manual_mean():
    values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    owner = torch.tensor([0, 1, 1, 2, 2])
    assert torch.allclose(segment_mean(values, owner, 3), torch.tensor([1.0, 2.5, 4.5]))


def test_segment_mean_empty_segment_is_zero():
    values = torch.tensor([1.0, 2.0])
    owner = torch.tensor([0, 2])
    out = segment_mean(values, owner, 3)
    assert out[1].item() == 0.0 and torch.allclose(out, torch.tensor([1.0, 0.0, 2.0]))


def test_fit_with_very_uneven_positive_counts():
    # One report owns 4000 positives while the others own one each.  The old
    # implementation left-padded every report to (n_reports, max_pos, dim), which
    # at dataset scale (3752, 9761, 300) is ~44 GB and aborts the run; the flat
    # representation must give the same loss with no dense (n, max_pos, dim).
    rng = np.random.RandomState(3)
    d, n_triples = 16, 4005
    trips = rng.randn(n_triples, d).astype("float32")
    q = rng.randn(3, d).astype("float32")
    pos = [np.array([4000]), np.arange(0, 4000), np.array([4001])]
    negs = [np.arange(1, 50), np.array([4002, 4003, 4004]), np.array([4002])]
    aligner = CrossModalAligner(d, d, 0.1, 1e-2, epochs=3, neg=4, seed=42, device="cpu")
    losses = aligner.fit(q, pos, negs, trips)
    assert len(losses) == 3 and all(np.isfinite(losses))


def _data(seed=0):
    rng = np.random.RandomState(seed)
    d = 16
    # 4 reports, 12 triples; positive triple for report i is i*3; rest are negatives
    trips = rng.randn(12, d).astype("float32")
    q = trips[[0,3,6,9]] + 0.05*rng.randn(4,d)      # queries near their positives
    pos = [np.array([i*3]) for i in range(4)]
    negs = [np.array([j for j in range(12) if j != i*3]) for i in range(4)]
    return q.astype("float32"), pos, negs, trips

def test_alignment_increases_positive_similarity():
    q, pos, negs, trips = _data()
    a = CrossModalAligner(16, 16, tau=0.1, lr=1e-2, epochs=300, neg=8, seed=42, device="cpu")
    losses = a.fit(q, pos, negs, trips)
    assert losses[-1] < losses[0]
    P = a.project(trips)
    def cos(u,v): return float(u@v/(np.linalg.norm(u)*np.linalg.norm(v)+1e-9))
    for i in range(4):
        assert cos(q[i], P[i*3]) > max(cos(q[i], P[j]) for j in negs[i])

def test_save_load_roundtrip(tmp_path):
    q, pos, negs, trips = _data()
    a = CrossModalAligner(16,16,0.1,1e-2,5,4,42,"cpu"); a.fit(q,pos,negs,trips)
    p=str(tmp_path/"w.npz"); a.save(p)
    b = CrossModalAligner.load(p,"cpu")
    assert np.allclose(a.project(trips), b.project(trips), atol=1e-5)
