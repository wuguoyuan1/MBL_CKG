import numpy as np
import pytest
from config import Config
from query_reformulator import split_identifier, segment_report, QueryReformulator

class _FakeKV:
    def __contains__(self, t): return True
    def __getitem__(self, t):
        rng = np.random.RandomState(abs(hash(t)) % (2**31)); return rng.randn(8)

class FakeW2V:
    vector_size = 8
    def __init__(self): self.wv = _FakeKV()

# --- fakes for the CodeBERT split-tokenization contract -----------------------

class _FakeTensor:
    """Minimal ndarray-backed tensor for the stubbed CodeBERT scorer."""
    def __init__(self, arr): self.a = np.asarray(arr, dtype=float)
    @property
    def shape(self): return self.a.shape
    def __getitem__(self, key): return _FakeTensor(self.a[key])
    def unsqueeze(self, dim): return _FakeTensor(np.expand_dims(self.a, dim))
    def expand_as(self, other): return _FakeTensor(np.broadcast_to(self.a, other.shape))
    def to(self, device): return self
    def detach(self): return self
    def cpu(self): return self
    def tolist(self): return self.a.tolist()

class _FakeTorch:
    @staticmethod
    def cat(tensors, dim=0):
        return _FakeTensor(np.concatenate([t.a for t in tensors], axis=dim))
    class _NoGrad:
        def __enter__(self): return self
        def __exit__(self, *exc): return False
    no_grad = _NoGrad
    class nn:
        class functional:
            @staticmethod
            def cosine_similarity(a, b, dim=-1):
                a, b = a.a, b.a
                num = (a * b).sum(axis=dim)
                den = np.linalg.norm(a, axis=dim) * np.linalg.norm(b, axis=dim)
                return _FakeTensor(num / den)

class _FakeTokenizer:
    """Records every call; encodes a text to a token id (``CTX`` -> 0)."""
    def __init__(self): self.calls = []
    @staticmethod
    def _id(text):
        # "CTX" -> 0 (checked first, since int("TX") would raise)
        if text == "CTX":
            return 0
        return int(text[1:])
    def __call__(self, texts, padding, truncation, max_length, return_tensors):
        if isinstance(texts, str):
            texts = [texts]
        self.calls.append({"texts": list(texts), "max_length": max_length})
        ids = np.array([[self._id(t)] for t in texts], dtype=float)
        return {"input_ids": _FakeTensor(ids)}

class _FakeModel:
    """CLS embedding of a sequence with id ``j`` is ``[cos(0.1j), sin(0.1j)]``."""
    def __init__(self): self.calls = 0
    def __call__(self, input_ids):
        self.calls += 1
        ids = input_ids.a[:, 0]
        rows = np.stack([np.cos(0.1 * ids), np.sin(0.1 * ids)], axis=-1)
        return type("Out", (), {"last_hidden_state": _FakeTensor(rows[:, None, :])})

def _stub_scorer():
    from query_reformulator import CodeBertScorer
    s = CodeBertScorer("no/such-model", "cpu")
    s.tokenizer = _FakeTokenizer()
    s.model = _FakeModel()
    s._torch = _FakeTorch
    s.device = "cpu"
    s.available = True
    return s

def test_score_tokenizes_context_and_candidates_separately():
    from query_reformulator import _CONTEXT_MAX_LENGTH, _CANDIDATE_MAX_LENGTH
    s = _stub_scorer()
    cands = ["c1", "c2", "c3"]
    out = s.score("CTX", cands)

    # exactly two tokenize calls: one context, one candidate batch
    assert len(s.tokenizer.calls) == 2
    ctx_call, cand_call = s.tokenizer.calls
    assert ctx_call["texts"] == ["CTX"]
    assert ctx_call["max_length"] == _CONTEXT_MAX_LENGTH
    assert cand_call["texts"] == cands
    # candidates must NOT be padded to the context's length
    assert cand_call["max_length"] != _CONTEXT_MAX_LENGTH
    assert cand_call["max_length"] == _CANDIDATE_MAX_LENGTH
    assert cand_call["max_length"] < _CONTEXT_MAX_LENGTH

def test_score_preserves_candidate_count_and_order():
    np.random.seed(0)
    s = _stub_scorer()
    cands = [f"c{i}" for i in range(1, 6)]
    out = s.score("CTX", cands)
    # one value per candidate, in candidate order: sim = cos(0.1 * id)
    assert len(out) == len(cands)
    expected = [float(np.cos(0.1 * i)) for i in range(1, 6)]
    assert out == pytest.approx(expected, abs=1e-6)
    # strictly decreasing -> order was not shuffled/reversed
    assert all(a > b for a, b in zip(out, out[1:]))

def test_score_empty_candidates_is_empty_and_does_not_tokenize():
    s = _stub_scorer()
    assert s.score("CTX", []) == []
    assert s.tokenizer.calls == []

class _SelectiveKV:
    """Only a fixed set of tokens is "known"; everything else is absent."""
    def __init__(self, known): self._known = set(known)
    def __contains__(self, t): return t in self._known
    def __getitem__(self, t):
        if t not in self._known: raise KeyError(t)
        rng = np.random.RandomState(abs(hash(t)) % (2**31)); return rng.randn(8)

class SelectiveW2V:
    vector_size = 8
    def __init__(self, known): self.wv = _SelectiveKV(known)

def test_split_identifier():
    assert split_identifier("ConsoleView") == ["ConsoleView","Console","View"]
    assert split_identifier("serial_version_uid") == ["serial_version_uid","serial","version","uid"]
    assert "ConsoleView" in split_identifier("org.eclipse.ui.ConsoleView")

def test_segment_stack():
    seg = segment_report("crash at a.b.C.m(ConsoleView.java:458) then done")
    assert ("ConsoleView.java", 458) in seg["stack"]

def test_segment_report_no_redos_on_long_dotted_run():
    import time
    text = "a." * 2000
    start = time.perf_counter()
    seg = segment_report(text)
    elapsed = time.perf_counter() - start
    assert seg["stack"] == []
    assert elapsed < 2.0, f"segment_report took {elapsed:.2f}s (ReDoS?)"

def test_reformulate_terms_and_vector():
    r = QueryReformulator(Config(), FakeW2V(), codebert_scorer=None)
    out = r.reformulate({"summary":"CLabel disappears",
                         "description":"CLabel.java:45 label.setAlignment(SWT.CENTER)"})
    terms = dict(out["terms"])
    # Terms are lower-cased before they are weighted: the query Word2Vec
    # vocabulary is entirely lower-case, so a surface-cased part is OOV and
    # would be dropped from the weighted mean (see
    # tests/test_query_case_normalization.py).
    assert "clabel" in terms or "clabel.java" in terms
    assert out["vector"].shape == (8,)

def test_empty_candidates_falls_back_to_whole_text():
    r = QueryReformulator(Config(), FakeW2V(), codebert_scorer=None)
    out = r.reformulate({"summary":"the console remains on top","description":""})
    assert out["vector"].shape == (8,)
    assert np.any(out["vector"] != 0)

def test_fallback_is_nonzero_only_for_known_tokens():
    # No candidate entity here, and only "console" has a vector: the
    # whole-text fallback must average the known tokens, not return zeros.
    r = QueryReformulator(Config(), SelectiveW2V({"console"}), codebert_scorer=None)
    out = r.reformulate({"summary":"the console remains on top","description":""})
    assert out["vector"].shape == (8,)
    assert np.any(out["vector"] != 0)

def test_fallback_is_zero_when_no_token_is_known():
    r = QueryReformulator(Config(), SelectiveW2V(set()), codebert_scorer=None)
    out = r.reformulate({"summary":"the console remains on top","description":""})
    assert out["vector"].shape == (8,)
    assert not np.any(out["vector"])

@pytest.mark.slow
def test_codebert_scorer_degrades_when_unavailable():
    from query_reformulator import CodeBertScorer
    s = CodeBertScorer("no/such-model", "cpu")
    assert s.score("ctx", ["a","b"]) == [0.0, 0.0]
