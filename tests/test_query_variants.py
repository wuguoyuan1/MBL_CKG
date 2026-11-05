# tests/test_query_variants.py
import numpy as np
import pytest
from config import Config, variant_config
from query_reformulator import QueryReformulator


class _PanicScorer:
    """CodeBERT stub that fails the test if it is ever asked to score."""
    available = True

    def __init__(self):
        self.calls = []

    def score(self, context, candidates):
        # Record before raising: ``reformulate`` swallows scoring exceptions
        # (its degrade-gracefully contract), so the raise alone would not make
        # an unwanted call detectable.
        self.calls.append(list(candidates))
        raise AssertionError("CodeBERT must not be used by this variant")


class _ConstScorer:
    """CodeBERT stub scoring every candidate a fixed 0.5."""
    available = True

    def __init__(self):
        self.seen = None

    def score(self, context, candidates):
        self.seen = list(candidates)
        return [0.5] * len(candidates)

    def encode_text(self, text):
        return np.full(4, 0.25)


class _KV:
    """Every token is known; its vector is ones(4)."""
    def __contains__(self, t):
        return True

    def __getitem__(self, t):
        return np.ones(4)


class W2V:
    vector_size = 4

    def __init__(self):
        self.wv = _KV()


REPORT = {"summary": "CLabel disappears",
          "description": "CLabel.java:45 label.setAlignment(SWT.CENTER)"}


def test_rule_only_never_calls_codebert():
    cfg = variant_config("a_rule_only", Config())
    r = QueryReformulator(cfg, W2V(), codebert_scorer=_PanicScorer())
    out = r.reformulate(REPORT)
    assert r.codebert_scorer.calls == []          # never asked to score
    assert "clabel" in dict(out["terms"])          # terms are lower-cased


def test_rule_only_uses_the_bare_kind_weights():
    # No CodeBERT, so a "class" candidate weighs exactly KIND_WEIGHTS["class"] = 2.0.
    cfg = variant_config("a_rule_only", Config())
    r = QueryReformulator(cfg, W2V(), codebert_scorer=None)
    assert r.term_weights(REPORT, [("CLabel", "class")], {}) == {"CLabel": 2.0}


def test_cb_only_uses_all_identifiers_and_only_codebert_weights():
    cfg = variant_config("a_cb_only", Config())
    scorer = _ConstScorer()
    r = QueryReformulator(cfg, W2V(), codebert_scorer=scorer)
    out = r.reformulate(REPORT)
    assert "clabel" in scorer.seen and "disappears" in scorer.seen
    # no kind weighting: every candidate weighs 1.0 * (1 + 0.5) = 1.5
    assert r.term_weights(REPORT, [("clabel", "variable")], {"clabel": 0.5}) == \
        {"clabel": 1.5}
    terms = dict(out["terms"])
    assert terms["clabel"] == pytest.approx(1.5)


def test_cb_only_without_identifiers_falls_back_to_the_whole_text_vector():
    cfg = variant_config("a_cb_only", Config())
    r = QueryReformulator(cfg, W2V(), codebert_scorer=None)
    # Under cb_only the ONLY candidate source is report tokens, so a report that
    # has no usable token at all (only stopwords and digits) has no candidates.
    # It must still query through the existing whole-text fallback, which
    # averages every token of the report -- not through an empty term list.
    out = r.reformulate({"summary": "the and of 42", "description": ""})
    assert out["terms"] == []
    assert out["vector"].shape == (4,) and np.any(out["vector"] != 0)


def test_cb_only_on_non_ascii_text_is_no_worse_than_the_default_path():
    # _TOKEN_RE matches no token in this text, so BOTH the default path and
    # cb_only fall back to the same whole-text vector: substituting tokens for
    # the rule candidate set must not introduce a new degeneracy here.
    report = {"summary": "菜单一直显示在最上层", "description": ""}
    variant = QueryReformulator(variant_config("a_cb_only", Config()), W2V(),
                                codebert_scorer=None).reformulate(report)
    default = QueryReformulator(Config(), W2V(),
                                codebert_scorer=None).reformulate(report)
    assert np.array_equal(variant["vector"], default["vector"])


def test_nqr_is_the_unweighted_mean_of_known_report_tokens():
    cfg = variant_config("e_nqr", Config())
    r = QueryReformulator(cfg, W2V(), codebert_scorer=_PanicScorer())
    out = r.reformulate(REPORT)
    # no reformulation, so no candidate terms and no CodeBERT call
    assert out["terms"] == []
    # W2V returns ones(4) for every known token -> an unweighted mean of ones
    assert out["vector"].shape == (4,)
    assert np.allclose(out["vector"], 1.0)


def test_nqr_is_zero_free_when_no_token_is_known():
    class _NoneKV:
        def __contains__(self, t): return False
        def __getitem__(self, t): raise KeyError(t)
    class _NoneW2V:
        vector_size = 4
        def __init__(self): self.wv = _NoneKV()
    cfg = variant_config("e_nqr", Config())
    r = QueryReformulator(cfg, _NoneW2V(), codebert_scorer=None)
    out = r.reformulate(REPORT)
    assert out["vector"].shape == (4,) and not np.any(out["vector"])
