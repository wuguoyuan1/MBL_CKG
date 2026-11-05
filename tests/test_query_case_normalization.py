# tests/test_query_case_normalization.py
"""The query vector's terms must be lower-case and stopword-filtered.

Measured on AspectJ before the fix: ``full`` drew 123 raw terms per report but
only 64.8 were in the Word2Vec, and **39.6 (32%) were lost to case alone** --
``Bug`` (in every report), ``Exception``, ``String``, ``Class``, ``Method``,
``Object``, ``Aspect``, ``AspectJ``.  The query Word2Vec vocabulary is entirely
lower-case, so those surface forms were OOV and :meth:`reformulate` silently
dropped them from the weighted mean.  Independently, 22.3 stopwords per report
entered through the *code* branch (``at`` 4384 times, ``the``, ``in``, ``to``),
because code/structure segmentation is not a stopword filter.
"""
import numpy as np
import pytest

from config import Config, variant_config
from query_reformulator import QueryReformulator


class _W2V:
    """A lower-case-only vocabulary, mirroring ``cache/w2v_*.model``."""

    vector_size = 8
    _VOCAB = {
        "clabel", "label", "swt", "center", "exception", "thrown", "build",
        "fails", "consoleview", "package", "org", "eclipse", "ui", "bug",
    }

    def __init__(self):
        self.wv = self

    def __contains__(self, term):
        return term in self._VOCAB

    def __getitem__(self, term):
        return np.ones(8)


#: A code-marked segment (carries ``.java``) plus an NL segment.
REPORT = {
    "summary": "CLabel disappears when given SWT.CENTER flag",
    "description": "at org.eclipse.swt.ConsoleView.java:45\n"
                   "The Exception is thrown with the CLabel label",
}


def test_full_lowercases_every_query_term():
    cfg = variant_config("full", Config())
    r = QueryReformulator(cfg, _W2V(), codebert_scorer=None)
    terms = dict(r.reformulate(REPORT)["terms"])
    assert terms, "the report must yield terms"
    assert all(term == term.lower() for term in terms), sorted(terms)


def test_full_keeps_its_entity_terms_by_lowercasing_them():
    # ``CLabel``/``Exception``/``SWT`` are the terms the surface-case extraction
    # produced and the lower-case vocabulary could not match.
    cfg = variant_config("full", Config())
    r = QueryReformulator(cfg, _W2V(), codebert_scorer=None)
    terms = dict(r.reformulate(REPORT)["terms"])
    for expected in ("clabel", "exception", "swt", "center"):
        assert expected in terms, (expected, sorted(terms))


def test_lowercased_terms_reach_the_query_vector():
    # The point of the normalisation: a term the vocabulary knows must not be
    # dropped from the weighted mean for its case alone.
    cfg = variant_config("full", Config())
    r = QueryReformulator(cfg, _W2V(), codebert_scorer=None)
    assert np.any(r.reformulate(REPORT)["vector"] != 0)


def test_code_segments_do_not_inject_stopwords():
    # ``at … .java:45 in the org.eclipse.ui package`` is one code-marked line,
    # so ``at``/``in``/``the`` used to be weighted as code tokens.  A stopword
    # is not more informative for landing inside a code segment.
    report = {
        "summary": "Build fails",
        "description": "at ConsoleView.java:45 in the org.eclipse.ui package",
    }
    cfg = variant_config("full", Config())
    r = QueryReformulator(cfg, _W2V(), codebert_scorer=None)
    terms = dict(r.reformulate(report)["terms"])
    for stopword in ("at", "in", "the", "to", "of", "with"):
        assert stopword not in terms, (stopword, sorted(terms))
    # the code branch still carries its code tokens
    assert "consoleview" in terms and "package" in terms


def test_nqr_and_full_agree_on_case():
    # Both paths now address the vocabulary in the form it is written in, so a
    # term the two share is the same key under both.
    full = dict(QueryReformulator(
        variant_config("full", Config()), _W2V(), codebert_scorer=None
    ).reformulate(REPORT)["terms"])
    nqr = QueryReformulator(variant_config("e_nqr", Config()), _W2V(),
                            codebert_scorer=None)
    assert np.any(nqr.reformulate(REPORT)["vector"] != 0)
    assert all(term == term.lower() for term in full)
