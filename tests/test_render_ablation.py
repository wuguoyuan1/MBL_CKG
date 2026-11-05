# tests/test_render_ablation.py
"""Renderer tests plus the axis-B query-vector producer's own tests.

The producer tests use a stub scorer: the real CodeBERT weights are never
required and no network access happens here.
"""
import numpy as np
import pytest

SUMMARY = {"dataset": "AspectJ", "restrict_candidates": True, "variants": {
    "full": {"axis": "A", "Top1": 0.1875, "MAP": 0.1800, "MRR": 0.2991, "n": 544},
    "a_cb_only": {"axis": "A", "Top1": 0.0900, "MAP": 0.0700, "MRR": 0.1200, "n": 544},
}}


def test_render_lists_every_variant_with_its_axis():
    from render_ablation import render
    out = render({"AspectJ": SUMMARY})
    assert "| variant | axis |" in out
    assert "a_cb_only" in out and "0.0700" in out


def test_render_puts_the_full_baseline_row_first():
    from render_ablation import render
    # The reviewer's reproduction: the baseline used to fall into the catch-all
    # ``others`` bucket (``ALL_TAGS`` excludes ``full``) and render last.
    summary = {"dataset": "AspectJ", "variants": {
        "a_rule_only": {"axis": "A", "MAP": 0.17},
        "d_max": {"axis": "D", "MAP": 0.18},
        "f_nri": {"axis": "F", "MAP": 0.16},
        "d_attn0.1": {"axis": "D", "MAP": 0.19},
        "full": {"axis": "A", "MAP": 0.18},
    }}
    out = render({"AspectJ": summary})
    lines = [line for line in out.splitlines() if line.startswith("| ")]
    # Row 0 is the header, row 1 the alignment rule; ``full`` is the first data
    # row, before every variant it baselines.
    assert lines[0].startswith("| variant |")
    assert lines[1].startswith("| --- ")
    assert lines[2].startswith("| full |")
    assert out.index("| full |") < out.index("| a_rule_only |")


def test_render_without_a_full_row_still_renders_the_variants():
    from render_ablation import render
    out = render({"AspectJ": {"dataset": "AspectJ", "variants": {
        "d_max": {"axis": "D", "MAP": 0.18},
    }}})
    assert "| d_max |" in out


def test_tau_curve_is_ordered_by_tau():
    from render_ablation import render_tau_curve
    curves = {1.0: {"MAP": 0.17}, 0.01: {"MAP": 0.19}, 0.1: {"MAP": 0.18}}
    out = render_tau_curve({"AspectJ": curves})
    # R23: compare *delimited* tau cells, not raw substrings.  A bare
    # ``out.index("0.1")`` can match inside a metric cell (``0.1900`` contains
    # ``0.1``), so it would pass even on rows that are not ordered by tau.
    assert out.index("| 0.01 |") < out.index("| 0.1 |") < out.index("| 1 |")


def test_tau_curve_renderer_is_pure_string_building():
    # render/render_tau_curve must not touch the filesystem at all.
    from render_ablation import render, render_tau_curve
    assert isinstance(render({"AspectJ": SUMMARY}), str)
    assert isinstance(render_tau_curve({"AspectJ": {0.1: {"MAP": 0.18}}}), str)


# --------------------------------------------------------------------------- #
# one output file per protocol
# --------------------------------------------------------------------------- #

def _write_summary(directory, dataset, tag):
    import json
    import os
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"ablation_{dataset.lower()}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"dataset": dataset, "variants": {
            tag: {"axis": "A", "Top1": 0.1, "n": 3},
        }}, handle)
    return path


def test_summaries_are_grouped_by_protocol(tmp_path):
    from render_ablation import summaries_by_protocol
    _write_summary(str(tmp_path), "AspectJ", "a_cb_only")
    _write_summary(tmp_path / "h0.7", "AspectJ", "g_heldout")
    # a non-protocol subdirectory is infra, not a protocol
    _write_summary(tmp_path / "repos", "AspectJ", "ignored")

    protocols = summaries_by_protocol(str(tmp_path))
    assert set(protocols) == {"default", "h0.7"}
    assert set(protocols["default"]) == {"AspectJ"}
    assert "g_heldout" not in protocols["default"]["AspectJ"]["variants"]
    assert "g_heldout" in protocols["h0.7"]["AspectJ"]["variants"]


def test_each_protocol_writes_its_own_file():
    from render_ablation import output_path
    assert output_path("default").replace("\\", "/") == "docs/ablation-tables.md"
    assert output_path("h0.7").replace("\\", "/") == \
        "docs/ablation-tables-h0.7.md"


def test_main_renders_both_protocols_without_touching_each_other(tmp_path, monkeypatch):
    import render_ablation
    cache = tmp_path / "cache"
    _write_summary(str(cache), "AspectJ", "a_cb_only")
    _write_summary(cache / "h0.7", "AspectJ", "g_heldout")
    monkeypatch.setattr(render_ablation, "CACHE_DIR", str(cache))
    monkeypatch.setattr(render_ablation, "OUTPUT_PATH",
                        str(tmp_path / "docs" / "ablation-tables.md"))

    assert render_ablation.main() == 0
    default = (tmp_path / "docs" / "ablation-tables.md").read_text(encoding="utf-8")
    held_out = (tmp_path / "docs" / "ablation-tables-h0.7.md").read_text(encoding="utf-8")
    assert "a_cb_only" in default and "g_heldout" not in default
    assert "g_heldout" in held_out and "a_cb_only" not in held_out


def test_main_renders_a_held_out_only_cache(tmp_path, monkeypatch):
    # Regression: the loop used to index ``protocols["default"]`` unconditionally,
    # so a cache holding only ``h0.7/`` -- which is what the ablation produces when
    # it is run exclusively under ``--w-train-frac`` -- died with KeyError before
    # writing anything.  No ``cache/ablation_*.json`` at the root means simply no
    # default table, not a crash.
    import render_ablation
    cache = tmp_path / "cache"
    _write_summary(cache / "h0.7", "AspectJ", "g_heldout")
    monkeypatch.setattr(render_ablation, "CACHE_DIR", str(cache))
    monkeypatch.setattr(render_ablation, "OUTPUT_PATH",
                        str(tmp_path / "docs" / "ablation-tables.md"))

    assert render_ablation.main() == 0
    held_out = (tmp_path / "docs" / "ablation-tables-h0.7.md").read_text(encoding="utf-8")
    assert "g_heldout" in held_out
    # And nothing invented a default table out of the held-out rows.
    assert not (tmp_path / "docs" / "ablation-tables.md").exists()


# --------------------------------------------------------------------------- #
# Axis B: the CodeBERT query-vector producer (ruling R22)
# --------------------------------------------------------------------------- #

class _StubScorer:
    """Stub CodeBERT scorer recording how its public encoder is called."""

    def __init__(self, available: bool = True, dim: int = 768):
        self.available = available
        self.dim = dim
        self.calls = 0
        self.batch_sizes: list[int] = []
        self.texts: list[str] = []

    def encode_text(self, text):
        texts = [text] if isinstance(text, str) else list(text)
        self.calls += 1
        self.batch_sizes.append(len(texts))
        self.texts.extend(texts)
        return np.zeros((len(texts), self.dim), dtype=np.float64)


def test_codebert_query_vectors_raises_when_the_scorer_is_unavailable():
    from run import _codebert_query_vectors
    scorer = _StubScorer(available=False)
    with pytest.raises(RuntimeError):
        _codebert_query_vectors(scorer, ["r1", "r2", "r3"])
    # The complaint must fire *before* any encoding work (and so before any
    # query file could be written with a Word2Vec fallback vector).
    assert scorer.calls == 0


def test_codebert_query_vectors_batches_every_text_in_one_call():
    from run import _codebert_query_vectors
    scorer = _StubScorer()
    texts = ["r1", "r2", "r3", "r4"]
    vectors = _codebert_query_vectors(scorer, texts)
    assert scorer.calls == 1                 # one batched forward pass
    assert scorer.batch_sizes == [4]
    assert vectors.shape == (4, 768)
    assert vectors.dtype == np.float64


def test_codebert_query_vectors_chunks_what_would_not_fit_in_one_forward():
    """A whole dataset must never reach the encoder as a single padded batch.

    ``padding=True`` pads every member to the batch's longest text, so one batch
    over Eclipse_Platform_UI's 6495 reports costs 6495 x 256 x 3072 x 4 bytes
    (~19 GiB) in the feed-forward intermediate alone, against 16 GiB of RAM:
    the run died in ``alloc_cpu.cpp``.  The texts are still handed to the public
    encoder in as few calls as the cap allows, and come back in input order.
    """
    from run import _ENCODE_BATCH_SIZE, _codebert_query_vectors
    scorer = _StubScorer()
    texts = [f"r{i}" for i in range(_ENCODE_BATCH_SIZE * 2 + 3)]
    vectors = _codebert_query_vectors(scorer, texts)
    assert scorer.batch_sizes == [_ENCODE_BATCH_SIZE, _ENCODE_BATCH_SIZE, 3]
    assert max(scorer.batch_sizes) <= _ENCODE_BATCH_SIZE
    assert scorer.texts == texts             # order preserved across chunks
    assert vectors.shape == (len(texts), 768)


def test_the_encode_batch_cap_fits_the_feed_forward_intermediate_in_ram():
    """The cap must be small enough for the padded batch it permits.

    ``_CONTEXT_MAX_LENGTH`` tokens of RoBERTa's 3072-wide feed-forward
    intermediate, times the batch cap, is the largest single allocation the
    encode makes.  It has to leave room for the rest of the run.
    """
    from run import _ENCODE_BATCH_SIZE
    from query_reformulator import _CONTEXT_MAX_LENGTH
    intermediate_gib = (_ENCODE_BATCH_SIZE * _CONTEXT_MAX_LENGTH * 3072 * 4) / 2**30
    assert intermediate_gib < 1.5


def test_encode_text_is_a_public_method_on_the_scorer():
    from query_reformulator import CodeBertScorer
    assert callable(getattr(CodeBertScorer, "encode_text", None))
