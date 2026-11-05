# tests/test_ablation_config.py
import pytest
from config import Config, variant_config, AXES, TAGS, ALL_TAGS, artifact_path


def test_full_tag_reproduces_defaults():
    c = variant_config("full", Config())
    assert (c.ablate_query, c.qvec, c.rel_info, c.projection, c.aggregation) == (
        "full", "w2v", "on", "learned", "mean")
    assert c.kind is None and c.verbose is False


def test_each_axis_tag_sets_exactly_its_own_fields():
    base = Config()
    a = variant_config("a_cb_only", base)
    assert (a.ablate_query, a.qvec, a.rel_info, a.projection, a.aggregation) == (
        "cb_only", "w2v", "on", "learned", "mean")
    b = variant_config("b_cb_vec", base)
    assert b.qvec == "codebert" and b.ablate_query == "full"
    c = variant_config("c_no_W", base)
    assert c.projection == "none"
    d = variant_config("d_max", base)
    assert d.aggregation == "max"
    e = variant_config("e_nqr", base)
    assert e.ablate_query == "nqr"
    f = variant_config("f_nri", base)
    assert f.rel_info == "off"


def test_attn_tag_carries_its_tau():
    c = variant_config("d_attn0.001", Config())
    assert c.aggregation == "attn" and c.attn_tau == 0.001


def test_unknown_tag_is_rejected():
    with pytest.raises(ValueError, match="unknown ablation tag"):
        variant_config("d_attn", Config())          # missing the digits
    with pytest.raises(ValueError, match="unknown ablation tag"):
        variant_config("nope", Config())


def test_non_positive_attn_tau_is_rejected():
    # ``d_attn0``/``d_attn-1`` round-trip through ``:g`` and so pass the
    # round-trip check, but neither is a usable softmax temperature: τ=0 turns
    # every score into a finite 0.0 (``0/0`` guard), τ<0 inverts the weighting.
    with pytest.raises(ValueError, match="unknown ablation tag"):
        variant_config("d_attn0", Config())
    with pytest.raises(ValueError, match="unknown ablation tag"):
        variant_config("d_attn-1", Config())
    # The positive cases stay green.
    assert variant_config("d_attn0.1", Config()).attn_tau == 0.1
    assert variant_config("d_attn0.01", Config()).attn_tau == 0.01


def test_axis_map_is_consistent():
    assert set(TAGS.values()) == set(AXES)
    for tag, axis in TAGS.items():
        assert tag in AXES[axis]
    assert ALL_TAGS == [t for a in sorted(AXES) for t in AXES[a] if t != "full"]


def test_full_tag_keeps_the_unsuffixed_artifact_name(tmp_path):
    c = Config(); c.cache_dir = str(tmp_path)
    assert artifact_path(c, "metrics_aspectj.json") == \
        str(tmp_path / "metrics_aspectj.json")
    v = variant_config("d_max", c)
    assert artifact_path(v, "metrics_aspectj.json") == \
        str(tmp_path / "metrics_aspectj.d_max.json")


def test_variant_config_does_not_mutate_the_base():
    base = Config()
    variant_config("c_no_W", base)
    assert base.projection == "learned"


def test_w_train_frac_must_be_a_usable_fraction():
    # A train fraction of 0 (no training pairs) or >1 (more reports than exist)
    # is meaningless; only (0, 1] is accepted.
    for bad in (0, -0.5, 1.5):
        with pytest.raises(ValueError, match="w_train_frac"):
            Config(w_train_frac=bad)
    assert Config(w_train_frac=1.0).w_train_frac == 1.0
    assert Config(w_train_frac=0.7).w_train_frac == 0.7


def test_run_path_helpers_take_the_variant_suffix(tmp_path):
    from run import _query_path, _align_path
    base = Config(); base.cache_dir = str(tmp_path)
    var = variant_config("a_cb_only", base)
    assert _query_path(base).endswith("queries_aspectj.json")
    assert _query_path(var).endswith("queries_aspectj.a_cb_only.json")
    assert _align_path(var).endswith("alignment_aspectj.a_cb_only.npz")
