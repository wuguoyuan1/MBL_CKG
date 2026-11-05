import numpy as np
import pytest
from config import Config, variant_config, effective_dim_text
from run import projected_matrix


def test_no_projection_is_the_identity_on_the_triple_vectors():
    cfg = variant_config("c_no_W", Config())
    t = np.random.RandomState(1).randn(5, 300)
    assert np.array_equal(projected_matrix(cfg, t), t)


def test_no_projection_rejects_a_dimension_mismatch():
    # b_cb_vec changes the query dim to 768, so "no projection" is not a
    # 300-vs-300 comparison and must be refused rather than silently scored.
    cfg = variant_config("c_no_W", Config())
    cfg.qvec = "codebert"
    with pytest.raises(ValueError, match="projection"):
        projected_matrix(cfg, np.zeros((5, 300)))


def test_effective_dim_text_follows_the_query_vector_source():
    assert effective_dim_text(Config()) == 300
    cfg = Config(); cfg.qvec = "codebert"
    assert effective_dim_text(cfg) == 768
