# tests/test_ablation_regression.py
"""The hard gate: the default path must not move."""
import json
import os

import pytest

from config import Config, cache_path


@pytest.mark.parametrize("dataset", ["AspectJ", "SWT", "Eclipse_Platform_UI"])
def test_default_config_reproduces_the_cached_metrics(dataset):
    from run import stage_eval

    path = cache_path(Config(dataset=dataset), f"metrics_{dataset.lower()}.json")
    # R16: ``stage_eval`` rewrites ``path`` as a side effect, so grading against
    # the live file would let a regression destroy its own reference.  Snapshot
    # first: prefer the ``.bak`` copy next to it, else the live file.
    reference = path + ".bak" if os.path.exists(path + ".bak") else path
    if not os.path.exists(reference):
        pytest.skip(f"no cached metrics for {dataset}")
    with open(reference, encoding="utf-8") as handle:
        expected = json.load(handle)

    got = stage_eval(Config(dataset=dataset))
    for key in ("Top1", "Top5", "Top10", "MAP", "MRR", "n"):
        assert got[key] == expected[key], f"{dataset} {key} moved"
