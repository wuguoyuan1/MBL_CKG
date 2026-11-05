from config import CONFIG, Config, cache_path, default_snapshot


def test_defaults():
    c = Config()
    assert c.dim == 300 and c.seed == 42
    assert c.snapshot_commit == "7d8b14cc98a2f377c83156f099598623f4623a49"
    assert (c.agg_direct, c.agg_class, c.agg_package) == (1.0, 0.0, 0.0)
    assert c.restrict_candidates is True


def test_snapshot_commit_follows_dataset():
    # Each dataset has its own frozen snapshot; an explicit value wins over it.
    assert Config("SWT").snapshot_commit == default_snapshot("SWT")
    assert Config("SWT").snapshot_commit != Config().snapshot_commit
    assert Config("Eclipse_Platform_UI").snapshot_commit == default_snapshot(
        "Eclipse_Platform_UI"
    )
    override = Config("SWT", snapshot_commit="deadbeef")
    assert override.snapshot_commit == "deadbeef"


def test_cache_path():
    assert cache_path(CONFIG, "kg_aspectj.json").endswith("kg_aspectj.json")
