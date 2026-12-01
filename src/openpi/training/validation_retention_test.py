import json

import pytest

from openpi.training import validation_retention as retention


def write_weights(directory):
    (directory / "params").mkdir()
    (directory / "assets").mkdir()


def winners(store):
    return {key: step for _, step, slots in retention.retained_archives(store.root) for key in slots}


def test_off_cadence_best_two_distinct_metrics_with_shared_and_replaced_snapshots(tmp_path):
    store = retention.ValidationRetention(tmp_path, 3)
    # Each metric may win at a different non-periodic step. Lowest ratio ≠ lowest gap or loss.
    assert store.consider(1000, val_loss=0.8, train_loss=0.4, save=write_weights) == ("val_loss", "val_train_ratio")
    assert len(retention.retained_archives(store.root)) == 1
    assert store.consider(2000, val_loss=0.6, train_loss=0.2, save=write_weights) == ("val_loss",)
    assert store.consider(3000, val_loss=0.9, train_loss=0.6, save=write_weights) == ("val_train_ratio",)
    assert winners(store) == {"val_loss": 2000, "val_train_ratio": 3000}
    assert len([p for p in store.root.iterdir() if p.is_dir()]) == 2

    def unexpected(_):
        pytest.fail("Non-improving or tied metrics must not save weights")

    assert not store.consider(4000, val_loss=0.6, train_loss=0.3, save=unexpected)
    assert not store.consider(5000, val_loss=float("nan"), train_loss=1.0, save=unexpected)
    assert store.consider(6000, val_loss=0.5, train_loss=0.0, save=write_weights) == ("val_loss",)
    assert winners(store) == {"val_loss": 6000, "val_train_ratio": 3000}
    assert store.consider(7000, val_loss=0.4, train_loss=0.4, save=write_weights) == ("val_loss", "val_train_ratio")
    assert len([p for p in store.root.iterdir() if p.is_dir()]) == 1


def test_failed_write_does_not_publish_or_remove_existing_weights(tmp_path):
    store = retention.ValidationRetention(tmp_path, 5)
    store.consider(10, val_loss=0.6, train_loss=0.4, save=write_weights)
    index_before = store.index.read_bytes()

    def fail(directory):
        (directory / "params").mkdir()
        assert winners(store) == {"val_loss": 10, "val_train_ratio": 10}
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        store.consider(20, val_loss=0.5, train_loss=0.4, save=fail)
    assert store.index.read_bytes() == index_before
    assert len([p for p in store.root.iterdir() if p.is_dir()]) == 1


def test_resume_uses_persisted_best_and_preserves_unknown_files(tmp_path):
    store = retention.ValidationRetention(tmp_path, 4)
    store.consider(10, val_loss=0.6, train_loss=0.4, save=write_weights)
    unowned = store.root / ("20-" + "c" * 32)
    unowned.mkdir()
    orphan_name = "21-" + "a" * 32
    orphan = store.root / f".{orphan_name}.partial"
    orphan.mkdir()
    (orphan / "validation_best.json").write_text(
        json.dumps({"owner": str(store.root), "record": {"archive": orphan_name}}), encoding="utf-8")
    resumed = retention.ValidationRetention(tmp_path, 4)
    assert unowned.is_dir()
    assert not orphan.exists()
    assert not resumed.consider(11, val_loss=0.7, train_loss=0.3, save=lambda _: pytest.fail("Should not save"))
    assert winners(resumed) == {"val_loss": 10, "val_train_ratio": 10}


def test_policy_does_not_change_existing_legacy_runs_on_resume(tmp_path):
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    settings = {"limit": 3, "validation": True, "suite": False}
    assert retention.retention_limit(legacy, resume=True, **settings) is None
    fresh = tmp_path / "new"
    assert retention.retention_limit(fresh, resume=False, **settings) == 3
    assert retention.retention_limit(fresh, resume=False, **{**settings, "suite": True}) is None
    assert retention.retention_limit(fresh, resume=False, **{**settings, "validation": False}) is None
    with pytest.raises(ValueError, match=">= 3"):
        retention.retention_limit(fresh, resume=False, **{**settings, "limit": 2})
    fresh.mkdir()
    retention.ValidationRetention(fresh, 3)
    assert retention.retention_limit(fresh, resume=True, **settings) == 3
    for changed in ({"limit": 4}, {"suite": True}, {"validation": False}):
        with pytest.raises(ValueError, match="original validation setup"):
            retention.retention_limit(fresh, resume=True, **{**settings, **changed})
