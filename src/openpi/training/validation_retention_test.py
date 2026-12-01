import json

import pytest

from openpi.training import validation_retention as retention
from openpi.training.validation import EvaluationHistory


def write_weights(directory):
    (directory / "params").mkdir()
    (directory / "assets").mkdir()


def winners(store):
    return {key: step for _, step, slots in retention.retained_archives(store.root) for key in slots}


def test_raw_best_matches_the_chart_metric_at_an_off_cadence_step(tmp_path):
    store = retention.ValidationRetention(tmp_path, 3)
    history = EvaluationHistory(tmp_path / "monitoring", {}, start_step=0, resume=False)
    # 14000 has the smallest ratio but the raw held-out loss turns up.
    for step, val, train, should_save in (
        (10000, .8, .4, True), (13000, .6, .2, True), (14000, .9, .8, False), (15000, .6, .5, False),
    ):
        saved = store.consider(step, val_loss=val, save=write_weights)
        assert saved is should_save
        record = history.append(step, train, val, train_stderr=0., val_stderr=0., seconds=0., checkpoint_saved=saved)
        assert winners(store)["val_loss"] == record["best_validation_step"]
    assert winners(store) == {"val_loss": 13000}

    def unexpected(_):
        pytest.fail("Non-improving or tied metrics must not save weights")

    assert not store.consider(16000, val_loss=float("nan"), save=unexpected)
    assert len([p for p in store.root.iterdir() if p.is_dir()]) == 1


def test_failed_write_does_not_publish_or_remove_existing_weights(tmp_path):
    store = retention.ValidationRetention(tmp_path, 5)
    store.consider(10, val_loss=0.6, save=write_weights)
    index_before = store.index.read_bytes()

    def fail(directory):
        (directory / "params").mkdir()
        assert winners(store) == {"val_loss": 10}
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        store.consider(20, val_loss=0.5, save=fail)
    assert store.index.read_bytes() == index_before
    assert len([p for p in store.root.iterdir() if p.is_dir()]) == 1


def test_resume_uses_persisted_best_and_preserves_unknown_files(tmp_path):
    store = retention.ValidationRetention(tmp_path, 4)
    store.consider(10, val_loss=0.6, save=write_weights)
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
    assert not resumed.consider(11, val_loss=0.7, save=lambda _: pytest.fail("Should not save"))
    assert winners(resumed) == {"val_loss": 10}


def test_resume_of_v1_retains_the_historical_ratio_archive_without_updating_it(tmp_path):
    store = retention.ValidationRetention(tmp_path, 3)
    store.consider(10, val_loss=0.6, save=write_weights)
    state = store.state
    state["version"] = 1
    state["winners"]["val_train_ratio"] = {**state["winners"]["val_loss"], "val_train_ratio": 1.5}
    store.index.write_text(json.dumps(state), encoding="utf-8")
    original = retention.retained_archives(store.root)[0][0]
    resumed = retention.ValidationRetention(tmp_path, 3)
    assert resumed.consider(20, val_loss=0.5, save=write_weights)
    assert winners(resumed) == {"val_loss": 20, "val_train_ratio": 10}
    assert original.is_dir()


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
