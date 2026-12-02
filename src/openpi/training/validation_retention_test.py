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


def test_fixed_snapshot_is_saved_even_off_cadence_or_at_resume_start():
    pin = retention.PINNED_STEP
    assert pin == 15000
    options = dict(start_step=pin, final_step=31000, interval=10000, pinned_step=pin)
    assert retention.should_save_full_checkpoint(pin, **options)
    assert retention.should_save_full_checkpoint(20000, **options)
    assert retention.should_save_full_checkpoint(31000, **options)
    assert not retention.should_save_full_checkpoint(30001, **options)
    assert not retention.should_save_full_checkpoint(pin, **{**options, "pinned_step": None})


def test_pin_adds_only_to_the_raw_validation_policy_not_old_ratio_runs(tmp_path):
    store = retention.ValidationRetention(tmp_path, 3)
    assert retention.pinned_checkpoint_step(tmp_path, resume=False) == 15000
    assert retention.pinned_checkpoint_step(tmp_path, resume=True) == 15000
    store.index.write_text(json.dumps({**store.state, "version": 1}), encoding="utf-8")
    assert retention.pinned_checkpoint_step(tmp_path, resume=True) is None
    assert retention.pinned_checkpoint_step(tmp_path, resume=False) == 15000


def test_deferred_saves_the_exact_minimum_once_per_save_window(tmp_path):
    store = retention.ValidationRetention(tmp_path, 3)
    buffered = retention.DeferredValidationRetention(store)
    writes = []

    def save(step, directory):
        writes.append(step)
        write_weights(directory)

    def offer(step, loss):
        def capture():
            return lambda directory: save(step, directory)

        return buffered.consider(
            step, val_loss=loss, capture=capture,
            save_now=lambda _: pytest.fail("Unexpected synchronous save"),
        )

    assert offer(11000, 0.6) == "buffered"
    assert offer(12000, 0.5) == "buffered"
    assert offer(13000, 0.4) == "buffered"
    assert offer(14000, 0.45) is None
    assert offer(15000, 0.4) is None
    assert writes == [] and winners(store) == {}
    assert buffered.flush() == 13000
    assert buffered.flush() is None
    assert writes == [13000] and winners(store) == {"val_loss": 13000}
    assert offer(16000, 0.45) is None
    assert buffered.flush() is None


def test_deferred_fallback_preserves_the_exact_best_without_a_host_copy(tmp_path):
    store = retention.ValidationRetention(tmp_path, 3)
    buffered = retention.DeferredValidationRetention(store)
    assert buffered.consider(13, val_loss=.2, capture=lambda: write_weights, save_now=write_weights) == "buffered"
    # No memory headroom (or current eval is the regular save boundary).
    assert buffered.consider(14, val_loss=.1, capture=lambda: None, save_now=write_weights) == "saved"
    assert winners(store) == {"val_loss": 14}
    assert buffered.flush() is None


def test_unflushed_candidate_is_not_reported_as_durable_after_restart(tmp_path):
    store = retention.ValidationRetention(tmp_path, 3)
    buffered = retention.DeferredValidationRetention(store)
    store.consider(10, val_loss=.3, save=write_weights)
    assert buffered.consider(13, val_loss=.2, capture=lambda: write_weights, save_now=write_weights) == "buffered"
    assert winners(retention.ValidationRetention(tmp_path, 3)) == {"val_loss": 10}


@pytest.mark.parametrize("version", [1, 2])
def test_host_snapshot_budget_honors_parent_cgroup_limit(tmp_path, version):
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "meminfo").write_text("MemAvailable: 33554432 kB\n")
    cgroup = tmp_path / "cgroup"
    limit, usage = ("memory.limit_in_bytes", "memory.usage_in_bytes") if version == 1 else ("memory.max", "memory.current")
    root = cgroup / "memory" if version == 1 else cgroup
    parent = root / "user"
    worker = parent / "worker"
    worker.mkdir(parents=True)
    membership = "5:memory" if version == 1 else "0:"
    (proc / "self" / "cgroup").write_text(f"{membership}:/user/worker\n")
    (worker / limit).write_text(str(32 << 30))
    (worker / usage).write_text(str(2 << 30))
    (parent / limit).write_text(str(8 << 30))
    (parent / usage).write_text(str(6 << 30))
    kwargs = {"proc_root": proc, "cgroup_root": cgroup}
    assert not retention.host_snapshot_fits(2 << 30, **kwargs)
    (parent / limit).write_text(str(20 << 30))
    assert retention.host_snapshot_fits(2 << 30, **kwargs)
    (worker / usage).unlink()
    assert not retention.host_snapshot_fits(2 << 30, **kwargs)
