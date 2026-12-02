"""Server-only retention regressions; tiny arrays, no model/data conversion."""
import pathlib
from types import SimpleNamespace

import numpy as np
import orbax.checkpoint as ocp
import pytest

from openpi.models import model
from openpi.shared import normalize
from openpi.training import validation_retention
from openpi.training.checkpoint_selection import SelectionHistory
from openpi.training.checkpoints import initialize_checkpoint_dir, retention_budget, save_validation_weights


@pytest.mark.parametrize(
    ("limit", "candidates", "expected"),
    [(None, None, (1, 25000, None)), (None, 3, (1, 25000, 3)),
     (3, None, (3, None, None)), (3, 3, (1, None, 2)),
     (3, 20, (1, None, 2)), (3, 1, (1, None, 1)),
     (2, 3, (1, None, 1)), (1, None, (1, None, None))],
)
def test_total_budget_overrides_periodic_retention_only_when_enabled(limit, candidates, expected):
    assert retention_budget(limit, 25000, candidates) == expected


@pytest.mark.parametrize(("limit", "candidates"), [(0, None), (-1, 3), (True, None), (1, 3), (3, 0)])
def test_invalid_budget_fails_before_modifying_directories(limit, candidates):
    with pytest.raises(ValueError):
        retention_budget(limit, 25000, candidates)


@pytest.mark.parametrize("select", [False, True])
def test_actual_orbax_saves_and_archives_share_total_three_budget(tmp_path, monkeypatch, select):
    run = tmp_path / "new_run"
    old_run = tmp_path / "old_run"
    old_run.mkdir()
    (old_run / "do_not_touch").write_text("old experiment")
    manager, resuming = initialize_checkpoint_dir(
        run, keep_period=10, overwrite=False, resume=False,
        checkpoint_limit=3, selection_keep=3 if select else None,
    )
    assert not resuming
    history = None
    if select:
        history = SelectionHistory(
            run, {"suite_sha256": "retention_fixture", "checkpoint_limit": 3},
            keep=2, start_step=0, resume=False,
        )
        monkeypatch.setattr(history, "render", lambda: None)
    try:
        for step in (5, 10, 15, 20, 25):
            manager.save(step, items={
                "params": {"params": {"weights": np.asarray([step], dtype=np.float32)}},
                "train_state": {"step": np.asarray(step)},
                "assets": lambda directory: (directory / "fixture.txt").write_text("normalization"),
            })
            manager.wait_until_finished()
            if history is not None:
                decision = history.append(step, {
                    "action_mse": .1, "val_loss": .1-step*.0001, "val_stderr": .03,
                    "train_eval_loss": .1, "jerk_excess": step*.001,
                    "s_cf_active": 1., "s_cf": 2.,
                }, [], {}, optimizer_step=step+1, checkpoint_complete=True)
                assert pathlib.Path(decision["checkpoint_path"]).is_dir()
            archives = [path for path in (run / "selected_checkpoints").glob("*") if path.name.isdigit()]
            ordinary = list(manager.all_steps())
            assert step == max(ordinary)
            assert (run / str(step) / "train_state").is_dir()
            assert len(ordinary) + len(archives) <= 3
        if select:
            assert (run / "selected_checkpoints/5/params").is_dir()
            assert not (run / "5").exists()
            assert len(manager.all_steps()) == 1
        else:
            assert sorted(manager.all_steps()) == [15, 20, 25]
        assert (old_run / "do_not_touch").read_text() == "old experiment"
    finally:
        manager.close()


def test_validation_archives_restore_weights_and_keep_two_resumable_steps_with_n_four(tmp_path):
    run = tmp_path / "run"
    limit = validation_retention.retention_limit(run, limit=4, validation=True, suite=False, resume=False)
    manager, _ = initialize_checkpoint_dir(
        run, keep_period=5, overwrite=False, resume=False, checkpoint_limit=limit - 2)
    store = validation_retention.ValidationRetention(run, limit)
    deferred = validation_retention.DeferredValidationRetention(store)
    stats = {"state": normalize.NormStats(mean=np.array([0.0]), std=np.array([1.0]))}
    data = SimpleNamespace(data_config=lambda: SimpleNamespace(asset_id="bpx/fixture", norm_stats=stats))
    try:
        for step, val in [(1, 0.1), (4, 0.4)]:
            def capture(step=step):
                host_params = {"weights": np.asarray([step], dtype=np.float32)}
                return lambda directory: save_validation_weights(directory, host_params, data)

            deferred.consider(
                step, val_loss=val, capture=capture, save_now=lambda _: pytest.fail("Unexpected immediate save"))
        assert deferred.flush() == 1
        for step in (5, 10, 15):
            manager.save(step, items={
                "params": {"params": {"weights": np.asarray([step], dtype=np.float32)}},
                "train_state": {"step": np.asarray(step)},
                "assets": lambda directory: (directory / "fixture.txt").write_text("normalization"),
            })
            manager.wait_until_finished()
        assert sorted(manager.all_steps()) == [10, 15]
        archives = validation_retention.retained_archives(store.root)
        assert [step for _, step, _ in archives] == [1]
        for path, step, _ in archives:
            assert not (path / "train_state").exists()
            assert (path / "assets/bpx/fixture/norm_stats.json").is_file()
            with ocp.PyTreeCheckpointer() as checkpointer:
                weights = checkpointer.restore(path / "params")
                assert weights["params"]["weights"].tolist() == [float(step)]
            assert model.restore_params(path / "params")["weights"].tolist() == [float(step)]
    finally:
        manager.close()


def test_pinned_15000_full_checkpoint_survives_rotation_and_resume(tmp_path):
    run = tmp_path / "run"
    options = dict(keep_period=15000, overwrite=False, checkpoint_limit=1, pinned_step=15000)

    def save(manager, step):
        manager.save(step, items={
            "params": {"params": {"weights": np.asarray([step], dtype=np.float32)}},
            "train_state": {"step": np.asarray(step)},
            "assets": lambda directory: (directory / "fixture.txt").write_text("normalization"),
        })
        manager.wait_until_finished()

    manager, resuming = initialize_checkpoint_dir(run, resume=False, **options)
    assert not resuming
    try:
        best = validation_retention.ValidationRetention(run, 3)
        stats = {"state": normalize.NormStats(mean=np.array([0.0]), std=np.array([1.0]))}
        data = SimpleNamespace(data_config=lambda: SimpleNamespace(asset_id="bpx/fixture", norm_stats=stats))
        assert best.consider(8000, val_loss=0.1, save=lambda directory: save_validation_weights(
            directory, {"weights": np.array([8000], dtype=np.float32)}, data))
        for step in (10000, 15000, 20000, 30000, 35000):
            save(manager, step)
        assert sorted(manager.all_steps()) == [15000, 35000]
        assert [step for _, step, _ in validation_retention.retained_archives(best.root)] == [8000]
        assert (run / "15000/train_state").is_dir()
    finally:
        manager.close()

    manager, resuming = initialize_checkpoint_dir(run, resume=True, **options)
    assert resuming
    try:
        assert manager.latest_step() == 35000
        save(manager, 40000)
        assert sorted(manager.all_steps()) == [15000, 40000]
    finally:
        manager.close()
