"""CPU tests for frame alignment and artifact generation; no robot or LeRobot install."""

import csv
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from openpi.policies import bpx_constants as bpx
from openpi.policies.bpx_action_smoothing import smooth_chunk
from smolvla_bpx import cli, trajectory
from smolvla_bpx.dataset import ACTION, HORIZON


def make_items(episode=228, length=65):
    return [
        {"episode_index": episode, "frame_index": frame, "task": "Pick up the blue bottle.",
         ACTION: np.minimum(frame + np.arange(HORIZON), length - 1)[:, None] + np.arange(18)[None, :] / 10,
         "action_is_pad": frame + np.arange(HORIZON) >= length}
        for frame in range(length)
    ]


@pytest.mark.parametrize("stride", [1, 12, 30])
def test_replay_aligns_effective_actions_and_discards_padding(stride):
    observed = []

    def infer(item, frame):
        assert item["frame_index"] == frame
        observed.append(frame)
        pred = item[ACTION] + (1 + frame / 100)
        return bpx.expand_bpx_actions(pred)

    actual, pred, smoothed, curvature, tasks = trajectory.collect(make_items(), 228, 65, stride, infer)
    assert observed == list(range(0, 65, stride))
    assert actual.shape == pred.shape == (65, 18)
    assert tasks == ["Pick up the blue bottle."]
    np.testing.assert_allclose(actual[:, 7], np.arange(65) + .7)
    np.testing.assert_allclose(pred[:, 15], np.arange(65) + 2.5 + (np.arange(65) // stride * stride / 100))
    np.testing.assert_array_equal(smoothed[:, [7, 15]], pred[:, [7, 15]])
    np.testing.assert_array_equal(curvature[:, [7, 15]], pred[:, [7, 15]])
    np.testing.assert_allclose(curvature[:stride], smooth_chunk(make_items()[0][ACTION] + 1)[:stride], atol=1e-10)


def test_overlap_softens_the_seam_without_reading_later_observations():
    items = make_items(length=36)

    def infer(item, frame):
        assert item["frame_index"] == frame
        return np.full((HORIZON, 18), 0. if frame == 0 else .08 if frame == 15 else .4)

    _, raw, smoothed, _, _ = trajectory.collect(items, 228, 36, 15, infer)
    assert raw[15, 0] == .08
    assert smoothed[15, 0] == pytest.approx(.08 / 6 * .5)
    assert smoothed[29, 0] == pytest.approx(.08, abs=.001)
    np.testing.assert_array_equal(smoothed[:15, 0], raw[:15, 0])
    np.testing.assert_array_equal(smoothed[:, [7, 15]], raw[:, [7, 15]])


def test_without_overlap_ema_reduces_within_chunk_jitter_and_keeps_gripper_edges():
    items = make_items(length=61)

    def infer(_, frame):
        idx = frame + np.arange(HORIZON)
        predicted = np.tile((1 - idx % 2 * 2)[:, None] * .02, (1, 18))
        predicted[:, 7] = np.where(idx >= 15, .08, 0)
        predicted[:, 15] = -predicted[:, 7]
        return predicted

    _, raw, smoothed, curvature, _ = trajectory.collect(items, 228, 61, 30, infer)
    assert smoothed[1, 0] == 0  # EMA only, no overlap for stride == HORIZON
    assert trajectory._roughness(smoothed)["ArmL02_Joint"] < trajectory._roughness(raw)["ArmL02_Joint"]
    assert trajectory._roughness(curvature)["ArmL02_Joint"] < trajectory._roughness(smoothed)["ArmL02_Joint"]
    np.testing.assert_array_equal(smoothed[:, [7, 15]], raw[:, [7, 15]])


def test_misaligned_windows_fail_explicitly():
    items = make_items()
    items[60]["action_is_pad"][:] = False
    with pytest.raises(ValueError, match="Unexpected replay padding"):
        trajectory.collect(items, 228, 65, 30, lambda item, frame: item[ACTION])
    with pytest.raises(ValueError, match="misaligned"):
        trajectory.collect(items, 229, 65, 30, lambda item, frame: item[ACTION])


def test_cli_publishes_plot_csv_and_metadata_without_loading_robot_or_gpu(tmp_path, monkeypatch):
    release = SimpleNamespace(info={"fps": 30}, split={"validation_episodes": [228]}, episodes=[None] * 229,
                              split_sha256="split-test")
    release.episodes[228] = {"length": 65}
    monkeypatch.setattr(cli, "_release", lambda _: release)
    monkeypatch.setattr(cli, "_replay_policy", lambda *_: ("stub", "cpu"))

    def dataset(source, episodes):
        assert source is release and episodes == [228]
        return make_items()

    monkeypatch.setattr(cli, "open_dataset", dataset)
    monkeypatch.setattr(cli, "_replay_prediction", lambda item, episode, frame, *_: (item[ACTION] + .5, 1.0))
    args = SimpleNamespace(episode=228, stride=30, checkpoint=tmp_path / "004000", output=tmp_path / "trace", seed=42)
    cli.replay_trajectory(args)
    with Image.open(args.output / "trajectory.png") as image:
        image.verify()
    with (args.output / "trajectory.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 65 and rows[-1]["frame"] == "64" and rows[-1]["observation_frame"] == "60"
    assert float(rows[-1]["predicted_LeftGripper_1DoF"]) == pytest.approx(65.2)
    assert rows[-1]["smoothed_LeftGripper_1DoF"] == rows[-1]["predicted_LeftGripper_1DoF"]
    assert rows[-1]["curvature_LeftGripper_1DoF"] == rows[-1]["predicted_LeftGripper_1DoF"]
    assert float(rows[-1]["smoothed_ArmL02_Joint"]) < float(rows[-1]["predicted_ArmL02_Joint"])
    info = json.loads((args.output / "report.json").read_text(encoding="utf-8"))
    assert info["episode"] == 228 and info["frames"] == 65 and info["split_sha256"] == "split-test"
    assert info["mae_by_joint"]["LeftGripper_1DoF"] == pytest.approx(.5)
    assert info["smoothed_mae_by_joint"]["LeftGripper_1DoF"] == pytest.approx(.5)
    assert info["smoothing"]["ema_alpha"] == .5
    assert not info["curvature_profile"]["controller_simulated"]
    with pytest.raises(FileExistsError):
        cli.replay_trajectory(args)
    args.episode = 0
    with pytest.raises(ValueError, match="validation split"):
        cli.replay_trajectory(args)
