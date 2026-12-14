"""CPU tests for frame alignment and artifact generation; no robot or LeRobot install."""

import csv
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from openpi.policies import bpx_constants as bpx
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

    actual, pred, tasks = trajectory.collect(make_items(), 228, 65, stride, infer)
    assert observed == list(range(0, 65, stride))
    assert actual.shape == pred.shape == (65, 18)
    assert tasks == ["Pick up the blue bottle."]
    np.testing.assert_allclose(actual[:, 7], np.arange(65) + .7)
    np.testing.assert_allclose(pred[:, 15], np.arange(65) + 2.5 + (np.arange(65) // stride * stride / 100))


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
    info = json.loads((args.output / "report.json").read_text(encoding="utf-8"))
    assert info["episode"] == 228 and info["frames"] == 65 and info["split_sha256"] == "split-test"
    assert info["mae_by_joint"]["LeftGripper_1DoF"] == pytest.approx(.5)
    with pytest.raises(FileExistsError):
        cli.replay_trajectory(args)
    args.episode = 0
    with pytest.raises(ValueError, match="validation split"):
        cli.replay_trajectory(args)
