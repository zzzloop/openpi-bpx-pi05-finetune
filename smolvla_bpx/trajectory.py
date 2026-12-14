"""Offline episode plots in the BPX absolute action space."""

import csv
import json
from pathlib import Path
import tempfile

import numpy as np

from openpi.policies import bpx_constants as bpx
from smolvla_bpx.dataset import ACTION, HORIZON
from smolvla_bpx.monitoring import _chart


ARTIFACTS = ("trajectory.png", "trajectory.csv", "report.json")


def collect(dataset, episode, length, stride, predict, on_chunk=lambda *_: None):
    """Replan on recorded observations, then take each chunk's first stride actions."""
    if length < 1 or not 1 <= stride <= HORIZON:
        raise ValueError("Expected a non-empty episode and a replay stride within the action horizon")
    expected_shape = (HORIZON, bpx.BPX_EFFECTIVE_DIM)
    targets, predictions, tasks = [], [], []
    for frame in range(0, length, stride):
        item = dataset[frame]  # single episode; its compact offset is zero
        if int(item["episode_index"]) != episode or int(item["frame_index"]) != frame:
            raise ValueError(f"Replay data misaligned at episode {episode}, frame {frame}")
        valid = min(HORIZON, length - frame)
        if not np.array_equal(np.asarray(item["action_is_pad"]), np.arange(HORIZON) >= valid):
            raise ValueError(f"Unexpected replay padding at episode {episode}, frame {frame}")
        take = min(stride, valid)
        actual = np.asarray(item[ACTION])
        predicted = bpx.to_effective_joints(predict(item, frame))
        if (actual.shape != expected_shape or predicted.shape != expected_shape
                or not np.isfinite(actual[:take]).all() or not np.isfinite(predicted[:take]).all()):
            raise ValueError(f"Invalid absolute action window at episode {episode}, frame {frame}")
        targets.append(actual[:take])
        predictions.append(predicted[:take])
        tasks.append(item["task"])
        on_chunk(frame + take, length)
    return np.concatenate(targets), np.concatenate(predictions), list(dict.fromkeys(tasks))


def write(output, target, predicted, *, checkpoint, episode, fps, stride, tasks, split_sha256, seed):
    from PIL import Image, ImageDraw

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    frames = list(range(len(target)))
    names = bpx.BPX_EFFECTIVE_JOINT_NAMES
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".replay-") as temp:
        staged = Path(temp) / "report"
        staged.mkdir()
        image = Image.new("RGB", (1320, 1200), "white")
        draw = ImageDraw.Draw(image)
        draw.text((12, 11), f"Episode {episode} | checkpoint {Path(checkpoint).name} | {len(frames)} frames @ {fps} Hz",
                  fill="#173a42")
        draw.text((12, 30), f"X: episode frame | gray lines: new prediction every {stride} frames",
                  fill="#375461")
        boundaries = range(stride, len(frames), stride) if stride > 1 else ()
        for dim, name in enumerate(names):
            unit = "BPX units" if dim in bpx.BPX_EFFECTIVE_GRIPPER_INDICES else "rad"
            _chart(draw, (dim % 3 * 440, 54 + dim // 3 * 190, 440, 190),
                   [(frames, target[:, dim].tolist(), "#1361a2", "Recorded action"),
                    (frames, predicted[:, dim].tolist(), "#be4a14", "Prediction")],
                   f"{name} ({unit})", boundaries=boundaries)
        image.save(staged / ARTIFACTS[0])
        with (staged / ARTIFACTS[1]).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame", "time_sec", "observation_frame",
                             *(f"recorded_{name}" for name in names), *(f"predicted_{name}" for name in names)])
            writer.writerows([frame, frame / fps, frame // stride * stride, *actual, *pred]
                             for frame, actual, pred in zip(frames, target, predicted, strict=True))
        metadata = {"version": 1, "checkpoint": str(checkpoint), "episode": episode, "tasks": tasks,
                    "frames": len(frames), "fps": fps, "stride": stride, "seed": seed,
                    "split_sha256": split_sha256, "action_representation": "bpx_absolute18",
                    "mae_by_joint": dict(zip(names, np.abs(predicted - target).mean(axis=0).tolist(), strict=True))}
        (staged / ARTIFACTS[2]).write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                           encoding="utf-8")
        staged.rename(output)
