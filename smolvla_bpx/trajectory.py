"""Offline episode plots in the BPX absolute action space."""

import csv
import json
from pathlib import Path
import tempfile

import numpy as np

from openpi.policies import bpx_constants as bpx
from openpi.policies.bpx_action_smoothing import CURVATURE_WEIGHT, ENVELOPE_RADIUS, PROFILE, smooth_chunk
from smolvla_bpx.dataset import ACTION, HORIZON
from smolvla_bpx.monitoring import _chart


ARTIFACTS = ("trajectory.png", "trajectory.csv", "report.json")


def collect(dataset, episode, length, stride, predict, on_chunk=lambda *_: None):
    """Return demonstrated, raw and post-processed actions on the same frame grid."""
    if length < 1 or not 1 <= stride <= HORIZON:
        raise ValueError("Expected a non-empty episode and a replay stride within the action horizon")
    expected_shape = (HORIZON, bpx.BPX_EFFECTIVE_DIM)
    targets, predictions, wire_smoothed, tasks = [], [], [], []
    for frame in range(0, length, stride):
        item = dataset[frame]  # single episode; its compact offset is zero
        if int(item["episode_index"]) != episode or int(item["frame_index"]) != frame:
            raise ValueError(f"Replay data misaligned at episode {episode}, frame {frame}")
        valid = min(HORIZON, length - frame)
        if not np.array_equal(np.asarray(item["action_is_pad"]), np.arange(HORIZON) >= valid):
            raise ValueError(f"Unexpected replay padding at episode {episode}, frame {frame}")
        take = min(stride, valid)
        actual = np.asarray(item[ACTION])
        wire = np.asarray(predict(item, frame))
        predicted = bpx.to_effective_joints(wire)
        if (actual.shape != expected_shape or predicted.shape != expected_shape
                or not np.isfinite(actual[:take]).all() or not np.isfinite(predicted[:valid]).all()):
            raise ValueError(f"Invalid absolute action window at episode {episode}, frame {frame}")
        targets.append(actual[:take])
        predictions.append(predicted[:take])
        # Filter the full model chunk, exactly as serving does, then select the
        # executed slice; no RTC or simulated controller/network delay here.
        wire_smoothed.append(bpx.to_effective_joints(smooth_chunk(wire))[:take])
        tasks.append(item["task"])
        on_chunk(frame + take, length)
    return (np.concatenate(targets), np.concatenate(predictions),
            np.concatenate(wire_smoothed), list(dict.fromkeys(tasks)))


def _per_joint(values):
    return dict(zip(bpx.BPX_EFFECTIVE_JOINT_NAMES, values.tolist(), strict=True))


def _roughness(values):
    if len(values) < 3:
        return None
    diff = np.diff(values.astype(np.float64), n=2, axis=0)
    return _per_joint(np.sqrt(np.mean(np.square(diff), axis=0)))


def write(output, target, predicted, curvature, *, checkpoint, episode, fps, stride, tasks, split_sha256, seed):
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
        draw.text((12, 30), f"X: episode frame | replan every {stride} frames | grippers not filtered | no network/bridge simulation",
                  fill="#375461")
        boundaries = range(stride, len(frames), stride) if stride > 1 else ()
        for dim, name in enumerate(names):
            kept = dim in bpx.BPX_EFFECTIVE_GRIPPER_INDICES
            unit = "BPX units" if kept else "rad"
            curves = [(frames, predicted[:, dim].tolist(), "#cf9176", "Raw")]
            if not kept:
                curves.append((frames, curvature[:, dim].tolist(), "#177459", "Curvature"))
            curves.append((frames, target[:, dim].tolist(), "#1361a2", "Recorded"))
            _chart(draw, (dim % 3 * 440, 54 + dim // 3 * 190, 440, 190),
                   curves, f"{name} ({unit})", boundaries=boundaries)
        image.save(staged / ARTIFACTS[0])
        with (staged / ARTIFACTS[1]).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame", "time_sec", "observation_frame",
                             *(f"recorded_{name}" for name in names), *(f"predicted_{name}" for name in names),
                             *(f"curvature_{name}" for name in names)])
            writer.writerows([frame, frame / fps, frame // stride * stride, *actual, *pred, *filtered]
                             for frame, actual, pred, filtered
                             in zip(frames, target, predicted, curvature, strict=True))
        metadata = {"version": 4, "checkpoint": str(checkpoint), "episode": episode, "tasks": tasks,
                    "frames": len(frames), "fps": fps, "stride": stride, "seed": seed,
                    "split_sha256": split_sha256, "action_representation": "bpx_absolute18",
                    "curvature_profile": {"name": PROFILE, "lambda": CURVATURE_WEIGHT, "envelope_radius": ENVELOPE_RADIUS,
                                          "controller_simulated": False},
                    "mae_by_joint": _per_joint(np.abs(predicted - target).mean(axis=0)),
                    "curvature_mae_by_joint": _per_joint(np.abs(curvature - target).mean(axis=0)),
                    "second_difference_rms_per_frame_squared": {
                        "raw": _roughness(predicted),
                        "curvature": _roughness(curvature)}}
        (staged / ARTIFACTS[2]).write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                           encoding="utf-8")
        staged.rename(output)
