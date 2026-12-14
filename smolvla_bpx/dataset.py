"""Read the existing BPX LeRobot v2.1 release without rewriting it."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from openpi.policies import bpx_constants as bpx
from openpi.training.validation_split import inventory, load_split


RELEASE = Path("/scratch/bpx_datasets/lerobot/replay15_v003")
REPO_ID = "bpx/bpx_v1_counterfactual_v001"
CAMERAS = {name: f"observation.images.camera{i}" for i, name in enumerate(bpx.BPX_IMAGE_KEYS, 1)}
STATE = "observation.state"
ACTION = "action"
HORIZON = 30


@dataclass(frozen=True)
class Release:
    root: Path
    split_path: Path
    split_sha256: str
    info: dict
    metadata_sha256: str
    episodes: list[dict]
    split: dict


def inspect_release(root: Path, split_path: Path, *, verify_files: bool = True) -> Release:
    root, split_path = root.expanduser().resolve(), split_path.expanduser().resolve()
    episodes, fingerprint = inventory(root)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    split = load_split(split_path)
    if info.get("codebase_version") != "v2.1" or info.get("robot_type") != "bpx_v1" or info.get("fps") != bpx.BPX_FPS:
        raise ValueError("Expected BPX v1 / LeRobot v2.1 / 30 Hz")
    if split.get("metadata_sha256") != fingerprint or info.get("total_episodes") != len(episodes):
        raise ValueError("Validation split does not match the BPX dataset metadata")
    features = info["features"]
    for key in (STATE, ACTION):
        feature = features[key]
        if (feature.get("dtype") != "float32" or feature.get("shape") != [bpx.BPX_EFFECTIVE_DIM]
                or tuple(feature.get("names") or ()) != bpx.BPX_EFFECTIVE_JOINT_NAMES):
            raise ValueError(f"Unexpected BPX shape, dtype or joint order for {key}")
    for camera in CAMERAS:
        feature = features[f"observation.images.{camera}"]
        if feature.get("dtype") != "video" or tuple(feature["shape"]) != bpx.BPX_SOURCE_IMAGE_SHAPE:
            raise ValueError(f"Unexpected recording format for {camera}")
    if verify_files:
        required = (root / "meta/tasks.jsonl", root / "meta/episodes_stats.jsonl")
        if not all(p.is_file() for p in required):
            raise FileNotFoundError("LeRobot v2.1 task or per-episode statistics metadata is missing")
        for index in sorted(split["train_episodes"] + split["validation_episodes"]):
            fields = {"episode_index": index, "episode_chunk": index // info["chunks_size"]}
            assets = [info["data_path"].format(**fields)]
            assets += [
                info["video_path"].format(**fields, video_key=key)
                for key, feature in features.items() if feature["dtype"] == "video"
            ]
            for relative in assets:
                if not (root / relative).is_file():
                    raise FileNotFoundError(root / relative)
    return Release(root, split_path, hashlib.sha256(split_path.read_bytes()).hexdigest(), info, fingerprint, episodes, split)


def open_dataset(release: Release, episodes: list[int]):
    from smolvla_bpx.lerobot_compat import BpxLeRobotDataset

    dataset = BpxLeRobotDataset(
        REPO_ID,
        root=release.root,
        episodes=episodes,
        delta_timestamps={ACTION: [step / bpx.BPX_FPS for step in range(HORIZON)]},
        video_backend="pyav",
    )
    # Native LeRobot decodes keys from metadata at item access; exclude right-eye
    # in memory only. Its MP4 and the original metadata are not changed.
    dataset.meta.info = {
        **dataset.meta.info,
        "features": {key: value for key, value in dataset.meta.features.items()
                     if key != f"observation.images.{bpx.BPX_DROPPED_IMAGE_KEY}"},
    }
    return dataset


def heldout_episodes(release: Release) -> list[dict]:
    """Original dataset episode numbers, not compact indices within the split."""
    return [
        {"episode": episode, "frames": release.episodes[episode]["length"],
         "tasks": release.episodes[episode]["tasks"]}
        for episode in sorted(release.split["validation_episodes"])
    ]


def normalization(stats: dict) -> dict:
    """Use the per-episode aggregate of the training selection, not metadata-wide stats."""
    result = {}
    for key in (STATE, ACTION):
        result[key] = {}
        for item in ("mean", "std"):
            vector = np.asarray(stats[key][item], dtype=np.float32)
            if vector.shape != (bpx.BPX_EFFECTIVE_DIM,) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid normalization {key}/{item}")
            if item == "std" and (vector < 0).any():
                raise ValueError(f"Negative normalization standard deviation for {key}")
            result[key][item] = vector
    return result
