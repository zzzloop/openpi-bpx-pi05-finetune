"""Resolve a BPX Pi05 episode replay without importing model or video runtimes."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import pathlib

from openpi.bpx_studio.config_profile import read_config_binding
from openpi.policies import bpx_constants as bpx
from openpi.training.validation_retention import DIRECTORY as VALIDATION_CHECKPOINTS
from openpi.training.validation_split import inventory, load_split


REPLAY_FILES = {
    "trajectory.png": "image/png",
    "camera_contact_sheet.png": "image/png",
    "trajectory.csv": "text/csv",
    "metrics.json": "application/json",
}


def inspect_dataset(source: pathlib.Path):
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    if info["fps"] != bpx.BPX_FPS:
        raise ValueError("仅支持一代 BPX 的 30 Hz LeRobot 数据")
    for key in ("observation.state", "action"):
        feature = info["features"][key]
        if feature.get("shape") != [bpx.BPX_EFFECTIVE_DIM] or tuple(feature.get("names") or ()) != bpx.BPX_EFFECTIVE_JOINT_NAMES:
            raise ValueError(f"{key} 不是一代 BPX 标准 18 维关节顺序")
    for camera in bpx.BPX_IMAGE_KEYS:
        shape = info["features"][f"observation.images.{camera}"]["shape"]
        if tuple(shape) != bpx.BPX_SOURCE_IMAGE_SHAPE:
            raise ValueError(f"预期 {camera} 是 640×360 RGB")
    return inventory(source)


def split_matches(split, source, records, fingerprint):
    if split["metadata_sha256"] != fingerprint or len(split["groups"]) != len(records):
        return False
    if split["schema_version"] == 2:
        provenance = source / "meta/bpx_episode_provenance.jsonl"
        return (provenance.is_file()
                and hashlib.sha256(provenance.read_bytes()).hexdigest() == split["provenance_sha256"])
    return True


@dataclass(frozen=True)
class ReplaySource:
    dataset: pathlib.Path
    manifest: pathlib.Path | None
    episodes: list[dict]


def resolve_source(project_root, checkpoint, config_name, lerobot_root, dataset_override=""):
    checkpoint = pathlib.Path(checkpoint)
    run = (checkpoint.parent.parent if checkpoint.parent.name in ("selected_checkpoints", VALIDATION_CHECKPOINTS)
           else checkpoint.parent)
    manifest = run / "monitoring/validation_split.json"
    archive = load_split(manifest) if manifest.is_file() else None
    if dataset_override.strip():
        source = pathlib.Path(dataset_override).expanduser().resolve()
    else:
        recorded = (archive or {}).get("dataset_root")
        archived_source = pathlib.Path(recorded).expanduser() if recorded else None
        if archived_source is not None and archived_source.is_dir():
            source = archived_source.resolve()
        else:
            binding = read_config_binding(project_root, config_name)
            source = (pathlib.Path(lerobot_root).expanduser() / binding.data.repo_id).resolve()
    records, fingerprint = inspect_dataset(source)
    matches = archive is not None and split_matches(archive, source, records, fingerprint)
    if archive is not None and not matches and not dataset_override.strip():
        raise ValueError("默认数据不匹配训练时的验证划分；请检查数据盘或明确填写回放数据集目录")
    indices = archive["validation_episodes"] if matches else range(len(records))
    episodes = [{"index": i, "frames": int(records[i]["length"]), "task": records[i]["tasks"][0]}
                for i in sorted(indices)]
    return ReplaySource(source, manifest if matches else None, episodes)
