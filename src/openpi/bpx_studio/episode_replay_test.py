"""Run metadata and dashboard replay tests without a GPU or model."""

import json
import pathlib

import pytest

from openpi.bpx_studio.episode_replay import resolve_source
from openpi.bpx_studio.progress import parse_progress_line
from openpi.policies import bpx_constants as bpx
from openpi.training.validation_split import inventory


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]
CONFIG = "pi05_bpx_full_low_mem"


def _dataset(path, task="Pick up the blue block."):
    metadata = path / "meta"
    metadata.mkdir(parents=True)
    joints = {"shape": [18], "names": bpx.BPX_EFFECTIVE_JOINT_NAMES}
    cameras = {f"observation.images.{name}": {"shape": bpx.BPX_SOURCE_IMAGE_SHAPE} for name in bpx.BPX_IMAGE_KEYS}
    (metadata / "info.json").write_text(json.dumps({"fps": 30, "features": {
        "observation.state": joints, "action": joints, **cameras}}))
    (metadata / "episodes.jsonl").write_text("\n".join(
        json.dumps({"episode_index": i, "length": 65 + i, "tasks": [task]}) for i in range(2)))
    return path


@pytest.fixture
def replay_fixture(tmp_path):
    ckpt = tmp_path / "checkpoints" / CONFIG / "run" / "selected_checkpoints" / "004000"
    (ckpt / "params").mkdir(parents=True)
    (ckpt / "assets").mkdir()
    (ckpt / "selection.json").write_text("{}")
    dataset = _dataset(tmp_path / "data" / "different_root" / "bpx_blocks")
    _, sha = inventory(dataset)
    manifest = ckpt.parents[1] / "monitoring/validation_split.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({"schema_version": 1, "dataset_root": str(dataset), "metadata_sha256": sha,
                                    "groups": ["a", "b"], "train_episodes": [0], "validation_episodes": [1]}))
    return ckpt, dataset, manifest


def test_replay_source_prefers_checkpoint_split_and_labels_explicit_reference(tmp_path, replay_fixture):
    checkpoint, dataset, manifest = replay_fixture
    source = resolve_source(PROJECT_ROOT, checkpoint, CONFIG, tmp_path / "unused")
    assert source.dataset == dataset and source.manifest == manifest
    assert source.episodes == [{"index": 1, "frames": 66, "task": "Pick up the blue block."}]
    reference = _dataset(tmp_path / "other", task="Pick up the red block.")
    source = resolve_source(PROJECT_ROOT, checkpoint, CONFIG, tmp_path, str(reference))
    assert source.dataset == reference and source.manifest is None
    assert [row["index"] for row in source.episodes] == [0, 1]
    (dataset / "meta/info.json").write_text((dataset / "meta/info.json").read_text() + " ")
    with pytest.raises(ValueError, match="不匹配"):
        resolve_source(PROJECT_ROOT, checkpoint, CONFIG, tmp_path)


def test_replay_progress_ignores_dataset_cache_tqdm():
    assert parse_progress_line("Downloading data: 100%|XX| 2/2", job_kind="episode_replay") is None
    assert parse_progress_line("[BPX REPLAY] 2/4 frame=15", job_kind="episode_replay")["percent"] == 50
    assert parse_progress_line("[BPX REPLAY] 4/4 frame=35", job_kind="episode_replay")["percent"] < 100


def test_routes_bind_worker_to_selected_checkpoint_and_limit_artifact_paths(tmp_path, monkeypatch, replay_fixture):
    from fastapi.testclient import TestClient
    from openpi.bpx_studio import api

    checkpoint, dataset, manifest = replay_fixture
    state = tmp_path / "state"
    checkpoints = str(checkpoint.parents[3])
    monkeypatch.setattr(api.JobManager, "start", lambda self, kind, spec: {
        "id": "a123", "kind": kind, "argv": list(spec.argv), "env": dict(spec.env)})
    output = state / "episode_replays" / "generated-report" / "episode_000001"
    output.mkdir(parents=True)
    (output / "trajectory.png").write_bytes(b"png")
    (output / "ignored.txt").write_bytes(b"private")
    monkeypatch.setattr(api.JobManager, "episode_replay_directory", lambda self, job_id: output if job_id == "a123" else tmp_path)
    with TestClient(api.create_app(state_dir=state, project_root=PROJECT_ROOT, data_root=tmp_path)) as client:
        values = {"checkpoint_dir": str(checkpoint), "checkpoint_root": checkpoints}
        response = client.get("/api/replay/episodes", params=values)
        assert response.status_code == 200, response.text
        assert response.json()["episodes"][0]["index"] == 1
        assert response.json()["validation_manifest"] == str(manifest)
        response = client.post("/api/jobs/episode-replay", json={**values, "episode": 1, "cuda_devices": "3"})
        assert response.status_code == 200, response.text
        spec = response.json()
        argv = spec["argv"]
        assert str(checkpoint) in argv and str(dataset) in argv and "--studio-replay" in argv
        assert str(manifest) in argv and "--port" not in argv and spec["env"]["HF_HUB_OFFLINE"] == "1"
        assert spec["env"]["CUDA_VISIBLE_DEVICES"] == "3"
        assert client.post("/api/jobs/episode-replay", json={**values, "episode": 0}).status_code == 422
        assert client.get("/api/jobs/a123/replay/trajectory.png").content == b"png"
        assert client.get("/api/jobs/a123/replay/ignored.txt").status_code == 404
        assert client.get("/api/jobs/unknown/replay/trajectory.png").status_code == 404
