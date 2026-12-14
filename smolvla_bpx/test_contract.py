"""CPU-only dataset/transport checks. Never connect to a robot or download a model."""

import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import zlib

import numpy as np
import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from openpi.policies import bpx_constants as bpx
from openpi.policies.bpx_action_smoothing import PROFILE, smooth_chunk
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training.validation_split import inventory
from openpi_client import msgpack_numpy
from smolvla_bpx import cli
from smolvla_bpx.cli import _batch
from smolvla_bpx.dataset import ACTION, CAMERAS, HORIZON, STATE, inspect_release, normalization, open_dataset
from smolvla_bpx.policy import decode_observation, encode_actions, load_policy_config


def _obs():
    return {
        "qpos": np.linspace(-0.04, 0.04, num=23, dtype=np.float32),
        "images": {name: np.full((8, 12, 3), 64 * index, dtype=np.uint8)
                   for index, name in enumerate(CAMERAS, 1)},
        "prompt": "Pick up the blue block with the right arm.",
    }


def test_config_json_dispatches_type_through_lerobot_registry(tmp_path, monkeypatch):
    class SmolVLAConfig:
        from_pretrained = Mock(side_effect=AssertionError("type is not a field of SmolVLAConfig"))

    selected = SmolVLAConfig()

    def parse_registry(source, **options):
        assert json.loads((source / "config.json").read_text(encoding="utf-8"))["type"] == "smolvla"
        assert options == {"local_files_only": True, "cli_overrides": ["--device=cuda:0"]}
        return selected

    loader = Mock(side_effect=parse_registry)
    monkeypatch.setitem(sys.modules, "lerobot.configs.policies",
                        SimpleNamespace(PreTrainedConfig=SimpleNamespace(from_pretrained=loader)))
    monkeypatch.setitem(sys.modules, "lerobot.policies.smolvla.configuration_smolvla",
                        SimpleNamespace(SmolVLAConfig=SmolVLAConfig))
    config = tmp_path / "config.json"
    config.write_text('{"type":"smolvla","device":"cuda"}', encoding="utf-8")
    assert load_policy_config(tmp_path, "cuda:0") is selected
    SmolVLAConfig.from_pretrained.assert_not_called()
    assert '"type":"smolvla"' in config.read_text(encoding="utf-8")
    loader.side_effect = None
    loader.return_value = object()
    with pytest.raises(ValueError, match="Expected a SmolVLA policy config"):
        load_policy_config(tmp_path, "cuda:0")
    loader.reset_mock()
    with pytest.raises(FileNotFoundError, match="Missing local SmolVLA config"):
        load_policy_config(tmp_path / "not-a-checkpoint", "cuda:0")
    loader.assert_not_called()


def test_sparse_episode_windows_keep_targets_and_original_video_id(tmp_path, monkeypatch):
    class NativeDataset:
        """Small stand-in using v0.3.3's compact offsets and global item IDs."""
        def __init__(self, repo_id, *, root, episodes, delta_timestamps, video_backend):
            self.episodes = episodes
            self.delta_timestamps = delta_timestamps
            lengths = [40, 41, 42]
            self.episode_data_index = {"from": [0, 40, 81], "to": [40, 81, 123]}
            self.frames = [(episode, frame) for episode, length in zip(episodes, lengths, strict=True)
                           for frame in range(length)]
            features = {f"observation.images.{key}": {} for key in (*CAMERAS, bpx.BPX_DROPPED_IMAGE_KEY)}
            self.meta = SimpleNamespace(info={"features": features}, features=features)

        def _get_query_indices(self, idx, ep_idx):
            start, end = (self.episode_data_index[key][ep_idx] for key in ("from", "to"))
            offsets = idx + np.arange(len(self.delta_timestamps[ACTION]))
            return {ACTION: np.clip(offsets, start, end - 1)}, {"action_is_pad": (offsets < start) | (offsets >= end)}

        def __getitem__(self, idx):
            episode, frame = self.frames[idx]
            indices, pad = self._get_query_indices(idx, episode)
            return {ACTION: [self.frames[i] for i in indices[ACTION]], "video_episode": episode,
                    "episode_index": episode, "frame_index": frame, **pad}

    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", SimpleNamespace(LeRobotDataset=NativeDataset))
    monkeypatch.delitem(sys.modules, "smolvla_bpx.lerobot_compat", raising=False)
    try:
        dataset = open_dataset(SimpleNamespace(root=tmp_path), [228, 0, 2])
        assert dataset.episodes == [0, 2, 228]
        assert dataset.episode_data_index["from"] == [0, 40, 81]  # offsets used by offline replay stay compact
        for offset, episode in ((0, 0), (40, 2), (81, 228)):
            item = dataset[offset]
            assert item["video_episode"] == item["episode_index"] == episode
            assert item[ACTION] == [(episode, i) for i in range(HORIZON)]
            assert not item["action_is_pad"].any()
        last = dataset[80]
        assert last[ACTION] == [(2, 40)] * HORIZON
        assert last["action_is_pad"].tolist() == [False] + [True] * (HORIZON - 1)
        with pytest.raises(ValueError, match="does not match episode"):
            dataset._get_query_indices(40, 228)
        with pytest.raises(ValueError, match="outside the selected split"):
            dataset._get_query_indices(40, 18)
    finally:
        sys.modules.pop("smolvla_bpx.lerobot_compat", None)


def test_batch_rejects_padding_from_an_invalid_first_action_but_keeps_true_tails():
    class CpuTensor(np.ndarray):
        def to(self, *_, **__):
            return self

    def tensor(values):
        return np.asarray(values).view(CpuTensor)

    pad = tensor(np.zeros((2, HORIZON), dtype=bool))
    pad[0, 1:] = True  # short tail is valid, first action is not padding
    raw = {
        STATE: tensor(np.zeros((2, 18))),
        ACTION: tensor(np.zeros((2, HORIZON, 18))),
        "task": ["a", "b"],
        "action_is_pad": pad,
        **{f"observation.images.{name}": tensor(np.zeros((2, 3, 4, 4))) for name in CAMERAS},
    }
    assert _batch(raw, "cpu")["actions_id_pad"] is pad
    pad[1, :] = True
    with pytest.raises(ValueError, match="first action must be valid"):
        _batch(raw, "cpu")


def test_inputs_and_absolute_action_contract():
    raw = _obs()
    batch = decode_observation(raw)
    assert batch["task"] == [raw["prompt"]]
    assert np.array_equal(batch[STATE], bpx.to_effective_joints(raw["qpos"]))
    for i, key in enumerate(CAMERAS.values(), 1):
        assert batch[key].shape == (3, 8, 12)
        assert batch[key][0, 0, 0] == np.float32(i * 64 / 255)
    action = np.broadcast_to(batch[STATE], (HORIZON, 18))
    wire = encode_actions(action)
    assert wire.shape == (30, 23)
    np.testing.assert_array_equal(wire[:, :3], 0)
    np.testing.assert_array_equal(wire[:, 10], wire[:, 11])
    np.testing.assert_array_equal(wire[:, 19], wire[:, 20])
    np.testing.assert_array_equal(bpx.to_effective_joints(wire), action)


def test_no_malformed_actions_or_inputs():
    for action in (np.ones((50, 18)), np.ones((30, 32)), np.full((30, 18), np.nan)):
        with pytest.raises(ValueError, match="invalid BPX actions"):
            encode_actions(action)
    raw = _obs()
    raw["qpos"][3] = np.nan
    with pytest.raises(ValueError, match="finite BPX qpos"):
        decode_observation(raw)
    raw = _obs()
    raw["images"]["left_wrist"] = np.ones((12, 12, 3), np.float32) * 255
    with pytest.raises(ValueError, match="Expected uint8"):
        decode_observation(raw)


def test_websocket_matches_existing_handshake_and_compression():
    class Policy:
        def infer(self, obs):
            batch = decode_observation(obs)
            return {"actions": encode_actions(np.repeat(batch[STATE][None, :], HORIZON, axis=0))}

    async def query():
        metadata = {"action_horizon": HORIZON, "raw_action_dim": bpx.BPX_RAW_DIM, "effective_action_dim": 18}
        policy = WebsocketPolicyServer(Policy(), metadata=metadata)
        async with serve(policy._handler, "127.0.0.1", 0, compression=None) as server:
            port = server.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}", proxy=None) as ws:
                hello = msgpack_numpy.unpackb(await ws.recv())
                assert hello["action_horizon"] == 30 and hello["request_compression"] == "zlib-v1"
                await ws.send(b"BPXZ1" + zlib.compress(msgpack_numpy.packb(_obs())))
                response = msgpack_numpy.unpackb(await ws.recv())
                assert response["actions"].shape == (30, 23)
                assert response["server_timing"]["infer_ms"] >= 0

    asyncio.run(asyncio.wait_for(query(), timeout=5))


@pytest.mark.parametrize("enabled", [True, False])
def test_serve_cli_sends_smoothed_wire_actions_by_default(tmp_path, monkeypatch, enabled):
    source = np.zeros((HORIZON, bpx.BPX_EFFECTIVE_DIM), dtype=np.float32)
    source[7, 0] = .03
    source[8:, 7] = .08
    raw = encode_actions(source)
    args = ["smolvla_bpx", "--store-root", str(tmp_path), "serve", "--checkpoint", str(tmp_path), "--device", "cpu"]
    if not enabled:
        args.append("--no-bpx-smooth-actions")
    monkeypatch.setattr(sys, "argv", args)
    for name in ("HF_HUB_DISABLE_TELEMETRY", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(cli, "_device", lambda _: "cpu")
    monkeypatch.setattr(cli, "load_checkpoint", lambda *_: (None, {}))
    monkeypatch.setattr(cli, "BpxPolicy", lambda *_: SimpleNamespace(infer=lambda obs: {"actions": raw}))

    async def query(server):
        async with serve(server._handler, "127.0.0.1", 0) as listener:
            port = listener.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}", proxy=None) as ws:
                metadata = msgpack_numpy.unpackb(await ws.recv())
                assert metadata.get("bpx_action_smoothing") == (PROFILE if enabled else None)
                await ws.send(msgpack_numpy.packb(_obs()))
                actions = msgpack_numpy.unpackb(await ws.recv())["actions"]
                np.testing.assert_array_equal(actions, smooth_chunk(raw) if enabled else raw)
                np.testing.assert_array_equal(actions[:, [10, 11, 19, 20]], raw[:, [10, 11, 19, 20]])
                assert (actions[7, 3] < raw[7, 3]) == enabled

    monkeypatch.setattr(WebsocketPolicyServer, "serve_forever", lambda self: asyncio.run(asyncio.wait_for(query(self), 5)))
    cli.main()


def test_current_ros1_client_can_read_the_same_action_chunk(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "ros_v2_openpi_delivery/openpi_bpx_ros1/scripts"
    if not scripts.is_dir():
        pytest.skip("Current ROS1 client source is outside the standalone server checkout")
    monkeypatch.syspath_prepend(str(scripts))
    from openpi_websocket_client import OpenPiWebsocketClient
    import bpx_mapping

    class FixedPolicy:
        def infer(self, observation):
            effective = np.linspace(.02, .18, 18, dtype=np.float32)
            requested = decode_observation(observation)
            assert requested["task"] == [_obs()["prompt"]]
            return {"actions": encode_actions(np.tile(effective, (30, 1)))}

    def robot_request(port):
        client = OpenPiWebsocketClient("127.0.0.1", port, 2, 2)
        try:
            metadata = client.connect()
            assert metadata["action_horizon"] == 30 and metadata["request_compression"] == "zlib-v1"
            response = client.infer(_obs())
            actions = response["actions"]
            assert actions.shape == (30, 23) and np.isfinite(actions).all()
            assert response["client_timing"]["end_to_end_ms"] >= 0
            waist = np.array([.02, -.02, .01])
            motor_targets = np.stack([bpx_mapping.model_action_to_hardware_target(row, waist) for row in actions])
            assert motor_targets.shape == (30, 21)
            np.testing.assert_array_equal(motor_targets[:, :3], np.tile(waist, (30, 1)))
        finally:
            client.close()

    async def run():
        model = WebsocketPolicyServer(FixedPolicy(), metadata={"action_horizon": 30, "raw_action_dim": 23})
        async with serve(model._handler, "127.0.0.1", 0, compression=None) as server:
            await asyncio.to_thread(robot_request, server.sockets[0].getsockname()[1])

    asyncio.run(asyncio.wait_for(run(), timeout=6))


def test_split_binding_and_normalization(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    vec = {"dtype": "float32", "shape": [18], "names": list(bpx.BPX_EFFECTIVE_JOINT_NAMES)}
    features = {STATE: vec, ACTION: vec, **{
        f"observation.images.{key}": {"dtype": "video", "shape": list(bpx.BPX_SOURCE_IMAGE_SHAPE)} for key in CAMERAS
    }}
    (meta / "info.json").write_text(json.dumps(
        {"codebase_version": "v2.1", "robot_type": "bpx_v1", "fps": 30, "features": features, "total_episodes": 2}))
    (meta / "episodes.jsonl").write_text("\n".join(
        json.dumps({"episode_index": index, "length": 70, "tasks": ["Pick up the blue block."]}) for index in range(2)))
    _, sha = inventory(tmp_path)
    split = tmp_path / "validation_split.json"
    split.write_text(json.dumps({"schema_version": 1, "train_episodes": [0], "validation_episodes": [1],
                                 "groups": ["a", "b"], "metadata_sha256": sha}))
    assert inspect_release(tmp_path, split, verify_files=False).split["train_episodes"] == [0]
    with pytest.raises(FileNotFoundError):
        inspect_release(tmp_path, split)
    (meta / "info.json").write_text((meta / "info.json").read_text() + "\n")
    with pytest.raises(ValueError, match="does not match"):
        inspect_release(tmp_path, split, verify_files=False)

    stats = {key: {"mean": np.zeros(18), "std": np.ones(18)} for key in (STATE, ACTION)}
    assert normalization(stats)[ACTION]["std"].dtype == np.float32
    stats[ACTION]["std"][15] = np.nan
    with pytest.raises(ValueError, match="Invalid normalization"):
        normalization(stats)
