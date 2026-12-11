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
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training.validation_split import inventory
from openpi_client import msgpack_numpy
from smolvla_bpx.dataset import ACTION, CAMERAS, HORIZON, STATE, inspect_release, normalization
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
