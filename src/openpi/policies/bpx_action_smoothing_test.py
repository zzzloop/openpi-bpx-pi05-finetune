from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openpi.policies import bpx_action_smoothing as smoothing
from openpi.policies import bpx_constants as bpx


def test_affine_unchanged_and_no_mutations():
    x = np.arange(30, dtype=np.float32)
    raw = (x[:, None] + np.arange(23, dtype=np.float32)) * np.float32(.002)
    saved = raw.copy()
    np.testing.assert_allclose(smoothing.smooth_chunk(raw), raw, atol=3e-8)
    np.testing.assert_array_equal(saved, raw)


def test_smoothing_is_stronger_than_ema_on_a_synthetic_wavy_joint():
    phase = np.arange(30, dtype=np.float32)
    recorded = .01 * phase
    predicted = recorded + .02 * np.sin(2 * np.pi * phase / 8)
    action = np.tile(predicted[:, None], (1, 18))
    action[:, 7] = np.where(phase < 15, 0, .08)
    action[:, 15] = -action[:, 7]
    raw = bpx.expand_bpx_actions(action, waist_position=(.1, .2, .3))
    new = smoothing.smooth_chunk(raw)
    new_effective = bpx.to_effective_joints(new)
    ema = predicted.copy()
    for i in range(1, len(ema)):
        ema[i] = .5 * predicted[i] + .5 * ema[i - 1]
    assert np.mean(np.abs(new_effective[:, 0] - recorded)) < np.mean(np.abs(ema - recorded))
    assert np.linalg.norm(np.diff(new_effective[:, 0], n=2)) < np.linalg.norm(np.diff(ema, n=2))
    kept = [0, 1, 2, 10, 11, 19, 20]
    np.testing.assert_array_equal(new[:, kept], raw[:, kept])
    np.testing.assert_allclose(new_effective, smoothing.smooth_chunk(action))
    for i, row in enumerate(new):
        nearby = raw[max(0, i - 3):i + 4]
        assert np.all(row >= nearby.min(axis=0)) and np.all(row <= nearby.max(axis=0))


def test_wrapper_is_stateless_and_preserves_wire_contract():
    metadata = {"raw_action_dim": 23, "effective_action_dim": 18, "fps": 30, "action_horizon": 30}
    raw = np.tile(np.linspace(0, .01, num=30, dtype=np.float32)[:, None], (1, 23))
    raw[5, 21] += .02
    upstream = {"actions": raw, "policy_timing": {"infer_ms": 1.}}
    original = raw.copy()
    policy = smoothing.SmoothedBpxPolicy(SimpleNamespace(infer=lambda obs: upstream), metadata)
    result = policy.infer({})
    np.testing.assert_array_equal(result["actions"], smoothing.smooth_chunk(raw))
    np.testing.assert_array_equal(policy.infer({})["actions"], result["actions"])
    np.testing.assert_array_equal(upstream["actions"], original)
    assert policy.metadata["bpx_action_smoothing"] == smoothing.PROFILE
    assert "bpx_action_smoothing" not in metadata
    assert result["policy_timing"]["infer_ms"] == 1. and result["policy_timing"]["action_smoothing_ms"] >= 0
    for invalid in [np.full((30, 23), np.nan), np.zeros((30, 22)), np.zeros((30, 23), dtype=int)]:
        with pytest.raises(ValueError, match="finite floating"):
            smoothing.smooth_chunk(invalid)
    with pytest.raises(ValueError, match="30 Hz"):
        smoothing.SmoothedBpxPolicy(None, {**metadata, "fps": 50})


def test_pi05_studio_command_only_adds_flag_on_explicit_opt_in(tmp_path):
    from openpi.bpx_studio.commands import build_policy_serve

    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "params").mkdir(parents=True)
    (checkpoint / "assets").mkdir()
    data = {"openpi_root": str(Path(__file__).resolve().parents[3]),
            "config_name": "pi05_bpx_full_low_mem", "checkpoint_dir": str(checkpoint)}
    original = build_policy_serve(data)
    enabled = build_policy_serve({**data, "bpx_smooth_actions": True})
    assert "--bpx-smooth-actions" not in original.argv
    assert enabled.argv.count("--bpx-smooth-actions") == 1
    assert tuple(arg for arg in enabled.argv if arg != "--bpx-smooth-actions") == original.argv
    assert enabled.env == original.env and "--port=23789" in original.argv
