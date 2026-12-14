"""Opt-in BPX wire-action smoothing; no feedback, model, or ROS dependencies."""

from functools import lru_cache
import time

import numpy as np

from openpi.policies import bpx_constants as bpx


PROFILE = "bpx_curvature_v1"
CURVATURE_WEIGHT = 24.0  # for the BPX 30 Hz sampled action space
ENVELOPE_RADIUS = 3
RAW_DIMS = (*range(3, 10), *range(12, 19), 21, 22)
EFFECTIVE_DIMS = (*range(7), *range(8, 15), 16, 17)


@lru_cache(maxsize=16)
def _smoother(length: int) -> np.ndarray:
    eye = np.eye(length)
    d2 = np.diff(eye, n=2, axis=0)
    # min ||q - prediction||² + λ ||D² q||². All frames here are predictions
    # already available in the same chunk, not additional observations.
    operator = np.linalg.solve(eye + CURVATURE_WEIGHT * (d2.T @ d2), eye)
    operator.setflags(write=False)
    return operator


def smooth_chunk(actions: np.ndarray) -> np.ndarray:
    """Filter only arm/head positions and preserve raw waist and gripper slots."""
    source = np.asarray(actions)
    if (source.ndim != 2 or not 1 <= len(source) <= 256
            or source.shape[-1] not in (bpx.BPX_EFFECTIVE_DIM, bpx.BPX_RAW_DIM)
            or not np.issubdtype(source.dtype, np.floating) or not np.isfinite(source).all()):
        raise ValueError("BPX smoothing expects a finite floating-point 18D or 23D action chunk")
    if len(source) < 3:
        return source.copy()
    dims = RAW_DIMS if source.shape[-1] == bpx.BPX_RAW_DIM else EFFECTIVE_DIMS
    raw = source[:, dims].astype(np.float64)
    candidate = _smoother(len(raw)) @ raw
    if not np.isfinite(candidate).all():
        raise ValueError("BPX smoothing produced non-finite positions")
    # Project back to the local predicted envelope: no overshoot beyond nearby
    # targets. This is not a replacement for the robot's hardware limits.
    near = np.clip(np.arange(len(raw))[:, None] + np.arange(-ENVELOPE_RADIUS, ENVELOPE_RADIUS + 1), 0, len(raw) - 1)
    envelope = raw[near]
    result = source.copy()
    result[:, dims] = np.clip(candidate, envelope.min(axis=1), envelope.max(axis=1))
    return result


class SmoothedBpxPolicy:
    def __init__(self, policy, metadata):
        if (metadata.get("raw_action_dim"), metadata.get("effective_action_dim"), metadata.get("fps")) != (
            bpx.BPX_RAW_DIM, bpx.BPX_EFFECTIVE_DIM, bpx.BPX_FPS,
        ):
            raise ValueError("BPX inference smoothing is only available for the 30 Hz BPX raw-23 policy")
        self.policy = policy
        self.horizon = metadata["action_horizon"]
        self.metadata = {**metadata, "bpx_action_smoothing": PROFILE}

    def infer(self, obs):
        result = self.policy.infer(obs)
        started = time.monotonic()
        actions = np.asarray(result["actions"])
        if actions.shape != (self.horizon, bpx.BPX_RAW_DIM):
            raise ValueError(f"Unexpected BPX action shape for smoothing: {actions.shape}")
        actions = smooth_chunk(actions)
        timing = {**result.get("policy_timing", {}), "action_smoothing_ms": (time.monotonic() - started) * 1000}
        return {**result, "actions": actions, "policy_timing": timing}
