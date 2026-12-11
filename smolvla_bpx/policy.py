"""SmolVLA model setup and the existing BPX raw-action contract."""

import json
from pathlib import Path
import time

import numpy as np

from openpi.policies import bpx_constants as bpx
from smolvla_bpx.dataset import ACTION, CAMERAS, HORIZON, STATE, normalization


MODEL_ROOT = Path("/data/zk_ws/pi05_checkpoints")
SUBDIR = "smolvla_bpx"
BASE_REPO = "lerobot/smolvla_base"
BASE_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
VLM_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
VLM_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
CHECKPOINT_META = "bpx_smolvla.json"


def pretrained_assets(root: Path) -> tuple[Path, Path]:
    return root / SUBDIR / "_base" / BASE_REVISION, root / SUBDIR / "_base" / VLM_REVISION


def load_policy_config(source: Path, device):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    if not (source / "config.json").is_file():
        raise FileNotFoundError(f"Missing local SmolVLA config: {source / 'config.json'}")
    # The pinned LeRobot loader needs the registry base for the first pass:
    # “type” selects SmolVLAConfig, rather than being a field of that subclass.
    config = PreTrainedConfig.from_pretrained(source, local_files_only=True, cli_overrides=[f"--device={device}"])
    if not isinstance(config, SmolVLAConfig):
        raise ValueError(f"Expected a SmolVLA policy config: {source}")
    return config


def make_policy(source: Path, vlm: Path, stats: dict, device, *, warm_start: bool):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, load_smolvla

    if not (source / "model.safetensors").is_file() or not (vlm / "config.json").is_file():
        raise FileNotFoundError(f"Missing local SmolVLA weights/config or VLM assets: {source}, {vlm}")
    config = load_policy_config(source, device)
    # The policy file already contains the VLM weights; instantiate its architecture
    # and tokenizer from the pinned local snapshot rather than reaching the Hub.
    config.vlm_model_name = str(vlm)
    config.load_vlm_weights = False
    config.push_to_hub = False
    if warm_start:
        config.input_features = {
            STATE: PolicyFeature(type=FeatureType.STATE, shape=(bpx.BPX_EFFECTIVE_DIM,)),
            **{key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, *bpx.BPX_SOURCE_IMAGE_SHAPE[:2]))
               for key in CAMERAS.values()},
        }
        config.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(bpx.BPX_EFFECTIVE_DIM,))}
        config.chunk_size = config.n_action_steps = HORIZON
        config.adapt_to_pi_aloha = config.use_delta_joint_actions_aloha = False
    if (config.n_obs_steps != 1 or config.chunk_size != HORIZON or config.n_action_steps != HORIZON
            or config.adapt_to_pi_aloha or config.use_delta_joint_actions_aloha
            or tuple(config.input_features[STATE].shape) != (bpx.BPX_EFFECTIVE_DIM,)
            or tuple(config.action_feature.shape) != (bpx.BPX_EFFECTIVE_DIM,)
            or tuple(config.image_features) != tuple(CAMERAS.values())):
        raise ValueError("SmolVLA checkpoint does not match the BPX camera order / 18D / 30-step absolute-action contract")
    policy = SmolVLAPolicy(config, dataset_stats=normalization(stats))
    # v0.3.3's generic from_pretrained first loads the old 6D normalizer tensors.
    # Use its SmolVLA-specific loader directly to skip those buffers and preserve
    # the 18D BPX train-only statistics even on a later reload.
    load_smolvla(policy, source / "model.safetensors", device="cpu",
                 checkpoint_keys_mapping="model._orig_mod.//model.")
    return policy.to(device)


def load_checkpoint(path: Path, root: Path, device):
    path = path.expanduser().resolve()
    metadata = json.loads((path / CHECKPOINT_META).read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 1 or metadata.get("action_representation") != "bpx_absolute18":
        raise ValueError("Expected a BPX SmolVLA checkpoint created by this project")
    _, vlm = pretrained_assets(root)
    policy = make_policy(path, vlm, metadata["normalization"], device, warm_start=False)
    policy.eval()
    return policy, metadata


def _rgb_chw(image) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 3 and array.shape[0] == 3 and array.shape[-1] != 3:
        array = array.transpose(1, 2, 0)
    if array.ndim != 3 or array.shape[-1] != 3 or not all(0 < d <= 2048 for d in array.shape[:2]):
        raise ValueError("Expected bounded RGB camera image, HWC or CHW")
    if array.dtype == np.uint8:
        return array.transpose(2, 0, 1).astype(np.float32) / 255.0
    if not np.issubdtype(array.dtype, np.floating) or not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError("Expected uint8 RGB or finite RGB floats in [0, 1]")
    return np.array(array.transpose(2, 0, 1), dtype=np.float32, copy=True, order="C")


def decode_observation(obs: dict) -> dict:
    if not isinstance(obs, dict):
        raise ValueError("Expected a BPX observation dictionary")
    state = np.asarray(obs["qpos"], dtype=np.float32)
    if state.shape not in ((bpx.BPX_RAW_DIM,), (bpx.BPX_EFFECTIVE_DIM,)) or not np.isfinite(state).all():
        raise ValueError("Expected finite BPX qpos (23 raw or 18 effective)")
    task = obs["prompt"]
    if not isinstance(task, str) or not task.strip() or len(task) > 4096:
        raise ValueError("Expected a non-empty BPX prompt")
    images = obs["images"]
    return {
        STATE: np.array(bpx.to_effective_joints(state), copy=True),
        **{key: _rgb_chw(images[name]) for name, key in CAMERAS.items()},
        "task": [task],
    }


def encode_actions(actions) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float32)
    if actions.shape != (HORIZON, bpx.BPX_EFFECTIVE_DIM) or not np.isfinite(actions).all():
        raise ValueError(f"SmolVLA returned invalid BPX actions: {actions.shape}")
    raw = bpx.expand_bpx_actions(actions)
    if not np.isfinite(raw).all():
        raise ValueError("SmolVLA output contains non-finite commands")
    return raw


class BpxPolicy:
    def __init__(self, model, device):
        self.model = model
        self.device = device

    def predict(self, obs, *, noise=None):
        import torch

        batch = {key: value if key == "task" else torch.from_numpy(value).unsqueeze(0).to(self.device)
                 for key, value in decode_observation(obs).items()}
        with torch.inference_mode():
            actions = self.model.predict_action_chunk(batch, noise=noise).float().cpu().numpy()
        if actions.shape != (1, HORIZON, bpx.BPX_EFFECTIVE_DIM):
            raise ValueError(f"Expected one BPX action chunk, got {actions.shape}")
        return encode_actions(actions[0])

    def infer(self, obs):
        started = time.monotonic()
        return {"actions": self.predict(obs), "policy_timing": {"infer_ms": (time.monotonic() - started) * 1000}}
