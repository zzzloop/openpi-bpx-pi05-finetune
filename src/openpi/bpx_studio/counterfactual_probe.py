"""Offline Fig. 4 paired export for the BPX Pi05 Naive/QDFM comparison."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from openpi.bpx_studio.episode_replay import inspect_dataset
from openpi.policies import bpx_constants as bpx
from openpi.training.bpx_counterfactual import BASE_CONFIG, BIRCH_ABLATION_CONFIGS, QUAD_DIFF_CONFIG


FIGURE_FILES = {
    "attention.png": "image/png", "action_forks.png": "image/png",
    "fig4_arrays.npz": "application/octet-stream", "fig4.json": "application/json",
    "Oa_left_eye.png": "image/png", "Ob_left_eye.png": "image/png",
}
NUM_STEPS = 10


def snapshot(path):
    """Numeric observation only; never unpickle or treat an MP4 as a full observation."""
    with np.load(path, allow_pickle=False) as data:
        return validate_observation({"qpos": data["qpos"], "images": {key: data[key] for key in bpx.BPX_IMAGE_KEYS}})


def validate_observation(obs):
    state = np.asarray(obs["qpos"], dtype=np.float32)
    if state.shape not in {(bpx.BPX_EFFECTIVE_DIM,), (bpx.BPX_RAW_DIM,)} or not np.isfinite(state).all():
        raise ValueError("需要同一帧的 BPX 18/23 维 qpos（模型坐标，不是原始电机反馈）")
    images = {}
    for name in bpx.BPX_IMAGE_KEYS:
        image = np.asarray(obs["images"][name])
        if image.shape != bpx.BPX_SOURCE_IMAGE_SHAPE or image.dtype != np.uint8:
            raise ValueError(f"{name} 需要 640×360 uint8 RGB")
        images[name] = image
    return {"qpos": state, "images": images}


def _np(value):
    return np.asarray(value.detach().cpu().numpy() if hasattr(value, "detach") else value)


def _rgb(value):
    rgb = _np(value)
    if rgb.shape == (3, *bpx.BPX_SOURCE_IMAGE_SHAPE[:2]):
        rgb = np.moveaxis(rgb, 0, -1)
    if np.issubdtype(rgb.dtype, np.floating):
        if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
            raise ValueError("RGB floats must be in [0, 1]")
        rgb = np.rint(rgb * 255).astype(np.uint8)
    return rgb


def episode_observations(root, anchors, repo_id):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    records, fingerprint = inspect_dataset(root)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    observations = []
    for episode, frame in anchors:
        if not 0 <= episode < len(records) or not 0 <= frame < records[episode]["length"]:
            raise ValueError(f"Invalid episode/frame: {episode}/{frame}")
        fields = {"episode_index": episode, "episode_chunk": episode // info["chunks_size"]}
        paths = [info["data_path"].format(**fields)]
        paths += [info["video_path"].format(**fields, video_key=key)
                  for key, feature in info["features"].items() if feature.get("dtype") == "video"]
        for relative in paths:
            if not (root / relative).is_file():
                raise FileNotFoundError(root / relative)
        dataset = LeRobotDataset(repo_id, root=root, episodes=[episode],
                                 download_videos=False, video_backend="pyav")
        item = dataset[frame]
        if int(item["episode_index"]) != episode or int(item["frame_index"]) != frame:
            raise ValueError(f"LeRobot selected unexpected episode/frame for {episode}/{frame}")
        observations.append(validate_observation({
            "qpos": _np(item["observation.state"]),
            "images": {name: _rgb(item[f"observation.images.{name}"]) for name in bpx.BPX_IMAGE_KEYS},
        }))
    return observations, {"dataset": str(root), "metadata_sha256": fingerprint, "anchors": anchors}


def _norm_path(config, checkpoint):
    if (checkpoint / "model.safetensors").exists() or not (checkpoint / "params").is_dir():
        raise ValueError("Fig. 4 currently requires the BPX JAX checkpoints")
    return checkpoint / "assets" / (config.data.assets.asset_id or config.data.repo_id) / "norm_stats.json"


def _one_model(config, checkpoint, observations, prompts, noise, norm):
    import jax
    import jax.numpy as jnp

    from openpi import transforms
    from openpi.models.model import Observation
    from openpi.policies.policy_config import create_trained_policy
    from openpi.shared.nnx_utils import module_jit
    from openpi.training.bpx_stage2_transforms import extra_tokens

    policy = create_trained_policy(config, checkpoint, norm_stats=norm, sample_kwargs={"num_steps": NUM_STEPS})
    # Use the exact ordinary inference transforms, adding the mask at tokenization
    # (before padding the state). The serving policy itself is never modified.
    original = policy._input_transform
    diagnostic = transforms.compose(extra_tokens(original.transforms, "ccfa_ours"))
    probe = module_jit(policy._model.evaluation_task_attention)
    maps, actions, counts = [], [], []
    for index, scene in enumerate(observations):
        for prompt in prompts:
            obs = {**scene, "prompt": prompt}
            inputs = diagnostic(jax.tree.map(lambda x: x, obs))
            mask = inputs.pop("task_token_mask")
            count = int(np.count_nonzero(mask & inputs["tokenized_prompt_mask"]))
            if count < 1:
                raise ValueError("The task has no valid prompt tokens")
            batch = jax.tree.map(lambda x: jnp.asarray(x)[None], inputs)
            mass = np.asarray(probe(Observation.from_dict(batch), jnp.asarray(mask)[None]))[0] / count
            side = math.isqrt(mass.size)
            if side != 16 or mass.shape != (side * side,) or not np.isfinite(mass).all() or mass.sum() <= 0:
                raise ValueError("Invalid 16×16 PaliGemma left-eye attention map")
            wire = np.asarray(policy.infer(obs, noise=noise)["actions"])
            if wire.shape != (noise.shape[0], bpx.BPX_RAW_DIM) or not np.isfinite(wire).all():
                raise ValueError("Invalid decoded BPX action chunk")
            maps.append(mass.reshape(side, side))
            actions.append(bpx.to_effective_joints(wire))
            counts.append(count)
        print(f"[FIG4] {config.name} · layout {index + 1}/2 complete", flush=True)
    return np.stack(maps).reshape(2, 2, 16, 16), np.stack(actions).reshape(2, 2, -1, 18), np.asarray(counts).reshape(2, 2)


def evaluate(args):
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MPLBACKEND="Agg")
    print("[FIG4] Loading local inputs and model runtime; no robot connection", flush=True)
    tokenizer = Path(os.environ.get("OPENPI_DATA_HOME", "~/.cache/openpi")).expanduser() / "big_vision/paligemma_tokenizer.model"
    if not tokenizer.is_file():
        raise FileNotFoundError(f"Local tokenizer missing: {tokenizer}")
    from openpi.training.config import get_config
    from openpi.shared import normalize
    import jax

    configs = (get_config(BASE_CONFIG), get_config(args.qdfm_config))
    prompts = tuple(p.strip() for p in (args.l1, args.l2))
    if any(not p or not p.isascii() for p in prompts) or prompts[0] == prompts[1]:
        raise ValueError("Two distinct nonempty English prompts are required")
    if args.dataset is not None:
        anchors = [(args.oa_episode, args.oa_frame), (args.ob_episode, args.ob_frame)]
        if anchors[0][0] == anchors[1][0]:
            raise ValueError("Select distinct recorded episodes for the two layouts")
        observations, provenance = episode_observations(args.dataset, anchors, configs[0].data.repo_id)
    else:
        observations = [snapshot(path) for path in (args.oa_npz, args.ob_npz)]
        provenance = {"snapshot_paths": [str(args.oa_npz), str(args.ob_npz)]}
    if np.array_equal(observations[0]["images"]["left_eye"], observations[1]["images"]["left_eye"]):
        raise ValueError("Oa and Ob have identical left-eye images; verify the swapped layout")
    paths = (args.naive, args.qdfm)
    norm_paths = [_norm_path(cfg, cp) for cfg, cp in zip(configs, paths, strict=True)]
    raw = [path.read_bytes() for path in norm_paths]
    if json.loads(raw[0]) != json.loads(raw[1]):
        raise ValueError("Naive and QDFM do not have identical checkpoint normalization; choose the matched experiments")
    norm = normalize.load(norm_paths[0].parent)
    shapes = [(cfg.model.action_horizon, cfg.model.action_dim) for cfg in configs]
    if shapes[0] != shapes[1]:
        raise ValueError("Action horizons/dimensions differ between the two checkpoints")
    noise = np.random.default_rng(args.seed).standard_normal(shapes[0]).astype(np.float32)
    results = []
    for cfg, cp in zip(configs, paths, strict=True):
        print(f"[FIG4] Loading {cfg.name}: {cp}", flush=True)
        results.append(_one_model(cfg, cp, observations, prompts, noise, norm))
        gc.collect()
        jax.clear_caches()
    maps, actions, counts = (np.stack(part) for part in zip(*results, strict=True))
    write_figures(args.output, observations, prompts, noise, maps, actions, counts, {
        **provenance, "checkpoints": list(map(str, paths)), "configs": [cfg.name for cfg in configs],
        "norm_sha256": [hashlib.sha256(blob).hexdigest() for blob in raw], "seed": args.seed,
    })


def _overlay_grid(grid, rgb):
    """Undo the same letterbox geometry used by OpenPI ResizeImages(224,224)."""
    from PIL import Image

    height, width = rgb.shape[:2]
    ratio = max(width / 224, height / 224)
    rh, rw = int(height / ratio), int(width / ratio)
    y, x = (224 - rh) // 2, (224 - rw) // 2
    expanded = Image.fromarray(grid.astype(np.float32)).resize((224, 224), Image.Resampling.BILINEAR)
    return np.asarray(expanded.crop((x, y, x + rw, y + rh)).resize((width, height), Image.Resampling.BILINEAR))


def write_figures(output, observations, prompts, noise, maps, actions, counts, provenance):
    from matplotlib import pyplot as plt
    from PIL import Image

    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".fig4-") as temp:
        staged = Path(temp) / "result"
        staged.mkdir()
        rgb = np.stack([obs["images"]["left_eye"] for obs in observations])
        for label, image in zip(("Oa", "Ob"), rgb, strict=True):
            Image.fromarray(image).save(staged / f"{label}_left_eye.png")
        compared_config = provenance.get("configs", (BASE_CONFIG, QUAD_DIFF_CONFIG))[1]
        labels = ("Naive", BIRCH_ABLATION_CONFIGS.get(compared_config, "QDFM"))
        layouts = ("Oa", "Ob")
        fig, axes = plt.subplots(2, 4, figsize=(13, 4.8), constrained_layout=True)
        vmax = float(maps.max())
        for group, model_name in enumerate(labels):
            for layout, layout_name in enumerate(layouts):
                for command in range(2):
                    axis = axes[group, layout * 2 + command]
                    axis.imshow(rgb[layout])
                    heat = axis.imshow(_overlay_grid(maps[group, layout, command], rgb[layout]), alpha=.48,
                                       cmap="magma", vmin=0, vmax=vmax)
                    axis.set_title(f"{model_name} · {layout_name} L{command+1}")
                    axis.axis("off")
        fig.colorbar(heat, ax=axes, label="Attention mass (head sum / task-token count)", shrink=.85)
        fig.savefig(staged / "attention.png", dpi=160)
        plt.close(fig)

        t = np.arange(actions.shape[3]) / bpx.BPX_FPS
        # Difference between alternate commands at the same action step. Keep
        # radians and gripper coordinates on separate axes, never mix their units.
        diff = actions[:, :, 0] - actions[:, :, 1]
        fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), sharex=True, constrained_layout=True)
        for layout in range(2):
            for model, (label, color) in enumerate(zip(labels, ("#b85424", "#1a7859"), strict=True)):
                axes[layout, 0].plot(t, np.linalg.norm(diff[model, layout, :, :7], axis=-1), color=color, label=label)
                axes[layout, 1].plot(t, np.linalg.norm(diff[model, layout, :, 8:15], axis=-1), color=color, label=label)
                for dim, style in ((7, "-"), (15, "--")):
                    axes[layout, 2].plot(t, diff[model, layout, :, dim], color=color, linestyle=style,
                                         label=f"{label} {'L' if dim == 7 else 'R'}")
            axes[layout, 0].set_ylabel(f"{layouts[layout]} · L1 vs L2")
        for axis, title in zip(axes[0], ("Left arm Δ L2 norm (rad)", "Right arm Δ L2 norm (rad)",
                                         "Gripper signed Δ (BPX units)"), strict=True):
            axis.set_title(title)
            axis.legend(fontsize=8)
        for axis in axes.flat:
            axis.grid(alpha=.2)
        fig.supxlabel("Action-chunk time from the shared observation (s)")
        fig.savefig(staged / "action_forks.png", dpi=160)
        plt.close(fig)
        np.savez_compressed(staged / "fig4_arrays.npz", attention=maps, predicted_action=actions,
                            shared_noise=noise, task_token_count=counts, left_eye_rgb=rgb,
                            qpos=np.stack([bpx.to_effective_joints(obs["qpos"]) for obs in observations]),
                            left_wrist_rgb=np.stack([obs["images"]["left_wrist"] for obs in observations]),
                            right_wrist_rgb=np.stack([obs["images"]["right_wrist"] for obs in observations]),
                            model_labels=labels, layout_labels=layouts, prompts=prompts,
                            joint_names=bpx.BPX_EFFECTIVE_JOINT_NAMES)
        report = {"version": 1, **provenance, "prompts": prompts, "fps": bpx.BPX_FPS, "num_steps": NUM_STEPS,
                  "axis_order": [f"model({labels[0]},{labels[1]})", "layout(Oa,Ob)", "command(L1,L2)"],
                  "attention": "Last two language layers, task tokens to left-eye keys; summed heads / task-token count",
                  "shared_heat_scale": [0, vmax], "smoothing": False,
                  "scope": "One paired observation per layout; qualitative, neither causal attribution nor evidence of correct object selection"}
        (staged / "fig4.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        staged.rename(output)
    print(f"[FIG4] Export complete: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("naive", "qdfm", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("l1", "l2"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--qdfm-config", choices=(QUAD_DIFF_CONFIG, *BIRCH_ABLATION_CONFIGS), default=QUAD_DIFF_CONFIG)
    parser.add_argument("--dataset", type=Path)
    for layout in ("oa", "ob"):
        parser.add_argument(f"--{layout}-episode", type=int)
        parser.add_argument(f"--{layout}-frame", type=int, default=0)
        parser.add_argument(f"--{layout}-npz", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Use a new output directory")
    if args.dataset:
        if None in (args.oa_episode, args.ob_episode) or args.oa_npz or args.ob_npz:
            parser.error("Choose the dataset with two episode/frame anchors, or two NPZ snapshots")
    elif args.oa_npz is None or args.ob_npz is None:
        parser.error("Two complete observation NPZ snapshots are required without a dataset")
    evaluate(args)


if __name__ == "__main__":
    main()
