"""Local, single-GPU BPX SmolVLA baseline: check, fine-tune, replay, serve."""

import argparse
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import time

import numpy as np

from openpi.policies import bpx_constants as bpx
from smolvla_bpx.dataset import ACTION, CAMERAS, HORIZON, RELEASE, REPO_ID, STATE
from smolvla_bpx.dataset import inspect_release, normalization, open_dataset
from smolvla_bpx.policy import BASE_REPO, BASE_REVISION, CHECKPOINT_META, MODEL_ROOT, SUBDIR, VLM_REPO, VLM_REVISION
from smolvla_bpx.policy import BpxPolicy, load_checkpoint, make_policy, pretrained_assets


def fetch_assets(args):
    from huggingface_hub import snapshot_download

    base, vlm = pretrained_assets(args.store_root)
    snapshot_download(BASE_REPO, revision=BASE_REVISION, local_dir=base,
                      allow_patterns=["config.json", "model.safetensors"], token=False)
    snapshot_download(VLM_REPO, revision=VLM_REVISION, local_dir=vlm,
                      allow_patterns=["*.json", "merges.txt"], ignore_patterns=["onnx/*"], token=False)
    print(f"Local assets ready: {base}, {vlm}", flush=True)


def _release(args):
    split = args.split or args.release / "reports/validation_split.json"
    location = args.dataset_root or args.release / REPO_ID
    release = inspect_release(location, split)
    print(f"BPX v2.1 · {location} · {len(release.split['train_episodes'])} train / "
          f"{len(release.split['validation_episodes'])} validation · {release.info['fps']} Hz", flush=True)
    return release


def _device(requested):
    import torch

    if requested == "cpu":
        return torch.device("cpu")
    if not re.fullmatch(r"cuda(:[0-9]+)?", requested) or not torch.cuda.is_available():
        raise ValueError("A working CUDA device is required; use --device cpu only for diagnostics")
    device = torch.device(requested)
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device is outside CUDA_VISIBLE_DEVICES: {requested}")
    return device


def _batch(raw, device):
    pad = raw.get("action_is_pad")
    if pad is None or tuple(pad.shape) != (len(raw[ACTION]), HORIZON):
        raise ValueError(f"Expected a {HORIZON}-step padding mask for every training sample")
    if bool(pad[:, 0].any()):
        raise ValueError("The first action must be valid in every episode window; refusing to train on a misaligned batch")
    batch = {
        STATE: raw[STATE].to(device, non_blocking=True),
        ACTION: raw[ACTION].to(device, non_blocking=True),
        "task": raw["task"],
        **{dest: raw[f"observation.images.{src}"].to(device, non_blocking=True) for src, dest in CAMERAS.items()},
        # v0.3.3 dataset and SmolVLA forward use different spellings.
        "actions_id_pad": pad.to(device, non_blocking=True),
    }
    return batch


def _write_checkpoint(run_dir, step, policy, metadata):
    destination = run_dir / f"{step:06d}"
    with tempfile.TemporaryDirectory(dir=run_dir, prefix=f".{step}.partial-") as tmp:
        staging = Path(tmp) / "checkpoint"
        policy.save_pretrained(staging)
        (staging / CHECKPOINT_META).write_text(
            json.dumps({**metadata, "step": step}, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        staging.rename(destination)
    print(f"Checkpoint: {destination}", flush=True)


def train(args):
    import torch

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.name) or args.name == "_base":
        raise ValueError("Experiment name must be a single safe directory name")
    release = _release(args)
    device = _device(args.device)
    torch.manual_seed(args.seed)
    dataset = open_dataset(release, release.split["train_episodes"])
    stats = normalization(dataset.stats)
    base, vlm = pretrained_assets(args.store_root)
    policy = make_policy(base, vlm, stats, device, warm_start=True)
    policy.train()
    if args.batch_size > len(dataset):
        raise ValueError("Batch size exceeds the training split")
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True,
        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    optimizer = policy.config.get_optimizer_preset().build(policy.get_optim_params())
    scheduler = policy.config.get_scheduler_preset().build(optimizer, args.steps)
    run_dir = args.store_root / SUBDIR / args.name
    run_dir.mkdir(parents=True, exist_ok=False)
    run_info = {
        "schema_version": 1,
        "action_representation": "bpx_absolute18",
        "output_shape": [HORIZON, bpx.BPX_RAW_DIM],
        "fps": release.info["fps"],
        "cameras": CAMERAS,
        "dataset_root": str(release.root),
        "dataset_metadata_sha256": release.metadata_sha256,
        "split_sha256": release.split_sha256,
        "train_episode_ids": release.split["train_episodes"],
        "validation_episode_ids": release.split["validation_episodes"],
        "sampling": "uniform shuffled train frames; no four-role schedule or forced old replay ratio",
        "base": {"repo": BASE_REPO, "revision": BASE_REVISION},
        "vlm_assets": {"repo": VLM_REPO, "revision": VLM_REVISION},
        "versions": {name: version(name) for name in ("lerobot", "torch", "transformers", "av")},
        "seed": args.seed, "batch_size": args.batch_size, "steps": args.steps,
        "normalization": {key: {stat: values.tolist() for stat, values in fields.items()} for key, fields in stats.items()},
    }
    (run_dir / "run.json").write_text(json.dumps(run_info, indent=2, allow_nan=False), encoding="utf-8")
    batches = iter(loader)
    started = time.monotonic()
    with (run_dir / "loss.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(1, args.steps + 1):
            try:
                raw = next(batches)
            except StopIteration:
                batches = iter(loader)
                raw = next(batches)
            optimizer.zero_grad(set_to_none=True)
            batch = _batch(raw, device)
            if step == 1:
                valid = (~raw["action_is_pad"]).sum(dim=-1).tolist()
                print(f"First batch valid action steps (out of {HORIZON}): {valid}", flush=True)
            loss, _ = policy(batch)
            value = float(loss.detach())
            if not np.isfinite(value):
                raise FloatingPointError(f"Non-finite SmolVLA loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), policy.config.optimizer_grad_clip_norm,
                                           error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            row = {"step": step, "loss": value, "lr": scheduler.get_last_lr()[0]}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            if step == 1 or step % 50 == 0:
                print(f"[{step}/{args.steps}] loss={value:.6g} elapsed={time.monotonic()-started:.1f}s", flush=True)
            if step % args.save_every == 0 or step == args.steps:
                _write_checkpoint(run_dir, step, policy, run_info)


def replay(args):
    import torch

    release = _release(args)
    device = _device(args.device)
    model, meta = load_checkpoint(args.checkpoint, args.store_root, device)
    if (meta["dataset_metadata_sha256"] != release.metadata_sha256 or meta["split_sha256"] != release.split_sha256):
        raise ValueError("Replay split does not match the training checkpoint")
    episodes = sorted(args.episodes or release.split["validation_episodes"])
    if not set(episodes) <= set(release.split["validation_episodes"]) or len(set(episodes)) != len(episodes):
        raise ValueError("Replay requires distinct episode indices from the validation split")
    dataset = open_dataset(release, episodes)
    policy = BpxPolicy(model, device)
    rows = []
    indices = dataset.episode_data_index["from"].tolist()
    groups = {"arm_rad": [*range(7), *range(8, 15)], "gripper_bpx_units": [7, 15], "head_rad": [16, 17]}
    for episode, offset in zip(episodes, indices, strict=True):
        record = release.episodes[episode]
        last = record["length"] - HORIZON
        if last < 0:
            continue
        for frame in np.linspace(0, last, min(args.samples_per_episode, last + 1), dtype=int).tolist():
            item = dataset[offset + frame]
            if int(item["episode_index"]) != episode or bool(item["action_is_pad"].any()):
                raise ValueError(f"Expected a complete held-out action window: episode {episode}, frame {frame}")
            obs = {"qpos": item[STATE].numpy(), "prompt": item["task"],
                   "images": {name: item[f"observation.images.{name}"].numpy() for name in CAMERAS}}
            generator = torch.Generator(device=device).manual_seed(args.seed + (episode << 32) + frame)
            noise = torch.randn((1, HORIZON, model.config.max_action_dim), device=device, generator=generator)
            started = time.monotonic()
            actions = policy.predict(obs, noise=noise)
            ms = (time.monotonic() - started) * 1000
            distance = np.abs(bpx.to_effective_joints(actions) - item[ACTION].numpy())
            row = {"episode": episode, "frame": frame, "task": item["task"], "infer_ms": ms}
            for label, dims in groups.items():
                row[f"first_mae_{label}"] = float(distance[0, dims].mean())
                row[f"chunk_mae_{label}"] = float(distance[:, dims].mean())
            rows.append(row)
    if not rows:
        raise ValueError("No complete held-out 30-frame action windows")
    metrics = [k for k in rows[0] if k.startswith(("first_mae_", "chunk_mae_"))]
    summary = {key: float(np.mean([row[key] for row in rows])) for key in metrics}
    summary["median_infer_ms"] = float(np.median([row["infer_ms"] for row in rows]))
    payload = {"checkpoint": str(args.checkpoint.resolve()), "split_sha256": release.split_sha256,
               "output_shape": [HORIZON, bpx.BPX_RAW_DIM], "seed": args.seed, "summary": summary, "samples": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(summary), flush=True)
    print(f"Replay results: {args.output}", flush=True)


def serve(args):
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    device = _device(args.device)
    model, _ = load_checkpoint(args.checkpoint, args.store_root, device)
    policy = BpxPolicy(model, device)
    metadata = {"policy": "smolvla_bpx", "raw_action_dim": bpx.BPX_RAW_DIM,
                "effective_action_dim": bpx.BPX_EFFECTIVE_DIM, "action_horizon": HORIZON, "fps": bpx.BPX_FPS}
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=metadata).serve_forever()


def _positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store-root", type=Path, default=MODEL_ROOT, help="Existing mounted checkpoint root")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="One-time download of public model/tokenizer assets")
    check = commands.add_parser("check", help="Verify local files and the existing validation split")
    fit = commands.add_parser("train", help="Directly fine-tune SmolVLA without a Stage-1 run")
    evaluate = commands.add_parser("eval", help="Offline replay on the validation split; never sends robot commands")
    server = commands.add_parser("serve", help="Serve the existing BPX wire protocol")
    for command in (check, fit, evaluate):
        command.add_argument("--release", type=Path, default=RELEASE)
        command.add_argument("--dataset-root", type=Path)
        command.add_argument("--split", type=Path)
    for command in (fit, evaluate, server):
        command.add_argument("--device", default="cuda")
    fit.add_argument("--name", required=True)
    fit.add_argument("--steps", type=_positive, default=10000)
    fit.add_argument("--batch-size", type=_positive, default=4)
    fit.add_argument("--workers", type=int, default=4)
    fit.add_argument("--save-every", type=_positive, default=2000)
    for command in (fit, evaluate):
        command.add_argument("--seed", type=int, default=42)
    for command in (evaluate, server):
        command.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--samples-per-episode", type=_positive, default=8)
    evaluate.add_argument("--episodes", nargs="+", type=int)
    evaluate.add_argument("--output", type=Path, required=True)
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=_positive, default=23789)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    args.store_root = args.store_root.expanduser().resolve()
    if args.command in ("train", "fetch", "eval", "serve") and not args.store_root.is_dir():
        parser.error(f"Checkpoint root is missing; check mounted model disk: {args.store_root}")
    if args.command == "train" and args.workers < 0:
        parser.error("--workers must not be negative")
    if args.command != "fetch":
        os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    actions = {"fetch": fetch_assets, "check": _release, "train": train, "eval": replay, "serve": serve}
    actions[args.command](args)


if __name__ == "__main__":
    main()
