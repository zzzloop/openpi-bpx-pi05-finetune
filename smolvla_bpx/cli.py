"""Local, single-GPU BPX SmolVLA baseline: check, fine-tune, replay, serve."""

import argparse
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import random
import re
import tempfile
import time

import numpy as np

from openpi.policies import bpx_constants as bpx
from smolvla_bpx import monitoring as monitor
from smolvla_bpx import qdfm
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
    if getattr(args, "command", None) == "check" and args.method != "baseline":
        qdfm.reviewed_quads(release)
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


def _write_checkpoint(run_dir, step, policy, metadata, state):
    import torch

    destination = run_dir / f"{step:06d}"
    with tempfile.TemporaryDirectory(dir=run_dir, prefix=f".{step}.partial-") as tmp:
        staging = Path(tmp) / "checkpoint"
        policy.save_pretrained(staging)
        torch.save(state, staging / monitor.STATE_FILE)
        (staging / CHECKPOINT_META).write_text(
            json.dumps({**metadata, "step": step}, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        staging.rename(destination)
    print(f"Checkpoint: {destination}", flush=True)


def train(args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.name) or args.name == "_base":
        raise ValueError("Experiment name must be a single safe directory name")
    if getattr(args, "method", "baseline") != "baseline":
        if args.batch_size % 4 or args.steps < 4:
            raise ValueError("Paired recipes require BS divisible by 4 and at least 4 steps")
        if args.paired_smoke and (args.resume or args.batch_size != 8 or args.steps != 4):
            raise ValueError("Paired smoke must be a separate run with BS=8 and four updates")
    run_dir = args.store_root / SUBDIR / args.name
    if run_dir.is_symlink() or (args.resume and not run_dir.is_dir()):
        raise ValueError("Expected an existing local run for resume; symlinks are not allowed")
    run_dir.mkdir(parents=True, exist_ok=args.resume)
    # Prevent two terminals from appending to the same experiment on Linux.
    with (run_dir / ".train.lock").open("a") as lock:
        if os.name == "posix":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _train_run(args, run_dir)


def _train_run(args, run_dir):
    import torch

    release = _release(args)
    method = getattr(args, "method", "baseline")
    paired = method != "baseline"
    quads = qdfm.reviewed_quads(release) if paired else None
    device = _device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    dataset = open_dataset(release, release.split["train_episodes"])
    validation = open_dataset(release, release.split["validation_episodes"])
    stats = normalization(dataset.stats)
    base, vlm = pretrained_assets(args.store_root)
    if args.batch_size > len(dataset):
        raise ValueError("Batch size exceeds the training split")
    plan = monitor.protocol(release, args.eval_samples, args.seed, args.batch_size, args.eval_every)
    folder = run_dir / "monitoring"
    folder.mkdir(exist_ok=True)
    source = monitor.latest_checkpoint(run_dir) if args.resume else None
    previous = json.loads((source / CHECKPOINT_META).read_text(encoding="utf-8")) if source else None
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
        "schedule_steps": previous["schedule_steps"] if previous else args.steps,
        "workers": args.workers, "save_every": args.save_every, "eval_every": args.eval_every,
        "eval_samples": args.eval_samples, "train_frames": len(dataset), "sampler_version": "seed_plus_epoch_v1",
        "normalization": {key: {stat: values.tolist() for stat, values in fields.items()} for key, fields in stats.items()},
    }
    if paired:
        run_info.update(qdfm.recipe_metadata(release, method), paired_smoke=args.paired_smoke)
        if run_info["versions"]["lerobot"] != "0.3.3":
            raise ValueError("Paired recipes are bound to the LeRobot 0.3.3 prefix and attention contracts")
    elif source and previous.get("method", "baseline") != "baseline":
        raise ValueError("Cannot resume a paired checkpoint as the original SmolVLA baseline")
    if source:
        if args.steps <= int(source.name):
            raise ValueError(f"总 steps 要大于当前断点 {int(source.name)}")
        changed = [key for key, value in run_info.items() if key not in {"steps", "workers", "save_every"}
                   and previous.get(key) != value]
        if changed or json.loads((folder / "protocol.json").read_text(encoding="utf-8")) != plan:
            raise ValueError(f"Resume settings differ from the original run: {changed or ['validation protocol']}")
    policy = make_policy(source or base, vlm, stats, device, warm_start=not args.resume)
    if paired:
        qdfm.enable_text_qk(policy)
        print(f"SmolVLA {method} · 3 ordinary : 1 aligned · {args.batch_size // 4} quadruples per aligned step "
              "· last two text layers Q/K trainable", flush=True)
    policy.train()
    optimizer = policy.config.get_optimizer_preset().build(policy.get_optim_params())
    scheduler = policy.config.get_scheduler_preset().build(optimizer, run_info["schedule_steps"])
    completed, history, losses = 0, [], []
    if source:
        completed, history = monitor.restore(source, optimizer, scheduler, device)
        losses = monitor.resume_log(run_dir / "loss.jsonl", completed)
        monitor.publish_history(folder, history)
        print(f"Resumed model, optimizer, scheduler and sampling position from {source}", flush=True)
    else:
        monitor.save_json(folder / "protocol.json", plan)
    monitor.save_json(run_dir / "run.json", run_info)
    sampler = (qdfm.QuadBatches(release, quads, args.batch_size, args.seed, completed, args.steps,
                               smoke=args.paired_smoke) if paired
               else monitor.EpochBatches(len(dataset), args.batch_size, args.seed, completed))
    loader = torch.utils.data.DataLoader(
        qdfm.IndexedWindows(dataset) if paired else dataset, batch_sampler=sampler,
        num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    batches = iter(loader)
    print(f"Fixed eval: {len(plan['train'])} full windows per split, every {args.eval_every} updates", flush=True)
    started = time.monotonic()
    with (run_dir / "loss.jsonl").open("a", encoding="utf-8", buffering=1) as log:
        for step in range(completed + 1, args.steps + 1):
            try:
                raw = next(batches)
            except StopIteration:
                batches = iter(loader)
                raw = next(batches)
            optimizer.zero_grad(set_to_none=True)
            batch = _batch(raw, device)
            if step == completed + 1:
                valid = (~raw["action_is_pad"]).sum(dim=-1).tolist()
                print(f"First batch valid action steps (out of {HORIZON}): {valid}", flush=True)
            aligned = paired and step % 4 == 0
            if ("attention_edges" in raw) != aligned:
                raise ValueError("QDFM batch schedule and sampler disagree")
            components = {}
            if aligned and method == "qdfm":
                loss, components = qdfm.objective(policy, batch, raw["attention_edges"], verify=args.paired_smoke)
            else:
                loss = policy(batch)[0]
            value = float(loss.detach())
            if paired and not components:
                components = dict(cfm_loss=value, nc_dfm_loss=0., attn_sem_loss=0., attn_swap_loss=0.)
            if not np.isfinite(value):
                raise FloatingPointError(f"Non-finite SmolVLA loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), policy.config.optimizer_grad_clip_norm,
                                           error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            del batch, loss
            row = {"step": step, "loss": value, "lr": scheduler.get_last_lr()[0]}
            if paired:
                row.update(components, aligned=aligned)
            losses.append(value)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            if step == completed + 1 or step % 10 == 0 or step == args.steps:
                print(f"[{step}/{args.steps}] loss={value:.6g} elapsed={time.monotonic()-started:.1f}s", flush=True)
            if method == "qdfm" and aligned and (step == 4 or step % 20 == 0):
                print(f"[QDFM {step}] " + " ".join(f"{k}={v:.6g}" for k, v in components.items()), flush=True)
            regular = step % args.save_every == 0 or step == args.steps
            evaluate = step % args.eval_every == 0 or step == args.steps
            improved = False
            previous_best = None
            if evaluate:
                metrics = monitor.compare(policy, device, {"train": dataset, "validation": validation}, plan, _batch)
                improved = not history or metrics["val_loss"] < min(r["val_loss"] for r in history)
                if improved and history:
                    previous_best = monitor.summary(history)["checkpoint"]
                history.append({"step": step, **metrics})
                print(f"[eval {step}] train_ref={metrics['train_eval_loss']:.6g} val={metrics['val_loss']:.6g} "
                      f"gap={metrics['gap']:+.6g} best={improved}", flush=True)
            if regular or improved:
                parent = run_dir if regular else run_dir / monitor.BEST_DIR
                if parent.is_symlink():
                    raise ValueError("Checkpoint destination must not be a symlink")
                parent.mkdir(exist_ok=True)
                reason = ("final" if step == args.steps else "periodic") if regular else "validation_best"
                if improved:
                    history[-1]["checkpoint"] = (parent / f"{step:06d}").relative_to(run_dir).as_posix()
                print(f"[save {step}] {reason}" + (" + validation_best" if regular and improved else ""), flush=True)
                _write_checkpoint(parent, step, policy, {**run_info, "save_reason": reason},
                                  monitor.training_state(optimizer, scheduler, step, history, device))
            if evaluate:
                monitor.publish_history(folder, history)
                if improved and previous_best:
                    try:
                        monitor.retire_superseded_best(run_dir, previous_best, history[-1]["checkpoint"])
                    except (OSError, ValueError) as exc:
                        logging.warning("Could not retire previous validation best: %s", exc)
                if monitor.summary(history)["warning"]:
                    logging.warning(monitor.summary(history)["warning"])
            if step == completed + 1 or evaluate or regular or step % 50 == 0:
                monitor.write_curves(folder, losses, history, method=method)
                if step == completed + 1 or evaluate or regular:
                    monitor.write_preview(folder, raw, step)
            if step == completed + 1 or evaluate or regular or step % 10 == 0 or aligned:
                if method == "qdfm" and aligned:
                    monitor.save_json(folder / "last_quad.json", row)
                monitor.save_json(folder / "progress.json", {**row, "total_steps": args.steps,
                                  "samples": step * args.batch_size, "equivalent_epochs": step * args.batch_size / len(dataset)})
            del raw


def _replay_prediction(item, episode, frame, seed, device, policy):
    import torch

    obs = {"qpos": item[STATE].numpy(), "prompt": item["task"],
           "images": {name: item[f"observation.images.{name}"].numpy() for name in CAMERAS}}
    generator = torch.Generator(device=device).manual_seed(seed + (episode << 32) + frame)
    noise = torch.randn((1, HORIZON, policy.model.config.max_action_dim), device=device, generator=generator)
    started = time.monotonic()
    actions = policy.predict(obs, noise=noise)
    return actions, (time.monotonic() - started) * 1000


def _replay_policy(args, release):
    device = _device(args.device)
    model, meta = load_checkpoint(args.checkpoint, args.store_root, device)
    if (meta["dataset_metadata_sha256"] != release.metadata_sha256 or meta["split_sha256"] != release.split_sha256):
        raise ValueError("Replay split does not match the training checkpoint")
    return BpxPolicy(model, device), device


def replay(args):
    release = _release(args)
    policy, device = _replay_policy(args, release)
    episodes = sorted(args.episodes or release.split["validation_episodes"])
    if not set(episodes) <= set(release.split["validation_episodes"]) or len(set(episodes)) != len(episodes):
        raise ValueError("Replay requires distinct episode indices from the validation split")
    dataset = open_dataset(release, episodes)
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
            actions, ms = _replay_prediction(item, episode, frame, args.seed, device, policy)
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


def replay_trajectory(args):
    from smolvla_bpx import trajectory

    release = _release(args)
    episode = args.episode
    if episode not in release.split["validation_episodes"]:
        raise ValueError("Trajectory replay requires an episode from the validation split")
    if not 1 <= args.stride <= HORIZON:
        raise ValueError(f"Replay stride must be between 1 and {HORIZON}")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    policy, device = _replay_policy(args, release)
    dataset = open_dataset(release, [episode])
    length = release.episodes[episode]["length"]
    chunks = (length + args.stride - 1) // args.stride
    print(f"Offline episode {episode}: {length} frames, {chunks} predictions (stride={args.stride})", flush=True)

    def progress(done, total):
        if done == total or done // args.stride % 10 == 1:
            print(f"Trajectory replay: {done}/{total} frames", flush=True)

    target, predicted, curvature, tasks = trajectory.collect(
        dataset, episode, length, args.stride,
        lambda item, frame: _replay_prediction(item, episode, frame, args.seed, device, policy)[0], progress,
    )
    trajectory.write(args.output, target, predicted, curvature,
                     checkpoint=args.checkpoint.resolve(), episode=episode,
                     fps=release.info["fps"], stride=args.stride, tasks=tasks, split_sha256=release.split_sha256,
                     seed=args.seed)
    print(f"Trajectory plots: {args.output / 'trajectory.png'}", flush=True)


def serve(args):
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    device = _device(args.device)
    model, _ = load_checkpoint(args.checkpoint, args.store_root, device)
    policy = BpxPolicy(model, device)
    metadata = {"policy": "smolvla_bpx", "raw_action_dim": bpx.BPX_RAW_DIM,
                "effective_action_dim": bpx.BPX_EFFECTIVE_DIM, "action_horizon": HORIZON, "fps": bpx.BPX_FPS}
    if args.bpx_smooth_actions:
        from openpi.policies.bpx_action_smoothing import SmoothedBpxPolicy

        policy = SmoothedBpxPolicy(policy, metadata)
        metadata = policy.metadata
        print(f"BPX action smoothing enabled: {metadata['bpx_action_smoothing']}", flush=True)
    else:
        print("BPX action smoothing disabled: sending raw predictions", flush=True)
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
    trace = commands.add_parser("trajectory", help="Plot recorded vs predicted actions for a held-out episode")
    server = commands.add_parser("serve", help="Serve the existing BPX wire protocol")
    for command in (fit, check):
        command.add_argument("--method", choices=qdfm.METHODS, default="baseline")
    fit.add_argument("--paired-smoke", action="store_true", help="Check reviewed edges and gradients in a 4-step test")
    for command in (check, fit, evaluate, trace):
        command.add_argument("--release", type=Path, default=RELEASE)
        command.add_argument("--dataset-root", type=Path)
        command.add_argument("--split", type=Path)
    for command in (fit, evaluate, trace, server):
        command.add_argument("--device", default="cuda")
    fit.add_argument("--name", required=True)
    fit.add_argument("--steps", type=_positive, default=10000)
    fit.add_argument("--batch-size", type=_positive, default=4)
    fit.add_argument("--workers", type=int, default=4)
    fit.add_argument("--save-every", type=_positive, default=2000)
    fit.add_argument("--eval-every", type=_positive, default=250)
    fit.add_argument("--eval-samples", type=_positive, default=24)
    fit.add_argument("--resume", action="store_true", help="Continue from the latest complete checkpoint of --name")
    for command in (fit, evaluate, trace):
        command.add_argument("--seed", type=int, default=42)
    for command in (evaluate, trace, server):
        command.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--samples-per-episode", type=_positive, default=8)
    evaluate.add_argument("--episodes", nargs="+", type=int)
    evaluate.add_argument("--output", type=Path, required=True)
    trace.add_argument("--episode", type=int, required=True)
    trace.add_argument("--stride", type=_positive, default=HORIZON)
    trace.add_argument("--output", type=Path, required=True, help="New output directory for PNG, CSV and metadata")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=_positive, default=23789)
    server.add_argument("--bpx-smooth-actions", action=argparse.BooleanOptionalAction, default=True,
                        help="Arm/head trajectory smoothing (on by default; disable for raw output)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    args.store_root = args.store_root.expanduser().resolve()
    if args.command != "check" and not args.store_root.is_dir():
        parser.error(f"Checkpoint root is missing; check mounted model disk: {args.store_root}")
    if args.command == "train" and args.workers < 0:
        parser.error("--workers must not be negative")
    if args.command != "fetch":
        os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    actions = {"fetch": fetch_assets, "check": _release, "train": train, "eval": replay, "trajectory": replay_trajectory,
               "serve": serve}
    actions[args.command](args)


if __name__ == "__main__":
    main()
