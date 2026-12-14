"""Read-only fixed-window validation and on-disk diagnostics for BPX SmolVLA."""

import json
import math
from pathlib import Path
import random
import tempfile

import numpy as np

from smolvla_bpx.dataset import ACTION, CAMERAS, HORIZON


PLOTS = ("loss_trend_latest.png", "generalization_latest.png", "camera_views_latest.png", "action_targets_latest.png")
STATE_FILE = "training_state.pt"
BEST_DIR = "validation_best"
CHECKPOINT_FILES = (STATE_FILE, "config.json", "model.safetensors", "bpx_smolvla.json")


def atomic_write(path, writer):
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".writing-") as tmp:
        staged = Path(tmp) / path.name
        writer(staged)
        staged.replace(path)


def save_json(path, value):
    atomic_write(path, lambda p: p.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
                                             encoding="utf-8"))


def windows(release, episodes, count, seed):
    """Balance episodes and sample only complete 30-step windows, without replacement."""
    rng = random.Random(seed)
    ranges = {}
    offset = 0
    for episode in sorted(episodes):
        length = release.episodes[episode]["length"]
        available = length - HORIZON + 1
        if available > 0:
            ranges[episode] = (offset, rng.sample(range(available), min(count, available)))
        offset += length
    if not ranges:
        raise ValueError("No complete action windows in the requested split")
    selected = []
    while ranges and len(selected) < count:
        order = list(ranges)
        rng.shuffle(order)
        for episode in order:
            start, frames = ranges[episode]
            frame = frames.pop()
            selected.append({"episode": episode, "frame": frame, "offset": start + frame})
            if not frames:
                del ranges[episode]
            if len(selected) == count:
                break
    return selected


def protocol(release, count, seed, batch_size, interval):
    train, valid = (sorted(release.split[key]) for key in ("train_episodes", "validation_episodes"))
    if set(train) & set(valid):
        raise ValueError("Training and validation episodes overlap")
    reference = windows(release, train, count, seed)
    heldout = windows(release, valid, count, seed + 1)
    n = min(len(reference), len(heldout))
    return {"version": 1, "train": reference[:n], "validation": heldout[:n], "noise_seed": seed + 2,
            "eval_batch": min(4, batch_size, n), "interval": interval, "split_sha256": release.split_sha256}


def compare(policy, device, datasets, plan, prepare):
    """Run the original forward in eval mode, restoring training mode and random streams."""
    import torch

    was_training = policy.training
    py_state, np_state = random.getstate(), np.random.get_state()
    results = {}
    try:
        policy.eval()
        with torch.no_grad(), torch.random.fork_rng():
            for side, dataset in datasets.items():
                total = 0.
                items = plan[side]
                for start in range(0, len(items), plan["eval_batch"]):
                    examples = []
                    for row in items[start:start + plan["eval_batch"]]:
                        sample = dataset[row["offset"]]
                        if (int(sample["episode_index"]) != row["episode"]
                                or int(sample["frame_index"]) != row["frame"] or bool(sample["action_is_pad"].any())):
                            raise ValueError(f"Invalid {side} window at {row}")
                        examples.append(sample)
                    batch = prepare(torch.utils.data.default_collate(examples), device)
                    # v0.3.3 samples both flow time and noise inside forward.
                    torch.manual_seed(plan["noise_seed"] + start)
                    loss, _ = policy(batch)
                    value = float(loss.detach())
                    if not math.isfinite(value):
                        raise FloatingPointError(f"Nonfinite {side} loss")
                    total += value * len(examples)
                results[side] = total / len(items)
    finally:
        policy.train(was_training)
        random.setstate(py_state)
        np.random.set_state(np_state)
    return {"train_eval_loss": results["train"], "val_loss": results["validation"],
            "gap": results["validation"] - results["train"]}


def summary(history):
    best = min(history, key=lambda r: r["val_loss"])
    first, last = history[max(0, len(history) - 3)], history[-1]
    return {"best_step": best["step"], "best_val_loss": best["val_loss"],
            "checkpoint": best.get("checkpoint", f"{best['step']:06d}"), "latest": history[-1],
            "warning": ("连续两次验证损失上升，训练参考损失下降；存在过拟合迹象，建议比较较早权重。"
                        if len(history) >= 3 and first["val_loss"] < history[-2]["val_loss"] < last["val_loss"]
                        and first["train_eval_loss"] > last["train_eval_loss"] else "")}


def _chart(draw, bounds, curves, title, best_step=None, *, boundaries=(), legend_spacing=118):
    x, y, width, height = bounds
    left, top, right, bottom = x + 72, y + 41, x + width - 28, y + height - 28
    draw.text((x + 10, y + 4), title, fill="#173a42")
    x_lo, x_hi = min(min(s) for s, *_ in curves), max(max(s) for s, *_ in curves)
    y_lo, y_hi = min(min(v) for _, v, *_ in curves), max(max(v) for _, v, *_ in curves)
    padding = max((y_hi - y_lo) * .08, abs(y_hi) * .001, 1e-8)
    y_lo -= padding
    y_hi += padding

    def xp(step):
        return left + (step - x_lo) * (right - left) / max(1, x_hi - x_lo)

    for i in range(4):
        pos = top + i * (bottom - top) / 3
        draw.line((left, pos, right, pos), fill="#dbe6e8")
        draw.text((x + 3, pos - 6), f"{y_hi - i * (y_hi - y_lo) / 3:.4g}", fill="#375461")
    if best_step is not None:
        draw.line((xp(best_step), top, xp(best_step), bottom), fill="#73826a", width=2)
    for step in boundaries:
        draw.line((xp(step), top, xp(step), bottom), fill="#dbe6e8")
    for i, (steps, values, color, label) in enumerate(curves):
        draw.text((left + legend_spacing * i, y + 21), label, fill=color)
        points = [(xp(s), bottom - (v - y_lo) * (bottom - top) / (y_hi - y_lo))
                  for s, v in zip(steps, values, strict=True)]
        draw.line(points, fill=color, width=2)
        if len(points) < 60:
            for px, py in points:
                draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=color)
    for s in sorted(set(np.linspace(x_lo, x_hi, 5, dtype=int).tolist())):
        draw.text((xp(s) - 8, bottom + 6), str(s), fill="#375461")


def write_curves(folder, losses, history, *, method="baseline"):
    from PIL import Image, ImageDraw

    loss_plot = Image.new("RGB", (1060, 320), "white")
    _chart(ImageDraw.Draw(loss_plot), (0, 0, *loss_plot.size),
           [(list(range(1, len(losses) + 1)), losses, "#17655c", "Train loss")],
           "QDFM total loss / 3 ordinary : 1 aligned" if method == "qdfm" else "Training / raw loss by update")
    atomic_write(folder / PLOTS[0], loss_plot.save)
    if not history:
        return
    image = Image.new("RGB", (1060, 350), "white")
    draw = ImageDraw.Draw(image)
    steps = [r["step"] for r in history]
    best = summary(history)["best_step"]
    _chart(draw, (0, 0, 530, 350),
           [(steps, [r["train_eval_loss"] for r in history], "#1361a2", "Train (eval)"),
            (steps, [r["val_loss"] for r in history], "#be4a14", "Validation")],
           f"Fixed windows / best validation step: {best}", best)
    _chart(draw, (530, 0, 530, 350),
           [(steps, [r["gap"] for r in history], "#755495", "Loss gap")], "Validation - train (eval)", best)
    atomic_write(folder / PLOTS[1], image.save)


def write_preview(folder, raw, step):
    from PIL import Image, ImageDraw

    sample = {key: int(raw[key][0]) for key in ("episode_index", "frame_index")}
    sample.update(step=step, task=raw["task"][0])
    images = Image.new("RGB", (1080, 242), "white")
    draw = ImageDraw.Draw(images)
    for i, name in enumerate(CAMERAS):
        rgb = raw[f"observation.images.{name}"][0].detach().cpu().numpy().transpose(1, 2, 0)
        thumbnail = Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8)).resize((352, 198))
        images.paste(thumbnail, (4 + i * 360, 25))
        draw.text((4 + i * 360, 5), name, fill="#173a42")
    draw.text((4, 225), f"Update {step} / episode {sample['episode_index']} / frame {sample['frame_index']}", fill="#173a42")
    atomic_write(folder / PLOTS[2], images.save)
    chart = Image.new("RGB", (1080, 940), "white")
    draw = ImageDraw.Draw(chart)
    targets = raw[ACTION][0][~raw["action_is_pad"][0]].detach().cpu().numpy()
    names = [f"{arm} J{i} (rad)" for arm in ("L", "R") for i in range(1, 8)]
    names.insert(7, "L gripper (BPX)")
    names += ["R gripper (BPX)", "Head 1 (rad)", "Head 2 (rad)"]
    for d, name in enumerate(names):
        _chart(draw, ((d % 3) * 360, (d // 3) * 155, 360, 155),
               [(list(range(len(targets))), targets[:, d].tolist(), "#17655c", "Target")], name)
    atomic_write(folder / PLOTS[3], chart.save)
    sample["valid_target_steps"] = len(targets)
    save_json(folder / "preview.json", sample)
    # Keep the sample, instruction and absolute targets together for later inspection.
    archived = folder / "samples" / f"{step:06d}"
    archived.mkdir(parents=True, exist_ok=True)
    for name in PLOTS[2:]:
        atomic_write(archived / name.replace("_latest", ""), lambda p: p.write_bytes((folder / name).read_bytes()))
    save_json(archived / "sample.json", {**sample, "action_targets": targets.tolist()})


class EpochBatches:
    """Index the shuffled epoch by completed updates, independent of worker prefetch."""

    def __init__(self, frames, batch, seed, completed):
        self.frames, self.batch, self.seed = frames, batch, seed
        self.per_epoch = frames // batch
        self.epoch, self.skip = divmod(completed, self.per_epoch)

    def __iter__(self):
        import torch

        epoch, skip = self.epoch, self.skip
        self.epoch, self.skip = epoch + 1, 0
        generator = torch.Generator().manual_seed(self.seed + epoch)
        indices = torch.randperm(self.frames, generator=generator).tolist()
        for index in range(skip, self.per_epoch):
            yield indices[index * self.batch:(index + 1) * self.batch]


def training_state(optimizer, scheduler, step, history, device):
    import torch

    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    return {"version": 1, "step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "numpy_rng": (algorithm, keys.tolist(), position, has_gauss, cached),
            "python_rng": random.getstate(), "history": history}


def restore(path, optimizer, scheduler, device):
    import torch

    state = torch.load(path / STATE_FILE, map_location="cpu", weights_only=True)
    if state["version"] != 1 or state["step"] != int(path.name):
        raise ValueError("Checkpoint training state and directory step do not match")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    algorithm, keys, position, has_gauss, cached = state["numpy_rng"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    random.setstate(state["python_rng"])
    return state["step"], state["history"]


def checkpoint_dirs(run):
    for parent in (run, run / BEST_DIR):
        if parent.is_dir() and not parent.is_symlink():
            for path in parent.iterdir():
                if path.name.isdigit() and not path.is_symlink() and path.is_dir():
                    yield path


def latest_checkpoint(run):
    paths = [p for p in checkpoint_dirs(run)
             if all((p / name).is_file() and not (p / name).is_symlink() for name in CHECKPOINT_FILES)]
    if not paths:
        raise ValueError("未发现可续训的完整断点。旧版仅有权重，不能恢复优化器。")
    return max(paths, key=lambda p: int(p.name))


def retire_superseded_best(run, previous, current):
    """Only retire a managed, off-cycle winner after its replacement is committed."""
    if not previous or previous == current:
        return
    parent = run / BEST_DIR
    parts = previous.split("/")
    if len(parts) != 2 or parts[0] != BEST_DIR or not parts[1].isdigit():
        return  # Never touch legacy, periodic or final numeric directories.
    old, new = parent / parts[1], run / current
    if (parent.is_symlink() or old.is_symlink() or new.is_symlink() or not old.is_dir()
            or not all((new / key).is_file() for key in CHECKPOINT_FILES)):
        return
    if {f.name for f in old.iterdir()} != set(CHECKPOINT_FILES):
        return
    if not all((old / name).is_file() and not (old / name).is_symlink() for name in CHECKPOINT_FILES):
        return
    meta = json.loads((old / "bpx_smolvla.json").read_text(encoding="utf-8"))
    if meta.get("save_reason") != "validation_best" or meta.get("step") != int(old.name):
        return
    for name in CHECKPOINT_FILES:
        (old / name).unlink()
    old.rmdir()


def resume_log(path, step):
    """Keep only committed history in the active log; preserve unfinished rows separately."""
    rows = path.read_bytes().splitlines(keepends=True)
    losses = []
    for index, raw in enumerate(rows[:step], 1):
        row = json.loads(raw)
        if row["step"] != index or not math.isfinite(row["loss"]):
            raise ValueError(f"Unexpected training history at step {index}")
        losses.append(row["loss"])
    if len(losses) != step:
        raise ValueError("Missing loss history for the checkpoint being restored")
    if len(rows) > step:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="interrupted-", suffix=".jsonl", delete=False) as f:
            f.writelines(rows[step:])
        atomic_write(path, lambda p: p.write_bytes(b"".join(rows[:step])))
    return losses


def publish_history(folder, history):
    atomic_write(folder / "validation.jsonl", lambda p: p.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in history), encoding="utf-8"))
    if history:
        save_json(folder / "validation_summary.json", summary(history))
