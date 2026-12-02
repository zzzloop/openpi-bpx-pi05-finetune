"""Keep the raw validation-loss minimum, independently of optimizer saves."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import json
import math
import os
import pathlib
import re
import shutil
from typing import Literal
import uuid


DIRECTORY = "validation_checkpoints"
INDEX = "index.json"
PINNED_STEP = 15_000
_MARKER = "validation_best.json"
_VERSION = 2
_VERSION_KEYS = {1: {"val_loss", "val_train_ratio"}, _VERSION: {"val_loss"}}
_ARCHIVE = re.compile(r"(?P<step>[0-9]+)-[0-9a-f]{32}")
_PARTIAL = re.compile(r"\.(?P<archive>[0-9]+-[0-9a-f]{32})\.partial")
_GIB = 1 << 30


def host_snapshot_fits(
    payload_bytes: int, *, proc_root=pathlib.Path("/proc"), cgroup_root=pathlib.Path("/sys/fs/cgroup")
) -> bool:
    """Avoid a persistent host copy if memory headroom is low or cannot be measured."""
    try:
        lines = (proc_root / "meminfo").read_text().splitlines()
        available = next(int(line.split()[1]) * 1024 for line in lines if line.startswith("MemAvailable:"))
        groups = (proc_root / "self/cgroup").read_text().splitlines()
        v2 = next((line[3:] for line in groups if line.startswith("0::")), None)
        v1 = next((line.split(":", 2)[2] for line in groups if "memory" in line.split(":")[1].split(",")), None)
        if v1 is not None or v2 is not None:
            if v1 is not None:
                root, membership = cgroup_root / "memory", v1
                limit_name, usage_name = "memory.limit_in_bytes", "memory.usage_in_bytes"
            else:
                root, membership = cgroup_root, v2
                limit_name, usage_name = "memory.max", "memory.current"
            group = root / membership.lstrip("/")
            if (".." in group.relative_to(root).parts or not group.is_dir()
                    or (v1 is not None and not (group / limit_name).is_file())):
                return False
            while True:
                limit_path = group / limit_name
                if limit_path.exists():
                    maximum = limit_path.read_text().strip()
                    if maximum != "max":
                        available = min(available, int(maximum) - int((group / usage_name).read_text()))
                if group == root:
                    break
                group = group.parent
    except (OSError, StopIteration, ValueError, IndexError):
        return False
    # Allow temporary transfer/serialization copies and leave a reserve for training.
    return available >= 2 * payload_bytes + 4 * _GIB


def _write_json(path, data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _read_index(root):
    state = json.loads((root / INDEX).read_text(encoding="utf-8"))
    version = state.get("version") if isinstance(state, dict) else None
    if (type(version) is not int or version not in _VERSION_KEYS
            or type(state.get("limit")) is not int or state["limit"] < 3
            or not isinstance(state.get("winners"), dict) or not state["winners"].keys() <= _VERSION_KEYS[version]):
        raise ValueError(f"Invalid validation checkpoint index: {root / INDEX}")
    for key, record in state["winners"].items():
        archive = record.get("archive") if isinstance(record, dict) else None
        match = _ARCHIVE.fullmatch(archive) if isinstance(archive, str) else None
        metric = record.get(key) if match else None
        if (not match or int(match["step"]) != record.get("step")
                or type(metric) not in (int, float) or not math.isfinite(metric) or metric < 0):
            raise ValueError(f"Invalid {key} archive entry: {root / INDEX}")
    return state


def retention_limit(run_dir: pathlib.Path, *, limit: int | None, validation: bool, suite: bool, resume: bool):
    """Use the new policy for fresh capped validation runs; don't retrofit old runs."""
    root = run_dir / DIRECTORY
    if resume and run_dir.is_dir():
        if not (root / INDEX).is_file():
            if root.exists():
                raise ValueError(f"Validation checkpoint index is missing: {root / INDEX}; inspect before resuming")
            return None
        state = _read_index(root)
        if suite or not validation or state["limit"] != limit:
            raise ValueError(f"Resume with the original validation setup and checkpoint_limit={state['limit']}, without a selection suite")
        return limit
    if validation and not suite and limit is not None:
        if limit < 3:
            raise ValueError("Validation retention requires checkpoint_limit >= 3 to keep at least one of the N-2 resumable slots")
        return limit
    return None


def pinned_checkpoint_step(run_dir: pathlib.Path, *, resume: bool) -> int | None:
    """Give the raw-loss policy its free slot; do not change the v1 ratio budget."""
    root = run_dir / DIRECTORY
    if resume and (root / INDEX).is_file() and _read_index(root)["version"] == 1:
        return None
    return PINNED_STEP


def should_save_full_checkpoint(
    step: int, *, start_step: int, final_step: int, interval: int, pinned_step: int | None
) -> bool:
    return step == pinned_step or step == final_step or (step > start_step and step % interval == 0)


def retained_archives(root: pathlib.Path):
    """Return only published winners, once per archive, with all applicable labels."""
    if root.is_symlink():
        raise ValueError(f"Validation checkpoint directory must not be a symlink: {root}")
    state = _read_index(root)
    by_path = {}
    for key, record in state["winners"].items():
        directory = root / record["archive"]
        if (not directory.is_symlink() and directory.resolve().parent == root.resolve()
                and all((directory / name).is_dir() for name in ("params", "assets"))):
            if (directory / _MARKER).is_file():
                by_path.setdefault(directory, (record["step"], []))[1].append(key)
    return [(path, step, tuple(keys)) for path, (step, keys) in by_path.items()]


class ValidationRetention:
    def __init__(self, run_dir: pathlib.Path, limit: int):
        self.root = run_dir.resolve() / DIRECTORY
        self.index = self.root / INDEX
        if self.root.is_symlink():
            raise ValueError(f"Validation checkpoint directory must not be a symlink: {self.root}")
        if self.index.is_file():
            self.state = _read_index(self.root)
            expected = {entry["archive"] for entry in self.state["winners"].values()}
            if self.state["limit"] != limit or {path.name for path, _, _ in retained_archives(self.root)} != expected:
                raise ValueError(f"Validation checkpoint limit changed or a retained archive is missing: {self.index}")
            self._prune()
        else:
            self.root.mkdir()
            self.state = {"version": _VERSION, "limit": limit, "winners": {}}
            _write_json(self.index, self.state)

    def improves(self, val_loss: float) -> bool:
        previous = self.state["winners"].get("val_loss")
        return math.isfinite(val_loss) and val_loss >= 0 and (previous is None or val_loss < previous["val_loss"])

    def consider(self, step: int, *, val_loss: float, save) -> bool:
        """Use the chart's raw validation minimum. Equal values keep the first evaluation."""
        _validate_step(step)
        if not self.improves(val_loss):
            return False

        winners = self.state["winners"]
        record = {"step": step, "val_loss": val_loss, "archive": f"{step}-{uuid.uuid4().hex}"}
        destination = self.root / record["archive"]
        staging = self.root / f".{destination.name}.partial"
        staging.mkdir()
        marker = {"owner": str(self.root), "record": record, "usage": "inference or fresh finetuning; not optimizer resume"}
        try:
            _write_json(staging / _MARKER, marker)
            save(staging)
            if not all((staging / name).is_dir() for name in ("params", "assets")):
                raise FileNotFoundError(f"Incomplete best validation checkpoint: {staging}")
            staging.replace(destination)
            # Keep any existing v1 ratio archive untouched, but never rank or update it.
            state = {**self.state, "winners": {**winners, "val_loss": record}}
            _write_json(self.index, state)
        finally:
            if staging.is_dir():
                shutil.rmtree(staging)
        self.state = state
        self._prune()
        return True

    def _prune(self):
        retained = {record["archive"] for record in self.state["winners"].values()}
        for directory in self.root.iterdir():
            partial = _PARTIAL.fullmatch(directory.name)
            name = partial["archive"] if partial else directory.name
            marker = directory / _MARKER
            if (name in retained or not _ARCHIVE.fullmatch(name)
                    or directory.is_symlink() or directory.resolve().parent != self.root or not marker.is_file()):
                continue
            try:
                metadata = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            record = metadata.get("record") if isinstance(metadata, dict) else None
            if isinstance(record, dict) and metadata.get("owner") == str(self.root) and record.get("archive") == name:
                shutil.rmtree(directory)


def _validate_step(step: int) -> None:
    if type(step) is not int or step < 0:
        raise ValueError("Validation checkpoint step must be a nonnegative integer")


_Writer = Callable[[pathlib.Path], None]


@dataclasses.dataclass(frozen=True)
class _PendingBest:
    step: int
    val_loss: float
    save: _Writer


class DeferredValidationRetention:
    """Batch disk writes without changing the winning evaluation or keeping GPU buffers."""

    def __init__(self, store: ValidationRetention):
        self.store = store
        self._pending: _PendingBest | None = None

    def consider(
        self, step: int, *, val_loss: float, capture: Callable[[], _Writer | None], save_now: _Writer
    ) -> Literal["buffered", "saved"] | None:
        _validate_step(step)
        if not self.store.improves(val_loss) or (self._pending is not None and val_loss >= self._pending.val_loss):
            return None
        # Drop the previous host copy before allocating its replacement.
        self._pending = None
        writer = capture()
        if writer is None:
            return "saved" if self.store.consider(step, val_loss=val_loss, save=save_now) else None
        self._pending = _PendingBest(step, val_loss, writer)
        return "buffered"

    def flush(self) -> int | None:
        if self._pending is None:
            return None
        candidate = self._pending
        written = self.store.consider(candidate.step, val_loss=candidate.val_loss, save=candidate.save)
        self._pending = None
        return candidate.step if written else None
