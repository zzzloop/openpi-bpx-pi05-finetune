"""Keep the actual weights for two validation records, independently of optimizer saves."""

from __future__ import annotations

import json
import math
import os
import pathlib
import re
import shutil
import uuid


DIRECTORY = "validation_checkpoints"
INDEX = "index.json"
_MARKER = "validation_best.json"
_KEYS = ("val_loss", "val_train_ratio")
_ARCHIVE = re.compile(r"(?P<step>[0-9]+)-[0-9a-f]{32}")
_PARTIAL = re.compile(r"\.(?P<archive>[0-9]+-[0-9a-f]{32})\.partial")


def _write_json(path, data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _read_index(root):
    state = json.loads((root / INDEX).read_text(encoding="utf-8"))
    if (not isinstance(state, dict) or state.get("version") != 1
            or type(state.get("limit")) is not int or state["limit"] < 3
            or not isinstance(state.get("winners"), dict) or not state["winners"].keys() <= set(_KEYS)):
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
            raise ValueError("Validation retention requires checkpoint_limit >= 3 (two best slots + at least one resumable slot)")
        return limit
    return None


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
            self.state = {"version": 1, "limit": limit, "winners": {}}
            _write_json(self.index, self.state)

    def consider(self, step: int, *, val_loss: float, train_loss: float, save):
        """Save lazily, once even if the same evaluation wins both slots. Ties keep the incumbent."""
        if type(step) is not int or step < 0:
            raise ValueError("Validation checkpoint step must be a nonnegative integer")
        if not math.isfinite(val_loss) or val_loss < 0:
            return ()
        train_loss = train_loss if math.isfinite(train_loss) and train_loss >= 0 else None
        ratio = val_loss / train_loss if train_loss else None
        if ratio is not None and not math.isfinite(ratio):
            ratio = None
        record = {"step": step, "val_loss": val_loss, "train_eval_loss": train_loss, "val_train_ratio": ratio}
        winners = self.state["winners"]
        improved = tuple(key for key in _KEYS if record[key] is not None
                         and (key not in winners or record[key] < winners[key][key]))
        if not improved:
            return ()

        record["archive"] = f"{step}-{uuid.uuid4().hex}"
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
            state = {**self.state, "winners": {**winners, **dict.fromkeys(improved, record)}}
            _write_json(self.index, state)
        finally:
            if staging.is_dir():
                shutil.rmtree(staging)
        self.state = state
        self._prune()
        return improved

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
