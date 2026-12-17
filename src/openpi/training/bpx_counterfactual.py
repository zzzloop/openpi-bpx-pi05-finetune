"""Stage-2 dataset contract and sampler, deliberately independent of JAX and ROS."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

from openpi.training import validation_split

QUAD_DIFF_CONFIG = "pi05_bpx_cf_ours"
QUAD_DIFF_NAME = "QDFM"
BIRCH_ABLATION_CONFIGS = {
    "pi05_bpx_cf_no_cad": "ccfa_no_cad",
    "pi05_bpx_cf_no_qdfm": "ccfa_no_qdfm",
    "pi05_bpx_cf_ind_noise": "ccfa_ind_noise",
}
BIRCH_ABLATION_STEPS = 50_000

CONFIGS = {
    "pi05_bpx_cf_naive_full": "naive_full",
    "pi05_bpx_cf_policy_cfg": "policy_cfg",
    "pi05_bpx_cf_partial_ft": "partial_ft",
    # Keep the serialized method ID for existing run protocols and resume.
    QUAD_DIFF_CONFIG: "ccfa_ours",
    **BIRCH_ABLATION_CONFIGS,
}
QUAD_LOSS_MODES = frozenset(("ccfa_ours", *BIRCH_ABLATION_CONFIGS.values()))
CAD_MODES = QUAD_LOSS_MODES - {"ccfa_no_cad"}
BASE_CONFIG = next(iter(CONFIGS))
HORIZON = 30
SAMPLING_PROTOCOL = "alternate_full_frame_permutation_and_aligned_quad_v2"
REPLAY_PROTOCOL = "three_ordinary_one_quad_replay_15pct_v3"
SEMANTIC_EDGES = ((0, 1), (2, 3))
SPATIAL_EDGES = ((0, 2), (1, 3))
SWAP_EDGES = ((0, 3), (1, 2))
INITIAL_CHECKPOINT = (
    "pi05_bpx_full_low_mem_v1_base_estimated/bpx_v2_humanoid_bs2_v001_new/selected_checkpoints/18000"
)


def validate_training_topology(config_name: str, *, batch_size: int, fsdp_devices: int, gpu_count: int) -> None:
    """Keep the four-sample batch contract independent of the number of GPUs."""
    method = CONFIGS[config_name]
    allowed_counts = (4,) if method in QUAD_LOSS_MODES else (2, 4)
    if batch_size != 4 or gpu_count not in allowed_counts or fsdp_devices != gpu_count:
        allowed = "four" if method in QUAD_LOSS_MODES else "two or four"
        raise ValueError(f"BPX Stage-2 {method} requires global BS=4, {allowed} GPUs, and FSDP equal to GPU count")


def validate_birch_ablation(config_name, *, steps, protocol, initial_checkpoint):
    if config_name not in BIRCH_ABLATION_CONFIGS:
        return
    if steps != BIRCH_ABLATION_STEPS or protocol != REPLAY_PROTOCOL:
        raise ValueError("Birch 消融固定 50000 步，使用 replay15_v003 的 3:1 四元组与旧数据回放协议")
    if initial_checkpoint is not None:
        expected = Path(INITIAL_CHECKPOINT).parts
        actual = Path(initial_checkpoint).parts
        if actual[-len(expected):] != expected:
            raise ValueError(f"Birch 消融必须从同一 18k 初始化权重开始，目录末尾应为 {INITIAL_CHECKPOINT}")


@dataclass(frozen=True)
class Quad:
    group_id: str
    family: str
    episodes: tuple[int, ...]
    windows: tuple[tuple[int, int], ...]
    attention: tuple[bool, ...]
    split_group: str


def _attention_mask(pairs, valid_edges, group_id):
    if not isinstance(pairs, list):
        raise ValueError(f"{group_id}: attention pairs must be a list")
    edges = []
    for pair in pairs:
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(i) is not int for i in pair)
                or tuple(pair) not in valid_edges or tuple(pair) in edges):
            raise ValueError(f"{group_id}: invalid or repeated attention edge: {pair}")
        edges.append(tuple(pair))
    return tuple(edge in edges for edge in valid_edges)


def _protocol(payload):
    if payload.get("schema_version") == 1 and "sampling_protocol" not in payload:
        return SAMPLING_PROTOCOL
    if payload.get("schema_version") == 2 and payload.get("sampling_protocol") == REPLAY_PROTOCOL:
        return REPLAY_PROTOCOL
    raise ValueError("Unsupported Stage-2 quadruple manifest or sampling protocol")


def sampling_protocol(path: Path) -> str:
    return _protocol(json.loads(path.read_bytes()))


def _replay_provenance(payload, root, records):
    raw = (root / "meta/bpx_episode_provenance.jsonl").read_bytes()
    if payload.get("provenance_sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("Stage-2 replay provenance has changed")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if [row["episode_index"] for row in rows] != list(range(len(records))):
        raise ValueError("Stage-2 replay provenance must cover every episode in dataset order")
    source_ids = {row["source_episode"] for row in rows}
    if len(source_ids) != len(rows) or any(
        row["task"] != rec["tasks"][0] or row["frames"] != rec["length"]
        or type(row["estimated_coordinates"]) is not int or row["estimated_coordinates"] < 0
        for row, rec in zip(rows, records, strict=True)
    ):
        raise ValueError("Stage-2 replay provenance disagrees with dataset episodes")
    return rows


def _replay_split(dataset_root, payload, quads, records, fingerprint, digest):
    def ids(key):
        values = payload[key]
        if (not isinstance(values, list) or any(type(i) is not int or not 0 <= i < len(records) for i in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"Invalid Stage-2 replay {key}")
        return set(values)

    old, excluded = ids("old_replay_episodes"), ids("excluded_episodes")
    provenance = _replay_provenance(payload, dataset_root, records)
    old_base = {row["episode_index"] for row in provenance if row["old_base_episode"] is not None}
    heldout = payload["heldout_split_groups"]
    all_groups = {q.split_group for q in quads}
    if (not isinstance(heldout, list) or not heldout or any(not isinstance(g, str) for g in heldout)
            or not set(heldout) < all_groups or len(set(heldout)) != len(heldout)):
        raise ValueError("Stage-2 replay requires a fixed, nonempty held-out subset of complete groups")
    quad_ids = {i for q in quads for i in q.episodes}
    if not old or old & excluded or old != old_base - excluded or quad_ids & (old | excluded | old_base):
        raise ValueError("Old replay, excluded episodes and aligned quads must be disjoint and provenance-bound")
    heldout = set(heldout)
    val = sorted(i for q in quads if q.split_group in heldout for i in q.episodes)
    train = sorted(set(range(len(records))) - set(val) - excluded)
    if not set(train) - old:
        raise ValueError("Stage-2 replay requires both new and old ordinary training data")
    groups = [f"ordinary:{i}" for i in range(len(records))]
    for q in quads:
        for i in q.episodes:
            groups[i] = q.split_group
    return {
        "schema_version": 2, "metadata_sha256": fingerprint, "dataset_root": str(dataset_root.resolve()),
        "grouping": "bpx_counterfactual_quads", "quad_manifest_sha256": digest,
        "provenance_sha256": payload["provenance_sha256"],
        "sampling_protocol": REPLAY_PROTOCOL, "validation_scope": "heldout_trajectories_in_known_layouts",
        "groups": groups, "train_episodes": train, "validation_episodes": val,
        "excluded_episodes": sorted(excluded), "old_replay_episodes": sorted(old),
        "train_frames": sum(records[i]["length"] for i in train),
        "validation_frames": sum(records[i]["length"] for i in val),
        "heldout_quads": [
            {"family": q.family, "group_id": q.group_id, "episodes": list(q.episodes),
             "anchor_frames": [lo for lo, _ in q.windows]}
            for q in quads if q.split_group in heldout
        ],
    }


def load_quads(path: Path, dataset_root: Path):
    """Validate roles and unpadded action windows, with measured-only aligned examples."""
    records, fingerprint = validation_split.inventory(dataset_root)
    raw = path.read_bytes()
    payload = json.loads(raw)
    replay = _protocol(payload) == REPLAY_PROTOCOL
    if not replay and (dataset_root / "meta/bpx_feedback_recovery.json").exists():
        raise ValueError("Stage-2 requires newly collected demonstrations, not estimated-feedback Stage-1 data")
    info = json.loads((dataset_root / "meta/info.json").read_text(encoding="utf-8"))
    features = info.get("features", {})
    if info.get("fps") != 30 or any(features.get(k, {}).get("shape") != [18]
                                    for k in ("observation.state", "action")):
        raise ValueError("Stage-2 requires the BPX effective-18 state/action schema at 30 Hz")
    for camera in ("left_eye", "left_wrist", "right_wrist"):
        if features.get(f"observation.images.{camera}", {}).get("dtype") not in {"image", "video"}:
            raise ValueError(f"Stage-2 camera feature missing: {camera}")
    if not isinstance(payload.get("groups"), list):
        raise ValueError("Unsupported Stage-2 quadruple manifest")
    if payload.get("metadata_sha256") != fingerprint:
        raise ValueError("Stage-2 manifest metadata_sha256 does not match the LeRobot dataset")
    provenance = _replay_provenance(payload, dataset_root, records) if replay else None
    seen_groups, seen_episodes = set(), set()
    quads = []
    for row in payload["groups"]:
        group_id, family = row["group_id"], row["family"]
        split_group = row.get("split_group", group_id)
        if any(not isinstance(s, str) or not s.strip() for s in (group_id, family, split_group)):
            raise ValueError("group_id, family and split_group must be nonempty strings")
        if group_id in seen_groups:
            raise ValueError(f"Duplicate quadruple: {group_id}")
        seen_groups.add(group_id)
        ids = row["episodes"]
        if (not isinstance(ids, list) or len(ids) != 4
                or any(type(i) is not int or not 0 <= i < len(records) for i in ids)
                or len(set(ids)) != 4 or seen_episodes.intersection(ids)):
            raise ValueError(f"{group_id}: four distinct episode indices required in role order")
        seen_episodes.update(ids)
        if provenance is not None:
            selected = [provenance[i] for i in ids]
            if (row.get("source_episodes") != [r["source_episode"] for r in selected]
                    or any(r["estimated_coordinates"] or r["old_base_episode"] is not None for r in selected)):
                raise ValueError(f"{group_id}: aligned roles must match new, measured source episodes")
        prompts = [records[i]["tasks"][0].strip() for i in ids]
        if not prompts[0] or not prompts[1] or prompts[0] == prompts[1] or prompts[:2] != prompts[2:]:
            raise ValueError(f"{group_id}: roles must be [Oa/I1, Oa/I2, Ob/I1, Ob/I2] with matching task labels")
        windows = row["windows"]
        if not isinstance(windows, list) or len(windows) != 4:
            raise ValueError(f"{group_id}: four reviewed [first,last] reference-frame windows are required")
        for episode, window in zip(ids, windows, strict=True):
            if (not isinstance(window, list) or len(window) != 2 or any(type(x) is not int for x in window)
                    or not 0 <= window[0] <= window[1] <= int(records[episode]["length"]) - HORIZON):
                raise ValueError(f"{group_id}: episode {episode} window exceeds real {HORIZON}-frame action chunks")
        attention = _attention_mask(row.get("attention_semantic", []), SEMANTIC_EDGES, group_id)
        attention += _attention_mask(row.get("attention_swap", []), SWAP_EDGES, group_id)
        if family == "task3" and attention[2]:
            raise ValueError(f"{group_id}: Task 3 does not align the (0,3) target locations")
        quads.append(Quad(group_id, family, tuple(ids), tuple(map(tuple, windows)), attention, split_group))
    if not replay and seen_episodes != set(range(len(records))):
        raise ValueError("Every Stage-2 episode must belong to exactly one quadruple; use a separate repo for extras")
    return tuple(quads), records, fingerprint, hashlib.sha256(raw).hexdigest()


def build_split(dataset_root: Path, manifest: Path, output: Path, fraction: float = 0.1, seed: int = 42):
    if not 0 < fraction < 0.5:
        raise ValueError("Validation fraction must be between 0 and 0.5")
    quads, records, fingerprint, digest = load_quads(manifest, dataset_root)
    annotations = json.loads(manifest.read_bytes())
    if _protocol(annotations) == REPLAY_PROTOCOL:
        payload = _replay_split(dataset_root, annotations, quads, records, fingerprint, digest)
        _write_split(output, payload)
        return payload
    by_family = {}
    family_by_split_group = {}
    groups = [""] * len(records)
    for quad in quads:
        if family_by_split_group.setdefault(quad.split_group, quad.family) != quad.family:
            raise ValueError("A split_group may not span task families")
        by_family.setdefault(quad.family, set()).add(quad.split_group)
        for i in quad.episodes:
            groups[i] = quad.split_group
    rng = random.Random(seed)
    heldout = set()
    for family, keys in sorted(by_family.items()):
        keys = sorted(keys)
        if len(keys) < 2:
            raise ValueError(f"{family}: need at least two independent layout groups for holdout")
        rng.shuffle(keys)
        heldout.update(keys[:min(len(keys) - 1, max(1, round(len(keys) * fraction)))])
    val = [i for i, group in enumerate(groups) if group in heldout]
    train = [i for i, group in enumerate(groups) if group not in heldout]
    payload = {
        "schema_version": 1, "metadata_sha256": fingerprint, "dataset_root": str(dataset_root.resolve()),
        "fraction": fraction, "seed": seed, "grouping": "bpx_counterfactual_quads",
        "quad_manifest_sha256": digest, "groups": groups,
        "train_episodes": train, "validation_episodes": val,
        "train_frames": sum(records[i]["length"] for i in train),
        "validation_frames": sum(records[i]["length"] for i in val),
        "heldout_quads": [
            {"family": q.family, "group_id": q.group_id, "episodes": list(q.episodes),
             "anchor_frames": [lo for lo, _ in q.windows]}
            for q in quads if q.split_group in heldout
        ],
    }
    _write_split(output, payload)
    return payload


def _write_split(output, payload):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def bound_quads(manifest: Path, dataset_root: Path, split_path: Path, *, require_attention=False):
    quads, records, fingerprint, digest = load_quads(manifest, dataset_root)
    split = validation_split.load_split(split_path)
    if (split.get("grouping") != "bpx_counterfactual_quads" or split.get("quad_manifest_sha256") != digest
            or split["metadata_sha256"] != fingerprint or len(split["groups"]) != len(records)):
        raise ValueError("Stage-2 split must be generated from this exact quadruple manifest and dataset")
    if any(split["groups"][i] != q.split_group for q in quads for i in q.episodes):
        raise ValueError("Stage-2 split_group binding has changed")
    annotations = json.loads(manifest.read_bytes())
    if _protocol(annotations) == REPLAY_PROTOCOL:
        expected = _replay_split(dataset_root, annotations, quads, records, fingerprint, digest)
        # dataset_root is informational and may change when the bundle is uploaded.
        if any(split.get(key) != value for key, value in expected.items() if key != "dataset_root"):
            raise ValueError("Stage-2 replay partition differs from the reviewed manifest")
    elif split["schema_version"] != 1:
        raise ValueError("Legacy Stage-2 manifests require a legacy split")
    train = set(split["train_episodes"])
    selected = tuple(q for q in quads if train.intersection(q.episodes))
    if any(not set(q.episodes).issubset(train) for q in selected):
        raise ValueError("A training quadruple crosses the holdout boundary")
    if require_attention and not all(any(any(q.attention[start:start+2]) for q in selected)
                                     for start in (0, 2)):
        raise ValueError(f"{QUAD_DIFF_NAME} requires reviewed semantic and swap attention edges in the training split")
    return selected, records


def is_vlm_parameter(path, _value=None):
    """Gemma names the action expert submodules with a _1 suffix."""
    if len(path) < 2 or path[0] != "PaliGemma":
        return False
    return path[1] == "img" or (path[1] == "llm" and not any(str(p).endswith("_1") for p in path[2:]))


def heldout_probe_cases(split, records, max_cases):
    """Use the other instruction from the SAME layout, not an unrelated task."""
    by_family = {}
    for q in split["heldout_quads"]:
        by_family.setdefault(q["family"], []).append(q)
    ordered = []
    for offset in range(max(map(len, by_family.values()), default=0)):
        ordered.extend(rows[offset] for _, rows in sorted(by_family.items()) if offset < len(rows))
    result = []
    for role in (0, 2, 1, 3):
        for q in ordered:
            index = q["episodes"][role]
            peer = q["episodes"][role ^ 1]
            result.append({
                "id": f"episode_{index}", "episode_index": index, "frame_index": q["anchor_frames"][role],
                "counterfactual_prompt": records[peer]["tasks"][0],
                "paraphrase_prompt": None, "semantic_reviewed": False,
            })
            if len(result) == max_cases:
                return result
    return result


def is_aligned_step(step: int, protocol: str = SAMPLING_PROTOCOL) -> bool:
    """The same schedule is used for all four recipes, including on resume."""
    return step % 4 == 3 if protocol == REPLAY_PROTOCOL else step % 2 == 1


class QuadBatchSampler:
    """Alternate whole-trajectory CFM batches and aligned counterfactual quads."""

    def __init__(self, quads, records, episode_indices, seed, *, old_replay_episodes=None):
        self.quads = quads
        self.seed = seed
        self.start_step = 0
        self.offsets = {}
        offset = 0
        for i in episode_indices:
            self.offsets[i] = offset
            offset += int(records[i]["length"])
        self.frame_count = offset
        if not self.quads or self.frame_count < 4:
            raise ValueError("Stage-2 requires complete training quads and at least four training frames")
        self.protocol = SAMPLING_PROTOCOL if old_replay_episodes is None else REPLAY_PROTOCOL
        self.pools = None
        if old_replay_episodes is not None:
            old = set(old_replay_episodes)
            if not old or not old < self.offsets.keys() or any(old.intersection(q.episodes) for q in quads):
                raise ValueError("Replay requires distinct new and old training frames")
            new_frames, old_frames = [], []
            for i, start in self.offsets.items():
                (old_frames if i in old else new_frames).extend(range(start, start + records[i]["length"]))
            self.pools = new_frames, old_frames

    def _replay_batch(self, step, cache):
        # Three ordinary batches per four steps. Of the 60 ordinary slots per
        # 20 optimizer steps, 12 are old: 12 / (20 * global BS 4) = 15%.
        first = 4 * (step - step // 4)
        batch = []
        for slot in range(first, first + 4):
            old_count, within = divmod(slot, 5)
            old = within == 0
            draw = old_count if old else slot - old_count - 1
            pool = self.pools[old]
            epoch, position = divmod(draw, len(pool))
            if old not in cache or cache[old][0] != epoch:
                shuffled = pool.copy()
                random.Random(f"bpx-replay-v3:{self.seed}:{int(old)}:{epoch}").shuffle(shuffled)
                cache[old] = (epoch, shuffled)
            batch.append((cache[old][1][position], None))
        return batch

    def __iter__(self):
        step = self.start_step
        cached_epoch = -1
        permutation = []
        replay_cache = {}
        while True:
            if is_aligned_step(step, self.protocol):
                rng = random.Random(f"bpx-stage2-quad:{self.seed}:{step}")
                quad = self.quads[rng.randrange(len(self.quads))]
                # Event-aligned windows, not the same fraction of unrelated whole episodes.
                phase = rng.random()
                yield [(self.offsets[i] + lo + int(phase * (hi - lo + 1)), quad.attention)
                       for i, (lo, hi) in zip(quad.episodes, quad.windows, strict=True)]
            elif self.pools is not None:
                yield self._replay_batch(step, replay_cache)
            else:
                # The first N whole-trajectory draws cover all N training frames, including
                # prelude, transitions and termination. LeRobot owns normal tail padding.
                batch = []
                for draw in range(4 * (step // 2), 4 * (step // 2) + 4):
                    epoch, position = divmod(draw, self.frame_count)
                    if epoch != cached_epoch:
                        permutation = list(range(self.frame_count))
                        random.Random(f"bpx-stage2-full:{self.seed}:{epoch}").shuffle(permutation)
                        cached_epoch = epoch
                    batch.append((permutation[position], None))
                yield batch
            step += 1


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--fingerprint", action="store_true", help="Print the metadata_sha256 for a new manifest")
    args = parser.parse_args()
    if args.fingerprint:
        print(validation_split.inventory(args.dataset_root)[1])
        return
    if args.manifest is None or args.output is None:
        parser.error("--manifest and --output are required unless using --fingerprint")
    result = build_split(args.dataset_root, args.manifest, args.output, args.fraction)
    print(f"SPLIT PASS: train={len(result['train_episodes'])} episodes, "
          f"validation={len(result['validation_episodes'])} episodes", flush=True)


if __name__ == "__main__":
    main()
