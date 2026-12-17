from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import hashlib
import json
import pathlib
import re
import subprocess
import sys

from openpi.shared.bpx_paths import CHECKPOINT_ROOT
from openpi.training import bpx_counterfactual

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_CUDA_DEVICES = re.compile(r"^[0-9]+(?:,[0-9]+)*$")
_GPU_LIST_ENTRY = re.compile(
    r"GPU ([0-9]+): .*\(UUID: (GPU-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12})\)", re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True, slots=True)
class CommandSpec:
    argv: tuple[str, ...]
    cwd: pathlib.Path
    env: Mapping[str, str] = dataclasses.field(default_factory=dict)
    total_units: int | None = None

    @property
    def display(self) -> str:
        return " ".join(_quote(part) for part in self.argv)


def _quote(value: str) -> str:
    if value and all(character.isalnum() or character in "-._/:=," for character in value):
        return value
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _existing_directory(value: str, label: str) -> pathlib.Path:
    if not value.strip():
        raise ValueError(f"{label}不能为空")
    path = pathlib.Path(value).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"{label}不存在或不是目录: {path}")
    return path


def _output_path(value: str, label: str) -> pathlib.Path:
    if not value.strip():
        raise ValueError(f"{label}不能为空")
    path = pathlib.Path(value).expanduser().resolve()
    if path == path.parent:
        raise ValueError(f"{label}不能是文件系统根目录")
    return path


def _name(value: str, label: str) -> str:
    clean = value.strip()
    if not _NAME.fullmatch(clean):
        raise ValueError(f"{label}只能包含字母、数字、点、下划线和连字符")
    return clean


def _positive(value: int, label: str, *, maximum: int | None = None) -> int:
    if value < 1 or (maximum is not None and value > maximum):
        suffix = f"且不能超过 {maximum}" if maximum is not None else ""
        raise ValueError(f"{label}必须为正整数{suffix}")
    return value


def _openpi_root(value: str) -> pathlib.Path:
    root = _existing_directory(value, "OpenPI 根目录")
    for relative in (
        "scripts/compute_norm_stats.py",
        "scripts/serve_policy.py",
        "scripts/train.py",
        "pyproject.toml",
    ):
        if not (root / relative).is_file():
            raise ValueError(f"OpenPI 根目录缺少 {relative}: {root}")
    return root


def _data_environment(values: Mapping[str, str]) -> dict[str, str]:
    names = {
        "hf_lerobot_home": "HF_LEROBOT_HOME",
        "hf_home": "HF_HOME",
        "hf_datasets_cache": "HF_DATASETS_CACHE",
        "tmpdir": "TMPDIR",
        "uv_cache_dir": "UV_CACHE_DIR",
    }
    result = {}
    for field, environment_name in names.items():
        raw = values.get(field, "").strip()
        if raw:
            result[environment_name] = str(_output_path(raw, environment_name))
    return result


def _physical_gpu_uuids(device_ids: tuple[int, ...]) -> str:
    """Resolve the displayed NVIDIA indices without relying on CUDA ordinals."""
    try:
        result = subprocess.run(
            ("nvidia-smi", "-L"), check=True, capture_output=True, encoding="utf-8", errors="replace", timeout=8,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"无法查询物理 GPU UUID，请检查 nvidia-smi -L: {error}") from error
    devices = {}
    for line in result.stdout.splitlines():
        if (entry := _GPU_LIST_ENTRY.fullmatch(line.strip())) and (index := int(entry[1])) in device_ids:
            if index in devices:
                raise ValueError(f"nvidia-smi -L 重复报告 GPU {index}，未启动训练")
            devices[index] = entry[2]
    missing = [str(index) for index in device_ids if index not in devices]
    if missing:
        raise ValueError(f"nvidia-smi -L 未返回有效的物理 GPU UUID：{','.join(missing)}；未启动训练")
    if len({uuid.casefold() for uuid in devices.values()}) != len(device_ids):
        raise ValueError("nvidia-smi -L 为所选 GPU 报告了重复 UUID，未启动训练")
    return ",".join(devices[index] for index in device_ids)


def build_audit(project_root: pathlib.Path, values: Mapping[str, object]) -> CommandSpec:
    dataset = _existing_directory(str(values["dataset_root"]), "数据集目录")
    workers = _positive(int(values.get("workers", 32)), "workers", maximum=256)
    report = _output_path(str(values["report_path"]), "审计报告")
    video_check = str(values.get("video_check", "headers"))
    if video_check not in {"none", "headers", "full"}:
        raise ValueError("视频检查只能是 none、headers 或 full")
    return CommandSpec(
        argv=(
            sys.executable,
            "-m",
            "openpi.bpx_studio.audit",
            str(dataset),
            "--workers",
            str(workers),
            "--video-check",
            video_check,
            "--report",
            str(report),
        ),
        cwd=project_root,
    )


def build_spike_job(project_root: pathlib.Path, values: Mapping[str, object], *, apply: bool) -> CommandSpec:
    source = _existing_directory(str(values["source_root"]), "源数据集目录")
    thresholds = pathlib.Path(str(values["thresholds_path"])).expanduser().resolve()
    if not thresholds.is_file():
        raise ValueError(f"毛刺阈值文件不存在: {thresholds}")
    workers = _positive(int(values.get("workers", 32)), "workers", maximum=256)
    report = _output_path(str(values["report_path"]), "毛刺报告")
    argv = [
        sys.executable,
        "-m",
        "openpi.bpx_studio.clean_spikes",
        str(source),
        "--thresholds",
        str(thresholds),
        "--workers",
        str(workers),
        "--report",
        str(report),
    ]
    if apply:
        output = _output_path(str(values["output_root"]), "清洗输出目录")
        if output == source:
            raise ValueError("清洗输出目录不能与源数据集相同")
        argv.extend(("--apply", "--output-root", str(output)))
    return CommandSpec(argv=tuple(argv), cwd=project_root)


def build_hdf5_export(project_root: pathlib.Path, values: Mapping[str, object]) -> CommandSpec:
    source = _existing_directory(str(values["source_root"]), "LeRobot 源数据集")
    output = _output_path(str(values["output_root"]), "HDF5 输出目录")
    if source == output:
        raise ValueError("HDF5 输出目录不能覆盖 LeRobot 权威数据集")
    workers = _positive(int(values.get("workers", 4)), "workers", maximum=64)
    compression = str(values.get("compression", "gzip"))
    if compression not in {"gzip", "lzf", "none"}:
        raise ValueError("HDF5 压缩只能是 gzip、lzf 或 none")
    level = int(values.get("compression_level", 4))
    if not 0 <= level <= 9:
        raise ValueError("gzip 压缩级别必须在 0 到 9 之间")
    episodes = values.get("episode_indices")
    episode_args: tuple[str, ...] = ()
    if episodes is not None:
        if not isinstance(episodes, list) or not episodes or any(type(index) is not int or index < 0 for index in episodes):
            raise ValueError("episode 索引必须是非空的非负整数列表")
        episode_args = ("--episodes", *(str(index) for index in sorted(set(episodes))))
    return CommandSpec(
        argv=(
            sys.executable,
            "-m",
            "openpi.bpx_studio.hdf5_exporter",
            str(source),
            str(output),
            "--workers",
            str(workers),
            "--compression",
            compression,
            "--compression-level",
            str(level),
            *episode_args,
        ),
        cwd=project_root,
    )


def build_normalize(values: Mapping[str, object]) -> CommandSpec:
    root = _openpi_root(str(values["openpi_root"]))
    config = _name(str(values["config_name"]), "训练配置名")
    workers = _positive(int(values.get("workers", 32)), "workers", maximum=256)
    env = _data_environment({key: str(value) for key, value in values.items()})
    if config in bpx_counterfactual.CONFIGS:
        _require_stage2_split(values)
    # Statistics use NumPy, not model inference. Do not initialize the server's
    # CUDA devices just to create the loader's otherwise-unused JAX sharding.
    # This environment belongs ONLY to the normalization child process.
    env.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1")
    return CommandSpec(
        argv=("uv", "run", "scripts/compute_norm_stats.py", "--config-name", config, "--num-workers", str(workers),
              *_validation_arguments(values, normalize=True)),
        cwd=root,
        env=env,
    )


def build_train(values: Mapping[str, object]) -> CommandSpec:
    root = _openpi_root(str(values["openpi_root"]))
    config = _name(str(values["config_name"]), "训练配置名")
    experiment = _name(str(values["exp_name"]), "实验名")
    checkpoint_root = _output_path(str(values.get("checkpoint_base_dir", CHECKPOINT_ROOT)), "checkpoint 根目录")
    batch_size = _positive(int(values["batch_size"]), "batch size", maximum=65536)
    steps = _positive(int(values["num_train_steps"]), "训练步数")
    fsdp_devices = _positive(int(values["fsdp_devices"]), "FSDP 设备数", maximum=64)
    save_interval = _positive(int(values["save_interval"]), "保存间隔")
    keep_period = _positive(int(values["keep_period"]), "长期保留间隔")
    checkpoint_limit = values.get("checkpoint_limit")
    retention_arguments = ()
    if checkpoint_limit is not None:
        checkpoint_limit = _positive(int(checkpoint_limit), "Checkpoint 总保留上限", maximum=100)
        if str(values.get("selection_suite", "")).strip() and checkpoint_limit < 2:
            raise ValueError("选模至少需要两个名额：最新可续训模型 + 一个候选")
        retention_arguments = (f"--checkpoint-limit={checkpoint_limit}",)
    cuda_devices = str(values["cuda_devices"]).strip()
    if not _CUDA_DEVICES.fullmatch(cuda_devices):
        raise ValueError("CUDA 设备必须写成逗号分隔的非负整数; 例如 2,3")
    if len(cuda_devices.split(",")) != fsdp_devices:
        raise ValueError("CUDA_VISIBLE_DEVICES 的数量必须等于 FSDP 设备数")
    if batch_size % fsdp_devices:
        raise ValueError("batch size 必须能被 FSDP 设备数整除")
    memory_fraction = float(values["memory_fraction"])
    if not 0.1 <= memory_fraction <= 1.0:
        raise ValueError("XLA 显存比例必须在 0.1 到 1.0 之间")
    mode = str(values.get("mode", "overwrite"))
    if mode not in {"overwrite", "resume"}:
        raise ValueError("训练模式只能是 overwrite 或 resume")
    smoke = bool(values.get("stage2_smoke_test", False))
    if smoke and (config not in bpx_counterfactual.CONFIGS or mode == "resume"):
        raise ValueError("GPU 预检只用于第二阶段新实验；请先选择新实验和初始化权重")
    stage2_args = ()
    smoke_units = 2
    if config in bpx_counterfactual.CONFIGS:
        device_ids = tuple(map(int, cuda_devices.split(",")))
        try:
            bpx_counterfactual.validate_training_topology(
                config, batch_size=batch_size, fsdp_devices=fsdp_devices, gpu_count=len(device_ids),
            )
            expected = {2, 3} if fsdp_devices == 2 else {0, 1, 2, 3}
            if set(device_ids) != expected:
                raise ValueError("Invalid Stage-2 CUDA device IDs")
        except ValueError as error:
            raise ValueError("第二阶段要求 global BS=4；使用 GPU 2,3 / FSDP=2 或 GPU 0,1,2,3 / FSDP=4") from error
        split = _require_stage2_split(values)
        raw_quad = str(values.get("counterfactual_manifest", "")).strip()
        if not raw_quad:
            raise ValueError("第二阶段必须提供四元组 manifest")
        quad = pathlib.Path(raw_quad).expanduser().resolve()
        if not quad.is_file():
            raise ValueError(f"四元组 manifest 不存在: {quad}")
        if hashlib.sha256(quad.read_bytes()).hexdigest() != split["quad_manifest_sha256"]:
            raise ValueError("四元组 manifest 已变更，需重新分组和归一化")
        protocol = bpx_counterfactual.sampling_protocol(quad)
        if protocol == bpx_counterfactual.REPLAY_PROTOCOL:
            smoke_units = 4
        if mode == "overwrite" and not str(values.get("init_checkpoint", "")).strip():
            raise ValueError("新实验必须填写共同的 18000 初始化权重")
        if config in bpx_counterfactual.BIRCH_ABLATION_CONFIGS:
            source = None
            if mode == "overwrite":
                source = pathlib.Path(str(values["init_checkpoint"])).expanduser().resolve()
                if source.is_file() and source.suffix == ".json":
                    try:
                        source = pathlib.Path(json.loads(source.read_text(encoding="utf-8"))["checkpoint_path"]).resolve()
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        raise ValueError("无法读取初始化 checkpoint 清单") from error
            bpx_counterfactual.validate_birch_ablation(config, steps=steps, protocol=protocol, initial_checkpoint=source)
        stage2_args = (f"--counterfactual-manifest={quad}",)
    wandb_mode = str(values.get("wandb_mode", "offline"))
    if wandb_mode not in {"offline", "online", "disabled"}:
        raise ValueError("W&B 模式只能是 offline、online 或 disabled")
    experiment_dir = checkpoint_root / config / experiment
    if (mode == "overwrite" and not smoke and checkpoint_limit is not None and checkpoint_limit < 3
            and str(values.get("validation_manifest", "")).strip()
            and not str(values.get("selection_suite", "")).strip()):
        raise ValueError("启用验证并使用 Loss 保留策略时，上限至少为 3，保证 N−2 个续训名额中至少有一个")
    if not smoke and checkpoint_root == pathlib.Path(CHECKPOINT_ROOT).resolve() and not checkpoint_root.is_dir():
        raise ValueError(f"新 checkpoint 目录不存在；请先确认数据盘已挂载并创建目录: {checkpoint_root}")
    if mode == "resume" and not experiment_dir.is_dir():
        raise ValueError(f"续训实验目录不存在，请填写原实验所在的 Checkpoint 根目录: {experiment_dir}")
    if mode == "overwrite" and not smoke and experiment_dir.exists():
        raise ValueError("实验目录已存在，请换一个实验名，或选择断点续训，避免覆盖 checkpoint")
    env = _data_environment({key: str(value) for key, value in values.items()})
    env.update(CUDA_VISIBLE_DEVICES=cuda_devices, XLA_PYTHON_CLIENT_MEM_FRACTION=f"{memory_fraction:.4g}")
    if fsdp_devices == 2 and bpx_counterfactual.CONFIGS.get(config) in bpx_counterfactual.QUAD_LOSS_MODES:
        # The CUDA mask already selects exactly these two physical devices; do not filter them a second time in JAX.
        env.update(CUDA_VISIBLE_DEVICES=_physical_gpu_uuids(tuple(map(int, cuda_devices.split(",")))),
                   JAX_CUDA_VISIBLE_DEVICES="all")
    # Optional cloud tracking must not block the default dashboard workflow.
    # CheckpointManager creates this directory before wandb.init is called.
    if smoke:
        env.update(WANDB_MODE="disabled")
    else:
        env.update(WANDB_MODE=wandb_mode, WANDB_DIR=str(experiment_dir))
    return CommandSpec(
        argv=(
            "uv",
            "run",
            "scripts/train.py",
            config,
            f"--exp-name={experiment}",
            f"--checkpoint-base-dir={checkpoint_root}",
            f"--batch-size={batch_size}",
            f"--num-train-steps={steps}",
            f"--fsdp-devices={fsdp_devices}",
            f"--save-interval={save_interval}",
            f"--keep-period={keep_period}",
            *retention_arguments,
            "--stage2-smoke-test" if smoke else f"--{mode}",
            *_validation_arguments(values),
            *_selection_arguments(values),
            *stage2_args,
        ),
        cwd=root,
        env=env,
        total_units=smoke_units if smoke else steps,
    )


def _require_stage2_split(values):
    from openpi.training.validation_split import load_split

    raw = str(values.get("validation_manifest", "")).strip()
    if not raw:
        raise ValueError("请先用第二阶段四元组 manifest 生成并启用分组验证清单")
    path = pathlib.Path(raw).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"第二阶段验证清单不存在: {path}")
    try:
        split = load_split(path)
    except (OSError, KeyError, TypeError) as error:
        raise ValueError(f"无效的第二阶段验证清单: {path}") from error
    if split.get("grouping") != "bpx_counterfactual_quads" or not split.get("quad_manifest_sha256"):
        raise ValueError("此清单不是第二阶段的四元组划分")
    return split


def _validation_arguments(values, *, normalize=False):
    manifest = str(values.get("validation_manifest", "")).strip()
    if not manifest:
        return ()
    path = pathlib.Path(manifest).expanduser().resolve()
    from openpi.training.validation_split import load_split
    load_split(path)
    if normalize:
        return ("--validation-manifest", str(path))
    interval = _positive(int(values.get("validation_interval", 1000)), "验证间隔")
    batches = _positive(int(values.get("validation_batches", 16)), "验证 batches", maximum=256)
    return (f"--validation-manifest={path}", f"--validation-interval={interval}", f"--validation-batches={batches}")


def _selection_arguments(values):
    arguments = []
    suite = str(values.get("selection_suite", "")).strip()
    if suite:
        if not str(values.get("validation_manifest", "")).strip():
            raise ValueError("多指标选模必须启用分组验证清单")
        path = pathlib.Path(suite).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"固定选模样本清单不存在: {path}")
        keep = _positive(int(values.get("selection_keep", 3)), "候选保留数量", maximum=20)
        denoise = _positive(int(values.get("selection_denoise_steps", 10)), "选模去噪步数", maximum=100)
        arguments.extend((f"--selection-suite={path}", f"--selection-keep={keep}", f"--selection-denoise-steps={denoise}"))
    initial = str(values.get("init_checkpoint", "")).strip()
    if initial:
        if values.get("mode") == "resume":
            raise ValueError("候选初始化是新一轮微调，不能同时使用断点续训 resume")
        path = pathlib.Path(initial).expanduser().resolve()
        if not path.is_file() and not (path / "params").is_dir():
            raise ValueError("初始化路径应为完整 checkpoint 或 recommended.json")
        arguments.append(f"--init-checkpoint={path}")
    return tuple(arguments)


def build_probe_suite(project_root, values):
    config = _name(str(values["config_name"]), "训练配置名")
    output = _output_path(str(values["output_dir"]), "固定评估集输出目录")
    if output.exists():
        raise ValueError("固定评估集不可覆盖，请更换输出目录")
    raw_manifest = str(values.get("validation_manifest", "")).strip()
    if not raw_manifest:
        raise ValueError("先生成并启用分组验证清单，再准备选模评估集")
    manifest = pathlib.Path(raw_manifest).expanduser().resolve()
    from openpi.training.validation_split import load_split
    load_split(manifest)
    arguments = [sys.executable, "scripts/prepare_checkpoint_probes.py", "--config-name", config,
                 "--validation-manifest", str(manifest), "--output-dir", str(output),
                 "--max-cases", str(_positive(int(values.get("max_cases", 16)), "固定场景数", maximum=256))]
    case_spec = str(values.get("case_spec", "")).strip()
    if case_spec:
        path = pathlib.Path(case_spec).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"人工复核指令对文件不存在: {path}")
        arguments.extend(("--case-spec", str(path)))
    env = _data_environment({key: str(value) for key, value in values.items()})
    env.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    return CommandSpec(argv=tuple(arguments), cwd=project_root, env=env)


def build_validation_split(project_root: pathlib.Path, values: Mapping[str, object]) -> CommandSpec:
    dataset = _existing_directory(str(values["dataset_root"]), "LeRobot 数据集")
    output = _output_path(str(values["output_path"]), "验证划分清单")
    if output.exists():
        raise ValueError("验证清单已存在，请复用该清单或更换文件名，不要覆盖")
    fraction = float(values.get("fraction", 0.1))
    if not 0 < fraction < 0.5:
        raise ValueError("验证比例必须在 0 到 0.5 之间")
    argv = [sys.executable, "-m", "openpi.training.validation_split", "--dataset-root", str(dataset),
            "--output", str(output), "--fraction", str(fraction)]
    source = str(values.get("source_manifest", "")).strip()
    quad = str(values.get("counterfactual_manifest", "")).strip()
    if quad:
        if source or values.get("independent_episodes"):
            raise ValueError("四元组划分不能同时使用旧版划分选项")
        path = pathlib.Path(quad).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"四元组 manifest 不存在: {path}")
        argv = [sys.executable, "-m", "openpi.training.bpx_counterfactual", "--dataset-root", str(dataset),
                "--output", str(output), "--fraction", str(fraction), "--manifest", str(path)]
    elif source:
        path = pathlib.Path(source).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"源转换 manifest 不存在: {path}")
        argv.extend(("--source-manifest", str(path)))
    elif values.get("independent_episodes", False):
        argv.append("--independent-episodes")
    else:
        raise ValueError("增强数据必须提供源转换 manifest；无增强数据才可确认 episode 相互独立")
    return CommandSpec(argv=tuple(argv), cwd=project_root)


def build_policy_serve(values: Mapping[str, object]) -> CommandSpec:
    root = _openpi_root(str(values["openpi_root"]))
    config = _name(str(values["config_name"]), "推理配置名")
    checkpoint = _existing_directory(str(values["checkpoint_dir"]), "checkpoint 目录")
    for child in ("params", "assets"):
        if not (checkpoint / child).is_dir():
            raise ValueError(f"checkpoint 缺少 {child}/: {checkpoint}")
    cuda_devices = str(values.get("cuda_devices", "2,3")).strip()
    if not _CUDA_DEVICES.fullmatch(cuda_devices):
        raise ValueError("CUDA 设备必须写成逗号分隔的非负整数; 例如 2,3")
    memory_fraction = float(values.get("memory_fraction", 0.96))
    if not 0.1 <= memory_fraction <= 1.0:
        raise ValueError("XLA 显存比例必须在 0.1 到 1.0 之间")
    return CommandSpec(
        argv=(
            "uv",
            "run",
            "scripts/serve_policy.py",
            "--port=23789",
            *(("--bpx-zero-state",) if values.get("bpx_zero_state", False) else ()),
            *(("--bpx-smooth-actions",) if values.get("bpx_smooth_actions") is True else ()),
            "policy:checkpoint",
            f"--policy.config={config}",
            f"--policy.dir={checkpoint}",
        ),
        cwd=root,
        env={
            "CUDA_VISIBLE_DEVICES": cuda_devices,
            "XLA_PYTHON_CLIENT_MEM_FRACTION": f"{memory_fraction:.4g}",
        },
    )


def build_episode_replay(project_root, values, source, *, episode: int, output: pathlib.Path) -> CommandSpec:
    config = _name(str(values["config_name"]), "回放配置名")
    checkpoint = _existing_directory(str(values["checkpoint_dir"]), "checkpoint 目录")
    if not all((checkpoint / child).is_dir() for child in ("params", "assets")):
        raise ValueError("回放需要含 params/ 和 assets/ 的完整 BPX checkpoint")
    cuda = str(values.get("cuda_devices", "2,3")).strip()
    fraction = float(values.get("memory_fraction", 0.96))
    if not _CUDA_DEVICES.fullmatch(cuda) or not 0.1 <= fraction <= 1:
        raise ValueError("GPU 编号或显存比例不符合推理设置")
    stride = _positive(int(values.get("stride", 15)), "重预测帧间隔", maximum=30)
    if episode not in {row["index"] for row in source.episodes}:
        raise ValueError("请选择当前数据列表中的 episode")
    argv = [sys.executable, "-u", "examples/bpx/evaluate_bpx_lerobot_checkpoint.py",
            "--checkpoint-dir", str(checkpoint), "--config-name", config, "--dataset-root", str(source.dataset),
            "--episode-indices", str(episode), "--stride", str(stride), "--seeds", "42", "--output-dir", str(output),
            "--studio-replay"]
    if source.manifest is not None:
        argv.extend(("--validation-manifest", str(source.manifest)))
    return CommandSpec(tuple(argv), project_root, env={
        **_data_environment(values), "CUDA_VISIBLE_DEVICES": cuda,
        "XLA_PYTHON_CLIENT_MEM_FRACTION": f"{fraction:.4g}",
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "MPLBACKEND": "Agg",
    })


def build_counterfactual_probe(project_root, values, output: pathlib.Path) -> CommandSpec:
    cuda = str(values["cuda_devices"]).strip()
    fraction = float(values["memory_fraction"])
    a, b = (values[name].strip() for name in ("l1", "l2"))
    if not _CUDA_DEVICES.fullmatch(cuda) or not 0.1 <= fraction <= 1:
        raise ValueError("GPU 编号或显存比例不符合推理设置")
    if any(not text or not text.isascii() or len(text) > 256 for text in (a, b)) or a == b:
        raise ValueError("请填写两条不同的英文任务指令（各不超过 256 字符）")
    argv = [sys.executable, "-u", "-m", "openpi.bpx_studio.counterfactual_probe",
            "--naive", str(values["naive"]), "--qdfm", str(values["qdfm"]),
            f"--l1={a}", f"--l2={b}", "--output", str(output)]
    if values.get("qdfm_config"):
        argv.extend(("--qdfm-config", values["qdfm_config"]))
    if values["dataset"].strip():
        if values["oa_npz"].strip() or values["ob_npz"].strip():
            raise ValueError("只选一种输入：LeRobot 或两份 NPZ，不能混用")
        dataset = _existing_directory(values["dataset"], "LeRobot 数据集目录")
        if not (dataset / "meta/info.json").is_file():
            raise ValueError("请填写直接包含 meta/info.json 的 LeRobot 目录")
        argv.extend(("--dataset", str(dataset)))
        for layout in ("oa", "ob"):
            episode = values[f"{layout}_episode"]
            if episode is None:
                raise ValueError("LeRobot 模式需要填写 Oa 和 Ob 的 episode 编号")
            argv.extend((f"--{layout}-episode", str(episode), f"--{layout}-frame", str(values[f"{layout}_frame"])))
        if values["oa_episode"] == values["ob_episode"]:
            raise ValueError("请为 Oa、Ob 选择不同的 episode")
    else:
        for layout in ("oa", "ob"):
            requested = values[f"{layout}_npz"].strip()
            path = pathlib.Path(requested).expanduser().resolve()
            if not requested or path.suffix.lower() != ".npz" or not path.is_file():
                raise ValueError(f"请填写 {layout.upper()} 的完整观察 NPZ（不是 MP4 或评分 H5）")
            argv.extend((f"--{layout}-npz", str(path)))
    return CommandSpec(tuple(argv), project_root, env={
        **_data_environment(values), "CUDA_VISIBLE_DEVICES": cuda,
        "XLA_PYTHON_CLIENT_MEM_FRACTION": f"{fraction:.4g}", "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "MPLBACKEND": "Agg",
    })
