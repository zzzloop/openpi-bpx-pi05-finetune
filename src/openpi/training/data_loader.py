from collections.abc import Iterator, Sequence
import dataclasses
import logging
import multiprocessing
import os
import typing
from typing import Literal, Protocol, SupportsIndex, TypeVar

import jax
import jax.numpy as jnp
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch

import openpi.models.model as _model
import openpi.training.config as _config
from openpi.training import bpx_counterfactual as _bpx_cf
import openpi.training.validation_split as _validation_split
from openpi.training.validation import reference_frame_indices
from openpi.training.droid_rlds_dataset import DroidRldsDataset
import openpi.transforms as _transforms

T_co = TypeVar("T_co", covariant=True)


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    def data_config(self) -> _config.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # Transforms are designed to be applied to individual samples. So we need to split the batch into
                # individual samples and apply the transform to each sample individually.
                batch_size = next(v.shape[0] for v in sample.values())

                # Split batch into individual samples using tree_map
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # Transform each sample
                transformed = [self._transform(s) for s in individual_samples]

                # Recombine batch with tree_map
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        return len(self._dataset)


class FakeDataset(Dataset):
    def __init__(self, model_config: _model.BaseModelConfig, num_samples: int):
        self._num_samples = num_samples
        self._observation_spec, self._action_spec = model_config.inputs_spec()

    def __getitem__(self, index: SupportsIndex) -> dict:
        rng = jax.random.key(index.__index__())

        def make_from_spec(spec: jax.ShapeDtypeStruct):
            nonlocal rng
            rng, data_rng = jax.random.split(rng)
            # Remove the batch dimension.
            shape = spec.shape[1:]
            if spec.dtype == jnp.float32:
                return jax.random.uniform(data_rng, shape=shape, minval=-1.0, maxval=1.0)
            if spec.dtype == jnp.int32:
                return jax.random.randint(data_rng, shape=shape, minval=0, maxval=2048)
            return jnp.zeros(shape=shape, dtype=spec.dtype)

        observation = jax.tree.map(make_from_spec, self._observation_spec)
        action = jax.tree.map(make_from_spec, self._action_spec)

        return {
            **observation.to_dict(),
            "actions": action,
        }

    def __len__(self) -> int:
        return self._num_samples


def create_torch_dataset(
    data_config: _config.DataConfig, action_horizon: int, model_config: _model.BaseModelConfig
) -> Dataset:
    """Create a dataset for training."""
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)

    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
        },
    )

    if data_config.episode_indices is not None:
        # Query the original LeRobot dataset so chunk padding retains episode boundaries.
        indices = []
        for episode_index in data_config.episode_indices:
            start = int(dataset.episode_data_index["from"][episode_index])
            end = int(dataset.episode_data_index["to"][episode_index])
            indices.extend(range(start, end))
        dataset = torch.utils.data.Subset(dataset, indices)

    if data_config.prompt_from_task:
        dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])

    return dataset


def task_balanced_frame_weights(episode_tasks_and_lengths: Sequence[tuple[str, int]]) -> np.ndarray:
    """Return per-frame weights for task-uniform, frame-uniform-within-task sampling."""
    if not episode_tasks_and_lengths:
        raise ValueError("Cannot balance an empty episode inventory")
    frames_by_task: dict[str, int] = {}
    for task, length in episode_tasks_and_lengths:
        if not task:
            raise ValueError("Every episode must have one non-empty task label")
        if length <= 0:
            raise ValueError(f"Episode for task {task!r} has non-positive length {length}")
        frames_by_task[task] = frames_by_task.get(task, 0) + length
    weights = np.concatenate(
        [np.full(length, 1.0 / frames_by_task[task], dtype=np.float64) for task, length in episode_tasks_and_lengths]
    )
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("Task-balanced sampler produced invalid frame weights")
    return weights


def create_task_balanced_sampler(
    data_config: _config.DataConfig, dataset_length: int, *, seed: int
) -> torch.utils.data.Sampler | None:
    """Create a deterministic weighted sampler when task balancing is enabled."""
    if not data_config.balance_by_task:
        return None
    if data_config.repo_id is None or data_config.repo_id == "fake":
        raise ValueError("Task balancing requires a real LeRobot repo_id")
    metadata = lerobot_dataset.LeRobotDatasetMetadata(data_config.repo_id)
    episode_inventory: list[tuple[str, int]] = []
    selected = data_config.episode_indices
    for episode_index in (range(metadata.total_episodes) if selected is None else selected):
        episode = metadata.episodes[episode_index]
        tasks = episode.get("tasks", [])
        if len(tasks) != 1:
            raise ValueError(f"Episode {episode_index} must have exactly one task, got {tasks}")
        episode_inventory.append((tasks[0], int(episode["length"])))
    weights = task_balanced_frame_weights(episode_inventory)
    if len(weights) != dataset_length:
        raise ValueError(f"Metadata describes {len(weights)} frames but dataset has {dataset_length}")
    generator = torch.Generator()
    generator.manual_seed(seed)
    logging.info(
        "Task-balanced sampling enabled: tasks=%d episodes=%d frames=%d",
        len({task for task, _ in episode_inventory}),
        len(episode_inventory),
        dataset_length,
    )
    return torch.utils.data.WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=dataset_length,
        replacement=True,
        generator=generator,
    )


def create_rlds_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> Dataset:
    # At the moment, we only support DROID for RLDS datasets.
    return DroidRldsDataset(
        data_dir=data_config.rlds_data_dir,
        batch_size=batch_size,
        shuffle=shuffle,
        action_chunk_size=action_horizon,
        action_space=data_config.action_space,
        datasets=data_config.datasets,
    )


def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, *, skip_norm_stats: bool = False) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
    )


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        is_batched=is_batched,
    )


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
    split: Literal["train", "validation", "train_reference"] = "train",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        framework: The framework to use ("jax" or "pytorch").
    """
    config = _validation_split.configure(config)
    data_config = config.data.create(config.assets_dirs, config.model)
    data_config = _validation_split.select_data_config(config, data_config, split)
    logging.info(f"data_config: {data_config}")

    if config.name in _bpx_cf.CONFIGS and split == "train":
        if framework != "jax" or skip_norm_stats or config.batch_size != 4:
            raise ValueError("BPX Stage-2 requires JAX, normalized data, and global batch size 4")
        return _create_stage2_loader(config, data_config, sharding, num_batches)

    if data_config.rlds_data_dir is not None:
        if config.validation_manifest:
            raise ValueError("Grouped validation currently supports LeRobot datasets, not RLDS")
        return create_rlds_data_loader(
            data_config,
            action_horizon=config.model.action_horizon,
            batch_size=config.batch_size,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
        sample_limit=config.validation_batches * config.batch_size if split != "train" else None,
        sample_seed=config.validation_seed,
    )


class _QuadDataset:
    def __init__(self, dataset, mode):
        self.dataset = dataset
        self.mode = mode

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        index, attention = item
        result = self.dataset[index]
        if self.mode in _bpx_cf.QUAD_LOSS_MODES and attention is not None:
            result["attention_edges"] = np.asarray(attention, dtype=bool)
        return result


class _Stage2DataLoader(DataLoader):
    def __init__(self, data_config, loader, sampler, mode):
        self._config = data_config
        self._loader = loader
        self.sampler = sampler
        self.mode = mode

    def data_config(self):
        return self._config

    def __iter__(self):
        names = ("null_prompt", "null_prompt_mask") if self.mode == "policy_cfg" else (
            ("task_token_mask",) if self.mode in _bpx_cf.CAD_MODES else ()
        )
        for batch in self._loader:
            extras = {key: batch[key] for key in names}
            if self.mode in _bpx_cf.QUAD_LOSS_MODES and "attention_edges" in batch:
                extras["attention_edges"] = batch["attention_edges"]
            yield _model.Observation.from_dict(batch), batch["actions"], extras


def _create_stage2_loader(config, data, sharding, num_batches):
    import pathlib

    from openpi.training.bpx_stage2_transforms import extra_tokens

    if not config.counterfactual_manifest or not config.validation_manifest or not data.episode_indices:
        raise ValueError("Stage-2 requires the quadruple manifest and its immutable grouped validation split")
    mode = _bpx_cf.CONFIGS[config.name]
    quads, records = _bpx_cf.bound_quads(
        pathlib.Path(config.counterfactual_manifest), pathlib.Path(lerobot_dataset.HF_LEROBOT_HOME) / data.repo_id,
        pathlib.Path(config.validation_manifest), require_attention=mode in _bpx_cf.QUAD_LOSS_MODES,
    )
    split = _validation_split.load_split(config.validation_manifest)
    sampler = _bpx_cf.QuadBatchSampler(
        quads, records, data.episode_indices, config.seed,
        old_replay_episodes=split["old_replay_episodes"] if split["schema_version"] == 2 else None,
    )
    dataset = create_torch_dataset(data, config.model.action_horizon, config.model)
    if mode == "policy_cfg" or mode in _bpx_cf.CAD_MODES:
        data = dataclasses.replace(data, model_transforms=dataclasses.replace(
            data.model_transforms, inputs=extra_tokens(
                data.model_transforms.inputs, mode if mode == "policy_cfg" else "ccfa_ours")
        ))
    dataset = _QuadDataset(transform_dataset(dataset, data), mode)
    loader = TorchDataLoader(
        dataset, local_batch_size=4, batch_sampler=sampler, sharding=sharding,
        num_batches=num_batches, num_workers=config.num_workers, seed=config.seed,
    )
    return _Stage2DataLoader(data, loader, sampler, mode)


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
    sample_limit: int | None = None,
    sample_seed: int = 42,
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
        num_workers: The number of worker processes to use. If zero, the data loader will
            execute in the main process.
        seed: The seed to use for shuffling the data.
    """
    dataset = create_torch_dataset(data_config, action_horizon, model_config)
    dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats)
    if sample_limit is not None:
        count = min(len(dataset), sample_limit)
        count -= count % batch_size
        if count < batch_size:
            raise ValueError("Each evaluation split needs at least one complete batch")
        metadata = lerobot_dataset.LeRobotDatasetMetadata(data_config.repo_id)
        selected = data_config.episode_indices
        episode_ids = range(metadata.total_episodes) if selected is None else selected
        inventory = [(metadata.episodes[i]["tasks"][0], int(metadata.episodes[i]["length"])) for i in episode_ids]
        indices = reference_frame_indices(inventory, count, sample_seed)
        dataset = torch.utils.data.Subset(dataset, indices)
        num_batches = count // batch_size
        num_workers = 0  # Cache once on the host; no extra persistent decoder workers.

    # Use TorchDataLoader for both frameworks
    # For PyTorch DDP, create DistributedSampler and divide batch size by world size
    # For JAX, divide by process count
    sampler = create_task_balanced_sampler(data_config, len(dataset), seed=seed)
    if framework == "pytorch":
        if torch.distributed.is_initialized():
            if sampler is not None:
                raise NotImplementedError("Task-balanced sampling is not implemented for distributed PyTorch")
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=shuffle,
                drop_last=True,
            )
            local_batch_size = batch_size // torch.distributed.get_world_size()
        else:
            local_batch_size = batch_size
    else:
        local_batch_size = batch_size // jax.process_count()

    logging.info(f"local_batch_size: {local_batch_size}")
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
        sampler=sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        seed=seed,
        framework=framework,
    )

    return DataLoaderImpl(data_config, data_loader)


def create_rlds_data_loader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create an RLDS data loader for training.

    Note: This data loader requires some extra dependencies -- see examples/droid/README_train.md

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
    """
    if framework == "pytorch":
        raise NotImplementedError("PyTorch RLDS data loader is not supported yet")
    dataset = create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=shuffle)
    dataset = transform_iterable_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, is_batched=True)

    data_loader = RLDSDataLoader(
        dataset,
        sharding=sharding,
        num_batches=num_batches,
    )

    return DataLoaderImpl(data_config, data_loader)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        batch_sampler=None,
        drop_last: bool = True,
        num_batches: int | None = None,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: If provided, determines the number of returned batches. If the
                number is larger than the number of batches in the dataset, the data loader
                will loop over the dataset. If not provided, will iterate over the dataset
                indefinitely.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
        """
        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if len(dataset) < local_batch_size:
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # Store sharding - None for PyTorch, JAX sharding for JAX
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # Use data parallel sharding by default for JAX only.
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches

        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")

        generator = torch.Generator()
        generator.manual_seed(seed)
        batching = ({"batch_sampler": batch_sampler} if batch_sampler is not None else {
            "batch_size": local_batch_size, "shuffle": sampler is None and shuffle,
            "sampler": sampler, "drop_last": drop_last,
        })
        self._data_loader = torch.utils.data.DataLoader(
            typing.cast(torch.utils.data.Dataset, dataset),
            **batching,
            num_workers=num_workers,
            multiprocessing_context=mp_context,
            persistent_workers=num_workers > 0,
            collate_fn=_collate_fn,
            worker_init_fn=_worker_init_fn,
            generator=generator,
        )

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._data_loader)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                # For JAX, convert to sharded arrays; for PyTorch, return torch tensors
                if self._sharding is not None:
                    yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
                else:
                    yield jax.tree.map(torch.as_tensor, batch)


def _collate_fn(items):
    """Collate the batch elements into batched numpy arrays."""
    # Make sure to convert to numpy arrays before stacking since some of the incoming elements
    # may be JAX arrays.
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def _worker_init_fn(worker_id: int) -> None:
    """Tell JAX inside the worker process not to preallocate the GPU memory."""
    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


class RLDSDataLoader:
    """Shallow wrapper around the DROID data loader to make it compatible with openpi.

    All batching already happens in the DROID dataset, so we don't need to do anything here.
    """

    def __init__(
        self,
        dataset: DroidRldsDataset,
        *,
        sharding: jax.sharding.Sharding | None = None,
        num_batches: int | None = None,
    ):
        self._dataset = dataset
        self._num_batches = num_batches

        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if sharding is None:
            # Use data parallel sharding by default.
            sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )

        self._sharding = sharding
        self._num_batches = num_batches

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._dataset)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)


class DataLoaderImpl(DataLoader):
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader | RLDSDataLoader):
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._data_loader:
            yield _model.Observation.from_dict(batch), batch["actions"]
