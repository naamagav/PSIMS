"""Opt-in on-device batches over the padded paired dataset (DEVICE_BATCHING)."""

import math

import torch
from torch.utils.data import DataLoader


class PairedTensorBatches:
    """Keep paired tensors on a device and index one padded permutation.

    Consumes the CPU RNG exactly like the default DataLoader/RandomSampler, so
    the sampling order matches.
    """

    def __init__(self, dataset, batch_size, shuffle, device, include_second=True, data2=None):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.size = len(dataset)
        if self.size <= 0:
            raise ValueError("training dataset must contain at least one sample")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.device = torch.device(device)
        self.data1 = dataset.data1.to(self.device)
        self.label1 = dataset.label1.to(self.device)
        # `data2` replaces the second view's inputs (e.g. precomputed warped PSF
        # taps); rows must stay aligned with `dataset.label2`.
        if data2 is not None and not include_second:
            raise ValueError("data2 override requires include_second=True")
        second = dataset.data2 if data2 is None else data2
        self.data2 = second.to(self.device) if include_second else None
        self.label2 = dataset.label2.to(self.device) if include_second else None
        tensors = [self.data1, self.label1]
        if include_second:
            tensors += [self.data2, self.label2]
        if any(len(tensor) != self.size for tensor in tensors):
            raise ValueError("paired tensors must retain the dataset's padded length")

    def __len__(self):
        return math.ceil(self.size / self.batch_size)

    def __iter__(self):
        # Default DataLoader consumes this seed even with zero workers.
        torch.empty((), dtype=torch.int64, device="cpu").random_().item()
        if self.shuffle:
            seed = torch.empty((), dtype=torch.int64, device="cpu").random_().item()
            generator = torch.Generator(device="cpu").manual_seed(seed)
            indices = torch.randperm(self.size, generator=generator, device="cpu")
        else:
            indices = torch.arange(self.size, device="cpu")
        indices = indices.to(self.device)
        for start in range(0, self.size, self.batch_size):
            batch = indices[start : start + self.batch_size]
            first = (self.data1[batch], self.label1[batch])
            second = (
                (self.data2[batch], self.label2[batch]) if self.data2 is not None else (None, None)
            )
            yield first, second


def build_training_batches(dataset, config, device, include_second=True, data2=None):
    """DataLoader by default; PairedTensorBatches with DEVICE_BATCHING.

    `data2` overrides the second view's inputs and needs DEVICE_BATCHING.
    """
    if getattr(config.TRAINING, "DEVICE_BATCHING", False):
        return PairedTensorBatches(
            dataset,
            batch_size=config.TRAINING.BATCH_SIZE,
            shuffle=config.TRAINING.SHUFFLING,
            device=device,
            include_second=include_second,
            data2=data2,
        )
    if data2 is not None:
        raise ValueError("data2 override requires TRAINING.DEVICE_BATCHING")
    # Worker-side options only; the sampling order is unchanged.
    num_workers = config.SETTINGS.NUM_WORKERS
    worker_options = {}
    if num_workers > 0:
        worker_options["persistent_workers"] = True
        worker_options["prefetch_factor"] = 4
    return DataLoader(
        dataset,
        batch_size=config.TRAINING.BATCH_SIZE,
        shuffle=config.TRAINING.SHUFFLING,
        num_workers=num_workers,
        pin_memory=torch.device(device).type == "cuda",
        **worker_options,
    )


class CoordinateTensorBatches:
    """Contiguous coordinate slices for ordered export, without per-item collation."""

    def __init__(self, coordinates, batch_size, device=None):
        if batch_size <= 0:
            raise ValueError("inference batch size must be positive")
        self.coordinates = coordinates.to(device) if device is not None else coordinates
        self.batch_size = batch_size

    def __len__(self):
        return math.ceil(len(self.coordinates) / self.batch_size)

    def __iter__(self):
        # Same RNG consumption as an unshuffled DataLoader.
        torch.empty((), dtype=torch.int64, device="cpu").random_().item()
        for start in range(0, len(self.coordinates), self.batch_size):
            yield self.coordinates[start : start + self.batch_size]


def inference_batch_size(config):
    inference = getattr(config, "INFERENCE", None)
    batch_size = getattr(inference, "BATCH_SIZE", 10000)
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("INFERENCE.BATCH_SIZE must be a positive integer")
    return batch_size
