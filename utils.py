import math
import os
import random
from argparse import Namespace
from typing import Iterator
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler, Sampler, TensorDataset


@dataclass
class DistributedConfig:
    rank: int
    world_size: int
    local_rank: int
    distributed: bool
    device: torch.device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def choose_device(requested_device: str, local_rank: int) -> torch.device:
    if requested_device == "cpu":
        return torch.device("cpu")
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("`--device cuda` was requested but CUDA is not available.")
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


def choose_backend(requested_backend: str, device: torch.device) -> str:
    if requested_backend != "auto":
        return requested_backend
    return "nccl" if device.type == "cuda" else "gloo"


def setup_distributed(args: Namespace) -> DistributedConfig:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = choose_device(args.device, local_rank)
    distributed = world_size > 1

    if distributed:
        backend = choose_backend(args.backend, device)
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    return DistributedConfig(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        distributed=distributed,
        device=device,
    )


def cleanup_distributed(cfg: DistributedConfig) -> None:
    if cfg.distributed and dist.is_initialized():
        dist.destroy_process_group()


def rank0_print(cfg: DistributedConfig, message: str) -> None:
    if cfg.rank == 0:
        print(message, flush=True)


def all_reduce_mean(tensor: torch.Tensor, cfg: DistributedConfig) -> torch.Tensor:
    if not cfg.distributed:
        return tensor
    reduced = tensor.clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= cfg.world_size
    return reduced


def ensure_divisible(value: int, divisor: int, name: str) -> None:
    if value % divisor != 0:
        raise ValueError(f"{name}={value} must be divisible by world_size={divisor}.")


def shard_tensor(tensor: torch.Tensor, dim: int, cfg: DistributedConfig) -> torch.Tensor:
    if not cfg.distributed:
        return tensor.contiguous()
    ensure_divisible(tensor.shape[dim], cfg.world_size, f"tensor.shape[{dim}]")
    return torch.chunk(tensor, cfg.world_size, dim=dim)[cfg.rank].contiguous()


def all_gather_concat(local_shard: torch.Tensor, dim: int, cfg: DistributedConfig) -> torch.Tensor:
    if not cfg.distributed:
        return local_shard
    gathered = [torch.empty_like(local_shard) for _ in range(cfg.world_size)]
    dist.all_gather(gathered, local_shard.contiguous())
    return torch.cat(gathered, dim=dim)


def _reduce_scatter(full_tensor: torch.Tensor, dim: int, cfg: DistributedConfig, average: bool) -> torch.Tensor:
    if not cfg.distributed:
        return full_tensor

    ensure_divisible(full_tensor.shape[dim], cfg.world_size, f"full_tensor.shape[{dim}]")
    chunks = [chunk.contiguous() for chunk in torch.chunk(full_tensor, cfg.world_size, dim=dim)]
    output = torch.empty_like(chunks[cfg.rank])

    try:
        # This is the actual collective from the blog implementations: reduce the
        # full local contribution and scatter back only the shard owned by this rank.
        dist.reduce_scatter(output, chunks, op=dist.ReduceOp.SUM)
        if average:
            output /= cfg.world_size
        return output
    except RuntimeError:
        # Some backends/devices may not expose reduce_scatter. Fall back to the
        # mathematically equivalent "all-reduce full tensor, then take my shard".
        reduced = full_tensor.clone()
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        if average:
            reduced /= cfg.world_size
        return torch.chunk(reduced, cfg.world_size, dim=dim)[cfg.rank].contiguous()


def reduce_scatter_mean(full_tensor: torch.Tensor, dim: int, cfg: DistributedConfig) -> torch.Tensor:
    return _reduce_scatter(full_tensor, dim=dim, cfg=cfg, average=True)


def reduce_scatter_sum(full_tensor: torch.Tensor, dim: int, cfg: DistributedConfig) -> torch.Tensor:
    return _reduce_scatter(full_tensor, dim=dim, cfg=cfg, average=False)


def build_synthetic_dataset(args: Namespace) -> TensorDataset:
    generator = torch.Generator().manual_seed(args.seed)

    x = torch.randn(args.num_samples, args.input_dim, generator=generator)

    teacher_w_in = torch.randn(args.input_dim, args.hidden_dim, generator=generator)
    teacher_w_in /= math.sqrt(args.input_dim)
    teacher_w_out = torch.randn(args.hidden_dim, args.output_dim, generator=generator)
    teacher_w_out /= math.sqrt(args.hidden_dim)

    # Keep the dataset aligned with the blog's minimal 2-matmul MLP.
    y = (x @ teacher_w_in) @ teacher_w_out
    if args.noise_std > 0.0:
        y = y + args.noise_std * torch.randn(y.shape, generator=generator)

    return TensorDataset(x, y)


def build_dataloader(
    dataset: TensorDataset,
    args: Namespace,
    cfg: DistributedConfig,
) -> tuple[DataLoader, DistributedSampler | None]:
    sampler: DistributedSampler | None = None
    if cfg.distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=cfg.world_size,
            rank=cfg.rank,
            shuffle=True,
            drop_last=True,
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=True,
        num_workers=0,
        pin_memory=cfg.device.type == "cuda",
    )
    return loader, sampler


class TensorParallelSampler(Sampler[int]):
    """
    Yield the same shuffled sample order on every tensor-parallel rank.

    Using the default `seed=0` intentionally matches `DistributedSampler`'s default
    shuffle seed in `dp.py` / `fsdp.py`, so a TP run with `batch_size = local_batch *
    world_size` sees the same global batches as the DP/FSDP runs.
    """

    def __init__(self, dataset_size: int, seed: int = 0, shuffle: bool = True) -> None:
        self.dataset_size = dataset_size
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        if not self.shuffle:
            return iter(range(self.dataset_size))

        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(self.dataset_size, generator=generator).tolist()
        return iter(indices)

    def __len__(self) -> int:
        return self.dataset_size


def build_feature_sharded_dataloader(
    dataset: TensorDataset,
    args: Namespace,
    cfg: DistributedConfig,
) -> tuple[DataLoader, TensorParallelSampler]:
    full_x, full_y = dataset.tensors
    feature_sharded_dataset = TensorDataset(
        shard_tensor(full_x, dim=1, cfg=cfg),
        shard_tensor(full_y, dim=1, cfg=cfg),
    )

    sampler = TensorParallelSampler(
        dataset_size=len(feature_sharded_dataset),
        seed=0,
        shuffle=True,
    )
    loader = DataLoader(
        feature_sharded_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler,
        drop_last=True,
        num_workers=0,
        pin_memory=cfg.device.type == "cuda",
    )
    return loader, sampler
