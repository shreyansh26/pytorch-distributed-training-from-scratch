import math
import os
import random
from argparse import Namespace
from statistics import median
from typing import Callable, Iterator
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler, Sampler, TensorDataset


# Shared process metadata used by DP, FSDP, and TP.
@dataclass
class DistributedConfig:
    rank: int
    world_size: int
    local_rank: int
    distributed: bool
    device: torch.device


# 2D mesh metadata used by the mixed FSDP+TP implementation.
@dataclass
class MixedDistributedConfig(DistributedConfig):
    fsdp_world_size: int
    tp_world_size: int
    fsdp_rank: int
    tp_rank: int
    fsdp_group: dist.ProcessGroup | None
    tp_group: dist.ProcessGroup | None


# Async collective handle used by optimized CUDA/NCCL paths.
@dataclass
class AsyncCollectiveTensor:
    device: torch.device
    finalize: Callable[[], torch.Tensor]
    work: dist.Work | None = None
    ready_event: torch.cuda.Event | None = None
    refs: tuple[object, ...] = ()
    _result: torch.Tensor | None = None

    def wait(self) -> torch.Tensor:
        if self._result is not None:
            return self._result

        if self.ready_event is not None:
            torch.cuda.current_stream(device=self.device).wait_event(self.ready_event)
        result = self.finalize()
        if self.work is not None:
            self.work.wait()
        self._result = result
        return result


# Shared RNG setup used by all techniques.
def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


# Shared device selection used by all techniques.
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


# Shared backend selection used by all techniques.
def choose_backend(requested_backend: str, device: torch.device) -> str:
    if requested_backend != "auto":
        return requested_backend
    return "nccl" if device.type == "cuda" else "gloo"


# Base process-group setup used by DP, FSDP, TP, and as the starting point for mixed FSDP+TP.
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


# Shared teardown used by all techniques.
def cleanup_distributed(cfg: DistributedConfig) -> None:
    if cfg.distributed and dist.is_initialized():
        dist.destroy_process_group()


# Shared rank-0 logging helper used by all techniques.
def rank0_print(cfg: DistributedConfig, message: str) -> None:
    if cfg.rank == 0:
        print(message, flush=True)


# Shared scalar averaging helper used by all techniques.
def all_reduce_mean(tensor: torch.Tensor, cfg: DistributedConfig) -> torch.Tensor:
    if not cfg.distributed:
        return tensor
    reduced = tensor.clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= cfg.world_size
    return reduced


# Shared shape validation helper used by all techniques.
def ensure_divisible(value: int, divisor: int, name: str) -> None:
    if value % divisor != 0:
        raise ValueError(f"{name}={value} must be divisible by world_size={divisor}.")


# 1D tensor sharding helper used by FSDP and TP.
def shard_tensor(tensor: torch.Tensor, dim: int, cfg: DistributedConfig) -> torch.Tensor:
    if not cfg.distributed:
        return tensor.contiguous()
    ensure_divisible(tensor.shape[dim], cfg.world_size, f"tensor.shape[{dim}]")
    return torch.chunk(tensor, cfg.world_size, dim=dim)[cfg.rank].contiguous()


# 1D all-gather helper used by FSDP and TP.
def all_gather_concat(local_shard: torch.Tensor, dim: int, cfg: DistributedConfig) -> torch.Tensor:
    if not cfg.distributed:
        return local_shard
    gathered = [torch.empty_like(local_shard) for _ in range(cfg.world_size)]
    dist.all_gather(gathered, local_shard.contiguous())
    return torch.cat(gathered, dim=dim)


# 1D reduce-scatter core used by FSDP and TP.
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


# Mean reduce-scatter used by FSDP.
def reduce_scatter_mean(full_tensor: torch.Tensor, dim: int, cfg: DistributedConfig) -> torch.Tensor:
    return _reduce_scatter(full_tensor, dim=dim, cfg=cfg, average=True)


# Sum reduce-scatter used by TP.
def reduce_scatter_sum(full_tensor: torch.Tensor, dim: int, cfg: DistributedConfig) -> torch.Tensor:
    return _reduce_scatter(full_tensor, dim=dim, cfg=cfg, average=False)


# Synthetic teacher dataset shared by all techniques.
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


# Batch-sharded dataloader used by DP and FSDP.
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


# Same-order sampler used by TP.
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


# Feature-sharded dataloader used by TP.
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


# Replicated dataloader used by pipeline parallelism.
def build_replicated_dataloader(
    dataset: TensorDataset,
    args: Namespace,
    cfg: DistributedConfig,
) -> tuple[DataLoader, TensorParallelSampler]:
    sampler = TensorParallelSampler(
        dataset_size=len(dataset),
        seed=0,
        shuffle=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler,
        drop_last=True,
        num_workers=0,
        pin_memory=cfg.device.type == "cuda",
    )
    return loader, sampler


# Contiguous stage partitioning used by pipeline parallelism.
def get_pipeline_stage_range(num_stages: int, world_size: int, rank: int) -> tuple[int, int]:
    if num_stages < world_size:
        raise ValueError(f"num_stages={num_stages} must be >= world_size={world_size} for pipeline parallelism.")

    stages_per_rank = num_stages // world_size
    remainder = num_stages % world_size
    start = rank * stages_per_rank + min(rank, remainder)
    end = start + stages_per_rank + (1 if rank < remainder else 0)
    return start, end


# 2D mesh shape helper used by mixed FSDP+TP.
def resolve_mesh_shape(args: Namespace, world_size: int) -> tuple[int, int]:
    if world_size == 1:
        return 1, 1

    fsdp_size = args.fsdp_size
    tp_size = args.tp_size

    if fsdp_size == 0 and tp_size == 0:
        fsdp_size = math.isqrt(world_size)
        while world_size % fsdp_size != 0:
            fsdp_size -= 1
        tp_size = world_size // fsdp_size
    elif fsdp_size == 0:
        ensure_divisible(world_size, tp_size, "world_size")
        fsdp_size = world_size // tp_size
    elif tp_size == 0:
        ensure_divisible(world_size, fsdp_size, "world_size")
        tp_size = world_size // fsdp_size

    if fsdp_size * tp_size != world_size:
        raise ValueError(
            f"Expected fsdp_size * tp_size == world_size, got "
            f"{fsdp_size} * {tp_size} != {world_size}."
        )
    return fsdp_size, tp_size


# 2D process-group setup used by mixed FSDP+TP.
def setup_mixed_distributed(args: Namespace) -> MixedDistributedConfig:
    base_cfg = setup_distributed(args)
    fsdp_world_size, tp_world_size = resolve_mesh_shape(args, base_cfg.world_size)

    if not base_cfg.distributed:
        return MixedDistributedConfig(
            rank=base_cfg.rank,
            world_size=base_cfg.world_size,
            local_rank=base_cfg.local_rank,
            distributed=base_cfg.distributed,
            device=base_cfg.device,
            fsdp_world_size=1,
            tp_world_size=1,
            fsdp_rank=0,
            tp_rank=0,
            fsdp_group=None,
            tp_group=None,
        )

    fsdp_rank = base_cfg.rank // tp_world_size
    tp_rank = base_cfg.rank % tp_world_size

    fsdp_group = None
    for tp_group_idx in range(tp_world_size):
        ranks = [fsdp_group_idx * tp_world_size + tp_group_idx for fsdp_group_idx in range(fsdp_world_size)]
        group = dist.new_group(ranks=ranks)
        if tp_group_idx == tp_rank:
            fsdp_group = group

    tp_group = None
    for fsdp_group_idx in range(fsdp_world_size):
        ranks = [fsdp_group_idx * tp_world_size + tp_group_idx for tp_group_idx in range(tp_world_size)]
        group = dist.new_group(ranks=ranks)
        if fsdp_group_idx == fsdp_rank:
            tp_group = group

    return MixedDistributedConfig(
        rank=base_cfg.rank,
        world_size=base_cfg.world_size,
        local_rank=base_cfg.local_rank,
        distributed=base_cfg.distributed,
        device=base_cfg.device,
        fsdp_world_size=fsdp_world_size,
        tp_world_size=tp_world_size,
        fsdp_rank=fsdp_rank,
        tp_rank=tp_rank,
        fsdp_group=fsdp_group,
        tp_group=tp_group,
    )


# Explicit-axis tensor sharding used by mixed FSDP+TP.
def shard_tensor_for_axis(tensor: torch.Tensor, dim: int, rank: int, world_size: int, name: str) -> torch.Tensor:
    if world_size == 1:
        return tensor.contiguous()
    ensure_divisible(tensor.shape[dim], world_size, name)
    return torch.chunk(tensor, world_size, dim=dim)[rank].contiguous()


# Group-scoped all-gather used by mixed FSDP+TP.
def all_gather_concat_group(
    local_shard: torch.Tensor,
    dim: int,
    group: dist.ProcessGroup | None,
    world_size: int,
) -> torch.Tensor:
    if world_size == 1:
        return local_shard
    gathered = [torch.empty_like(local_shard) for _ in range(world_size)]
    dist.all_gather(gathered, local_shard.contiguous(), group=group)
    return torch.cat(gathered, dim=dim)


# Group-scoped reduce-scatter core used by mixed FSDP+TP.
def _reduce_scatter_group(
    full_tensor: torch.Tensor,
    dim: int,
    group: dist.ProcessGroup | None,
    world_size: int,
    rank: int,
    average: bool,
) -> torch.Tensor:
    if world_size == 1:
        return full_tensor

    ensure_divisible(full_tensor.shape[dim], world_size, f"full_tensor.shape[{dim}]")
    chunks = [chunk.contiguous() for chunk in torch.chunk(full_tensor, world_size, dim=dim)]
    output = torch.empty_like(chunks[0])

    try:
        dist.reduce_scatter(output, chunks, op=dist.ReduceOp.SUM, group=group)
        if average:
            output /= world_size
        return output
    except RuntimeError:
        reduced = full_tensor.clone()
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM, group=group)
        if average:
            reduced /= world_size
        return torch.chunk(reduced, world_size, dim=dim)[rank].contiguous()


# Mean reduce-scatter over the FSDP axis used by mixed FSDP+TP.
def reduce_scatter_mean_group(
    full_tensor: torch.Tensor,
    dim: int,
    group: dist.ProcessGroup | None,
    world_size: int,
    rank: int,
) -> torch.Tensor:
    return _reduce_scatter_group(
        full_tensor,
        dim=dim,
        group=group,
        world_size=world_size,
        rank=rank,
        average=True,
    )


# Sum reduce-scatter over the TP axis used by mixed FSDP+TP.
def reduce_scatter_sum_group(
    full_tensor: torch.Tensor,
    dim: int,
    group: dist.ProcessGroup | None,
    world_size: int,
    rank: int,
) -> torch.Tensor:
    return _reduce_scatter_group(
        full_tensor,
        dim=dim,
        group=group,
        world_size=world_size,
        rank=rank,
        average=False,
    )


# Batch+feature sharded dataloader used by mixed FSDP+TP.
def build_batch_and_feature_sharded_dataloader(
    dataset: TensorDataset,
    args: Namespace,
    cfg: MixedDistributedConfig,
) -> tuple[DataLoader, DistributedSampler | None]:
    full_x, full_y = dataset.tensors
    mixed_sharded_dataset = TensorDataset(
        shard_tensor_for_axis(full_x, dim=1, rank=cfg.tp_rank, world_size=cfg.tp_world_size, name="input_dim"),
        shard_tensor_for_axis(full_y, dim=1, rank=cfg.tp_rank, world_size=cfg.tp_world_size, name="output_dim"),
    )

    sampler: DistributedSampler | None = None
    if cfg.distributed:
        sampler = DistributedSampler(
            mixed_sharded_dataset,
            num_replicas=cfg.fsdp_world_size,
            rank=cfg.fsdp_rank,
            shuffle=True,
            drop_last=True,
        )

    loader = DataLoader(
        mixed_sharded_dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=True,
        num_workers=0,
        pin_memory=cfg.device.type == "cuda",
    )
    return loader, sampler


# CUDA/NCCL capability check used by optimized overlap paths.
def cuda_overlap_supported(cfg: DistributedConfig, group: dist.ProcessGroup | None = None) -> bool:
    if not cfg.distributed or cfg.device.type != "cuda" or not dist.is_initialized():
        return False
    backend = dist.get_backend(group) if group is not None else dist.get_backend()
    return backend == "nccl"


# Dedicated NCCL comm stream used by optimized overlap paths.
def maybe_create_cuda_comm_stream(cfg: DistributedConfig, enabled: bool) -> torch.cuda.Stream | None:
    if not enabled or not cuda_overlap_supported(cfg):
        return None
    return torch.cuda.Stream(device=cfg.device)


def _completed_async_tensor(tensor: torch.Tensor) -> AsyncCollectiveTensor:
    return AsyncCollectiveTensor(device=tensor.device, finalize=lambda: tensor)


# Async all-reduce used by optimized DP.
def launch_all_reduce_mean_async(
    tensor: torch.Tensor,
    cfg: DistributedConfig,
    comm_stream: torch.cuda.Stream | None,
) -> AsyncCollectiveTensor:
    if not cfg.distributed:
        return _completed_async_tensor(tensor)
    if comm_stream is None:
        return _completed_async_tensor(all_reduce_mean(tensor, cfg))

    reduced = tensor.clone()
    current_stream = torch.cuda.current_stream(device=tensor.device)
    with torch.cuda.stream(comm_stream):
        comm_stream.wait_stream(current_stream)
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        reduced /= cfg.world_size
        ready_event = torch.cuda.Event()
        ready_event.record(comm_stream)
    return AsyncCollectiveTensor(
        device=tensor.device,
        finalize=lambda: reduced,
        ready_event=ready_event,
    )


# Async all-gather used by optimized FSDP and TP.
def launch_all_gather_concat_async(
    local_shard: torch.Tensor,
    dim: int,
    cfg: DistributedConfig,
    comm_stream: torch.cuda.Stream | None,
) -> AsyncCollectiveTensor:
    if not cfg.distributed:
        return _completed_async_tensor(local_shard)
    return launch_all_gather_concat_group_async(
        local_shard=local_shard,
        dim=dim,
        group=None,
        world_size=cfg.world_size,
        comm_stream=comm_stream,
    )


# Async mean reduce-scatter used by optimized FSDP.
def launch_reduce_scatter_mean_async(
    full_tensor: torch.Tensor,
    dim: int,
    cfg: DistributedConfig,
    comm_stream: torch.cuda.Stream | None,
) -> AsyncCollectiveTensor:
    if not cfg.distributed:
        return _completed_async_tensor(full_tensor)
    return launch_reduce_scatter_mean_group_async(
        full_tensor=full_tensor,
        dim=dim,
        group=None,
        world_size=cfg.world_size,
        rank=cfg.rank,
        comm_stream=comm_stream,
    )


# Async sum reduce-scatter used by optimized TP.
def launch_reduce_scatter_sum_async(
    full_tensor: torch.Tensor,
    dim: int,
    cfg: DistributedConfig,
    comm_stream: torch.cuda.Stream | None,
) -> AsyncCollectiveTensor:
    if not cfg.distributed:
        return _completed_async_tensor(full_tensor)
    return launch_reduce_scatter_sum_group_async(
        full_tensor=full_tensor,
        dim=dim,
        group=None,
        world_size=cfg.world_size,
        rank=cfg.rank,
        comm_stream=comm_stream,
    )


# Async group all-gather used by optimized mixed FSDP+TP.
def launch_all_gather_concat_group_async(
    local_shard: torch.Tensor,
    dim: int,
    group: dist.ProcessGroup | None,
    world_size: int,
    comm_stream: torch.cuda.Stream | None,
) -> AsyncCollectiveTensor:
    if world_size == 1:
        return _completed_async_tensor(local_shard)
    if comm_stream is None:
        return _completed_async_tensor(
            all_gather_concat_group(local_shard, dim=dim, group=group, world_size=world_size)
        )

    gathered = [torch.empty_like(local_shard) for _ in range(world_size)]
    current_stream = torch.cuda.current_stream(device=local_shard.device)
    with torch.cuda.stream(comm_stream):
        comm_stream.wait_stream(current_stream)
        dist.all_gather(gathered, local_shard.contiguous(), group=group)
        ready_event = torch.cuda.Event()
        ready_event.record(comm_stream)
    return AsyncCollectiveTensor(
        device=local_shard.device,
        finalize=lambda: torch.cat(gathered, dim=dim),
        ready_event=ready_event,
        refs=tuple(gathered),
    )


def _launch_reduce_scatter_group_async(
    full_tensor: torch.Tensor,
    dim: int,
    group: dist.ProcessGroup | None,
    world_size: int,
    rank: int,
    average: bool,
    comm_stream: torch.cuda.Stream | None,
) -> AsyncCollectiveTensor:
    if world_size == 1:
        return _completed_async_tensor(full_tensor)
    if comm_stream is None:
        sync_result = (
            reduce_scatter_mean_group(full_tensor, dim=dim, group=group, world_size=world_size, rank=rank)
            if average
            else reduce_scatter_sum_group(full_tensor, dim=dim, group=group, world_size=world_size, rank=rank)
        )
        return _completed_async_tensor(sync_result)

    ensure_divisible(full_tensor.shape[dim], world_size, f"full_tensor.shape[{dim}]")
    chunks = [chunk.contiguous() for chunk in torch.chunk(full_tensor, world_size, dim=dim)]
    output = torch.empty_like(chunks[rank])

    current_stream = torch.cuda.current_stream(device=full_tensor.device)
    with torch.cuda.stream(comm_stream):
        comm_stream.wait_stream(current_stream)
        dist.reduce_scatter(output, chunks, op=dist.ReduceOp.SUM, group=group)
        if average:
            output /= world_size
        ready_event = torch.cuda.Event()
        ready_event.record(comm_stream)
    return AsyncCollectiveTensor(
        device=full_tensor.device,
        finalize=lambda: output,
        ready_event=ready_event,
        refs=tuple(chunks),
    )


# Async mean reduce-scatter over the FSDP axis used by optimized mixed FSDP+TP.
def launch_reduce_scatter_mean_group_async(
    full_tensor: torch.Tensor,
    dim: int,
    group: dist.ProcessGroup | None,
    world_size: int,
    rank: int,
    comm_stream: torch.cuda.Stream | None,
) -> AsyncCollectiveTensor:
    return _launch_reduce_scatter_group_async(
        full_tensor=full_tensor,
        dim=dim,
        group=group,
        world_size=world_size,
        rank=rank,
        average=True,
        comm_stream=comm_stream,
    )


# Async sum reduce-scatter over the TP axis used by optimized mixed FSDP+TP.
def launch_reduce_scatter_sum_group_async(
    full_tensor: torch.Tensor,
    dim: int,
    group: dist.ProcessGroup | None,
    world_size: int,
    rank: int,
    comm_stream: torch.cuda.Stream | None,
) -> AsyncCollectiveTensor:
    return _launch_reduce_scatter_group_async(
        full_tensor=full_tensor,
        dim=dim,
        group=group,
        world_size=world_size,
        rank=rank,
        average=False,
        comm_stream=comm_stream,
    )


# Shared per-step timing formatter used by all techniques when --log-timing is enabled.
def format_step_timing(step_time_ms: float | None) -> str:
    if step_time_ms is None:
        return ""
    return f" step_time_ms={step_time_ms:.3f}"


# Shared end-of-training timing summary used by all techniques when --log-timing is enabled.
def format_training_timing(training_time_s: float, step_times_ms: list[float]) -> str:
    if not step_times_ms:
        return f"training_time_s={training_time_s:.6f} num_steps=0"

    avg_step_time_ms = sum(step_times_ms) / len(step_times_ms)
    return (
        f"training_time_s={training_time_s:.6f} "
        f"avg_step_time_ms={avg_step_time_ms:.3f} "
        f"median_step_time_ms={median(step_times_ms):.3f} "
        f"min_step_time_ms={min(step_times_ms):.3f} "
        f"max_step_time_ms={max(step_times_ms):.3f} "
        f"num_steps={len(step_times_ms)}"
    )
