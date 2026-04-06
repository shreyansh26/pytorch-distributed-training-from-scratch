"""
Stacked mixed FSDP + tensor-parallel training for multiple 2-matmul MLP blocks.

This is a deeper copy of `fsdp_tp.py` that stacks multiple mixed-sharded blocks so
the X-axis weight communication has useful lower-layer work to overlap with.
"""

import argparse
import math
import time
from argparse import Namespace
from dataclasses import dataclass

import torch
from torch.utils.data import TensorDataset

from simple_mlp.utils import (
    MixedDistributedConfig,
    all_gather_concat_group,
    all_reduce_mean,
    build_batch_and_feature_sharded_dataloader,
    cuda_overlap_supported,
    cleanup_distributed,
    ensure_divisible,
    format_step_timing,
    format_training_timing,
    launch_all_gather_concat_group_async,
    launch_reduce_scatter_mean_group_async,
    maybe_create_cuda_comm_stream,
    rank0_print,
    reduce_scatter_mean_group,
    reduce_scatter_sum_group,
    seed_everything,
    setup_mixed_distributed,
    shard_tensor_for_axis,
)


@dataclass
class StackedShardedMLP:
    w_in_shards: list[torch.Tensor]
    w_out_shards: list[torch.Tensor]

    @torch.no_grad()
    def sgd_step(
        self,
        grad_w_in_shards: list[torch.Tensor],
        grad_w_out_shards: list[torch.Tensor],
        lr: float,
    ) -> None:
        for layer_idx in range(len(self.w_in_shards)):
            self.w_in_shards[layer_idx] -= lr * grad_w_in_shards[layer_idx]
            self.w_out_shards[layer_idx] -= lr * grad_w_out_shards[layer_idx]


def parse_args() -> Namespace:
    parser = argparse.ArgumentParser(description="Stacked mixed FSDP + tensor-parallel training for multiple 2-layer MLP blocks.")
    parser.add_argument("--num-samples", type=int, default=16384)
    parser.add_argument("--model-dim", type=int, default=1024)
    parser.add_argument("--hidden-dim", type=int, default=4096)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128, help="Per-FSDP-rank local batch size.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--backend", choices=("auto", "gloo", "nccl"), default="auto")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--log-timing", action="store_true", help="Log per-step and total training time.")
    parser.add_argument("--optimized", action="store_true", help="Use the CUDA/NCCL overlap-optimized step function.")
    parser.add_argument("--fsdp-size", type=int, default=0)
    parser.add_argument("--tp-size", type=int, default=0)
    return parser.parse_args()


def build_stacked_synthetic_dataset(args: Namespace) -> TensorDataset:
    generator = torch.Generator().manual_seed(args.seed)

    x = torch.randn(args.num_samples, args.model_dim, generator=generator)

    teacher_w_in_layers: list[torch.Tensor] = []
    teacher_w_out_layers: list[torch.Tensor] = []
    for _ in range(args.num_layers):
        w_in = torch.randn(args.model_dim, args.hidden_dim, generator=generator)
        w_in /= math.sqrt(args.model_dim)
        w_out = torch.randn(args.hidden_dim, args.model_dim, generator=generator)
        w_out /= math.sqrt(args.hidden_dim)
        teacher_w_in_layers.append(w_in)
        teacher_w_out_layers.append(w_out)

    y = x
    for layer_idx in range(args.num_layers):
        y = (y @ teacher_w_in_layers[layer_idx]) @ teacher_w_out_layers[layer_idx]

    if args.noise_std > 0.0:
        y = y + args.noise_std * torch.randn(y.shape, generator=generator)
    return TensorDataset(x, y)


def validate_args(args: Namespace, cfg: MixedDistributedConfig) -> None:
    ensure_divisible(args.model_dim, cfg.fsdp_world_size, "model_dim")
    ensure_divisible(args.model_dim, cfg.tp_world_size, "model_dim")
    ensure_divisible(args.hidden_dim, cfg.tp_world_size, "hidden_dim")


def initialize_model(args: Namespace, cfg: MixedDistributedConfig) -> StackedShardedMLP:
    generator = torch.Generator().manual_seed(args.seed + 1)

    w_in_shards: list[torch.Tensor] = []
    w_out_shards: list[torch.Tensor] = []
    for _ in range(args.num_layers):
        full_w_in = torch.randn(args.model_dim, args.hidden_dim, generator=generator)
        full_w_in /= math.sqrt(args.model_dim)
        full_w_out = torch.randn(args.hidden_dim, args.model_dim, generator=generator)
        full_w_out /= math.sqrt(args.hidden_dim)

        w_in_shard = shard_tensor_for_axis(
            full_w_in,
            dim=0,
            rank=cfg.fsdp_rank,
            world_size=cfg.fsdp_world_size,
            name="model_dim",
        )
        w_in_shard = shard_tensor_for_axis(
            w_in_shard,
            dim=1,
            rank=cfg.tp_rank,
            world_size=cfg.tp_world_size,
            name="hidden_dim",
        ).to(cfg.device)

        w_out_shard = shard_tensor_for_axis(
            full_w_out,
            dim=0,
            rank=cfg.tp_rank,
            world_size=cfg.tp_world_size,
            name="hidden_dim",
        )
        w_out_shard = shard_tensor_for_axis(
            w_out_shard,
            dim=1,
            rank=cfg.fsdp_rank,
            world_size=cfg.fsdp_world_size,
            name="model_dim",
        ).to(cfg.device)

        w_in_shards.append(w_in_shard)
        w_out_shards.append(w_out_shard)

    return StackedShardedMLP(w_in_shards=w_in_shards, w_out_shards=w_out_shards)


def fsdp_tp_stacked_train_step(
    model: StackedShardedMLP,
    x_shard: torch.Tensor,
    y_shard: torch.Tensor,
    lr: float,
    cfg: MixedDistributedConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    layer_inputs: list[torch.Tensor] = []
    layer_tmps: list[torch.Tensor] = []

    current_shard = x_shard
    for w_in_shard, w_out_shard in zip(model.w_in_shards, model.w_out_shards, strict=True):
        x_full = all_gather_concat_group(current_shard, dim=1, group=cfg.tp_group, world_size=cfg.tp_world_size)
        layer_inputs.append(x_full)

        full_w_in = all_gather_concat_group(w_in_shard, dim=0, group=cfg.fsdp_group, world_size=cfg.fsdp_world_size)
        tmp = x_full @ full_w_in
        layer_tmps.append(tmp)

        full_w_out = all_gather_concat_group(w_out_shard, dim=1, group=cfg.fsdp_group, world_size=cfg.fsdp_world_size)
        out_local = tmp @ full_w_out
        current_shard = reduce_scatter_sum_group(
            out_local,
            dim=1,
            group=cfg.tp_group,
            world_size=cfg.tp_world_size,
            rank=cfg.tp_rank,
        )

    out_shard = current_shard
    loss = torch.mean((out_shard - y_shard) ** 2)

    d_out_shard = 2.0 * (out_shard - y_shard) / (out_shard.numel() * cfg.tp_world_size)
    grad_w_in_shards = [torch.empty_like(weight) for weight in model.w_in_shards]
    grad_w_out_shards = [torch.empty_like(weight) for weight in model.w_out_shards]

    for layer_idx in reversed(range(len(model.w_in_shards))):
        x_full = layer_inputs[layer_idx]
        tmp = layer_tmps[layer_idx]
        w_in_shard = model.w_in_shards[layer_idx]
        w_out_shard = model.w_out_shards[layer_idx]

        d_out = all_gather_concat_group(d_out_shard, dim=1, group=cfg.tp_group, world_size=cfg.tp_world_size)
        grad_w_out_full_local = tmp.transpose(0, 1) @ d_out
        grad_w_out_shards[layer_idx] = reduce_scatter_mean_group(
            grad_w_out_full_local,
            dim=1,
            group=cfg.fsdp_group,
            world_size=cfg.fsdp_world_size,
            rank=cfg.fsdp_rank,
        )

        full_w_out = all_gather_concat_group(w_out_shard, dim=1, group=cfg.fsdp_group, world_size=cfg.fsdp_world_size)
        d_tmp = d_out @ full_w_out.transpose(0, 1)

        grad_w_in_full_local = x_full.transpose(0, 1) @ d_tmp
        grad_w_in_shards[layer_idx] = reduce_scatter_mean_group(
            grad_w_in_full_local,
            dim=0,
            group=cfg.fsdp_group,
            world_size=cfg.fsdp_world_size,
            rank=cfg.fsdp_rank,
        )

        full_w_in = all_gather_concat_group(w_in_shard, dim=0, group=cfg.fsdp_group, world_size=cfg.fsdp_world_size)
        d_in_local = d_tmp @ full_w_in.transpose(0, 1)
        d_out_shard = reduce_scatter_sum_group(
            d_in_local,
            dim=1,
            group=cfg.tp_group,
            world_size=cfg.tp_world_size,
            rank=cfg.tp_rank,
        )

    d_in = d_out_shard
    model.sgd_step(grad_w_in_shards, grad_w_out_shards, lr)
    return loss.detach(), grad_w_in_shards[0].detach(), d_in.detach()


def fsdp_tp_stacked_train_step_optimized(
    model: StackedShardedMLP,
    x_shard: torch.Tensor,
    y_shard: torch.Tensor,
    lr: float,
    cfg: MixedDistributedConfig,
    comm_stream: torch.cuda.Stream,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    layer_inputs: list[torch.Tensor] = []
    layer_tmps: list[torch.Tensor] = []
    full_w_in_layers: list[torch.Tensor] = []
    full_w_out_layers: list[torch.Tensor] = []

    current_shard = x_shard
    for w_in_shard, w_out_shard in zip(model.w_in_shards, model.w_out_shards, strict=True):
        x_full = all_gather_concat_group(current_shard, dim=1, group=cfg.tp_group, world_size=cfg.tp_world_size)
        layer_inputs.append(x_full)

        full_w_in = launch_all_gather_concat_group_async(
            w_in_shard,
            dim=0,
            group=cfg.fsdp_group,
            world_size=cfg.fsdp_world_size,
            comm_stream=comm_stream,
        ).wait()
        w_out_handle = launch_all_gather_concat_group_async(
            w_out_shard,
            dim=1,
            group=cfg.fsdp_group,
            world_size=cfg.fsdp_world_size,
            comm_stream=comm_stream,
        )

        tmp = x_full @ full_w_in
        full_w_out = w_out_handle.wait()
        out_local = tmp @ full_w_out
        current_shard = reduce_scatter_sum_group(
            out_local,
            dim=1,
            group=cfg.tp_group,
            world_size=cfg.tp_world_size,
            rank=cfg.tp_rank,
        )

        layer_tmps.append(tmp)
        full_w_in_layers.append(full_w_in)
        full_w_out_layers.append(full_w_out)

    out_shard = current_shard
    loss = torch.mean((out_shard - y_shard) ** 2)

    d_out_shard = 2.0 * (out_shard - y_shard) / (out_shard.numel() * cfg.tp_world_size)
    grad_w_in_handles = [None] * len(model.w_in_shards)
    grad_w_out_handles = [None] * len(model.w_out_shards)

    for layer_idx in reversed(range(len(model.w_in_shards))):
        x_full = layer_inputs[layer_idx]
        tmp = layer_tmps[layer_idx]
        full_w_in = full_w_in_layers[layer_idx]
        full_w_out = full_w_out_layers[layer_idx]

        d_out = all_gather_concat_group(d_out_shard, dim=1, group=cfg.tp_group, world_size=cfg.tp_world_size)

        grad_w_out_full_local = tmp.transpose(0, 1) @ d_out
        grad_w_out_handles[layer_idx] = launch_reduce_scatter_mean_group_async(
            grad_w_out_full_local,
            dim=1,
            group=cfg.fsdp_group,
            world_size=cfg.fsdp_world_size,
            rank=cfg.fsdp_rank,
            comm_stream=comm_stream,
        )

        d_tmp = d_out @ full_w_out.transpose(0, 1)

        grad_w_in_full_local = x_full.transpose(0, 1) @ d_tmp
        grad_w_in_handles[layer_idx] = launch_reduce_scatter_mean_group_async(
            grad_w_in_full_local,
            dim=0,
            group=cfg.fsdp_group,
            world_size=cfg.fsdp_world_size,
            rank=cfg.fsdp_rank,
            comm_stream=comm_stream,
        )

        d_in_local = d_tmp @ full_w_in.transpose(0, 1)
        d_out_shard = reduce_scatter_sum_group(
            d_in_local,
            dim=1,
            group=cfg.tp_group,
            world_size=cfg.tp_world_size,
            rank=cfg.tp_rank,
        )

    grad_w_in_shards = [handle.wait() for handle in grad_w_in_handles]
    grad_w_out_shards = [handle.wait() for handle in grad_w_out_handles]

    d_in = d_out_shard
    model.sgd_step(grad_w_in_shards, grad_w_out_shards, lr)
    return loss.detach(), grad_w_in_shards[0].detach(), d_in.detach()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    cfg = setup_mixed_distributed(args)

    try:
        validate_args(args, cfg)
        use_optimized = args.optimized and cuda_overlap_supported(cfg)
        if args.optimized and not use_optimized:
            rank0_print(cfg, "Falling back to the naive implementation because CUDA/NCCL overlap is unavailable.")

        dataset = build_stacked_synthetic_dataset(args)
        loader, sampler = build_batch_and_feature_sharded_dataloader(dataset, args, cfg)
        model = initialize_model(args, cfg)
        comm_stream = maybe_create_cuda_comm_stream(cfg, enabled=use_optimized)

        rank0_print(
            cfg,
            (
                f"Starting stacked FSDP+TP training with world_size={cfg.world_size}, "
                f"mesh=({cfg.fsdp_world_size} x {cfg.tp_world_size}), device={cfg.device}, "
                f"local_batch={args.batch_size}, global_batch={args.batch_size * cfg.fsdp_world_size}, "
                f"num_layers={args.num_layers}, model_dim={args.model_dim}, hidden_dim={args.hidden_dim}, "
                f"optimized={use_optimized}"
            ),
        )

        global_step = 0
        step_times_ms: list[float] = []
        training_start_time = time.perf_counter()
        for epoch in range(args.epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)

            epoch_loss = 0.0
            num_batches = 0

            for batch_x, batch_y in loader:
                step_start_time = time.perf_counter()
                batch_x = batch_x.to(cfg.device, non_blocking=True)
                batch_y = batch_y.to(cfg.device, non_blocking=True)

                if use_optimized and comm_stream is not None:
                    local_loss, grad_w_in_first, d_in = fsdp_tp_stacked_train_step_optimized(
                        model=model,
                        x_shard=batch_x,
                        y_shard=batch_y,
                        lr=args.lr,
                        cfg=cfg,
                        comm_stream=comm_stream,
                    )
                else:
                    local_loss, grad_w_in_first, d_in = fsdp_tp_stacked_train_step(
                        model=model,
                        x_shard=batch_x,
                        y_shard=batch_y,
                        lr=args.lr,
                        cfg=cfg,
                    )

                mean_loss = all_reduce_mean(local_loss, cfg).item()
                step_time_ms = (time.perf_counter() - step_start_time) * 1e3
                if args.log_timing:
                    step_times_ms.append(step_time_ms)
                epoch_loss += mean_loss
                num_batches += 1

                if global_step % args.log_every == 0:
                    grad_norm = grad_w_in_first.norm().item()
                    d_in_norm = d_in.norm().item()
                    rank0_print(
                        cfg,
                        (
                            f"epoch={epoch:02d} step={global_step:04d} "
                            f"loss={mean_loss:.6f} grad_w_in_first_norm={grad_norm:.6f} "
                            f"d_in_norm={d_in_norm:.6f}"
                            f"{format_step_timing(step_time_ms if args.log_timing else None)}"
                        ),
                    )
                global_step += 1

            rank0_print(
                cfg,
                f"epoch={epoch:02d} mean_loss={epoch_loss / max(num_batches, 1):.6f}",
            )

        if args.log_timing:
            rank0_print(cfg, format_training_timing(time.perf_counter() - training_start_time, step_times_ms))
    finally:
        cleanup_distributed(cfg)


if __name__ == "__main__":
    main()
