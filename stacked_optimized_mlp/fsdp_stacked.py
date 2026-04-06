"""
Stacked FSDP training for multiple 2-matmul MLP blocks.

This is a deeper copy of `fsdp.py` that stacks many sharded blocks so the weight
gathers and gradient reduce-scatters can be overlapped with useful work across the
backward pass.
"""

import argparse
import math
import time
from argparse import Namespace
from dataclasses import dataclass

import torch
from torch.utils.data import TensorDataset

from simple_mlp.utils import (
    DistributedConfig,
    all_gather_concat,
    all_reduce_mean,
    build_dataloader,
    cuda_overlap_supported,
    cleanup_distributed,
    ensure_divisible,
    format_step_timing,
    format_training_timing,
    launch_all_gather_concat_async,
    launch_reduce_scatter_mean_async,
    maybe_create_cuda_comm_stream,
    rank0_print,
    reduce_scatter_mean,
    seed_everything,
    setup_distributed,
    shard_tensor,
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
    parser = argparse.ArgumentParser(description="Stacked FSDP training for multiple 2-layer MLP blocks.")
    parser.add_argument("--num-samples", type=int, default=16384)
    parser.add_argument("--model-dim", type=int, default=1024)
    parser.add_argument("--hidden-dim", type=int, default=4096)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128, help="Per-rank batch size.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--backend", choices=("auto", "gloo", "nccl"), default="auto")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--log-timing", action="store_true", help="Log per-step and total training time.")
    parser.add_argument("--optimized", action="store_true", help="Use the CUDA/NCCL overlap-optimized step function.")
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


def validate_args(args: Namespace, cfg: DistributedConfig) -> None:
    ensure_divisible(args.model_dim, cfg.world_size, "model_dim")


def initialize_model(args: Namespace, cfg: DistributedConfig) -> StackedShardedMLP:
    generator = torch.Generator().manual_seed(args.seed + 1)

    w_in_shards: list[torch.Tensor] = []
    w_out_shards: list[torch.Tensor] = []
    for _ in range(args.num_layers):
        full_w_in = torch.randn(args.model_dim, args.hidden_dim, generator=generator)
        full_w_in /= math.sqrt(args.model_dim)
        full_w_out = torch.randn(args.hidden_dim, args.model_dim, generator=generator)
        full_w_out /= math.sqrt(args.hidden_dim)

        w_in_shards.append(shard_tensor(full_w_in, dim=0, cfg=cfg).to(cfg.device))
        w_out_shards.append(shard_tensor(full_w_out, dim=1, cfg=cfg).to(cfg.device))

    return StackedShardedMLP(w_in_shards=w_in_shards, w_out_shards=w_out_shards)


def fsdp_stacked_train_step(
    model: StackedShardedMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    lr: float,
    cfg: DistributedConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    layer_inputs: list[torch.Tensor] = [x]
    layer_tmps: list[torch.Tensor] = []

    current = x
    for w_in_shard, w_out_shard in zip(model.w_in_shards, model.w_out_shards, strict=True):
        full_w_in = all_gather_concat(w_in_shard, dim=0, cfg=cfg)
        tmp = current @ full_w_in
        layer_tmps.append(tmp)

        full_w_out = all_gather_concat(w_out_shard, dim=1, cfg=cfg)
        current = tmp @ full_w_out
        layer_inputs.append(current)

    out = current
    loss = torch.mean((out - y) ** 2)

    d_out = 2.0 * (out - y) / out.numel()
    grad_w_in_shards = [torch.empty_like(weight) for weight in model.w_in_shards]
    grad_w_out_shards = [torch.empty_like(weight) for weight in model.w_out_shards]

    for layer_idx in reversed(range(len(model.w_in_shards))):
        x_layer = layer_inputs[layer_idx]
        tmp = layer_tmps[layer_idx]
        w_in_shard = model.w_in_shards[layer_idx]
        w_out_shard = model.w_out_shards[layer_idx]

        grad_w_out_full_local = tmp.transpose(0, 1) @ d_out
        grad_w_out_shards[layer_idx] = reduce_scatter_mean(grad_w_out_full_local, dim=1, cfg=cfg)

        full_w_out = all_gather_concat(w_out_shard, dim=1, cfg=cfg)
        d_tmp = d_out @ full_w_out.transpose(0, 1)

        grad_w_in_full_local = x_layer.transpose(0, 1) @ d_tmp
        grad_w_in_shards[layer_idx] = reduce_scatter_mean(grad_w_in_full_local, dim=0, cfg=cfg)

        full_w_in = all_gather_concat(w_in_shard, dim=0, cfg=cfg)
        d_out = d_tmp @ full_w_in.transpose(0, 1)

    d_in = d_out
    model.sgd_step(grad_w_in_shards, grad_w_out_shards, lr)
    return loss.detach(), grad_w_in_shards[0].detach(), d_in.detach()


def fsdp_stacked_train_step_optimized(
    model: StackedShardedMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    lr: float,
    cfg: DistributedConfig,
    comm_stream: torch.cuda.Stream,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    layer_inputs: list[torch.Tensor] = [x]
    layer_tmps: list[torch.Tensor] = []
    full_w_in_layers: list[torch.Tensor] = []
    full_w_out_layers: list[torch.Tensor] = []

    current = x
    for w_in_shard, w_out_shard in zip(model.w_in_shards, model.w_out_shards, strict=True):
        full_w_in = launch_all_gather_concat_async(w_in_shard, dim=0, cfg=cfg, comm_stream=comm_stream).wait()
        w_out_handle = launch_all_gather_concat_async(w_out_shard, dim=1, cfg=cfg, comm_stream=comm_stream)

        tmp = current @ full_w_in
        full_w_out = w_out_handle.wait()
        current = tmp @ full_w_out

        layer_tmps.append(tmp)
        full_w_in_layers.append(full_w_in)
        full_w_out_layers.append(full_w_out)
        layer_inputs.append(current)

    out = current
    loss = torch.mean((out - y) ** 2)

    d_out = 2.0 * (out - y) / out.numel()
    grad_w_in_handles = [None] * len(model.w_in_shards)
    grad_w_out_handles = [None] * len(model.w_out_shards)

    for layer_idx in reversed(range(len(model.w_in_shards))):
        x_layer = layer_inputs[layer_idx]
        tmp = layer_tmps[layer_idx]
        full_w_in = full_w_in_layers[layer_idx]
        full_w_out = full_w_out_layers[layer_idx]

        grad_w_out_full_local = tmp.transpose(0, 1) @ d_out
        grad_w_out_handles[layer_idx] = launch_reduce_scatter_mean_async(
            grad_w_out_full_local,
            dim=1,
            cfg=cfg,
            comm_stream=comm_stream,
        )

        d_tmp = d_out @ full_w_out.transpose(0, 1)

        grad_w_in_full_local = x_layer.transpose(0, 1) @ d_tmp
        grad_w_in_handles[layer_idx] = launch_reduce_scatter_mean_async(
            grad_w_in_full_local,
            dim=0,
            cfg=cfg,
            comm_stream=comm_stream,
        )

        d_out = d_tmp @ full_w_in.transpose(0, 1)

    grad_w_in_shards = [handle.wait() for handle in grad_w_in_handles]
    grad_w_out_shards = [handle.wait() for handle in grad_w_out_handles]

    d_in = d_out
    model.sgd_step(grad_w_in_shards, grad_w_out_shards, lr)
    return loss.detach(), grad_w_in_shards[0].detach(), d_in.detach()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    cfg = setup_distributed(args)

    try:
        validate_args(args, cfg)
        use_optimized = args.optimized and cuda_overlap_supported(cfg)
        if args.optimized and not use_optimized:
            rank0_print(cfg, "Falling back to the naive implementation because CUDA/NCCL overlap is unavailable.")

        dataset = build_stacked_synthetic_dataset(args)
        loader, sampler = build_dataloader(dataset, args, cfg)
        model = initialize_model(args, cfg)
        comm_stream = maybe_create_cuda_comm_stream(cfg, enabled=use_optimized)

        rank0_print(
            cfg,
            (
                f"Starting stacked FSDP training with world_size={cfg.world_size}, device={cfg.device}, "
                f"local_batch={args.batch_size}, global_batch={args.batch_size * cfg.world_size}, "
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
                    local_loss, grad_w_in_first, d_in = fsdp_stacked_train_step_optimized(
                        model=model,
                        x=batch_x,
                        y=batch_y,
                        lr=args.lr,
                        cfg=cfg,
                        comm_stream=comm_stream,
                    )
                else:
                    local_loss, grad_w_in_first, d_in = fsdp_stacked_train_step(
                        model=model,
                        x=batch_x,
                        y=batch_y,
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
