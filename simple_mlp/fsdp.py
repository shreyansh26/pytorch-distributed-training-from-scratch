"""
Minimal fully-sharded data parallel training for the 2-matmul MLP block from
`training.md`.

This script mirrors the blog's FSDP / ZeRO-3 algorithm:

    W_in[D, F] = AllGather(W_in[D_X, F])
    Tmp[B_X, F] = In[B_X, D] @ W_in[D, F]
    W_out[F, D_out] = AllGather(W_out[F, D_out_X])
    Out[B_X, D_out] = Tmp[B_X, F] @ W_out[F, D_out]

On the backward pass, each rank forms its local full gradient contribution and then
reduce-scatters it back to the owned parameter shard:

    dW_out[F, D_out_X] = ReduceScatter(dW_out[F, D_out] {U_X})
    dW_in[D_X, F] = ReduceScatter(dW_in[D, F] {U_X})

Compared to `dp.py`, each rank stores only:
    W_in shard:  [input_dim / world_size, hidden_dim]
    W_out shard: [hidden_dim, output_dim / world_size]

Run examples
------------
Single process:
    python -m simple_mlp.fsdp

4-way FSDP on one machine:
    torchrun --standalone --nproc-per-node=4 --module simple_mlp.fsdp

Force CPU backend:
    torchrun --standalone --nproc-per-node=4 --module simple_mlp.fsdp --device cpu --backend gloo

Use GPUs if available:
    torchrun --standalone --nproc-per-node=4 --module simple_mlp.fsdp --device cuda

Notes
-----
- `input_dim` and `output_dim` must be divisible by `world_size`.
- This is a didactic from-scratch implementation, not `torch.distributed.fsdp.FSDP`.
"""

import argparse
import math
import time
from argparse import Namespace
from dataclasses import dataclass

import torch

from simple_mlp.utils import (
    DistributedConfig,
    all_gather_concat,
    all_reduce_mean,
    build_dataloader,
    build_synthetic_dataset,
    cleanup_distributed,
    ensure_divisible,
    format_step_timing,
    format_training_timing,
    rank0_print,
    reduce_scatter_mean,
    seed_everything,
    setup_distributed,
    shard_tensor,
)


@dataclass
class ShardedTwoLayerMLP:
    w_in_shard: torch.Tensor
    w_out_shard: torch.Tensor

    @torch.no_grad()
    def sgd_step(
        self,
        grad_w_in_shard: torch.Tensor,
        grad_w_out_shard: torch.Tensor,
        lr: float,
    ) -> None:
        self.w_in_shard -= lr * grad_w_in_shard
        self.w_out_shard -= lr * grad_w_out_shard


def parse_args() -> Namespace:
    parser = argparse.ArgumentParser(description="Fully-sharded data parallel training for a 2-layer MLP block.")
    parser.add_argument("--num-samples", type=int, default=16384)
    parser.add_argument("--input-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--output-dim", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128, help="Per-rank batch size.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-2)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--backend", choices=("auto", "gloo", "nccl"), default="auto")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--log-timing", action="store_true", help="Log per-step and total training time.")
    return parser.parse_args()


def validate_args(args: Namespace, cfg: DistributedConfig) -> None:
    ensure_divisible(args.input_dim, cfg.world_size, "input_dim")
    ensure_divisible(args.output_dim, cfg.world_size, "output_dim")


def initialize_model(args: Namespace, cfg: DistributedConfig) -> ShardedTwoLayerMLP:
    generator = torch.Generator().manual_seed(args.seed + 1)

    full_w_in = torch.randn(args.input_dim, args.hidden_dim, generator=generator)
    full_w_in /= math.sqrt(args.input_dim)
    full_w_out = torch.randn(args.hidden_dim, args.output_dim, generator=generator)
    full_w_out /= math.sqrt(args.hidden_dim)

    w_in_shard = shard_tensor(full_w_in, dim=0, cfg=cfg).to(cfg.device)
    w_out_shard = shard_tensor(full_w_out, dim=1, cfg=cfg).to(cfg.device)
    return ShardedTwoLayerMLP(w_in_shard=w_in_shard, w_out_shard=w_out_shard)


def fsdp_train_step(
    model: ShardedTwoLayerMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    lr: float,
    cfg: DistributedConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # --------------------------- Forward pass ---------------------------
    # 1. W_in[D, F] = AllGather(W_in[D_X, F])
    full_w_in = all_gather_concat(model.w_in_shard, dim=0, cfg=cfg)
    # 2. Tmp[B_X, F] = In[B_X, D] @ W_in[D, F]
    tmp = x @ full_w_in

    # 3. W_out[F, D_out] = AllGather(W_out[F, D_out_X])
    full_w_out = all_gather_concat(model.w_out_shard, dim=1, cfg=cfg)
    # 4. Out[B_X, D_out] = Tmp[B_X, F] @ W_out[F, D_out]
    out = tmp @ full_w_out
    # 5. Loss[B_X] = ...
    loss = torch.mean((out - y) ** 2)

    # --------------------------- Backward pass --------------------------
    # 1. dOut[B_X, D_out] = ...
    d_out = 2.0 * (out - y) / out.numel()

    # 2. dW_out[F, D_out] {U_X} = Tmp[B_X, F]^T @ dOut[B_X, D_out]
    grad_w_out_full_local = tmp.transpose(0, 1) @ d_out
    # 3. dW_out[F, D_out_X] = ReduceScatter(dW_out[F, D_out] {U_X})
    grad_w_out_shard = reduce_scatter_mean(grad_w_out_full_local, dim=1, cfg=cfg)

    # 4. W_out[F, D_out] = AllGather(W_out[F, D_out_X])
    full_w_out = all_gather_concat(model.w_out_shard, dim=1, cfg=cfg)
    # 5. dTmp[B_X, F] = dOut[B_X, D_out] @ W_out[F, D_out]^T
    d_tmp = d_out @ full_w_out.transpose(0, 1)

    # 6. dW_in[D, F] {U_X} = In[B_X, D]^T @ dTmp[B_X, F]
    grad_w_in_full_local = x.transpose(0, 1) @ d_tmp
    # 7. dW_in[D_X, F] = ReduceScatter(dW_in[D, F] {U_X})
    grad_w_in_shard = reduce_scatter_mean(grad_w_in_full_local, dim=0, cfg=cfg)

    # 8. W_in[D, F] = AllGather(W_in[D_X, F])
    full_w_in = all_gather_concat(model.w_in_shard, dim=0, cfg=cfg)
    # 9. dIn[B_X, D] = dTmp[B_X, F] @ W_in[D, F]^T
    d_in = d_tmp @ full_w_in.transpose(0, 1)

    # Only the owned shards are updated locally, which is the whole point of FSDP.
    model.sgd_step(grad_w_in_shard, grad_w_out_shard, lr)
    return loss.detach(), grad_w_in_shard.detach(), d_in.detach()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    cfg = setup_distributed(args)

    try:
        validate_args(args, cfg)
        dataset = build_synthetic_dataset(args)
        loader, sampler = build_dataloader(dataset, args, cfg)
        model = initialize_model(args, cfg)

        rank0_print(
            cfg,
            (
                f"Starting FSDP training with world_size={cfg.world_size}, device={cfg.device}, "
                f"local_batch={args.batch_size}, global_batch={args.batch_size * cfg.world_size}"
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

                local_loss, grad_w_in_shard, d_in = fsdp_train_step(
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
                    grad_norm = grad_w_in_shard.norm().item()
                    d_in_norm = d_in.norm().item()
                    rank0_print(
                        cfg,
                        (
                            f"epoch={epoch:02d} step={global_step:04d} "
                            f"loss={mean_loss:.6f} grad_w_in_shard_norm={grad_norm:.6f} "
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
