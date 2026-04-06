"""
Minimal tensor-parallel training for the 2-matmul MLP block from `training.md`.

This script intentionally mirrors the blog's 1D tensor-parallel / Megatron-style
algorithm:

    In[B, D_in_Y] = shard_x(batch)
    Tmp[B, F_Y] = AllGather(In[B, D_in_Y]) @ W_in[D_in, F_Y]
    Out[B, D_out_Y] = ReduceScatter(Tmp[B, F_Y] @ W_out[F_Y, D_out])

Each rank stores only:
    W_in shard:  [input_dim, hidden_dim / world_size]
    W_out shard: [hidden_dim / world_size, output_dim]

Unlike `dp.py` and `fsdp.py`, tensor parallelism does not shard the batch across
ranks. Every rank processes the same sample indices in the same order, but only owns:
    x shard: [batch_size, input_dim / world_size]
    y shard: [batch_size, output_dim / world_size]

The forward pass all-gathers the input feature shards before the first matmul and
reduce-scatters the output activations after the second matmul. The backward pass
applies the transpose communication pattern for `d_out` and `d_in`, while each rank
computes and updates only its local parameter shards.

Run examples
------------
Single process:
    python -m simple_mlp.tp

4-way tensor parallel training on one machine:
    torchrun --standalone --nproc-per-node=4 --module simple_mlp.tp

Force CPU backend:
    torchrun --standalone --nproc-per-node=4 --module simple_mlp.tp --device cpu --backend gloo

Use GPUs if available:
    torchrun --standalone --nproc-per-node=4 --module simple_mlp.tp --device cuda

Match the effective global batch size of `dp.py --batch-size 128` or
`fsdp.py --batch-size 128` on 4 ranks:
    torchrun --standalone --nproc-per-node=4 --module simple_mlp.tp --device cuda --batch-size 512

Notes
-----
- `input_dim`, `hidden_dim`, and `output_dim` must be divisible by `world_size`.
- `--batch-size` is the global batch size shared by the tensor-parallel group, not a
  per-rank batch size.
- This is a didactic from-scratch implementation, not `torch.distributed.tensor` or
  Megatron-LM.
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
    build_feature_sharded_dataloader,
    build_synthetic_dataset,
    cleanup_distributed,
    ensure_divisible,
    format_step_timing,
    format_training_timing,
    rank0_print,
    reduce_scatter_sum,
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
    parser = argparse.ArgumentParser(description="Tensor-parallel training for a 2-layer MLP block.")
    parser.add_argument("--num-samples", type=int, default=16384)
    parser.add_argument("--input-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--output-dim", type=int, default=32)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Global batch size shared across all tensor-parallel ranks.",
    )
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
    ensure_divisible(args.hidden_dim, cfg.world_size, "hidden_dim")
    ensure_divisible(args.output_dim, cfg.world_size, "output_dim")


def initialize_model(args: Namespace, cfg: DistributedConfig) -> ShardedTwoLayerMLP:
    generator = torch.Generator().manual_seed(args.seed + 1)

    full_w_in = torch.randn(args.input_dim, args.hidden_dim, generator=generator)
    full_w_in /= math.sqrt(args.input_dim)
    full_w_out = torch.randn(args.hidden_dim, args.output_dim, generator=generator)
    full_w_out /= math.sqrt(args.hidden_dim)

    w_in_shard = shard_tensor(full_w_in, dim=1, cfg=cfg).to(cfg.device)
    w_out_shard = shard_tensor(full_w_out, dim=0, cfg=cfg).to(cfg.device)
    return ShardedTwoLayerMLP(w_in_shard=w_in_shard, w_out_shard=w_out_shard)


def tp_train_step(
    model: ShardedTwoLayerMLP,
    x_shard: torch.Tensor,
    y_shard: torch.Tensor,
    lr: float,
    cfg: DistributedConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # --------------------------- Forward pass ---------------------------
    # 1. In[B, D] = AllGather(In[B, D_Y])
    x = all_gather_concat(x_shard, dim=1, cfg=cfg)
    # 2. Tmp[B, F_Y] = In[B, D] @ W_in[D, F_Y] 
    tmp = x @ model.w_in_shard

    # 3. Out[B, D] {U_Y} = Tmp[B, F_Y] @ W_out[F_Y, D]
    out_local = tmp @ model.w_out_shard
    # 4. Out[B, D_Y] = ReduceScatter(Out[B, D] {U_Y})
    out_shard = reduce_scatter_sum(out_local, dim=1, cfg=cfg)
    # 5. Loss[B] = ...
    loss = torch.mean((out_shard - y_shard) ** 2)

    # --------------------------- Backward pass --------------------------
    # 1. dOut[B, D_Y] = ...
    global_output_numel = out_shard.numel() * cfg.world_size
    d_out_shard = 2.0 * (out_shard - y_shard) / global_output_numel

    # 2. dOut[B, D] = AllGather(dOut[B, D_Y])
    d_out = all_gather_concat(d_out_shard, dim=1, cfg=cfg)
    # 3. dW_out[F_Y, D] = Tmp[B, F_Y]^T @ dOut[B, D]
    grad_w_out_shard = tmp.transpose(0, 1) @ d_out

    # 4. dTmp[B, F_Y] = dOut[B, D] @ W_out[F_Y, D]^T
    d_tmp = d_out @ model.w_out_shard.transpose(0, 1)
    # 5. In[B, D] = AllGather(In[B, D_Y]) (reused from the forward pass)

    # 6. dW_in[D, F_Y] = In[B, D]^T @ dTmp[B, F_Y]
    grad_w_in_shard = x.transpose(0, 1) @ d_tmp
    # 7. dIn[B, D] {U_Y} = dTmp[B, F_Y] @ W_in[D, F_Y]^T
    d_in_local = d_tmp @ model.w_in_shard.transpose(0, 1)

    # 8. dIn[B, D_Y] = ReduceScatter(dIn[B, D] {U_Y})
    d_in = reduce_scatter_sum(d_in_local, dim=1, cfg=cfg)

    # Only the owned tensor-parallel shards are updated locally.
    model.sgd_step(grad_w_in_shard, grad_w_out_shard, lr)
    return loss.detach(), grad_w_in_shard.detach(), d_in.detach()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    cfg = setup_distributed(args)

    try:
        validate_args(args, cfg)
        dataset = build_synthetic_dataset(args)
        loader, sampler = build_feature_sharded_dataloader(dataset, args, cfg)
        model = initialize_model(args, cfg)

        rank0_print(
            cfg,
            (
                f"Starting TP training with world_size={cfg.world_size}, device={cfg.device}, "
                f"feature_shard_batch={args.batch_size}, global_batch={args.batch_size}"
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

                local_loss, grad_w_in_shard, d_in = tp_train_step(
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
