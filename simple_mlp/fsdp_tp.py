"""
Minimal mixed FSDP + tensor-parallel training for the 2-matmul MLP block from
`training.md`.

This script mirrors the blog's combined sharding algorithm on a 2D device mesh:

    In[B_X, D_in_Y] * W_in[D_in_X, F_Y] * W_out[F_Y, D_out_X] -> Out[B_X, D_out_Y]

Each rank stores only:
    W_in shard:  [input_dim / fsdp_world_size, hidden_dim / tp_world_size]
    W_out shard: [hidden_dim / tp_world_size, output_dim / fsdp_world_size]

Each rank sees only:
    x shard: [local_batch, input_dim / tp_world_size]
    y shard: [local_batch, output_dim / tp_world_size]

The batch dimension is sharded only across the FSDP axis `X`, while the feature
dimension is sharded only across the tensor-parallel axis `Y`. So every rank in the
same TP group processes the same sample indices, but a different feature shard.

Run examples
------------
Single process:
    python -m simple_mlp.fsdp_tp

4-way mixed FSDP + TP on one machine with a 2x2 mesh:
    torchrun --standalone --nproc-per-node=4 --module simple_mlp.fsdp_tp --fsdp-size 2 --tp-size 2

Force CPU backend:
    torchrun --standalone --nproc-per-node=4 --module simple_mlp.fsdp_tp --device cpu --backend gloo --fsdp-size 2 --tp-size 2

Use GPUs if available:
    torchrun --standalone --nproc-per-node=4 --module simple_mlp.fsdp_tp --device cuda --fsdp-size 2 --tp-size 2

Match the effective global batch size of `dp.py --batch-size 128`,
`fsdp.py --batch-size 128`, or `tp.py --batch-size 512` on 4 ranks with a 2x2 mesh:
    torchrun --standalone --nproc-per-node=4 --module simple_mlp.fsdp_tp --device cuda --fsdp-size 2 --tp-size 2 --batch-size 256

Notes
-----
- `input_dim` and `output_dim` must be divisible by both `fsdp_size` and `tp_size`.
- `hidden_dim` must be divisible by `tp_size`.
- `--batch-size` is the per-FSDP-rank local batch size. The effective global batch is
  `batch_size * fsdp_size`.
- If `--fsdp-size` and `--tp-size` are omitted, the script infers a factorization of
  `world_size` that is as square as possible.
- This is a didactic from-scratch implementation, not `torch.distributed.fsdp.FSDP`
  or `torch.distributed.tensor`.
"""

import argparse
import math
import time
from argparse import Namespace
from dataclasses import dataclass

import torch

from simple_mlp.utils import (
    MixedDistributedConfig,
    all_gather_concat_group,
    all_reduce_mean,
    build_batch_and_feature_sharded_dataloader,
    build_synthetic_dataset,
    cleanup_distributed,
    ensure_divisible,
    format_step_timing,
    format_training_timing,
    rank0_print,
    reduce_scatter_mean_group,
    reduce_scatter_sum_group,
    seed_everything,
    setup_mixed_distributed,
    shard_tensor_for_axis,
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
    parser = argparse.ArgumentParser(description="Mixed FSDP + tensor-parallel training for a 2-layer MLP block.")
    parser.add_argument("--num-samples", type=int, default=16384)
    parser.add_argument("--input-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--output-dim", type=int, default=32)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Per-FSDP-rank local batch size.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-2)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--backend", choices=("auto", "gloo", "nccl"), default="auto")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--log-timing", action="store_true", help="Log per-step and total training time.")
    parser.add_argument(
        "--fsdp-size",
        type=int,
        default=0,
        help="Number of ranks along the FSDP axis. If 0, infer from world_size.",
    )
    parser.add_argument(
        "--tp-size",
        type=int,
        default=0,
        help="Number of ranks along the tensor-parallel axis. If 0, infer from world_size.",
    )
    return parser.parse_args()


def validate_args(args: Namespace, cfg: MixedDistributedConfig) -> None:
    ensure_divisible(args.input_dim, cfg.fsdp_world_size, "input_dim")
    ensure_divisible(args.input_dim, cfg.tp_world_size, "input_dim")
    ensure_divisible(args.hidden_dim, cfg.tp_world_size, "hidden_dim")
    ensure_divisible(args.output_dim, cfg.fsdp_world_size, "output_dim")
    ensure_divisible(args.output_dim, cfg.tp_world_size, "output_dim")


def initialize_model(args: Namespace, cfg: MixedDistributedConfig) -> ShardedTwoLayerMLP:
    generator = torch.Generator().manual_seed(args.seed + 1)

    full_w_in = torch.randn(args.input_dim, args.hidden_dim, generator=generator)
    full_w_in /= math.sqrt(args.input_dim)
    full_w_out = torch.randn(args.hidden_dim, args.output_dim, generator=generator)
    full_w_out /= math.sqrt(args.hidden_dim)

    w_in_shard = shard_tensor_for_axis(
        full_w_in,
        dim=0,
        rank=cfg.fsdp_rank,
        world_size=cfg.fsdp_world_size,
        name="input_dim",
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
        name="output_dim",
    ).to(cfg.device)

    return ShardedTwoLayerMLP(w_in_shard=w_in_shard, w_out_shard=w_out_shard)


def fsdp_tp_train_step(
    model: ShardedTwoLayerMLP,
    x_shard: torch.Tensor,
    y_shard: torch.Tensor,
    lr: float,
    cfg: MixedDistributedConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # --------------------------- Forward pass ---------------------------
    # 1. In[B_X, D] = AllGather_Y(In[B_X, D_Y])
    x = all_gather_concat_group(x_shard, dim=1, group=cfg.tp_group, world_size=cfg.tp_world_size)
    # 2. W_in[D, F_Y] = AllGather_X(W_in[D_X, F_Y])
    full_w_in = all_gather_concat_group(model.w_in_shard, dim=0, group=cfg.fsdp_group, world_size=cfg.fsdp_world_size)
    # 3. Tmp[B_X, F_Y] = In[B_X, D] @ W_in[D, F_Y]
    tmp = x @ full_w_in

    # 4. W_out[F_Y, D_out] = AllGather_X(W_out[F_Y, D_out_X])
    full_w_out = all_gather_concat_group(model.w_out_shard, dim=1, group=cfg.fsdp_group, world_size=cfg.fsdp_world_size)
    # 5. Out[B_X, D_out] {U_Y} = Tmp[B_X, F_Y] @ W_out[F_Y, D_out]
    out_local = tmp @ full_w_out
    # 6. Out[B_X, D_out_Y] = ReduceScatter_Y(Out[B_X, D_out] {U_Y})
    out_shard = reduce_scatter_sum_group(
        out_local,
        dim=1,
        group=cfg.tp_group,
        world_size=cfg.tp_world_size,
        rank=cfg.tp_rank,
    )
    # 7. Loss[B_X] = ...
    loss = torch.mean((out_shard - y_shard) ** 2)

    # --------------------------- Backward pass --------------------------
    # The TP axis owns output feature shards, so we normalize by the full output
    # width for the local batch shard; averaging over the FSDP axis happens below.
    output_numel_per_fsdp_shard = out_shard.numel() * cfg.tp_world_size
    # 1. dOut[B_X, D_out_Y] = ...
    d_out_shard = 2.0 * (out_shard - y_shard) / output_numel_per_fsdp_shard

    # 2. dOut[B_X, D_out] = AllGather_Y(dOut[B_X, D_out_Y])
    d_out = all_gather_concat_group(d_out_shard, dim=1, group=cfg.tp_group, world_size=cfg.tp_world_size)
    # 3. dW_out[F_Y, D_out] {U_X} = Tmp[B_X, F_Y]^T @ dOut[B_X, D_out]
    grad_w_out_full_local = tmp.transpose(0, 1) @ d_out
    # 4. dW_out[F_Y, D_out_X] = ReduceScatter_X(dW_out[F_Y, D_out] {U_X})
    grad_w_out_shard = reduce_scatter_mean_group(
        grad_w_out_full_local,
        dim=1,
        group=cfg.fsdp_group,
        world_size=cfg.fsdp_world_size,
        rank=cfg.fsdp_rank,
    )

    # 5. W_out[F_Y, D_out] = AllGather_X(W_out[F_Y, D_out_X])
    full_w_out = all_gather_concat_group(model.w_out_shard, dim=1, group=cfg.fsdp_group, world_size=cfg.fsdp_world_size)
    # 6. dTmp[B_X, F_Y] = dOut[B_X, D_out] @ W_out[F_Y, D_out]^T
    d_tmp = d_out @ full_w_out.transpose(0, 1)

    # 7. In[B_X, D] = AllGather_Y(In[B_X, D_Y]) (reused from the forward pass)
    # 8. dW_in[D, F_Y] {U_X} = In[B_X, D]^T @ dTmp[B_X, F_Y]
    grad_w_in_full_local = x.transpose(0, 1) @ d_tmp
    # 9. dW_in[D_X, F_Y] = ReduceScatter_X(dW_in[D, F_Y] {U_X})
    grad_w_in_shard = reduce_scatter_mean_group(
        grad_w_in_full_local,
        dim=0,
        group=cfg.fsdp_group,
        world_size=cfg.fsdp_world_size,
        rank=cfg.fsdp_rank,
    )

    # 10. W_in[D, F_Y] = AllGather_X(W_in[D_X, F_Y])
    full_w_in = all_gather_concat_group(model.w_in_shard, dim=0, group=cfg.fsdp_group, world_size=cfg.fsdp_world_size)
    # 11. dIn[B_X, D] {U_Y} = dTmp[B_X, F_Y] @ W_in[D, F_Y]^T
    d_in_local = d_tmp @ full_w_in.transpose(0, 1)
    # 12. dIn[B_X, D_Y] = ReduceScatter_Y(dIn[B_X, D] {U_Y})
    d_in = reduce_scatter_sum_group(
        d_in_local,
        dim=1,
        group=cfg.tp_group,
        world_size=cfg.tp_world_size,
        rank=cfg.tp_rank,
    )

    model.sgd_step(grad_w_in_shard, grad_w_out_shard, lr)
    return loss.detach(), grad_w_in_shard.detach(), d_in.detach()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    cfg = setup_mixed_distributed(args)

    try:
        validate_args(args, cfg)
        dataset = build_synthetic_dataset(args)
        loader, sampler = build_batch_and_feature_sharded_dataloader(dataset, args, cfg)
        model = initialize_model(args, cfg)

        rank0_print(
            cfg,
            (
                f"Starting mixed FSDP+TP training with world_size={cfg.world_size}, "
                f"mesh=({cfg.fsdp_world_size} x {cfg.tp_world_size}), device={cfg.device}, "
                f"local_batch={args.batch_size}, global_batch={args.batch_size * cfg.fsdp_world_size}"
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

                local_loss, grad_w_in_shard, d_in = fsdp_tp_train_step(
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
