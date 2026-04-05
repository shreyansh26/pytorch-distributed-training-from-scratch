import argparse
import math
from argparse import Namespace
from dataclasses import dataclass

import torch

from utils import (
    DistributedConfig,
    all_gather_concat,
    all_reduce_mean,
    build_dataloader,
    build_synthetic_dataset,
    cleanup_distributed,
    ensure_divisible,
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
    in_full = all_gather_concat(x_shard, dim=1, cfg=cfg)
    # 2. Tmp[B, F_Y] = In[B, D] @ W_in[D, F_Y] 
    tmp = in_full @ model.w_in_shard

    # 3. Out[B, D] {U_Y} = Tmp[B, F_Y] @ W_out[F_Y, D]
    out_local = tmp @ model.w_out_shard
    # 4. Out[B, D_Y] = ReduceScatter(Out[B, D] {U_Y})
    out_shard = reduce_scatter_mean(out_local, dim=1, cfg=cfg)
    # 5. Loss[B_X] = ...
    loss_shard = torch.mean((out_shard - y_shard) ** 2)

    # --------------------------- Backward pass --------------------------
    # 1. dOut[B, D_Y] = ...
    d_out_shard = 2.0 * (out_shard - y_shard) / out_shard.numel()

    # 2. dOut[B, D] = AllGather(dOut[B, D_Y])
    d_out_full = all_gather_concat(d_out_shard, dim=1, cfg=cfg)
    # 3. dW_out[F_Y, D] = Tmp[B, F_Y]^T @ dOut[B, D]
    grad_w_out_shard = tmp.transpose(0, 1) @ d_out_full

    # 4. dTmp[B, F_Y] = dOut[B, D] @ W_out[F_Y, D]^T
    d_tmp = d_out_full @ model.w_out_shard.transpose(0, 1)
    # 5. In[B, D] = AllGather(In[B, D_Y])
    # in_full = in_full

    # 6. dW_in[D, F_Y] = In[B, D]^T @ dTmp[B, F_Y]
    grad_w_in_shard = in_full @ d_tmp
    # 7. dIn[B, D] {U_Y} = dTmp[B, F_Y] @ W_in[D, F_Y]^T
    d_in_local = d_tmp @ model.w_in_shard.transpose(0, 1)

    # 8.dIn[B, D_Y] = ReduceScatter(dIn[B, D] {U_Y}) 
    d_in_shard = reduce_scatter_mean(d_in_local, dim=1, cfg=cfg)

    # Only the owned shards are updated locally, which is the whole point of FSDP.
    model.sgd_step(grad_w_in_shard, grad_w_out_shard, lr)
    return loss_shard.detach(), grad_w_in_shard.detach(), d_in_shard.detach()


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
                f"Starting TP training with world_size={cfg.world_size}, device={cfg.device}, "
                f"local_batch={args.batch_size}, global_batch={args.batch_size * cfg.world_size}"
            ),
        )

        global_step = 0
        for epoch in range(args.epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)

            epoch_loss = 0.0
            num_batches = 0

            for batch_x, batch_y in loader:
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
                        ),
                    )
                global_step += 1

            rank0_print(
                cfg,
                f"epoch={epoch:02d} mean_loss={epoch_loss / max(num_batches, 1):.6f}",
            )
    finally:
        cleanup_distributed(cfg)


if __name__ == "__main__":
    main()
