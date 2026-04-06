"""
Minimal data-parallel training for the 2-matmul MLP block from `training.md`.

This script intentionally mirrors the pure data parallelism algorithm in the blog:

    Tmp[B_X, F] = In[B_X, D] @ W_in[D, F]
    Out[B_X, D_out] = Tmp[B_X, F] @ W_out[F, D_out]

Each rank owns a different shard of the batch, but every rank stores a full copy of
`W_in` and `W_out`. The forward pass has no communication. In the backward pass,
each rank computes its local gradients and we average them with `torch.distributed.all_reduce`
before applying the SGD update, exactly as in the markdown algorithm.

Run examples
------------
Single process:
    python -m simple_mlp.dp

4-way data parallel training on one machine:
    torchrun --standalone --nproc-per-node=4 --module simple_mlp.dp

Force CPU backend:
    torchrun --standalone --nproc-per-node=4 --module simple_mlp.dp --device cpu --backend gloo

Use GPUs if available:
    torchrun --standalone --nproc-per-node=4 --module simple_mlp.dp --device cuda
"""

import argparse
import math
import time
from dataclasses import dataclass

import torch
import torch.distributed as dist

from simple_mlp.utils import (
    DistributedConfig,
    all_reduce_mean,
    build_dataloader,
    build_synthetic_dataset,
    cleanup_distributed,
    format_step_timing,
    format_training_timing,
    rank0_print,
    seed_everything,
    setup_distributed,
)


@dataclass
class TwoLayerMLP:
    w_in: torch.Tensor
    w_out: torch.Tensor

    @torch.no_grad()
    def sgd_step(self, grad_w_in: torch.Tensor, grad_w_out: torch.Tensor, lr: float) -> None:
        self.w_in -= lr * grad_w_in
        self.w_out -= lr * grad_w_out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pure data parallel training for a 2-layer MLP block.")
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


def initialize_model(args: argparse.Namespace, cfg: DistributedConfig) -> TwoLayerMLP:
    generator = torch.Generator().manual_seed(args.seed + 1)

    w_in = torch.randn(args.input_dim, args.hidden_dim, generator=generator)
    w_in /= math.sqrt(args.input_dim)
    w_out = torch.randn(args.hidden_dim, args.output_dim, generator=generator)
    w_out /= math.sqrt(args.hidden_dim)

    w_in = w_in.to(cfg.device)
    w_out = w_out.to(cfg.device)

    model = TwoLayerMLP(w_in=w_in, w_out=w_out)

    # All ranks start from the same replicated parameters, just like textbook DP.
    if cfg.distributed:
        dist.broadcast(model.w_in, src=0)
        dist.broadcast(model.w_out, src=0)

    return model


def data_parallel_train_step(
    model: TwoLayerMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    lr: float,
    cfg: DistributedConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # --------------------------- Forward pass ---------------------------
    # 1. Tmp[B_X, F] = In[B_X, D] @ W_in[D, F]
    tmp = x @ model.w_in
    # 2. Out[B_X, D_out] = Tmp[B_X, F] @ W_out[F, D_out]
    out = tmp @ model.w_out
    # 3. Loss[B_X] = ...
    loss = torch.mean((out - y) ** 2)

    # --------------------------- Backward pass --------------------------
    # For loss = mean((out - y)^2), we have:
    # dOut = 2 * (Out - Y) / numel(Out)
    d_out = 2.0 * (out - y) / out.numel()

    # 1. dW_out[F, D_out] {U_X} = Tmp[B_X, F]^T @ dOut[B_X, D_out]
    grad_w_out_local = tmp.transpose(0, 1) @ d_out
    # 2. dW_out[F, D_out] = AllReduce(dW_out[F, D_out] {U_X})
    grad_w_out = all_reduce_mean(grad_w_out_local, cfg)

    # 3. dTmp[B_X, F] = dOut[B_X, D_out] @ W_out[F, D_out]^T
    d_tmp = d_out @ model.w_out.transpose(0, 1)

    # 4. dW_in[D, F] {U_X} = In[B_X, D]^T @ dTmp[B_X, F]
    grad_w_in_local = x.transpose(0, 1) @ d_tmp
    # 5. dW_in[D, F] = AllReduce(dW_in[D, F] {U_X})
    grad_w_in = all_reduce_mean(grad_w_in_local, cfg)

    # 6. dIn[B_X, D] = dTmp[B_X, F] @ W_in[D, F]^T
    d_in = d_tmp @ model.w_in.transpose(0, 1)

    # Once gradients are synchronized, every rank applies the same SGD update.
    model.sgd_step(grad_w_in, grad_w_out, lr)
    return loss.detach(), grad_w_in.detach(), d_in.detach()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    cfg = setup_distributed(args)

    try:
        dataset = build_synthetic_dataset(args)
        loader, sampler = build_dataloader(dataset, args, cfg)
        model = initialize_model(args, cfg)

        rank0_print(
            cfg,
            (
                f"Starting training with world_size={cfg.world_size}, device={cfg.device}, "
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

                local_loss, grad_w_in, d_in = data_parallel_train_step(
                    model=model,
                    x=batch_x,
                    y=batch_y,
                    lr=args.lr,
                    cfg=cfg,
                )

                # Averaging the scalar loss is only for readable logging.
                mean_loss = all_reduce_mean(local_loss, cfg).item()
                step_time_ms = (time.perf_counter() - step_start_time) * 1e3
                if args.log_timing:
                    step_times_ms.append(step_time_ms)
                epoch_loss += mean_loss
                num_batches += 1

                if global_step % args.log_every == 0:
                    grad_norm = grad_w_in.norm().item()
                    d_in_norm = d_in.norm().item()
                    rank0_print(
                        cfg,
                        (
                            f"epoch={epoch:02d} step={global_step:04d} "
                            f"loss={mean_loss:.6f} grad_w_in_norm={grad_norm:.6f} "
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
