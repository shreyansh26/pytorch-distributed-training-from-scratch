"""
Minimal pipeline-parallel training for the 2-matmul MLP block from `training.md`.

This script mirrors the blog's simple pipeline algorithm:

    Rank 0: Tmp[B, F] = In[B, D] @ W_in[D, F]
    Rank 1: Out[B, D_out] = Tmp[B, F] @ W_out[F, D_out]

The resulting activations are sent forward between stages during the forward pass,
and the gradient with respect to the stage input is sent backward during the backward
pass. Since the toy MLP has only two weights, pipeline parallelism can use at most
two ranks here.

Unlike DP/FSDP, the batch is not sharded. Every pipeline stage works on the full
global batch for that step.
"""

import argparse
import math
import time
from dataclasses import dataclass

import torch

from simple_mlp.utils import (
    DistributedConfig,
    build_replicated_dataloader,
    build_synthetic_dataset,
    cleanup_distributed,
    format_step_timing,
    format_training_timing,
    get_pipeline_stage_range,
    rank0_print,
    seed_everything,
    setup_distributed,
)


@dataclass
class PipelineTwoLayerMLP:
    stage_indices: list[int]
    weights: list[torch.Tensor]

    @torch.no_grad()
    def sgd_step(self, grads: list[torch.Tensor], lr: float) -> None:
        for stage_offset, grad in enumerate(grads):
            self.weights[stage_offset] -= lr * grad


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline-parallel training for a 2-layer MLP block.")
    parser.add_argument("--num-samples", type=int, default=16384)
    parser.add_argument("--input-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--output-dim", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=512, help="Global batch size shared across the pipeline.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-2)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--backend", choices=("auto", "gloo", "nccl"), default="auto")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--log-timing", action="store_true", help="Log per-step and total training time.")
    parser.add_argument("--optimized", action="store_true", help="Accepted for harness symmetry; currently a no-op.")
    return parser.parse_args()


def stage_shapes(args: argparse.Namespace) -> list[tuple[int, int]]:
    return [
        (args.input_dim, args.hidden_dim),
        (args.hidden_dim, args.output_dim),
    ]


def validate_args(args: argparse.Namespace, cfg: DistributedConfig) -> None:
    if cfg.world_size > 2:
        raise ValueError(f"Pipeline parallelism for the simple MLP supports at most 2 ranks, got world_size={cfg.world_size}.")


def initialize_model(args: argparse.Namespace, cfg: DistributedConfig) -> PipelineTwoLayerMLP:
    generator = torch.Generator().manual_seed(args.seed + 1)
    full_weights = [
        torch.randn(args.input_dim, args.hidden_dim, generator=generator) / math.sqrt(args.input_dim),
        torch.randn(args.hidden_dim, args.output_dim, generator=generator) / math.sqrt(args.hidden_dim),
    ]

    start_stage, end_stage = get_pipeline_stage_range(num_stages=2, world_size=cfg.world_size, rank=cfg.rank)
    local_stage_indices = list(range(start_stage, end_stage))
    local_weights = [full_weights[stage_idx].to(cfg.device) for stage_idx in local_stage_indices]
    return PipelineTwoLayerMLP(stage_indices=local_stage_indices, weights=local_weights)


def pipeline_train_step(
    model: PipelineTwoLayerMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    lr: float,
    cfg: DistributedConfig,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shapes = stage_shapes(args)
    batch_size = x.shape[0]
    start_stage = model.stage_indices[0]

    if cfg.rank == 0:
        current = x
    else:
        current = torch.empty((batch_size, shapes[start_stage][0]), device=cfg.device)
        torch.distributed.recv(current, src=cfg.rank - 1, tag=0)

    local_inputs: list[torch.Tensor] = []
    for weight in model.weights:
        local_inputs.append(current)
        current = current @ weight

    if cfg.rank != cfg.world_size - 1:
        torch.distributed.send(current.contiguous(), dst=cfg.rank + 1, tag=0)
        d_current = torch.empty((batch_size, shapes[start_stage][0] if start_stage == 1 else shapes[1][0]), device=cfg.device)
        torch.distributed.recv(d_current, src=cfg.rank + 1, tag=1)
        loss = torch.zeros((), device=cfg.device)
    else:
        out = current
        loss = torch.mean((out - y) ** 2)
        d_current = 2.0 * (out - y) / out.numel()

    grads = [torch.empty_like(weight) for weight in model.weights]
    for local_idx in reversed(range(len(model.weights))):
        input_activation = local_inputs[local_idx]
        weight = model.weights[local_idx]
        grads[local_idx] = input_activation.transpose(0, 1) @ d_current
        d_current = d_current @ weight.transpose(0, 1)

    if cfg.rank != 0:
        torch.distributed.send(d_current.contiguous(), dst=cfg.rank - 1, tag=1)

    if cfg.distributed:
        torch.distributed.broadcast(loss, src=cfg.world_size - 1)

    d_in = d_current
    model.sgd_step(grads, lr)
    return loss.detach(), grads[0].detach(), d_in.detach()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    cfg = setup_distributed(args)

    try:
        validate_args(args, cfg)
        if args.optimized:
            rank0_print(cfg, "The pipeline implementation currently has no separate optimized path; using the naive schedule.")

        dataset = build_synthetic_dataset(args)
        loader, sampler = build_replicated_dataloader(dataset, args, cfg)
        model = initialize_model(args, cfg)

        rank0_print(
            cfg,
            (
                f"Starting pipeline training with world_size={cfg.world_size}, device={cfg.device}, "
                f"global_batch={args.batch_size}, optimized=False"
            ),
        )

        global_step = 0
        step_times_ms: list[float] = []
        training_start_time = time.perf_counter()
        for epoch in range(args.epochs):
            sampler.set_epoch(epoch)

            epoch_loss = 0.0
            num_batches = 0

            for batch_x, batch_y in loader:
                step_start_time = time.perf_counter()
                batch_x = batch_x.to(cfg.device, non_blocking=True)
                batch_y = batch_y.to(cfg.device, non_blocking=True)

                local_loss, grad_w_first, d_in = pipeline_train_step(
                    model=model,
                    x=batch_x,
                    y=batch_y,
                    lr=args.lr,
                    cfg=cfg,
                    args=args,
                )

                mean_loss = local_loss.item()
                step_time_ms = (time.perf_counter() - step_start_time) * 1e3
                if args.log_timing:
                    step_times_ms.append(step_time_ms)
                epoch_loss += mean_loss
                num_batches += 1

                if global_step % args.log_every == 0:
                    grad_norm = grad_w_first.norm().item()
                    d_in_norm = d_in.norm().item()
                    rank0_print(
                        cfg,
                        (
                            f"epoch={epoch:02d} step={global_step:04d} "
                            f"loss={mean_loss:.6f} grad_w_first_norm={grad_norm:.6f} "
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
