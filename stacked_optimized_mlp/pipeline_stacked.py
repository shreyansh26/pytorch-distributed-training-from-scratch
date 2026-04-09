"""
Stacked pipeline-parallel training for multiple 2-matmul MLP blocks.

This extends the simple pipeline idea to a stack of MLP blocks by treating each
individual weight matrix as one pipeline stage. With `num_layers = L`, the model has
`2L` pipeline stages:

    Stage 0: X_0[B, D] @ W_in_0[D, F]
    Stage 1: T_0[B, F] @ W_out_0[F, D]
    Stage 2: X_1[B, D] @ W_in_1[D, F]
    Stage 3: T_1[B, F] @ W_out_1[F, D]
    ...

Activations are copied forward between ranks, and the input-gradient of each stage is
copied backward to the previous rank, matching the pipelining algorithm in
`training.md`.
"""

import argparse
import math
import time
from dataclasses import dataclass

import torch
from torch.utils.data import TensorDataset

from simple_mlp.utils import (
    DistributedConfig,
    build_replicated_dataloader,
    cleanup_distributed,
    format_step_timing,
    format_training_timing,
    get_pipeline_stage_range,
    rank0_print,
    seed_everything,
    setup_distributed,
)


@dataclass
class PipelineStackedMLP:
    stage_indices: list[int]
    weights: list[torch.Tensor]

    @torch.no_grad()
    def sgd_step(self, grads: list[torch.Tensor], lr: float) -> None:
        for stage_offset, grad in enumerate(grads):
            self.weights[stage_offset] -= lr * grad


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stacked pipeline-parallel training for multiple 2-layer MLP blocks.")
    parser.add_argument("--num-samples", type=int, default=16384)
    parser.add_argument("--model-dim", type=int, default=1024)
    parser.add_argument("--hidden-dim", type=int, default=4096)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512, help="Global batch size shared across the pipeline.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--backend", choices=("auto", "gloo", "nccl"), default="auto")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--log-timing", action="store_true", help="Log per-step and total training time.")
    parser.add_argument("--optimized", action="store_true", help="Accepted for harness symmetry; currently a no-op.")
    return parser.parse_args()


def build_stacked_synthetic_dataset(args: argparse.Namespace) -> TensorDataset:
    generator = torch.Generator().manual_seed(args.seed)

    x = torch.randn(args.num_samples, args.model_dim, generator=generator)

    teacher_weights: list[torch.Tensor] = []
    for stage_idx in range(2 * args.num_layers):
        in_dim, out_dim = stage_shape(args, stage_idx)
        weight = torch.randn(in_dim, out_dim, generator=generator)
        weight /= math.sqrt(in_dim)
        teacher_weights.append(weight)

    y = x
    for weight in teacher_weights:
        y = y @ weight

    if args.noise_std > 0.0:
        y = y + args.noise_std * torch.randn(y.shape, generator=generator)
    return TensorDataset(x, y)


def stage_shape(args: argparse.Namespace, stage_idx: int) -> tuple[int, int]:
    if stage_idx % 2 == 0:
        return args.model_dim, args.hidden_dim
    return args.hidden_dim, args.model_dim


def validate_args(args: argparse.Namespace, cfg: DistributedConfig) -> None:
    num_stages = 2 * args.num_layers
    if cfg.world_size > num_stages:
        raise ValueError(f"Pipeline parallelism requires world_size <= num_stages, got {cfg.world_size} > {num_stages}.")


def initialize_model(args: argparse.Namespace, cfg: DistributedConfig) -> PipelineStackedMLP:
    generator = torch.Generator().manual_seed(args.seed + 1)
    full_weights: list[torch.Tensor] = []
    for stage_idx in range(2 * args.num_layers):
        in_dim, out_dim = stage_shape(args, stage_idx)
        weight = torch.randn(in_dim, out_dim, generator=generator)
        weight /= math.sqrt(in_dim)
        full_weights.append(weight)

    start_stage, end_stage = get_pipeline_stage_range(
        num_stages=2 * args.num_layers,
        world_size=cfg.world_size,
        rank=cfg.rank,
    )
    local_stage_indices = list(range(start_stage, end_stage))
    local_weights = [full_weights[stage_idx].to(cfg.device) for stage_idx in local_stage_indices]
    return PipelineStackedMLP(stage_indices=local_stage_indices, weights=local_weights)


def pipeline_stacked_train_step(
    model: PipelineStackedMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    lr: float,
    cfg: DistributedConfig,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = x.shape[0]
    first_stage = model.stage_indices[0]
    last_stage = model.stage_indices[-1]

    if cfg.rank == 0:
        current = x
    else:
        current = torch.empty((batch_size, stage_shape(args, first_stage)[0]), device=cfg.device)
        torch.distributed.recv(current, src=cfg.rank - 1, tag=0)

    local_inputs: list[torch.Tensor] = []
    for weight in model.weights:
        local_inputs.append(current)
        current = current @ weight

    if cfg.rank != cfg.world_size - 1:
        torch.distributed.send(current.contiguous(), dst=cfg.rank + 1, tag=0)
        d_current = torch.empty((batch_size, stage_shape(args, last_stage)[1]), device=cfg.device)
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
            rank0_print(cfg, "The stacked pipeline implementation currently has no separate optimized path; using the naive schedule.")

        dataset = build_stacked_synthetic_dataset(args)
        loader, sampler = build_replicated_dataloader(dataset, args, cfg)
        model = initialize_model(args, cfg)

        rank0_print(
            cfg,
            (
                f"Starting stacked pipeline training with world_size={cfg.world_size}, device={cfg.device}, "
                f"global_batch={args.batch_size}, num_layers={args.num_layers}, "
                f"model_dim={args.model_dim}, hidden_dim={args.hidden_dim}, optimized=False"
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

                local_loss, grad_w_first, d_in = pipeline_stacked_train_step(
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
