#!/bin/bash
set -euo pipefail
set -x

gpu_list="${CUDA_VISIBLE_DEVICES:-1,2,3,4}"
log_dir="/tmp/dist_training_eq"

mkdir -p "$log_dir"

CUDA_VISIBLE_DEVICES="$gpu_list" torchrun --standalone --nproc-per-node=4 --module simple_mlp.dp \
  --device cuda --backend nccl \
  --seed 0 \
  --num-samples 16384 \
  --input-dim 64 \
  --hidden-dim 256 \
  --output-dim 32 \
  --batch-size 128 \
  --epochs 5 \
  --lr 5e-2 \
  --noise-std 0.01 \
  --log-timing \
  --log-every 1 \
  > "$log_dir/dp.log" 2>&1

CUDA_VISIBLE_DEVICES="$gpu_list" torchrun --standalone --nproc-per-node=4 --module simple_mlp.fsdp \
  --device cuda --backend nccl \
  --seed 0 \
  --num-samples 16384 \
  --input-dim 64 \
  --hidden-dim 256 \
  --output-dim 32 \
  --batch-size 128 \
  --epochs 5 \
  --lr 5e-2 \
  --noise-std 0.01 \
  --log-timing \
  --log-every 1 \
  > "$log_dir/fsdp.log" 2>&1

CUDA_VISIBLE_DEVICES="$gpu_list" torchrun --standalone --nproc-per-node=4 --module simple_mlp.tp \
  --device cuda --backend nccl \
  --seed 0 \
  --num-samples 16384 \
  --input-dim 64 \
  --hidden-dim 256 \
  --output-dim 32 \
  --batch-size 512 \
  --epochs 5 \
  --lr 5e-2 \
  --noise-std 0.01 \
  --log-timing \
  --log-every 1 \
  > "$log_dir/tp.log" 2>&1

CUDA_VISIBLE_DEVICES="$gpu_list" torchrun --standalone --nproc-per-node=4 --module simple_mlp.fsdp_tp \
  --device cuda --backend nccl \
  --seed 0 \
  --num-samples 16384 \
  --input-dim 64 \
  --hidden-dim 256 \
  --output-dim 32 \
  --batch-size 256 \
  --epochs 5 \
  --lr 5e-2 \
  --noise-std 0.01 \
  --log-timing \
  --log-every 1 \
  --fsdp-size 2 \
  --tp-size 2 \
  > "$log_dir/fsdp_tp.log" 2>&1

CUDA_VISIBLE_DEVICES="$gpu_list" torchrun --standalone --nproc-per-node=2 --module simple_mlp.pipeline \
  --device cuda --backend nccl \
  --seed 0 \
  --num-samples 16384 \
  --input-dim 64 \
  --hidden-dim 256 \
  --output-dim 32 \
  --batch-size 512 \
  --epochs 5 \
  --lr 5e-2 \
  --noise-std 0.01 \
  --log-timing \
  --log-every 1 \
  > "$log_dir/pipeline.log" 2>&1

python3 compare.py --dir "$log_dir"