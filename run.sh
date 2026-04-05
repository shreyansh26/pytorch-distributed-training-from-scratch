#!/bin/bash
set -x

mkdir -p /tmp/dist_training_eq

CUDA_VISIBLE_DEVICES=2,3,4,5 torchrun --standalone --nproc-per-node=4 dp.py \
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
  --log-every 1 \
  > /tmp/dist_training_eq/dp.log 2>&1

CUDA_VISIBLE_DEVICES=2,3,4,5 torchrun --standalone --nproc-per-node=4 fsdp.py \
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
  --log-every 1 \
  > /tmp/dist_training_eq/fsdp.log 2>&1

CUDA_VISIBLE_DEVICES=2,3,4,5 torchrun --standalone --nproc-per-node=4 tp.py \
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
  --log-every 1 \
  > /tmp/dist_training_eq/tp.log 2>&1