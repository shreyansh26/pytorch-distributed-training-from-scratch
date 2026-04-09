#!/bin/bash
set -euo pipefail
set -x

mode="naive"
extra_args=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --optimized)
      mode="optimized"
      extra_args+=(--optimized)
      shift
      ;;
    *)
      echo "Usage: $0 [--optimized]" >&2
      exit 1
      ;;
  esac
done

naive_log_dir="/tmp/dist_training_eq_stacked_naive"
optimized_log_dir="/tmp/dist_training_eq_stacked_optimized"
log_dir="$naive_log_dir"
if [[ "$mode" == "optimized" ]]; then
  log_dir="$optimized_log_dir"
fi

gpu_list="${CUDA_VISIBLE_DEVICES:-1,2,3,4}"

mkdir -p "$log_dir"

CUDA_VISIBLE_DEVICES="$gpu_list" torchrun --standalone --nproc-per-node=4 --module stacked_optimized_mlp.dp_stacked \
  --device cuda --backend nccl \
  --seed 0 \
  --num-samples 16384 \
  --model-dim 1024 \
  --hidden-dim 4096 \
  --num-layers 8 \
  --batch-size 128 \
  --epochs 5 \
  --lr 5e-3 \
  --noise-std 0.01 \
  --log-timing \
  --log-every 1 \
  "${extra_args[@]}" \
  > "$log_dir/dp.log" 2>&1

CUDA_VISIBLE_DEVICES="$gpu_list" torchrun --standalone --nproc-per-node=4 --module stacked_optimized_mlp.fsdp_stacked \
  --device cuda --backend nccl \
  --seed 0 \
  --num-samples 16384 \
  --model-dim 1024 \
  --hidden-dim 4096 \
  --num-layers 8 \
  --batch-size 128 \
  --epochs 5 \
  --lr 5e-3 \
  --noise-std 0.01 \
  --log-timing \
  --log-every 1 \
  "${extra_args[@]}" \
  > "$log_dir/fsdp.log" 2>&1

CUDA_VISIBLE_DEVICES="$gpu_list" torchrun --standalone --nproc-per-node=4 --module stacked_optimized_mlp.tp_stacked \
  --device cuda --backend nccl \
  --seed 0 \
  --num-samples 16384 \
  --model-dim 1024 \
  --hidden-dim 4096 \
  --num-layers 8 \
  --batch-size 512 \
  --epochs 5 \
  --lr 5e-3 \
  --noise-std 0.01 \
  --log-timing \
  --log-every 1 \
  "${extra_args[@]}" \
  > "$log_dir/tp.log" 2>&1

CUDA_VISIBLE_DEVICES="$gpu_list" torchrun --standalone --nproc-per-node=4 --module stacked_optimized_mlp.fsdp_tp_stacked \
  --device cuda --backend nccl \
  --seed 0 \
  --num-samples 16384 \
  --model-dim 1024 \
  --hidden-dim 4096 \
  --num-layers 8 \
  --batch-size 256 \
  --epochs 5 \
  --lr 5e-3 \
  --noise-std 0.01 \
  --log-timing \
  --log-every 1 \
  --fsdp-size 2 \
  --tp-size 2 \
  "${extra_args[@]}" \
  > "$log_dir/fsdp_tp.log" 2>&1

CUDA_VISIBLE_DEVICES="$gpu_list" torchrun --standalone --nproc-per-node=4 --module stacked_optimized_mlp.pp_stacked \
  --device cuda --backend nccl \
  --seed 0 \
  --num-samples 16384 \
  --model-dim 1024 \
  --hidden-dim 4096 \
  --num-layers 8 \
  --batch-size 512 \
  --epochs 5 \
  --lr 5e-3 \
  --noise-std 0.01 \
  --log-timing \
  --log-every 1 \
  "${extra_args[@]}" \
  > "$log_dir/pp.log" 2>&1

if [[ -f "$naive_log_dir/dp.log" && -f "$naive_log_dir/fsdp.log" && -f "$naive_log_dir/tp.log" && -f "$naive_log_dir/fsdp_tp.log" && -f "$naive_log_dir/pp.log" && -f "$optimized_log_dir/dp.log" && -f "$optimized_log_dir/fsdp.log" && -f "$optimized_log_dir/tp.log" && -f "$optimized_log_dir/fsdp_tp.log" && -f "$optimized_log_dir/pp.log" ]]; then
  python3 compare.py --baseline-dir "$naive_log_dir" --candidate-dir "$optimized_log_dir"
else
  python3 compare.py --dir "$log_dir"
fi
