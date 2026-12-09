#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

NUM_BATCHES="${NUM_BATCHES:-100}"
COMMON_ARGS=(
  --dataset cifar10
  --arch resnet18
  --epsilon 8
  --steps 20
  --step_size 2
  --rho 0.02
  --num_batches "$NUM_BATCHES"
)

echo "=== Standard-trained ResNet-18 ==="
python compare_with_baseline.py "${COMMON_ARGS[@]}" \
  --file_name basic_training

echo "=== Adversarially trained ResNet-18 ==="
python compare_with_baseline.py "${COMMON_ARGS[@]}" \
  --file_name pgd_adversarial_training \
  --epoch_eval 150
