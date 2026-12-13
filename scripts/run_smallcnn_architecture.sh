#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

stage="${1:-all}"
python_bin="${PYTHON:-.venv/bin/python}"
device="${DEVICE:-cuda:0}"
checkpoint_dir="${SMALLCNN_CHECKPOINT_DIR:-checkpoints/smallcnn_flat_corrected_v2}"
run_dir="${SMALLCNN_RUN_DIR:-results/architecture_smallcnn_corrected_v2}"
cifar10_pgd_lr="${CIFAR10_PGD_LR:-0.01}"
svhn_pgd_lr="${SVHN_PGD_LR:-0.01}"
svhn_clean_lr="${SVHN_CLEAN_LR:-0.01}"
reuse_dir="${SMALLCNN_REUSE_DIR:-checkpoints/smallcnn_flat_corrected}"
clean_checkpoint_dir="checkpoints/smallcnn_flat"

case "$stage" in
    train|evaluate|report|all) ;;
    *)
        printf 'Usage: bash scripts/run_smallcnn_architecture.sh [train|evaluate|report|all]\n' >&2
        exit 2
        ;;
esac

run_command() {
    printf '%q ' "$@"
    printf '\n'
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        return
    fi
    "$@"
}

if [[ "$stage" == train || "$stage" == all ]]; then
    run_command mkdir -p "$checkpoint_dir"
    for seed in 0 1 2 3 4; do
        for dataset in cifar10 svhn; do
            for method in clean pgd; do
                lr=0.1
                if [[ "$dataset" == svhn && "$method" == clean ]]; then
                    lr="$svhn_clean_lr"
                fi
                if [[ "$method" == pgd ]]; then
                    if [[ "$dataset" == cifar10 ]]; then
                        lr="$cifar10_pgd_lr"
                    else
                        lr="$svhn_pgd_lr"
                    fi
                fi
                checkpoint="$checkpoint_dir/${dataset}_smallcnn_flat_${method}_seed${seed}.pt"
                reuse_checkpoint="$reuse_dir/${dataset}_smallcnn_flat_${method}_seed${seed}.pt"
                if [[ ! -f "$reuse_checkpoint" && "$method" == clean ]]; then
                    reuse_checkpoint="$clean_checkpoint_dir/${dataset}_smallcnn_flat_clean_seed${seed}.pt"
                fi
                run_command "$python_bin" -u -m portfolio.train \
                    --arch smallcnn_flat --dataset "$dataset" --method "$method" \
                    --seed "$seed" --epochs 20 --batch-size 128 --workers 2 \
                    --lr "$lr" --attack-steps 10 \
                    --epsilon 0.031372549 --step-size 0.007843137 \
                    --device "$device" --resume --reuse-from "$reuse_checkpoint" --output "$checkpoint"
                run_command "$python_bin" -m portfolio.check_training --checkpoint "$checkpoint"
            done
        done
    done
fi

if [[ "$stage" == evaluate || "$stage" == all ]]; then
    run_command "$python_bin" -u -m portfolio.architecture --run-dir "$run_dir" evaluate \
        --checkpoints "$checkpoint_dir" --device "$device" \
        --datasets cifar10 svhn --methods clean pgd --seeds 0 1 2 3 4 \
        --batch-size 64 --workers 2 --calibration-batches 4
fi

if [[ "$stage" == report || "$stage" == all ]]; then
    run_command "$python_bin" -m portfolio.architecture --run-dir "$run_dir" report
fi
