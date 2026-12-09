#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -x ../.venv/bin/python ]]; then
    python_bin=../.venv/bin/python
fi

mkdir -p checkpoints results
pending=""
trap 'if [[ -n "$pending" ]]; then rm -f -- "$pending"; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for seed in 0 1 2 3 4; do
    for dataset in cifar10 svhn; do
        for method in clean pgd; do
            run="${dataset}_resnet18_${method}_seed${seed}"
            checkpoint="checkpoints/${run}.pt"
            result="results/${run}.csv"

            # CIFAR-10 seed 0 was evaluated before seed numbers entered filenames.
            if [[ "$dataset" == cifar10 && "$seed" == 0 ]]; then
                if [[ "$method" == clean && -s results/clean_resnet18_equal_compute.csv ]]; then
                    result=results/clean_resnet18_equal_compute.csv
                elif [[ "$method" == pgd && -s results/adv_resnet18_equal_compute.csv ]]; then
                    result=results/adv_resnet18_equal_compute.csv
                fi
            fi

            if [[ -s "$result" ]]; then
                printf 'Skipping %s (results already saved)\n' "$run"
                continue
            fi

            if [[ ! -s "$checkpoint" ]]; then
                printf 'Training %s\n' "$run"
                pending="$(mktemp "${checkpoint}.partial.XXXXXX")"
                "$python_bin" -u -m portfolio.train \
                    --dataset "$dataset" --arch resnet18 --method "$method" \
                    --epochs 20 --seed "$seed" --attack-steps 10 \
                    --epsilon 0.031372549 --step-size 0.007843137 --output "$pending"
                mv -- "$pending" "$checkpoint"
                pending=""
            fi

            printf 'Evaluating %s\n' "$run"
            pending="$(mktemp "${result}.partial.XXXXXX")"
            "$python_bin" -u -m portfolio.evaluate_attacks \
                --checkpoint "$checkpoint" --steps 20 --seed "$seed" \
                --epsilon 0.031372549 --step-size 0.007843137 --output "$pending"
            mv -- "$pending" "$result"
            pending=""
            printf 'Saved %s\n' "$result"
        done
    done
done
