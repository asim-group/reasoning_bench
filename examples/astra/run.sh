#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
python="${PYTHON:-.venv/bin/python}"
if [ ! -x "$python" ]; then python=python3; fi
task=linked-mazes
previous=
worker_flag=
balance_mode=RGB-Needle
# Forward benchmark arguments verbatim, keeping the worker-only flag local.
for arg in "$@"; do
    shift
    case "$arg" in
        --direct-tilt) worker_flag=" --direct-tilt"; continue ;;
        --camera-only) balance_mode=RGB ;;
        --task=*) task=${arg#--task=} ;;
        *) if [ "$previous" = --task ]; then task=$arg; fi ;;
    esac
    previous=$arg
    set -- "$@" "$arg"
done
name=GPT-6.3-Astra-RGB
if [ "$task" = four-marbles ]; then
    name=GPT-6.3-Astra-Four-Marbles-Direct-Tilt
elif [ "$task" = marble-maze ] && [ "$balance_mode" = RGB ]; then
    worker_flag=" --direct-tilt"
    name=GPT-6.3-Astra-Visual-Direct-Tilt
elif [ -n "$worker_flag" ]; then
    if [ "$task" != marble-maze ]; then
        echo "--direct-tilt requires --task marble-maze or --task four-marbles" >&2
        exit 2
    fi
    name=GPT-6.3-Astra-Direct-Tilt
elif [ "$task" = balance ]; then
    name=GPT-6.3-Astra-Balance-$balance_mode
fi
exec "$python" -m reasoning_bench run --split smoke --timeout 190 --name "$name" \
    --policy "exec:\"$python\" -u examples/astra/worker.py$worker_flag" --rgb "$@"
