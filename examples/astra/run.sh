#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
python="${PYTHON:-.venv/bin/python}"
if [ ! -x "$python" ]; then python=python3; fi
task=linked-mazes
previous=
worker_flag=
# Forward benchmark arguments verbatim, keeping the worker-only flag local.
for arg in "$@"; do
    shift
    case "$arg" in
        --direct-tilt) worker_flag=" --direct-tilt"; continue ;;
        --task=*) task=${arg#--task=} ;;
        *) if [ "$previous" = --task ]; then task=$arg; fi ;;
    esac
    previous=$arg
    set -- "$@" "$arg"
done
if [ "$task" = blind-keys ]; then
    name=GPT-6.3-Astra-Blind-Keys
else
    name=GPT-6.3-Astra-RGB
    set -- --rgb "$@"
fi
if [ -n "$worker_flag" ]; then
    if [ "$task" != marble-maze ]; then
        echo "--direct-tilt requires --task marble-maze" >&2
        exit 2
    fi
    name=GPT-6.3-Astra-Direct-Tilt
fi
exec "$python" -m reasoning_bench run --split smoke --timeout 190 --name "$name" \
    --policy "exec:\"$python\" -u examples/astra/worker.py$worker_flag" "$@"
