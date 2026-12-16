#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
python="${PYTHON:-.venv/bin/python}"
if [ ! -x "$python" ]; then python=python3; fi
task=linked-mazes
previous=
for arg in "$@"; do
    case "$arg" in
        --task=*) task=${arg#--task=} ;;
        *) if [ "$previous" = --task ]; then task=$arg; fi ;;
    esac
    previous=$arg
done
if [ "$task" = blind-keys ]; then
    name=GPT-6.3-Astra-Blind-Keys
else
    name=GPT-6.3-Astra-RGB
    set -- --rgb "$@"
fi
exec "$python" -m reasoning_bench run --split smoke --timeout 190 --name "$name" \
    --policy "exec:\"$python\" -u examples/astra/worker.py" "$@"
