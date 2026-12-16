#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
python="${PYTHON:-.venv/bin/python}"
if [ ! -x "$python" ]; then python=python3; fi
exec "$python" -m reasoning_bench run --task linked-mazes --track discrete \
    --robot wx250s --rgb --split smoke --timeout 190 --name GPT-6.3-Astra-RGB \
    --policy "exec:\"$python\" -u examples/astra/worker.py" "$@"
