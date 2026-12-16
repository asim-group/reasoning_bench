#!/bin/sh
# Run from a checkout with the benchmark and SmolVLA environments installed.
set -eu
cd "$(dirname "$0")/../.."
worker="${SMOLVLA_PYTHON:-runs/smolvla-env/bin/python}"
weights="${SMOLVLA_ROOT:-runs/smolvla-model}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1

arm=wx250s
track=continuous
label=zero-shot
mode=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --so101) arm=so101 ;;
        --discrete) track=discrete ;;
        --limit-lead) mode=--limit-lead; label=limited-lead ;;
        *) break ;;
    esac
    shift
done
if [ "$track" = discrete ] && [ -n "$mode" ]; then
    echo "Choose --discrete or --limit-lead for continuous control." >&2
    exit 2
fi
if [ ! -x "$worker" ] || [ ! -f "$weights/smolvla_base/model.safetensors" ]; then
    echo "Set up the worker and weights first. See examples/smolvla/README.md." >&2
    exit 2
fi
exec "${REASONING_BENCH:-reasoning-bench}" run --task linked-mazes --robot "$arm" \
    --track "$track" --split smoke --rgb --timeout 180 --name "SmolVLA-$arm-linked-$label" \
    --policy "exec:\"$worker\" -B -u examples/smolvla/worker.py --root \"$weights\" $mode" "$@"
