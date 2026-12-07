#!/bin/sh
# Run after all heads finish so timing does not overlap with training.
set -eu
export PYTORCH_ENABLE_MPS_FALLBACK=1
for device in mps cpu; do
    for alias in clip dino baseline community sdxl; do
        .venv/bin/python -u research/development/latency.py "$alias" --device "$device"
    done
done
