#!/bin/sh
# From the repository root, after the inventory and box cache are complete.
set -eu
py=.venv/bin/python
cache=.runtime/development
for view in whole pad tight; do
  for alias in clip dino baseline community sdxl; do
    case "$alias/$view" in clip/tight|dino/tight) continue;; esac
    "$py" -u research/development/features.py "$alias" "$view" >> "$cache/$alias-$view.log" 2>&1
  done
done
