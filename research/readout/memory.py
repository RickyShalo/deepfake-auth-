"""Separate warm memory measurement. No profiling or tracing in the latency run."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tracemalloc
from zipfile import ZipFile

import numpy as np
import torch
from torch.profiler import profile, ProfilerActivity

from detector_runtime import community_model
from .cost import parameters, screen
from .pixels import LOCAL, OUT, ROOT, load, original_bytes, sources


def tensor_peak(events):
    """Peak live allocation above the resident baseline, per CPU allocator events."""
    records = [e["args"] for e in events if e.get("name") == "[memory]"
               and e["args"]["Device Type"] == 0]
    if not records:
        raise RuntimeError("CPU memory tracing unavailable")
    initial = records[0]["Total Allocated"]-records[0]["Bytes"]
    if sum(row["Bytes"] for row in records) != 0:
        raise RuntimeError("unbalanced temporary tensor allocations")
    return max(row["Total Allocated"] for row in records)-initial


def measure(mode, raw, settings, path):
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as trace:
        screen(mode, raw, settings)
    trace.export_chrome_trace(str(path))
    tensors = tensor_peak(json.loads(path.read_text())["traceEvents"])
    tracemalloc.start()
    try:
        screen(mode, raw, settings)
        python_peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return tensors, python_peak


def main():
    torch.set_num_threads(3)
    groups, _, _, _ = load()
    settings, _ = parameters(*groups[:2])
    samples, inventory = sources()
    if community_model()[2] != "cpu":
        raise ValueError("expected CPU")
    modes = ("shipped", "token", "combined")
    measurements = {k: [] for k in modes}
    with TemporaryDirectory(dir=LOCAL) as folder, ZipFile(ROOT / ".runtime/development/official.zip") as archive:
        for i in (0, 256, 1, 257, 2, 258, 3):
            raw = original_bytes(archive, inventory[samples["assessment"][i]])
            for mode in modes:
                if i == 0:
                    screen(mode, raw, settings)
                    continue
                values = measure(mode, raw, settings, Path(folder) / "trace.json")
                measurements[mode].append(values)
    result = {"pairs": 6, "cpu_threads": 3}
    for mode, observed in measurements.items():
        peak = np.array(observed)
        delta = peak-np.array(measurements["shipped"])
        result[mode] = {name: dict(peak_bytes=int(peak[:, j].max()),
                                   median_paired_delta_bytes=float(np.median(delta[:, j])))
                        for j, name in enumerate(("cpu_tensors", "python_traced"))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "memory.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
