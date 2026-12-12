"""Invented observations for inspecting a changing interpretation. No camera."""
from pathlib import Path
import sys
import numpy as np
import torch

from .model import replay, DIM


def fabricated(kind):
    ref = np.zeros((3,DIM),"f")
    ref[:,0] = 1.
    ref[:,128:-9:1024] = 1.
    ref[:,-9:] = [.95,0.,.22,.4,.2,.96,9.,45.,16.]
    tiles = np.zeros((3,12,128),"f")
    tiles[...,0] = 1
    sequence = []
    for i in range(12):
        x = ref[0].copy()
        local = tiles[0].copy()
        if 5<=i<8 or i>=8 and kind=="absent":
            sequence.append(None)
            continue
        x[-7] = .22+.015*i
        if i>=8:
            x[-7] += .24
            if kind=="change":
                x[:128] *= -1
            if kind=="orthogonal":
                x[:128] = 0
                x[1] = 1
                local = np.roll(local,1,axis=-1)
                x[128:-9] = np.roll(x[128:-9],1)
        sequence.append((x,local))
    return ref,tiles,[lambda row=row:row for row in sequence]


if __name__=="__main__":
    torch.set_num_threads(1)
    print("Invented observations. Compare one earlier claim. Neither origin nor prompt measured.")
    for name in ("same","change","orthogonal","absent"):
        print(name, "· slot   predicted x  observed x  retention  score  current match   earlier match")
        for row in replay(Path(".runtime/phase7_time"),*fabricated(name)):
            def show(value):
                return "—" if value is None else f"{value:.3f}"
            values = [row[k][0] if row[k] else None for k in ("expected","observed")]
            if "--step" in sys.argv:
                input(f"Expected x {show(values[0])}. Enter to reveal.")
            print(row["slot"],*(show(v) for v in (*values,row["retain"],row["score"])),row["current"],row["earlier"])
