"""Identical fit budget for the candidate, phase 6 loop and learned controls."""
from pathlib import Path
import json
import time
import os
import sys

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from .model import net_for, response, motion_fit, SEEDS
from .batch import load, combine, subset

MODES = ("integrated", "loop", "learned_set", "recurrent")
DROPS = ("detail","early","both","attention","reset","memory","feedback","prediction")
REFITS = ("detail","early","both","attention","reset","feedback")


def objective(net, mode, data):
    x, classic, y, same = data
    logits, change = response(net,mode,x,classic)
    ok = x[...,4].any(1)
    losses = bce(logits,y,reduction="none")
    match = .5*sum(losses[ok & (y==k)].mean() for k in (0,1))
    gate = torch.zeros_like(match)
    if change is not None and mode not in ("feedback","prediction","reset","memory"):
        eligible = (same>=0)&(x[...,41]>0)
        if eligible.any():
            gate = bce(change[eligible],same[eligible])
    return match, gate


def fit(data, mode, seed, epochs, valid=None):
    torch.manual_seed(seed)
    network = net_for(mode)
    opt = torch.optim.AdamW(network.parameters(),lr=.025,weight_decay=.03)
    curve = {}
    for j in range(1,epochs+1):
        opt.zero_grad()
        primary,aux = objective(network,mode,data)
        loss = primary+.5*aux
        if not torch.isfinite(loss):
            raise ValueError("nonfinite objective")
        loss.backward()
        opt.step()
        if j in (1,15,epochs):
            with torch.no_grad():
                curve[j] = [float(primary),float(aux)]
                if valid is not None:
                    curve[j].append(float(objective(network,mode,valid)[0]))
    return network.eval(),curve


def partitions(groups,n,draw=0):
    orders = [np.random.default_rng(741+draw*2+i).permutation(9) for i in range(2)]
    return subset(groups,[a[:n//2] for a in orders])


def publish(root, name, data):
    (root/f"{name}.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def experiment(asset,root):
    start = time.perf_counter()
    groups = load(asset)
    val = subset(groups,[slice(9,13)]*2)
    main = subset(groups,[slice(9)]*2)
    coef = motion_fit(main)
    train = combine(main,coef)
    valid = combine(val,coef)
    info = {"coef":coef.tolist(),"stages":{},"learning":{},"params":{}}
    for mode in MODES:
        info["params"][mode] = sum(p.numel() for p in net_for(mode).parameters())
        traces = [fit(train,mode,s,40,valid)[1] for s in SEEDS]
        means = {j:float(np.mean([c[j][2] for c in traces])) for j in (15,40)}
        info["stages"][mode] = dict(train_change_valid=traces,loss=means,steps=min(means,key=means.get))
    publish(root,"progress",info)
    # The validation labels select training duration but do not enter the
    # gradient steps for these development fits.
    for mode in MODES:
        for s in SEEDS:
            net = fit(train,mode,s,info["stages"][mode]["steps"])[0]
            torch.save(net.state_dict(),root/f"validation-{mode}-{s}.pt")
    for n in (4,6,10,14,18):
        scores = {k:[] for k in ("integrated","learned_set")}
        for draw in (0,1):
            small = partitions(groups,n,draw)
            slope = motion_fit(small)
            train = combine(small,slope)
            valid = combine(val,slope)
            for mode in scores:
                scores[mode].append([fit(train,mode,s,info["stages"][mode]["steps"],valid)[1]
                                     [info["stages"][mode]["steps"]] for s in SEEDS])
        info["learning"][n] = scores
        publish(root,"progress",info)
    dev = subset(groups,[slice(13)]*2)
    coef = motion_fit(dev)
    data = combine(dev,coef)
    info["final_coef"] = coef.tolist()
    info["seconds"] = {}
    for mode in (*MODES,*REFITS):
        begin = time.perf_counter()
        for seed in SEEDS:
            net = fit(data,mode,seed,info["stages"].get(mode,info["stages"]["integrated"])["steps"])[0]
            torch.save(net.state_dict(),root/f"final-{mode}-{seed}.pt")
        info["seconds"][mode] = time.perf_counter()-begin
    info["total_seconds"] = time.perf_counter()-start
    publish(root,"training",info)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(2)
    root = Path(sys.argv[2])
    root.mkdir(parents=True,exist_ok=True)
    experiment(Path(sys.argv[1]),root)
