"""Within-attempt matching. The only inputs are independently observed rows."""
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.phase6.loop import gallery, pair_features
from research.phase6.learn import CENTER, SCALE, Reader, SEEDS
from research.phase6.observe import unit, DIM


def motion_fit(groups):
    """Two scalar ridge regressions fitted on adjacent natural triples."""
    xx = np.zeros(2)
    xy = np.zeros(2)
    for group in groups:
        p = group["x"]
        for j, sl in enumerate((slice(0, 128), slice(-7, -5))):
            rows = p[..., sl].reshape(-1, group["period"], p[..., sl].shape[-1])
            u, v = np.diff(rows, axis=1)[:, :-1], np.diff(rows, axis=1)[:, 1:]
            good = np.isfinite(u + v).all(-1)
            xx[j] += (u[good] ** 2).sum()
            xy[j] += (u[good] * v[good]).sum()
    return xy / (xx + .001)


class Forecast:
    """Short forecast. Hold last measured evidence across gaps, suppress velocity."""
    def __init__(self, coef):
        self.coef = coef
        self.last = self.previous = None
        self.gap = 0

    def predict(self, boundary=False):
        if boundary:
            self.previous = self.last = None
            self.gap = 0
        if self.last is None:
            return None
        z, xy, local = self.last
        if self.previous is None or self.gap:
            return z, xy, local
        a, b = self.coef
        old, pos, _ = self.previous
        return unit(z + a*(z-old)), xy + b*(xy-pos), local

    def update(self, pred, row, local):
        event = np.zeros(16, dtype="f")
        if not np.isfinite(row).all():
            self.gap += 1
            return event
        z, xy = row[:128], row[-7:-5]
        if pred is not None:
            a, b, c = pred
            event[:12] = 1 - (local*c).sum(-1)
            event[12:] = (1., 1.-z@a, min(3., np.linalg.norm(xy-b)/max(.03, row[-5])),
                          min(4, self.gap))
        self.previous = self.last if not self.gap else None
        self.last = z, xy, local
        self.gap = 0
        return event


def trace(callbacks, coef, period, log):
    """Append the prediction to a private trace before invoking each reader."""
    from hashlib import sha256
    state = Forecast(coef)
    rows, detail, signals = [], [], []
    seen = set()
    for t, read in enumerate(callbacks):
        pred = state.predict(t % period == 0)
        log.append(dict(slot=t, expected=pred[1].tolist() if pred else None))
        item = read()
        status = "missing"
        if item is not None:
            row, local = item
            if row.shape != (DIM,) or local.shape != (12, 128):
                raise ValueError("invalid measurement")
            if np.isfinite(row).all():
                key = sha256(row.tobytes()+local.tobytes()).digest()
                status = "duplicate" if key in seen else "ok"
                seen.add(key)
        if status != "ok":
            row = np.full(DIM, np.nan, dtype="f")
            local = np.zeros((12,128), dtype="f")
        local = unit(np.nan_to_num(local))
        event = state.update(pred, row, local)
        log[-1].update(status=status, observed=row[-7:-5].tolist() if status == "ok" else None,
                       discrepancy=float(event[13]) if event[12] else None)
        signals.append(event)
        rows.append(row)
        detail.append(local)
    return np.stack(rows), np.stack(detail), np.stack(signals)


def features(ref, extra, traced, period):
    """17 Phase 6 quantities, 12 region matches, 12 innovations and four track cues."""
    rows, local, event = traced
    g = gallery(ref)
    opened = pair_features(g, rows, mode="open", period=period)
    classic = pair_features(g, rows, mode="loop", period=period)
    regions = unit(np.nan_to_num(extra).sum(1))
    match = np.einsum("grd,trd->gtr", regions, local)
    x = np.concatenate((opened, match, np.broadcast_to(event, (*match.shape[:2],16))), axis=-1)
    x[~g[-1].any(1)] = 0
    classic[~g[-1].any(1)] = 0
    return x.astype("f"), classic


class Observer(nn.Module):
    """Only measured matches enter the score. Changes discount old contributions."""
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.tensor(CENTER[:12]))
        self.register_buffer("scale",torch.tensor(SCALE[:12]))
        self.quality = nn.Linear(7, 1)
        self.boundary = nn.Linear(5, 1)
        self.attend = nn.Parameter(torch.zeros(12))
        self.surprise = nn.Parameter(torch.tensor(-1.))
        self.head = nn.Linear(6, 1)
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor([[1., .25, 0., 0., .01, .01]]))
            self.head.bias.fill_(-.7)
            self.boundary.weight.copy_(torch.tensor([[-3., -.1, 0., -.3, -.3]]))
            self.boundary.bias.fill_(1.)
            self.quality.weight.zero_()
            self.quality.weight[0,4] = .7
            self.quality.bias.zero_()
            # Initialized near the interpretable prior, without collapsing all seeds.
            for parameter in self.parameters():
                parameter.add_(.03*torch.randn_like(parameter))

    def forward(self, x, drop=""):
        present = x[...,4] > 0
        aux = ((x[...,:12] - self.center) / self.scale).clamp(-4,4)
        regional = x[...,17:29].reshape(*x.shape[:2],2,6)
        errors = x[...,29:41].reshape_as(regional)
        known, cosine, motion, gap = x[...,41:].unbind(-1)
        if drop in ("feedback","prediction"):
            errors, known = torch.zeros_like(errors), torch.zeros_like(known)
        mask = torch.tensor([drop not in ("detail","both"),drop not in ("early","both")],
                            device=x.device,dtype=x.dtype)
        errors = errors*mask[:,None]
        a = self.attend.view(2,6)+self.surprise*errors
        focus = torch.softmax(a if drop!="attention" else torch.zeros_like(a), -1)
        evidence = ((regional-.5)*4*focus).sum(-1)*mask
        logit = self.head(torch.cat((aux[...,:4],evidence),-1)).squeeze(-1)
        cues = torch.stack(((cosine-.45)*3,motion,gap/3,*errors.mean(-1).unbind(-1)),-1)
        carry_logit = self.boundary(cues).squeeze(-1)
        carry = F.logsigmoid(carry_logit)*known
        if drop=="reset":
            carry = torch.zeros_like(carry)
        # log survival of each measurement through the subsequent gates.
        running = carry.cumsum(1)
        survival = running[:,-1:]-running
        q = self.quality(aux[...,5:12]).squeeze(-1)
        weights = q + survival
        if drop=="memory":
            weights = torch.arange(weights.shape[1],device=x.device)*100. + torch.zeros_like(weights)
        weights = torch.softmax(weights.masked_fill(~present,-1e6),1)*present
        score = (weights*logit).sum(1)
        return score, carry_logit, weights, focus


def net_for(mode):
    return Reader(mode) if mode in ("loop","learned_set","recurrent") else Observer()


def response(net, mode, x, classic):
    if isinstance(net, Reader):
        return net(classic if mode=="loop" else x[...,:17]), None
    return net(x, mode)[:2]


@torch.no_grad()
def read(models, mode, x, classic):
    values = [response(net,mode,x,classic)[0].cpu().numpy() for net in models]
    s = np.mean(values,axis=0).astype(float)
    s[~x[...,4].any(1).cpu().numpy()] = np.nan
    return s


def load(root):
    models = []
    for seed in SEEDS:
        net = Observer()
        net.load_state_dict(torch.load(Path(root)/f"final-integrated-{seed}.pt", map_location="cpu",weights_only=True))
        models.append(net.eval())
    cfg = json.loads((Path(root)/"config.json").read_text())
    return models, cfg["coefficient"], cfg["threshold"]


@torch.no_grad()
def replay(root, ref, refextra, callbacks, period=26):
    """One claim. Scores use measured prefixes. Historical occurrence is uncalibrated."""
    models, coef, cut = load(root)
    log = []
    traced = trace(callbacks,coef,period,log)
    x, classic = features(ref[None],refextra[None],traced,period)
    x = torch.from_numpy(x)
    earlier = False
    for j, item in enumerate(log):
        records = [net(x[:,:j+1]) for net in models]
        scored = item["status"]=="ok" and x[0,j,4].item()==1
        val = float(torch.stack([r[0] for r in records]).mean()) if scored else None
        carry = np.mean([torch.sigmoid(r[1])[0,j].item() for r in records])
        recent = np.mean([r[2][0,j].item() for r in records])
        matched = val >= cut if scored else None
        item.update(score=val, retain=float(carry) if item["discrepancy"] is not None else None,
                    fresh_weight=float(recent), current=matched, earlier=earlier,
                    origin="unmeasured",prompt="unmeasured")
        earlier = earlier or bool(matched)
    return log
