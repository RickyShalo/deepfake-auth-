"""Bounded per-observation score and reliability. No gallery update or training at test time."""
import numpy as np
import torch
from torch import nn

SEEDS=(17,41,83)
MODES=("loop","learned_set","recurrent")
# Fixed units avoid measuring any test-set moments.
CENTER=[.15,.15,.20,.45,0,.5,.5,.15,.8,7,50,13,0,.4,.32,.5,.1]
SCALE=[.18,.18,.18,.2,1,.32,.6,.1,.15,3,25,9,1,.4,.5,.4,.1]


class Reader(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.register_buffer("center",torch.tensor(CENTER))
        self.register_buffer("scale",torch.tensor(SCALE))
        self.gate=nn.Sequential(nn.Linear(12,8),nn.Tanh(),nn.Linear(8,1))
        self.project=nn.Linear(4,1)
        with torch.no_grad():
            self.project.weight.copy_(torch.tensor([[1.,.25,0.,0.]]))
            self.project.bias.zero_()
        if mode=="recurrent":
            self.gru=nn.GRU(12,8,batch_first=True)
            self.recency=nn.Linear(8,1)
        self.offset=nn.Parameter(torch.tensor(-.7))

    def forward(self,x,uniform=False,details=False):
        valid=x[...,4]>0
        inp=((x-self.center)/self.scale).clamp(-4.,4.)*valid.unsqueeze(-1)
        meta=inp[...,5:]
        if self.mode!="loop":
            meta=torch.cat((meta[...,:7],torch.zeros_like(meta[...,7:])),dim=-1)
        if self.mode=="recurrent":
            state,_=self.gru(meta)
            weight=self.recency(state).squeeze(-1)
        else:
            weight=self.gate(meta).squeeze(-1)
        if uniform:
            weight=torch.zeros_like(weight)
        att=torch.softmax(weight.masked_fill(~valid,-100.),dim=-1)*valid
        values=self.project(inp[...,:4]).squeeze(-1)
        evidence=(att*values).sum(-1)+self.offset
        return (evidence,att,values) if details else evidence


def fit(x,y,mode,seed,epochs,device="cpu",weights=None):
    torch.manual_seed(seed)
    net=Reader(mode).to(device)
    seq=torch.as_tensor(x,dtype=torch.float32,device=device)
    target=torch.as_tensor(y,dtype=torch.float32,device=device)
    support=seq[...,4].sum(-1)>0
    w=support.float()
    if weights is not None:
        w=w*torch.as_tensor(weights,dtype=torch.float32,device=device)
    w=.5*w*(target/(w*target).sum()+(1-target)/(w*(1-target)).sum())
    optimizer=torch.optim.AdamW(net.parameters(),lr=.025,weight_decay=.03)
    curve=[]
    for i in range(epochs):
        optimizer.zero_grad()
        pred=net(seq)
        loss=(w*nn.functional.binary_cross_entropy_with_logits(pred,target,reduction="none")).sum()
        loss.backward()
        optimizer.step()
        if i in (0,9,24,49,99,epochs-1):
            curve.append(round(loss.item(),6))
    return net.cpu().eval(),curve


@torch.no_grad()
def predict(nets,x,uniform=False):
    inputs=torch.from_numpy(np.ascontiguousarray(x,dtype="f"))
    values=np.stack([net(inputs,uniform).numpy() for net in nets])
    values[:,~x[...,4].any(-1)]=np.nan
    return values
