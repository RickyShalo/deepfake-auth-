"""Fit the official XGBoost wheel in its own process to isolate native OpenMP runtimes."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'.runtime/development'
sys.path.insert(0,str(CACHE/'packages'))
from xgboost import XGBClassifier

stem=sys.argv[1]
with (ROOT/'results/development/inventory.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['role'] in ('train','comparison','calibration')]
x=np.load(CACHE/(stem+'.npy'),mmap_mode='r')
valid=np.isfinite(x[:,0])
train=np.array([r['role']=='train' for r in rows])
y=np.array([int(r['label']) for r in rows])
model=XGBClassifier(n_estimators=160,max_depth=5,learning_rate=.08,subsample=.9,
                    colsample_bytree=.8,tree_method='hist',n_jobs=4,random_state=314159)
model.fit(x[valid&train],y[valid&train])
path=CACHE/'heads'/(stem+'-xgboost')
model.save_model(path.with_suffix('.json'))
np.save(path.with_suffix('.reference.npy'),model.predict(x[valid&~train],output_margin=True))
