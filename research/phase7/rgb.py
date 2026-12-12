"""Offline, deferred original-RGB evidence only. Nothing is persisted."""
import numpy as np
from research.phase7_time.model import replay
from .sense import Measure, DIM, ROOT


def observe(reference_rgb, callbacks, period, root=ROOT, *, on_measurement=None):
    """Optionally copy each measured row, references first, to an in-memory comparator."""
    if not reference_rgb or not callbacks or period<1:
        raise ValueError("declare enrollment and a nonempty ordered schedule")
    sensor=Measure(root/"models")
    status=[]
    def measure(image):
        if image is None:
            status.append("missing")
            return None
        if image.ndim!=3 or image.shape[-1]!=3 or image.dtype!=np.uint8:
            raise ValueError("RGB uint8 required")
        stage,value=sensor.read_all(image[:,:,::-1].copy())
        status.append(stage)
        return value[:2] if value else None
    def one(image):
        row=measure(image)
        if on_measurement is not None:
            on_measurement(row[0].copy() if row is not None else None)
        return row
    ref=np.full((len(reference_rgb),DIM),np.nan,"f")
    extra=np.full((len(reference_rgb),12,128),np.nan,"f")
    for j,image in enumerate(reference_rgb):
        row=one(image)
        if row is not None:
            ref[j],extra[j]=row
    enrollment=status.copy()
    status.clear()
    calls=[lambda read=read:one(read()) for read in callbacks]
    log=replay(root.parent/"phase7_time",ref,extra,calls,period)
    for event,stage in zip(log,status):
        event["stage"]=stage
        if not np.isfinite(ref[:,0]).any():
            event["current"]=event["score"]=None
            event["stage"]="enrollment"
    return enrollment,log
