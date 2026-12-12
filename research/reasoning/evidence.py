"""A bounded, offline evidence record for the frozen default Community/roll configuration."""
from dataclasses import dataclass, field
from math import isfinite
from typing import Literal
import json
from pathlib import Path

# Isolated, frozen default contract. Importing the live verifier would initialize
# a biometric station and load weights just to compare three scalars.
ROOT = Path(__file__).resolve().parents[2]
THRESHOLD = json.loads((ROOT/"results/development/locked.json").read_text())["config"]["calibration"]["threshold_01"]
MATCH_THRESHOLD = .60


def tilt_matches(start,end,direction):
    return abs(start)<=10 and (end-start)*(-1 if direction=="left" else 1)>=12

State = Literal["observed", "predicted", "missing", "unreliable", "contradictory",
                "not_evaluated", "not_applicable"]
STATES = set(State.__args__)
UNITS = dict(identity="cosine", screen="Community raw logit", roll="degrees",
             binding="valid=1, invalid=0", region="ZNCC", camera_roll="degrees",
             stationary="externally verified=1", in_plane="rig geometry verified=1",
             yaw_future="inter-eye distances", yaw="inter-eye distances",
             yaw_radius="inter-eye distances", visibility="visible=1")
FRAME_KINDS = {"identity","screen","roll","region","yaw","visibility"}


@dataclass(frozen=True)
class Reading:
    attempt: str
    kind: str
    slot: str
    sources: tuple[str, ...]   # Primitive captures or receipts; derived readings carry their full support.
    at: float                 # Time when the measurement/forecast was available in the attempt clock.
    state: State
    value: float | None = None
    note: str = ""

    def __post_init__(self):
        if self.kind not in UNITS or self.state not in STATES:
            raise ValueError("unknown measurement or evidence state")
        if not self.sources or any(not isinstance(s,str) or not s for s in self.sources):
            raise ValueError("evidence requires named source support")
        object.__setattr__(self,"sources",tuple(sorted(set(self.sources))))
        if not isfinite(self.at):
            raise ValueError("unavailable time coordinate")
        if self.value is None:
            if self.state in ("observed","predicted"):
                raise ValueError("a measured or predicted quantity needs a value")
        elif not isfinite(self.value) or self.state not in ("observed","predicted","unreliable"):
            raise ValueError("nonfinite or unexpected value")
        elif self.kind in ("binding","stationary","in_plane","visibility") and self.value not in (0,1):
            raise ValueError("invalid Boolean measurement")
        elif self.kind in ("identity","region") and abs(self.value)>1.000001:
            raise ValueError("invalid normalized similarity")
        elif self.kind=="yaw_radius" and self.value<0:
            raise ValueError("negative uncertainty radius")


@dataclass(frozen=True)
class Contract:
    attempt: str
    route: str
    start: str
    response: str | None = None
    direction: str | None = None
    issued: float = 0.
    require_physical: bool = False   # Separate, explicitly requested research question.

    start_time: float | None = None
    response_time: float | None = None
    opportunity: str | None = None

    def __post_init__(self):
        for t in (self.start_time,self.response_time):
            if t is not None and not isfinite(t):
                raise ValueError("invalid capture time")
        if self.live and ((self.start_time is not None and self.start_time>self.issued) or
                          (self.response_time is not None and self.response_time<self.issued)):
            raise ValueError("captures are on the wrong side of challenge issuance")
        if self.opportunity not in (None,"inspect independent platform","read retained measurement"):
            raise ValueError("unknown bounded read opportunity")
        if self.route not in ("photo","challenge") or not self.attempt or not self.start or not isfinite(self.issued):
            raise ValueError("invalid attempt contract")
        if self.live:
            if self.start==self.response:
                raise ValueError("a live prompt needs distinct capture identities")
            if not self.response or self.direction not in ("left","right"):
                raise ValueError("live measurement needs two designated frames and one direction")
        elif self.response is not None or self.direction is not None or self.require_physical:
            raise ValueError("unexpected challenge fields on a photo contract")

    @property
    def live(self):
        return self.route=="challenge"


def support_groups(readings):
    """Connected components of known overlap. Disjoint IDs do not prove independence."""
    groups=[]
    for row in readings:
        support=set(row.sources)
        intersect=[group for group in groups if group & support]
        for group in intersect:
            support |= group
            groups.remove(group)
        groups.append(support)
    return sorted([sorted(group) for group in groups])


def sample(rows,kind,slot):
    selected=[r for r in rows if (r.kind,r.slot)==(kind,slot)]
    values={r.value for r in selected if r.state=="observed"}
    states={r.state for r in selected}
    if len(values)>1 or "contradictory" in states:
        return "contradictory",None
    if "unreliable" in states:
        return "unreliable",None
    if values:
        return "observed",values.pop()
    for state in ("missing","predicted","not_evaluated","not_applicable"):
        if state in states:
            return state,None
    return "not_evaluated",None


def physical_explanations(rows,start,end):
    """In-plane model with explicit stationarity and scoped measurements; never a fraud score."""
    all_causes=["head movement","camera movement","background movement","multiple sources",
                "no appreciable movement","measurement or projection error"]
    station=sample(rows,"stationary","scene")
    cam=sample(rows,"camera_roll","scene")
    if start is None or end is None:
        return "insufficient",all_causes
    scope=sample(rows,"in_plane","scene")
    if station!=("observed",1.) or scope!=("observed",1.) or cam[0]!="observed":
        return "insufficient",all_causes
    # Camera roll is signed in camera/world coordinates; image roll = head - camera.
    head=end-start+cam[1]
    h,c=abs(head)>=12,abs(cam[1])>=12
    label=("multiple sources" if h and c else "head movement" if h else
           "camera movement" if c else "no large measured rotation")
    return "model_conditional",[label,"measurement error"]


def forecast_interpretation(rows,now):
    """A single issued 80-ms diagnostic interval; unrelated prefixes cannot be joined."""
    by_kind={k:{(r.sources,r.at,r.value) for r in rows if r.kind==k and
                r.slot=="prediction" and r.state=="predicted"} for k in ("yaw_future","yaw_radius")}
    if any(len(v)!=1 for v in by_kind.values()):
        return "unavailable"
    center,radius=[next(iter(v)) for v in by_kind.values()]
    if center[:2]!=radius[:2]:
        return "unmatched history"
    if now>center[1]+.08:
        return "historical forecast (target time passed)"
    if center[2]-radius[2]>0:
        return "predicted positive nose offset"
    if center[2]+radius[2]<0:
        return "predicted negative nose offset"
    return "uncertain future side"


@dataclass
class Attempt:
    contract: Contract
    readings: list[Reading] = field(default_factory=list, init=False)
    requested: bool = field(default=False,init=False)
    last_clock: float | None = field(default=None,init=False)
    final_failure: str | None = field(default=None,init=False)
    consumed: bool = field(default=False,init=False)
    overflow: bool = field(default=False,init=False)
    _failures: set[str] = field(default_factory=set,init=False)

    def add(self,r,*,now=None):
        c=self.contract
        if self.consumed:
            raise ValueError("the bound transaction has finished")
        arrival = r.at if now is None else now
        if not isfinite(arrival) or r.at>arrival or (self.last_clock is not None and arrival<self.last_clock):
            raise ValueError("evidence must be available by ingestion, in clock order")
        if r.attempt!=c.attempt:
            raise ValueError("evidence belongs to another attempt")
        if r.kind in FRAME_KINDS:
            expected={"start":c.start,"response":c.response}.get(r.slot)
            if not expected or r.sources!=(expected,):
                raise ValueError("measurement does not belong to the designated capture")
        elif r.kind=="binding":
            if not c.live or r.slot!="context" or r.sources!=(f"receipt/{c.attempt}",):
                raise ValueError("invalid upstream receipt scope")
        elif r.kind=="camera_roll":
            if not c.live or r.slot!="scene" or not {c.start,c.response}.issubset(r.sources):
                raise ValueError("scene motion needs the two designated frames")
        elif r.kind in ("stationary","in_plane"):
            if r.slot!="scene" or r.sources!=(f"reference/{c.attempt}",):
                raise ValueError("geometry needs external reference information")
        if c.live and (r.slot in ("response","context") and r.at<c.issued):
            raise ValueError("reading predates challenge issue")
        if r.kind=="camera_roll" and r.at<c.issued:
            raise ValueError("scene measurement predates challenge")
        for src,captured in ((c.start,c.start_time),(c.response,c.response_time)):
            if src in r.sources and captured is not None and r.at<captured:
                raise ValueError("derived reading predates its source capture")
        if r.kind=="camera_roll" and r.state=="observed" and (c.start_time is None or c.response_time is None):
            raise ValueError("measured scene roll requires timed source captures")
        self.last_clock=arrival
        # Re-delivery of the same primitive/equivalent value supplies no additional vote.
        if any((r.kind,r.slot,r.sources,r.state,r.value)==(v.kind,v.slot,v.sources,v.state,v.value)
               for v in self.readings):
            return
        if len(self.readings)>=64:
            self.overflow=True
            return
        self.readings.append(r)

    def inspect(self,now,*,permit_read=False):
        c=self.contract
        if not isfinite(now) or self.last_clock is not None and now<self.last_clock:
            raise ValueError("attempt clock must advance monotonically")
        self.last_clock=now
        rows=[r for r in self.readings if r.at<=now]
        gates={}
        reasons={}
        def gate(key,kind,slot,test):
            state,val=sample(rows,kind,slot)
            # An observed disqualifying result on a required primitive is decisive.
            # A favorable second value cannot erase the first. Conflict remains in the trace.
            hard_fail=any(r.state=="observed" and not test(r.value) for r in rows
                          if (r.kind,r.slot)==(kind,slot))
            gates[key]="fail" if hard_fail else ("pass" if state=="observed" else ("missing" if state=="not_applicable" else state))
            reasons[key]=state
            return val

        if c.live:
            gate("binding","binding","context",lambda v:v==1)
            if self.consumed:
                gates["binding"]="fail"
                reasons["binding"]="already consumed"
            elif now>c.issued+45:
                gates["binding"]="fail"
                reasons["binding"]="expired"
            elif gates["binding"]=="pass" and (c.response_time is None or c.start_time is None):
                gates["binding"]="missing"
                reasons["binding"]="capture times unavailable"
            elif now<c.issued:
                gates["binding"]="not_evaluated"
                reasons["binding"]="not_issued"
        else:
            gates["binding"]="not_applicable"
        for slot in (("start","response") if c.live else ("start",)):
            gate("screen/"+slot,"screen",slot,lambda v:v<THRESHOLD)
            gate("identity/"+slot,"identity",slot,lambda v:v>=MATCH_THRESHOLD)
        start_state,a=sample(rows,"roll","start")
        end_state,b=sample(rows,"roll","response")
        if c.live:
            if a is not None and b is not None:
                gates["image response"]="pass" if tilt_matches(a,b,c.direction) else "fail"
            else:
                state=next(s for s in (start_state,end_state) if s!="observed")
                gates["image response"]="missing" if state=="not_applicable" else state
                if state=="contradictory":
                    values=[[r.value for r in rows if (r.kind,r.slot,r.state)==("roll",slot,"observed")]
                            for slot in ("start","response")]
                    if all(values) and not any(tilt_matches(x,y,c.direction) for x in values[0] for y in values[1]):
                        gates["image response"]="fail"
        else:
            gates["image response"]="not_applicable"
        physical,causes=physical_explanations(rows,a,b) if c.live else ("not_applicable",[])
        if c.require_physical:
            # This contract asks about correctly directed physical head motion.
            if physical=="model_conditional":
                cam=sample(rows,"camera_roll","scene")[1]
                signed=(b-a+cam)*(-1 if c.direction=="left" else 1)
                gates["physical response"]="pass" if signed>=12 else "fail"
            else:
                gates["physical response"]="missing"

        self._failures.update(k for k,v in gates.items() if v=="fail")
        failed=sorted(self._failures)
        unresolved=[k for k,v in gates.items() if v not in ("pass","fail","not_applicable")]
        if failed:
            self.final_failure=self.final_failure or failed[0]
            decision,reason="reject",self.final_failure
        elif self.overflow:
            decision,reason="insufficient","evidence capacity reached"
        elif unresolved:
            decision,reason="insufficient",unresolved[0]
            # One advisory re-read of a bound measurement. Binding cannot be recreated.
            useful=(c.opportunity=="read retained measurement" or
                    c.opportunity=="inspect independent platform" and "physical response" in unresolved)
            if permit_read and useful and not self.requested and gates["binding"] in ("pass","not_applicable"):
                decision="request"
                self.requested=True
        else:
            decision,reason="accept","all required checks passed"

        return dict(forecast=forecast_interpretation(rows,now),decision=decision, access=decision=="accept",reason=reason,gates=gates,
                    gate_inputs=reasons,failed=failed,unresolved=unresolved,
                    motion_interpretation=physical,possible_motion_causes=causes,
                    region_explanations=(["surface feature","illumination or reflection","occlusion","registration error"]
                                         if any(r.kind=="region" for r in rows) else []),
                    support_groups=support_groups([r for r in rows if r.state=="observed"]),
                    declared_lineage=support_groups(rows),readings_retained=len(rows),
                    observations_available=sum(r.state=="observed" for r in rows),
                    shared_factors={"enrollment template and frozen identity model":
                        sorted({r.slot for r in rows if r.kind=="identity"}),
                        "same frozen screen":sorted({r.slot for r in rows if r.kind=="screen"})},
                    surround_motion="not separately measured",
                    next_action=(c.opportunity if decision=="request" else None),
                    remaining_reads=int(not self.requested))

    def finish(self,now):
        """Simulate completion once; the real server remains the authority on nonce state."""
        result=self.inspect(now)
        if self.contract.live:
            self.consumed=True
        return result
