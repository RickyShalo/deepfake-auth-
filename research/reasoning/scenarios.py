"""Ten labeled engineering cases. Scalar values are fabricated, with no participant data."""
from .evidence import Attempt, Contract, Reading

TITLES = [
    "Qualifying observations", "Low detail under poor light", "Wrong identity",
    "Authentic recording", "Synthetic-screen rejection", "Movement behind a window",
    "Partial occlusion", "Contradictory measurements", "Technical failure", "Repeated evidence",
]
DESCRIPTIONS = [
    "An enrolled participant is stipulated in this control. The default checks receive two qualifying observations.",
    "The face detail needed for the response identity measurement is unavailable. Lighting alone supplies no identity label.",
    "A qualifying image depicts another person. Its measured identity score falls below the fixed threshold.",
    "The fixture author knows the recording is genuine. The observer sees a matching face with no measured response to this prompt.",
    "An image scores above the deployed forensic threshold. Identity verification stops before a match is measured.",
    "A measured face turns in the requested direction through a reflective window. This study contract also asks whether the head moved in the world.",
    "A local feature is temporarily hidden. A later observed feature reappears while the optional appearance record remains separate.",
    "Two received eye-line measurements disagree on the same response frame. Both possibilities would imply a different response magnitude.",
    "The response detector is unavailable. A missing model output supplies no evidence of synthesis.",
    "The same readings are delivered repeatedly. The attempt stores their common origin once.",
]


def fixture(number):
    if not 1<=number<=len(TITLES):
        raise ValueError("unknown fixture")
    tag=f"fixture-{number}"
    contract=Contract(tag,"challenge","image-a","image-b","right",require_physical=number==6,start_time=0.,response_time=3.,
                      opportunity="inspect independent platform" if number==6 else None)
    r=[]
    def add(kind,slot,value,at,state="observed",note="",sources=None):
        if sources is None:
            sources={"start":("image-a",),"response":("image-b",),"context":(f"receipt/{tag}",)}[slot]
        r.append(Reading(tag,kind,slot,sources,at,state,value,note))
    add("binding","context",1,0,note="Fabricated upstream receipt for the issued prompt")
    add("screen","start",7. if number==5 else -2.,1)
    if number!=5:
        add("identity","start",.41 if number==3 else .82,1)
        add("roll","start",0.,1)
    if number not in (3,5):
        add("screen","response",None if number==9 else -1.5,3,
            "missing" if number==9 else "observed","Model unavailable" if number==9 else "")
        if number!=9:
            add("identity","response",None if number==2 else .78,3,
                "unreliable" if number==2 else "observed","Insufficient visible detail" if number==2 else "")
        add("roll","response",-1 if number==4 else 15.,3)
    if number==6:
        add("region","response",.94,3,note="A matching patch can occur in a recording")
        add("camera_roll","scene",10.,3,"predicted","No verified scene measurement",("image-a","image-b"))
        add("stationary","scene",None,3,"missing","No independently fixed reference",(f"reference/{tag}",))
    if number==7:
        add("visibility","start",0.,1,note="Externally labeled hidden region in control")
        add("region","start",None,1,"missing","Hidden region")
        add("visibility","response",1.,3,note="Region observed again")
        add("region","response",.8,3)
    if number==8:
        add("roll","response",-3.,3,note="Second report on the same support disagrees")
    if number==10:
        r=r*100
    return contract,sorted(r,key=lambda row:row.at)


def scenario(number):
    contract,rows=fixture(number)
    trial=Attempt(contract)
    for row in rows:
        trial.add(row)
    result=trial.inspect(3,permit_read=True)
    return trial,result
