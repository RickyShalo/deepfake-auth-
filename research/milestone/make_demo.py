"""Build a privacy-safe demo from actual Flask responses using repository controls."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap

from PIL import Image, ImageDraw, ImageFont
import matplotlib

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from functional import Messages

W,H=1280,720
FONT=Path(matplotlib.get_data_path())/"fonts/ttf"


def font(size,bold=False):
    return ImageFont.truetype(str(FONT/("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),size)


def render(title, subtitle, messages, status, caption):
    image=Image.new("RGB",(W,H),"#f2f4f3")
    draw=ImageDraw.Draw(image)
    draw.rectangle((0,0,W,78),fill="#123b36")
    draw.text((53,22),"Deepfake-aware face login",font=font(27,True),fill="white")
    draw.text((935,26),"Experimental prototype",font=font(21),fill="#d2e6de")
    draw.text((52,112),title,font=font(43,True),fill="#16342f")
    draw.text((55,178),subtitle,font=font(24),fill="#435854")
    draw.rounded_rectangle((52,236,1228,536),radius=14,fill="white",outline="#c5d3ce",width=2)
    draw.text((82,254),status,font=font(27,True),fill="#294d56")
    y=310
    for message in messages:
        for line in textwrap.wrap(message,85):
            draw.text((82,y),line,font=font(23),fill="#172c29")
            y+=34
        y+=6
    if y>536:
        raise ValueError(f"Too many message lines: {title}")
    y=577
    for line in textwrap.wrap(caption,91):
        draw.text((55,y),line,font=font(24),fill="#24413c")
        y+=36
    return image


def main():
    os.chdir(ROOT)
    os.environ.update(DFA_DETECTOR="community", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", DFA_TRIAL_STATION="0")
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        os.environ["DFA_ENROLL_DIR"]=str(tmp/"enroll")
        os.environ["DFA_TRIAL_LOG"]=str(tmp/"unused.jsonl")
        import torch
        torch.set_num_threads(4)
        from app import app
        c=app.test_client()
        def upload(p):
            return io.BytesIO(Path(p).read_bytes()),"frame.png"
        def output(reply):
            parser=Messages()
            parser.feed(reply.get_data(as_text=True))
            assert reply.status_code==200 and parser.messages
            return parser.messages
        name="demo"
        sources=["samples/enroll.png","samples/enroll2.png","samples/enroll3.png"]
        enroll=output(c.post("/enroll",data=dict(name=name,photos=[upload(f) for f in sources])))
        def login(p):
            return output(c.post("/verify",data=dict(name=name,photo=upload(p))))
        probe=login("samples/probe.png")
        synthetic=login(".runtime/milestone/demo/stylegan-1.jpg")
        missed=login("demo/rejected_fake.png")
        assert enroll[-1].startswith("Enrolled") and probe[0].startswith("Accepted")
        assert "deepfake" in synthetic[0] and "does not match" in missed[0]
        prompt=c.post("/liveness/start",data=dict(name=name,neutral=upload(sources[0])))
        assert prompt.status_code==200
        motion=output(c.post("/liveness/verify",data=dict(neutral=upload(sources[0]),response=upload(sources[0]))))
        assert motion[0].startswith("Challenge failed") and not (tmp/"unused.jsonl").exists()
        ext=json.loads((ROOT/"results/development/external-metrics.json").read_text())["community-whole-pretrained"]
        by_source=ext["by_source"]
        real,adm,sd=(by_source[key] for key in ("real","adm","sd21"))
        stress=json.loads((ROOT/"results/development/processing-stress.json").read_text())["jpeg80"]
        fn,tp=stress["matrix_01"][1]
        scenes=[
            ("Enrollment","Three repository photographs submitted to the local Flask app.",enroll,"Template created",
             "Each qualifying face passed whole-image screening. FaceNet combined its embeddings into one local template."),
            ("Photo login","A separate repository photograph submitted under the demo alias.",probe,"Photo accepted",
             "Community Forensics screened the full frame. FaceNet compared the localized face with the enrolled template."),
            ("Synthetic-image check","A fixed, labeled StyleGAN research image submitted to photo login.",synthetic,"Detector rejection",
             "The raw logit crossed the frozen cutoff. The application stopped before identity comparison."),
            ("A generated image the detector missed","The historical generated demo portrait submitted under the same claim.",missed,"Identity rejection",
             "The detector passed this synthetic portrait. The overall login failed because its identity score was too low."),
            ("Camera challenge control","Two identical digital fixture frames submitted to the normal challenge route.",
             [motion[0],motion[-1]],"Motion rejected",
             "This digital control exercised both frame checks and the motion rule. Physical participant evidence is kept separately on the testing Mac."),
            ("Evidence for experimental use","Verified benchmarks from the prior independent evaluation.",
             [f"Real images flagged: {real['rejected']} of {real['n']} ({ext['fpr_01']:.2%}).",
              f"ADM faces detected: {adm['rejected']} of {adm['n']}. Stable Diffusion 2.1: {sd['rejected']} of {sd['n']}.",
              f"At JPEG quality 80, the locked gate missed {fn} of {fn+tp} synthetic comparison images."],"External results and limits",
             "The fixed threshold is a raw logit of 5.49943733. These results leave substantial robustness and presentation-security questions open.")
        ]
        for ix,scene in enumerate(scenes):
            render(*scene).save(tmp/f"slide{ix}.png")
        target=ROOT/"demo/experimental-milestone.mp4"
        encoded=tmp/"out.mp4"
        subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-framerate","1/7","-i",str(tmp/"slide%d.png"),
                        "-vf","fps=24,format=yuv420p","-c:v","libx264","-crf","18","-threads","2","-map_metadata","-1",
                        "-movflags","+faststart","-y",str(encoded)],check=True)
        target.write_bytes(encoded.read_bytes())
        print("Built six scenes from isolated fixture controls and public-format benchmark results.")


if __name__=="__main__":main()
