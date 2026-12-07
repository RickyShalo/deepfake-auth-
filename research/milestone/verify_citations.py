"""Retrieve public model bibliographic metadata inside the isolated Lima guest."""
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urljoin
import re


class Paper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta" and a.get("name","").startswith("citation_"):
            self.fields.setdefault(a["name"], []).append(a.get("content","").strip())


def get(url):
    with urlopen(Request(url, headers={"User-Agent":"DeepfakeAuth-citation-check/1.0"}),timeout=40) as res:
        return res.read(22_000_000)


def main():
    assert not os.environ.get("SSH_AUTH_SOCK")
    assert not any(v for k,v in os.environ.items() if k.lower() in {"all_proxy","https_proxy","http_proxy"})
    assert not any(row.split()[2] in {"virtiofs","9p","fuse.sshfs"} for row in Path("/proc/mounts").read_text().splitlines())
    papers = {}
    for identifier, expected in [
        ("2411.04125","community forensics"),("1604.02878","face detection and alignment"),
        ("1503.03832","facenet"),("1710.08092","vggface2"),("1602.07261","inception-resnet"),
        ("2010.11929","16x16"),("2304.07193","dinov2")]:
        url="https://arxiv.org/abs/"+identifier
        html=Paper()
        html.feed(get(url).decode())
        title=html.fields["citation_title"][0]
        assert expected in title.lower().replace("×","x"), (identifier,title)
        papers[identifier]=dict(url=url,title=title,authors=html.fields["citation_author"],
                                date=html.fields.get("citation_date",[]))
    index="https://openaccess.thecvf.com/CVPR2025?day=all"
    listing=get(index).decode()
    links=re.findall(r'href=["\']([^"\']*Community_Forensics[^"\']*paper\.html)["\']',listing,re.I)
    if not links:
        raise ValueError("No Community Forensics article in CVPR 2025 proceedings index.")
    proceedings=urljoin(index,links[0])
    official=get(proceedings).decode()
    assert "Community Forensics" in official and "Jeongsoo Park" in official and "Andrew Owens" in official
    papers["2411.04125"]["conference"]="CVPR 2025"
    papers["2411.04125"]["proceedings"]=proceedings
    models={}
    for repo, rev in [
        ("buildborderless/CommunityForensics-DeepfakeDet-ViT","ac6ee457bea904a373065754107451793b56db00"),
        ("prithivMLmods/Deep-Fake-Detector-v2-Model","3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093")]:
        api=f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
        info=json.loads(get(api))
        assert info["sha"]==rev
        weight=next(s for s in info["siblings"] if s["rfilename"]=="model.safetensors")
        models[repo]=dict(revision=rev,api=api,weights_sha256=weight["lfs"]["sha256"],
                          card_sha256=hashlib.sha256(get(f"https://huggingface.co/{repo}/resolve/{rev}/README.md")).hexdigest())
    repos={}
    for repo in ("JeongsooP/Community-Forensics","timesler/facenet-pytorch"):
        info=json.loads(get("https://api.github.com/repos/"+repo))
        assert info["full_name"].lower()==repo.lower()
        repos[repo]=info["html_url"]
    print(json.dumps(dict(papers=papers,models=models,implementations=repos),indent=2))


if __name__=="__main__":main()
