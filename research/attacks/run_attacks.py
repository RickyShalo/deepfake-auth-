"""Run the Part 3 attack suite through the real login pipeline with authorized controls. Keep labels and results private.

Put attack media in the git-ignored attacks/ folder (never commit it), enroll the target
alias in the app first, then run from the project root with the offline environment active:

  python research/attacks/run_attacks.py --alias DemoUser \
      --genuine attacks/genuine.jpg --fake attacks/fake.png [--fake attacks/faceswap.png ...] \
      [--manifest attacks/manifest.csv]

Built-in attacks derived from the files you pass (made in memory, never saved):
  genuine photo                          positive control (should be accepted)
  deepfake / synthetic image             should fail the Community Forensics screen
  deepfake re-saved as JPEG q85 / q60    "laundering" by compression
  deepfake after phone recapture sim     downscale + blur + dim + sensor noise + JPEG
  genuine photo held still (challenge)   pre-recorded real, no motion
  genuine photo rotated 18 deg (challenge, attacker turns the print toward the prompt)
                                         known roll-liveness weakness
Optional manifest rows add real captured media (print, phone screen, video frames):
  attack,route,file,response_file
  phone replay of video,challenge,attacks/replay_start.png,attacks/replay_end.png
For a challenge row both prompt directions are tried; "attacker adapts" passes if either does,
because the prompt is shown on screen before the response frame is captured.

Writes results/attacks/attack-results.csv and prints a Markdown table. No names, images or
templates are written.
"""
import argparse
import csv
import io
import os
import random
import sys
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def jpeg(image, quality):
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=quality, subsampling=2)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def recapture(image, seed=7):
    """Rough stand-in for photographing a screen with a phone and sending the picture."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    small = rgb.resize((max(1, int(w * 0.55)), max(1, int(h * 0.55))), Image.BICUBIC)
    small = small.filter(ImageFilter.GaussianBlur(0.9))
    small = ImageEnhance.Brightness(small).enhance(0.8)
    rng = random.Random(seed)
    noisy = Image.effect_noise(small.size, 18).convert("RGB")
    small = Image.blend(small, noisy, 0.06 + rng.random() * 0.01)
    return jpeg(small.resize((w, h), Image.BICUBIC), 80)


def rotated(image, degrees):
    return image.convert("RGB").rotate(degrees, resample=Image.BICUBIC, fillcolor=(40, 40, 40))


def summarize(outcome):
    frames = outcome.frames or [{}]
    get = lambda key: ";".join(f"{f[key]:.4f}" for f in frames if isinstance(f.get(key), (int, float)))
    return dict(passed=outcome.passed, reason=outcome.reason, detector_logits=get("score"),
                cosines=get("cosine"), roll_degrees=get("tilt_degrees"), yaw=get("yaw"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alias", required=True, help="an alias already enrolled in DFA_ENROLL_DIR")
    parser.add_argument("--genuine", help="fresh genuine photo of the enrolled person (not an enrollment photo)")
    parser.add_argument("--fake", action="append", default=[], help="deepfake / face-swap / generated image of them")
    parser.add_argument("--manifest", help="optional CSV of captured attack media")
    parser.add_argument("--gesture", default=os.environ.get("DFA_CHALLENGE_MODE", "roll"), choices=["roll", "yaw"])
    parser.add_argument("--output", default="results/attacks/attack-results.csv")
    args = parser.parse_args()

    from verify import authenticate  # Loads MTCNN, FaceNet and the detector once.

    cases = []  # (attack, expected, route, first, response)
    if args.genuine:
        g = Image.open(args.genuine).convert("RGB")
        cases.append(("Genuine fresh photo (control)", "accept", "photo", g, None))
        cases.append(("Pre-recorded real photo held still", "reject", "challenge", g, g))
        cases.append(("Real photo rotated 18° toward prompt", "reject", "challenge", g, "rotate"))
    for index, path in enumerate(args.fake, start=1):
        f = Image.open(path).convert("RGB")
        tag = f"Deepfake #{index}"
        cases += [(f"{tag} as generated", "reject", "photo", f, None),
                  (f"{tag} re-saved JPEG q85", "reject", "photo", jpeg(f, 85), None),
                  (f"{tag} re-saved JPEG q60", "reject", "photo", jpeg(f, 60), None),
                  (f"{tag} phone-recapture simulation", "reject", "photo", recapture(f), None)]
    if args.manifest:
        with open(args.manifest, newline="") as handle:
            for row in csv.DictReader(handle):
                first = Image.open(row["file"]).convert("RGB")
                second = Image.open(row["response_file"]).convert("RGB") if row.get("response_file") else None
                route = row.get("route") or ("challenge" if second else "photo")
                cases.append((row["attack"], row.get("expected", "reject"), route, first, second))
    if not cases:
        sys.exit("Pass --genuine and/or --fake (and optionally --manifest).")

    rows = []
    for attack, expected, route, first, response in cases:
        if route == "photo":
            attempts = [(None, authenticate(args.alias, first))]
        else:
            attempts = []
            for direction in ("left", "right"):
                second = response
                if response == "rotate":  # The attacker sees the prompt and rotates that way.
                    second = rotated(first, -18 if direction == "right" else 18)
                attempts.append((direction, authenticate(args.alias, first, response=second,
                                                         direction=direction, gesture=args.gesture)))
        passed_any = any(outcome.passed for _, outcome in attempts)
        for direction, outcome in attempts:
            row = dict(attack=attack, route=route, gesture=args.gesture if route == "challenge" else "",
                       prompt=direction or "", expected=expected, **summarize(outcome))
            row["system_correct"] = (outcome.passed if expected == "accept" else not passed_any)
            rows.append(row)

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("| Attack | Route | Prompt | Verdict | Stopped at | Detector logit | Cosine |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['attack']} | {r['route']} | {r['prompt'] or '—'} | {'ACCEPTED' if r['passed'] else 'rejected'} "
              f"| {r['reason']} | {r['detector_logits'] or '—'} | {r['cosines'] or '—'} |")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
