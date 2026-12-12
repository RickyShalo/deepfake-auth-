"""Digital liveness attacks on one still photograph (no camera, no detector needed).

Simulates what an attacker can do with a printed or phone-displayed photo during the
two-frame challenge, then applies the app's exact roll and yaw rules to MTCNN landmarks.

  python research/attacks/geometry_attacks.py <photo> [--output results/attacks/geometry.csv]

Attacks (each frame pair = starting frame, response frame):
  identical      hold the photo still                      (baseline replay)
  rotate_±N      rotate the photo in its own plane by N°   (what a hand does to a print/phone)
  turn_±N        swing the photo about its vertical axis   (perspective, like turning a phone)
Only scalar landmark measurements are written. No image is saved.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:  # Use the application's own rules when the full environment is installed.
    from verify import YAW_CHANGE, YAW_NEUTRAL, tilt_matches
except Exception:  # Same constants as verify.py, for a landmark-only environment.
    YAW_NEUTRAL, YAW_CHANGE = 0.15, 0.25

    def tilt_matches(start, end, direction):
        directed_change = (end - start) * (-1 if direction == "left" else 1)
        return abs(start) <= 10 and directed_change >= 12

from facenet_pytorch import MTCNN

FACE_CONFIDENCE = 0.95
mtcnn = MTCNN(image_size=160, margin=12)


def landmarks(image):
    boxes, probs, points = mtcnn.detect(image.convert("RGB"), landmarks=True)
    if boxes is None:
        return None
    keep = probs >= FACE_CONFIDENCE
    if keep.sum() != 1:
        return None
    return points[keep][0]


def roll(points):
    (lx, ly), (rx, ry) = points[0], points[1]
    return math.degrees(math.atan2(ry - ly, rx - lx))


def yaw(points, aligned=True):
    left, right, nose = points[:3]
    ex, ey = right[0] - left[0], right[1] - left[1]
    nx, ny = nose[0] - (left[0] + right[0]) / 2, nose[1] - (left[1] + right[1]) / 2
    if not aligned:  # The original image-axis measure (before the Part 3 fix).
        return nx / math.hypot(ex, ey)
    return (nx * ex + ny * ey) / (ex * ex + ey * ey)


def rotate(image, degrees):
    # A hand rotating a print: the whole picture, background included, rotates.
    return image.rotate(degrees, resample=Image.BICUBIC, expand=False, fillcolor=(40, 40, 40))


def turn(image, degrees):
    # Planar photo swung about its vertical centre line, seen by a pinhole camera.
    w, h = image.size
    f = 1.2 * w
    theta = math.radians(degrees)
    corners = []
    for x, y in ((0, 0), (w, 0), (w, h), (0, h)):
        X, Y = x - w / 2, y - h / 2
        Xr, Zr = X * math.cos(theta), X * math.sin(theta) + f
        corners.append((f * Xr / Zr + w / 2, f * Y / Zr + h / 2))
    # Solve the perspective transform that maps output pixels back to source pixels.
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    A, b = [], []
    for (u, v), (x, y) in zip(corners, src):
        A.append([u, v, 1, 0, 0, 0, -x * u, -x * v]); b.append(x)
        A.append([0, 0, 0, u, v, 1, -y * u, -y * v]); b.append(y)
    coeffs = np.linalg.solve(np.array(A, float), np.array(b, float))
    return image.transform((w, h), Image.PERSPECTIVE, tuple(coeffs), Image.BICUBIC, fillcolor=(40, 40, 40))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo")
    parser.add_argument("--output", default="results/attacks/geometry.csv")
    args = parser.parse_args()
    base = Image.open(args.photo).convert("RGB")
    start = landmarks(base)
    if start is None:
        sys.exit("The starting photo needs exactly one confident face.")
    attacks = [("identical", base)]
    attacks += [(f"rotate_{d:+d}", rotate(base, d)) for d in (-35, -25, -15, -8, 8, 15, 25, 35)]
    attacks += [(f"turn_{d:+d}", turn(base, d)) for d in (-45, -30, 30, 45)]
    rows = []
    for name, frame in attacks:
        end = landmarks(frame)
        for direction in ("left", "right"):
            row = dict(attack=name, prompt=direction)
            if end is None:
                row.update(roll_result="rejected (no face)", yaw_result="rejected (no face)",
                           old_yaw_result="rejected (no face)")
            else:
                r0, r1, y0, y1 = roll(start), roll(end), yaw(start), yaw(end)
                ychange = (y1 - y0) * (1 if direction == "left" else -1)
                row.update(roll_start=round(r0, 2), roll_end=round(r1, 2), roll_change=round(r1 - r0, 2),
                           roll_result="PASSED" if tilt_matches(r0, r1, direction) else "rejected",
                           yaw_start=round(y0, 3), yaw_end=round(y1, 3), yaw_directed_change=round(ychange, 3),
                           yaw_result="PASSED" if abs(y0) <= YAW_NEUTRAL and ychange >= YAW_CHANGE else "rejected")
                o0, o1 = yaw(start, aligned=False), yaw(end, aligned=False)
                ochange = (o1 - o0) * (1 if direction == "left" else -1)
                row.update(old_yaw_directed_change=round(ochange, 3),
                           old_yaw_result="PASSED" if abs(o0) <= YAW_NEUTRAL and ochange >= YAW_CHANGE else "rejected")
            rows.append(row)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["attack", "prompt", "roll_start", "roll_end", "roll_change", "roll_result",
              "yaw_start", "yaw_end", "yaw_directed_change", "yaw_result", "old_yaw_directed_change", "old_yaw_result"]
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['attack']:>11} {row['prompt']:>5}  roll: {row['roll_result']:<9} {row.get('roll_change', ''):>7}"
              f"   yaw: {row['yaw_result']:<9} {row.get('yaw_directed_change', ''):>7}"
              f"   old yaw: {row['old_yaw_result']:<9} {row.get('old_yaw_directed_change', '')}")


if __name__ == "__main__":
    main()
