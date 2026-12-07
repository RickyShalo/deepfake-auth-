
import os
import sys
import tempfile

import torch
import torch.nn.functional as F
from PIL import Image

from face_utils import (
    ENROLL_DIR,
    clean_name,
    get_embedding,
    preprocess,
)


from detector_runtime import screen_image

MIN_PHOTOS = 3


def enroll_user(name, images, *, evidence=None):
    # Enrollment flow:
    # 1. find the face in each photo
    # 2. skip photos the detector thinks are deepfakes
    # 3. average the FaceNet embeddings into one face template
    # 4. save it to enrollments/<name>.pt
    name = clean_name(name)
    path = ENROLL_DIR / f"{name}.pt"

    # Do not let someone overwrite another user's face
    if path.exists():
        return False, [f"{name} is already enrolled."]

    embeddings = []
    messages = []

    for i, image in enumerate(images, start=1):
        row = {"frame": i, "size": list(image.size)}
        if evidence is not None:
            evidence.append(row)
        try:
            face, cropped = preprocess(image)
        except ValueError as error:
            row["reason"] = "localization"
            messages.append(f"Photo {i}: skipped ({error})")
            continue

        screen = screen_image(image, cropped)
        row.update(score=screen.score, threshold=screen.threshold)
        if screen.rejected:
            row["reason"] = "synthetic_screen"
            messages.append(f"Photo {i}: skipped (deepfake score {screen.score:.2f})" if screen.detector == "incumbent"
                            else f"Photo {i}: skipped. {screen.describe()}")
            continue

        embeddings.append(get_embedding(face))
        row["reason"] = "accepted"
        messages.append(f"Photo {i}: accepted (deepfake score {screen.score:.2f})" if screen.detector == "incumbent"
                        else f"Photo {i}: accepted. {screen.describe()}")

    if len(embeddings) < MIN_PHOTOS:
        messages.append(
            f"Need at least {MIN_PHOTOS} good photos but got "
            f"{len(embeddings)}. {name} was not enrolled."
        )
        return False, messages

    template = torch.stack(embeddings).mean(dim=0)
    template = F.normalize(template, dim=0)

    # Publish a complete template once, including when two requests use the same alias.
    handle = tempfile.NamedTemporaryFile(dir=ENROLL_DIR, delete=False)
    try:
        with handle:
            torch.save(template, handle)
        # Close first for Windows. Linking still prevents a concurrent overwrite.
        os.link(handle.name, path)
    except FileExistsError:
        return False, [f"{name} is already enrolled."]
    finally:
        os.unlink(handle.name)

    messages.append(f"Enrolled {name} using {len(embeddings)} photos.")
    return True, messages


if __name__ == "__main__":
    # Usage: python enroll.py <name> photo1.jpg photo2.jpg photo3.jpg
    if len(sys.argv) < 3:
        print("Usage: python enroll.py <name> <photo1> <photo2> <photo3> ...")
        sys.exit(1)

    images = [Image.open(path) for path in sys.argv[2:]]
    success, messages = enroll_user(sys.argv[1], images)

    print("\n".join(messages))
