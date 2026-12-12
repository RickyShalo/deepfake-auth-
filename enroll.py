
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
    usable_vector,
)


from detector_runtime import screen_image
from outcome import Outcome, score_text

MIN_PHOTOS = 3


def enroll_outcome(name, images):
    # Enrollment flow:
    # 1. find the face in each photo
    # 2. skip photos the detector thinks are deepfakes
    # 3. average the FaceNet embeddings into one face template
    # 4. save it to enrollments/<name>.pt
    name = clean_name(name)
    path = ENROLL_DIR / f"{name}.pt"

    frames = []
    # Do not let someone overwrite another user's face
    try:
        if path.exists():
            return Outcome("enrollment_rejected", [f"{name} is already enrolled."], frames)
    except OSError:
        return Outcome("storage_unavailable", ["Could not look up this alias. Check the name or local storage."])

    def stop(reason, message):
        row["reason"] = reason
        return Outcome(reason, messages + [message], frames)

    embeddings = []
    messages = []

    for i, image in enumerate(images, start=1):
        row = {"frame": i, "size": list(image.size)}
        frames.append(row)
        try:
            face, cropped = preprocess(image)
        except ValueError as error:
            row["reason"] = "localization"
            messages.append(f"Photo {i}: skipped ({error})")
            continue
        except (OSError, RuntimeError):
            return stop("localization_unavailable", "Could not read the image or run face localization.")

        try:
            screen = screen_image(image, cropped)
        except (OSError, RuntimeError, ValueError):
            return stop("model_unavailable", "Screen unavailable. Check the verified offline model files.")
        row.update(score=screen.score, threshold=screen.threshold)
        detail = (f" (deepfake score {score_text(screen.score, screen.threshold, 2)})"
                  if screen.detector == "incumbent" else f". {screen.describe()}")
        if screen.rejected:
            row["reason"] = "synthetic_screen"
            messages.append(f"Photo {i}: skipped{detail}")
            continue

        try:
            embedding = get_embedding(face)
        except (OSError, RuntimeError, ValueError):
            return stop("model_unavailable", "Identity model unavailable. Check offline setup.")
        if not usable_vector(embedding):
            return stop("invalid_embedding", "Could not measure the face for enrollment.")
        embeddings.append(embedding)
        row["reason"] = "accepted"
        messages.append(f"Photo {i}: accepted{detail}")

    if len(embeddings) < MIN_PHOTOS:
        messages.append(
            f"Need at least {MIN_PHOTOS} good photos but got "
            f"{len(embeddings)}. {name} was not enrolled."
        )
        return Outcome("insufficient_accepted", messages, frames)

    template = torch.stack(embeddings).mean(dim=0)
    template = F.normalize(template, dim=0)
    if not usable_vector(template):
        return Outcome("invalid_template", messages + ["Could not form a usable template. Try a new set of photos."], frames)

    # Publish a complete template once, including when two requests use the same alias.
    try:
        handle = tempfile.NamedTemporaryFile(dir=ENROLL_DIR, delete=False)
    except OSError:
        return Outcome("storage_unavailable", messages + ["Could not create the enrollment file."], frames)
    cleanup_failed = False
    try:
        with handle:
            torch.save(template, handle)
        # Close first for Windows. Linking still prevents a concurrent overwrite.
        os.link(handle.name, path)
    except FileExistsError:
        result = Outcome("enrollment_rejected", [f"{name} is already enrolled."], frames)
    except (OSError, RuntimeError):
        result = Outcome("storage_unavailable", messages + ["Could not save the enrollment file."], frames)
    else:
        messages.append(f"Enrolled {name} using {len(embeddings)} photos.")
        result = Outcome("enrolled", messages, frames)
    finally:
        try:
            os.unlink(handle.name)
        except FileNotFoundError:
            pass
        except OSError:
            cleanup_failed = True
    if cleanup_failed:
        result.messages[-1] += " A temporary biometric file may remain. Check private enrollment storage."
    return result


def enroll_user(name, images, *, evidence=None):
    """Preserve the original tuple interface for command-line and research callers."""
    outcome = enroll_outcome(name, images)
    if evidence is not None:
        evidence.extend(outcome.frames)
    return outcome.passed, outcome.messages


if __name__ == "__main__":
    # Usage: python enroll.py <name> photo1.jpg photo2.jpg photo3.jpg
    if len(sys.argv) < 3:
        print("Usage: python enroll.py <name> <photo1> <photo2> <photo3> ...")
        sys.exit(1)

    images = [Image.open(path) for path in sys.argv[2:]]
    success, messages = enroll_user(sys.argv[1], images)

    print("\n".join(messages))
