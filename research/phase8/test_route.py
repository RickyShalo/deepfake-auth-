"""Camera-free opt-in server test using only separately authorized digital controls."""
from pathlib import Path
from time import perf_counter
import unittest

from PIL import Image, ImageChops

from .test_web import station, send
from .test_worker import SAMPLES, jpeg, payload
from .worker import HEADS


@unittest.skipUnless(all(p.is_file() for p in SAMPLES) and (HEADS / "config.json").is_file()
                     and Path(".runtime/phase6/lib/cv2").is_dir(), "requires prepared demo assets")
class Route(unittest.TestCase):
    def test_complete_recording(self):
        client = station().test_client()
        images = []
        for path in SAMPLES:
            with Image.open(path) as f:
                rgb = f.convert("RGB")
                rgb.thumbnail((640, 480))
                images.append(rgb)
        # Digital timing and arithmetic fixture only. No physical labels.
        slots = [jpeg(ImageChops.offset(images[3], i, 0)) for i in range(26)]
        slots[2:5] = [slots[0], None, "invalid"]
        body = payload(list(map(jpeg, images[:3])), slots)
        token = send(client, "begin").json["id"]
        start = perf_counter()
        reply = client.post("/observer/replay", json=body, headers={
            "Origin": "http://localhost", "X-Attempt": token})
        print(f"26-slot digital HTTP fixture, local Flask client {perf_counter()-start:.3f} s")
        self.assertEqual(reply.status_code, 200, reply.json.get("error"))
        self.assertTrue(reply.cache_control.no_store)
        rows = reply.json["rows"]
        self.assertEqual(len(rows), 26)
        self.assertEqual([r["stage"] for r in rows[2:5]], ["duplicate", "missing", "invalid"])
        self.assertIn("quantum", rows[0])
        for row in rows:
            self.assertEqual(row["stage"]=="ok", "quantum" in row)
            self.assertEqual(row["stage"]=="ok", row["current"] is not None)
            self.assertNotIn("image", row)
            if row["stage"]=="ok":
                self.assertLess(row["quantum"]["difference"], 2e-15)
                self.assertEqual(row["current"], row["score"] >= reply.json["cut"])
        self.assertEqual(send(client, "replay", token).status_code, 409)
