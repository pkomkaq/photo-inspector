import os
import unittest
from io import BytesIO

from PIL import Image

from app import MAX_FILE, create_app
from models import CATEGORIES


class StubVision:
    def classify(self, image):
        assert image.mode == "RGB"
        return "кошка"


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app(StubVision()).test_client()

    def test_page(self):
        page = self.client.get("/").get_data(as_text=True)
        self.assertIn("Хафизов Камиль", page)
        self.assertIn("ИИНм-1-26", page)

    def test_twenty_distinct_categories(self):
        self.assertEqual(len(CATEGORIES), 20)
        self.assertEqual(len({label for _, label in CATEGORIES}), 20)

    def test_upload_returns_only_the_result(self):
        buf = BytesIO()
        Image.new("L", (20, 20)).save(buf, "PNG")
        buf.seek(0)
        response = self.client.post("/api/analyze", data={"image": (buf, "photo.png")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {"label": "кошка"})

    def test_invalid_upload(self):
        response = self.client.post("/api/analyze", data={"image": (BytesIO(b"bad"), "photo.png")})
        self.assertEqual(response.status_code, 400)
        self.assertIn("Не удалось открыть", response.json["error"])

    def test_disallows_other_formats(self):
        buf = BytesIO()
        Image.new("RGB", (20, 20)).save(buf, "GIF")
        buf.seek(0)
        response = self.client.post("/api/analyze", data={"image": (buf, "photo.png")})
        self.assertEqual(response.status_code, 400)

    def test_rejects_large_payload(self):
        response = self.client.post("/api/analyze", data={
            "image": (BytesIO(b"0" * (MAX_FILE + 512 * 1024)), "big.png"),
        })
        self.assertEqual(response.status_code, 413)

    def test_no_image(self):
        self.assertEqual(self.client.post("/api/analyze").status_code, 400)


@unittest.skipUnless(os.environ.get("PHOTO_RUN_MODEL_TEST") == "1", "requires model weights")
class LiveModelTests(unittest.TestCase):
    def test_real_models_on_example(self):
        with open("examples/cat.png", "rb") as photo:
            result = create_app().test_client().post("/api/analyze", data={"image": (photo, "cat.png")})
        self.assertEqual(result.status_code, 200, result.json)
        self.assertEqual(result.json, {"label": "кошка"})
