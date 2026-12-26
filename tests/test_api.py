import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from wsgiref.util import setup_testing_defaults

from app import create_app
from config import ENABLE_GRADCAM, MODEL_NAMES, TITLE

try:
    import torch
    from PIL import Image
    from modeling import build_model, save_checkpoint
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False


class APITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.app = create_app(self.root / "models", self.root / "reports", self.root / "test.sqlite3")

    def tearDown(self):
        self.tmp.cleanup()

    def call(self, path, method="GET", fields=None):
        environ = {}
        setup_testing_defaults(environ)
        environ.update({"REQUEST_METHOD": method, "PATH_INFO": path})
        if fields is not None:
            boundary = b"------TestFormBoundary"
            parts = []
            for name, value in fields.items():
                header = f'Content-Disposition: form-data; name="{name}"'.encode()
                if isinstance(value, bytes):
                    header += b'; filename="test.png"\r\nContent-Type: image/png'
                else:
                    value = value.encode()
                parts.append(b"--" + boundary + b"\r\n" + header + b"\r\n\r\n" + value + b"\r\n")
            data = b"".join(parts) + b"--" + boundary + b"--\r\n"
            environ.update({"CONTENT_TYPE": "multipart/form-data; boundary=" + boundary.decode(),
                            "CONTENT_LENGTH": str(len(data)), "wsgi.input": io.BytesIO(data)})
        captured = []
        body = b"".join(self.app(environ, lambda status, headers: captured.append((status, headers))))
        return int(captured[0][0].split()[0]), body

    def test_index_and_status(self):
        code, body = self.call("/")
        self.assertEqual(code, 200)
        self.assertIn(TITLE.encode(), body)
        self.assertNotIn(b"{%", body)
        self.assertEqual(b'id="overlay"' in body, ENABLE_GRADCAM)
        code, body = self.call("/api/status")
        self.assertEqual(code, 200)
        data = json.loads(body)
        self.assertEqual(len(data["models"]), len(MODEL_NAMES))
        self.assertTrue(all(not model["ready"] for model in data["models"]))

    def test_reject_unsupported_model(self):
        self.assertEqual(self.call("/api/predict", "POST", {"model": "../bad"})[0], 400)

    def test_missing_checkpoint(self):
        self.assertEqual(self.call("/api/predict", "POST", {"model": MODEL_NAMES[0]})[0], 409)
        self.assertEqual(json.loads(self.call("/api/history")[1]), {"predictions": []})

    def test_missing_or_malformed_form(self):
        self.assertEqual(self.call("/api/predict", "POST")[0], 400)

    def test_stale_metrics_hidden(self):
        name = MODEL_NAMES[0]
        checkpoint = self.root / "models" / f"{name}.pt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"placeholder for report-matching test only")
        report = self.root / "reports" / name / "metrics.json"
        report.parent.mkdir(parents=True)
        data = {"checkpoint_sha256": "invalid", "accuracy": 0.4, "synthetic_data": True}
        report.write_text(json.dumps(data))
        model = json.loads(self.call("/api/status")[1])["models"][0]
        self.assertIsNone(model["metrics"])
        data["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        report.write_text(json.dumps(data))
        self.assertTrue(json.loads(self.call("/api/status")[1])["models"][0]["metrics"]["synthetic_data"])

    @unittest.skipUnless(ML_AVAILABLE, "Install PyTorch/Pillow to run actual inference")
    def test_prediction_with_generated_checkpoint(self):
        name = MODEL_NAMES[0]
        save_checkpoint(self.root / "models" / f"{name}.pt", name, build_model(name), 64,
                        synthetic_data=True)
        image = io.BytesIO()
        Image.new("RGB", (80, 80), "gray").save(image, format="PNG")
        code, body = self.call("/api/predict", "POST", {"model": name, "image": image.getvalue()})
        self.assertEqual(code, 200, body)
        result = json.loads(body)
        self.assertTrue(result["synthetic_data"])
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)
        self.assertEqual(len(json.loads(self.call("/api/history")[1])["predictions"]), 1)
