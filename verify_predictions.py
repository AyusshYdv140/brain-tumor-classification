"""Verify each trained checkpoint with a genuine test-set image via the web API."""
import argparse
import io
import json
import math
import tempfile
from pathlib import Path
from wsgiref.util import setup_testing_defaults

from app import create_app
from config import CLASS_NAMES, ENABLE_GRADCAM, MODEL_NAMES


def call(app, path, method="GET", body=None):
    env = {}
    setup_testing_defaults(env)
    env.update({"PATH_INFO": path, "REQUEST_METHOD": method})
    if body:
        env.update({"CONTENT_TYPE": "multipart/form-data; boundary=local-check",
                    "CONTENT_LENGTH": str(len(body)), "wsgi.input": io.BytesIO(body)})
    status = []
    raw = b"".join(app(env, lambda s, _: status.append(s)))
    result = json.loads(raw)
    if not status[0].startswith("200"):
        raise RuntimeError(f"{path}: {status[0]} {result}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(db_path=Path(tmp) / "check.sqlite3")
        models = call(app, "/api/status")["models"]
        for model in models:
            name = model["model"]
            if not model["ready"] or model["metrics"] is None:
                raise RuntimeError(f"{name}: checkpoint or matching evaluation report missing")
            if model["metrics"].get("synthetic_data"):
                raise RuntimeError(f"{name}: synthetic metrics are not accepted by this check")
            sample = next((args.data / "test" / CLASS_NAMES[0]).glob("*.png"))
            body = (b'--local-check\r\nContent-Disposition: form-data; name="model"\r\n\r\n'
                    + name.encode() + b'\r\n--local-check\r\nContent-Disposition: form-data; name="image"; filename="test.png"\r\nContent-Type: image/png\r\n\r\n'
                    + sample.read_bytes() + b'\r\n--local-check--\r\n')
            result = call(app, "/api/predict", "POST", body)
            values = list(result["probabilities"].values())
            if (result["predicted_class"] not in CLASS_NAMES or result["synthetic_data"]
                or not all(math.isfinite(v) and 0 <= v <= 1 for v in values)
                or abs(sum(values) - 1.0) > 1e-4):
                raise RuntimeError(f"{name}: invalid prediction")
            if ENABLE_GRADCAM and not result["gradcam"].startswith("data:image/png;base64,"):
                raise RuntimeError(f"{name}: Grad-CAM output missing")
            print(f"{name}: inference and matching report verified")
        if len(call(app, "/api/history")["predictions"]) != len(MODEL_NAMES):
            raise RuntimeError("Prediction history did not record all completed requests")
        print("All trained models passed the local API inference checks.")


if __name__ == "__main__":
    main()
