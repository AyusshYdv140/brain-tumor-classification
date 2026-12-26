"""Local WSGI interface; ML libraries are loaded only for real inference."""
import argparse
import hashlib
import io
import json
import logging
import re
from email import policy
from email.parser import BytesParser
from http import HTTPStatus
from pathlib import Path
from wsgiref.simple_server import make_server

from config import (CHECKPOINTS, CLASS_NAMES, ENABLE_GRADCAM, MAX_IMAGE_BYTES,
                    MODEL_NAMES, REPORTS, ROOT, TITLE)
from history import History

LOG = logging.getLogger(__name__)


def multipart_fields(environ):
    content_type = environ.get("CONTENT_TYPE", "")
    if not content_type.lower().startswith("multipart/form-data;"):
        raise ValueError("Use multipart/form-data.")
    length = int(environ.get("CONTENT_LENGTH") or 0)
    if length < 1:
        raise ValueError("Request body is empty.")
    if length > MAX_IMAGE_BYTES + 65536:
        raise OverflowError("Upload is too large (maximum 8 MB).")
    body = environ["wsgi.input"].read(length)
    msg = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + content_type.encode("ascii") + b"\r\n\r\n" + body)
    if not msg.is_multipart():
        raise ValueError("Malformed multipart request.")
    fields = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name in ("model", "image"):
            fields[name] = part.get_payload(decode=True) or b""
    return fields


def create_app(checkpoint_dir=CHECKPOINTS, report_dir=REPORTS, db_path=ROOT / "history.sqlite3"):
    checkpoint_dir, report_dir = Path(checkpoint_dir), Path(report_dir)
    history = History(db_path)

    def status():
        result = []
        for name in MODEL_NAMES:
            metrics = None
            path = report_dir / name / "metrics.json"
            checkpoint = checkpoint_dir / f"{name}.pt"
            if path.is_file() and checkpoint.is_file():
                try:
                    data = json.loads(path.read_text())
                    with checkpoint.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    if data.get("checkpoint_sha256") == digest:
                        metrics = {k: data[k] for k in ("accuracy", "test_images",
                                   "macro_roc_auc", "synthetic_data") if k in data}
                except (OSError, AttributeError, ValueError, TypeError):
                    LOG.warning("Could not read evaluation report for %s", name)
            result.append({"model": name, "ready": checkpoint.is_file(), "metrics": metrics})
        return {"models": result, "classes": CLASS_NAMES, "gradcam": ENABLE_GRADCAM}

    def predict(fields):
        name = fields.get("model", b"").decode("utf-8", errors="replace")
        if name not in MODEL_NAMES:
            return {"error": "Choose a supported model."}, 400
        checkpoint = checkpoint_dir / f"{name}.pt"
        if not checkpoint.is_file():
            return {"error": "No checkpoint available; train this model first."}, 409
        raw = fields.get("image")
        if not raw:
            return {"error": "An image is required."}, 400
        if len(raw) > MAX_IMAGE_BYTES:
            return {"error": "Image exceeds 8 MB."}, 413

        try:
            from PIL import Image, ImageOps, UnidentifiedImageError
            import torch
            from modeling import cam_target, image_transform, load_checkpoint
        except ImportError:
            return {"error": "Install the ML dependencies in requirements.txt before inference."}, 503

        Image.MAX_IMAGE_PIXELS = 16_000_000
        try:
            with Image.open(io.BytesIO(raw)) as source:
                if source.format not in ("JPEG", "PNG"):
                    return {"error": "Use a JPEG or PNG image."}, 400
                if source.width * source.height > 16_000_000:
                    return {"error": "Image dimensions are too large."}, 400
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((1200, 1200))
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            return {"error": "Invalid or oversized image."}, 400

        try:
            device = torch.device("cpu")
            model, size, synthetic = load_checkpoint(checkpoint, name, device)
            tensor = image_transform(size)(image).unsqueeze(0).to(device)
            overlay = None
            if ENABLE_GRADCAM:
                from gradcam import gradcam, overlay_data_url
                logits, heat = gradcam(model, tensor, cam_target(model, name))
                overlay = overlay_data_url(image, heat)
            else:
                with torch.inference_mode():
                    logits = model(tensor)
            scores = logits.softmax(1)[0].tolist()
            idx = max(range(len(scores)), key=scores.__getitem__)
            label = CLASS_NAMES[idx]
            history.add(name, label, scores[idx])
            return {"model": name, "predicted_class": label, "confidence": scores[idx],
                    "probabilities": dict(zip(CLASS_NAMES, scores)), "gradcam": overlay,
                    "synthetic_data": synthetic}, 200
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            LOG.warning("Prediction failed: %s", exc)
            return {"error": "Unable to load or run the selected checkpoint."}, 500

    def application(environ, start_response):
        method, path = environ["REQUEST_METHOD"], environ["PATH_INFO"]
        content_type = "application/json; charset=utf-8"
        code = 200
        if method == "GET" and path == "/":
            source = (ROOT / "templates" / "index.html").read_text()
            source = re.sub(r"{% if gradcam %}(.*?){% endif %}",
                            lambda match: match.group(1) if ENABLE_GRADCAM else "", source, flags=re.S)
            body = source.replace("{{ title }}", TITLE).encode("utf-8")
            content_type = "text/html; charset=utf-8"
        else:
            if method == "GET" and path == "/api/status":
                result = status()
            elif method == "GET" and path == "/api/history":
                result = {"predictions": history.recent()}
            elif method == "POST" and path == "/api/predict":
                try:
                    result, code = predict(multipart_fields(environ))
                except OverflowError as exc:
                    result, code = {"error": str(exc)}, 413
                except (ValueError, UnicodeError) as exc:
                    result, code = {"error": str(exc)}, 400
            else:
                result, code = {"error": "Not found."}, 404
            body = json.dumps(result, allow_nan=False).encode("utf-8")
        start_response(f"{code} {HTTPStatus(code).phrase}", [
            ("Content-Type", content_type), ("Content-Length", str(len(body))),
            ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
        ])
        return [body]

    return application


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the local image classifier")
    parser.add_argument("--checkpoints", type=Path, default=CHECKPOINTS)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--history", type=Path, default=ROOT / "history.sqlite3")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    with make_server("127.0.0.1", args.port, create_app(args.checkpoints, args.reports, args.history)) as server:
        print(f"Listening on http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()
