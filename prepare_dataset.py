"""Prepare a four-class MRI folder archive from the cited Mendeley release."""
import argparse
import hashlib
import io
import json
import random
import zipfile
from pathlib import Path, PurePosixPath

from config import CLASS_NAMES

SOURCE = "https://data.mendeley.com/datasets/b4jzyz8wss/1"
EXTENSIONS = {".jpeg", ".jpg", ".png"}


def normalize(text):
    return "".join(c for c in text.lower() if c.isalnum())


def prepare(archive, output, seed=42):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = 16_000_000
    if output.exists():
        raise ValueError("Output already exists. Choose a fresh destination.")
    with archive.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()

    counts = {s: dict.fromkeys(CLASS_NAMES, 0) for s in ("train", "val", "test")}
    groups = {s: {label: [] for label in CLASS_NAMES} for s in ("Training", "Testing")}
    class_map = {normalize(c): c for c in CLASS_NAMES}
    class_map["pituitarytumor"] = "pituitary"
    class_map["notumour"] = "notumor"
    seen = set()
    duplicates = 0
    rng = random.Random(seed)

    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            path = PurePosixPath(info.filename)
            if info.is_dir() or path.suffix.lower() not in EXTENSIONS or len(path.parts) < 3:
                continue
            label = class_map.get(normalize(path.parent.name))
            group = {"training": "Training", "testing": "Testing"}.get(normalize(path.parent.parent.name))
            if not group or not label:
                continue
            if info.file_size > 20 * 1024 * 1024:
                raise ValueError("Unexpectedly large image in archive")
            groups[group][label].append(info)
        if any(not v for group in groups.values() for v in group.values()):
            raise ValueError("Expected Training/Testing folders with all four class directories. "
                             "If the download contains an inner archive.zip, pass that file instead.")

        # Process test data first and deduplicate grayscale pixel hashes across all splits.
        accepted = {s: {label: [] for label in CLASS_NAMES} for s in ("Training", "Testing")}
        for group in ("Testing", "Training"):
            for label in CLASS_NAMES:
                for info in sorted(groups[group][label], key=lambda item: item.filename):
                    with Image.open(io.BytesIO(z.read(info))) as source:
                        image = source.convert("L")
                        image.thumbnail((256, 256))
                        # Include shape so distinct shapes cannot hash identically.
                        key = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                        if key in seen:
                            duplicates += 1
                            continue
                        seen.add(key)
                        accepted[group][label].append(info)
        for label in CLASS_NAMES:
            train = accepted["Training"][label]
            test = accepted["Testing"][label]
            if len(train) < 2 or not test:
                raise ValueError(f"Insufficient images for {label} after deduplication")
            rng.shuffle(train)
            n_val = min(len(train)-1, max(1, round(len(train)*0.1)))
            for split, items in (("val", train[:n_val]), ("train", train[n_val:]), ("test", test)):
                directory = output / split / label
                directory.mkdir(parents=True)
                for i, info in enumerate(items):
                    with Image.open(io.BytesIO(z.read(info))) as image:
                        image = image.convert("L")
                        image.thumbnail((256, 256))
                        image.save(directory / f"{i:05}.png")
                counts[split][label] = len(items)
    manifest = {
        "dataset": "Brain Tumor MRI, Mendeley Data V1",
        "source": SOURCE, "license": "CC BY 4.0", "archive_sha256": sha,
        "split_policy": "Preserved source Testing split; stratified image-level validation from Training; exact duplicates removed.",
        "patient_level_verified": False, "seed": seed, "counts": counts,
        "duplicates_removed": duplicates,
    }
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("data"))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    print(json.dumps(prepare(a.archive, a.output, a.seed), indent=2))


if __name__ == "__main__":
    main()
