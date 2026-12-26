import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw
from config import CLASS_NAMES

def main():
    p = argparse.ArgumentParser(description="Generate artificial geometric patterns, not medical images")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rng = random.Random(42)
    if a.output.exists():
        p.error("Output path already exists; choose a new directory")
    for split, count in (("train", 8), ("val", 4), ("test", 4)):
        for cls, label in enumerate(CLASS_NAMES):
            directory = a.output / split / label
            directory.mkdir(parents=True)
            for i in range(count):
                img = Image.new("L", (96, 96))
                img.putdata([rng.randint(10, 50) for _ in range(96*96)])
                draw = ImageDraw.Draw(img)
                x, y = rng.randint(8, 16), rng.randint(8, 16)
                box = (x + (cls % 2)*45, y + (cls//2)*45, x+22+(cls%2)*45, y+22+(cls//2)*45)
                draw.ellipse(box, fill=210) if cls%2 else draw.rectangle(box, fill=210)
                img.save(directory / f"synthetic_{i:02}.png")
    (a.output / ".synthetic-data").write_text("Artificial geometric patterns, not clinical images.\n")
    print(f"Artificial pipeline-only data created at {a.output}")
if __name__ == "__main__":
    main()
