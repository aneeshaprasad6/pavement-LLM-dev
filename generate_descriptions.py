"""Generate text descriptions for road damage images using Gemini Flash."""

import json
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
import os

from config import CONFIG

VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

PROMPT = (
    "You are an expert civil engineer inspecting road pavement. "
    "Describe this road pavement image in detail for a road damage classification task. "
    "Include: the type of damage visible (cracks, loose material, repairs, etc.), "
    "severity and extent of the damage, location on the road surface, "
    "crack patterns or texture details, and any environmental context. "
    "Keep the description to 2-3 concise sentences."
)


def collect_images(data_dir: Path) -> list[Path]:
    images = []
    for split in ("train", "val", "test"):
        split_dir = data_dir / split
        if not split_dir.exists():
            continue
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir() or class_dir.name.lower() == "normal":
                continue
            for img in sorted(class_dir.rglob("*")):
                if img.is_file() and img.suffix.lower() in VALID_SUFFIXES:
                    images.append(img)
    return images


def load_cache(cache_path: Path) -> dict:
    if cache_path.exists():
        with open(cache_path, "r") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict, cache_path: Path):
    with open(cache_path, "w") as f:
        json.dump(cache, f, indent=2)


def describe_image(client, image_path: Path) -> str:
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff",
                ".webp": "image/webp"}
    mime = mime_map.get(image_path.suffix.lower(), "image/jpeg")

    response = client.models.generate_content(
        model=CONFIG["gemini_model"],
        contents=[
            PROMPT,
            types.Part.from_bytes(data=image_bytes, mime_type=mime),
        ],
    )
    return response.text.strip()


def main():
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in .env")

    client = genai.Client(api_key=api_key)

    data_dir = Path(CONFIG["subset_data_dir"])
    cache_path = Path(CONFIG["descriptions_file"])
    rpm_limit = CONFIG["gemini_rpm_limit"]
    delay = 60.0 / rpm_limit

    images = collect_images(data_dir)
    cache = load_cache(cache_path)
    print(f"Found {len(images)} images, {len(cache)} already described")

    pending = [img for img in images if str(img) not in cache]
    print(f"Generating descriptions for {len(pending)} images...")

    for i, img_path in enumerate(pending):
        key = str(img_path)
        try:
            desc = describe_image(client, img_path)
            cache[key] = desc
            print(f"  [{i+1}/{len(pending)}] {img_path.name}: {desc[:80]}...")
        except Exception as e:
            print(f"  [{i+1}/{len(pending)}] FAILED {img_path.name}: {e}")
            cache[key] = f"Road pavement image showing {img_path.parent.name.replace('_', ' ')} damage."

        if (i + 1) % 10 == 0:
            save_cache(cache, cache_path)

        time.sleep(delay)

    save_cache(cache, cache_path)
    print(f"\nDone. {len(cache)} descriptions saved to {cache_path}")

    described = sum(1 for img in images if str(img) in cache)
    print(f"Coverage: {described}/{len(images)} images")


if __name__ == "__main__":
    main()
