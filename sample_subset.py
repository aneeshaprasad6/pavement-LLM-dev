"""Sample a small subset of the CQU dataset for the RoadBench experiment."""

import random
import shutil
from pathlib import Path

from config import CONFIG

VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(class_dir: Path) -> list[Path]:
    return sorted(
        p for p in class_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_SUFFIXES
    )


def sample_split(src_split: Path, dst_split: Path, max_per_class: int | None):
    class_dirs = sorted(
        d for d in src_split.iterdir()
        if d.is_dir() and d.name.lower() != "normal"
    )

    total = 0
    for class_dir in class_dirs:
        images = list_images(class_dir)
        if max_per_class is not None and len(images) > max_per_class:
            images = random.sample(images, max_per_class)

        dst_class = dst_split / class_dir.name
        dst_class.mkdir(parents=True, exist_ok=True)

        for img in images:
            shutil.copy2(img, dst_class / img.name)
            total += 1

        print(f"  {class_dir.name}: {len(images)} images")

    return total


def main():
    random.seed(CONFIG["seed"])
    src = Path(CONFIG["source_data_dir"])
    dst = Path(CONFIG["subset_data_dir"])

    if dst.exists():
        print(f"Removing existing subset at {dst}")
        shutil.rmtree(dst)

    train_cap = CONFIG["train_samples_per_class"]
    val_cap = CONFIG["val_samples_per_class"]
    test_cap = CONFIG["test_samples_per_class"]

    print(f"\n=== Train (max {train_cap}/class) ===")
    n_train = sample_split(src / "train", dst / "train", train_cap)

    print(f"\n=== Val (max {val_cap}/class) ===")
    n_val = sample_split(src / "val", dst / "val", val_cap)

    print(f"\n=== Test (max {test_cap}/class) ===")
    n_test = sample_split(src / "test", dst / "test", test_cap)

    print(f"\nDone. Total: {n_train} train, {n_val} val, {n_test} test")
    print(f"Subset saved to {dst.resolve()}")


if __name__ == "__main__":
    main()
