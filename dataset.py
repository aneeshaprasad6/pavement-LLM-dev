"""
dataset.py

Multimodal dataset loader - image + text description pairs.

Updated for the prompt-experiment branch:
    build_dataloaders() now accepts a descriptions_file argument so you can
    switch between descriptions.json (original prompt) and
    descriptions_v2.json (new structured prompt) without editing config.py.
"""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import albumentations as A

from config import CONFIG

albumentations_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=45, p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
])

VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def apply_albumentations(img):
    img = np.array(img)
    img = albumentations_transform(image=img)["image"]
    return Image.fromarray(img)


class MultimodalCQUDataset(Dataset):
    def __init__(
        self,
        split_dir,
        descriptions,
        text_embeddings,
        image_transform=None,
        use_albumentations=False,
        use_text=True,
    ):
        self.split_dir = Path(split_dir)
        self.image_transform = image_transform
        self.use_albumentations = use_albumentations
        self.use_text = use_text
        self.descriptions = descriptions
        self.text_embeddings = text_embeddings

        class_dirs = sorted(
            d for d in self.split_dir.iterdir()
            if d.is_dir() and d.name.lower() != "normal"
        )
        self.classes = [d.name for d in class_dirs]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.samples = []

        for class_dir in class_dirs:
            label = self.class_to_idx[class_dir.name]
            for img_path in sorted(class_dir.rglob("*")):
                if img_path.is_file() and img_path.suffix.lower() in VALID_SUFFIXES:
                    self.samples.append((img_path, label))

        if not self.samples:
            raise ValueError(f"No images found in {self.split_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_path, label = self.samples[index]
        image = Image.open(img_path).convert("RGB")

        if self.use_albumentations:
            image = apply_albumentations(image)
        if self.image_transform is not None:
            image = self.image_transform(image)

        key = str(img_path)
        if self.use_text and key in self.text_embeddings:
            text_emb = self.text_embeddings[key]
        else:
            text_emb = torch.zeros(CONFIG["text_embed_dim"])

        return image, text_emb, label


def build_transforms(image_size=None):
    if image_size is None:
        image_size = CONFIG["input_size"][1]
    t = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    return t, t, t


def load_descriptions(path):
    p = Path(path)
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {}


def encode_descriptions(descriptions: dict) -> dict:
    """Turn all text descriptions into number vectors using SentenceTransformer."""
    if not descriptions:
        return {}

    print(f"Encoding {len(descriptions)} text descriptions...")
    model = SentenceTransformer(CONFIG["text_encoder_name"])

    keys = list(descriptions.keys())
    texts = [descriptions[k] for k in keys]
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_tensor=True)

    result = {}
    for key, emb in zip(keys, embeddings):
        result[key] = emb.cpu()

    return result


def build_dataloaders(
    root_dir=None,
    image_size=None,
    batch_size=16,
    validation_batch_size=None,
    num_workers=4,
    use_text=True,
    descriptions_file=None,
):
    """
    Build train / val / test DataLoaders.

    Parameters
    ----------
    descriptions_file : str, optional
        Path to the JSON file with text descriptions.
        Defaults to CONFIG["descriptions_file"] which is descriptions.json.
        Pass "descriptions_v2.json" to use the new structured-prompt descriptions.
    """
    root_dir = Path(root_dir or CONFIG["subset_data_dir"])
    eval_batch_size = validation_batch_size or batch_size
    train_transform, val_transform, test_transform = build_transforms(image_size)

    # Use whichever descriptions file was requested
    desc_file = descriptions_file or CONFIG["descriptions_file"]
    descriptions = load_descriptions(desc_file)

    if use_text:
        print(f"Loading descriptions from: {desc_file}  ({len(descriptions)} entries)")

    text_embeddings = encode_descriptions(descriptions) if use_text else {}

    train_ds = MultimodalCQUDataset(
        root_dir / "train", descriptions, text_embeddings,
        image_transform=train_transform, use_albumentations=True, use_text=use_text,
    )
    val_ds = MultimodalCQUDataset(
        root_dir / "val", descriptions, text_embeddings,
        image_transform=val_transform, use_albumentations=False, use_text=use_text,
    )
    test_ds = MultimodalCQUDataset(
        root_dir / "test", descriptions, text_embeddings,
        image_transform=test_transform, use_albumentations=False, use_text=use_text,
    )

    return {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=True),
        "val": DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True),
        "test": DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True),
        "classes": train_ds.classes,
        "class_to_idx": train_ds.class_to_idx,
    }


if __name__ == "__main__":
    loaders = build_dataloaders(use_text=True)
    print("Classes:", loaders["classes"])
    print("Train samples:", len(loaders["train"].dataset))
    print("Val samples:", len(loaders["val"].dataset))
    print("Test samples:", len(loaders["test"].dataset))
    img, txt_emb, label = loaders["train"].dataset[0]
    print(f"Image shape: {img.shape}, Text emb shape: {txt_emb.shape}, Label: {label}")
