"""
train.py

Training script for multimodal (vision+text) and vision-only road damage classification.

Updated for the prompt-experiment branch - new flags:
    --descriptions-file   which JSON file to load descriptions from
                          default: descriptions.json  (original prompt)
                          pass:    descriptions_v2.json  (new structured prompt)
    --run-tag             a short label added to the output folder name
                          so you can tell your runs apart easily
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.optim import Lamb
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from config import CONFIG
from dataset import build_dataloaders
from model import load_model

COLORS = {
    "train": "#2196F3",
    "val": "#FF9800",
    "test": "#4CAF50",
    "precision": "#5C6BC0",
    "recall": "#26A69A",
    "f1": "#EF5350",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    parser.add_argument("--num-workers", type=int, default=CONFIG["workers"])
    parser.add_argument("--lr", type=float, default=CONFIG["lr"])
    parser.add_argument("--image-size", type=int, default=CONFIG["input_size"][1])
    parser.add_argument(
        "--vision-only", action="store_true",
        help="Disable text features - runs vision-only baseline",
    )
    # ── New flags for the prompt experiment ────────────────────────────────
    parser.add_argument(
        "--descriptions-file", type=str, default=None,
        help=(
            "Path to the descriptions JSON file. "
            "Default: descriptions.json (original prompt). "
            "Use descriptions_v2.json for the new structured prompt."
        ),
    )
    parser.add_argument(
        "--run-tag", type=str, default="",
        help="Short label added to output folder name, e.g. 'prompt_v2'",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def update_confusion_counts(preds, labels, counts):
    preds = preds.detach().to(torch.long).cpu()
    labels = labels.detach().to(torch.long).cpu()
    counts["correct"] += int((preds == labels).sum().item())
    counts["total"] += int(labels.numel())

    valid_mask = (
        (labels >= 0)
        & (labels < counts["num_classes"])
        & (preds >= 0)
        & (preds < counts["num_classes"])
    )
    labels = labels[valid_mask]
    preds = preds[valid_mask]

    indices = labels * counts["num_classes"] + preds
    counts["confusion_matrix"] += torch.bincount(
        indices, minlength=counts["num_classes"] ** 2,
    ).reshape(counts["num_classes"], counts["num_classes"])


def finalize_metrics(loss_sum, counts):
    avg_loss = loss_sum / max(counts["total"], 1)
    accuracy = counts["correct"] / max(counts["total"], 1)

    cm = counts["confusion_matrix"]
    cm_float = cm.float()
    tp = cm_float.diag()
    fp = cm_float.sum(dim=0) - tp
    fn = cm_float.sum(dim=1) - tp
    per_class_f1 = (2 * tp) / torch.clamp(2 * tp + fp + fn, min=1e-12)
    macro_f1 = per_class_f1.mean().item()

    return avg_loss, accuracy, macro_f1, cm


def per_class_metrics(cm, classes):
    cm_f = cm.float()
    results = {}
    for i, name in enumerate(classes):
        tp = cm_f[i, i].item()
        fp = cm_f[:, i].sum().item() - tp
        fn = cm_f[i, :].sum().item() - tp
        support = cm_f[i, :].sum().item()

        prec = tp / max(tp + fp, 1e-12)
        rec = tp / max(tp + fn, 1e-12)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)

        results[name] = {
            "correct": int(tp),
            "total": int(support),
            "accuracy_pct": rec * 100,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
    return results


# ---------------------------------------------------------------------------
# Train / eval loop
# ---------------------------------------------------------------------------

def run_split(model, loader, device, num_classes, use_text, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    loss_sum = 0.0
    counts = {
        "correct": 0,
        "total": 0,
        "num_classes": num_classes,
        "confusion_matrix": torch.zeros(num_classes, num_classes, dtype=torch.long),
    }
    amp_enabled = CONFIG["amp"] and device.type == "cuda"

    with torch.set_grad_enabled(is_train):
        for images, text_embs, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            text_embs = text_embs.to(device, non_blocking=True) if use_text else None

            if CONFIG["channels_last"]:
                images = images.contiguous(memory_format=torch.channels_last)

            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images, text_emb=text_embs)
                loss = F.cross_entropy(logits, labels)
            preds = logits.argmax(dim=1)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                if CONFIG["clip_mode"] == "norm":
                    clip_grad_norm_(model.parameters(), CONFIG["clip_grad"])
                optimizer.step()

            batch_size = labels.size(0)
            loss_sum += loss.item() * batch_size
            update_confusion_counts(preds, labels, counts)

    return finalize_metrics(loss_sum, counts)


# ---------------------------------------------------------------------------
# Optimizer / scheduler
# ---------------------------------------------------------------------------

def build_optimizer(model, lr):
    if CONFIG["opt"].lower() == "lamb":
        return Lamb(
            model.parameters(), lr=lr,
            weight_decay=CONFIG["weight_decay"],
            betas=tuple(CONFIG["opt_betas"]),
            eps=CONFIG["opt_eps"],
        )
    return AdamW(
        model.parameters(), lr=lr,
        weight_decay=CONFIG["weight_decay"],
        betas=tuple(CONFIG["opt_betas"]),
        eps=CONFIG["opt_eps"],
    )


def build_scheduler(optimizer):
    warmup_epochs = CONFIG["warmup_epochs"]
    total_epochs = CONFIG["epochs"]
    cosine_epochs = max(total_epochs - warmup_epochs, 1)
    warmup = LinearLR(
        optimizer, start_factor=CONFIG["warmup_lr"] / CONFIG["lr"],
        end_factor=1.0, total_iters=max(warmup_epochs, 1),
    )
    cosine = CosineAnnealingLR(optimizer, T_max=cosine_epochs, eta_min=CONFIG["min_lr"])
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])


def load_checkpoint_if_available(model, optimizer):
    checkpoint_path = (
        CONFIG["resume"] or CONFIG["loadcheckpoint"] or CONFIG["initial_checkpoint"]
    )
    if not checkpoint_path:
        return 0
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        model.load_state_dict(checkpoint["model"], strict=False)
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        return int(checkpoint.get("epoch", 0))
    model.load_state_dict(checkpoint, strict=False)
    return 0


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_output_dir(mode_tag):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path(CONFIG["output_root"]) / f"{timestamp}_{mode_tag}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def log_line(message, results_file):
    print(message)
    with results_file.open("a", encoding="utf-8") as file:
        file.write(message + "\n")


def log_per_class_table(pcm, classes, split_name, results_file):
    header = f"\n{'=' * 80}\nPer-class metrics ({split_name})\n{'=' * 80}"
    log_line(header, results_file)
    log_line(
        f"  {'Class':<25s} {'Correct':>8s} {'Total':>8s} {'Acc%':>8s} "
        f"{'Prec':>8s} {'Recall':>8s} {'F1':>8s}",
        results_file,
    )
    log_line(f"  {'-' * 75}", results_file)
    for cls in classes:
        m = pcm[cls]
        log_line(
            f"  {cls:<25s} {m['correct']:>8d} {m['total']:>8d} "
            f"{m['accuracy_pct']:>7.2f}% {m['precision']:>8.4f} "
            f"{m['recall']:>8.4f} {m['f1']:>8.4f}",
            results_file,
        )
    total_correct = sum(pcm[c]["correct"] for c in classes)
    total_samples = sum(pcm[c]["total"] for c in classes)
    log_line(f"  {'-' * 75}", results_file)
    log_line(
        f"  {'TOTAL':<25s} {total_correct:>8d} {total_samples:>8d} "
        f"{total_correct / max(total_samples, 1) * 100:>7.2f}%",
        results_file,
    )


def log_config(args, use_text, desc_file, results_file):
    with results_file.open("a", encoding="utf-8") as f:
        f.write("Config:\n")
        f.write(f"  mode             : {'vision+text' if use_text else 'vision-only'}\n")
        f.write(f"  descriptions_file: {desc_file}\n")
        f.write(f"  run_tag          : {args.run_tag}\n")
        f.write(f"  epochs           : {args.epochs}\n")
        f.write(f"  batch_size       : {args.batch_size}\n")
        f.write(f"  lr               : {args.lr}\n")
        if use_text:
            f.write(f"  text_encoder     : {CONFIG['text_encoder_name']}\n")


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def save_epoch_csv(output_dir, history):
    path = output_dir / "epoch_metrics.csv"
    fieldnames = [
        "epoch", "train_loss", "train_acc", "train_macro_f1",
        "val_loss", "val_acc", "val_macro_f1",
        "test_loss", "test_acc", "test_macro_f1", "lr",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(row)


def save_per_class_csv(output_dir, pcm, classes, split_name):
    path = output_dir / f"per_class_{split_name}.csv"
    fieldnames = ["class", "correct", "total", "accuracy_pct", "precision", "recall", "f1"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for cls in classes:
            writer.writerow({"class": cls, **pcm[cls]})


def save_confusion_matrix_csv(output_dir, cm, classes, split_name):
    path = output_dir / f"confusion_matrix_{split_name}.csv"
    cm_np = cm.numpy()
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["actual \\ predicted"] + list(classes))
        for i, cls in enumerate(classes):
            writer.writerow([cls] + cm_np[i].tolist())


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def _style_ax(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.tick_params(labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)


def plot_training_curves(output_dir, history):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    fig.suptitle("Training Progress", fontsize=15, fontweight="bold", y=1.02)

    metrics = [
        ("Loss", "loss", False),
        ("Accuracy", "acc", True),
        ("Macro F1", "macro_f1", True),
    ]
    for ax, (title, key, is_pct) in zip(axes, metrics):
        for split in ("train", "val", "test"):
            vals = [h[f"{split}_{key}"] for h in history]
            ax.plot(epochs, vals, color=COLORS[split], label=split.capitalize(),
                    linewidth=1.8, marker="o", markersize=3)
        _style_ax(ax, title, "Epoch", title)
        if is_pct:
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
        ax.legend(fontsize=9, framealpha=0.8)
    plt.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(output_dir, cm, classes, split_name):
    cm_np = cm.numpy().astype(float)
    row_sums = cm_np.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm_np, row_sums, where=row_sums != 0, out=np.zeros_like(cm_np))

    n = len(classes)
    fig, ax = plt.subplots(figsize=(max(8, n * 1.1), max(7, n * 1.0)))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=1, aspect="equal")

    short_names = [c.replace("_", "\n") for c in classes]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short_names, fontsize=8, rotation=45, ha="right")
    ax.set_yticklabels(short_names, fontsize=8)

    for i in range(n):
        for j in range(n):
            count = int(cm_np[i, j])
            pct = cm_pct[i, j] * 100
            color = "white" if cm_pct[i, j] > 0.5 else "black"
            ax.text(j, i, f"{count}\n({pct:.1f}%)", ha="center", va="center",
                    fontsize=7, color=color,
                    fontweight="bold" if i == j else "normal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall (row-normalised)", fontsize=10)
    ax.set_xlabel("Predicted", fontsize=11, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=11, fontweight="bold")
    ax.set_title(f"Confusion Matrix — {split_name}", fontsize=13,
                 fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(output_dir / f"confusion_matrix_{split_name}.png",
                dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_bars(output_dir, pcm, classes, split_name):
    n = len(classes)
    x = np.arange(n)
    w = 0.25
    prec = [pcm[c]["precision"] for c in classes]
    rec  = [pcm[c]["recall"]    for c in classes]
    f1   = [pcm[c]["f1"]        for c in classes]

    fig, ax = plt.subplots(figsize=(max(10, n * 1.4), 5.5))
    bars_p = ax.bar(x - w, prec, w, label="Precision",
                    color=COLORS["precision"], edgecolor="white")
    bars_r = ax.bar(x,      rec,  w, label="Recall",
                    color=COLORS["recall"],    edgecolor="white")
    bars_f = ax.bar(x + w, f1,   w, label="F1",
                    color=COLORS["f1"],        edgecolor="white")

    for bars in (bars_p, bars_r, bars_f):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f"{h:.0%}", ha="center", va="bottom",
                    fontsize=7, fontweight="bold")

    short_names = [c.replace("_", "\n") for c in classes]
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
    ax.set_ylim(0, 1.15)
    _style_ax(ax, f"Per-Class Performance — {split_name}", "Class", "Score")
    ax.legend(fontsize=10, loc="upper right", framealpha=0.8)
    plt.tight_layout()
    fig.savefig(output_dir / f"per_class_{split_name}.png",
                dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_accuracy_breakdown(output_dir, pcm, classes, split_name):
    n = len(classes)
    correct   = [pcm[c]["correct"] for c in classes]
    total     = [pcm[c]["total"]   for c in classes]
    incorrect = [t - c for c, t in zip(correct, total)]

    fig, ax = plt.subplots(figsize=(max(10, n * 0.8), max(5, n * 0.55)))
    y = np.arange(n)
    ax.barh(y, correct,   color="#4CAF50", edgecolor="white", label="Correct")
    ax.barh(y, incorrect, left=correct,
            color="#EF5350", edgecolor="white", label="Incorrect")

    for i in range(n):
        pct = correct[i] / max(total[i], 1) * 100
        ax.text(total[i] + max(total) * 0.01, i,
                f"{correct[i]}/{total[i]}  ({pct:.1f}%)",
                va="center", fontsize=9, fontweight="bold")

    short_names = [c.replace("_", " ") for c in classes]
    ax.set_yticks(y)
    ax.set_yticklabels(short_names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Sample Count", fontsize=10)
    ax.set_title(f"Correct vs Incorrect Predictions — {split_name}",
                 fontsize=13, fontweight="bold", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=10, loc="lower right", framealpha=0.8)
    plt.tight_layout()
    fig.savefig(output_dir / f"accuracy_breakdown_{split_name}.png",
                dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_all_visualizations(output_dir, history, cms, classes):
    save_epoch_csv(output_dir, history)
    plot_training_curves(output_dir, history)
    for split_name, cm in cms.items():
        pcm = per_class_metrics(cm, classes)
        save_per_class_csv(output_dir, pcm, classes, split_name)
        save_confusion_matrix_csv(output_dir, cm, classes, split_name)
        plot_confusion_matrix(output_dir, cm, classes, split_name)
        plot_per_class_bars(output_dir, pcm, classes, split_name)
        plot_per_class_accuracy_breakdown(output_dir, pcm, classes, split_name)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    use_text = not args.vision_only
    desc_file = args.descriptions_file or CONFIG["descriptions_file"]

    # Build a descriptive folder name so you can tell runs apart
    if use_text:
        desc_label = Path(desc_file).stem   # e.g. "descriptions_v2"
        mode_tag = f"vision_text_{desc_label}"
    else:
        mode_tag = "vision_only"
    if args.run_tag:
        mode_tag = f"{mode_tag}_{args.run_tag}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(CONFIG["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(CONFIG["seed"])

    dataloaders = build_dataloaders(
        image_size=args.image_size,
        batch_size=args.batch_size,
        validation_batch_size=CONFIG["validation_batch_size"],
        num_workers=args.num_workers,
        use_text=use_text,
        descriptions_file=desc_file,
    )
    classes = dataloaders["classes"]
    id2label = {idx: label for idx, label in enumerate(classes)}
    label2id = {label: idx for idx, label in enumerate(classes)}

    model = load_model(
        num_labels=len(classes),
        id2label=id2label,
        label2id=label2id,
        use_text=use_text,
    ).to(device)

    if CONFIG["channels_last"]:
        model = model.to(memory_format=torch.channels_last)

    optimizer = build_optimizer(model, args.lr)
    scheduler = build_scheduler(optimizer)
    start_epoch = load_checkpoint_if_available(model, optimizer)

    output_dir = setup_output_dir(mode_tag)
    results_file = output_dir / CONFIG["results_txt_name"]

    log_line(f"Mode             : {mode_tag}", results_file)
    log_line(f"Descriptions file: {desc_file}", results_file)
    log_line(f"Device           : {device}", results_file)
    log_line(f"Classes ({len(classes)}): {classes}", results_file)
    log_config(args, use_text, desc_file, results_file)

    num_classes = len(classes)

    if CONFIG["validate_only"]:
        val_loss, val_acc, val_f1, val_cm = run_split(
            model, dataloaders["val"], device, num_classes, use_text
        )
        test_loss, test_acc, test_f1, test_cm = run_split(
            model, dataloaders["test"], device, num_classes, use_text
        )
        log_line(
            f"Validate only | "
            f"val acc={val_acc:.4f} macro_f1={val_f1:.4f} | "
            f"test acc={test_acc:.4f} macro_f1={test_f1:.4f}",
            results_file,
        )
        log_per_class_table(
            per_class_metrics(val_cm, classes), classes, "val", results_file
        )
        log_per_class_table(
            per_class_metrics(test_cm, classes), classes, "test", results_file
        )
        generate_all_visualizations(
            output_dir, [], {"val": val_cm, "test": test_cm}, classes
        )
        return

    epoch_history = []
    best_val_acc  = -1.0
    best_epoch    = 0
    best_cms      = {}

    for epoch in range(start_epoch + 1, args.epochs + 1):
        train_loss, train_acc, train_f1, train_cm = run_split(
            model, dataloaders["train"], device, num_classes, use_text,
            optimizer=optimizer,
        )
        val_loss,  val_acc,  val_f1,  val_cm  = run_split(
            model, dataloaders["val"],   device, num_classes, use_text
        )
        test_loss, test_acc, test_f1, test_cm = run_split(
            model, dataloaders["test"],  device, num_classes, use_text
        )
        lr = optimizer.param_groups[0]["lr"]

        log_line(
            f"Epoch {epoch}/{args.epochs} | "
            f"train loss={train_loss:.4f} acc={train_acc:.4f} f1={train_f1:.4f} | "
            f"val loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f} | "
            f"test loss={test_loss:.4f} acc={test_acc:.4f} f1={test_f1:.4f} | "
            f"lr={lr:.8f}",
            results_file,
        )
        scheduler.step()

        epoch_history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,     "val_acc": val_acc,
            "val_macro_f1": val_f1,
            "test_loss": test_loss,   "test_acc": test_acc,
            "test_macro_f1": test_f1,
            "lr": lr,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch   = epoch
            best_cms = {
                "train": train_cm.clone(),
                "val":   val_cm.clone(),
                "test":  test_cm.clone(),
            }

    log_line(
        f"\nBest val accuracy: {best_val_acc:.4f} at epoch {best_epoch}",
        results_file,
    )

    for split_name in ("val", "test"):
        pcm = per_class_metrics(best_cms[split_name], classes)
        log_per_class_table(
            pcm, classes, f"{split_name} (best epoch {best_epoch})", results_file
        )

    log_line(f"\nGenerating visualizations in {output_dir} ...", results_file)
    generate_all_visualizations(output_dir, epoch_history, best_cms, classes)
    log_line("Done.", results_file)


if __name__ == "__main__":
    main()
