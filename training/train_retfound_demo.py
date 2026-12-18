"""
RetinaCheck — Lightweight Few-Label Training Script (<= 50 images)
Inspired by RETFound (Zhou et al., Nature 2023).

Core idea:
  1. Start from an already-pretrained vision backbone (no training from scratch).
  2. Freeze the backbone encoder so general visual features are preserved.
  3. Adapt a lightweight linear classification head using AT MOST 50 labelled
     retinal images (default: 25 Normal + 25 Diabetic Retinopathy).
  4. Evaluate on a small held-out test set and report Accuracy and AUROC.
  5. Save a simple Grad-CAM-style attention heatmap overlay for visual inspection.

Expected dataset format (APTOS-2019 / Kaggle Diabetic Retinopathy):
  data/
    train.csv            # columns: id_code, diagnosis (0 = Normal, 1..4 = DR)
    train_images/
      <id_code>.png      # or .jpg / .jpeg

Optional: swap in official RETFound ViT-Large pretrained weights via --retfound-ckpt.
This script runs in ~1–3 minutes on a laptop CPU or free Colab GPU.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


MAX_TRAIN_IMAGES_LIMIT = 50


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_image_path(images_dir: Path, image_id: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"):
        candidate = images_dir / f"{image_id}{ext}"
        if candidate.exists():
            return candidate
    direct = images_dir / image_id
    return direct if direct.exists() else None


class RetinalDataset(Dataset):
    def __init__(self, samples: List[Tuple[Path, int]], transform: transforms.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        return self.transform(rgb), label, str(path)


def build_few_label_splits(
    csv_path: Path,
    images_dir: Path,
    train_per_class: int,
    test_per_class: int,
    seed: int,
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    total_train = train_per_class * 2
    if total_train > MAX_TRAIN_IMAGES_LIMIT:
        raise ValueError(
            f"RetinaCheck enforces a strict <= {MAX_TRAIN_IMAGES_LIMIT} labelled training images limit "
            f"(got {train_per_class} per class = {total_train})."
        )

    df = pd.read_csv(csv_path)
    if "id_code" not in df.columns or "diagnosis" not in df.columns:
        raise ValueError("train.csv must contain 'id_code' and 'diagnosis' columns (APTOS-2019 format).")

    normal_samples: List[Tuple[Path, int]] = []
    dr_samples: List[Tuple[Path, int]] = []

    for row in df.itertuples(index=False):
        img_path = find_image_path(images_dir, str(row.id_code))
        if img_path is None:
            continue
        binary_label = 0 if int(row.diagnosis) == 0 else 1
        if binary_label == 0:
            normal_samples.append((img_path, 0))
        else:
            dr_samples.append((img_path, 1))

    rng = random.Random(seed)
    rng.shuffle(normal_samples)
    rng.shuffle(dr_samples)

    needed_per_class = train_per_class + test_per_class
    if len(normal_samples) < needed_per_class or len(dr_samples) < needed_per_class:
        raise ValueError(
            f"Not enough images found. Need at least {needed_per_class} Normal and {needed_per_class} DR "
            f"images; found {len(normal_samples)} Normal and {len(dr_samples)} DR."
        )

    train_samples = normal_samples[:train_per_class] + dr_samples[:train_per_class]
    test_samples = (
        normal_samples[train_per_class:needed_per_class]
        + dr_samples[train_per_class:needed_per_class]
    )
    rng.shuffle(train_samples)
    rng.shuffle(test_samples)
    return train_samples, test_samples


def build_model(model_name: str, retfound_ckpt: Path | None, device: torch.device) -> nn.Module:
    # Start from an already-pretrained backbone instead of training from scratch
    model = timm.create_model(model_name, pretrained=(retfound_ckpt is None), num_classes=1)

    if retfound_ckpt is not None:
        checkpoint = torch.load(retfound_ckpt, map_location="cpu")
        state_dict = checkpoint.get("model", checkpoint)
        # Drop mismatched classifier head keys when adapting RETFound weights to 2 classes
        for key in list(state_dict.keys()):
            if key.startswith("head.") or key.startswith("fc."):
                del state_dict[key]
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"Loaded RETFound checkpoint ({len(missing)} missing, {len(unexpected)} unexpected keys).")

    # Freeze encoder weights for fast, low-data adaptation (linear probe)
    for name, param in model.named_parameters():
        is_head = name.startswith("head") or name.startswith("fc") or name.startswith("classifier")
        param.requires_grad = is_head

    return model.to(device)


def save_attention_heatmap(
    model: nn.Module,
    image_path: Path,
    transform: transforms.Compose,
    device: torch.device,
    out_path: Path,
    predicted_label: str,
    probability: float,
) -> None:
    """Computes a lightweight input-gradient saliency heatmap overlay and saves it."""
    model.eval()
    with Image.open(image_path) as raw:
        orig_rgb = raw.convert("RGB").resize((224, 224))

    input_tensor = transform(orig_rgb).unsqueeze(0).to(device)
    input_tensor.requires_grad_(True)

    logit = model(input_tensor).squeeze()
    logit.backward()

    # Smooth normalized gradient magnitude across RGB channels
    saliency = input_tensor.grad.detach().abs().squeeze(0).cpu().numpy().max(axis=0)
    saliency = np.maximum(saliency, 0)
    if saliency.max() > 0:
        saliency = saliency / saliency.max()

    # Gentle Gaussian blur using a simple separable kernel via numpy convolution
    kernel = np.array([1, 4, 6, 4, 1], dtype=np.float32)
    kernel /= kernel.sum()
    for _ in range(4):
        saliency = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, saliency)
        saliency = np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"), 0, saliency)
    if saliency.max() > 0:
        saliency = saliency / saliency.max()

    fig, axes = plt.subplots(1, 2, figsize=(8, 4), dpi=140)
    axes[0].imshow(orig_rgb)
    axes[0].set_title("Original Fundus Image", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(orig_rgb)
    axes[1].imshow(saliency, cmap="jet", alpha=0.48, vmin=0, vmax=1)
    axes[1].set_title(f"{predicted_label} ({probability * 100:.1f}%)", fontsize=10)
    axes[1].axis("off")

    fig.suptitle("RetinaCheck Demo Heatmap (Not a Medical Diagnosis)", fontsize=11, y=0.98)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RetinaCheck 50-image few-label adaptation demo (Normal vs Diabetic Retinopathy)."
    )
    parser.add_argument("--csv", type=Path, default=Path("data/train.csv"), help="Path to APTOS train.csv")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("data/train_images"),
        help="Directory containing retinal fundus images",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="vit_base_patch16_224",
        help="Pretrained timm backbone (default: vit_base_patch16_224; or vit_large_patch16_224 with RETFound ckpt)",
    )
    parser.add_argument(
        "--retfound-ckpt",
        type=Path,
        default=None,
        help="Optional path to RETFound pretrained weights (.pth)",
    )
    parser.add_argument("--train-per-class", type=int, default=25, help="Labelled training images per class (max 25)")
    parser.add_argument("--test-per-class", type=int, default=20, help="Held-out test images per class")
    parser.add_argument("--epochs", type=int, default=12, help="Number of lightweight head-adaptation epochs")
    parser.add_argument("--batch-size", type=int, default=10, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for linear head")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Directory for model & metrics")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_samples, test_samples = build_few_label_splits(
        csv_path=args.csv,
        images_dir=args.images_dir,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        seed=args.seed,
    )
    print(
        f"Training split: {len(train_samples)} labelled images "
        f"({args.train_per_class} Normal + {args.train_per_class} Diabetic Retinopathy)"
    )
    print(
        f"Held-out test split: {len(test_samples)} images "
        f"({args.test_per_class} Normal + {args.test_per_class} Diabetic Retinopathy)"
    )

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(RetinalDataset(train_samples, train_tf), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(RetinalDataset(test_samples, eval_tf), batch_size=args.batch_size, shuffle=False)

    model = build_model(args.model, args.retfound_ckpt, device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels, _ in train_loader:
            images = images.to(device)
            targets = labels.float().to(device).unsqueeze(1)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        avg_loss = running_loss / len(train_samples)
        print(f"Epoch {epoch:02d}/{args.epochs} — train loss: {avg_loss:.4f}")

    # Evaluate on held-out test set
    model.eval()
    all_labels: List[int] = []
    all_probs: List[float] = []
    first_sample_path: Path | None = None

    with torch.no_grad():
        for images, labels, paths in test_loader:
            images = images.to(device)
            probs = torch.sigmoid(model(images)).squeeze(1).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.numpy().tolist())
            if first_sample_path is None and len(paths) > 0:
                first_sample_path = Path(paths[0])

    preds = [1 if p >= 0.5 else 0 for p in all_probs]
    acc = float(accuracy_score(all_labels, preds))
    auroc = float(roc_auc_score(all_labels, all_probs))

    print("\n--- Held-Out Test Results ---")
    print(f"Accuracy : {acc * 100:.2f}%")
    print(f"AUROC    : {auroc:.4f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out_dir / "retinacheck_head.pth")

    metrics = {
        "backbone": args.model,
        "retfound_checkpoint": str(args.retfound_ckpt) if args.retfound_ckpt else None,
        "train_images_total": len(train_samples),
        "test_images_total": len(test_samples),
        "accuracy": round(acc, 4),
        "auroc": round(auroc, 4),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if first_sample_path is not None:
        sample_prob = all_probs[0]
        sample_pred = "Diabetic Retinopathy" if sample_prob >= 0.5 else "Normal"
        conf = sample_prob if sample_prob >= 0.5 else 1.0 - sample_prob
        save_attention_heatmap(
            model=model,
            image_path=first_sample_path,
            transform=eval_tf,
            device=device,
            out_path=args.out_dir / "sample_heatmap.png",
            predicted_label=sample_pred,
            probability=conf,
        )
        print(f"Saved sample heatmap to {args.out_dir / 'sample_heatmap.png'}")

    print(f"Saved metrics to {args.out_dir / 'metrics.json'}")
    print("Note: This is a student demo, not a medical diagnosis.")


if __name__ == "__main__":
    main()
