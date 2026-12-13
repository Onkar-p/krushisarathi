"""
train_disease_model.py
Trains a crop disease classification model on the PlantVillage dataset
using transfer learning with MobileNetV2 (PyTorch).
"""

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# Force line-buffered output (safe if the stream doesn't support reconfigure)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(line_buffering=True)

# ─── Configuration ─────────────────────────────────────────────
DATASET_DIR = Path(r"E:\krushisarathi\PlantVillage")
MODEL_DIR = Path(r"E:\krushisarathi\models")
IMG_SIZE = 224          # MobileNetV2 expects 224x224
BATCH_SIZE = 32
NUM_EPOCHS = 10
LR_HEAD = 1e-3          # new classifier head
LR_BACKBONE = 1e-4      # pretrained layers being fine-tuned (lower LR)
FREEZE_UP_TO = 14       # model.features[:14] stay frozen
VAL_SPLIT = 0.2
SEED = 42
NUM_WORKERS = 0        # set to 0 if you hit multiprocessing problems on Windows
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# ─── Data Transforms ──────────────────────────────────────────
train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


# ─── Dataset helpers (module level so DataLoader workers can pickle them) ───
def is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMG_EXTS


def find_class_dirs(root: Path):
    """Return class folders (those that directly contain images).
    Skips a nested 'PlantVillage' folder; falls back into it only if the
    top level has no class folders."""
    dirs = [d for d in sorted(root.iterdir())
            if d.is_dir() and d.name != "PlantVillage"
            and any(is_image(f) for f in d.iterdir())]
    nested = root / "PlantVillage"
    if not dirs and nested.is_dir():
        return find_class_dirs(nested)
    return dirs


def collect_samples(root: Path):
    class_dirs = find_class_dirs(root)
    if not class_dirs:
        raise FileNotFoundError(f"No class folders with images found in {root}")
    class_names = [d.name for d in class_dirs]
    samples = []
    for idx, d in enumerate(class_dirs):
        for f in sorted(d.iterdir()):
            if is_image(f):
                samples.append((str(f), idx))
    return samples, class_names


class PlantDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            image = img.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def set_train_mode(model):
    """Train mode, but keep BatchNorm layers of the frozen part in eval mode
    so their pretrained running statistics are not overwritten."""
    model.train()
    for m in model.features[:FREEZE_UP_TO].modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def evaluate(model, loader, criterion, n_samples):
    model.eval()
    loss_sum, correct = 0.0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss_sum += loss.item() * inputs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
    return loss_sum / n_samples, correct / n_samples


def main():
    print("=" * 60)
    print("  PlantVillage Disease Detection - Deep Learning Training")
    print(f"  Device: {DEVICE}")
    print("=" * 60)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ─── Load Dataset ──────────────────────────────────────────
    print("\n[1/5] Loading dataset...")
    samples, class_names = collect_samples(DATASET_DIR)
    num_classes = len(class_names)
    labels_all = np.array([l for _, l in samples])

    print(f"  Total images: {len(samples)}")
    print(f"  Classes ({num_classes}):")
    counts = np.bincount(labels_all, minlength=num_classes)
    for i, name in enumerate(class_names):
        print(f"    {i:2d}. {name}: {counts[i]} images")

    # Stratified split so every class appears in both train and val
    train_idx, val_idx = train_test_split(
        np.arange(len(samples)),
        test_size=VAL_SPLIT,
        random_state=SEED,
        stratify=labels_all,
    )
    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]

    train_dataset = PlantDataset(train_samples, transform=train_transforms)
    val_dataset = PlantDataset(val_samples, transform=val_transforms)

    pin = DEVICE.type == "cuda"
    loader_kwargs = dict(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=pin,
        persistent_workers=NUM_WORKERS > 0,
    )
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    print(f"\n  Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # ─── Build Model ──────────────────────────────────────────
    print("\n[2/5] Building MobileNetV2 model...")
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    # Freeze early layers, fine-tune later layers
    for param in model.features[:FREEZE_UP_TO].parameters():
        param.requires_grad = False

    # Replace classifier head
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, num_classes),
    )
    model = model.to(DEVICE)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable parameters: {trainable:,} / {total:,}")

    # ─── Training ─────────────────────────────────────────────
    print(f"\n[3/5] Training for {NUM_EPOCHS} epochs...")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam([
        {"params": model.features[FREEZE_UP_TO:].parameters(), "lr": LR_BACKBONE},
        {"params": model.classifier.parameters(), "lr": LR_HEAD},
    ])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.1)

    best_acc = 0.0
    best_epoch = 0
    best_model_weights = copy.deepcopy(model.state_dict())

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()

        set_train_mode(model)
        running_loss, running_corrects = 0.0, 0

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += (outputs.argmax(1) == labels).sum().item()

            if (batch_idx + 1) % 50 == 0:
                print(f"    Batch {batch_idx + 1}/{len(train_loader)}", end="\r")

        train_loss = running_loss / len(train_dataset)
        train_acc = running_corrects / len(train_dataset)

        val_loss, val_acc = evaluate(model, val_loader, criterion, len(val_dataset))
        elapsed = time.time() - start_time

        print(f"  Epoch {epoch + 1:2d}/{NUM_EPOCHS} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"Time: {elapsed:.1f}s")

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            best_model_weights = copy.deepcopy(model.state_dict())

        scheduler.step()

    print(f"\n{'=' * 60}")
    print(f"  Best Validation Accuracy: {best_acc:.4f} ({best_acc * 100:.2f}%) at epoch {best_epoch}")
    print(f"{'=' * 60}")

    model.load_state_dict(best_model_weights)

    # ─── Detailed Evaluation ──────────────────────────────────
    print("\n[4/5] Detailed evaluation on validation set...")
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad(): 
        for inputs, labels in val_loader:
            outputs = model(inputs.to(DEVICE))
            all_preds.extend(outputs.argmax(1).cpu().numpy())
            all_labels.extend(labels.numpy())

    print(classification_report(
        all_labels, all_preds,
        labels=list(range(num_classes)),   # keeps report aligned with class_names
        target_names=class_names,
        zero_division=0,
    ))

    # ─── Save Model ───────────────────────────────────────────
    print("[5/5] Saving model...")

    model_path = MODEL_DIR / "disease_model_pytorch.pth"
    meta_path = MODEL_DIR / "disease_model_meta.json"

    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "num_classes": num_classes,
    }, model_path)

    meta = {
        "class_names": class_names,
        "num_classes": num_classes,
        "model_type": "mobilenetv2",
        "img_size": IMG_SIZE,
        "mean": MEAN,
        "std": STD,
        "best_val_accuracy": round(best_acc, 4),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  Model saved to: {model_path}")
    print(f"  Metadata saved to: {meta_path}")
    print("\nDone! You can now run the web app.")


if __name__ == "__main__":
    main()