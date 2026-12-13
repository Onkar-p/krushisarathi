"""
KrushiSarathi - MobileNetV2 Plant Disease Training
Dataset layout:
PlantVillage/
    Tomato___Early_blight/
        image1.jpg
    Tomato___healthy/
        image2.jpg
    ...

Creates:
models/disease_model_pytorch.pth
models/disease_model_meta.json
reports/disease_classification_report.txt
reports/disease_confusion_matrix.png
"""

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import matplotlib.pyplot as plt

# ---------------- CONFIGURATION ----------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = Path(r"E:\krushisarathi\PlantVillage")  # CHANGE if your dataset is elsewhere
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

IMG_SIZE = 224
BATCH_SIZE = 16          # reduce to 8 if you get out-of-memory errors
EPOCHS = 15
PATIENCE = 4
HEAD_LR = 1e-3
BACKBONE_LR = 1e-4
VAL_SIZE = 0.15
TEST_SIZE = 0.15
SEED = 42
NUM_WORKERS = 0          # safe default for Windows
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
ImageFile.LOAD_TRUNCATED_IMAGES = True


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def list_samples(dataset_dir):
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_dir}")

    class_dirs = sorted(
        p for p in dataset_dir.iterdir()
        if p.is_dir() and any(
            f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            for f in p.iterdir()
        )
    )

    # Support an extra nested PlantVillage folder
    if not class_dirs and (dataset_dir / "PlantVillage").is_dir():
        return list_samples(dataset_dir / "PlantVillage")

    if len(class_dirs) < 2:
        raise RuntimeError(
            f"Expected class subfolders containing images inside {dataset_dir}. "
            "Example: PlantVillage/Tomato___Early_blight/image.jpg"
        )

    class_names = [p.name for p in class_dirs]
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    samples = []

    for class_dir in class_dirs:
        for file in sorted(class_dir.iterdir()):
            if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((str(file), class_to_idx[class_dir.name]))

    return samples, class_names


class LeafDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        try:
            with Image.open(path) as im:
                image = im.convert("RGB")
            return self.transform(image), label
        except Exception as exc:
            raise RuntimeError(f"Could not read image: {path}: {exc}") from exc


train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.15),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.15, hue=0.03),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def build_model(num_classes, pretrained=True):
    if pretrained:
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V2
    else:
        weights = None

    model = models.mobilenet_v2(weights=weights)
    # Freeze the feature extractor initially; train the classification head first.
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(model.last_channel, num_classes)
    )
    return model


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_correct, total_count = 0.0, 0, 0

    if training:
        # Keep the frozen backbone in inference mode (including BatchNorm).
        model.features.eval()

    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(1) == labels).sum().item()
        total_count += labels.size(0)

    return total_loss / max(total_count, 1), total_correct / max(total_count, 1)


def main():
    seed_everything()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device: {DEVICE}")
    print(f"Dataset: {DATASET_DIR}")
    samples, class_names = list_samples(DATASET_DIR)
    labels = np.array([label for _, label in samples])
    class_counts = np.bincount(labels, minlength=len(class_names))

    print(f"Images: {len(samples)} | Classes: {len(class_names)}")
    for name, count in zip(class_names, class_counts):
        print(f"  {name}: {count}")

    # 70% train, 15% validation, 15% held-out test, stratified by class.
    train_val, test_samples = train_test_split(
        samples, test_size=TEST_SIZE, random_state=SEED,
        stratify=labels
    )
    train_val_labels = np.array([label for _, label in train_val])
    relative_val_size = VAL_SIZE / (1.0 - TEST_SIZE)
    train_samples, val_samples = train_test_split(
        train_val, test_size=relative_val_size, random_state=SEED,
        stratify=train_val_labels
    )

    train_ds = LeafDataset(train_samples, train_transform)
    val_ds = LeafDataset(val_samples, eval_transform)
    test_ds = LeafDataset(test_samples, eval_transform)

    pin_memory = DEVICE.type == "cuda"
    common = dict(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
                  pin_memory=pin_memory)
    train_loader = DataLoader(train_ds, shuffle=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)

    # Inverse-frequency class weights help when class counts differ.
    train_labels = np.array([label for _, label in train_samples])
    train_counts = np.bincount(train_labels, minlength=len(class_names))
    weights = len(train_labels) / (len(class_names) * np.maximum(train_counts, 1))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)

    model = build_model(len(class_names), pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Stage 1: train classifier head.
    optimizer = torch.optim.AdamW(
        model.classifier.parameters(), lr=HEAD_LR, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.3, patience=2
    )

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    print("\nStage 1: training classifier head")
    for epoch in range(EPOCHS):
        start = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion)
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.4%} | "
            f"val loss {val_loss:.4f}, acc {val_acc:.4%} | "
            f"{time.time() - start:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping.")
            break

    model.load_state_dict(best_weights)

    # Stage 2: fine-tune the final MobileNetV2 feature blocks with a low LR.
    print("\nStage 2: fine-tuning final MobileNetV2 blocks")
    for parameter in model.features[-4:].parameters():
        parameter.requires_grad = True

    optimizer = torch.optim.AdamW([
        {"params": model.features[-4:].parameters(), "lr": BACKBONE_LR},
        {"params": model.classifier.parameters(), "lr": HEAD_LR * 0.1},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.3, patience=2
    )

    for epoch in range(EPOCHS):
        start = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion)
        scheduler.step(val_loss)

        print(
            f"Fine-tune {epoch + 1}/{EPOCHS} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.4%} | "
            f"val loss {val_loss:.4f}, acc {val_acc:.4%} | "
            f"{time.time() - start:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Fine-tuning early stopping.")
            break

    model.load_state_dict(best_weights)

    # Final evaluation on held-out test set.
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels_batch in test_loader:
            logits = model(images.to(DEVICE))
            y_pred.extend(logits.argmax(1).cpu().numpy().tolist())
            y_true.extend(labels_batch.numpy().tolist())

    test_accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, zero_division=0
    )
    print(f"\nHeld-out TEST accuracy: {test_accuracy:.4%}")
    print(report)

    report_path = REPORT_DIR / "disease_classification_report.txt"
    report_path.write_text(
        f"Test accuracy: {test_accuracy:.6f}\n\n{report}",
        encoding="utf-8"
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig_size = max(10, len(class_names) * 0.55)
    plt.figure(figsize=(fig_size, fig_size))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Plant Disease - Test Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=90, fontsize=7)
    plt.yticks(ticks, class_names, fontsize=7)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "disease_confusion_matrix.png", dpi=180)
    plt.close()

    checkpoint_path = MODEL_DIR / "disease_model_pytorch.pth"
    torch.save({
        "model_state_dict": model.cpu().state_dict(),
        "class_names": class_names,
        "num_classes": len(class_names),
        "img_size": IMG_SIZE,
        "mean": MEAN,
        "std": STD,
        "architecture": "mobilenet_v2",
        "test_accuracy": float(test_accuracy),
    }, checkpoint_path)

    metadata = {
        "class_names": class_names,
        "num_classes": len(class_names),
        "architecture": "mobilenet_v2",
        "img_size": IMG_SIZE,
        "mean": MEAN,
        "std": STD,
        "test_accuracy": round(float(test_accuracy), 6),
        "dataset_images": len(samples),
        "train_images": len(train_samples),
        "validation_images": len(val_samples),
        "test_images": len(test_samples),
    }
    (MODEL_DIR / "disease_model_meta.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"\nSaved model: {checkpoint_path}")
    print(f"Saved report: {report_path}")
    print(f"Saved confusion matrix: {REPORT_DIR / 'disease_confusion_matrix.png'}")
    print("Training and test evaluation complete.")


if __name__ == "__main__":
    main()
