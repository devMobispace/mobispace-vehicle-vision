# train.py — EfficientNet-B0 classifier for car models (Spyder + Windows friendly, verbose)

import os
import sys
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None  # avoid DecompressionBomb checks slowing down

import matplotlib.pyplot as plt

#  Verbosity / tuning 
BATCH_LOG_EVERY = 50    # print every N batches
WARMUP_SANITY   = True  # try loading first batch to catch errors early

def get_args():
    running_in_spyder = hasattr(sys, "ps1") or ("spyder" in sys.modules)
    if running_in_spyder:
        class Args:
            data_dir = r"D:\goo_honda_scraper\exteriors_by_model"
            epochs = 20
            batch_size = 32
        return Args()
    else:
        import argparse
        p = argparse.ArgumentParser(description="Train car model classification with EfficientNet-B0")
        p.add_argument('--data_dir', type=str, required=True, help="Path to 'exteriors_by_model'")
        p.add_argument('--epochs', type=int, default=20)
        p.add_argument('--batch_size', type=int, default=32)
        return p.parse_args()

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

def list_images(folder: Path):
    return [str(p) for p in sorted(folder.iterdir()) if p.suffix.lower() in IMG_EXTS]

class ImageDataset(Dataset):
    def __init__(self, image_label_pairs, transform=None):
        self.data = image_label_pairs
        self.transform = transform
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        img_path, label = self.data[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

def build_splits_by_listing(data_dir: Path, seed=42):
    classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    listings = []
    for cls in classes:
        cls_dir = data_dir / cls
        listing_dirs = [d for d in sorted(cls_dir.iterdir()) if d.is_dir()]
        for ld in listing_dirs:
            imgs = list_images(ld)
            if imgs:
                listings.append( (class_to_idx[cls], imgs) )

    random.seed(seed)
    random.shuffle(listings)

    total = len(listings)
    train_n = int(0.8 * total)
    val_n   = int(0.1 * total)
    train_listings = listings[:train_n]
    val_listings   = listings[train_n:train_n+val_n]
    test_listings  = listings[train_n+val_n:]

    # ensure every class appears in train
    train_classes = {c for c, _ in train_listings}
    for c, imgs in val_listings[:]:
        if c not in train_classes:
            train_listings.append((c, imgs))
            val_listings.remove((c, imgs))
            train_classes.add(c)
    for c, imgs in test_listings[:]:
        if c not in train_classes:
            train_listings.append((c, imgs))
            test_listings.remove((c, imgs))
            train_classes.add(c)

    def flatten(pairs):
        out = []
        for c, imgs in pairs:
            for p in imgs:
                out.append( (p, c) )
        return out

    train_images = flatten(train_listings)
    val_images   = flatten(val_listings)
    test_images  = flatten(test_listings)

    return classes, class_to_idx, train_images, val_images, test_images

def train_loop(model, train_loader, val_loader, device, epochs, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0
    best_state = None

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(1, epochs + 1):
        # train
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        steps = len(train_loader)
        print(f"\n[Epoch {epoch}] Training... steps: {steps}")

        for step, (imgs, labels) in enumerate(train_loader, 1):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

            run_loss += loss.item() * imgs.size(0)
            preds = out.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if step % BATCH_LOG_EVERY == 0 or step == 1 or step == steps:
                print(f"  - batch {step}/{steps}")

        train_loss = run_loss / max(total, 1)
        train_acc  = correct / max(total, 1)
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # val
        model.eval()
        val_run_loss, v_correct, v_total = 0.0, 0, 0
        steps_val = len(val_loader)
        print(f"[Epoch {epoch}] Validating... steps: {steps_val}")
        with torch.no_grad():
            for step, (imgs, labels) in enumerate(val_loader, 1):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                out = model(imgs)
                loss = criterion(out, labels)
                val_run_loss += loss.item() * imgs.size(0)
                preds = out.argmax(1)
                v_correct += (preds == labels).sum().item()
                v_total += labels.size(0)
                if step % BATCH_LOG_EVERY == 0 or step == steps_val:
                    print(f"  - val batch {step}/{steps_val}")

        val_loss = val_run_loss / max(v_total, 1)
        val_acc  = v_correct / max(v_total, 1)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f"[Epoch {epoch}/{epochs}] "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()

    return best_state, best_val_acc, (train_losses, val_losses, train_accs, val_accs)

def main():
    args = get_args()
    data_dir = Path(args.data_dir).resolve()
    assert data_dir.exists(), f"Data dir not found: {data_dir}"

    random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Using device: {device}")

    classes, class_to_idx, train_images, val_images, test_images = build_splits_by_listing(data_dir)

    # print split sizes
    print(f"Train images: {len(train_images)}  | Val images: {len(val_images)}  | Test images: {len(test_images)}")

    # save exact test split
    OUT_DIR = Path(data_dir).parent          
    test_split_file = OUT_DIR / "test_images.txt"
    
    with open(test_split_file, "w", encoding="utf-8") as f:
        for p, _ in test_images:
            rel = Path(p).relative_to(data_dir).as_posix()
            f.write(rel + "\n")
    
    print(f"Saved test split image paths to {test_split_file.resolve()}")

    # transforms
    train_tf = T.Compose([
        T.RandomResizedCrop(224),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = ImageDataset(train_images, transform=train_tf)
    val_ds   = ImageDataset(val_images,   transform=eval_tf)

    # Spyder + Windows → num_workers=0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0)

    # sanity warmup to prove the loader moves
    if WARMUP_SANITY:
        try:
            xi, yi = next(iter(train_loader))
            print(f"Sanity check: loaded batch of shape {tuple(xi.shape)}")
        except Exception as e:
            print("Sanity check failed while loading first batch:", e)

    # model
    try:
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
    except AttributeError:
        model = models.efficientnet_b0(pretrained=True)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(classes))
    model = model.to(device)

    best_state, best_val_acc, history = train_loop(
        model, train_loader, val_loader, device, epochs=args.epochs, lr=1e-3
    )

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), "best_model.pt")
    print(f"Best model saved to best_model.pt (Val Acc = {best_val_acc:.4f})")

    # plots
    train_losses, val_losses, train_accs, val_accs = history
    epochs_range = range(1, args.epochs + 1)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, train_losses, label="Train Loss")
    plt.plot(epochs_range, val_losses,   label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, [a * 100 for a in train_accs], label="Train Acc")
    plt.plot(epochs_range, [a * 100 for a in val_accs],   label="Val Acc")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy (%)"); plt.title("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_history.png")
    print("Training curves saved to training_history.png")

    # export ONNX
    model.eval()
    dummy = torch.randn(1, 3, 224, 224, device=device)
    torch.onnx.export(
        model, dummy, "model.onnx",
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=13
    )
    print("Exported the model to model.onnx")

if __name__ == "__main__":
    main()
