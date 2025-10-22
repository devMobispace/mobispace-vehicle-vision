import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import random
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import CosineAnnealingLR

def get_args():
    running_in_spyder = hasattr(sys, "ps1") or ("spyder" in sys.modules)
    if running_in_spyder:
        class Args:
            data_dir   = r""  # dataset root
            out_dir    = r""                     # save all artifacts here
            base_model = "efficientnet_b0"                           # keep 'efficientnet_b0' to load previous weights
            epochs     = 10                                          # fine-tune for 5-15 epochs
            batch_size = 24                                          # adjust for VRAM (3060 ok with 24/32 at 256px)
            lr         = 3e-4                                        # smaller LR for fine-tuning
            label_smoothing = 0.1
            use_mixup  = True
            mixup_alpha = 0.2
            use_class_weights = False                                # set True if classes are imbalanced
            seed       = 42
        return Args()
    else:
        import argparse
        p = argparse.ArgumentParser(description="Fine-tune car model classifier (EfficientNet family)")
        p.add_argument('--data_dir', type=str, required=True)
        p.add_argument('--out_dir', type=str, default=r"D:\goo_honda_scraper")
        p.add_argument('--base_model', type=str, default='efficientnet_b0', choices=[
            'efficientnet_b0','efficientnet_b2'
        ])
        p.add_argument('--epochs', type=int, default=10)
        p.add_argument('--batch_size', type=int, default=24)
        p.add_argument('--lr', type=float, default=3e-4)
        p.add_argument('--label_smoothing', type=float, default=0.1)
        p.add_argument('--use_mixup', action='store_true')
        p.add_argument('--mixup_alpha', type=float, default=0.2)
        p.add_argument('--use_class_weights', action='store_true')
        p.add_argument('--seed', type=int, default=42)
        return p.parse_args()

# Data helpers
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
    # class folders
    classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    # collect listing folders per class (each listing contains multiple images)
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
            train_listings.append((c, imgs)); val_listings.remove((c, imgs)); train_classes.add(c)
    for c, imgs in test_listings[:]:
        if c not in train_classes:
            train_listings.append((c, imgs)); test_listings.remove((c, imgs)); train_classes.add(c)

    def flatten(pairs):
        out = []
        for c, imgs in pairs:
            for p in imgs:
                out.append( (p, c) )
        return out

    return (
        classes, class_to_idx,
        flatten(train_listings),
        flatten(val_listings),
        flatten(test_listings)
    )

def load_or_create_test_list(out_dir: Path, data_dir: Path, test_images):
    # If an existing test split exists (created by train.py), reuse it for comparability.
    test_file = out_dir / "test_images.txt"
    if test_file.exists():
        pairs = []
        classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
        class_to_idx = {c: i for i, c in enumerate(classes)}
        with open(test_file, "r", encoding="utf-8") as f:
            for line in f:
                rel = line.strip()
                if not rel: continue
                full = data_dir / rel
                cls_name = rel.split("/")[0]
                y = class_to_idx[cls_name]
                pairs.append((str(full), y))
        return pairs, True
    else:
        # Create it from given list and save for future
        with open(test_file, "w", encoding="utf-8") as f:
            for p, _ in test_images:
                rel = Path(p).relative_to(data_dir).as_posix()
                f.write(rel + "\n")
        return test_images, False

# MixUp
def mixup(x, y, alpha=0.2):
    if alpha <= 0:
        return x, y, None
    lam = np.random.beta(alpha, alpha)
    bs = x.size(0)
    index = torch.randperm(bs, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, (y_a, y_b), lam

# Train loop (fine-tune)
def train_loop(model, train_loader, val_loader, device, epochs, out_dir: Path, lr=3e-4,
               label_smoothing=0.1, use_mixup=True, mixup_alpha=0.2, class_weights=None):
    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = 0.0
    best_state = None

    best_path = out_dir / "best_model.pt"
    last_path = out_dir / "last_model.pt"
    ckpt_path = out_dir / "checkpoint_last.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        steps = len(train_loader)
        print(f"\n[Epoch {epoch}] Fine-tuning... steps: {steps}")

        for step, (imgs, labels) in enumerate(train_loader, 1):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if use_mixup:
                imgs, (ya, yb), lam = mixup(imgs, labels, alpha=mixup_alpha)
                out  = model(imgs)
                loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb)
                preds = out.argmax(1)
                # approximate acc by comparing to ya (not exact but fine for logging)
                correct += (preds == ya).sum().item()
                total += ya.size(0)
            else:
                out  = model(imgs)
                loss = criterion(out, labels)
                preds = out.argmax(1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

            loss.backward()
            optimizer.step()

            run_loss += loss.item() * imgs.size(0)

            if step % 50 == 0 or step == 1 or step == steps:
                print(f"  - batch {step}/{steps}")

        train_loss = run_loss / max(total, 1)
        train_acc  = correct / max(total, 1)

        # --- val ---
        model.eval()
        val_run_loss, v_correct, v_total = 0.0, 0, 0
        steps_val = len(val_loader)
        print(f"[Epoch {epoch}] Validating... steps: {steps_val}")
        with torch.no_grad():
            for step, (imgs, labels) in enumerate(val_loader, 1):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                out = model(imgs)
                loss = criterion(out, labels)  # standard CE on val
                val_run_loss += loss.item() * imgs.size(0)
                preds = out.argmax(1)
                v_correct += (preds == labels).sum().item()
                v_total += labels.size(0)
                if step % 50 == 0 or step == steps_val:
                    print(f"  - val batch {step}/{steps_val}")

        val_loss = val_run_loss / max(v_total, 1)
        val_acc  = v_correct / max(v_total, 1)

        print(f"[Epoch {epoch}/{epochs}] "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # autosaves
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()
            torch.save(best_state, best_path)
            print(f"  • New best! Saved to {best_path}")

        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_acc": best_val_acc,
        }, ckpt_path)
        torch.save(model.state_dict(), last_path)
        print(f"  • Saved {ckpt_path.name} and {last_path.name} to {out_dir}")

        scheduler.step()

    return best_state, best_val_acc

# Main
def main():
    args = get_args()
    data_dir = Path(args.data_dir).resolve()
    OUT_DIR = Path(args.out_dir).resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    assert data_dir.exists(), f"Data dir not found: {data_dir}"
    print(f"Saving artifacts to: {OUT_DIR}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Using device: {device}")

    # Build splits (by listing); reuse test split if present
    classes, class_to_idx, train_images, val_images, test_images = build_splits_by_listing(data_dir, seed=args.seed)
    # Reuse test split if available:
    test_pairs, reused = load_or_create_test_list(OUT_DIR, data_dir, test_images)
    if reused:
        print("Reused existing test split from test_images.txt")
        # Keep train/val as freshly built; test is fixed for comparability
        test_images = test_pairs

    print(f"Train images: {len(train_images)}  | Val images: {len(val_images)}  | Test images: {len(test_images)}")

    # Optional: class weights (from training set)
    class_weights = None
    if args.use_class_weights:
        counts = Counter([y for _, y in train_images])
        weights = [1.0 / max(counts[i], 1) for i in range(len(classes))]
        # normalize for stability
        s = sum(weights); weights = [w * len(classes) / s for w in weights]
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
        print("Using class weights.")

    # Transforms (increase resolution to 256)
    train_tf = T.Compose([
        T.RandomResizedCrop(256),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = T.Compose([
        T.Resize(288),
        T.CenterCrop(256),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Datasets / Loaders (Spyder + Windows -> num_workers=0)
    train_ds = ImageDataset(train_images, transform=train_tf)
    val_ds   = ImageDataset(val_images,   transform=eval_tf)

    # Optional: balanced sampling (alternative to class weights)
    if args.use_class_weights:
        # With class_weights we keep normal shuffling; sampler is not required.
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    else:
        # Normal shuffling
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Model: EfficientNet-B0 by default (to load previous best_model.pt)
    if args.base_model.lower() == "efficientnet_b2":
        try:
            weights = models.EfficientNet_B2_Weights.DEFAULT
            model = models.efficientnet_b2(weights=weights)
        except AttributeError:
            model = models.efficientnet_b2(pretrained=True)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, len(classes))
        model = model.to(device)

        # If switching architecture, we won't load old weights (shapes differ)
        prev = Path(args.out_dir) / "best_model.pt"
        if prev.exists():
            print("Note: base_model changed to B2; skipping load of previous B0 weights.")
    else:
        try:
            weights = models.EfficientNet_B0_Weights.DEFAULT
            model = models.efficientnet_b0(weights=weights)
        except AttributeError:
            model = models.efficientnet_b0(pretrained=True)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, len(classes))
        model = model.to(device)

        # Load previous best weights if exist (resume)
        prev = Path(args.out_dir) / "best_model.pt"
        if prev.exists():
            print(f"Loading previous weights from {prev}")
            model.load_state_dict(torch.load(prev, map_location="cpu"))

    # Unfreeze entire backbone for fine-tuning
    for p in model.parameters():
        p.requires_grad = True

    # Optional: sanity batch
    try:
        xi, yi = next(iter(train_loader))
        print(f"Sanity check: loaded batch {tuple(xi.shape)}")
    except Exception as e:
        print("Sanity check failed while loading first batch:", e)

    # Fine-tune
    best_state, best_val_acc = train_loop(
        model, train_loader, val_loader, device,
        epochs=args.epochs, out_dir=OUT_DIR, lr=args.lr,
        label_smoothing=args.label_smoothing,
        use_mixup=args.use_mixup, mixup_alpha=args.mixup_alpha,
        class_weights=class_weights
    )

    # Save final best and exports
    if best_state is not None:
        model.load_state_dict(best_state)
    best_path = Path(args.out_dir) / "best_model.pt"
    torch.save(model.state_dict(), best_path)
    print(f"Best model saved to {best_path} (Val Acc = {best_val_acc:.4f})")

    # Export ONNX for deployment
    model.eval()
    dummy = torch.randn(1, 3, 256, 256, device=device)
    onnx_path = Path(args.out_dir) / "model_finetuned.onnx"
    torch.onnx.export(
        model, dummy, onnx_path,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=13
    )
    print(f"Exported fine-tuned model to {onnx_path}")

if __name__ == "__main__":
    main()
