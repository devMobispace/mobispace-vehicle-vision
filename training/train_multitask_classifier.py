# train_multitask_classifier.py
# Multi-task: Model (class) + Year "generation buckets"
# Spyder + Windows + CUDA friendly; listing-level split; ONNX export with two outputs

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # avoid OpenMP clash on Windows
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import re
import random
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import CosineAnnealingLR

# defaults for spyder
def get_args():
    running_in_spyder = hasattr(sys, "ps1") or ("spyder" in sys.modules)
    if running_in_spyder:
        class Args:
            data_dir   = r"D:\goo_honda_scraper\exteriors_by_model"
            base_dir   = r"D:\goo_honda_scraper"  # global base for outputs
            run_name   = "multitask_efficientnet_b0_256"
            epochs     = 15
            batch_size = 24
            lr         = 3e-4
            label_smoothing = 0.1
            use_mixup  = True
            mixup_alpha = 0.2
            seed       = 42
            # Year buckets (edit these ranges/labels as you like)
            # (start_year_inclusive, end_year_inclusive, label)
            year_buckets = [
                (0,    2016, "≤2016"),
                (2017, 2019, "2017-2019"),
                (2020, 2022, "2020-2022"),
                (2023, 2024, "2023-2024"),
                (2025, 9999, "2025+"),
            ]
            # loss weight for year head (λ)
            year_loss_weight = 1.0
        return Args()
    else:
        import argparse
        p = argparse.ArgumentParser(description="Train multi-task classifier: model + year buckets")
        p.add_argument('--data_dir', type=str, required=True)
        p.add_argument('--base_dir', type=str, default=r"D:\goo_honda_scraper")
        p.add_argument('--run_name', type=str, default="multitask_efficientnet_b0_256")
        p.add_argument('--epochs', type=int, default=15)
        p.add_argument('--batch_size', type=int, default=24)
        p.add_argument('--lr', type=float, default=3e-4)
        p.add_argument('--label_smoothing', type=float, default=0.1)
        p.add_argument('--use_mixup', action='store_true')
        p.add_argument('--mixup_alpha', type=float, default=0.2)
        p.add_argument('--seed', type=int, default=42)
        p.add_argument('--year_loss_weight', type=float, default=1.0)
        # year buckets via CLI is cumbersome; edit in code if needed
        return p.parse_args()

# Year bucket helpers
YEAR_SUFFIX_PAT = re.compile(r"_(19|20)\d{2}$")

def strip_year_suffix(model_dir_name: str):
    """Return (model_name_wo_year, year_int or None) from '<MODEL>_<YYYY>'."""
    m = YEAR_SUFFIX_PAT.search(model_dir_name)
    if not m:
        return model_dir_name, None
    year = int(m.group(0)[1:])  # '_2021' -> '2021'
    model_name = model_dir_name[:m.start()]
    return model_name, year

def make_year_bucket_fn(bucket_defs):
    """
    bucket_defs: list of (start_inclusive, end_inclusive, label)
    returns: (fn(year)->(bucket_idx, bucket_label), labels_list)
    """
    ranges = [(a, b, lbl) for (a, b, lbl) in bucket_defs]
    labels = [lbl for (_, _, lbl) in ranges]
    def assign(year: int):
        for i, (a, b, lbl) in enumerate(ranges):
            if a <= year <= b:
                return i, lbl
        # If no match, put into last bucket
        return len(ranges) - 1, ranges[-1][2]
    return assign, labels

# Data
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

def list_images(folder: Path):
    return [str(p) for p in sorted(folder.iterdir()) if p.suffix.lower() in IMG_EXTS]

class MultiTaskDataset(Dataset):
    def __init__(self, items, transform=None):
        """
        items: list of (img_path, model_idx, year_idx)
        """
        self.items = items
        self.transform = transform
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y_model, y_year = self.items[i]
        img = Image.open(p).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, (y_model, y_year)

def build_listing_level_splits(data_dir: Path, year_bucket_fn, year_labels, seed=42):
    """
    data_dir: exteriors_by_model root
      expects subdirs like '<MODEL>_<YYYY>' (e.g., 'ホンダ シビック_2021')
      with child dirs per listing id ('001', '002', ...)
    year_bucket_fn: fn(year:int)->(yb_idx, yb_label)
    year_labels: list of bucket labels in fixed order
    Returns:
      model_class_names: sorted unique model names (no year suffix)
      year_class_names: year_labels (as provided)
      train_items / val_items / test_items: list of (img_path, model_idx, year_idx)
    """
    # Discover (model, year_bucket, listing) groups
    per_listing = []
    model_names_set = set()

    for model_year_dir in sorted([d for d in data_dir.iterdir() if d.is_dir()]):
        model_name, year = strip_year_suffix(model_year_dir.name)
        if year is None:
            # skip entries without year; or put into a fallback bucket if you prefer
            continue
        yb_idx, _ = year_bucket_fn(year)
        model_names_set.add(model_name)

        listing_dirs = [d for d in sorted(model_year_dir.iterdir()) if d.is_dir()]
        for ld in listing_dirs:
            imgs = list_images(ld)
            if imgs:
                per_listing.append( (model_name, yb_idx, imgs) )

    model_class_names = sorted(model_names_set)
    model_to_idx = {m:i for i,m in enumerate(model_class_names)}
    # year classes are fixed order from config
    year_class_names = list(year_labels)

    # Shuffle and split by listing (no leakage)
    random.seed(seed)
    random.shuffle(per_listing)
    total = len(per_listing)
    train_n = int(0.8 * total)
    val_n   = int(0.1 * total)
    train_list = per_listing[:train_n]
    val_list   = per_listing[train_n:train_n+val_n]
    test_list  = per_listing[train_n+val_n:]

    # Ensure every model appears in train (year buckets already global)
    train_models = {m for (m, _, _) in train_list}
    for tup in val_list[:]:
        m, yb, imgs = tup
        if m not in train_models:
            train_list.append(tup); val_list.remove(tup); train_models.add(m)
    for tup in test_list[:]:
        m, yb, imgs = tup
        if m not in train_models:
            train_list.append(tup); test_list.remove(tup); train_models.add(m)

    # Flatten listings -> items
    def flatten(listings):
        items = []
        for m, yb, imgs in listings:
            mi = model_to_idx[m]
            for p in imgs:
                items.append((p, mi, yb))
        return items

    return (
        model_class_names, year_class_names,
        flatten(train_list), flatten(val_list), flatten(test_list)
    )

# Model
class MultiTaskEffNet(nn.Module):
    def __init__(self, backbone: str, n_model: int, n_year: int):
        super().__init__()
        if backbone == "b2":
            try:
                weights = models.EfficientNet_B2_Weights.DEFAULT
                eff = models.efficientnet_b2(weights=weights)
            except AttributeError:
                eff = models.efficientnet_b2(pretrained=True)
        else:
            try:
                weights = models.EfficientNet_B0_Weights.DEFAULT
                eff = models.efficientnet_b0(weights=weights)
            except AttributeError:
                eff = models.efficientnet_b0(pretrained=True)

        in_feat = eff.classifier[1].in_features
        # remove final linear; keep pooled features
        eff.classifier[1] = nn.Identity()
        self.backbone = eff
        self.head_model = nn.Linear(in_feat, n_model)
        self.head_year  = nn.Linear(in_feat, n_year)

    def forward(self, x):
        feat = self.backbone(x)           # [B, C]
        logits_model = self.head_model(feat)
        logits_year  = self.head_year(feat)
        return logits_model, logits_year

# MixUp
def mixup(x, y_model, y_year, alpha=0.2):
    if alpha <= 0:
        return x, y_model, y_year, None
    lam = np.random.beta(alpha, alpha)
    bs = x.size(0)
    idx = torch.randperm(bs, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[idx, :]
    ym_a, ym_b = y_model, y_model[idx]
    yy_a, yy_b = y_year, y_year[idx]
    return mixed_x, (ym_a, ym_b), (yy_a, yy_b), lam

# Train/Eval
def accuracy(logits, y):
    preds = logits.argmax(1)
    return (preds == y).float().mean().item()

def train_one_epoch(model, loader, device, optimizer, criterion_m, criterion_y,
                    use_mixup=False, mixup_alpha=0.2, log_every=50):
    model.train()
    run_loss, m_correct, y_correct, total = 0.0, 0, 0, 0

    for step, (imgs, targets) in enumerate(loader, 1):
        ym, yy = targets
        imgs = imgs.to(device, non_blocking=True)
        ym = ym.to(device, non_blocking=True)
        yy = yy.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_mixup:
            imgs, (ym_a, ym_b), (yy_a, yy_b), lam = mixup(imgs, ym, yy, alpha=mixup_alpha)
            logits_m, logits_y = model(imgs)
            loss_m = lam * criterion_m(logits_m, ym_a) + (1 - lam) * criterion_m(logits_m, ym_b)
            loss_y = lam * criterion_y(logits_y, yy_a) + (1 - lam) * criterion_y(logits_y, yy_b)
            loss = loss_m + loss_y
            # approximate accs vs ym_a / yy_a
            m_correct += (logits_m.argmax(1) == ym_a).sum().item()
            y_correct += (logits_y.argmax(1) == yy_a).sum().item()
            total += ym_a.size(0)
        else:
            logits_m, logits_y = model(imgs)
            loss_m = criterion_m(logits_m, ym)
            loss_y = criterion_y(logits_y, yy)
            loss = loss_m + loss_y
            m_correct += (logits_m.argmax(1) == ym).sum().item()
            y_correct += (logits_y.argmax(1) == yy).sum().item()
            total += ym.size(0)

        loss.backward()
        optimizer.step()

        run_loss += loss.item() * imgs.size(0)

        if step % log_every == 0 or step == 1 or step == len(loader):
            print(f"  - batch {step}/{len(loader)}")

    return (run_loss / max(total, 1),
            m_correct / max(total, 1),
            y_correct / max(total, 1))

@torch.no_grad()
def validate(model, loader, device, criterion_m, criterion_y, log_every=50):
    model.eval()
    run_loss, m_correct, y_correct, total = 0.0, 0, 0, 0
    for step, (imgs, targets) in enumerate(loader, 1):
        ym, yy = targets
        imgs = imgs.to(device, non_blocking=True)
        ym = ym.to(device, non_blocking=True)
        yy = yy.to(device, non_blocking=True)

        logits_m, logits_y = model(imgs)
        loss_m = criterion_m(logits_m, ym)
        loss_y = criterion_y(logits_y, yy)
        loss = loss_m + loss_y

        run_loss += loss.item() * imgs.size(0)
        m_correct += (logits_m.argmax(1) == ym).sum().item()
        y_correct += (logits_y.argmax(1) == yy).sum().item()
        total += ym.size(0)

        if step % log_every == 0 or step == len(loader):
            print(f"  - val batch {step}/{len(loader)}")

    return (run_loss / max(total, 1),
            m_correct / max(total, 1),
            y_correct / max(total, 1))

# Main
def main():
    args = get_args()
    data_dir = Path(args.data_dir).resolve()
    assert data_dir.exists(), f"Data dir not found: {data_dir}"

    BASE_DIR = Path(args.base_dir).resolve()
    OUT_DIR = (BASE_DIR / args.run_name)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Saving artifacts to: {OUT_DIR}")

    # global, shared test split file for comparability
    TEST_SPLIT_FILE = BASE_DIR / "test_images_multitask.txt"

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Using device: {device}")

    # year bucketer
    bucket_fn, year_labels = make_year_bucket_fn(args.year_buckets)

    # Build listing-level splits
    (model_names, year_class_names,
     train_items, val_items, test_items) = build_listing_level_splits(
        data_dir, bucket_fn, year_labels, seed=args.seed
    )

    print(f"Models: {len(model_names)} | Year buckets: {len(year_class_names)}")
    print(f"Train imgs: {len(train_items)} | Val imgs: {len(val_items)} | Test imgs: {len(test_items)}")

    # Save label lists
    with open(OUT_DIR / "labels_model.txt", "w", encoding="utf-8") as f:
        for n in model_names: f.write(n + "\n")
    with open(OUT_DIR / "labels_year.txt", "w", encoding="utf-8") as f:
        for n in year_class_names: f.write(n + "\n")

    # Save or reuse test split file (paths relative to data_dir)
    if not TEST_SPLIT_FILE.exists():
        with open(TEST_SPLIT_FILE, "w", encoding="utf-8") as f:
            for p, _, _ in test_items:
                rel = Path(p).relative_to(data_dir).as_posix()
                f.write(rel + "\n")
        print(f"Saved test split to {TEST_SPLIT_FILE}")
    else:
        print(f"Reusing existing test split: {TEST_SPLIT_FILE}")

    # Transforms (256 crop)
    train_tf = T.Compose([
        T.RandomResizedCrop(256),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.2,0.2,0.2,0.02),
        T.ToTensor(),
        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    eval_tf = T.Compose([
        T.Resize(288),
        T.CenterCrop(256),
        T.ToTensor(),
        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    # Datasets/Loaders (Spyder/Windows: num_workers=0)
    train_ds = MultiTaskDataset(train_items, transform=train_tf)
    val_ds   = MultiTaskDataset(val_items,   transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Sanity batch
    try:
        x0, (ym0, yy0) = next(iter(train_loader))
        print(f"Sanity batch: {tuple(x0.shape)} | labels: model={ym0[0].item()}, year={yy0[0].item()}")
    except Exception as e:
        print("Sanity load failed:", e)

    # Model
    model = MultiTaskEffNet("b0", n_model=len(model_names), n_year=len(year_class_names)).to(device)

    # Losses (label smoothing) and optimizer/scheduler
    ce_model = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    ce_year  = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    # Autosave paths
    best_path = OUT_DIR / "best_model_multitask.pt"
    last_path = OUT_DIR / "last_model_multitask.pt"
    ckpt_path = OUT_DIR / "checkpoint_last.pt"

    best_score = -1.0  # we’ll maximize mean(val_acc_model, val_acc_year)

    # Train
    for epoch in range(1, args.epochs + 1):
        print(f"\n[Epoch {epoch}] Training... steps: {len(train_loader)}")
        train_loss, train_acc_m, train_acc_y = train_one_epoch(
            model, train_loader, device, optimizer,
            ce_model, lambda logits, y: args.year_loss_weight * ce_year(logits, y),
            use_mixup=args.use_mixup, mixup_alpha=args.mixup_alpha
        )

        print(f"[Epoch {epoch}] Validating... steps: {len(val_loader)}")
        val_loss, val_acc_m, val_acc_y = validate(
            model, val_loader, device,
            ce_model, lambda logits, y: args.year_loss_weight * ce_year(logits, y)
        )

        mean_val = 0.5 * (val_acc_m + val_acc_y)
        print(f"[Epoch {epoch}/{args.epochs}] "
              f"Train Loss: {train_loss:.4f}, Train Acc M: {train_acc_m:.4f}, Y: {train_acc_y:.4f} | "
              f"Val Loss: {val_loss:.4f}, Val Acc M: {val_acc_m:.4f}, Y: {val_acc_y:.4f}, Mean: {mean_val:.4f}")

        # Save last + checkpoint
        torch.save(model.state_dict(), last_path)
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_score": best_score
        }, ckpt_path)
        print(f"  • Saved {ckpt_path.name} and {last_path.name} to {OUT_DIR}")

        # Save best on mean metric
        if mean_val > best_score:
            best_score = mean_val
            torch.save(model.state_dict(), best_path)
            print(f"  • New best (mean acc {mean_val:.4f}) -> {best_path}")

        scheduler.step()

    # Export ONNX (two outputs)
    model.eval()
    dummy = torch.randn(1, 3, 256, 256, device=device)
    onnx_path = OUT_DIR / "model_multitask.onnx"
    torch.onnx.export(
        model, dummy, onnx_path,
        input_names=["input"], output_names=["output_model","output_year"],
        dynamic_axes={"input": {0:"batch"}, "output_model": {0:"batch"}, "output_year": {0:"batch"}},
        opset_version=13,
        dynamo=False,   # avoid onnxscript dep
    )
    print(f"Exported ONNX (two heads) to {onnx_path}")

if __name__ == "__main__":
    main()
