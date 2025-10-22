# evaluate.py — evaluate best_model.pt on the saved test split
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

def get_args():
    running_in_spyder = hasattr(sys, "ps1") or ("spyder" in sys.modules)
    if running_in_spyder:
        class Args:
            data_dir = r"D:\goo_honda_scraper\exteriors_by_model"   # dataset root
            model_path = r"D:\goo_honda_scraper\best_model.pt"      # trained weights
            test_list = r"D:\goo_honda_scraper\test_images.txt"     # saved by train.py
            batch_size = 64
        return Args()
    else:
        import argparse
        p = argparse.ArgumentParser()
        p.add_argument("--data_dir", required=True)
        p.add_argument("--model_path", default="best_model.pt")
        p.add_argument("--test_list", default="test_images.txt")
        p.add_argument("--batch_size", type=int, default=64)
        return p.parse_args()

class ImageDataset(Dataset):
    def __init__(self, image_label_pairs, transform=None):
        self.data = image_label_pairs
        self.transform = transform
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        p, y = self.data[idx]
        img = Image.open(p).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, y

def load_test_list(test_list_path: Path, data_dir: Path, class_to_idx: dict):
    pairs = []
    with open(test_list_path, "r", encoding="utf-8") as f:
        for line in f:
            rel = line.strip()
            if not rel: continue
            full = data_dir / rel
            cls_name = rel.split("/")[0]
            y = class_to_idx[cls_name]
            pairs.append((str(full), y))
    return pairs

def plot_confusion_matrix(cm, classes, out_path: Path):
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=classes, yticklabels=classes,
           ylabel='True label', xlabel='Predicted label',
           title='Confusion Matrix')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def main():
    args = get_args()
    data_dir = Path(args.data_dir)
    model_path = Path(args.model_path)
    test_list_path = Path(args.test_list)

    assert data_dir.exists(), data_dir
    assert model_path.exists(), model_path
    assert test_list_path.exists(), test_list_path

    # class order must match training (sorted dir names)
    classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    num_classes = len(classes)

    # build test set from saved list
    test_pairs = load_test_list(test_list_path, data_dir, class_to_idx)
    print(f"Test images: {len(test_pairs)}")

    tf = T.Compose([
        T.Resize(256), T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = ImageDataset(test_pairs, transform=tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # model
    try:
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
    except AttributeError:
        model = models.efficientnet_b0(pretrained=False)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    # eval
    all_preds, all_labels = [], []
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            preds = out.argmax(1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y.cpu().tolist())
            correct += (preds == y).sum().item()
            total += y.size(0)
    acc = correct / max(total, 1)
    print(f"Test Accuracy: {acc*100:.2f}%  ({correct}/{total})")

    # reports
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    print("\nClassification report:")
    print(classification_report(all_labels, all_preds, target_names=classes, digits=4))

    # save confusion matrix image
    out_cm = Path(r"D:\goo_honda_scraper") / "confusion_matrix.png"
    plot_confusion_matrix(cm, classes, out_cm)
    print(f"Confusion matrix saved to {out_cm.resolve()}")

if __name__ == "__main__":
    main()