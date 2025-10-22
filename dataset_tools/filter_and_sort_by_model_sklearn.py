import os, re, shutil, warnings
from pathlib import Path
from typing import List, Dict
import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore", category=UserWarning)

#  CONFIG: set your paths here 
DATASET_DIR = r"D:\goo_honda_scraper\goo_honda_dataset"
REFS_DIR     = r"D:\goo_honda_scraper\refs"
OUT_DIR      = r"D:\goo_honda_scraper\exteriors_by_model"
EXTERIOR_THRESHOLD = 0.50   # exterior probability (0..1)
SIM_THRESHOLD      = 0.25   # min cosine sim to accept a model; else goes to "unknown"

# deps
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

# IO
def list_images(root: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [p for p in root.rglob("*") if p.suffix.lower() in exts]

def safe_model_name(name: str) -> str:
    return re.sub(r"[\\/:*?\"<>|]", "_", name).strip()

# Embeddings
class ResNet50Embedder(nn.Module):
    def __init__(self):
        super().__init__()
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.backbone = nn.Sequential(*list(m.children())[:-1])
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.tf = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])

    @torch.no_grad()
    def embed_path(self, p: Path) -> np.ndarray:
        img = Image.open(p).convert("RGB")
        x = self.tf(img).unsqueeze(0)
        feat = self.backbone(x).squeeze().numpy()  # (2048,)
        return feat

# Logic
def compute_centroids(model_to_feats: Dict[str, List[np.ndarray]]) -> Dict[str, np.ndarray]:
    cents = {}
    for model, feats in model_to_feats.items():
        if len(feats) == 0:
            continue
        mat = np.stack(feats, axis=0)
        cent = mat.mean(axis=0)
        cent = cent / (np.linalg.norm(cent) + 1e-8)
        cents[model] = cent
    return cents

def main():
    dataset = Path(DATASET_DIR).resolve()
    refs = Path(REFS_DIR).resolve()
    out_root = Path(OUT_DIR).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    unknown_dir = out_root / "unknown"
    unknown_dir.mkdir(exist_ok=True)

    print(f"Dataset: {dataset}")
    print(f"Refs:    {refs}")
    print(f"Out:     {out_root}")

    if not dataset.exists():
        raise RuntimeError(f"Dataset path not found: {dataset}")
    if not refs.exists():
        raise RuntimeError(f"Refs path not found: {refs}")

    # 1) Load reference embeddings
    embedder = ResNet50Embedder()
    X_ext, X_non = [], []
    model_to_feats = {}
    class_names = []

    # Read refs
    has_non = False
    for child in sorted(p for p in refs.iterdir() if p.is_dir()):
        name = child.name
        imgs = list_images(child)
        if name.lower() == "non_exterior":
            has_non = True
            print(f"Loading non_exterior ({len(imgs)} imgs)")
            for p in imgs:
                try:
                    X_non.append(embedder.embed_path(p))
                except Exception:
                    pass
            continue

        class_names.append(name)
        feats = []
        print(f"Loading model '{name}' ({len(imgs)} imgs)")
        for p in imgs:
            try:
                f = embedder.embed_path(p)
                feats.append(f)
                X_ext.append(f)
            except Exception:
                pass
        model_to_feats[name] = feats

    if len(X_ext) == 0:
        raise RuntimeError("No reference exterior images found under refs/*.")
    if not has_non or len(X_non) == 0:
        raise RuntimeError("Please provide refs/non_exterior with ~20 negatives.")

    # 2) Train tiny exterior vs non classifier (logreg on L2-normed feats)
    from sklearn.utils import shuffle as skshuffle
    X = np.vstack([X_ext, X_non])
    y = np.array([1]*len(X_ext) + [0]*len(X_non))
    X, y = skshuffle(X, y, random_state=42)
    Xn = normalize(X)
    clf = LogisticRegression(max_iter=200, n_jobs=1)
    clf.fit(Xn, y)
    print("Exterior classifier trained.")

    # 3) Build model centroids (for routing exterior shots)
    centroids = compute_centroids(model_to_feats)
    if not centroids:
        raise RuntimeError("No model centroids computed — check refs/* directories.")

    # 4) Process dataset images
    all_imgs = list_images(dataset)
    print(f"Scanning dataset images: {len(all_imgs)}")

    def copy_to(dst_dir: Path, src: Path):
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        i = 1
        while dst.exists():
            stem, suf = dst.stem, dst.suffix
            dst = dst_dir / f"{stem}_{i}{suf}"
            i += 1
        try:
            shutil.copy2(src, dst)
        except Exception:
            pass

    for i, img_path in enumerate(all_imgs, 1):
        try:
            feat = embedder.embed_path(img_path)
        except Exception:
            continue
        feat_n = feat / (np.linalg.norm(feat) + 1e-8)

        # exterior?
        prob_ext = clf.predict_proba(feat_n.reshape(1, -1))[0, 1]
        if prob_ext < EXTERIOR_THRESHOLD:
            continue  # drop non-exterior

        # choose model by cosine to centroids
        best_name, best_sim = None, -1.0
        for name, c in centroids.items():
            sim = float(np.dot(feat_n, c))
            if sim > best_sim:
                best_sim, best_name = sim, name

        if best_sim >= SIM_THRESHOLD:
            copy_to(out_root / safe_model_name(best_name), img_path)
        else:
            copy_to(unknown_dir, img_path)

        if i % 200 == 0:
            print(f"...{i} images processed")

    print("Done.")

if __name__ == "__main__":
    main()
