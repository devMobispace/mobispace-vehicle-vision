# evaluate_multitask_onnx.py
# Evaluate a multi-task ONNX (model head + year head), reading labels from a run folder.
# Spyder/Windows friendly, CUDA if available.

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import numpy as np
from pathlib import Path
from PIL import Image
import onnxruntime as ort
import torch
import torchvision.transforms as T
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# --- Add this near the top of evaluate.py (after imports) ---
import matplotlib
from matplotlib import font_manager

# Try common JP-capable fonts on Windows, fall back if missing
preferred_fonts = ["Meiryo", "Yu Gothic", "MS Gothic", "MS Mincho", "Noto Sans CJK JP"]
for f in preferred_fonts:
    try:
        if font_manager.findfont(f, fallback_to_default=False):
            matplotlib.rcParams["font.family"] = f
            break
    except Exception:
        pass

# Ensure minus signs render with Unicode fonts
matplotlib.rcParams["axes.unicode_minus"] = False

def get_args():
    running_in_spyder = hasattr(sys, "ps1") or ("spyder" in sys.modules)
    if running_in_spyder:
        class Args:
            # POINT THIS at the run you want to evaluate
            run_dir  = r"D:\goo_honda_scraper\multitask_efficientnet_b0_256"
            # Your images root (same one used for training)
            data_dir = r"D:\goo_honda_scraper\exteriors_by_model"
            # The test split text created by the trainer (in the project base)
            test_split = r"D:\goo_honda_scraper\test_images_multitask.txt"
            batch_size = 64
            use_cuda   = True
        return Args()
    else:
        import argparse
        p = argparse.ArgumentParser()
        p.add_argument("--run_dir", required=True, help="Folder that contains model_multitask.onnx + labels files")
        p.add_argument("--data_dir", required=True, help="exteriors_by_model root")
        p.add_argument("--test_split", required=True, help="test_images_multitask.txt")
        p.add_argument("--batch_size", type=int, default=64)
        p.add_argument("--use_cuda", action="store_true")
        return p.parse_args()

def load_labels(run_dir: Path):
    with open(run_dir / "labels_model.txt", "r", encoding="utf-8") as f:
        model_names = [ln.strip() for ln in f if ln.strip()]
    with open(run_dir / "labels_year.txt", "r", encoding="utf-8") as f:
        year_names = [ln.strip() for ln in f if ln.strip()]
    return model_names, year_names

def load_test_paths(test_split_file: Path, data_dir: Path):
    rels = [ln.strip() for ln in open(test_split_file, "r", encoding="utf-8") if ln.strip()]
    return [str((data_dir / r).resolve()) for r in rels]

def softmax(x): 
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def main():
    args = get_args()
    run_dir   = Path(args.run_dir).resolve()
    data_dir  = Path(args.data_dir).resolve()
    test_file = Path(args.test_split).resolve()

    assert run_dir.exists(), f"Run dir not found: {run_dir}"
    assert (run_dir / "model_multitask.onnx").exists(), "model_multitask.onnx missing in run dir"
    assert (run_dir / "labels_model.txt").exists()
    assert (run_dir / "labels_year.txt").exists()
    assert data_dir.exists()
    assert test_file.exists()

    model_labels, year_labels = load_labels(run_dir)
    n_model, n_year = len(model_labels), len(year_labels)

    # ONNXRuntime session
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.use_cuda else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(run_dir / "model_multitask.onnx"), providers=providers)
    in_name  = sess.get_inputs()[0].name
    out_m    = sess.get_outputs()[0].name
    out_y    = sess.get_outputs()[1].name
    print(f"ONNX providers: {sess.get_providers()}")
    print(f"Inputs: {in_name} | Outputs: {out_m}, {out_y}")
    print(f"Classes -> model: {n_model} | year buckets: {n_year}")

    # Transforms (must match training eval)
    tfm = T.Compose([
        T.Resize(288),
        T.CenterCrop(256),
        T.ToTensor(),
        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    # Load test image paths
    test_paths = load_test_paths(test_file, data_dir)
    print(f"Test images: {len(test_paths)}")

    # Helpers
    def load_batch(paths):
        imgs = []
        for p in paths:
            img = Image.open(p).convert("RGB")
            imgs.append(tfm(img).numpy())
        arr = np.stack(imgs, axis=0).astype(np.float32)
        return arr

    # Predict in batches
    preds_m, preds_y, gts_m, gts_y = [], [], [], []
    # We recover ground-truth from folder structure: "<MODEL>_<YYYY>/<listing>/<img>"
    import re
    YEAR_SUFFIX_PAT = re.compile(r"_(19|20)\d{2}$")

    # Build mapping from folder names to indices
    # Model: use labels_model.txt order
    model_to_idx = {name: i for i, name in enumerate(model_labels)}
    # Year: use labels_year.txt order (bucket labels), re-bucket year by trainer bucketing
    # We need the same bucketer used during training to map raw year->bucket idx; derive from labels text:
    # The labels are in fixed order used at train time, so we’ll parse crude rules from their text.
    def guess_year_bucket_idx(year: int):
        # Try to map using common label styles: "≤2016", "2016-2020", "2021"
        for i, lab in enumerate(year_labels):
            if lab.startswith("≤"):
                try:
                    up = int(lab[1:])
                    if year <= up: return i
                except: pass
            elif "-" in lab:
                a,b = lab.split("-")
                try:
                    if int(a) <= year <= int(b): return i
                except: pass
            else:
                # single year or "2021+"
                try:
                    if lab.endswith("+"):
                        if year >= int(lab[:-1]): return i
                    elif year == int(lab):
                        return i
                except: pass
        # fallback: last bucket
        return len(year_labels)-1

    # walk test set and compute GTs from path
    for p in test_paths:
        pp = Path(p)
        model_year = pp.parent.parent.name  # "<MODEL>_<YYYY>"
        m = YEAR_SUFFIX_PAT.search(model_year)
        assert m, f"Folder name must end with _YYYY: {model_year}"
        year = int(m.group(0)[1:])
        model_name = model_year[:m.start()]

        gts_m.append(model_to_idx[model_name])
        gts_y.append(guess_year_bucket_idx(year))

    # Run inference
    B = args.batch_size
    for i in range(0, len(test_paths), B):
        batch_paths = test_paths[i:i+B]
        x = load_batch(batch_paths)
        outs = sess.run([out_m, out_y], {in_name: x})
        pm, py = softmax(outs[0]), softmax(outs[1])
        preds_m.extend(pm.argmax(1).tolist())
        preds_y.extend(py.argmax(1).tolist())

    # Metrics
    acc_m = accuracy_score(gts_m, preds_m)
    acc_y = accuracy_score(gts_y, preds_y)
    mean_acc = 0.5*(acc_m+acc_y)
    print(f"\nAccuracy -> Model: {acc_m*100:.2f}% | Year: {acc_y*100:.2f}% | Mean: {mean_acc*100:.2f}%")

    # Reports (be tolerant if some classes absent)
    def safe_report(y_true, y_pred, names, title):
        uniq = sorted(set(y_true) | set(y_pred))
        used_names = [names[i] for i in uniq]
        print(f"\n{title} (only classes seen):")
        print(classification_report(y_true, y_pred, labels=uniq, target_names=used_names, digits=4))
        cm = confusion_matrix(y_true, y_pred, labels=uniq)
        return cm, used_names

    cm_m, names_m = safe_report(gts_m, preds_m, model_labels, "Model head")
    cm_y, names_y = safe_report(gts_y, preds_y, year_labels,  "Year head")

    # Save confusion matrices to the run folder
    def plot_cm(cm, labels, out_png):
        fig, ax = plt.subplots(figsize=(max(8, 0.5*len(labels)), max(6, 0.5*len(labels))))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        fig.colorbar(im, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(out_png, dpi=200)
        plt.close(fig)
        print(f"Saved: {out_png}")

    plot_cm(cm_m, names_m, run_dir / "confusion_model.png")
    plot_cm(cm_y, names_y, run_dir / "confusion_year.png")

if __name__ == "__main__":
    main()
