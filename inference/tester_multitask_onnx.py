# tester_multitask_onnx.py — run ONNX Runtime on the multitask model (GPU if available)
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

try:
    import onnxruntime as ort
    PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
except Exception:
    import onnxruntime as ort
    PROVIDERS = ["CPUExecutionProvider"]

# === Config ===
RUN_DIR    = Path(r"D:\goo_honda_scraper\multitask_efficientnet_b0_256")
MODEL_ONNX = RUN_DIR / "model_multitask.onnx"
DATA_DIR   = Path(r"D:\goo_honda_scraper\exteriors_by_model")
IMAGE_PATH = Path(r"D:\goo_honda_scraper\test_cars\test_1b.jpg")  # file or folder
INPUT_SIZE = 256
TOPK       = 5
OUT_TXT    = RUN_DIR / "multitask_predictions.txt"
# ============

labels_model = (RUN_DIR / "labels_model.txt").read_text(encoding="utf-8").splitlines()
labels_year  = (RUN_DIR / "labels_year.txt").read_text(encoding="utf-8").splitlines()

def list_images(p: Path):
    if p.is_file():
        return [p]
    imgs = []
    for ext in ("*.jpg","*.jpeg","*.png","*.bmp","*.webp"):
        imgs.extend(p.rglob(ext))
    return imgs

def preprocess(img: Image.Image, size=256):
    resize_to = size + 32
    img = img.convert("RGB").resize((resize_to, resize_to), Image.BILINEAR)
    a = (resize_to - size)//2
    img = img.crop((a, a, a+size, a+size))
    x = np.asarray(img).astype("float32") / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype="float32")
    std  = np.array([0.229, 0.224, 0.225], dtype="float32")
    x = (x - mean) / std
    x = np.transpose(x, (2,0,1))  # CHW
    x = np.expand_dims(x, 0)      # NCHW
    return x

def softmax(z, axis=1):
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)

def main():
    assert MODEL_ONNX.exists(), f"ONNX not found: {MODEL_ONNX}"
    sess = ort.InferenceSession(str(MODEL_ONNX), providers=PROVIDERS)
    in_name = sess.get_inputs()[0].name
    out_m   = sess.get_outputs()[0].name
    out_y   = sess.get_outputs()[1].name
    print("Providers:", sess.get_providers())
    print("Inputs:", in_name, " Outputs:", out_m, out_y)

    paths = list_images(IMAGE_PATH)
    if not paths:
        print(f"No images found at {IMAGE_PATH}")
        return

    with open(OUT_TXT, "w", encoding="utf-8") as f:
        for p in paths:
            try:
                x = preprocess(Image.open(p), INPUT_SIZE)
                y_model, y_year = sess.run([out_m, out_y], {in_name: x})
                pm = softmax(y_model, axis=1)[0]
                py = softmax(y_year,  axis=1)[0]

                m_idx = np.argsort(-pm)[:min(TOPK, len(labels_model))]
                y_idx = np.argsort(-py)[:min(TOPK, len(labels_year))]

                print(f"\nImage: {p}")
                print(f"Model Top-1: {labels_model[m_idx[0]]} ({pm[m_idx[0]]*100:.2f}%)")
                print("Model Top-5:")
                for i in m_idx:
                    print(f"  - {labels_model[i]} ({pm[i]*100:.2f}%)")

                print(f"Year Top-1: {labels_year[y_idx[0]]} ({py[y_idx[0]]*100:.2f}%)")
                print("Year Top-5:")
                for i in y_idx:
                    print(f"  - {labels_year[i]} ({py[i]*100:.2f}%)")

                # write to file
                f.write(f"Image: {p}\n")
                f.write(f"Model Top-1: {labels_model[m_idx[0]]}\t{pm[m_idx[0]]:.6f}\n")
                for i in m_idx:
                    f.write(f"  - {labels_model[i]}\t{pm[i]:.6f}\n")
                f.write(f"Year Top-1: {labels_year[y_idx[0]]}\t{py[y_idx[0]]:.6f}\n")
                for i in y_idx:
                    f.write(f"  - {labels_year[i]}\t{py[i]:.6f}\n\n")
            except Exception as e:
                print(f"Failed on {p}: {e}")

    print(f"\nSaved predictions to {OUT_TXT}")

if __name__ == "__main__":
    main()
