# tester_onnx.py — classify image(s) with ONNX Runtime (GPU if available)
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

# Try GPU first; onnxruntime-gpu must be installed
try:
    import onnxruntime as ort
    GPU_PROVIDERS = ["CUDAExecutionProvider"]
except Exception:
    import onnxruntime as ort
    GPU_PROVIDERS = []

# CONFIG (edit here or pass via Spyder) 
DATA_DIR   = Path(r"")    # class folders
MODEL_PATH = Path(r"")  # your exported ONNX
IMAGE_PATH = Path(r"")                    # file, folder, or glob via pathlib
INPUT_SIZE = 256  # 256 for finetuned, 224 for baseline
TOPK       = 5
OUT_TXT    = Path(r"")

def list_images(p: Path):
    if p.is_file():
        return [p]
    elif p.is_dir():
        imgs = []
        for ext in ("*.jpg","*.jpeg","*.png","*.bmp","*.webp"):
            imgs.extend(p.rglob(ext))
        return imgs
    else:
        # treat as literal path; if you want globs, adjust here
        return [p] if p.exists() else []

def preprocess(pil_img, size=256):
    # match training: Resize(size+32) -> CenterCrop(size) -> Normalize
    resize_to = size + 32
    img = pil_img.convert("RGB").resize((resize_to, resize_to), Image.BILINEAR)
    # center crop
    left = (resize_to - size) // 2
    top  = (resize_to - size) // 2
    img = img.crop((left, top, left + size, top + size))
    x = np.asarray(img).astype("float32") / 255.0  # HWC, [0,1]
    # normalize
    mean = np.array([0.485, 0.456, 0.406], dtype="float32")
    std  = np.array([0.229, 0.224, 0.225], dtype="float32")
    x = (x - mean) / std
    # to NCHW
    x = np.transpose(x, (0,1,2))  # HWC
    x = np.transpose(x, (2,0,1))  # CHW
    x = np.expand_dims(x, 0)      # NCHW
    return x

def softmax(z, axis=1):
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)

def main():
    # classes in the training order
    classes = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])
    num_classes = len(classes)

    # pick providers
    providers = GPU_PROVIDERS + ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(MODEL_PATH), providers=providers)
    print("ONNX providers:", sess.get_providers())

    # discover input/output names
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    print("Input name:", in_name, "| Output name:", out_name)

    images = list_images(IMAGE_PATH)
    if not images:
        print(f"No images found: {IMAGE_PATH}")
        return

    with open(OUT_TXT, "w", encoding="utf-8") as f:
        for img_path in images:
            try:
                pil = Image.open(img_path)
                x = preprocess(pil, size=INPUT_SIZE)
                y = sess.run([out_name], {in_name: x})[0]  # (1, C)
                probs = softmax(y, axis=1)[0]
                top_idx = np.argsort(-probs)[:min(TOPK, num_classes)]
                print(f"\nImage: {img_path}")
                f.write(f"Image: {img_path}\n")
                print(f"Top-1: {classes[top_idx[0]]} ({probs[top_idx[0]]*100:.2f}%)")
                f.write(f"Top-1: {classes[top_idx[0]]} ({probs[top_idx[0]]*100:.2f}%)\n")
                print("Top-5:")
                f.write("Top-5:\n")
                for i in top_idx:
                    print(f"  - {classes[i]} ({probs[i]*100:.2f}%)")
                    f.write(f"  - {classes[i]}\t{probs[i]:.6f}\n")
                f.write("\n")
            except Exception as e:
                print(f"Failed on {img_path}: {e}")

    print(f"\nSaved predictions to {OUT_TXT}")

if __name__ == "__main__":
    main()
