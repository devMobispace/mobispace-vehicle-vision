# vehicle_model_classifier_v1.py  (drop-in)
# Model+Year via ONNX (multitask head) + robust paint color prediction

import os
import cv2
import math
import numpy as np
import onnxruntime as ort
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor

# CONFIG
IMG_PATH = r""     # change when showing people
ONNX_PATH = r""

MODEL_CLASSES = [
    "ホンダ アコード","ホンダ オデッセイ","ホンダ シビック","ホンダ シビック　タイプＲ","ホンダ ステップワゴン",
    "ホンダ ステップワゴンスパーダ","ホンダ フィット","ホンダ フィットハイブリッド","ホンダ フリード",
    "ホンダ フリードハイブリッド","ホンダ ヴェゼル","ホンダ Ｎ－ＢＯＶ",  # placeholder to keep order if needed
]
# use your actual list (18 names) in the exact training order:
MODEL_CLASSES = [
    "ホンダ アコード","ホンダ オデッセイ","ホンダ シビック","ホンダ シビック　タイプＲ","ホンダ ステップワゴン",
    "ホンダ ステップワゴンスパーダ","ホンダ フィット","ホンダ フィットハイブリッド","ホンダ フリード",
    "ホンダ フリードハイブリッド","ホンダ ヴェゼル","ホンダ Ｎ－ＢＯＸ","ホンダ Ｎ－ＢＯＸカスタム",
    "ホンダ Ｎ－ＯＮＥ","ホンダ Ｎ－ＶＡＮ","ホンダ Ｎ－ＷＧＮ","ホンダ Ｎ－ＷＧＮカスタム","ホンダ Ｓ６６０"
]

YEAR_BUCKETS_3 = ["≤2019","2020-2022","2023+"]      # adjust if your ONNX is 5-bucket; script handles both
YEAR_BUCKETS_5 = ["≤2016","2017-2019","2020-2022","2023-2024","2025+"]

INPUT_SIZE = 256  # must match training

def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / (e.sum() + 1e-12)

def load_onnx_session(model_path: str):
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    sess = ort.InferenceSession(model_path, providers=providers)
    print("Providers:", sess.get_providers())
    in_names  = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]
    print(f"Inputs: {', '.join(in_names)} | Outputs: {', '.join(out_names)}")
    return sess, in_names, out_names

#- COLOR HELPERS-

def gray_world_white_balance(img_bgr: np.ndarray) -> np.ndarray:
    # simple color constancy normalization
    img = img_bgr.astype(np.float32)
    mean_b, mean_g, mean_r = img.reshape(-1,3).mean(axis=0)
    gray = (mean_b + mean_g + mean_r) / 3.0 + 1e-6
    gain = np.array([gray/mean_b, gray/mean_g, gray/mean_r], dtype=np.float32)
    img *= gain
    return np.clip(img, 0, 255).astype(np.uint8)

def largest_car_mask(img_bgr: np.ndarray, device: str = "cuda") -> np.ndarray:
    """
    Use Mask R-CNN to get the largest 'car' (or 'truck'/'bus') mask.
    Returns a boolean mask; if nothing is found, returns a full-image mask.
    """
    model = maskrcnn_resnet50_fpn(weights="DEFAULT").to(device).eval()
    with torch.no_grad():
        inp = to_tensor(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).to(device)
        pred = model([inp])[0]

    labels = pred["labels"].detach().cpu().numpy()
    scores = pred["scores"].detach().cpu().numpy()
    masks  = pred["masks"].detach().cpu().numpy()  # (N,1,H,W), float [0..1]

    # COCO: 3=car, 8=truck, 6=bus
    keep_ids = np.where(
        (labels==3) | (labels==8) | (labels==6)
    )[0]

    best_area, best_mask = 0, None
    for i in keep_ids:
        if scores[i] < 0.60:
            continue
        m = (masks[i,0] > 0.5).astype(np.uint8)
        area = int(m.sum())
        if area > best_area:
            best_area, best_mask = area, m

    if best_mask is None:
        return np.ones(img_bgr.shape[:2], dtype=np.uint8)  # fallback: whole image

    # slight dilation to include paint borders
    kernel = np.ones((7,7), np.uint8)
    best_mask = cv2.dilate(best_mask, kernel, iterations=1)
    return best_mask

def estimate_paint_color(img_bgr: np.ndarray) -> tuple[str, tuple[int,int,int], str]:
    """
    Robust paint classification:
      1) segment car, 2) white-balance, 3) HSV heuristics + dominant hue voting.
    Returns (name, (R,G,B), hex).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # 1) mask the car
    car_mask = largest_car_mask(img_bgr, device=device)

    # 2) white balance for color constancy
    wb = gray_world_white_balance(img_bgr)

    # 3) crop masked pixels
    masked = cv2.bitwise_and(wb, wb, mask=car_mask)
    hsv = cv2.cvtColor(masked, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    H = H.astype(np.float32)*2.0            # cv2 hue scale (0..180) -> degrees
    S = (S.astype(np.float32)/255.0)
    V = (V.astype(np.float32)/255.0)

    # keep only car pixels (mask) and not super dark/bright artifacts
    valid = (car_mask>0) & (V>0.12)
    h = H[valid]; s = S[valid]; v = V[valid]
    bgr = masked[valid]

    if bgr.size == 0:
        # fallback: average
        b,g,r = masked.reshape(-1,3).mean(axis=0).tolist()
        rgb = (int(r),int(g),int(b))
        return "Unknown", rgb, "#{:02x}{:02x}{:02x}".format(*rgb)

    # white / silver-gray / black shortcuts
    frac_lowS = (s<0.18).mean() if s.size else 0.0
    frac_very_dark = (v<0.18).mean()
    frac_whitey = ((s<0.18) & (v>0.70)).mean()

    if frac_very_dark > 0.35:
        name = "Black"
        sample = np.median(bgr[v<0.18], axis=0).astype(int)
        rgb = (int(sample[2]), int(sample[1]), int(sample[0]))
        return name, rgb, "#{:02x}{:02x}{:02x}".format(*rgb)

    if frac_whitey > 0.35:
        name = "White"
        sample = np.median(bgr[(s<0.18)&(v>0.70)], axis=0).astype(int)
        rgb = (int(sample[2]), int(sample[1]), int(sample[0]))
        return name, rgb, "#{:02x}{:02x}{:02x}".format(*rgb)

    if frac_lowS > 0.35:
        # fairly desaturated but not dark -> silver/gray
        # choose Silver if v>0.55 else Gray
        if (v[s<0.18].mean() if (s<0.18).any() else v.mean()) > 0.55:
            name = "Silver"
        else:
            name = "Gray"
        sample = np.median(bgr[s<0.18], axis=0).astype(int)
        rgb = (int(sample[2]), int(sample[1]), int(sample[0]))
        return name, rgb, "#{:02x}{:02x}{:02x}".format(*rgb)

    # colored paints -> hue voting on pixels with decent saturation
    mask_color = (s>0.20) & (v>0.20)
    if mask_color.sum() < 50:
        # not enough colored pixels; fall back to gray/white heuristic
        avg_v = v.mean()
        name = "Gray" if avg_v<0.7 else "White"
        sample = np.median(bgr, axis=0).astype(int)
        rgb = (int(sample[2]), int(sample[1]), int(sample[0]))
        return name, rgb, "#{:02x}{:02x}{:02x}".format(*rgb)

    h_deg = h[mask_color]
    bgr_c = bgr[mask_color]

    # bins in degrees
    bins = {
        "Red":      lambda x: (x<=15) | (x>=345),
        "Orange":   lambda x: (x>15) & (x<=35),
        "Yellow":   lambda x: (x>35) & (x<=55),
        "Green":    lambda x: (x>55) & (x<=95),
        "Cyan":     lambda x: (x>95) & (x<=110),
        "Blue":     lambda x: (x>110) & (x<=145),
        "Purple":   lambda x: (x>145) & (x<=170),
        "Magenta":  lambda x: (x>170) & (x<345),  # catch-all warm/pink tones
    }
    counts = {k: int(bins[k](h_deg).sum()) for k in bins}
    best = max(counts.items(), key=lambda kv: kv[1])[0]
    # representative sample:
    sel = bins[best](h_deg)
    if sel.sum() == 0:
        sample = np.median(bgr_c, axis=0).astype(int)
    else:
        sample = np.median(bgr_c[sel], axis=0).astype(int)
    rgb = (int(sample[2]), int(sample[1]), int(sample[0]))
    return best, rgb, "#{:02x}{:02x}{:02x}".format(*rgb)

#- INFERENCE--

def preprocess_for_onnx(img_bgr: np.ndarray, size=INPUT_SIZE):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(round(h*scale)), int(round(w*scale))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    pad = np.zeros((size, size, 3), dtype=np.uint8)
    pad[:nh, :nw] = img
    # normalize like training
    x = pad.astype(np.float32)/255.0
    mean = np.array([0.485,0.456,0.406], dtype=np.float32)
    std  = np.array([0.229,0.224,0.225], dtype=np.float32)
    x = (x-mean)/std
    x = np.transpose(x, (2,0,1))[None, ...]   # (1,3,H,W)
    return x

def topk(probs, labels, k=5):
    idx = np.argsort(-probs)[:k]
    return [(labels[i], float(probs[i]*100)) for i in idx]

def main():
    # Load ONNX multitask
    sess, in_names, out_names = load_onnx_session(ONNX_PATH)
    # Load image
    img = cv2.imread(IMG_PATH)
    assert img is not None, f"Cannot read {IMG_PATH}"
    x = preprocess_for_onnx(img, INPUT_SIZE)
    ort_inputs = {in_names[0]: x}

    outs = sess.run(out_names, ort_inputs)
    # outputs order: [output_model, output_year] (as in your training)
    if len(outs) == 2:
        logits_model, logits_year = outs
    else:
        # try to guess order
        if "model" in out_names[0]:
            logits_model, logits_year = outs[0], outs[1]
        else:
            logits_model, logits_year = outs[1], outs[0]

    pm = softmax(logits_model[0])
    py = softmax(logits_year[0])

    # work with either 3 or 5 year buckets
    year_labels = YEAR_BUCKETS_3 if py.shape[-1] == 3 else YEAR_BUCKETS_5

    print(f"\nImage: {IMG_PATH}")
    m_top5 = topk(pm, MODEL_CLASSES, 5)
    y_top5 = topk(py, year_labels, 5)

    print(f"Top-1 Model: {m_top5[0][0]} ({m_top5[0][1]:.2f}%)")
    print("Top-5 Model:")
    for n, p in m_top5:
        print(f"  - {n} ({p:.2f}%)")

    print(f"Top-1 Year:  {y_top5[0][0]} ({y_top5[0][1]:.2f}%)")
    print("Top-5 Year:")
    for n, p in y_top5:
        print(f"  - {n} ({p:.2f}%)")

    # Color (robust)
    name, (r,g,b), hx = estimate_paint_color(img)
    print(f"Color: {name}  RGB=({r}, {g}, {b})  HEX={hx}")

if __name__ == "__main__":
    main()
