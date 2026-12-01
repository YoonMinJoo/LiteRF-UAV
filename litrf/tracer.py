"""Drone Tracer: burst-level tracing of UAV control/telemetry signals in a spectrogram.

Pipeline
    spectrogram PNG -> grayscale SxS -> row normalisation (removes receiver
    frequency response) -> adaptive threshold -> connected components ->
    bursts (time/frequency extent) -> hop sequence (+ optional UAV model ID).

Usage
    python -m litrf.tracer path/to/spec.png [--model results/litrf/model.pt] [--out out_dir]

Bounding boxes in the source labels are in percent of image size; the tracer
reports bursts in the same units so they can be compared directly.
"""
import argparse, json, os

import numpy as np
from PIL import Image, ImageDraw

SIZE = 256


def load_gray(path, size=SIZE):
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0


def row_normalize_np(x):
    y = x - np.median(x, axis=1, keepdims=True)
    s = max(np.quantile(np.abs(y), 0.99), 1e-3)
    return y / s


def _components(mask):
    """4-connected component labelling (no SciPy dependency)."""
    H, W = mask.shape
    lab = np.zeros((H, W), dtype=np.int32)
    parent = [0]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    nxt = 1
    for i in range(H):
        row = mask[i]
        for j in np.flatnonzero(row):
            up = lab[i - 1, j] if i else 0
            left = lab[i, j - 1] if j else 0
            if up and left:
                a, b = find(up), find(left)
                lab[i, j] = min(a, b)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            elif up or left:
                lab[i, j] = up or left
            else:
                parent.append(nxt); lab[i, j] = nxt; nxt += 1
    roots = np.array([find(k) for k in range(nxt)], dtype=np.int32)
    return roots[lab]


def trace(gray, k_sigma=4.0, min_pixels=8, min_height_pct=3.0, smooth=5, pad_x=1.2, pad_y=1.5):
    """Return bursts as dicts with x,y,width,height in percent (x=time, y=frequency, top-left origin)."""
    z = row_normalize_np(gray)
    if smooth > 1:  # bursts are tall and thin: average along frequency to raise SNR
        k = np.ones(smooth, dtype=np.float32) / smooth
        z = np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, z)
    mad = np.median(np.abs(z - np.median(z))) * 1.4826 + 1e-6
    mask = z > np.median(z) + k_sigma * mad
    lab = _components(mask)
    H, W = gray.shape
    bursts = []
    for k in np.unique(lab):
        if k == 0:
            continue
        ys, xs = np.nonzero(lab == k)
        if len(ys) < min_pixels or 100 * (ys.max() + 1 - ys.min()) / H < min_height_pct:
            continue
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        # pad to match the labelling convention (boxes drawn with a small margin around the burst)
        bx0 = max(0.0, 100 * x0 / W - pad_x); bx1 = min(100.0, 100 * x1 / W + pad_x)
        by0 = max(0.0, 100 * y0 / H - pad_y); by1 = min(100.0, 100 * y1 / H + pad_y)
        bursts.append(dict(x=bx0, y=by0, width=bx1 - bx0, height=by1 - by0, strength=float(z[ys, xs].mean())))
    bursts.sort(key=lambda b: b["x"])
    return bursts


def hop_sequence(bursts):
    """Centre frequency (percent of band, 0=top) of each burst in time order."""
    return [round(b["y"] + b["height"] / 2, 2) for b in bursts]


def iou(a, b):
    ix = max(0, min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"]))
    iy = max(0, min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"]))
    inter = ix * iy
    u = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / u if u > 0 else 0.0


def _center_in(p, g):
    cx, cy = p["x"] + p["width"] / 2, p["y"] + p["height"] / 2
    return g["x"] <= cx <= g["x"] + g["width"] and g["y"] <= cy <= g["y"] + g["height"]


def coverage(pred, gt):
    """Label-granularity-agnostic agreement.

    Some labels box individual bursts, others box a whole hopping band over the
    full time span, so IoU is not meaningful across classes. Instead:
      pred_in  = traced bursts whose centre lies inside any labelled region
      gt_hit   = labelled regions containing at least one traced burst
    """
    pred_in = sum(any(_center_in(p, g) for g in gt) for p in pred)
    gt_hit = sum(any(_center_in(p, g) for p in pred) for g in gt)
    return pred_in, gt_hit


def match(pred, gt, thr=0.3):
    used, tp = set(), 0
    for g in gt:
        best, bj = 0, None
        for j, p in enumerate(pred):
            if j in used:
                continue
            v = iou(p, g)
            if v > best:
                best, bj = v, j
        if bj is not None and best >= thr:
            used.add(bj); tp += 1
    return tp


def classify(gray_path, model_path):
    import torch
    from .model import LiteRFNet
    from .transforms import row_normalize
    ck = torch.load(model_path, map_location="cpu")
    m = LiteRFNet(len(ck["classes"])); m.load_state_dict(ck["state_dict"]); m.eval()
    x = torch.from_numpy(load_gray(gray_path, 128)).view(1, 1, 128, 128)
    x = row_normalize(x) if ck.get("repr") == "rownorm" else (x - 0.5) / 0.25
    with torch.no_grad():
        p = torch.softmax(m(x), 1)[0]
    top = torch.topk(p, 3)
    return [dict(label=ck["classes"][int(i)], prob=round(float(v), 4)) for v, i in zip(top.values, top.indices)]


def render(path, bursts, out_png, title=""):
    im = Image.open(path).convert("RGB").resize((600, 600))
    d = ImageDraw.Draw(im)
    pts = []
    for b in bursts:
        x0, y0 = b["x"] * 6, b["y"] * 6
        x1, y1 = x0 + b["width"] * 6, y0 + b["height"] * 6
        d.rectangle([x0, y0, x1, y1], outline=(255, 40, 40), width=2)
        pts.append(((x0 + x1) / 2, (y0 + y1) / 2))
    if title:
        d.rectangle([0, 0, 600, 18], fill=(0, 0, 0)); d.text((4, 3), title, fill=(255, 255, 255))
    im.save(out_png)


def main():
    ap = argparse.ArgumentParser(description="Drone Tracer")
    ap.add_argument("png")
    ap.add_argument("--label-json", help="optional ground-truth JSON for comparison")
    ap.add_argument("--model", help="optional LiteRF checkpoint for UAV model identification")
    ap.add_argument("--out", default="tracer_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bursts = trace(load_gray(a.png))
    res = dict(file=a.png, n_bursts=len(bursts), bursts=bursts, hop_sequence=hop_sequence(bursts))
    if a.model:
        res["identification"] = classify(a.png, a.model)
    if a.label_json:
        gt = json.load(open(a.label_json))["bounding_boxes"]
        pin, ghit = coverage(bursts, gt)
        res["vs_label"] = dict(n_label=len(gt), burst_in_label=pin / max(len(bursts), 1), label_hit=ghit / max(len(gt), 1))
    name = os.path.splitext(os.path.basename(a.png))[0]
    title = f"Drone Tracer | bursts={len(bursts)}"
    if a.model:
        title += f" | {res['identification'][0]['label']} ({res['identification'][0]['prob']:.2f})"
    render(a.png, bursts, os.path.join(a.out, name + "_trace.png"), title)
    json.dump(res, open(os.path.join(a.out, name + "_trace.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "bursts"}, indent=2))


if __name__ == "__main__":
    main()
