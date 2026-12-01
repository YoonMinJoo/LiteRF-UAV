"""Convert spectrogram PNG + label JSON into a compact uint8 cache.

Each 1200x1200 RGB spectrogram (~1.5 MB PNG) is converted to a single-channel
SxS uint8 array (16 KB at S=128), i.e. ~95x smaller on disk.

Expected layout (per split):
    <split>/2.라벨링데이터/spec/<signal_type>/<uav>/<location>/<movement>/<name>.png
    <split>/2.라벨링데이터/bbox/<signal_type>/<uav>/<location>/<movement>/<name>.json
"""
import argparse, csv, json, os, random
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from PIL import Image

LABEL_DIR = "2.라벨링데이터"


def list_items(split_root, per_group, seed):
    spec_root = os.path.join(split_root, LABEL_DIR, "spec")
    groups = defaultdict(list)
    for dirpath, _, files in os.walk(spec_root):
        pngs = sorted(f for f in files if f.endswith(".png"))
        if not pngs:
            continue
        rel = os.path.relpath(dirpath, spec_root)
        for f in pngs:
            groups[rel].append(os.path.join(rel, f))
    rng = random.Random(seed)
    items = []
    for rel in sorted(groups):
        fs = groups[rel]
        if per_group and len(fs) > per_group:
            fs = sorted(rng.sample(fs, per_group))
        items.extend(fs)
    return items


def load_one(args):
    split_root, rel, size = args
    png = os.path.join(split_root, LABEL_DIR, "spec", rel)
    js = os.path.join(split_root, LABEL_DIR, "bbox", rel[:-4] + ".json")
    img = Image.open(png).convert("L").resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8)
    with open(js) as fh:
        meta = json.load(fh)
    sig = rel.split(os.sep)[0]
    row = dict(
        path=rel,
        signal_type=sig,
        uav_model=meta["uav_model"],
        movement=meta["movement_type"],
        location=meta["location"],
        snr_db=meta.get("snr_db"),
        center_freq=meta.get("frequency"),
        sample_rate=meta.get("sample_rate"),
        n_boxes=len(meta.get("bounding_boxes", [])),
    )
    return arr, row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-root", required=True)
    ap.add_argument("--out", required=True, help="output prefix, e.g. cache/train")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--per-group", type=int, default=0, help="max samples per (type,uav,location,movement); 0 = all")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    items = list_items(a.split_root, a.per_group, a.seed)
    print(f"{len(items)} items from {a.split_root}", flush=True)
    X = np.zeros((len(items), a.size, a.size), dtype=np.uint8)
    rows = []
    with Pool(a.workers) as pool:
        for i, (arr, row) in enumerate(pool.imap(load_one, [(a.split_root, r, a.size) for r in items], chunksize=32)):
            X[i] = arr
            rows.append(row)
            if (i + 1) % 5000 == 0:
                print(f"  {i+1}/{len(items)}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.save(a.out + "_x.npy", X)
    with open(a.out + "_meta.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved", a.out, X.shape, f"{X.nbytes/1e6:.1f} MB")


if __name__ == "__main__":
    main()
