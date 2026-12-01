"""Train and evaluate LiteRF-UAV.

Example:
    python -m litrf.train --cache cache --out results/lite --repr rownorm --shift-aug
"""
import argparse, csv, json, os, time

import numpy as np
import torch
import torch.nn.functional as F

from .model import LiteRFNet
from .transforms import freq_shift, random_shifts, row_normalize, to_float

EVAL_SHIFTS = [0.0, 0.05, 0.10, 0.25, 0.50]


def load_split(cache, name):
    X = np.load(os.path.join(cache, f"{name}_x.npy"), mmap_mode="r")
    with open(os.path.join(cache, f"{name}_meta.csv")) as fh:
        meta = list(csv.DictReader(fh))
    return X, meta


def prep(xb, repr_):
    x = to_float(xb).unsqueeze(1)
    return row_normalize(x) if repr_ == "rownorm" else (x - 0.5) / 0.25


def macro_f1(y, p, n):
    f1s = []
    for c in range(n):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        d = 2 * tp + fp + fn
        if (y == c).sum() > 0:
            f1s.append(0.0 if d == 0 else 2 * tp / d)
    return float(np.mean(f1s))


@torch.no_grad()
def predict(model, X, repr_, dev, shift=0.0, bs=1024):
    model.eval(); preds = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(dev)
        xb = freq_shift(xb.unsqueeze(1), shift).squeeze(1)
        preds.append(model(prep(xb, repr_)).argmax(1).cpu())
    return torch.cat(preds).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repr", choices=["raw", "rownorm"], default="rownorm")
    ap.add_argument("--shift-aug", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    Xtr, mtr = load_split(a.cache, "train"); Xva, mva = load_split(a.cache, "val"); Xte, mte = load_split(a.cache, "test")
    classes = sorted({r["uav_model"] for r in mtr})
    cid = {c: i for i, c in enumerate(classes)}
    ytr = np.array([cid[r["uav_model"]] for r in mtr]); yva = np.array([cid[r["uav_model"]] for r in mva]); yte = np.array([cid[r["uav_model"]] for r in mte])

    Xtr_gpu = torch.from_numpy(np.asarray(Xtr)).to(dev); ytr_gpu = torch.from_numpy(ytr).to(dev)
    model = LiteRFNet(len(classes)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(ytr) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    log = []; best = -1; t0 = time.time()
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(len(ytr), device=dev); tl = 0.0
        for i in range(0, len(ytr), a.bs):
            idx = perm[i:i + a.bs]
            x = to_float(Xtr_gpu[idx]).unsqueeze(1)
            if a.shift_aug:
                x = random_shifts(x)
            x = row_normalize(x) if a.repr == "rownorm" else (x - 0.5) / 0.25
            loss = F.cross_entropy(model(x), ytr_gpu[idx], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(idx)
        va = float((predict(model, Xva, a.repr, dev) == yva).mean())
        log.append(dict(epoch=ep + 1, train_loss=tl / len(ytr), val_acc=va, elapsed_s=round(time.time() - t0, 1)))
        print(log[-1], flush=True)
        if va > best:
            best = va; torch.save(dict(state_dict=model.state_dict(), classes=classes, repr=a.repr), os.path.join(a.out, "model.pt"))

    ck = torch.load(os.path.join(a.out, "model.pt"), map_location=dev); model.load_state_dict(ck["state_dict"])
    res = dict(config=vars(a), classes=classes, n_params=n_params,
               model_kb=round(os.path.getsize(os.path.join(a.out, "model.pt")) / 1024, 1),
               n_train=len(ytr), n_val=len(yva), n_test=len(yte), best_val_acc=best, train_log=log, test={})
    for s in EVAL_SHIFTS:
        p = predict(model, Xte, a.repr, dev, shift=s)
        res["test"][f"shift_{int(s*100)}pct"] = dict(acc=float((p == yte).mean()), macro_f1=macro_f1(yte, p, len(classes)))
    p0 = predict(model, Xte, a.repr, dev)
    by_loc = {}
    for loc in sorted({r["location"] for r in mte}):
        m = np.array([r["location"] == loc for r in mte]); by_loc[loc] = float((p0[m] == yte[m]).mean())
    res["test_acc_by_location"] = by_loc
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, q in zip(yte, p0): cm[t, q] += 1
    res["confusion_matrix"] = cm.tolist()
    # latency (batch 1)
    x1 = torch.zeros(1, 1, Xte.shape[1], Xte.shape[2], device=dev)
    for _ in range(10): model(x1)
    if dev == "cuda": torch.cuda.synchronize()
    t = time.time()
    for _ in range(100): model(x1)
    if dev == "cuda": torch.cuda.synchronize()
    res["latency_ms_batch1"] = round((time.time() - t) * 10, 3)
    with open(os.path.join(a.out, "metrics.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res["test"], indent=2))


if __name__ == "__main__":
    main()
