"""Evaluate Drone Tracer burst detection against bbox labels on a random sample of a split."""
import argparse, glob, json, os, random, time
from multiprocessing import Pool

from .tracer import coverage, load_gray, trace


def one(args):
    png, thr = args
    js = png.replace(os.sep + "spec" + os.sep, os.sep + "bbox" + os.sep)[:-4] + ".json"
    meta = json.load(open(js)); gt = meta["bounding_boxes"]
    pred = trace(load_gray(png))
    pin, ghit = coverage(pred, gt)
    return dict(loc=meta["location"], uav=meta["uav_model"], n_gt=len(gt), n_pred=len(pred), pin=pin, ghit=ghit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-root", required=True); ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="results/tracer_metrics.json")
    ap.add_argument("--workers", type=int, default=16); a = ap.parse_args()
    fs = glob.glob(os.path.join(a.split_root, "2.라벨링데이터", "spec", "*", "*", "*", "*", "*.png"))
    random.Random(0).shuffle(fs); fs = fs[:a.n]
    t = time.time()
    with Pool(a.workers) as p:
        rows = p.map(one, [(f, None) for f in fs], chunksize=8)
    def agg(rs):
        pin = sum(r["pin"] for r in rs); gh = sum(r["ghit"] for r in rs); ng = sum(r["n_gt"] for r in rs); npd = sum(r["n_pred"] for r in rs)
        return dict(n_images=len(rs), bursts_per_image=round(npd / max(len(rs), 1), 1),
                    burst_in_label=round(pin / max(npd, 1), 4), label_hit=round(gh / max(ng, 1), 4))
    res = dict(overall=agg(rows), by_location={l: agg([r for r in rows if r["loc"] == l]) for l in sorted({r["loc"] for r in rows})},
               by_uav={u: agg([r for r in rows if r["uav"] == u]) for u in sorted({r["uav"] for r in rows})},
               sec_per_image=round((time.time() - t) * a.workers / len(rows), 3))
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
