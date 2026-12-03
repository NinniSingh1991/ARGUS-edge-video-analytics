"""measure_rcm3.py -- robustness cost R(x) and clean error E(x) on four real workloads.

Changes from measure_rcm2.py (the measurement behind the submitted manuscript):

  1. Native resolution. torchvision's detection transform resizes every input to a
     shorter side of 800 px. In measure_rcm2 the "mid" and "low" inputs were therefore
     upsampled back to 800 px before the detector saw them: they lost detail but saved
     no compute (about 470 ms per frame at every scale on this CPU). Here the transform
     is pinned to the size of the frame it receives, so a coarser resolution is a
     smaller tensor through the whole network, which is what an orchestrator buys.
  2. Workloads. COCO val2017 (person) plus the three real workloads fetched by
     fetch_workloads.py: VisDrone aerial (car), KITTI traffic (car), MOT17 tracking
     (person). These replace the declared W1-W3 profiles.
  3. Resolution ladder. "high" scales a frame so that its area is at most 0.3 MP
     (640 x 480), never upscaling; "mid" and "low" are 0.72 and 0.50 of that, linear.
  4. Sample size. 200 frames per workload, each with at least one target object.
  5. Attack. The same adaptive PGD as before (L-inf, eps = 0.004, 6 steps, BPDA through
     non-differentiable front ends). A stronger attack (more steps, random restarts)
     is run on a subset with --strong, to check that 6 steps is not the bottleneck.

E and R are defined exactly as in measure_rcm2:
    E(x) = 1 - |clean hits| / |ground truth|
    R(x) = 1 - |clean hits that survive the attack| / |clean hits|
Every (workload, level, res) row is journalled as it completes; --resume skips them.
Run:  python measure_rcm3.py --workload coco --n 200
      python measure_rcm3.py --workload coco --n 100 --strong --only dense,jpeg30,bit3,blur10 --res high
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
from PIL import Image

import measure_rcm2 as M2
from measure_rcm import ensure_data, _iou

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RESULTS = os.environ.get("ARGUS_RES") or os.path.join(HERE, "..", "results")
COCO_ID = {"person": 1, "car": 3}
MAX_AREA = 640 * 480
SCALES = [("high", 1.00), ("mid", 0.72), ("low", 0.50)]
# median3 is left out: its measured front end alone exceeds the latency objective at
# every resolution on this CPU (measure_platform.py records it), so no controller can
# select it and its robustness would never enter a decision.
LEVELS = [l for l in M2.LEVELS if l[1] == "mnv3" and l[0] != "median3"]
SEED = 20261024


def coco_frames(n):
    js = json.load(open(ensure_data(), encoding="utf8"))
    has = {}
    for a in js["annotations"]:
        if a["category_id"] == 1 and not a.get("iscrowd", 0):
            has.setdefault(a["image_id"], []).append(a["bbox"])
    imgs = {im["id"]: im for im in js["images"]}
    ids = random.Random(SEED).sample(sorted(has), n)
    return [dict(id=i, file=os.path.join(M2.HERE, "rcm_data", "val2017", imgs[i]["file_name"]),
                 boxes=has[i], label=1) for i in sorted(ids)], "person"


def workload_frames(name, n):
    if name == "coco":
        return coco_frames(n)
    ix = json.load(open(os.path.join(DATA, name, "index.json"), encoding="utf8"))
    return ix["frames"][:n], ix["target_class"]


def base_scale(w, h):
    return min(1.0, math.sqrt(MAX_AREA / float(w * h)))


def load(rec, rel):
    im = Image.open(rec["file"]).convert("RGB")
    w, h = im.size
    s = base_scale(w, h) * rel
    im = im.resize((max(32, round(w * s)), max(32, round(h * s))), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return x, s


def targets(rec, s, shape, cls):
    b = [[x0 * s, y0 * s, (x0 + bw) * s, (y0 + bh) * s] for x0, y0, bw, bh in rec["boxes"]]
    t = torch.tensor(b, dtype=torch.float32)
    t[:, 0::2] = t[:, 0::2].clamp(0, shape[2] - 1)
    t[:, 1::2] = t[:, 1::2].clamp(0, shape[1] - 1)
    keep = (t[:, 2] > t[:, 0] + 1) & (t[:, 3] > t[:, 1] + 1)
    if keep.sum() == 0:
        return None
    return dict(boxes=t[keep], labels=torch.full((int(keep.sum()),), COCO_ID[cls], dtype=torch.int64))


def pin(model, x):
    """Stop the detector from resizing: its working size is the size of x."""
    h, w = x.shape[1:]
    model.transform.min_size = (min(h, w),)
    model.transform.max_size = max(h, w)


def hits(model, x, tgt, tfm, cls):
    model.eval()
    with torch.no_grad():
        out = model([M2.apply_tfm(x, tfm)])[0]
    keep = (out["labels"] == COCO_ID[cls]) & (out["scores"] >= M2.SCORE_TH)
    det = out["boxes"][keep]
    if len(det) == 0:
        return set()
    return {i for i, g in enumerate(tgt["boxes"]) if _iou(g, det).max().item() >= 0.5}


def attack(model, x, tgt, eps, steps, tfm, restarts, ch, cls):
    """Adaptive PGD; with restarts, the restart that removes the most clean hits is kept."""
    best, best_left = None, None
    for _ in range(restarts):
        xa = M2.pgd(model, x, tgt, eps, steps, tfm, adaptive=True)
        left = ch & hits(model, xa, tgt, tfm, cls)
        if best is None or len(left) < len(best_left):
            best, best_left = xa, left
        if not best_left:
            break
    return best_left


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="coco")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--eps", type=float, default=0.004)
    ap.add_argument("--strong", action="store_true", help="20 steps, 3 restarts")
    ap.add_argument("--only", default="")
    ap.add_argument("--res", default="")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    steps, restarts = (20, 3) if a.strong else (a.steps, 1)
    tag = "strong" if a.strong else "pgd%d" % steps
    os.makedirs(RESULTS, exist_ok=True)
    journal = os.path.join(RESULTS, "rcm3_%s_%s.jsonl" % (a.workload, tag))
    done = set()
    if os.path.exists(journal):
        for line in open(journal, encoding="utf8"):
            if line.strip():
                r = json.loads(line)
                done.add((r["level"], r["res"]))
    frames, cls = workload_frames(a.workload, a.n)
    levels = [l for l in LEVELS if not a.only or l[0] in a.only.split(",")]
    scales = [s for s in SCALES if not a.res or s[0] in a.res.split(",")]
    print("%s: %d frames, class %s, eps %.4f, %d steps x %d restarts, %d rows already done"
          % (a.workload, len(frames), cls, a.eps, steps, restarts, len(done)), flush=True)
    for lname, base, sp, tfm in levels:
        if all((lname, r) in done for r, _ in scales):
            continue
        model = M2.build(base, sp)
        for rname, rel in scales:
            if (lname, rname) in done:
                continue
            torch.manual_seed(SEED)
            t0 = time.time()
            n_gt = n_clean = n_surv = 0
            per_frame = []
            for rec in frames:
                x, s = load(rec, rel)
                tgt = targets(rec, s, x.shape, cls)
                if tgt is None:
                    continue
                pin(model, x)
                n_gt += len(tgt["boxes"])
                ch = hits(model, x, tgt, tfm, cls)
                n_clean += len(ch)
                surv = attack(model, x, tgt, a.eps, steps, tfm, restarts, ch, cls) if ch else set()
                n_surv += len(surv)
                per_frame.append([len(tgt["boxes"]), len(ch), len(surv)])
            E = 1.0 - n_clean / max(1, n_gt)
            R = 1.0 - n_surv / max(1, n_clean)
            row = dict(workload=a.workload, cls=cls, level=lname, sparsity=sp, tfm=tfm, res=rname,
                       rel_scale=rel, attack=tag, eps=a.eps, steps=steps, restarts=restarts,
                       frames=len(per_frame), gt=n_gt, clean_hits=n_clean, survived=n_surv,
                       E=round(E, 4), R=round(R, 4), per_frame=per_frame,
                       secs=round(time.time() - t0, 1))
            with open(journal, "a", encoding="utf8") as jf:
                jf.write(json.dumps(row) + "\n")
                jf.flush()
                os.fsync(jf.fileno())
            print("%-10s %-5s E %.3f  R %.3f  gt %5d  clean %5d  %6.0f s"
                  % (lname, rname, E, R, n_gt, n_clean, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
