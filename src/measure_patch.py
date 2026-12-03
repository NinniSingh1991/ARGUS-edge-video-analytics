"""measure_patch.py -- robustness cost under a universal adversarial patch, R_patch(x).

For each workload and each configuration level, one universal square patch is trained against
the deployed pipeline (adaptive: the gradient passes through the level's front end, by BPDA
where the transform has no gradient) and then pasted into the evaluation frames at all three
resolutions. The patch side is 15% of the frame's shorter side, scaled with the resolution.
It is placed where it overlaps no ground-truth box, so it cannot remove an object by covering
it; any lost detection is the patch's adversarial effect.

Training uses 40 frames disjoint from the 200 evaluation frames (the next 40 of the workload's
sample; COCO draws them with a different seed). 300 Adam steps, learning rate 0.03, one frame
per step, random placement each step (expectation over placement).
R_patch(x) = 1 - |clean hits that survive the patch| / |clean hits|, as for PGD.
The L2 squeezing screen is also run on every successfully patched frame, giving its measured
true-positive rate against the patch (the patch is not trained to evade the screen).
Run: python measure_patch.py --workload coco"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch

import measure_rcm2 as M2
import measure_rcm3 as R3
import verification as V

SIDE = 0.15
STEPS, LR, N_TRAIN = 300, 0.03, 40


def train_frames(workload, n_eval):
    if workload == "coco":
        old = R3.SEED
        R3.SEED = old + 1
        fr, cls = R3.coco_frames(n_eval + N_TRAIN)
        R3.SEED = old
        ev = {f["id"] for f in R3.coco_frames(n_eval)[0]}
        return [f for f in fr if f["id"] not in ev][:N_TRAIN], cls
    import fetch_workloads as FW  # noqa: F401  (index holds only the evaluation frames)
    ix = json.load(open(os.path.join(R3.DATA, workload, "index.json"), encoding="utf8"))
    extra = os.path.join(R3.DATA, workload, "train_index.json")
    if os.path.exists(extra):
        return json.load(open(extra, encoding="utf8"))["frames"][:N_TRAIN], ix["target_class"]
    raise SystemExit("no training frames for %s (run fetch_workloads.py --train)" % workload)


def place(x, tgt, side, rng):
    h, w = x.shape[1:]
    best, best_ov = None, None
    for _ in range(30):
        y0, x0 = rng.randrange(0, max(1, h - side)), rng.randrange(0, max(1, w - side))
        ov = 0.0
        if tgt is not None:
            for b in tgt["boxes"].tolist():
                ix = max(0.0, min(x0 + side, b[2]) - max(x0, b[0]))
                iy = max(0.0, min(y0 + side, b[3]) - max(y0, b[1]))
                ov += ix * iy
        if best is None or ov < best_ov:
            best, best_ov = (y0, x0), ov
        if ov == 0:
            break
    return best


def paste(x, patch, yx):
    side = patch.shape[1]
    y0, x0 = yx
    out = x.clone()
    out[:, y0:y0 + side, x0:x0 + side] = patch
    return out


def resized(patch, side):
    return torch.nn.functional.interpolate(patch.unsqueeze(0), size=(side, side), mode="bilinear",
                                           align_corners=False).squeeze(0)


def train(model, frames, cls, tfm, seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    p = torch.rand(3, 64, 64, requires_grad=True)
    opt = torch.optim.Adam([p], lr=LR)
    data = []
    for rec in frames:
        x, s = R3.load(rec, 1.0)
        t = R3.targets(rec, s, x.shape, cls)
        if t is not None:
            data.append((x, t))
    for k in range(STEPS):
        x, t = data[k % len(data)]
        side = max(8, round(SIDE * min(x.shape[1:])))
        model.train()
        for mod in model.modules():
            if isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.Dropout)):
                mod.eval()
        R3.pin(model, x)
        adv = paste(x, resized(p.clamp(0, 1), side), place(x, t, side, rng))
        loss = -sum(model([M2.apply_tfm(adv, tfm, grad=True)], [t]).values())
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            p.clamp_(0, 1)
    model.eval()
    return p.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="coco")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    journal = os.path.join(R3.RESULTS, "rcm3_%s_patch.jsonl" % a.workload)
    done = set()
    if os.path.exists(journal):
        done = {(r["level"], r["res"]) for r in map(json.loads, filter(str.strip, open(journal)))}
    ev, cls = R3.workload_frames(a.workload, a.n)
    tr, _ = train_frames(a.workload, a.n)
    for lname, base, sp, tfm in R3.LEVELS:
        if all((lname, r) in done for r, _ in R3.SCALES):
            continue
        model = M2.build(base, sp)
        t0 = time.time()
        patch = train(model, tr, cls, tfm, R3.SEED)
        torch.save(patch, os.path.join(R3.RESULTS, "patch_%s_%s.pt" % (a.workload, lname)))
        ttrain = time.time() - t0
        for rname, rel in R3.SCALES:
            if (lname, rname) in done:
                continue
            rng = random.Random(R3.SEED)
            n_gt = n_clean = n_surv = n_succ = n_flag = 0
            cid = R3.COCO_ID[cls]
            for rec in ev:
                x, s = R3.load(rec, rel)
                tgt = R3.targets(rec, s, x.shape, cls)
                if tgt is None:
                    continue
                R3.pin(model, x)
                n_gt += len(tgt["boxes"])
                ch = R3.hits(model, x, tgt, tfm, cls)
                n_clean += len(ch)
                if not ch:
                    continue
                side = max(8, round(SIDE * min(x.shape[1:])))
                xa = paste(x, resized(patch, side), place(x, tgt, side, rng))
                left = ch & R3.hits(model, xa, tgt, tfm, cls)
                n_surv += len(left)
                if len(left) < len(ch):
                    n_succ += 1
                    xf = M2.apply_tfm(xa, tfm)
                    n_flag += V.screen(model, xf, V._boxes(model, xf, cid, M2.SCORE_TH), cid)
                    R3.pin(model, x)
            row = dict(workload=a.workload, cls=cls, level=lname, res=rname, attack="patch",
                       side=SIDE, train_steps=STEPS, train_frames=len(tr), gt=n_gt, clean_hits=n_clean,
                       survived=n_surv, R=round(1 - n_surv / max(1, n_clean), 4),
                       succ_frames=n_succ, screen_flagged=n_flag,
                       screen_tpr=round(n_flag / max(1, n_succ), 4),
                       train_secs=round(ttrain, 1), secs=round(time.time() - t0, 1))
            with open(journal, "a") as f:
                f.write(json.dumps(row) + "\n")
            print("%-10s %-5s R_patch %.3f  clean %d" % (lname, rname, row["R"], n_clean), flush=True)


if __name__ == "__main__":
    main()
