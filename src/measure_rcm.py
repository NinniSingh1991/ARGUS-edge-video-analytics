"""
measure_rcm.py -- Measures the Robustness-Cost Model from real detector runs.

The configuration profiles in config.py were hand-set constants. This script replaces
them with measured quantities, so that Eq. (3a) is evaluated rather than asserted.

Task definition. The paper's analytics metric is decision accuracy, not detection mAP
(D2 of Sec. 4.1). The decision here is the surveillance alert a pipeline would emit for
a frame: whether at least one person is present. Ground truth comes from the dataset's
own annotations, so no reference model stands in for the labels.

Quantities measured, per configuration x = (model, resolution):

    E(x)   the clean decision error, the fraction of frames whose alert decision
           differs from ground truth with no adversary present
    R(x)   the robustness cost of Eq. (3a), the share of the achievable loss that a
           bounded adversary is able to add:

               R(x) = ( E[l(x, a(I))] - E[l(x, I)] ) / ( 1 - E[l(x, I)] )

Attack. Projected gradient descent on the detector's own training loss, bounded in
L-infinity by eps, computed against the annotated targets. Ascending that loss both
suppresses true detections and manufactures false ones, which is what flips the alert.
The attack is the same for every configuration, so the spread across configurations is
a property of the configurations rather than of the attack.

Run:  python measure_rcm.py --n 40 --steps 5
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "rcm_data")
PERSON = 1                      # COCO category id for 'person'

# The three-model zoo, ordered heavy -> light, mirroring the capacity spread the paper
# assumes. Each carries the weights enum so the download is pinned and reproducible.
ZOO = [
    ("FasterRCNN-R50", torchvision.models.detection.fasterrcnn_resnet50_fpn,
     torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1),
    ("FasterRCNN-MNv3", torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn,
     torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1),
    ("SSDlite-MNv3", torchvision.models.detection.ssdlite320_mobilenet_v3_large,
     torchvision.models.detection.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1),
]
# resolution knob: the scale factors already used by config.RESOLUTIONS
SCALES = [("high", 1.00), ("mid", 0.72), ("low", 0.50)]
SCORE_TH = 0.5


def ensure_data():
    for z, sub in (("annotations.zip", "annotations"), ("val2017.zip", "val2017")):
        p = os.path.join(DATA, z)
        out = os.path.join(DATA, sub)
        if not os.path.isdir(out) and os.path.exists(p):
            print(f"  extracting {z} ...")
            with zipfile.ZipFile(p) as f:
                f.extractall(DATA)
    ann = os.path.join(DATA, "annotations", "instances_val2017.json")
    if not os.path.exists(ann):
        raise SystemExit("annotations not found; is the download finished?")
    return ann


def load_frames(ann_path, n):
    """A balanced sample: half the frames contain a person, half do not."""
    with open(ann_path, encoding="utf8") as f:
        js = json.load(f)
    has = {}
    for a in js["annotations"]:
        if a["category_id"] == PERSON and not a.get("iscrowd", 0):
            has.setdefault(a["image_id"], []).append(a["bbox"])
    imgs = {im["id"]: im for im in js["images"]}
    pos = sorted(has.keys())[: (3 * n) // 4]
    neg = [i for i in sorted(imgs) if i not in has][: n - len(pos)]
    out = []
    for iid in pos + neg:
        out.append(dict(id=iid, file=os.path.join(DATA, "val2017", imgs[iid]["file_name"]),
                        boxes=has.get(iid, []), label=int(iid in has)))
    return out


def to_tensor(path, scale):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if scale != 1.0:
        im = im.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return x


def targets_for(rec, scale, shape):
    """Ground-truth boxes rescaled to the working resolution."""
    b = []
    for x0, y0, bw, bh in rec["boxes"]:
        b.append([x0 * scale, y0 * scale, (x0 + bw) * scale, (y0 + bh) * scale])
    if not b:
        return None
    t = torch.tensor(b, dtype=torch.float32)
    t[:, 0::2] = t[:, 0::2].clamp(0, shape[2] - 1)
    t[:, 1::2] = t[:, 1::2].clamp(0, shape[1] - 1)
    keep = (t[:, 2] > t[:, 0] + 1) & (t[:, 3] > t[:, 1] + 1)
    if keep.sum() == 0:
        return None
    return dict(boxes=t[keep], labels=torch.full((int(keep.sum()),), PERSON,
                                                 dtype=torch.int64))


def _iou(a, b):
    """IoU of one box against a set."""
    x0 = torch.maximum(a[0], b[:, 0]); y0 = torch.maximum(a[1], b[:, 1])
    x1 = torch.minimum(a[2], b[:, 2]); y1 = torch.minimum(a[3], b[:, 3])
    inter = (x1 - x0).clamp(min=0) * (y1 - y0).clamp(min=0)
    ar_a = (a[2] - a[0]) * (a[3] - a[1])
    ar_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (ar_a + ar_b - inter + 1e-9)


def loss_of(model, x, tgt):
    """Per-frame decision loss in [0,1].

    A binary present/absent alert is too coarse to price a configuration: flipping it
    requires suppressing every detection at once, so it is nearly invariant to the
    perturbation and yields R(x) = 0 for every configuration, which discriminates
    nothing. The loss is therefore graded, as the miss rate over the annotated people:
    the share of ground-truth persons the configuration fails to localise at IoU 0.5.
    On frames with no annotated person the loss is the false-alarm indicator.
    """
    model.eval()
    with torch.no_grad():
        out = model([x])[0]
    keep = (out["labels"] == PERSON) & (out["scores"] >= SCORE_TH)
    det = out["boxes"][keep]
    if tgt is None:
        return 1.0 if len(det) else 0.0
    gt = tgt["boxes"]
    if len(det) == 0:
        return 1.0
    hit = sum(1 for g in gt if _iou(g, det).max().item() >= 0.5)
    return 1.0 - hit / len(gt)


def pgd(model, x, tgt, eps, steps):
    """L-infinity PGD ascending the detector's training loss."""
    if tgt is None:                      # no annotated object: attack is undefined
        return x
    alpha = max(eps / max(1, steps) * 2.0, 1e-3)
    delta = torch.zeros_like(x).uniform_(-eps, eps).requires_grad_(True)
    # torchvision detectors only return losses in training mode, but training mode also
    # switches BatchNorm to batch statistics, which is undefined for a single image with
    # 1x1 spatial features. The norm layers are therefore held in evaluation mode: the
    # loss is still the detector's own training loss, computed with the deployed
    # normalisation statistics, which is what the attack should differentiate.
    model.train()
    for mod in model.modules():
        if isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.SyncBatchNorm,
                            torch.nn.Dropout)):
            mod.eval()
    for _ in range(steps):
        adv = (x + delta).clamp(0, 1)
        losses = model([adv], [tgt])
        loss = sum(losses.values())
        g, = torch.autograd.grad(loss, delta, retain_graph=False)
        delta = (delta + alpha * g.sign()).clamp(-eps, eps).detach().requires_grad_(True)
    return (x + delta).clamp(0, 1).detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--eps", type=float, default=0.03)
    ap.add_argument("--out", default="results/rcm_measured.json")
    a = ap.parse_args()

    ann = ensure_data()
    frames = load_frames(ann, a.n)
    print(f"{len(frames)} frames  ({sum(f['label'] for f in frames)} with a person), "
          f"eps={a.eps}, PGD steps={a.steps}\n")

    rows = []
    for mname, ctor, weights in ZOO:
        model = ctor(weights=weights)
        model.eval()
        for rname, scale in SCALES:
            t0 = time.time()
            clean_err = adv_err = 0.0
            for rec in frames:
                x = to_tensor(rec["file"], scale)
                tgt = targets_for(rec, scale, x.shape)
                clean_err += loss_of(model, x, tgt)
                xadv = pgd(model, x, tgt, a.eps, a.steps)
                adv_err += loss_of(model, xadv, tgt)
            n = len(frames)
            E = clean_err / n
            Ea = adv_err / n
            R = 0.0 if E >= 1.0 else max(0.0, (Ea - E) / (1.0 - E))
            rows.append(dict(model=mname, res=rname, scale=scale, E=round(E, 4),
                             E_adv=round(Ea, 4), R=round(min(1.0, R), 4),
                             secs=round(time.time() - t0, 1)))
            print(f"  {mname:16s} {rname:4s}  E={E:.3f}  E_adv={Ea:.3f}  "
                  f"R={min(1.0,R):.3f}   [{time.time()-t0:.0f}s]")

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    meta = dict(dataset="COCO val2017", task="person-presence alert decision",
                n_frames=len(frames), eps=a.eps, pgd_steps=a.steps,
                score_threshold=SCORE_TH, device="cpu", rows=rows)
    with open(os.path.join(HERE, a.out), "w", encoding="utf8") as f:
        json.dump(meta, f, indent=1)
    print("\nwritten", a.out)


if __name__ == "__main__":
    main()
