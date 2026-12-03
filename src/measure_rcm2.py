"""
measure_rcm2.py -- Robustness-Cost Model measured the way the paper's claim is stated.

The first attempt compared three detector families and produced an inverted ordering:
the heavy model was the most attackable, because per-model white-box PGD exploits a
well-conditioned network more effectively, and because a weak model with a 34% clean
miss rate has little left for an adversary to take. Neither effect is what ARGUS claims.

ARGUS claims something narrower and testable: that when an orchestrator *downshifts a
running pipeline* -- compressing the model it is already using, or coarsening the input
-- the configuration it lands on is more fragile. That is a statement about compressing
one network, which is also what the compression-robustness literature reports. So:

  Option 2, one architecture at several compression levels. A single detector is
  pruned to increasing sparsity by global L1-unstructured magnitude pruning, without
  retraining, which is what an orchestrator swapping to a compressed variant would
  deploy. Capacity is the only thing that changes.

  Option 1, matched clean accuracy. R(x) is conditioned on each configuration's own
  clean successes: of the ground-truth people a configuration localises correctly with
  no adversary present, what share does the adversary take away? A configuration is
  therefore never charged for objects it never found, which is the confound that
  inverted the first measurement.

      E(x) = 1 - |clean hits| / |ground truth|          clean miss rate
      R(x) = 1 - |clean hits and adversarial hits| / |clean hits|

Second pass: widening the configuration space.
----------------------------------------------
The pruning-only space above returned R in [0.62, 0.93] -- every configuration fragile,
none robust. A configuration space with no robust member cannot exhibit a risk-driven
selection trade-off, because there is nothing to trade towards. This pass adds the two
cheap sources of robustness an orchestrator could actually deploy at run time:

  * input-space defences as configuration knobs (JPEG re-encoding, bit-depth
    reduction, Gaussian blur, median smoothing). No training, a few ms per frame.
  * a higher-capacity backbone, Faster R-CNN ResNet50-FPN v2.

Measuring an input transform honestly.
--------------------------------------
An input transform placed in front of a detector will always look robust if the
adversary is not told about it: the gradient it differentiates is not the gradient of
the deployed pipeline. That is obfuscated gradients (Athalye et al., 2018), and it
reports robustness that an adaptive adversary removes. Every defended configuration is
therefore attacked twice and both numbers are recorded:

  R_obliv    the adversary differentiates the bare detector and the transform is
             applied afterwards -- the transfer setting, an upper bound on robustness
  R_adapt    the adversary differentiates *through* the deployed pipeline. Where the
             transform is differentiable (Gaussian blur) its true gradient is used;
             where it is not (JPEG, quantisation, median) the backward pass uses the
             identity approximation, i.e. BPDA.

R_adapt is the number the model is calibrated on. R_obliv is reported only so that the
size of the masking effect is visible rather than hidden.

Run:  python measure_rcm2.py --n 40 --steps 6 --eps 0.004
      python measure_rcm2.py --n 12 --steps 6 --res high --only dense,jpeg50,bit3   # pilot
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.utils.prune as prune
import torchvision
import torchvision.transforms.functional as TF
from PIL import Image

from measure_rcm import (DATA, PERSON, SCORE_TH, SCALES, ensure_data, load_frames,
                         to_tensor, targets_for, _iou)

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------
# Backbones. mnv3 is the detector the pruning ladder is built from; r50v2 is the
# high-capacity end of the space, included to test whether capacity alone buys
# robustness once the clean-accuracy confound is conditioned away.
# ----------------------------------------------------------------------------
BASES = {
    "mnv3": (torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn,
             torchvision.models.detection
             .FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1),
    "r50v2": (torchvision.models.detection.fasterrcnn_resnet50_fpn_v2,
              torchvision.models.detection
              .FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1),
}


# ----------------------------------------------------------------------------
# Input-space defences. Each is a pure pixel-value map, so the ground-truth boxes
# are unchanged and R stays comparable across configurations.
# ----------------------------------------------------------------------------
def _jpeg(x, q):
    a = (x.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG", quality=q)
    buf.seek(0)
    b = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(b).permute(2, 0, 1).to(x.device)


def _bits(x, n):
    lv = float(2 ** n - 1)
    return (x.clamp(0, 1) * lv).round() / lv


def _median(x, k=3):
    pad = k // 2
    p = F.pad(x.unsqueeze(0), (pad, pad, pad, pad), mode="reflect")
    u = p.unfold(2, k, 1).unfold(3, k, 1).reshape(1, x.shape[0], x.shape[1],
                                                  x.shape[2], k * k)
    return u.median(dim=-1).values.squeeze(0)


def _blur(x, sigma):
    k = int(2 * round(2 * sigma) + 1)
    return TF.gaussian_blur(x.unsqueeze(0), [k, k], [sigma, sigma]).squeeze(0)


TFMS = {
    "none":     None,
    "jpeg-50":  lambda x: _jpeg(x, 50),
    "jpeg-30":  lambda x: _jpeg(x, 30),
    "bit-3":    lambda x: _bits(x, 3),
    "blur-1.0": lambda x: _blur(x, 1.0),
    "median-3": lambda x: _median(x, 3),
}
# transforms whose true gradient exists and is informative; everything else is
# attacked through the identity approximation (BPDA).
DIFFERENTIABLE = {"blur-1.0"}


def apply_tfm(x, key, grad=False):
    """Deployed pipeline's front end.

    grad=False   evaluation path, no autograd
    grad=True    attack path: exact gradient where the transform has one, BPDA
                 (forward = real transform, backward = identity) where it does not
    """
    fn = TFMS[key]
    if fn is None:
        return x
    if not grad:
        with torch.no_grad():
            return fn(x)
    if key in DIFFERENTIABLE:
        return fn(x)
    y = fn(x.detach())
    return x + (y - x).detach()          # straight-through / BPDA


# ----------------------------------------------------------------------------
# Configuration ladder.  (label, backbone, global sparsity, input transform)
#
# Sparsities chosen from the cliff probe: clean error runs 0.069 -> 0.103 -> 0.379,
# and the detector collapses only beyond 0.82 (E jumps to 0.897 at 0.85).
# ----------------------------------------------------------------------------
LEVELS = [
    ("dense",         "mnv3",  0.00, "none"),
    ("pruned-75",     "mnv3",  0.75, "none"),
    ("pruned-82",     "mnv3",  0.82, "none"),
    ("jpeg50",        "mnv3",  0.00, "jpeg-50"),
    ("jpeg30",        "mnv3",  0.00, "jpeg-30"),
    ("bit3",          "mnv3",  0.00, "bit-3"),
    ("blur10",        "mnv3",  0.00, "blur-1.0"),
    ("median3",       "mnv3",  0.00, "median-3"),
    ("r50v2",         "r50v2", 0.00, "none"),
    ("r50v2-jpeg50",  "r50v2", 0.00, "jpeg-50"),
    ("r50v2-median3", "r50v2", 0.00, "median-3"),
]


def build(base, sparsity):
    """One detector, pruned to the requested global sparsity, no retraining."""
    ctor, weights = BASES[base]
    m = ctor(weights=weights)
    if sparsity > 0:
        params = [(mod, "weight") for mod in m.modules()
                  if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear))]
        prune.global_unstructured(params, pruning_method=prune.L1Unstructured,
                                  amount=sparsity)
        for mod, name in params:          # bake the mask in, drop the reparametrisation
            prune.remove(mod, name)
    m.eval()
    return m


def hits(model, x, tgt, tfm="none"):
    """Indices of ground-truth boxes this configuration localises at IoU 0.5."""
    model.eval()
    with torch.no_grad():
        out = model([apply_tfm(x, tfm)])[0]
    keep = (out["labels"] == PERSON) & (out["scores"] >= SCORE_TH)
    det = out["boxes"][keep]
    if tgt is None or len(det) == 0:
        return set()
    return {i for i, g in enumerate(tgt["boxes"])
            if _iou(g, det).max().item() >= 0.5}


def pgd(model, x, tgt, eps, steps, tfm="none", adaptive=True):
    """L-infinity PGD ascending the detector's training loss.

    The perturbation lives on the raw input, which is what an adversary controls; the
    configuration's own front-end transform is applied inside the loop when the attack
    is adaptive, so the gradient is the gradient of the deployed pipeline.
    """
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
        inp = apply_tfm(adv, tfm, grad=True) if adaptive else adv
        losses = model([inp], [tgt])
        loss = sum(losses.values())
        g, = torch.autograd.grad(loss, delta, retain_graph=False)
        delta = (delta + alpha * g.sign()).clamp(-eps, eps).detach().requires_grad_(True)
    return (x + delta).clamp(0, 1).detach()


def tfm_cost_ms(x, key, reps=20):
    """Wall-clock cost of the front-end transform, so the defence is priced."""
    if TFMS[key] is None:
        return 0.0
    apply_tfm(x, key)                                     # warm
    t0 = time.time()
    for _ in range(reps):
        apply_tfm(x, key)
    return round(1000.0 * (time.time() - t0) / reps, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--eps", type=float, default=0.004)
    ap.add_argument("--res", default="", help="comma list of resolutions, default all")
    ap.add_argument("--only", default="", help="comma list of level labels")
    ap.add_argument("--seed", type=int, default=20260814)
    ap.add_argument("--no-oblivious", action="store_true",
                    help="skip the transfer-setting attack (halves the run)")
    ap.add_argument("--out", default="results/rcm_measured2.json")
    ap.add_argument("--resume", action="store_true",
                    help="skip (level,res) pairs already present in the .jsonl journal")
    a = ap.parse_args()

    # Every completed row is appended to a journal before the run continues, so a run
    # that is interrupted keeps the configurations it already paid for. --resume reads
    # the journal back and skips them.
    journal = os.path.join(HERE, os.path.splitext(a.out)[0] + ".jsonl")
    os.makedirs(os.path.dirname(journal), exist_ok=True)
    done = {}
    if a.resume and os.path.exists(journal):
        with open(journal, encoding="utf8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    done[(r["level"], r["res"])] = r
        print(f"resuming: {len(done)} rows already in {os.path.basename(journal)}")

    levels = LEVELS
    if a.only:
        want = [s.strip() for s in a.only.split(",")]
        levels = [l for l in LEVELS if l[0] in want]
    scales = SCALES
    if a.res:
        want = [s.strip() for s in a.res.split(",")]
        scales = [s for s in SCALES if s[0] in want]

    ann = ensure_data()
    frames = load_frames(ann, a.n)
    print(f"{len(frames)} frames, eps={a.eps}, PGD steps={a.steps}, seed={a.seed}")
    print(f"{len(levels)} levels x {len(scales)} resolutions\n")
    print(f"{'level':<15}{'res':<6}{'E(x)':>8}{'Radapt':>8}{'Robliv':>8}"
          f"{'gt':>6}{'hits':>6}{'tfm ms':>8}{'secs':>7}")

    rows = []
    for lname, base, sp, tfm in levels:
        if all((lname, rn) in done for rn, _ in scales):
            rows.extend(done[(lname, rn)] for rn, _ in scales)
            print(f"{lname:<15}{'(cached)':<6}")
            continue
        model = build(base, sp)
        for rname, scale in scales:
            if (lname, rname) in done:
                rows.append(done[(lname, rname)])
                continue
            torch.manual_seed(a.seed)     # same PGD initialisation for every configuration
            t0 = time.time()
            n_gt = n_clean = n_surv_a = n_surv_o = 0
            tcost = []
            for rec in frames:
                x = to_tensor(rec["file"], scale)
                tgt = targets_for(rec, scale, x.shape)
                if tgt is None:
                    continue
                n_gt += len(tgt["boxes"])
                ch = hits(model, x, tgt, tfm)
                n_clean += len(ch)
                if not ch:
                    continue
                if len(tcost) < 3:
                    tcost.append(tfm_cost_ms(x, tfm, reps=5))
                xa = pgd(model, x, tgt, a.eps, a.steps, tfm, adaptive=True)
                n_surv_a += len(ch & hits(model, xa, tgt, tfm))
                if not a.no_oblivious and tfm != "none":
                    xo = pgd(model, x, tgt, a.eps, a.steps, tfm, adaptive=False)
                    n_surv_o += len(ch & hits(model, xo, tgt, tfm))
            E = 1.0 - n_clean / max(1, n_gt)
            Ra = 1.0 - n_surv_a / max(1, n_clean)
            if tfm == "none":
                Ro = Ra                    # no transform: the two attacks coincide
                n_surv_o = n_surv_a
            elif a.no_oblivious:
                Ro = float("nan")
            else:
                Ro = 1.0 - n_surv_o / max(1, n_clean)
            ms = round(float(np.mean(tcost)), 3) if tcost else 0.0
            row = dict(level=lname, base=base, sparsity=sp, tfm=tfm,
                       res=rname, scale=scale, E=round(E, 4),
                       R=round(Ra, 4), R_oblivious=(None if Ro != Ro else round(Ro, 4)),
                       gt=n_gt, clean_hits=n_clean, survived_adaptive=n_surv_a,
                       survived_oblivious=n_surv_o, tfm_ms=ms,
                       secs=round(time.time() - t0, 1))
            rows.append(row)
            with open(journal, "a", encoding="utf8") as jf:   # durable before continuing
                jf.write(json.dumps(row) + "\n")
                jf.flush()
                os.fsync(jf.fileno())
            print(f"{lname:<15}{rname:<6}{E:8.3f}{Ra:8.3f}{Ro:8.3f}"
                  f"{n_gt:6d}{n_clean:6d}{ms:8.2f}{time.time()-t0:7.0f}", flush=True)

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    meta = dict(dataset="COCO val2017",
                bases=sorted({l[1] for l in levels}),
                compression="global L1-unstructured magnitude pruning, no retraining",
                defences="input-space transforms applied as configuration knobs",
                attack_note=("R is measured under an adaptive adversary that "
                             "differentiates through the deployed pipeline (exact "
                             "gradient for blur, BPDA elsewhere). R_oblivious is the "
                             "transfer setting and is reported only to expose the "
                             "size of the gradient-masking effect."),
                conditioning="R computed over each configuration's own clean hits",
                task="person localisation at IoU 0.5", n_frames=len(frames),
                eps=a.eps, pgd_steps=a.steps, score_threshold=SCORE_TH,
                seed=a.seed, device="cpu", rows=rows)
    with open(os.path.join(HERE, a.out), "w", encoding="utf8") as f:
        json.dump(meta, f, indent=1)
    print("\nwritten", a.out)


if __name__ == "__main__":
    main()
