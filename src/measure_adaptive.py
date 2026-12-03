"""measure_adaptive.py -- checks that the input-transform robustness is not gradient masking.

The main tables (measure_rcm3) attack every front end with L-inf PGD at eps = 0.004 (about
1/255), 6 steps, with BPDA through JPEG and bit-depth reduction using the identity in the
backward pass. Athalye et al. (ICML 2018) broke JPEG and bit-depth defences on classifiers with
BPDA, so two checks are run here:

  1. Epsilon sweep. The same attack at eps = 0.004, 2/255, 4/255, 8/255 and 16/255. Real
     robustness should fall smoothly as eps grows; masking shows as R that stays low at
     every budget.
  2. Differentiable surrogate. The backward pass goes through a differentiable approximation
     of the transform instead of the identity, while the forward pass is the real transform
     (BPDA with a faithful surrogate, Athalye et al. Sec. 4.1):
       jpeg-q   JFIF colour conversion, 4:2:0 chroma subsampling, 8x8 DCT, the IJG luminance and
                chrominance tables scaled to quality q, rounding replaced by
                round(x) + (x - round(x))^3 (Shin & Song, 2017), inverse DCT
       bit-n    the smooth staircase x - sin(2 pi L x) / (2 pi L), L = 2^n - 1
     Blur is differentiable and is attacked through its exact gradient in both modes.
     The surrogate's forward error against the real transform is recorded on every row.

E and R are defined exactly as in measure_rcm3. Rows are journalled per
(workload, level, res, eps, surrogate, steps) in rcm3_<workload>_adaptive.jsonl.
Run: python measure_adaptive.py --workload kitti --eps 0.004,2,4,8,16 --surrogate identity --steps 6
     (eps values above 1 are read as multiples of 1/255)"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

import measure_rcm2 as M2
import measure_rcm3 as R3

LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
CHROMA = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
          47, 66, 99, 99, 99, 99, 99, 99] + [99] * 32
SURROGATE_KEYS = {"jpeg-50": ("jpeg", 50), "jpeg-30": ("jpeg", 30), "bit-3": ("bits", 3)}


def _table(base, q):
    s = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
    return torch.tensor([min(255.0, max(1.0, math.floor((b * s + 50.0) / 100.0))) for b in base]).view(8, 8)


def _dct_matrix(dev):
    k = torch.arange(8, dtype=torch.float32, device=dev)
    m = torch.cos((2 * k[None, :] + 1) * k[:, None] * math.pi / 16.0)
    m[0] *= 1.0 / math.sqrt(2.0)
    return m * 0.5


def _soft_round(x):
    return torch.round(x) + (x - torch.round(x)) ** 3


def _blocks(c, fn):
    """Apply fn to every 8x8 block of a (H, W) plane whose sides are multiples of 8."""
    h, w = c.shape
    b = c.view(h // 8, 8, w // 8, 8).permute(0, 2, 1, 3)
    return fn(b).permute(0, 2, 1, 3).reshape(h, w)


def diff_jpeg(x, q):
    """Differentiable JPEG at quality q, x in [0, 1] with shape (3, H, W)."""
    dev = x.device
    h, w = x.shape[1:]
    ph, pw = (-h) % 16, (-w) % 16
    p = F.pad(x.unsqueeze(0), (0, pw, 0, ph), mode="replicate").squeeze(0) * 255.0
    r, g, b = p[0], p[1], p[2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    D = _dct_matrix(dev)
    ql, qc = _table(LUMA, q).to(dev), _table(CHROMA, q).to(dev)

    def code(plane, qt):
        def f(blk):
            c = D @ (blk - 128.0) @ D.T
            c = _soft_round(c / qt) * qt
            return D.T @ c @ D + 128.0
        return _blocks(plane, f)

    y = code(y, ql)
    sub = lambda c: F.avg_pool2d(c[None, None], 2)[0, 0]                      # noqa: E731
    up = lambda c: F.interpolate(c[None, None], scale_factor=2, mode="bilinear",  # noqa: E731
                                 align_corners=False)[0, 0]
    cb = up(code(sub(cb), qc))            # padded sides are multiples of 16, so chroma of 8
    cr = up(code(sub(cr), qc))
    r = y + 1.402 * (cr - 128.0)
    g = y - 0.344136 * (cb - 128.0) - 0.714136 * (cr - 128.0)
    b = y + 1.772 * (cb - 128.0)
    out = torch.stack([r, g, b])[:, :h, :w] / 255.0
    return out.clamp(0, 1)


def diff_bits(x, n):
    lv = float(2 ** n - 1)
    z = x.clamp(0, 1) * lv
    return (z - torch.sin(2 * math.pi * z) / (2 * math.pi)) / lv


def surrogate(key, x):
    kind, p = SURROGATE_KEYS[key]
    return diff_jpeg(x, p) if kind == "jpeg" else diff_bits(x, p)


_REAL_APPLY = M2.apply_tfm


def apply_diff(x, key, grad=False):
    """Forward: the real transform. Backward: the differentiable surrogate."""
    if not grad or key not in SURROGATE_KEYS:
        return _REAL_APPLY(x, key, grad)
    s = surrogate(key, x)
    with torch.no_grad():
        real = _REAL_APPLY(x, key)
    return s + (real - s).detach()


def fidelity(frames, cls, key, n=5):
    """Mean absolute forward error of the surrogate against the real transform, in 1/255 units."""
    if key not in SURROGATE_KEYS:
        return None
    errs = []
    for rec in frames[:n]:
        x, _ = R3.load(rec, 1.0)
        with torch.no_grad():
            errs.append(255.0 * (surrogate(key, x) - _REAL_APPLY(x, key)).abs().mean().item())
    return round(sum(errs) / len(errs), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="coco")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--eps", default="0.004,2,4,8,16")
    ap.add_argument("--levels", default="dense,pruned-75,jpeg50,jpeg30,bit3,blur10")
    ap.add_argument("--res", default="high")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--surrogate", choices=("identity", "diff"), default="identity")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    M2.apply_tfm = apply_diff if a.surrogate == "diff" else _REAL_APPLY
    epss = [float(e) / 255.0 if float(e) >= 1 else float(e) for e in a.eps.split(",")]
    os.makedirs(R3.RESULTS, exist_ok=True)
    journal = os.path.join(R3.RESULTS, "rcm3_%s_adaptive.jsonl" % a.workload)
    done = set()
    if os.path.exists(journal):
        for r in map(json.loads, filter(str.strip, open(journal, encoding="utf8"))):
            done.add((r["level"], r["res"], r["eps"], r["surrogate"], r["steps"]))
    frames, cls = R3.workload_frames(a.workload, a.n)
    levels = [l for l in R3.LEVELS if l[0] in a.levels.split(",")]
    scales = [s for s in R3.SCALES if s[0] in a.res.split(",")]
    print("%s: %d frames, eps %s, %d steps, surrogate %s"
          % (a.workload, len(frames), [round(e, 5) for e in epss], a.steps, a.surrogate), flush=True)
    for lname, base, sp, tfm in levels:
        model = None
        for rname, rel in scales:
            for eps in epss:
                key = (lname, rname, round(eps, 6), a.surrogate, a.steps)
                if key in done:
                    continue
                model = model or M2.build(base, sp)
                torch.manual_seed(R3.SEED)
                t0 = time.time()
                n_gt = n_clean = n_surv = 0
                per_frame = []
                for rec in frames:
                    x, s = R3.load(rec, rel)
                    tgt = R3.targets(rec, s, x.shape, cls)
                    if tgt is None:
                        continue
                    R3.pin(model, x)
                    n_gt += len(tgt["boxes"])
                    ch = R3.hits(model, x, tgt, tfm, cls)
                    n_clean += len(ch)
                    surv = R3.attack(model, x, tgt, eps, a.steps, tfm, 1, ch, cls) if ch else set()
                    n_surv += len(surv)
                    per_frame.append([len(tgt["boxes"]), len(ch), len(surv)])
                E = 1.0 - n_clean / max(1, n_gt)
                R = 1.0 - n_surv / max(1, n_clean)
                row = dict(workload=a.workload, cls=cls, level=lname, sparsity=sp, tfm=tfm, res=rname,
                           eps=round(eps, 6), eps_255=round(eps * 255.0, 3), surrogate=a.surrogate,
                           steps=a.steps, restarts=1, frames=len(per_frame), gt=n_gt, clean_hits=n_clean,
                           survived=n_surv, E=round(E, 4), R=round(R, 4),
                           surrogate_err_255=fidelity(frames, cls, tfm) if a.surrogate == "diff" else None,
                           per_frame=per_frame, secs=round(time.time() - t0, 1))
                with open(journal, "a", encoding="utf8") as jf:
                    jf.write(json.dumps(row) + "\n")
                    jf.flush()
                    os.fsync(jf.fileno())
                print("%-10s %-5s eps %5.2f/255  %-8s %2d steps  E %.3f  R %.3f  clean %5d  %6.0f s"
                      % (lname, rname, eps * 255, a.surrogate, a.steps, E, R, n_clean, time.time() - t0),
                      flush=True)


if __name__ == "__main__":
    main()
