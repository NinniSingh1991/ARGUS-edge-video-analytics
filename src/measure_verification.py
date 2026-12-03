"""measure_verification.py -- measured detection of each attack vector by each verification level.

  frame injection   forged packets (attacker key), tampered payloads and replays, against L1
  node compromise   tampered resident weights (one layer perturbed, a swapped pruned model),
                    against L3 attestation
  PGD perturbation  against the L2 squeezing screen, under two attackers:
                      oblivious  the PGD of measure_rcm3, which does not know the screen
                      adaptive   joint PGD that also ascends the loss of the squeezed branch,
                                 so that both passes lose the object and nothing disagrees
                    The screen's false-positive rate is measured on the clean frames.

A PGD frame counts as a successful attack when it removes at least one clean hit; the screen's
true-positive rate is measured over successful attacks only, since an unsuccessful attack needs
no detection. Rows are journalled per (workload, level, res).
Run: python measure_verification.py --crypto
     python measure_verification.py --workload coco --n 60"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

import measure_rcm2 as M2
import measure_rcm3 as R3
import verification as V

RESULTS = R3.RESULTS
SCREEN_CONFIGS = [("dense", "high"), ("dense", "low"), ("jpeg30", "high"), ("jpeg30", "low"),
                  ("bit3", "high"), ("bit3", "low")]


def crypto_trials(n=1000):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    payload = os.urandom(60000)
    cam = V.Camera()
    pv = V.ProvenanceVerifier(cam.key.public_key())
    benign = sum(pv.check(cam.ship(payload)) for _ in range(n))
    forger = V.Camera(key=Ed25519PrivateKey.generate())
    caught_forged = caught_tamper = caught_replay = 0
    for _ in range(n):
        p = forger.ship(os.urandom(60000))
        p["counter"] = cam.counter + 1
        caught_forged += not pv.check(p)
        g = cam.ship(payload)
        t = dict(g, payload=os.urandom(60000))
        caught_tamper += not pv.check(t)
        pv.check(g)
        caught_replay += not pv.check(g)                # same packet again
    model = M2.build("mnv3", 0.0)
    golden = V.weights_digest(model)
    node = V.Node(model)
    av = V.AttestationVerifier(node.key.public_key(), golden)
    nonce = os.urandom(16)
    ok = av.check(node.quote(nonce), nonce)
    with torch.no_grad():                              # tamper one layer by 1e-3 of its scale
        w = model.roi_heads.box_predictor.cls_score.weight
        w.add_(1e-3 * w.abs().mean())
    tampered = not av.check(node.quote(nonce), nonce)
    swapped = V.Node(M2.build("mnv3", 0.75), key=node.key)
    swap = not av.check(swapped.quote(nonce), nonce)
    stale = not av.check(V.Node(M2.build("mnv3", 0.0), key=node.key).quote(os.urandom(16)), nonce)
    row = dict(kind="crypto", trials=n, benign_pass=benign / n,
               injection_forged_detected=caught_forged / n, injection_tampered_detected=caught_tamper / n,
               injection_replay_detected=caught_replay / n, attestation_clean_pass=ok,
               compromise_layer_tamper_detected=tampered, compromise_model_swap_detected=swap,
               attestation_stale_nonce_detected=stale)
    with open(os.path.join(RESULTS, "verification_crypto.json"), "w") as f:
        json.dump(row, f, indent=1)
    print(row)


def joint_pgd(model, x, tgt, eps, steps, tfm):
    """Adaptive against L2: ascend the loss of the deployed pass and of the squeezed pass."""
    alpha = max(eps / max(1, steps) * 2.0, 1e-3)
    delta = torch.zeros_like(x).uniform_(-eps, eps).requires_grad_(True)
    sq_tgt = dict(boxes=tgt["boxes"] * V.SCREEN_REL, labels=tgt["labels"])
    model.train()
    for mod in model.modules():
        if isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.Dropout)):
            mod.eval()
    h, w = x.shape[1:]
    for _ in range(steps):
        adv = (x + delta).clamp(0, 1)
        inp = M2.apply_tfm(adv, tfm, grad=True)
        model.transform.min_size, model.transform.max_size = (min(h, w),), max(h, w)
        l1 = sum(model([inp], [tgt]).values())
        s = torch.nn.functional.interpolate(inp.unsqueeze(0), size=(max(32, round(h * V.SCREEN_REL)),
                                            max(32, round(w * V.SCREEN_REL))), mode="bilinear",
                                            align_corners=False).squeeze(0)
        lv = float(2 ** V.SCREEN_BITS - 1)
        s = s + ((s.clamp(0, 1) * lv).round() / lv - s).detach()          # BPDA through quantisation
        sh, sw = s.shape[1:]
        model.transform.min_size, model.transform.max_size = (min(sh, sw),), max(sh, sw)
        l2 = sum(model([s], [sq_tgt]).values())
        g, = torch.autograd.grad(l1 + l2, delta)
        delta = (delta + alpha * g.sign()).clamp(-eps, eps).detach().requires_grad_(True)
    model.eval()
    return (x + delta).clamp(0, 1).detach()


def deployed_boxes(model, x, tfm, cls_id):
    return V._boxes(model, M2.apply_tfm(x, tfm), cls_id, M2.SCORE_TH)


def screen_rows(workload, n, eps=0.004, steps=6):
    journal = os.path.join(RESULTS, "verification_screen_%s.jsonl" % workload)
    done = set()
    if os.path.exists(journal):
        done = {(r["level"], r["res"]) for r in map(json.loads, filter(str.strip, open(journal)))}
    frames, cls = R3.workload_frames(workload, n)
    cid = R3.COCO_ID[cls]
    lv = {l[0]: l for l in R3.LEVELS}
    for lname, rname in SCREEN_CONFIGS:
        if (lname, rname) in done:
            continue
        _, base, sp, tfm = lv[lname]
        rel = dict(R3.SCALES)[rname]
        model = M2.build(base, sp)
        torch.manual_seed(R3.SEED)
        t0 = time.time()
        c = dict(clean=0, clean_flag=0, obl_succ=0, obl_flag=0, ada_succ=0, ada_flag=0)
        for rec in frames:
            x, s = R3.load(rec, rel)
            tgt = R3.targets(rec, s, x.shape, cls)
            if tgt is None:
                continue
            R3.pin(model, x)
            ch = R3.hits(model, x, tgt, tfm, cls)
            c["clean"] += 1
            c["clean_flag"] += V.screen(model, M2.apply_tfm(x, tfm), deployed_boxes(model, x, tfm, cid), cid)
            if not ch:
                continue
            for kind, make in (("obl", lambda: M2.pgd(model, x, tgt, eps, steps, tfm, adaptive=True)),
                               ("ada", lambda: joint_pgd(model, x, tgt, eps, steps, tfm))):
                R3.pin(model, x)
                xa = make()
                R3.pin(model, x)
                if len(ch - R3.hits(model, xa, tgt, tfm, cls)) == 0:
                    continue
                c[kind + "_succ"] += 1
                c[kind + "_flag"] += V.screen(model, M2.apply_tfm(xa, tfm), deployed_boxes(model, xa, tfm, cid), cid)
        row = dict(workload=workload, level=lname, res=rname, **c,
                   fpr=round(c["clean_flag"] / max(1, c["clean"]), 4),
                   tpr_oblivious=round(c["obl_flag"] / max(1, c["obl_succ"]), 4),
                   tpr_adaptive=round(c["ada_flag"] / max(1, c["ada_succ"]), 4),
                   secs=round(time.time() - t0, 1))
        with open(journal, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(row, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--crypto", action="store_true")
    ap.add_argument("--workload", default="")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.crypto:
        crypto_trials()
    if a.workload:
        screen_rows(a.workload, a.n)
