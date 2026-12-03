"""build_worst_table.py -- the robustness cost table under the strongest measured attack.

For every (workload, level, res) R is the largest value measured at eps = 0.004 (about 1/255)
over every attack run on that configuration:
  pgd6       rcm3_<w>_pgd6.jsonl       identity BPDA, 6 steps, 200 frames (main tables)
  strong     rcm3_<w>_strong.jsonl     identity BPDA, 20 steps x 3 restarts, 100 frames (COCO, high)
  adaptive   rcm3_<w>_adaptive.jsonl   20 steps, identity BPDA and, for jpeg/bit-depth, the
                                       differentiable surrogate (measure_adaptive.py), 200 frames
E is the clean error of the pgd6 row (the same frames and the same evaluation path). The attack
that set R is recorded in R_src, and every candidate value in R_all.
Output: rcm3_<w>_worst.jsonl, read by measured.py when ARGUS_RTABLE=worst.
Run: python build_worst_table.py"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("ARGUS_RES") or os.path.join(HERE, "..", "results")
EPS = 0.004


def _jsonl(name):
    p = os.path.join(RES, name)
    return [json.loads(l) for l in open(p, encoding="utf8") if l.strip()] if os.path.exists(p) else []


def main():
    for w in ("coco", "visdrone", "kitti", "mot17"):
        base = {(r["level"], r["res"]): r for r in _jsonl("rcm3_%s_pgd6.jsonl" % w)}
        cand = {k: [("pgd6", r["R"])] for k, r in base.items()}
        for r in _jsonl("rcm3_%s_strong.jsonl" % w):
            if abs(r["eps"] - EPS) < 1e-9 and (r["level"], r["res"]) in cand:
                cand[(r["level"], r["res"])].append(("strong-20x3", r["R"]))
        for r in _jsonl("rcm3_%s_adaptive.jsonl" % w):
            if abs(r["eps"] - EPS) < 1e-6 and r["steps"] >= 20 and (r["level"], r["res"]) in cand:
                cand[(r["level"], r["res"])].append(("%s-%d" % (r["surrogate"], r["steps"]), r["R"]))
        out = os.path.join(RES, "rcm3_%s_worst.jsonl" % w)
        missing = []
        with open(out, "w", encoding="utf8") as f:
            for k in sorted(base):
                src, R = max(cand[k], key=lambda c: c[1])
                if len(cand[k]) == 1:
                    missing.append("%s/%s" % k)
                row = {kk: vv for kk, vv in base[k].items() if kk != "per_frame"}
                row.update(attack="worst", R=R, R_src=src, R_pgd6=base[k]["R"], R_all=dict(cand[k]))
                f.write(json.dumps(row) + "\n")
                print("%-9s %-9s %-4s R pgd6 %.3f -> worst %.3f (%s)" % (w, k[0], k[1], base[k]["R"], R, src))
        if missing:
            print("  %s: no 20-step row for %s" % (w, ", ".join(missing)))


if __name__ == "__main__":
    main()
