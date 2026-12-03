"""measured.py -- builds the configuration space and the verification model from measurements.

Import this module BEFORE argus / baselines / argus_v7: it sets the platform constants in
config (SLO, control interval, verification costs) that those modules bind at import time,
and then replaces the declared quantities with measured ones:

  x["E"], x["R"]       clean error and adaptive-PGD robustness cost       rcm3_<w>_pgd6.jsonl
  x["R_patch"]         robustness cost under the universal patch           rcm3_<w>_patch.jsonl
  x["linf"]            p95 front end + detector latency on the tier        platform.jsonl
  x["lat_samples"]     every measured per-frame latency (for realised latency)
  x["ginf"]            package energy per frame on the tier (mJ)           platform.jsonl
  x["lcomm"]           JPEG encode + payload over the link (+ WAN RTT for cloud)
  x["lver"], x["gver"] cumulative cost and energy of L0..L3 for this configuration
  DET[vector][v]       measured detection of each attack vector by level v
  DELTA[v]             equal-weight mean of DET over the four vectors (the controller's Delta)
  FPR[v]               clean frames rejected by level v (screen false positives)

Declared, not measured (stated in the paper): the four-vector threat mix (equal weights), the
load / bandwidth / attestation-lapse traces, the LAN base delay and the WAN round trip, and the
evidence map of the trust score."""
from __future__ import annotations

import json
import math
import os
import statistics

import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("ARGUS_RES") or os.path.join(HERE, "..", "results")
LAN_BASE_MS = 1.0
WAN_RTT_MS = 40.0
# ARGUS_RTABLE selects the robustness table (pgd6: main tables; worst: build_worst_table.py).
# ARGUS_EDGE=gpu takes the edge and cloud tiers, and verification, from the GPU edge server
# (platform_gpu.jsonl, contention_gpu.json); the device tier stays the laptop's 2-thread CPU.
RTABLE = os.environ.get("ARGUS_RTABLE", "pgd6")
EDGE = os.environ.get("ARGUS_EDGE", "cpu")
VECTORS = ("PGD", "Adv. patch", "Frame-inject", "Node-compromise")


def _jsonl(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf8") if l.strip()]


def platform_rows():
    rows = _jsonl("platform.jsonl")
    if EDGE == "gpu":
        rows = [r for r in rows if r["tier"] == "device"] + _jsonl("platform_gpu.jsonl")
    return rows


def setup(slo_ms, interval_ms):
    """Bind the platform constants before the controller modules are imported."""
    C.L_SLO_MS = float(slo_ms)
    C.CONTROL_INTERVAL_MS = float(interval_ms)


def detection(workload):
    """Measured detection by level, per vector, and the screen's false-positive rate."""
    crypto = json.load(open(os.path.join(RES, "verification_crypto.json")))
    scr = _jsonl("verification_screen_%s.jsonl" % workload)
    pat = _jsonl("rcm3_%s_patch.jsonl" % workload)
    # pooled over the measured configurations (sums of counts, not a mean of rates)
    tpr_pgd = sum(r["ada_flag"] for r in scr) / max(1, sum(r["ada_succ"] for r in scr))
    tpr_pgd_obl = sum(r["obl_flag"] for r in scr) / max(1, sum(r["obl_succ"] for r in scr))
    fpr = sum(r["clean_flag"] for r in scr) / max(1, sum(r["clean"] for r in scr))
    tpr_patch = sum(r["screen_flagged"] for r in pat) / max(1, sum(r["succ_frames"] for r in pat))
    inj = min(crypto["injection_forged_detected"], crypto["injection_tampered_detected"],
              crypto["injection_replay_detected"])
    comp = 1.0 if (crypto["compromise_layer_tamper_detected"] and crypto["compromise_model_swap_detected"]) else 0.0
    det = {"PGD": [0.0, 0.0, tpr_pgd, tpr_pgd],
           "Adv. patch": [0.0, 0.0, tpr_patch, tpr_patch],
           "Frame-inject": [0.0, inj, inj, inj],
           "Node-compromise": [0.0, 0.0, 0.0, comp]}
    delta = [sum(det[a][v] for a in VECTORS) / len(VECTORS) for v in range(4)]
    return dict(det=det, delta=delta, fpr=[0.0, 0.0, fpr, fpr], tpr_pgd_oblivious=tpr_pgd_obl,
                n_screen=sum(r["ada_succ"] for r in scr), n_patch=sum(r["succ_frames"] for r in pat))


def build_space(workload, bw_ref_mbps=20.0):
    """Configuration space of one workload: 7 levels x 3 resolutions x 3 tiers, every field measured."""
    rcm = {(r["level"], r["res"]): r for r in _jsonl("rcm3_%s_%s.jsonl" % (workload, RTABLE))}
    pat = {(r["level"], r["res"]): r for r in _jsonl("rcm3_%s_patch.jsonl" % workload)}
    plat = {(r["level"], r["res"], r["tier"]): r for r in platform_rows() if r["workload"] == workload}
    space = []
    for (lname, rname), m in sorted(rcm.items()):
        if (lname, rname, "edge") not in plat:
            continue
        pe = plat[(lname, rname, "edge")]
        ver = pe["verif"]
        p_edge_w = pe["power_w"]
        for tier in ("device", "edge", "cloud"):
            p = plat[(lname, rname, "device" if tier == "device" else "edge")]
            lcomm = 0.0
            if tier != "device":
                lcomm = p["jpeg_ms"] + LAN_BASE_MS + (WAN_RTT_MS if tier == "cloud" else 0.0)
            # shipping the frame to the edge for L2/L3 when inference stays on the device
            ship = 0.0 if tier != "device" else pe["jpeg_ms"] + LAN_BASE_MS
            inc = ver["inc"]
            lver = [0.0, inc[1], inc[1] + ship + inc[2], inc[1] + ship + inc[2] + inc[3] + WAN_RTT_MS]
            gver = [0.0, inc[1] * p_edge_w, (inc[1] + inc[2]) * p_edge_w, (inc[1] + inc[2] + inc[3]) * p_edge_w]
            space.append(dict(
                id="%s/%s/%s" % (lname, rname, tier), model=lname, res=rname, tier=tier,
                E=m["E"], R=m["R"], R_patch=pat.get((lname, rname), {}).get("R", float("nan")),
                linf=p["p95"], lat_samples=p["lat_ms"], ginf=p["energy_mj"],
                lcomm=round(lcomm, 2), payload_bytes=p["jpeg_bytes"],
                lver=[round(v, 2) for v in lver], gver=[round(g, 2) for g in gver]))
    return space


def install(workload):
    """Replace the declared verification model in argus.py with the measured one."""
    import argus as A
    d = detection(workload)
    A.delta = lambda v, eta=None, _d=d["delta"]: _d[v]
    # Residual risk over the four-vector mix. The manuscript's form pi(x)(1 - Delta(v)) assumes
    # one detection curve for every vector; with measured curves that differ by vector, the risk
    # is the vector mean of R_a(x)(1 - DET_a(v)), scaled by the trust deficit. It is still
    # non-increasing in v, which is all that Eq. (10) and the propositions use.
    det = d["det"]

    def r_vec(x):
        return {"PGD": x["R"], "Adv. patch": x["R_patch"], "Frame-inject": 1.0, "Node-compromise": 1.0}

    def residual_risk(x, v, tau_bar):
        r = r_vec(x)
        return (1.0 - tau_bar) * sum(r[a] * (1.0 - det[a][v]) for a in VECTORS) / len(VECTORS)

    def v_star(x, tau_bar, rho_max=C.RHO_MAX):
        for v in range(4):
            if residual_risk(x, v, tau_bar) <= rho_max:
                return v
        return 3

    A.residual_risk = residual_risk
    A.pi = lambda x, tau_bar: residual_risk(x, 0, tau_bar)
    A.v_star = v_star
    A.latency = lambda x, v: x["linf"] + x["lcomm"] + x["lver"][v]
    A.energy = lambda x, v: x["ginf"] + x["gver"][v]
    space = build_space(workload)
    # representative per-level cost (median over the space) for code paths that need one number
    C.VERIF_COST_MS = [statistics.median(x["lver"][v] for x in space) for v in range(4)]
    C.VERIF_ENERGY = [statistics.median(x["gver"][v] for x in space) for v in range(4)]
    A._L_REF = C.L_SLO_MS
    A._G_REF = max(x["ginf"] + x["gver"][3] for x in space)
    return space, d


def comm_at(x, bw_mbps):
    """Link time of configuration x at bandwidth bw (payload over the link), ms."""
    if x["tier"] == "device":
        return 0.0
    return x["lcomm"] + 8.0 * x["payload_bytes"] / (bw_mbps * 1000.0)


def contention_capacity():
    """Effective number of parallel edge workers, from the measured contention runs:
    the highest measured throughput times the single-stream mean service time."""
    js = json.load(open(os.path.join(RES, "contention_gpu.json" if EDGE == "gpu" else "contention.json")))
    s1 = js["rows"][0]["mean"]
    return max(r["throughput_fps"] for r in js["rows"]) * s1 / 1000.0
