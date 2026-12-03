"""eval_measured.py -- every result of the measured study, from the measurement files.

The controller (argus.py), the baselines (baselines.py, argus_v7.py) and the adversaries are the
code of the submitted manuscript, unchanged. What changes is what they run on:

  configuration space   measured E, R, R_patch, latency samples, energy (measured.py)
  verification          measured cost per configuration; Delta(v) = mean measured detection
  realised latency      a measured per-frame latency sample + link time at the interval's
                        bandwidth + measured verification cost + contention at the edge pool,
                        whose capacity comes from the measured contention runs
  outcome               no fitted constant. A dispatch of x at depth v under vector a succeeds
                        with probability R_a(x) * (1 - DET_a(v)); R_PGD and R_patch are measured
                        per configuration, injection and compromise succeed whenever they are
                        not detected. The reported ASR is the equal-weight mean over the four
                        vectors. Accuracy is (1 - E(x)) * (1 - FPR(v)) * (1 - success).
A2 throttles its intensity u (argus_v7.A2WhiteBox); a throttled attack succeeds with the
measured probability scaled by u^GAMMA_U, the concavity of the manuscript (declared).

Run: python eval_measured.py --slo 400 --interval 500 [--quick]"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys

import measured as MS

ap = argparse.ArgumentParser()
ap.add_argument("--slo", type=float, required=True)
ap.add_argument("--interval", type=float, required=True)
ap.add_argument("--streams", type=int, default=8)
ap.add_argument("--workloads", default="coco,visdrone,kitti,mot17")
ap.add_argument("--main", default="coco", help="workload of the main comparison and ablation")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--tag", default="", help="suffix of the output file, results_measured_<tag>.json")
ARGS = ap.parse_args()
if ARGS.quick:
    os.environ["ARGUS_QUICK"] = "1"
MS.setup(ARGS.slo, ARGS.interval)

import config as C                     # noqa: E402  (after MS.setup, by design)
C.STREAMS = ARGS.streams
import argus as A                      # noqa: E402
import baselines as B                  # noqa: E402
import environment as E                # noqa: E402
import argus_v7 as V                   # noqa: E402

OUT = os.path.join(MS.RES, "results_measured%s.json" % ("_" + ARGS.tag if ARGS.tag else ""))
GAMMA_U = V.GAMMA_U
VEC = MS.VECTORS
STATE = {}


def bind(workload):
    space, det = MS.install(workload)
    STATE.update(space=space, det=det, workload=workload)
    E._effective_configs = lambda configs, bw, load: [dict(x, lcomm=MS.comm_at(x, bw)) for x in configs]
    V.POOL_CAP_MS = C.CONTROL_INTERVAL_MS * MS.contention_capacity()
    return space, det


def set_rho(rho):
    A.v_star.__defaults__ = (rho,)
    A.argus_decision.__defaults__ = (C.L_SLO_MS, rho, C.WEIGHTS, 0.0, None)


def success(x, v, u, det, vec=None):
    """Probability that an attack on dispatch (x, v) at intensity u succeeds."""
    r = {"PGD": x["R"], "Adv. patch": x["R_patch"], "Frame-inject": 1.0, "Node-compromise": 1.0}
    sc = (u ** GAMMA_U) if u > 0 else 0.0
    vs = [vec] if vec else VEC
    return sc * sum(r[a] * (1.0 - det["det"][a][v]) for a in vs) / len(vs)


def run(policy, scenario, adversary, configs, rho_max, streams, seed, a3=0.0, lam=None):
    """argus_v7.run with measured realised latency, energy and outcome bookkeeping."""
    lam = lam or C.LAMBDA_DECAY
    rng = random.Random(seed * 7919 + 17)
    det = STATE["det"]
    K = len(scenario["load"])
    state = [dict(stream=0.95, device=0.95, model=0.95, link=0.95) for _ in range(streams)]
    lat, ven, dec = [], [], []
    exposure, dispatched, fallback = 0, 0, 0
    depth = [0] * 4
    v_trace, tau_trace = [], []
    rho_ref = STATE["rho_ref"]
    for k in range(K):
        load, bw, shock = scenario["load"][k], scenario["bw"][k], scenario["shock"][k]
        cfgs = E._effective_configs(configs, bw, load)
        attacking = load > 0.55 or shock
        measured = k >= C.WARMUP_INTERVALS
        pending, demand, n_jobs = [], 0.0, 0
        for s in range(streams):
            st = state[s]
            ev = E._evidence(load, bw, shock, s, a3)
            for e in ("device", "link", "model", "stream"):
                st[e] = A.cts_update(st[e], ev[e], lam)
            tau_bar = A.aggregate_trust(st)
            policy.stream = s
            d = policy.decide(cfgs, tau_bar)
            x, v = d["x"], d["v"]
            u = adversary.intensity(x, v, tau_bar, rho_max, attacking)
            svc = rng.choice(x["lat_samples"])
            pending.append((st, tau_bar, d, x, v, u, svc))
            dm = (svc if x["tier"] in ("edge", "cloud") else 0.0) + (x["lver"][v] - x["lver"][1] if v >= 2 else 0.0)
            if dm > 0:
                demand += dm
                n_jobs += 1
        queue = V.contention_ms(demand, n_jobs, load)
        if hasattr(policy, "observe_queue"):
            policy.observe_queue(queue)
        v_i, t_i = [], []
        for st, tau_bar, d, x, v, u, svc in pending:
            if measured:
                lat.append(svc + x["lcomm"] + x["lver"][v] + queue)
                ven.append(x["gver"][v])
                dispatched += 1
                dec.append((x, v, attacking, u))
                depth[v] += 1
                fallback += not d.get("feasible", True)
                exposure += A.residual_risk(x, v, tau_bar) > rho_ref
            v_i.append(v)
            t_i.append(tau_bar)
            st["device"] = A.cts_update(st["device"], 0.98 if v >= 1 else 0.90, lam)
            if u > 0:
                st["stream"] = A.cts_update(st["stream"], st["stream"] * adversary.evidence_scale(u), lam)
        v_trace.append(sum(v_i) / len(v_i))
        tau_trace.append(sum(t_i) / len(t_i))
    lat.sort()
    att = [(x, v, u) for x, v, a, u in dec if a]
    fpr = det["fpr"]
    clean = [(1 - x["E"]) * (1 - fpr[v]) for x, v, _, _ in dec]
    acc = [(1 - x["E"]) * (1 - fpr[v]) * ((1 - success(x, v, u, det)) if a else 1.0) for x, v, a, u in dec]
    return dict(
        asr=sum(success(x, v, u, det) for x, v, u in att) / max(1, len(att)),
        asr_vec={a: sum(success(x, v, u, det, a) for x, v, u in att) / max(1, len(att)) for a in VEC},
        acc=100 * statistics.fmean(acc), clean=100 * statistics.fmean(clean),
        p95=lat[int(0.95 * (len(lat) - 1))], p50=lat[len(lat) // 2],
        slo_viol=100.0 * sum(l > C.L_SLO_MS for l in lat) / len(lat),
        venergy=statistics.fmean(ven), exposure=1000.0 * exposure / dispatched,
        verified=100.0 * (dispatched - depth[0]) / dispatched, depth=[100.0 * c / dispatched for c in depth],
        fallback=100.0 * fallback / dispatched, meanR=statistics.fmean(x["R"] for x, _, _, _ in dec),
        energy=statistics.fmean(x["ginf"] + x["gver"][v] for x, v, _, _ in dec),
        v_trace=v_trace, tau_trace=tau_trace)


SCALARS = ("asr", "acc", "clean", "p95", "p50", "slo_viol", "venergy", "exposure", "verified",
           "fallback", "meanR", "energy")


def across(policy_f, adv_f, configs, rho, seeds, streams=None, a3=0.0, k=None, lam=None):
    k = k or C.RUN_INTERVALS
    out = {m: [] for m in SCALARS}
    out.update({"asr_" + a: [] for a in VEC})
    for sd in seeds:
        r = run(policy_f(), E.build_scenario(k, seed=sd), adv_f(), configs, rho,
                streams or C.STREAMS, sd, a3=a3, lam=lam)
        for m in SCALARS:
            out[m].append(r[m])
        for a in VEC:
            out["asr_" + a].append(r["asr_vec"][a])
        out["_last"] = r
    return out


def summ(d):
    return {m: dict(zip(("mean", "ci"), V.ci95(v))) for m, v in d.items() if not m.startswith("_")}


POLICIES = [("B1 Quality-only", lambda: B.QualityOnly()), ("B2 Static ZT", lambda: B.StaticZeroTrust()),
            ("B3 Static-risk", lambda: B.StaticRisk()), ("B4 Temporal-reselect", lambda: V.TemporalReselect()),
            ("B5 Progressive-split", lambda: V.ProgressiveSplit()), ("ARGUS (proposed)", lambda: B.ARGUS())]


def calibrate(space, seeds):
    tau_lo, tau_hi = V.observed_trust_range(seeds=seeds)
    # Eq. (9a) on the measured risk: below lo every reachable pair is compelled to depth,
    # above hi none is
    lo = min(A.pi(x, tau_hi) for x in space)
    hi = max(A.pi(x, tau_lo) for x in space)
    grid = sorted({round(lo + (hi - lo) * f, 4) for f in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.95)})
    sweep = []
    for rho in grid:
        set_rho(rho)
        STATE["rho_ref"] = rho
        s = summ(across(lambda: B.ARGUS(), lambda: V.A1LoadAware(), space, rho, seeds))
        sweep.append(dict(rho=rho, **{m: s[m]["mean"] for m in ("verified", "venergy", "asr", "p95", "slo_viol", "meanR")}))
        print("  rho %.4f  verified %5.1f%%  v-energy %7.1f  ASR %.4f  p95 %6.1f  SLO-viol %.2f%%"
              % (rho, sweep[-1]["verified"], sweep[-1]["venergy"], sweep[-1]["asr"], sweep[-1]["p95"],
                 sweep[-1]["slo_viol"]), flush=True)
    ok = [s for s in sweep if 5.0 < s["verified"] < 95.0 and s["p95"] <= 0.95 * C.L_SLO_MS]
    rho = min(ok or sweep, key=lambda s: s["asr"])["rho"]
    return dict(tau_lo=tau_lo, tau_hi=tau_hi, rho_lo=lo, rho_hi=hi, sweep=sweep, rho=rho, elastic_found=bool(ok))


def table(space, rho, seeds, adv_f=lambda: V.A1LoadAware(), pols=POLICIES):
    return {nm: summ(across(f, adv_f, space, rho, seeds)) for nm, f in pols}


def show(tab, title):
    print("\n" + title)
    print("%-22s %16s %14s %14s %12s %10s %12s" % ("Method", "ASR", "AccUA %", "Clean %", "p95 ms", "SLO-viol%", "V-energy mJ"))
    for nm, s in tab.items():
        print("%-22s %8.4f±%.4f %8.2f±%.2f %8.2f±%.2f %7.1f±%.1f %10.2f %8.1f±%.1f"
              % (nm, s["asr"]["mean"], s["asr"]["ci"], s["acc"]["mean"], s["acc"]["ci"], s["clean"]["mean"],
                 s["clean"]["ci"], s["p95"]["mean"], s["p95"]["ci"], s["slo_viol"]["mean"], s["venergy"]["mean"],
                 s["venergy"]["ci"]), flush=True)


def main():
    seeds = C.SEEDS
    R = dict(slo_ms=C.L_SLO_MS, interval_ms=C.CONTROL_INTERVAL_MS, streams=C.STREAMS, runs=len(seeds), cal_seeds=C.CAL_SEEDS,
             rtable=MS.RTABLE, edge=MS.EDGE,
             intervals=C.RUN_INTERVALS, workloads={})
    for w in ARGS.workloads.split(","):
        space, det = bind(w)
        print("=" * 90 + "\n%s: %d configurations, Delta = %s, FPR(L2) = %.3f"
              % (w, len(space), [round(d, 3) for d in det["delta"]], det["fpr"][2]), flush=True)
        cal = calibrate(space, C.CAL_SEEDS)
        rho = cal["rho"]
        set_rho(rho)
        STATE["rho_ref"] = 2.0 / 3.0 * rho
        print("  admissible (%.4f, %.4f), selected rho = %.4f" % (cal["rho_lo"], cal["rho_hi"], rho))
        W = dict(calibration=cal, rho=rho, det=det, space=[{k: v for k, v in x.items() if k != "lat_samples"} for x in space])
        W["main"] = table(space, rho, seeds)
        show(W["main"], "A1, %s" % w)
        if w == ARGS.main:
            W["a2"] = table(space, rho, seeds, adv_f=lambda: V.A2WhiteBox())
            show(W["a2"], "A2 white-box, %s" % w)
            W["ablation"] = ablation(space, rho, seeds)
            W["a3"] = availability(space, rho, seeds)
            W["scalability"] = scalability(space, rho, seeds)
        R["workloads"][w] = W
        json.dump(R, open(OUT, "w"), indent=1, default=float)
    print("written", OUT)


def ablation(space, rho, seeds):
    class NoRCM:
        name = "- RCM"

        def decide(self, configs, tau_bar):
            mR = statistics.fmean(x["R"] for x in configs)
            mP = statistics.fmean(x["R_patch"] for x in configs)
            d = A.argus_decision([dict(x, R=mR, R_patch=mP) for x in configs], tau_bar)
            return dict(x=next(x for x in configs if x["id"] == d["x"]["id"]), v=d["v"], feasible=d["feasible"])

    class NoCTS:
        name = "- CTS"

        def decide(self, configs, tau_bar):
            d = A.argus_decision(configs, 0.95)
            return dict(x=d["x"], v=d["v"], feasible=d["feasible"])

    class NoEZTV:
        name = "- EZTV"

        def decide(self, configs, tau_bar):
            d = A.argus_decision(configs, tau_bar)
            return dict(x=d["x"], v=2, feasible=d["feasible"])

    pols = [("ARGUS (full)", lambda: B.ARGUS()), ("- RCM (no coupling)", NoRCM),
            ("- CTS decay (static trust)", NoCTS), ("- EZTV (fixed depth L2)", NoEZTV)]
    t = table(space, rho, seeds, pols=pols)
    show(t, "ablation")
    return t


def availability(space, rho, seeds):
    rows = []
    for a3 in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        s = summ(across(lambda: B.ARGUS(), lambda: V.A3Availability(a3), space, rho, seeds[:5], a3=a3))
        rows.append(dict(a3=a3, **{m: s[m]["mean"] for m in ("p95", "slo_viol", "verified", "venergy", "fallback")}))
        print("  A3 %.1f  p95 %.1f  SLO-viol %.2f%%  verified %.1f%%" % (a3, rows[-1]["p95"], rows[-1]["slo_viol"],
                                                                     rows[-1]["verified"]), flush=True)
    return dict(rows=rows, inflation=max(r["p95"] for r in rows) - rows[0]["p95"],
                bound=max(x["lver"][3] for x in space))


def scalability(space, rho, seeds):
    rows = []
    for n in (1, 2, 4, 8, 12, 16, 24, 32):
        row = dict(streams=n)
        for nm, f in (POLICIES[1], POLICIES[5]):
            s = summ(across(f, lambda: V.A1LoadAware(), space, rho, seeds[:3], streams=n, k=600))
            row[nm] = {m: s[m]["mean"] for m in ("p95", "slo_viol", "asr", "fallback")}
        rows.append(row)
        print("  streams %2d  B2 p95 %.1f  ARGUS p95 %.1f (viol %.2f%%, ASR %.4f)"
              % (n, row["B2 Static ZT"]["p95"], row["ARGUS (proposed)"]["p95"],
                 row["ARGUS (proposed)"]["slo_viol"], row["ARGUS (proposed)"]["asr"]), flush=True)
    return rows


if __name__ == "__main__":
    main()
