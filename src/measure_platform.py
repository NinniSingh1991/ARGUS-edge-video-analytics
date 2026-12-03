"""measure_platform.py -- measured latency and energy of every configuration on this laptop.

Run it on an idle machine (no other measurement running, mains power, fixed power plan).

Hardware: Intel Core Ultra 5 125U, 12 threads, CPU only. Two compute tiers are measured:
  device  2 PyTorch threads (a camera-class share of the CPU)
  edge    12 PyTorch threads (the whole CPU)
The cloud tier runs the edge measurement (the same CPU, so cloud compute is not faster than edge,
a conservative choice) plus an emulated WAN round trip. Communication for edge and cloud is the
measured JPEG encode time plus payload bytes over the scenario bandwidth, added by the controller.

Per (workload, level, res, tier) the script records, over N frames after 3 warm-up frames:
  lat_ms     per-frame wall-clock of front end + detector (p50, p95, mean, all samples)
  energy_mj  package energy per frame from Intel RAPL (Windows "Energy Meter" counter, sampled
             every 50 ms and integrated over a window of at least MIN_SECS), gross and net of
             idle power. Idle is measured between rows (IDLE_SETTLE s settle, then the median
             over IDLE_SECS s), and each row is netted against the mean of the idle readings
             just before and just after it. A single idle reading at start (the first version
             of this script) read 18.9 W against a true idle of about 5 W and gave negative
             net energy; that file is kept as results/platform_v1_single_idle.jsonl.
  payload    JPEG (q90) bytes and encode time of the frame at that resolution
Per (workload, res) it records the measured cost of verification levels L1-L3 (verification.py).
Contention: --contention runs k = 1..4 concurrent edge streams and records the latency slowdown.
Run: python measure_platform.py --n 40
     python measure_platform.py --contention"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time

import torch

import measure_rcm2 as M2
import measure_rcm3 as R3
import verification as V

TIERS = {"device": 2, "edge": 12}
MIN_SECS, IDLE_SETTLE, IDLE_SECS = 10.0, 3.0, 10.0
OUT = os.path.join(R3.RESULTS, "platform.jsonl")
ALL_LEVELS = list(R3.LEVELS) + [l for l in M2.LEVELS if l[0] == "median3"]


class PowerMeter:
    """Integrates RAPL package power (mW) sampled every `dt` seconds in a background thread."""

    def __init__(self, dt=0.05):
        import win32pdh
        self.pdh, self.dt = win32pdh, dt
        self.q = win32pdh.OpenQuery()
        self.c = win32pdh.AddEnglishCounter(self.q, r"\Energy Meter(RAPL_Package0_PKG)\Power")
        win32pdh.CollectQueryData(self.q)
        time.sleep(0.2)
        self.samples, self.on = [], False

    def _run(self):
        while self.on:
            self.pdh.CollectQueryData(self.q)
            try:
                p = self.pdh.GetFormattedCounterValue(self.c, self.pdh.PDH_FMT_DOUBLE)[1]
                self.samples.append((time.perf_counter(), p / 1000.0))
            except Exception:  # noqa: BLE001  counter not ready on this tick
                pass
            time.sleep(self.dt)

    def start(self):
        self.samples, self.on = [], True
        self.th = threading.Thread(target=self._run, daemon=True)
        self.t0 = time.perf_counter()
        self.th.start()

    def stop(self, median=False):
        self.on = False
        self.th.join()
        t1 = time.perf_counter()
        w = [p for _, p in self.samples]
        agg = statistics.median if median else statistics.fmean
        return (agg(w) if w else float("nan")), t1 - self.t0     # watts, seconds


def idle_power(pm):
    """Median package power of the idle machine; the median ignores short background spikes."""
    time.sleep(IDLE_SETTLE)
    pm.start()
    time.sleep(IDLE_SECS)
    return pm.stop(median=True)[0]


def power_mode():
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                           r"SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes")
        g = winreg.QueryValueEx(k, "ActiveOverlayAcPowerScheme")[0]
    except OSError:
        return "unknown"
    return {"ded574b5-45a0-4f42-8737-46345c09c238": "best performance",
            "00000000-0000-0000-0000-000000000000": "balanced"}.get(g.lower(), g)


def profile(workload, n, pm, idle, done):
    """`idle` is a one-item list holding the latest idle reading, carried across rows."""
    frames, cls = R3.workload_frames(workload, n)
    cid = R3.COCO_ID[cls]
    for lname, base, sp, tfm in ALL_LEVELS:
        model = None
        for rname, rel in R3.SCALES:
            for tier, th in TIERS.items():
                if (workload, lname, rname, tier) in done:
                    continue
                model = model or M2.build(base, sp)
                torch.set_num_threads(th)
                xs = [R3.load(rec, rel)[0] for rec in frames]
                for x in xs[:3]:
                    R3.pin(model, x)
                    with torch.no_grad():
                        model([M2.apply_tfm(x, tfm)])
                lat = []
                idle_before = idle[0]
                pm.start()
                t_start = time.perf_counter()
                while not lat or time.perf_counter() - t_start < MIN_SECS:    # whole passes only
                    for x in xs:
                        t0 = time.perf_counter()
                        R3.pin(model, x)
                        with torch.no_grad():
                            model([M2.apply_tfm(x, tfm)])
                        lat.append(1000.0 * (time.perf_counter() - t0))
                mean_w, secs = pm.stop()
                idle[0] = idle_power(pm)
                idle_w = 0.5 * (idle_before + idle[0])
                enc, size = [], []
                for x in xs[:10]:
                    t0 = time.perf_counter()
                    b = V.encode(x)
                    enc.append(1000.0 * (time.perf_counter() - t0))
                    size.append(len(b))
                ver = V.level_costs_ms(model, M2.apply_tfm(xs[0], tfm), cid, reps=5) if tier == "edge" else None
                s = sorted(lat)
                row = dict(workload=workload, level=lname, tfm=tfm, sparsity=sp, res=rname, tier=tier,
                           threads=th, n=len(lat), shape=list(xs[0].shape),
                           p50=round(s[len(s) // 2], 2), p95=round(s[int(0.95 * (len(s) - 1))], 2),
                           mean=round(statistics.fmean(lat), 2), lat_ms=[round(v, 2) for v in lat],
                           power_w=round(mean_w, 3), idle_w=round(idle_w, 3),
                           idle_before_w=round(idle_before, 3), idle_after_w=round(idle[0], 3),
                           window_s=round(secs, 2), power_mode=power_mode(),
                           energy_mj=round(1000.0 * mean_w * secs / len(lat), 2),
                           energy_net_mj=round(1000.0 * (mean_w - idle_w) * secs / len(lat), 2),
                           jpeg_ms=round(statistics.fmean(enc), 2), jpeg_bytes=int(statistics.fmean(size)),
                           verif=ver)
                with open(OUT, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print("%-8s %-9s %-4s %-6s p50 %7.1f  p95 %7.1f ms  %6.0f mJ (net %6.0f)  %s"
                      % (workload, lname, rname, tier, row["p50"], row["p95"], row["energy_mj"],
                         row["energy_net_mj"], "" if ver is None else
                         "L1 %.2f L2 %.1f L3 %.1f ms" % tuple(ver["inc"][1:])), flush=True)


def worker(k_threads, secs, out):
    """One concurrent edge stream: dense detector at mid resolution on COCO frames."""
    torch.set_num_threads(k_threads)
    frames, _ = R3.workload_frames("coco", 20)
    model = M2.build("mnv3", 0.0)
    xs = [R3.load(r, 0.72)[0] for r in frames]
    lat, t_end = [], time.time() + secs
    i = 0
    while time.time() < t_end:
        x = xs[i % len(xs)]
        i += 1
        t0 = time.perf_counter()
        R3.pin(model, x)
        with torch.no_grad():
            model([x])
        lat.append(1000.0 * (time.perf_counter() - t0))
    json.dump(lat[3:], open(out, "w"))


def contention(secs=60):
    res = []
    for k in (1, 2, 3, 4):
        outs = [os.path.join(R3.RESULTS, "_cont_%d_%d.json" % (k, i)) for i in range(k)]
        ps = [subprocess.Popen([sys.executable, __file__, "--worker", str(12 // k), str(secs), o]) for o in outs]
        for p in ps:
            p.wait()
        lat = sorted(v for o in outs for v in json.load(open(o)))
        for o in outs:
            os.remove(o)
        res.append(dict(k=k, threads_each=12 // k, n=len(lat), p50=round(lat[len(lat) // 2], 2),
                        p95=round(lat[int(0.95 * (len(lat) - 1))], 2), mean=round(statistics.fmean(lat), 2),
                        throughput_fps=round(len(lat) / secs, 3)))
        print(res[-1], flush=True)
    base = res[0]["mean"]
    for r in res:
        r["slowdown"] = round(r["mean"] / base, 3)
    json.dump(dict(config="dense/mid, COCO", secs=secs, rows=res),
              open(os.path.join(R3.RESULTS, "contention.json"), "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(int(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
        sys.exit()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--workloads", default="coco,visdrone,kitti,mot17")
    ap.add_argument("--contention", action="store_true")
    a = ap.parse_args()
    if a.contention:
        contention()
        sys.exit()
    done = set()
    if os.path.exists(OUT):
        done = {(r["workload"], r["level"], r["res"], r["tier"]) for r in map(json.loads, filter(str.strip, open(OUT)))}
    pm = PowerMeter()
    idle = [idle_power(pm)]
    print("idle package power %.2f W, power mode %s" % (idle[0], power_mode()), flush=True)
    for w in a.workloads.split(","):
        profile(w, a.n, pm, idle, done)
