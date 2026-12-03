"""measure_platform_gpu.py -- latency and energy of every configuration on a GPU edge server.

The laptop (measure_platform.py) measures the device tier (2 CPU threads) and a CPU edge tier.
This script measures an edge tier with a GPU (Kaggle, NVIDIA Tesla T4), with the same
configurations, frames, warm-up and window rules:
  lat_ms     per-frame wall-clock of front end + detector. The input transform runs where the
             laptop runs it (PIL/torch on the frame tensor); the detector runs on the GPU and the
             clock stops after torch.cuda.synchronize()
  energy_mj  GPU board energy per frame from nvidia-smi power.draw sampled every 50 ms over a
             window of at least MIN_SECS, gross and net of idle board power (idle bracketed
             between rows as on the laptop). Host CPU energy is not included.
  verif      measured cost of L1-L3 on this server (L2 screen on the GPU; L3 digest reads the
             weights back to host memory, as an attestation agent would)
Contention: --contention runs k = 1..4 concurrent streams on one GPU (dense/mid, COCO).
Run (through run_gpu.py's patches): python measure_platform_gpu.py --n 40"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("ARGUS_BUNDLE", HERE))
import run_gpu  # noqa: E402,F401  model, frames and paths on the GPU bundle
import torch  # noqa: E402

import measure_rcm2 as M2  # noqa: E402
import measure_rcm3 as R3  # noqa: E402
import verification as V  # noqa: E402

DEV = run_gpu.DEV
MIN_SECS, IDLE_SETTLE, IDLE_SECS = 10.0, 3.0, 10.0
OUT = os.path.join(R3.RESULTS, "platform_gpu.jsonl")
GPU = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]

_encode = V.encode
V.encode = lambda x: _encode(x.detach().cpu())


def _digest(model):
    h = hashlib.sha256()
    for t in model.state_dict().values():
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.digest()


V.weights_digest = _digest


class PowerMeter:
    """Board power (W) of one GPU from nvidia-smi, sampled every 50 ms in a background thread."""

    def start(self):
        self.samples, self.on = [], True
        self.p = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=power.draw",
                                   "--format=csv,noheader,nounits", "-lms", "50"],
                                  stdout=subprocess.PIPE, text=True, env=dict(os.environ))
        self.th = threading.Thread(target=self._run, daemon=True)
        self.t0 = time.perf_counter()
        self.th.start()

    def _run(self):
        for line in self.p.stdout:
            try:
                self.samples.append(float(line.strip()))
            except ValueError:
                pass

    def stop(self, median=False):
        t1 = time.perf_counter()
        self.p.terminate()
        self.p.wait()
        self.th.join(timeout=2)
        agg = statistics.median if median else statistics.fmean
        return (agg(self.samples) if self.samples else float("nan")), t1 - self.t0


def idle_power(pm):
    torch.cuda.synchronize()
    time.sleep(IDLE_SETTLE)
    pm.start()
    time.sleep(IDLE_SECS)
    return pm.stop(median=True)[0]


def run_once(model, x, tfm):
    t0 = time.perf_counter()
    R3.pin(model, x)
    with torch.no_grad():
        model([M2.apply_tfm(x, tfm)])
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0)


def profile(workload, n, pm, idle, done):
    frames, cls = R3.workload_frames(workload, n)
    cid = R3.COCO_ID[cls]
    for lname, base, sp, tfm in R3.LEVELS:
        model = None
        for rname, rel in R3.SCALES:
            if (workload, lname, rname, "edge") in done:
                continue
            model = model or M2.build(base, sp)
            model.eval()
            xs = [R3.load(rec, rel)[0] for rec in frames]
            for x in xs[:3]:
                run_once(model, x, tfm)
            lat = []
            idle_before = idle[0]
            pm.start()
            t_start = time.perf_counter()
            while not lat or time.perf_counter() - t_start < MIN_SECS:
                for x in xs:
                    lat.append(run_once(model, x, tfm))
            mean_w, secs = pm.stop()
            idle[0] = idle_power(pm)
            idle_w = 0.5 * (idle_before + idle[0])
            enc, size = [], []
            for x in xs[:10]:
                t0 = time.perf_counter()
                b = V.encode(x)
                enc.append(1000.0 * (time.perf_counter() - t0))
                size.append(len(b))
            ver = V.level_costs_ms(model, M2.apply_tfm(xs[0], tfm), cid, reps=5)
            s = sorted(lat)
            row = dict(workload=workload, level=lname, tfm=tfm, sparsity=sp, res=rname, tier="edge",
                       device="cuda:" + torch.cuda.get_device_name(0), n=len(lat), shape=list(xs[0].shape),
                       p50=round(s[len(s) // 2], 2), p95=round(s[int(0.95 * (len(s) - 1))], 2),
                       mean=round(statistics.fmean(lat), 2), lat_ms=[round(v, 2) for v in lat],
                       power_w=round(mean_w, 3), idle_w=round(idle_w, 3),
                       idle_before_w=round(idle_before, 3), idle_after_w=round(idle[0], 3),
                       window_s=round(secs, 2), power_source="nvidia-smi power.draw (GPU board)",
                       energy_mj=round(1000.0 * mean_w * secs / len(lat), 2),
                       energy_net_mj=round(1000.0 * (mean_w - idle_w) * secs / len(lat), 2),
                       jpeg_ms=round(statistics.fmean(enc), 2), jpeg_bytes=int(statistics.fmean(size)),
                       verif=ver)
            with open(OUT, "a") as f:
                f.write(json.dumps(row) + "\n")
            print("%-8s %-9s %-4s p50 %6.1f  p95 %6.1f ms  %6.0f mJ (net %5.0f)  L1 %.2f L2 %.1f L3 %.1f ms"
                  % (workload, lname, rname, row["p50"], row["p95"], row["energy_mj"], row["energy_net_mj"],
                     *ver["inc"][1:]), flush=True)


def worker(secs, out):
    frames, _ = R3.workload_frames("coco", 20)
    model = M2.build("mnv3", 0.0)
    model.eval()
    xs = [R3.load(r, 0.72)[0] for r in frames]
    lat, t_end, i = [], time.time() + secs, 0
    while time.time() < t_end:
        lat.append(run_once(model, xs[i % len(xs)], "none"))
        i += 1
    json.dump(lat[3:], open(out, "w"))


def contention(secs=60):
    res = []
    for k in (1, 2, 3, 4):
        outs = [os.path.join(R3.RESULTS, "_gcont_%d_%d.json" % (k, i)) for i in range(k)]
        ps = [subprocess.Popen([sys.executable, __file__, "--worker", str(secs), o]) for o in outs]
        for p in ps:
            p.wait()
        lat = sorted(v for o in outs for v in json.load(open(o)))
        for o in outs:
            os.remove(o)
        res.append(dict(k=k, n=len(lat), p50=round(lat[len(lat) // 2], 2),
                        p95=round(lat[int(0.95 * (len(lat) - 1))], 2), mean=round(statistics.fmean(lat), 2),
                        throughput_fps=round(len(lat) / secs, 3)))
        print(res[-1], flush=True)
    for r in res:
        r["slowdown"] = round(r["mean"] / res[0]["mean"], 3)
    json.dump(dict(config="dense/mid, COCO, one GPU", device=torch.cuda.get_device_name(0), secs=secs, rows=res),
              open(os.path.join(R3.RESULTS, "contention_gpu.json"), "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(float(sys.argv[2]), sys.argv[3])
        sys.exit()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--workloads", default="coco,visdrone,kitti,mot17")
    ap.add_argument("--contention", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.contention:
        contention()
        sys.exit()
    done = set()
    if os.path.exists(OUT):
        done = {(r["workload"], r["level"], r["res"], r["tier"]) for r in map(json.loads, filter(str.strip, open(OUT)))}
    pm = PowerMeter()
    idle = [idle_power(pm)]
    print("idle GPU board power %.2f W on %s" % (idle[0], torch.cuda.get_device_name(0)), flush=True)
    for w in a.workloads.split(","):
        profile(w, a.n, pm, idle, done)
