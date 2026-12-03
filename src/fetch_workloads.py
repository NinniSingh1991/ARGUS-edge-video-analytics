"""Fetch the three real workloads that replace the declared profiles W1-W3.

  W1 aerial    VisDrone2019-DET val      (Voxel51 mirror on Hugging Face, CC BY-SA 3.0)  class: car
  W2 traffic   KITTI object, training    (avg-kitti S3, CC BY-NC-SA 3.0)                   class: car
  W3 tracking  MOT17Det, training        (motchallenge.net, CC BY-NC-SA 3.0)               class: person

Only the sampled frames are downloaded. The KITTI and MOT17 archives are read in place with HTTP
range requests, so a 12.6 GB zip costs its central directory plus the chosen members.
Frames are drawn with a fixed seed from those that contain at least one object of the target class,
and spread over sequences for MOT17 so that consecutive near-duplicate frames are not sampled.
Each workload is written as data/<name>/frames/*.jpg plus data/<name>/index.json, in the same
record format as the COCO loader: {id, file, boxes [x, y, w, h] in pixels, label}.
Run: python fetch_workloads.py --n 200"""
import argparse
import io
import json
import os
import random
import time
import urllib.request
import zipfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
SEED = 20261024


class HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        with self._open(req) as r:
            self.size = int(r.headers["Content-Length"])

    @staticmethod
    def _open(req):
        for k in range(6):
            try:
                return urllib.request.urlopen(req, timeout=120)
            except Exception:  # noqa: BLE001  transient network errors are retried
                if k == 5:
                    raise
                time.sleep(5 * (k + 1))

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        req = urllib.request.Request(self.url, headers={"Range": "bytes=%d-%d" % (self.pos, end)})
        with self._open(req) as r:
            b = r.read()
        self.pos += len(b)
        return b

    def readinto(self, buf):
        b = self.read(len(buf))
        buf[:len(b)] = b
        return len(b)


def get(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    for k in range(6):
        try:
            with urllib.request.urlopen(url, timeout=300) as r, open(path + ".part", "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            os.replace(path + ".part", path)
            return path
        except Exception:  # noqa: BLE001
            if k == 5:
                raise
            time.sleep(5 * (k + 1))


TRAIN = False   # --train: 40 frames disjoint from the evaluation sample, for patch training


def choose(pool, n, name, key):
    """The evaluation sample, or with --train a disjoint sample drawn with the next seed."""
    if not TRAIN:
        return random.Random(SEED).sample(pool, n)
    ev = {f["id"] for f in json.load(open(os.path.join(ROOT, name, "index.json"), encoding="utf8"))["frames"]}
    rest = [p for p in pool if key(p) not in ev]
    return random.Random(SEED + 1).sample(rest, 40)


def write_index(name, recs, cls):
    d = os.path.join(ROOT, name)
    with open(os.path.join(d, "train_index.json" if TRAIN else "index.json"), "w", encoding="utf8") as f:
        json.dump(dict(workload=name, target_class=cls, n=len(recs), seed=SEED, frames=recs), f, indent=0)
    print("%s: %d frames, %d boxes" % (name, len(recs), sum(len(r["boxes"]) for r in recs)))


def visdrone(n):
    d = os.path.join(ROOT, "visdrone")
    os.makedirs(os.path.join(d, "frames"), exist_ok=True)
    s = json.load(open(os.path.join(d, "samples.json"), encoding="utf8"))["samples"]
    pool = []
    for x in s:
        if "val" not in x["tags"]:
            continue
        W, H = x["metadata"]["width"], x["metadata"]["height"]
        b = [[bb[0] * W, bb[1] * H, bb[2] * W, bb[3] * H] for bb in
             (det["bounding_box"] for det in x["ground_truth"]["detections"] if det["label"] == "car")]
        if b:
            pool.append((x["filepath"], b))
    pool.sort()
    pick = choose(pool, n, "visdrone", lambda p: os.path.basename(p[0]))
    recs = []
    for fp, b in pick:
        out = os.path.join(d, "frames", os.path.basename(fp))
        get("https://huggingface.co/datasets/Voxel51/VisDrone2019-DET/resolve/main/" + fp, out)
        recs.append(dict(id=os.path.basename(fp), file=out, boxes=b, label=1))
    write_index("visdrone", recs, "car")


def kitti(n):
    d = os.path.join(ROOT, "kitti")
    os.makedirs(os.path.join(d, "frames"), exist_ok=True)
    lab = get("https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip",
              os.path.join(d, "data_object_label_2.zip"))
    pool = []
    with zipfile.ZipFile(lab) as z:
        for nm in sorted(z.namelist()):
            if not nm.endswith(".txt"):
                continue
            b = []
            for line in z.read(nm).decode().splitlines():
                p = line.split()
                if p and p[0] == "Car":
                    x0, y0, x1, y1 = map(float, p[4:8])
                    b.append([x0, y0, x1 - x0, y1 - y0])
            if b:
                pool.append((os.path.basename(nm)[:-4], b))
    pick = choose(pool, n, "kitti", lambda p: p[0])
    z = zipfile.ZipFile(HttpFile("https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip"))
    recs = []
    for fid, b in pick:
        out = os.path.join(d, "frames", fid + ".png")
        if not os.path.exists(out):
            with open(out, "wb") as f:
                f.write(z.read("training/image_2/%s.png" % fid))
        recs.append(dict(id=fid, file=out, boxes=b, label=1))
    write_index("kitti", recs, "car")


def mot17(n):
    d = os.path.join(ROOT, "mot17")
    os.makedirs(os.path.join(d, "frames"), exist_ok=True)
    z = zipfile.ZipFile(HttpFile("https://motchallenge.net/data/MOT17Det.zip"))
    names = z.namelist()
    gts = sorted(nm for nm in names if nm.startswith("train/") and nm.endswith("gt/gt.txt"))
    per = {}
    for g in gts:
        seq = g.split("/")[1]
        boxes = {}
        for line in z.read(g).decode().splitlines():
            p = line.split(",")
            # MOTChallenge gt: frame, id, x, y, w, h, consider flag, class, visibility; class 1 = pedestrian
            if int(p[6]) == 1 and int(p[7]) == 1 and float(p[8]) >= 0.25:
                boxes.setdefault(int(p[0]), []).append([float(v) for v in p[2:6]])
        per[seq] = boxes
    rng = random.Random(SEED)
    k = -(-n // len(per))
    pick = []
    for seq in sorted(per):
        fr = sorted(per[seq])
        stride = max(1, len(fr) // k)
        cand = fr[::stride]
        pick += [(seq, f) for f in sorted(rng.sample(cand, min(k, len(cand))))]
    pick = sorted(rng.sample(pick, n)) if not TRAIN else sorted(
        choose(sorted((s, f) for s in per for f in per[s]), n, "mot17", lambda p: "%s_%06d" % p))
    recs = []
    for seq, f in pick:
        out = os.path.join(d, "frames", "%s_%06d.jpg" % (seq, f))
        if not os.path.exists(out):
            with open(out, "wb") as fh:
                fh.write(z.read("train/%s/img1/%06d.jpg" % (seq, f)))
        recs.append(dict(id="%s_%06d" % (seq, f), file=out, boxes=per[seq][f], label=1))
    write_index("mot17", recs, "person")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--only", default="visdrone,kitti,mot17")
    ap.add_argument("--train", action="store_true")
    a = ap.parse_args()
    TRAIN = a.train
    for w in a.only.split(","):
        globals()[w](a.n)
