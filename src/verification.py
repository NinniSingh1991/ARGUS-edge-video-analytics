"""verification.py -- the three Elastic Zero-Trust Verification levels as executable code.

The levels are cumulative: L2 runs L1's check as well, and L3 runs L1's and L2's.

  L1  device tier   signed-frame provenance. The camera signs (stream id, counter, SHA-256 of
                    the encoded frame) with Ed25519; the check verifies the signature and that
                    the counter is fresh. A frame injected or replayed on the link fails it
                    unless the adversary holds the camera key.
  L2  edge tier     L1 + adversarial-input screening by feature squeezing (Xu et al., NDSS 2018,
                    adapted to detection). The frame is squeezed (half resolution, 4-bit depth)
                    and passed through the same detector; a squeezed detection of the target
                    class with no primary detection at IoU >= 0.3 flags the frame.
  L3  cloud tier    L2 + attestation of the model artefact. The node re-hashes the weights it
                    holds in memory, signs a quote (nonce, digest) with its node key, and the
                    verifier checks the signature and compares the digest with the golden one.
                    A tampered model fails it unless the adversary holds the node key. The WAN
                    round trip to the verifier is emulated (WAN_RTT_MS) and reported separately.

Only the costs measured here, and the detection rates measured in measure_verification.py, enter
the controller. Nothing in this file is fitted."""
from __future__ import annotations

import hashlib
import io
import os
import struct
import time

import numpy as np
import torch
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from PIL import Image

WAN_RTT_MS = 40.0          # emulated round trip to the cloud verifier (declared, as before)
SCREEN_REL = 0.5           # squeezed pass at half the working resolution
SCREEN_BITS = 4            # bit depth of the squeezed pass
SCREEN_IOU = 0.3


def encode(x):
    """The frame as the camera ships it: 8-bit JPEG at quality 90."""
    a = (x.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


# ---------------------------------------------------------------- L1: signed-frame provenance
class Camera:
    def __init__(self, stream_id=0, key=None):
        self.key = key or Ed25519PrivateKey.generate()
        self.stream_id, self.counter = stream_id, 0

    def ship(self, payload):
        self.counter += 1
        msg = struct.pack(">IQ", self.stream_id, self.counter) + hashlib.sha256(payload).digest()
        return dict(payload=payload, counter=self.counter, sig=self.key.sign(msg))


class ProvenanceVerifier:
    def __init__(self, camera_pub, stream_id=0):
        self.pub, self.stream_id, self.last = camera_pub, stream_id, 0

    def check(self, pkt):
        msg = struct.pack(">IQ", self.stream_id, pkt["counter"]) + hashlib.sha256(pkt["payload"]).digest()
        try:
            self.pub.verify(pkt["sig"], msg)
        except InvalidSignature:
            return False
        if pkt["counter"] <= self.last:            # replayed or reordered frame
            return False
        self.last = pkt["counter"]
        return True


# ---------------------------------------------------------------- L2: feature-squeezing screen
def squeeze(x):
    h, w = x.shape[1:]
    s = torch.nn.functional.interpolate(x.unsqueeze(0), size=(max(32, round(h * SCREEN_REL)),
                                        max(32, round(w * SCREEN_REL))), mode="bilinear",
                                        align_corners=False).squeeze(0)
    lv = float(2 ** SCREEN_BITS - 1)
    return (s.clamp(0, 1) * lv).round() / lv


def _boxes(model, x, cls_id, th):
    h, w = x.shape[1:]
    model.transform.min_size, model.transform.max_size = (min(h, w),), max(h, w)
    with torch.no_grad():
        out = model([x])[0]
    keep = (out["labels"] == cls_id) & (out["scores"] >= th)
    return out["boxes"][keep]


def _iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return torch.zeros((len(a), len(b)))
    from torchvision.ops import box_iou
    return box_iou(a, b)


def screen(model, x_in, primary, cls_id, th=0.5):
    """True when the frame is flagged. `primary` are the boxes of the deployed pass, in the
    coordinates of x_in; the squeezed pass runs on a half-resolution copy of x_in."""
    sq = squeeze(x_in)
    sb = _boxes(model, sq, cls_id, th) / SCREEN_REL
    if len(sb) == 0:
        return False
    if len(primary) == 0:
        return True
    return bool((_iou(sb, primary).max(dim=1).values < SCREEN_IOU).any())


# ---------------------------------------------------------------- L3: model attestation
def weights_digest(model):
    h = hashlib.sha256()
    for t in model.state_dict().values():
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.digest()


class Node:
    def __init__(self, model, key=None):
        self.model, self.key = model, key or Ed25519PrivateKey.generate()

    def quote(self, nonce):
        d = weights_digest(self.model)
        return dict(nonce=nonce, digest=d, sig=self.key.sign(nonce + d))


class AttestationVerifier:
    def __init__(self, node_pub, golden):
        self.pub, self.golden = node_pub, golden

    def check(self, q, nonce):
        try:
            self.pub.verify(q["sig"], q["nonce"] + q["digest"])
        except InvalidSignature:
            return False
        return q["nonce"] == nonce and q["digest"] == self.golden


# ---------------------------------------------------------------- cost of each level
def level_costs_ms(model, x, cls_id, reps=20):
    """Measured compute cost of each level's own checks on frame x (ms, mean over reps).
    Returns the incremental cost of L1, L2 and L3 and the cumulative cost per level; the L3
    figure excludes WAN_RTT_MS, which is added by the caller as emulated network time."""
    cam = Camera()
    pv = ProvenanceVerifier(cam.key.public_key())
    node = Node(model)
    av = AttestationVerifier(node.key.public_key(), weights_digest(model))
    payload = encode(x)
    primary = _boxes(model, x, cls_id, 0.5)

    def t(fn):
        fn()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        return 1000.0 * (time.perf_counter() - t0) / reps

    c1 = t(lambda: pv.check(cam.ship(payload)) or True)
    c2 = t(lambda: screen(model, x, primary, cls_id))
    nonce = os.urandom(16)
    c3 = t(lambda: av.check(node.quote(nonce), nonce))
    return dict(inc=[0.0, c1, c2, c3], cum=[0.0, c1, c1 + c2, c1 + c2 + c3], wan_rtt_ms=WAN_RTT_MS)
