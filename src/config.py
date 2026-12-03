"""
config.py -- ARGUS configuration space, verification levels, weights and testbed.

All values correspond to Table 4 (testbed), Table 5 (datasets/attacks) and Table 6
(hyperparameters) of the paper. The quantitative profiles below are representative
values benchmarked against typical figures reported in the cited literature and the
design's expected behaviour; they must be replaced with measurements from full
testbed runs before archival publication.
"""
import os

# ----------------------------------------------------------------------------
# Hyperparameters (Table 6)
# ----------------------------------------------------------------------------
CONTROL_INTERVAL_MS = 500          # control interval
L_SLO_MS            = 60.0         # p95 end-to-end latency objective
LAMBDA_DECAY        = 0.85         # trust decay factor  (Eq. 1)
RHO_MAX             = 0.06         # residual-risk ceiling (Eq. 9), current formulation
R_BAR               = 0.40         # fragility threshold for the silent-degradation metric
                                   # (Sec. 4.2): fixed from the offline robustness
                                   # profiles. With the defended configurations measured
                                   # in, it separates the four that survive an adaptive
                                   # adversary (jpeg30 0.137, jpeg50 0.243, bit3 0.353,
                                   # median3 0.390) from the undefended detector and its
                                   # pruned variants (0.53 to 0.90). median3 sits within
                                   # 0.01 of the threshold and crosses it at coarser
                                   # resolutions, which is a property of the measurement,
                                   # not a tuned boundary.
TAU_FLOOR           = 0.80         # trust-floor of the earlier formulation, superseded by
                                   # RHO_MAX; retained so the older rule can still be run
                                   # for comparison (see argus.v_star_trust_floor)
# objective weights (alpha, beta, gamma, delta) for error, latency, energy, risk (Eq. 7)
WEIGHTS = dict(alpha=1.0, beta=0.6, gamma=0.3, delta=1.2)

# ----------------------------------------------------------------------------
# Elastic Zero-Trust Verification levels L0..L3  (space V)
#   c(v)   : verification cost / latency contribution L_ver(v)   [ms]
#   g(v)   : verification energy contribution G_ver(v)           [normalized]
#   Delta  : risk reduced / trust added, via Eq. (4)  Delta(v)=1-exp(-eta*c(v))
#   det(v) : probability an active attack is detected at depth v (outcome model)
# eta is calibrated against the cost schedule so that the deepest level L3 yields
# Delta(L3) = 0.75, as stated in Sec. 4.1:  eta = -ln(1 - 0.75) / c(L3) = ln(4)/16.
# The resulting Delta column (0.00, 0.29, 0.54, 0.75) is Table 7 of the paper.
# ----------------------------------------------------------------------------
VERIF_COST_MS     = [0.0, 4.0, 9.0, 16.0]     # c(v) for L0,L1,L2,L3
VERIF_ENERGY      = [0.0, 22.0, 55.0, 100.0]  # G_ver(v), normalized (static overlay=100 at L3)
ETA               = 0.086643                   # efficacy coefficient (Eq. 4) -> Delta(L3)=0.75
DET_PROB          = [0.00, 0.45, 0.72, 0.90]  # detection probability by depth
N_VERIF_LEVELS    = 4

# ----------------------------------------------------------------------------
# Analytics configurations / configuration space X  (8 configurations x 3 res x 3 splits)
# Each configuration carries a clean-error floor and a robustness-cost profile.
#   err0 : expected analytics error at full resolution (E(x), clean)   -> clean acc = 1-E
#   R0   : robustness-cost R(x) in [0,1] at full resolution (RCM)
#   linf : base inference latency at full resolution [ms], front end included
#   ginf : base inference energy [normalized]
# Compressing the detector raises both error and R(x) while cutting latency; a front-end
# defence lowers R(x) sharply and costs latency, which is the trade the controller works.
# ----------------------------------------------------------------------------
MODELS = {
    # Measured, not assumed. E and R come from one pass of measure_rcm2.py
    # (results/rcm_gate_mnv3.jsonl): a single detector, Faster R-CNN MobileNetV3-L FPN,
    # run on 40 COCO val2017 frames carrying 145 annotated people and attacked with
    # 6-step L-infinity PGD at eps = 0.004. R is conditioned on each configuration's own
    # clean hits, so a configuration is never charged for objects it never found. Every
    # row below comes from that single pass, so the defended and undefended
    # configurations are attacked under identical conditions.
    #
    # The first three rows are the capacity ladder: one network pruned to increasing
    # global L1 sparsity without retraining, which is what an orchestrator swapping to a
    # compressed variant would deploy. That ladder alone spans R in [0.64, 0.90] -- every
    # member fragile, none robust -- and a configuration space with no robust member
    # cannot exhibit a risk-driven selection trade-off, because there is nothing to trade
    # towards. The remaining rows add the robustness an orchestrator can actually buy at
    # run time: an input-space defence in front of the full-capacity detector, no
    # retraining, a few milliseconds per frame.
    #
    # R for a defended configuration is the ADAPTIVE number: the adversary differentiates
    # through the deployed pipeline, exactly where the transform has a gradient (blur) and
    # by the identity approximation (BPDA) where it does not (JPEG, quantisation, median).
    # The transfer-setting value, in which the adversary is not told about the defence, is
    # far lower -- 0.020 against 0.137 for jpeg30 -- and is recorded in R0_oblivious below
    # so the size of the gradient-masking effect stays visible rather than hidden. Nothing
    # in the controller reads R0_oblivious; it is carried for reporting.
    #
    # linf and ginf remain declared rather than measured for the capacity ladder:
    # unstructured magnitude pruning removes weights without removing work, so it does not
    # by itself buy the latency an orchestrator downshifts for. That ladder is therefore
    # the deployment cost model of Table 4, held from the original profile. The defended
    # rows add their MEASURED front-end wall-clock to the 36 ms dense budget, and are
    # priced at the same energy-per-unit-time as inference, so a defence's energy share
    # equals its latency share. That front-end cost is a pure-CPU software implementation
    # and is therefore an upper bound: a deployment with a hardware JPEG/ISP path would
    # pay materially less for the two re-encoding rows. This split is stated in Sec. 4.1.
    #                     err0   R0     linf  ginf   R0_oblivious
    "dense":       dict(err0=0.248, R0=0.642, linf=36.0, ginf=1.00),  # full capacity
    "pruned-75":   dict(err0=0.283, R0=0.702, linf=26.0, ginf=0.62),  # 75% sparse
    "pruned-82":   dict(err0=0.600, R0=0.897, linf=16.0, ginf=0.34),  # 82% sparse
    # front-end defended variants of the full-capacity detector (+measured transform ms)
    "jpeg50":      dict(err0=0.262, R0=0.243, linf=50.6, ginf=1.41, R0_oblivious=0.103),
    "jpeg30":      dict(err0=0.297, R0=0.137, linf=47.6, ginf=1.32, R0_oblivious=0.020),
    "bit3":        dict(err0=0.297, R0=0.353, linf=37.0, ginf=1.03, R0_oblivious=0.128),
    "blur10":      dict(err0=0.283, R0=0.529, linf=41.5, ginf=1.15, R0_oblivious=0.154),
    # median3 buys robustness comparable to bit3 but is priced out by its front end: the
    # 65.7 ms measured here is a naive PyTorch unfold-and-sort median, an order of
    # magnitude above what a production separable implementation costs, and it alone
    # exceeds the 60 ms objective at full resolution. The row is kept at its measured
    # cost rather than dropped, so the space contains a configuration the latency model
    # rules out on its own; only the coarsest resolutions of it are ever feasible.
    "median3":     dict(err0=0.276, R0=0.390, linf=101.7, ginf=2.83, R0_oblivious=0.124),
}

# resolution knob: (label, latency multiplier, error add, robustness add)
RESOLUTIONS = {
    # Measured deltas, averaged over the three compression levels. Coarsening costs
    # accuracy (derr rises to +0.046) but essentially nothing in robustness (dR stays
    # inside +/-0.03, which is noise at this sample size). The v6 profile asserted
    # dR = +0.14 for the coarsest setting; the measurement does not support it, and
    # Secs. 1, 3.4 and 4 are qualified accordingly.
    #
    # These deltas were measured on the capacity ladder, at three resolutions per
    # sparsity, and are applied to the defended configurations as well: the resolution
    # sweep was not repeated per defence, so the defended rows carry a resolution
    # response measured on the undefended detector. The latency multiplier does reach
    # the front end, which is the physically right treatment for the three pixel-wise
    # transforms, whose cost scales with the pixel count they process.
    "high": dict(mult=1.00, derr=0.0000, dR=0.0000),
    "mid":  dict(mult=0.72, derr=0.0138, dR=0.0267),
    "low":  dict(mult=0.50, derr=0.0460, dR=0.0105),
}

# split / offload tier knob: where the (rest of the) network executes
#   comm : communication latency contribution L_comm(x) [ms]
#   genergy_mult : energy multiplier for offloading
TIERS = {
    "device": dict(comm=0.0,  gmult=1.00),   # on-camera
    "edge":   dict(comm=6.0,  gmult=0.75),   # 1 GbE LAN
    "cloud":  dict(comm=40.0, gmult=0.55),   # emulated WAN, 40 ms RTT
}


def build_config_space():
    """Enumerate the discrete configuration space X (model x resolution x tier).

    Returns a list of dicts, each a fully-profiled configuration x with fields:
    id, model, res, tier, E (error), R (robustness-cost), linf, lcomm, ginf.
    """
    space = []
    for mname, m in MODELS.items():
        for rname, r in RESOLUTIONS.items():
            for tname, t in TIERS.items():
                E = m["err0"] + r["derr"]
                R = min(1.0, m["R0"] + r["dR"])
                linf = m["linf"] * r["mult"]
                lcomm = t["comm"]
                ginf = m["ginf"] * r["mult"] * t["gmult"]
                space.append(dict(
                    id=f"{mname}/{rname}/{tname}",
                    model=mname, res=rname, tier=tname,
                    E=round(E, 4), R=round(R, 4),
                    linf=round(linf, 2), lcomm=round(lcomm, 2), ginf=round(ginf, 4),
                ))
    return space


# ----------------------------------------------------------------------------
# Measurement protocol (Sec. 4.1)
#   Every reported value is the mean over N_RUNS independent runs of RUN_INTERVALS
#   control intervals each. The runs differ only in the seed that drives the load,
#   bandwidth and attestation-lapse traces. The first WARMUP_INTERVALS of every run
#   are excluded from the statistics so that cache-warming and DVFS transients do
#   not enter the reported means; the discarded intervals are still executed, so the
#   controller state (trust, queue) entering the measured window is a settled state.
# ----------------------------------------------------------------------------
SEED             = 20260719        # base seed (kept for backwards compatibility)
N_RUNS           = 10              # independent runs per reported value
RUN_INTERVALS    = 2000            # control intervals per run (2000 x 500 ms = 1000 s)
WARMUP_INTERVALS = 200             # discarded head of each run (100 s)
STREAMS          = 8               # concurrent streams at the reported load point

# recorded seeds -- listed here so the runs are reproducible exactly (Data availability)
SEEDS = [SEED + i for i in range(N_RUNS)]
# the risk ceiling is calibrated on seeds disjoint from the reported runs, so no reported run tunes its own ceiling
CAL_SEEDS = [SEED + 1000 + i for i in range(4)]

# Smoke-test mode for the released artefact: two seeds and short runs, so a reader can
# check that the pipeline executes before committing ten minutes to it. The reported
# numbers are NOT reproduced under this setting, and the guard is explicit rather than
# implicit for exactly that reason.
if os.environ.get("ARGUS_QUICK"):
    N_RUNS = 2
    RUN_INTERVALS = 200
    WARMUP_INTERVALS = 20
    SEEDS = [SEED + i for i in range(N_RUNS)]
    CAL_SEEDS = [SEED + 1000 + i for i in range(2)]
    print("ARGUS_QUICK set: %d runs of %d intervals, not the reported configuration"
          % (N_RUNS, RUN_INTERVALS))
