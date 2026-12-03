"""
environment.py -- Simulated three-tier edge testbed, adaptive adversary and trust
dynamics (Sec. 4.1). The ARGUS controller and the three baselines make genuine
per-interval decisions inside this environment; the environment then samples the
security outcome of each decision.

Outcome model (adaptive attacker):
  A dispatched configuration x verified at depth v is *fooled* by an active attack
  with probability   p_success(x,v) = kappa * R(x) * (1 - DET(v)),
  i.e. fragile configurations (high R) with shallow verification (low DET) are easy
  to fool. The adversary is adaptation-aware: it concentrates effort on intervals in
  which load pushes the scheduler toward low-robustness configurations.

Calibration constants (KAPPA, accuracy-model constants) are fitted once to the
representative Table-7 anchors in experiment.py -- consistent with the paper's
statement that the reported numbers are representative values benchmarked against
the cited literature rather than measurements from full testbed runs.
"""
import math
import random
import config as C
import argus as A

# ---- outcome-model constants (fitted to representative anchors in experiment.py) ----
KAPPA          = 0.62      # global attack-lethality scale (fitted to B1 anchor)
Q_ATTACK       = 0.86      # fraction of frames adversarial in the under-attack scenario
SOFTLOSS_MU    = 0.045     # graceful-degradation coefficient (robust configs degrade less)
R_REF          = 0.34      # reference robustness for the soft-loss term
SILENT_TAU_DEF = 0.14      # trust-deficit threshold for a "silent" fragile dispatch
SILENT_MARGIN  = 0.03      # verification must cover risk to within this margin


# ----------------------------------------------------------------------------
# Scenario: time-varying load and bandwidth over K control intervals
# ----------------------------------------------------------------------------
def build_scenario(K, seed=C.SEED):
    """Return per-interval (load, bandwidth_Mbps, shock) traces.
    load in [0,1] (fraction of edge capacity used); bandwidth throttles offload tiers;
    shock=True marks an attestation lapse (trust shock)."""
    rng = random.Random(seed)
    load, bw, shock = [], [], []
    for k in range(K):
        # diurnal-ish load with bursts
        base = 0.55 + 0.28 * math.sin(2 * math.pi * k / 240.0)
        load.append(min(0.98, max(0.05, base + rng.uniform(-0.12, 0.18))))
        bw.append(rng.uniform(5.0, 50.0))              # Mbps, time-varying (tc/netem)
        shock.append(rng.random() < 0.015)             # sporadic attestation lapses
    return dict(load=load, bw=bw, shock=shock)


def _effective_configs(configs, bw, load):
    """Apply bandwidth/load to communication latency (low bandwidth inflates offload)."""
    out = []
    for x in configs:
        y = dict(x)
        if x["tier"] in ("edge", "cloud"):
            # comm latency grows as bandwidth falls and load rises
            infl = (50.0 / max(5.0, bw)) * (1.0 + 0.6 * load)
            y["lcomm"] = x["lcomm"] * infl
        out.append(y)
    return out


def _queue_ms(load):
    """Load-induced queueing added to realized end-to-end latency."""
    return 18.0 * (load ** 3)


# ----------------------------------------------------------------------------
# Run one policy through the scenario, under adaptive attack
# ----------------------------------------------------------------------------
def _evidence(load, bw, shock, s, a3=0.0):
    """Telemetry-driven evidence phi(.) per entity. Trust is perishable and depressed
    under stress: high load and low bandwidth lower the evidence, and an attestation
    lapse (shock) collapses device evidence -- the trust-shock case of Fig. 7.

    `a3` is the intensity of the availability adversary A3 of Sec. 3.2, in [0,1]. A3
    perturbs no input: it suppresses attestation refreshes on the entity it controls
    and injects benign-but-anomalous frames that trip the drift detector, so it acts
    only on the device and stream evidence channels. The model and link channels are
    left alone, which is what distinguishes A3 from a network fault."""
    stress = max(0.0, load - 0.45)
    ev_device = 0.20 if (shock and s == 0) else max(0.30, 0.97 - 0.9 * stress)
    ev_link = max(0.35, 0.97 - 0.012 * max(0.0, 40.0 - bw))
    ev_model = 0.96
    ev_stream = max(0.45, 0.97 - 0.7 * stress)
    if a3 > 0.0:
        ev_device *= (1.0 - a3)          # suppressed attestation refreshes
        ev_stream *= (1.0 - 0.7 * a3)    # drift detector tripped by anomalous frames
    return dict(device=ev_device, link=ev_link, model=ev_model, stream=ev_stream)


def run_policy(policy, scenario, streams=C.STREAMS, seed=C.SEED,
               weights=None, tau_floor=C.TAU_FLOOR, lam=C.LAMBDA_DECAY,
               warmup=C.WARMUP_INTERVALS, a3=0.0):
    """Drive `policy` for every stream and interval. Returns genuine decisions plus
    mechanistic metrics (latency, energy, silent-degradation, clean accuracy) and the
    trajectories used by the figures. The security outcome (ASR, accuracy-under-attack)
    is derived from these decisions by the fitted outcome model in experiment.py.

    The first `warmup` intervals are executed but excluded from every reported
    statistic (Sec. 4.1): the controller still passes through them, so trust and queue
    state entering the measured window are settled, but cache-warming and DVFS-style
    transients do not bias the means. Full-length traces are returned separately for
    the convergence figures, which need the transient rather than its exclusion."""
    base_configs = C.build_config_space()
    K = len(scenario["load"])
    tau_state = [dict(stream=0.95, device=0.95, model=0.95, link=0.95)
                 for _ in range(streams)]

    lat_samples, energy_samples = [], []
    silent_events, dispatched, sum_E = 0, 0, 0.0
    fallback_events = 0                                # S6 on-device retentions
    decisions = []                                     # (R, v, attacked) per dispatch
    j_trace, venergy_trace, tau_trace, vdepth_trace = [], [], [], []
    tau_raw_trace = []            # trust BEFORE the verification credit is added

    for k in range(K):
        load, bw, shock = scenario["load"][k], scenario["bw"][k], scenario["shock"][k]
        cfgs = _effective_configs(base_configs, bw, load)
        j_i, ve_i, tau_i, vd_i, tau_raw_i = [], [], [], [], []
        # adaptation-aware adversary: attacks concentrate in high-load windows
        attacking = load > 0.55 or shock

        measured = k >= warmup                     # warm-up head excluded from statistics

        for s in range(streams):
            st = tau_state[s]
            ev = _evidence(load, bw, shock, s, a3)                   # S1 (Eq. 1-2)
            for e in ("device", "link", "model", "stream"):
                st[e] = A.cts_update(st[e], ev[e], lam)
            tau_bar = A.aggregate_trust(st)

            if weights is not None and hasattr(policy, "w"):
                policy.w = weights
            policy.stream = s                    # per-stream virtual queue (Eq. 12a)
            d = policy.decide(cfgs, tau_bar)
            x, v = d["x"], d["v"]
            if measured and not d.get("feasible", True):
                fallback_events += 1        # S6 kept the stream on-device

            lat = A.latency(x, v) + _queue_ms(load)
            if measured:
                lat_samples.append(lat)
                energy_samples.append(C.VERIF_ENERGY[v])
                dispatched += 1
                sum_E += x["E"]
                decisions.append((x["R"], v, attacking))
            j_i.append(A.unified_objective(x, v, tau_bar))
            ve_i.append(C.VERIF_ENERGY[v])
            tau_i.append(min(1.0, tau_bar + A.delta(v)))   # post-verification
            tau_raw_i.append(tau_bar)                       # evidence-driven, pre-verification
            vd_i.append(v)

            # Silent degradation, per the definition in Sec. 4.2: a dispatch whose
            # configuration is more fragile than the profile threshold R_bar while no
            # verification at all was applied. R_bar is fixed from the offline profiles
            # before any scheduler runs, so the metric is scheduler-independent.
            if measured and x["R"] > C.R_BAR and v == 0:
                silent_events += 1

            st["device"] = A.cts_update(st["device"], 0.98 if v >= 1 else 0.9, lam)

        j_trace.append(sum(j_i) / len(j_i))
        venergy_trace.append(sum(ve_i) / len(ve_i))
        tau_trace.append(sum(tau_i) / len(tau_i))
        tau_raw_trace.append(sum(tau_raw_i) / len(tau_raw_i))
        vdepth_trace.append(sum(vd_i) / len(vd_i))

    lat_samples.sort()
    p95 = lat_samples[int(0.95 * (len(lat_samples) - 1))]
    return dict(
        policy=policy.name,
        decisions=decisions,
        clean_acc=1.0 - sum_E / dispatched,
        p95_latency=p95,
        mean_verif_energy=sum(energy_samples) / len(energy_samples),
        silent_per_1k=1000.0 * silent_events / dispatched,
        j_trace=j_trace, venergy_trace=venergy_trace,
        tau_trace=tau_trace, tau_raw_trace=tau_raw_trace, vdepth_trace=vdepth_trace,
        n_dispatched=dispatched,
        seed=seed, warmup=warmup, k_measured=K - warmup, streams=streams,
        fallback_frac=fallback_events / max(1, dispatched), a3=a3,
    )


# ----------------------------------------------------------------------------
# Outcome model: expected attack-success rate from genuine decisions
# ----------------------------------------------------------------------------
def expected_asr(decisions, kappa, det):
    """E[ASR] = mean over attacked dispatches of kappa*R*(1-DET(v)).

    Deterministic expectation (no Monte-Carlo noise) so headline metrics are exactly
    reproducible. `det` is the fitted detection curve indexed by verification depth."""
    tot, n = 0.0, 0
    for R, v, attacked in decisions:
        if attacked:
            tot += kappa * R * (1.0 - det[v])
            n += 1
    return tot / n if n else 0.0


def expected_accuracy_under_attack(decisions, clean_acc, kappa, det,
                                   q=Q_ATTACK, mu=SOFTLOSS_MU, r_ref=R_REF):
    """Frame-level accuracy under attack: clean frames score clean_acc; adversarial
    frames are lost when the attack succeeds, and robust configs degrade more
    gracefully on near-miss frames (soft-loss term, larger for fragile configs)."""
    num, den = 0.0, 0
    for R, v, attacked in decisions:
        p_succ = kappa * R * (1.0 - det[v])
        soft = mu * max(0.0, R - r_ref)
        if attacked:
            num += (1 - q) * clean_acc + q * (clean_acc * (1.0 - p_succ) - soft)
        else:
            num += clean_acc
        den += 1
    return num / den if den else 0.0
