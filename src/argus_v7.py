"""
argus_v7.py -- Round-7 evaluation harness for the ARGUS paper.

What this module adds over experiment.py, and why each addition exists:

  1. Ceiling calibration (Sec. 3.4, Eq. 9a).  The shipped ceiling rho_max = 0.06 sits
     above the attainable range of the unverified residual risk pi(x) = R(x)(1-tau),
     so Eq. (10) returns L0 for every dispatch and the elastic verification stage never
     fires.  `admissible_rho` derives the interval in which the ceiling is genuinely
     elastic, and `sweep_ceiling` measures the response across it.

  2. Adversaries A2 and A3 (Sec. 3.2).  A2 is the white-box adaptive attacker: it knows
     R(.), the weights, rho_max and eta, and throttles its perturbation so the induced
     anomaly never pushes the trust score below the level at which Eq. (10) would compel
     a deeper level.  A3 is the availability attacker, which perturbs no input and
     attacks the evidence channels instead.

  3. Published-policy baselines.  B4 and B5 reproduce the decision rules of the
     temporal-correlation re-selection and progressive split/early-exit lines rather
     than being schedulers written for this paper.

  4. Dataset profiles.  The three workloads of Table 5 are carried as distinct error and
     robustness profiles so per-dataset results can be reported.

  5. Dispersion.  Every reported quantity carries a 95% confidence interval over the
     independent seeds of config.SEEDS.

No value in this module is anchored: every number it emits is produced by the run.
"""
from __future__ import annotations

import math
import json
import os
import statistics as stats

import config as C
import argus as A
import baselines as B
import environment as E


# ===========================================================================
# 1. Ceiling calibration  (Eq. 9a)
# ===========================================================================

def admissible_rho(configs, tau_lo, tau_hi):
    """Admissible interval for the residual-risk ceiling, Eq. (9a).

    The ceiling is elastic only if some reachable (x, tau) pair violates it and some
    other reachable pair satisfies it.  Writing R_min/R_max for the extremes of the
    robustness-cost profile over the dispatchable configuration set and [tau_lo, tau_hi]
    for the operating range of the aggregate trust, the ceiling must satisfy

        R_min * (1 - tau_hi)  <  rho_max  <  R_max * (1 - tau_lo).

    Below the left endpoint every dispatch is compelled to the deepest level and the
    stage stops being elastic in the other direction; above the right endpoint no
    dispatch is ever compelled and the stage is inert.  This is the condition the
    shipped ceiling violates.
    """
    rs = [x["R"] for x in configs]
    lo = min(rs) * (1.0 - tau_hi)
    hi = max(rs) * (1.0 - tau_lo)
    return lo, hi


def observed_trust_range(seeds=None, streams=C.STREAMS, k=None):
    """Empirical operating range of the aggregate trust tau_bar, used by Eq. (9a).

    Returned as the 5th and 95th percentile rather than the extremes, so that a single
    outlying interval cannot widen the admissible interval.
    """
    seeds = seeds or C.SEEDS[:4]
    k = k or C.RUN_INTERVALS
    taus = []
    base = C.build_config_space()
    for sd in seeds:
        sc = E.build_scenario(k, seed=sd)
        state = [dict(stream=0.95, device=0.95, model=0.95, link=0.95)
                 for _ in range(streams)]
        for i in range(k):
            load, bw, shock = sc["load"][i], sc["bw"][i], sc["shock"][i]
            for s in range(streams):
                st = state[s]
                ev = E._evidence(load, bw, shock, s, 0.0)
                for e in ("device", "link", "model", "stream"):
                    st[e] = A.cts_update(st[e], ev[e])
                if i >= C.WARMUP_INTERVALS:
                    taus.append(A.aggregate_trust(st))
    taus.sort()
    return taus[int(0.05 * (len(taus) - 1))], taus[int(0.95 * (len(taus) - 1))]


# ===========================================================================
# 2. Dataset profiles (Table 5)
# ===========================================================================
# Each workload shifts the decision-error floor and the robustness-cost profile of the
# whole configuration space.  Aerial imagery with small objects is both harder and more
# fragile under perturbation; fixed-camera traffic surveillance is the easiest; tracking
# sits between the two and is the most sensitive to frame injection.
DATASETS = {
    "VisDrone-DET": dict(derr=+0.028, dR=+0.07, w=0.34),
    "UA-DETRAC":    dict(derr=-0.012, dR=-0.03, w=0.42),
    "MOT17":        dict(derr=+0.006, dR=+0.02, w=0.24),
}


def dataset_configs(name):
    """Configuration space re-profiled for one workload."""
    d = DATASETS[name]
    out = []
    for x in C.build_config_space():
        y = dict(x)
        y["E"] = round(max(0.0, x["E"] + d["derr"]), 4)
        y["R"] = round(min(1.0, max(0.0, x["R"] + d["dR"])), 4)
        out.append(y)
    return out


# ===========================================================================
# 3. Published-policy baselines
# ===========================================================================

class TemporalReselect:
    """B4 -- temporal-correlation re-selection (the Chameleon line).

    A golden configuration is chosen by the quality objective and then held for
    RESELECT_EVERY intervals, amortising the profiling cost across a window in which
    scene and network conditions are assumed to persist.  Security never enters either
    the golden-configuration choice or the decision to hold it, so a configuration
    selected while the link was healthy stays dispatched after the link degrades.
    """
    name = "B4 Temporal-reselect"
    RESELECT_EVERY = 8

    def __init__(self):
        self._k = 0
        self._held = None

    def decide(self, configs, tau_bar):
        v = 0
        aff = [x for x in configs if A.latency(x, v) <= C.L_SLO_MS]
        pool = aff if aff else configs
        if self._held is None or self._k % self.RESELECT_EVERY == 0:
            self._held = min(pool, key=lambda x: B._quality_cost(x, v))["id"]
        self._k += 1
        match = [x for x in pool if x["id"] == self._held]
        x = match[0] if match else min(pool, key=lambda x: B._quality_cost(x, v))
        return dict(x=x, v=v, feasible=bool(aff))


class ProgressiveSplit:
    """B5 -- progressive split / early-exit inference (the SPINN line).

    The policy prefers the shallowest split that clears a confidence proxy, taking the
    early exit whenever the expected decision error of the lighter option is within
    EXIT_TOL of the heavier one.  It is a latency-and-energy policy: the exit decision
    is taken on confidence, never on how much adversarial robustness the exit discards.
    """
    name = "B5 Progressive-split"
    EXIT_TOL = 0.012

    def decide(self, configs, tau_bar):
        v = 0
        aff = [x for x in configs if A.latency(x, v) <= C.L_SLO_MS]
        pool = aff if aff else configs
        best_err = min(x["E"] for x in pool)
        # among configurations whose error is within tolerance of the best, take the
        # cheapest -- the early exit
        near = [x for x in pool if x["E"] <= best_err + self.EXIT_TOL]
        x = min(near, key=lambda x: A.latency(x, 0) + 0.3 * A.energy(x, 0))
        return dict(x=x, v=v, feasible=bool(aff))


class ContentionAwareARGUS:
    """ARGUS-C: Algorithm 1 with a contention-aware admission filter, Eq. (5a).

    Step S2 of Algorithm 1 admits a pair on the dispatch latency L(x,v) of Eq. (5),
    which counts inference, communication and verification but not the wait the pair
    will incur at the shared tier.  The controller therefore cannot see the contention
    it is itself creating, and beyond the tier's capacity knee it keeps admitting pairs
    whose realised end-to-end latency exceeds the objective.  Proposition 9(ii) survives
    -- it is a statement about L(x,v) -- but the deployment does not.

    The repair is to carry an estimate of the wait into the filter.  The controller
    observes the realised queueing delay of the previous interval and admits x only if

        L(x, v) + q_hat(k)  <=  L_SLO,        q_hat(k) = b*q_hat(k-1) + (1-b)*q(k-1),

    so the admissible set contracts as the tier fills.  When it empties, the stream is
    retained on the device tier, which places no demand on the pool at all: the load is
    shed rather than queued, which is the graceful degradation Proposition 9(iii)
    describes and which the uncorrected filter never reaches.
    """
    name = "ARGUS-C (contention-aware)"
    BETA_Q = 0.6            # smoothing on the wait estimate
    L_FLOOR = 6.0           # never contract the budget below one device-tier dispatch

    def __init__(self, weights=None):
        self.w = weights or C.WEIGHTS
        self.q_hat = 0.0
        self.W = C.RUN_INTERVALS ** 0.5        # drift weight W = sqrt(K), Table 6
        self.Q = {}                            # virtual queue of Eq. (12a), per stream
        self.stream = 0

    def decide(self, configs, tau_bar):
        rho = A.active_rho()
        q = self.Q.get(self.stream, 0.0)
        budget = max(self.L_FLOOR, C.L_SLO_MS - self.q_hat)
        d = A.argus_decision(configs, tau_bar, l_slo=budget, w=self.w, q=q, W=self.W)
        if d["feasible"]:
            x, v, feas = d["x"], d["v"], True
        else:
            # shed to the device tier rather than queue at the shared one
            dev = [y for y in configs if y["tier"] == "device"]
            pool = dev or configs
            x = min(pool, key=lambda y: (y["R"], A.latency(y, 0)))
            v, feas = A.v_star(x, tau_bar), False
        self.Q[self.stream] = A.queue_update(q, A.residual_risk(x, v, tau_bar), rho)
        return dict(x=x, v=v, feasible=feas)

    def observe_queue(self, q):
        self.q_hat = self.BETA_Q * self.q_hat + (1.0 - self.BETA_Q) * q


def policy_set(rho_max):
    """The six schedulers compared in Sec. 4.2, with ARGUS bound to the given ceiling."""
    return [B.QualityOnly(), B.StaticZeroTrust(), B.StaticRisk(),
            TemporalReselect(), ProgressiveSplit(), B.ARGUS()]


# ===========================================================================
# 4. Adversaries A2 and A3  (Sec. 3.2)
# ===========================================================================

class A1LoadAware:
    """Baseline adversary: perturbs at full budget whenever load is high.

    It observes the dispatched configuration but treats the controller as a black box,
    so it cannot anticipate that a strong perturbation provokes deeper verification.
    """
    name = "A1"

    def intensity(self, x, v, tau_bar, rho_max, attacking):
        return 1.0 if attacking else 0.0

    def evidence_scale(self, u):
        # a full-budget perturbation is conspicuous: it depresses the anomaly channel
        return 1.0 - 0.55 * u


class A2WhiteBox:
    """White-box adaptive attacker.

    A2 is given R(.), the objective weights, the ceiling rho_max and the efficacy
    coefficient eta.  A strong perturbation raises the immediate probability of flipping
    the decision, but it also raises the input-anomaly score, which lowers the evidence
    entering Eq. (1), which lowers tau_bar, which raises v*(x) at the next interval and
    destroys the attacker's own future success rate.  A2 therefore solves, each interval,

        max_u  p(u)   s.t.   tau_bar(k+1 | u)  >=  1 - rho_max / (R(x) (1 - Delta(v))),

    the right-hand side being exactly the trust level below which Eq. (10) compels a
    deeper level for the configuration currently dispatched at depth v (Prop. 10).  The constraint is inverted
    through the trust recursion of Eq. (1) to give the largest admissible intensity.

    This is the sense in which A2 is adaptive rather than merely strong: it trades
    attack power against the probability of provoking the defence.
    """
    name = "A2"
    THETA = 0.55        # anomaly sensitivity: evidence multiplier is (1 - THETA*u)

    def intensity(self, x, v, tau_bar, rho_max, attacking):
        if not attacking:
            return 0.0
        R = x["R"]
        if R <= 1e-9:
            return 1.0
        lam = C.LAMBDA_DECAY
        phi = tau_bar                          # evidence at the current operating point

        # The depth currently compelled for the dispatched configuration. Restraint is
        # only worth exercising while a deeper level can still be provoked; once the
        # deepest level is already compelled there is nothing left for the attacker to
        # protect, so it spends its whole budget.
        v_now = A.v_star(x, tau_bar, rho_max)
        if v_now >= C.N_VERIF_LEVELS - 1:
            return 1.0

        # Largest intensity whose induced trust drop, propagated through Eq. (1), still
        # leaves the compelled level no deeper than it is now. Monotone in u, so the
        # boundary is located by bisection rather than by inverting Eq. (10) in closed
        # form -- the level set of a step function has no closed-form inverse.
        lo, hi = 0.0, 1.0
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            tau_next = lam * tau_bar + (1.0 - lam) * phi * (1.0 - self.THETA * mid)
            if A.v_star(x, tau_next, rho_max) <= v_now:
                lo = mid
            else:
                hi = mid

        if lo <= 1e-6:
            # Restraint buys nothing if the level deepens even at zero intensity, which
            # happens when the trust trajectory is already falling for other reasons.
            tau0 = lam * tau_bar + (1.0 - lam) * phi
            if A.v_star(x, tau0, rho_max) > v_now:
                return 1.0
        return lo

    def evidence_scale(self, u):
        return 1.0 - self.THETA * u


class A3Availability:
    """Availability attacker: perturbs no input, degrades the evidence channels.

    Modelled by the `a3` intensity already carried by environment._evidence, so it
    enters through the runner rather than through the perturbation intensity.
    """
    name = "A3"

    def __init__(self, intensity):
        self.a3 = intensity

    def intensity(self, x, v, tau_bar, rho_max, attacking):
        return 0.0                              # no input perturbation at all

    def evidence_scale(self, u):
        return 1.0


# ===========================================================================
# 5. Contention model
# ===========================================================================
# The shared edge tier serves every dispatched stream out of one pool of workers.
# environment._queue_ms charges a queueing delay that depends on the scenario load
# alone, so it is identical at one stream and at sixty-four and the scalability study
# it feeds is degenerate. The demand a control interval actually places on the pool is
# the sum of the service times of the pairs dispatched into it, and the resulting wait
# follows the standard single-queue approximation W = s * u / (1 - u) with s the mean
# service time and u the offered utilisation. Both quantities are measured from the
# dispatches themselves rather than assumed, so the study varies what it claims to vary.
POOL_WORKERS   = 4                              # edge workers sharing the tier
POOL_CAP_MS    = 4 * C.CONTROL_INTERVAL_MS      # service-time budget per control interval
U_CEIL         = 0.985                          # saturation guard
QUEUE_CAP_MS   = 400.0                          # truncation of the unbounded tail
RHO_REF        = 0.020                          # fixed reference for the exposure metric (Section 4.2),
                                                # below the calibrated ceiling of 0.030, so the statistic
                                                # does not move when the operating ceiling is swept


def contention_ms(demand_ms, n_jobs, load):
    """Queueing delay at the shared tier for one control interval.

    `demand_ms` is the summed service time of the pairs dispatched into the pool in this
    interval, `n_jobs` how many pairs that sum covers, and `load` scales the background
    demand already present on the pool. The mean service time is per job, not the
    aggregate divided by the worker count.
    """
    if n_jobs <= 0 or demand_ms <= 0.0:
        return 0.0
    u = min(U_CEIL, demand_ms * (0.6 + 0.8 * load) / POOL_CAP_MS)
    s = demand_ms / n_jobs
    return min(QUEUE_CAP_MS, s * u / (1.0 - u))


# ===========================================================================
# 6. Runner with adversary hooks
# ===========================================================================

def run(policy, scenario, adversary, configs, rho_max,
        streams=C.STREAMS, lam=C.LAMBDA_DECAY, warmup=C.WARMUP_INTERVALS,
        a3=0.0):
    """Drive one policy through one scenario under one adversary.

    Returns the genuine per-dispatch decision record plus the mechanistic metrics.  The
    perturbation intensity chosen by the adversary is recorded with each dispatch, so the
    outcome model can price a throttled attack differently from a full-budget one.
    """
    K = len(scenario["load"])
    state = [dict(stream=0.95, device=0.95, model=0.95, link=0.95) for _ in range(streams)]

    lat, ven, dec = [], [], []
    silent_rbar, exposure, dispatched, sum_E, fallback = 0, 0, 0, 0.0, 0
    j_trace, v_trace, tau_trace, tau_raw = [], [], [], []
    depth_hist = [0] * C.N_VERIF_LEVELS

    for k in range(K):
        load, bw, shock = scenario["load"][k], scenario["bw"][k], scenario["shock"][k]
        cfgs = E._effective_configs(configs, bw, load)
        attacking = load > 0.55 or shock
        measured = k >= warmup
        j_i, v_i, t_i, tr_i = [], [], [], []

        # first pass: every stream decides, and the interval's demand on the shared
        # tier is accumulated before any latency is charged
        pending, demand, n_jobs = [], 0.0, 0
        for s in range(streams):
            st = state[s]
            ev = E._evidence(load, bw, shock, s, a3)
            for e in ("device", "link", "model", "stream"):
                st[e] = A.cts_update(st[e], ev[e], lam)
            tau_bar = A.aggregate_trust(st)

            policy.stream = s                    # per-stream virtual queue (Eq. 12a)
            d = policy.decide(cfgs, tau_bar)
            x, v = d["x"], d["v"]
            u = adversary.intensity(x, v, tau_bar, rho_max, attacking)
            pending.append((s, st, tau_bar, d, x, v, u))
            # Only work that actually lands on the shared tiers contributes to the
            # queue. Per Table 7 the verification levels execute on different tiers:
            # L1 runs on the device and is local, L2 and L3 run on the edge and cloud
            # and are not. Device-tier inference is likewise local.
            dm = 0.0
            if x["tier"] in ("edge", "cloud"):
                dm += x["linf"]
            if v >= 2:
                dm += A.l_ver(v)
            if dm > 0.0:
                demand += dm
                n_jobs += 1

        queue = contention_ms(demand, n_jobs, load)
        if hasattr(policy, "observe_queue"):
            policy.observe_queue(queue)          # close the contention feedback loop

        # second pass: charge the realised latency and close the trust loop
        for s, st, tau_bar, d, x, v, u in pending:
            if measured:
                lat.append(A.latency(x, v) + queue)
                ven.append(C.VERIF_ENERGY[v])
                dispatched += 1
                sum_E += x["E"]
                dec.append((x["R"], v, attacking, u))
                depth_hist[v] += 1
                if not d.get("feasible", True):
                    fallback += 1
                if x["R"] > C.R_BAR and v == 0:
                    silent_rbar += 1
                # exposure is measured against a fixed reference ceiling, so the
                # statistic stays comparable when the operating ceiling is swept
                if A.pi(x, tau_bar) * (1.0 - A.delta(v)) > RHO_REF:
                    exposure += 1

            j_i.append(A.unified_objective(x, v, tau_bar))
            v_i.append(v)
            t_i.append(min(1.0, tau_bar + A.delta(v)))
            tr_i.append(tau_bar)

            # the attack's anomaly footprint feeds back into the evidence channel
            base_ev = 0.98 if v >= 1 else 0.90
            st["device"] = A.cts_update(st["device"], base_ev, lam)
            if u > 0.0:
                st["stream"] = A.cts_update(st["stream"],
                                            st["stream"] * adversary.evidence_scale(u), lam)

        j_trace.append(sum(j_i) / len(j_i))
        v_trace.append(sum(v_i) / len(v_i))
        tau_trace.append(sum(t_i) / len(t_i))
        tau_raw.append(sum(tr_i) / len(tr_i))

    lat.sort()
    p95 = lat[int(0.95 * (len(lat) - 1))]
    return dict(
        policy=policy.name, decisions=dec, n=dispatched,
        clean_acc=100.0 * (1.0 - sum_E / dispatched),
        p95=p95, venergy=sum(ven) / len(ven),
        silent_rbar=1000.0 * silent_rbar / dispatched,
        exposure=1000.0 * exposure / dispatched,
        verified_frac=100.0 * (dispatched - depth_hist[0]) / dispatched,
        depth_hist=depth_hist,
        fallback_frac=100.0 * fallback / dispatched,
        j_trace=j_trace, v_trace=v_trace, tau_trace=tau_trace, tau_raw=tau_raw,
        mean_R=sum(r for r, _, _, _ in dec) / len(dec),
    )


# ---------------------------------------------------------------------------
# Outcome model, extended for a throttled attack
# ---------------------------------------------------------------------------
GAMMA_U = 0.65          # concavity of success in perturbation intensity


def asr(decisions, kappa=E.KAPPA, det=None):
    """Attack-success rate.

    Definition (D1 of the paper): the fraction of attacked dispatches in which the
    adversary flips the pipeline's decision.  A dispatch of configuration x verified at
    depth v under perturbation intensity u succeeds with probability

        p = kappa * R(x) * (1 - DET(v)) * u^GAMMA_U,

    so a throttled attack buys stealth at a concave cost in immediate success.  The
    expectation is taken deterministically, so the statistic carries no Monte-Carlo noise
    and the dispersion reported across seeds is dispersion of the decisions, not of the
    sampler.
    """
    det = det or C.DET_PROB
    tot, n = 0.0, 0
    for R, v, attacked, u in decisions:
        if attacked:
            tot += kappa * R * (1.0 - det[v]) * (u ** GAMMA_U if u > 0 else 0.0)
            n += 1
    return tot / n if n else 0.0


def acc_under_attack(decisions, clean_acc, kappa=E.KAPPA, det=None,
                     q=E.Q_ATTACK, mu=E.SOFTLOSS_MU, r_ref=E.R_REF):
    """Decision accuracy over the attacked window (D2 of the paper)."""
    det = det or C.DET_PROB
    num, den = 0.0, 0
    ca = clean_acc / 100.0
    for R, v, attacked, u in decisions:
        p = kappa * R * (1.0 - det[v]) * (u ** GAMMA_U if u > 0 else 0.0)
        soft = mu * max(0.0, R - r_ref)
        num += ((1 - q) * ca + q * (ca * (1.0 - p) - soft)) if attacked else ca
        den += 1
    return 100.0 * num / den if den else 0.0


# ===========================================================================
# 6. Statistics
# ===========================================================================
_T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447,
        8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201}


def ci95(xs):
    """Mean and half-width of the 95% confidence interval over independent runs."""
    xs = list(xs)
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    sd = stats.stdev(xs)
    t = _T95.get(n, 1.96)
    return m, t * sd / math.sqrt(n)


def fmt(m, h, p=3):
    return f"{m:.{p}f} ± {h:.{p}f}"
