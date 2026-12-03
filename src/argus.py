"""
argus.py -- Core ARGUS methodology.

Faithful implementation of the paper's Section 3 formulation:
  * Continuous Trust Score (CTS)                 Eq. (1),(2)
  * Robustness cost and residual risk (RCM)      Eq. (3)
  * Elastic verification saturation (EZTV)       Eq. (4)
  * Latency / energy decomposition               Eq. (5),(6)
  * Unified objective and constraints            Eq. (7),(8),(9)
  * Closed-form minimum verification depth v*(x) Eq. (10)
  * Per-interval controller (Algorithm 1)        Sec. 3.6

The controller genuinely runs: given a stream's trust state and the feasible
configuration set, it selects (x*, v*) by minimizing Eq. (7) under Eq. (9).
"""
import math
import config as C


# ----------------------------------------------------------------------------
# Continuous Trust Score  (Eq. 1-2)
# ----------------------------------------------------------------------------
def cts_update(tau_prev, evidence, lam=C.LAMBDA_DECAY):
    """Eq. (1): exponentially-weighted trust recursion.
    tau_e(k) = lam*tau_e(k-1) + (1-lam)*phi(evidence)."""
    phi = max(0.0, min(1.0, evidence))          # evidence-to-trust map phi(.) in [0,1]
    return lam * tau_prev + (1.0 - lam) * phi


def aggregate_trust(tau_by_entity):
    """Eq. (2): a stream's effective trust is the weakest link among dependencies."""
    return min(tau_by_entity.values()) if tau_by_entity else 1.0


# ----------------------------------------------------------------------------
# Elastic Zero-Trust Verification  (Eq. 4)
# ----------------------------------------------------------------------------
def delta(v, eta=C.ETA):
    """Eq. (4): risk reduced / trust added by verification depth v (index into V)."""
    return 1.0 - math.exp(-eta * C.VERIF_COST_MS[v])


def l_ver(v):
    """Verification latency contribution L_ver(v)."""
    return C.VERIF_COST_MS[v]


def g_ver(v):
    """Verification energy contribution G_ver(v)."""
    return C.VERIF_ENERGY[v]


def pi(x, tau_bar):
    """Unverified residual risk of configuration x at aggregate trust tau_bar:
    pi(x) = R(x)*(1 - tau_bar). A fragile configuration held by a distrusted entity
    carries the most; a robust one held by a trusted entity carries almost none."""
    return x["R"] * (1.0 - tau_bar)


def v_star(x, tau_bar, rho_max=C.RHO_MAX):
    """Eq. (10): closed-form minimum verification depth meeting the residual-risk ceiling
    v*(x) = min { v in V : pi(x)*(1 - Delta(v)) <= rho_max }.

    This is config-dependent, which is what makes the two levers of Sec. 3.7 separable:
    a configuration whose unverified residual risk already sits below rho_max is
    dispatched on screening alone, while a fragile one is compelled deeper. Returns the
    deepest level when the ceiling cannot be met by verification at all."""
    p = pi(x, tau_bar)
    for v in range(C.N_VERIF_LEVELS):
        if p * (1.0 - delta(v)) <= rho_max:
            return v
    return C.N_VERIF_LEVELS - 1


def v_star_trust_floor(tau_bar, tau_floor=C.TAU_FLOOR):
    """The superseded rule: v* = min { v : tau_bar + Delta(v) >= tau_floor }.

    Config-independent, and kept only so the earlier formulation can be re-run for
    comparison. Nothing in the current paper depends on it."""
    for v in range(C.N_VERIF_LEVELS):
        if tau_bar + delta(v) >= tau_floor:
            return v
    return C.N_VERIF_LEVELS - 1


# ----------------------------------------------------------------------------
# Risk, latency, energy and the unified objective  (Eq. 3,5,6,7)
# ----------------------------------------------------------------------------
def residual_risk(x, v, tau_bar):
    """Eq. (3): Risk(x,v,tau) = pi(x)*(1 - Delta(v)), the share of the unverified
    residual risk that verification at depth v leaves standing. This is the form the
    objective carries in Eq. (7) and in the proof of Proposition 3 (delta*pi*(1-Delta))."""
    return pi(x, tau_bar) * (1.0 - delta(v))


def latency(x, v):
    """Eq. (5): L(x,v) = L_inf(x) + L_comm(x) + L_ver(v)."""
    return x["linf"] + x["lcomm"] + l_ver(v)


def energy(x, v):
    """Eq. (6): G(x,v) = G_inf(x) + G_ver(v)."""
    return x["ginf"] + g_ver(v)


# normalization references so the weights in Eq. (7) act on comparable [0,1] terms
_L_REF = C.L_SLO_MS                 # latency normalized by the SLO
_G_REF = 1.0 + C.VERIF_ENERGY[-1]   # energy normalized by (inference + deepest verify)


def unified_objective(x, v, tau_bar, w=C.WEIGHTS):
    """Eq. (7): J(x,v) = a*E + b*L + c*G + d*Risk.

    Latency and energy are normalized (by the SLO and a max-energy reference) so that
    all four terms are comparable in magnitude and the published weights are meaningful."""
    return (w["alpha"] * x["E"]
            + w["beta"] * (latency(x, v) / _L_REF)
            + w["gamma"] * (energy(x, v) / _G_REF)
            + w["delta"] * residual_risk(x, v, tau_bar))


# ----------------------------------------------------------------------------
# Algorithm 1 -- ARGUS control interval for one stream
# ----------------------------------------------------------------------------
def argus_decision(configs, tau_bar, l_slo=C.L_SLO_MS, rho_max=C.RHO_MAX,
                   w=C.WEIGHTS, q=0.0, W=None):
    """One control interval (Algorithm 1) for a single stream.

    S2  enumerate configs feasible under the SLO (inference+comm within budget)
    S3  compute the unverified residual risk pi(x) via Eq. (3)
    S4  pick the closed-form v*(x) of Eq. (10) -- per configuration, not per stream
    S5  score each (x, v*(x)) with Eq. (12b): W*J + q*(Risk - rho_max), q the
        stream's virtual queue of Eq. (12a); with q = 0 this is the argmin of Eq. (7)
    S6  dispatch the minimizer that meets the SLO with its own v*; else fallback

    A configuration whose ceiling cannot be met even at the deepest level is
    infeasible and excluded at S2 (Sec. 3.4), so a dispatched pair always satisfies
    Eq. (9); only the S6 fallback can run above the ceiling, and that is what the
    virtual queue records.

    Because v* now depends on x, the SLO filter of S2 is applied to the pair rather
    than to the configuration alone: a fragile configuration is admitted only if the
    depth its own risk compels still fits inside the budget. That coupling is the
    mechanism the ablation of Sec. 4.8 removes.

    Returns dict(x, v, J, feasible). feasible=False -> keep on device (S6 fallback).
    """
    best = None
    for x in configs:                                               # S2
        if x["linf"] + x["lcomm"] > l_slo:                          # infeasible even with no verify
            continue
        v = v_star(x, tau_bar, rho_max)                             # S3-S4 (Eq. 3, Eq. 10)
        risk = residual_risk(x, v, tau_bar)
        if risk > rho_max:                                          # ceiling unattainable: infeasible
            continue
        if latency(x, v) > l_slo:                                   # pair breaches the budget
            continue
        J = unified_objective(x, v, tau_bar, w)                     # Eq. (7)
        score = (W or 1.0) * J + q * (risk - rho_max)               # S5, Eq. (12b)
        if best is None or score < best["score"]:                   # argmin, Eq. (8)/(12b)
            best = dict(x=x, v=v, J=J, score=score)
    if best is None:                                                # S6 fallback: no feasible dispatch
        # keep the most robust affordable config on-device at reduced assurance
        aff = [x for x in configs if x["linf"] + x["lcomm"] <= l_slo]
        fallback_x = min(aff, key=lambda x: x["R"]) if aff else min(configs, key=lambda x: x["R"])
        v = v_star(fallback_x, tau_bar, rho_max)
        return dict(x=fallback_x, v=v, J=unified_objective(fallback_x, v, tau_bar, w),
                    feasible=False)
    best["feasible"] = True
    return best


def active_rho():
    """The ceiling currently bound into Algorithm 1 (see evaluate_v7.set_rho)."""
    return v_star.__defaults__[0]


def queue_update(q, risk, rho_max):
    """Eq. (12a): Q(k+1) = max{ Q(k) + Risk(x*, v*, tau) - rho_max, 0 }."""
    return max(q + risk - rho_max, 0.0)


def time_averaged_objective(j_history):
    """Eq. (12): J_bar(K) = (1/K) * sum_k J(x*_k, v*_k)."""
    return sum(j_history) / len(j_history) if j_history else 0.0
