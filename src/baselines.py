"""
baselines.py -- The four schedulers compared in Section 4.2.

  B1  Quality-only orchestrator            [26][29] -- minimizes alpha*E+beta*L+gamma*G,
                                           no security term, no verification.
  B2  Static zero-trust overlay            [32][34] -- quality-only config choice PLUS a
                                           fixed deep verification depth on every stream.
  B3  Security-aware offloader (static)    [27][35] -- adds a static per-task risk label to
                                           the objective but never couples risk to the
                                           dynamic knobs; fixed shallow verification.
  B4  ARGUS (proposed)                     -- unified risk-governed scheduling (argus.py).

Each policy exposes .decide(configs, tau_bar) -> dict(x, v, feasible).
"""
import config as C
import argus as A


def _quality_cost(x, v):
    """alpha*E + beta*L/L_ref + gamma*G/G_ref -- the quality-only objective (no risk term)."""
    return (C.WEIGHTS["alpha"] * x["E"]
            + C.WEIGHTS["beta"] * (A.latency(x, v) / A._L_REF)
            + C.WEIGHTS["gamma"] * (A.energy(x, v) / A._G_REF))


class QualityOnly:
    """B1: no security term, no verification (v = L0).

    Minimizes error+latency+energy; under load it prefers the fastest configuration,
    which is the lighter/coarser (higher-R) one -- the silent-degradation behaviour."""
    name = "B1 Quality-only"

    def decide(self, configs, tau_bar):
        v = 0
        aff = [x for x in configs if A.latency(x, v) <= C.L_SLO_MS]
        pool = aff if aff else configs
        x = min(pool, key=lambda x: _quality_cost(x, v))
        return dict(x=x, v=v, feasible=bool(aff))


class StaticZeroTrust:
    """B2: quality-only config choice + fixed deep verification (L3) on every stream."""
    name = "B2 Static ZT"

    def decide(self, configs, tau_bar):
        v = C.N_VERIF_LEVELS - 1                      # fixed deepest verification
        # config chosen by quality objective (security not in the config choice)
        x = min(configs, key=lambda x: _quality_cost(x, 0))
        feasible = A.latency(x, v) <= C.L_SLO_MS      # fixed depth often breaches the SLO
        return dict(x=x, v=v, feasible=feasible)


class StaticRisk:
    """B3: adds a *static* per-task risk label to the objective, fixed shallow verify (L1).

    The label does not depend on the chosen configuration's robustness, so the scheduler
    cannot see that downshifting to a fragile config raises risk."""
    name = "B3 Static-risk"
    STATIC_LABEL = 0.30                                # per-task risk label (constant)

    def decide(self, configs, tau_bar):
        v = 2                                          # fixed mid-depth verification
        aff = [x for x in configs if A.latency(x, v) <= C.L_SLO_MS]
        pool = aff if aff else configs
        x = min(pool, key=lambda x: (_quality_cost(x, v)
                                     + C.WEIGHTS["delta"] * self.STATIC_LABEL))
        return dict(x=x, v=v, feasible=bool(aff))


class ARGUS:
    """B4: proposed unified risk-governed scheduler (Algorithm 1)."""
    name = "ARGUS (proposed)"

    def __init__(self, weights=None):
        self.w = weights or C.WEIGHTS
        self.W = C.RUN_INTERVALS ** 0.5        # drift weight W = sqrt(K), Table 6
        self.Q = {}                            # virtual queue of Eq. (12a), per stream
        self.stream = 0                        # set by the runner before each decision

    def decide(self, configs, tau_bar):
        rho = A.active_rho()
        q = self.Q.get(self.stream, 0.0)
        d = A.argus_decision(configs, tau_bar, w=self.w, q=q, W=self.W)
        self.Q[self.stream] = A.queue_update(q, A.residual_risk(d["x"], d["v"], tau_bar), rho)
        return dict(x=d["x"], v=d["v"], feasible=d["feasible"])


def all_baselines():
    return [QualityOnly(), StaticZeroTrust(), StaticRisk(), ARGUS()]
