"""LATTICE: Ledger-Anchored Tomographic Trust with Identifiability-Constrained
routing and E-value control for insider identification in WSNs.

Packet-level epoch simulator, the proposed method and six baselines.
numpy / scipy / scikit-learn only (runs on the free Colab tier).
"""
import heapq, math, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy import sparse
from scipy.stats import norm

# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------
DEF = dict(
    N=100, area=250.0, topo="uniform", sink="center",
    d50=55.0, width=6.0, shadow=6.0, prr_min=0.15, fade=0.05, R=3,
    T=80, n_data=4, n_probe=1, beacons=20,
    mal_frac=0.15, scenario="mixed", honest_drop=0.02,
    # first-order radio model (J/bit, J/bit/m^2), packet size (bits)
    Eelec=50e-9, eps_amp=100e-12, bits=1024,
    # proposed method
    alpha=0.05, delta0=0.05, z_link=1.0, lam=0.5, z=1.0, gamma=0.98, K=6,
    grid=(0.15, 0.3, 0.45, 0.6, 0.75, 0.9),
    # ablation switches
    separate=True, ebh=True, link_comp=True, ledger=True, conservative=True,
    thr=None, fixed_drop=None,
)

SCENARIOS = ["grayhole", "blackhole", "lowrate", "onoff", "slander",
             "scapegoat", "mixed"]


# ----------------------------------------------------------------------------
# network
# ----------------------------------------------------------------------------
def make_topology(cfg, rng):
    N, A = cfg["N"], cfg["area"]
    for _ in range(200):
        if cfg["topo"] == "uniform":
            xy = rng.uniform(0, A, (N, 2))
        elif cfg["topo"] == "clustered":
            c = rng.uniform(0.15 * A, 0.85 * A, (6, 2))
            lab = rng.integers(0, 6, N)
            xy = np.clip(c[lab] + rng.normal(0, 0.09 * A, (N, 2)), 0, A)
        elif cfg["topo"] == "corridor":
            xy = np.c_[rng.uniform(0, 2.2 * A, N), rng.uniform(0, 0.45 * A, N)]
        else:
            raise ValueError(cfg["topo"])
        if cfg["sink"] == "center":
            xy[0] = xy[:, 0].mean(), xy[:, 1].mean()
        else:
            xy[0] = 0.0, 0.0
        d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
        off = rng.normal(0, cfg["shadow"], (N, N))          # asymmetric shadowing
        prr = 1.0 / (1.0 + np.exp((d + off - cfg["d50"]) / cfg["width"]))
        np.fill_diagonal(prr, 0.0)
        prr[prr < cfg["prr_min"]] = 0.0
        adj = (prr > 0) & (prr.T > 0)                         # bidirectional links
        prr = prr * adj
        if _connected(adj):
            return xy, d, prr
    raise RuntimeError("could not build a connected topology")


def _connected(adj):
    seen = {0}; st = [0]
    while st:
        u = st.pop()
        for v in np.nonzero(adj[u])[0]:
            if v not in seen:
                seen.add(v); st.append(v)
    return len(seen) == adj.shape[0]


def hop_prob(p, R):
    return 1.0 - (1.0 - p) ** R


def dijkstra_to_sink(w, sink=0, banned=()):
    """shortest paths from every node to sink on cost matrix w (inf = no edge)."""
    N = w.shape[0]
    dist = np.full(N, np.inf); nxt = -np.ones(N, int)
    dist[sink] = 0.0; pq = [(0.0, sink)]
    ban = set(banned)
    while pq:
        dd, u = heapq.heappop(pq)
        if dd > dist[u]:
            continue
        for v in np.nonzero(np.isfinite(w[:, u]))[0]:     # edge v -> u
            if v in ban and v != sink:
                continue
            nd = dd + w[v, u]
            if nd < dist[v]:
                dist[v] = nd; nxt[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, nxt


def candidate_paths(prr, cfg, rng, banned=()):
    """K diverse loop-free candidate paths per source (penalised Dijkstra)."""
    N, K, R = cfg["N"], cfg["K"], cfg["R"]
    base = np.where(prr > 0, -np.log(np.maximum(hop_prob(prr, R), 1e-9)) + 0.02, np.inf)
    paths = {s: [] for s in range(1, N)}
    use = np.zeros_like(base)
    for k in range(K * 2):
        w = base * (1.0 + 0.9 * use) * (1.0 + (0.25 * rng.random(base.shape) if k else 0))
        dist, nxt = dijkstra_to_sink(w, 0, banned)
        for s in range(1, N):
            if s in banned or not np.isfinite(dist[s]) or len(paths[s]) >= K:
                continue
            p = [s]; ok = True
            while p[-1] != 0:
                n2 = nxt[p[-1]]
                if n2 < 0 or n2 in p:
                    ok = False; break
                p.append(int(n2))
            if ok and tuple(p) not in [tuple(q) for q in paths[s]]:
                paths[s].append(tuple(p))
                for a, b in zip(p[:-1], p[1:]):
                    use[a, b] += 1
    return paths


# ----------------------------------------------------------------------------
# adversary
# ----------------------------------------------------------------------------
def make_adversary(cfg, rng, prr):
    N = cfg["N"]
    nonsink = np.arange(1, N)
    nm = int(round(cfg["mal_frac"] * (N - 1)))
    mal = np.zeros(N, bool)
    mal[rng.choice(nonsink, nm, replace=False)] = True
    sc = cfg["scenario"]
    kind = np.array([""] * N, dtype=object)
    drop = rng.uniform(0, cfg["honest_drop"], N)             # benign queue drops
    drop[0] = 0.0
    period = np.zeros(N, int); phase = np.zeros(N, int)
    scape = -np.ones(N, int)
    idx = np.nonzero(mal)[0]
    if sc == "mixed":
        kinds = rng.choice(["grayhole", "lowrate", "onoff", "blackhole"], len(idx),
                           p=[0.4, 0.2, 0.3, 0.1])
    else:
        kinds = np.array([sc] * len(idx), dtype=object)
    for v, kd in zip(idx, kinds):
        kind[v] = kd
        if kd in ("grayhole", "slander"):
            drop[v] = rng.uniform(0.3, 0.8) if cfg["fixed_drop"] is None else cfg["fixed_drop"]
        elif kd == "blackhole":
            drop[v] = 1.0
        elif kd == "lowrate":
            drop[v] = rng.uniform(0.10, 0.25)
        elif kd == "onoff":
            drop[v] = 0.7; period[v] = 10; phase[v] = rng.integers(0, 20)
        elif kd == "scapegoat":
            drop[v] = rng.uniform(0.5, 0.9)
            nb = [u for u in np.nonzero(prr[v] > 0)[0] if u != 0 and not mal[u]]
            scape[v] = rng.choice(nb) if nb else -1
    slander = sc in ("slander", "scapegoat", "mixed")
    return dict(mal=mal, kind=kind, drop=drop, period=period, phase=phase,
                scape=scape, slander=slander)


def eff_drop(adv, v, t, path):
    d = adv["drop"][v]
    if adv["period"][v] > 0:                                  # on-off attacker
        if ((t + adv["phase"][v]) // adv["period"][v]) % 2 == 1:
            return 0.0
    if adv["scape"][v] >= 0:                                  # scapegoating
        return d if adv["scape"][v] in path else 0.0
    return d


# ----------------------------------------------------------------------------
# one epoch of packet forwarding along a path
# ----------------------------------------------------------------------------
def send(path, n, t, hp_t, prr_t, adv, cfg, rng, wd_obs=None, energy=None, dmat=None, nodeE=None):
    """returns delivered count; records watchdog observations and energy."""
    alive = n
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        if alive == 0:
            break
        if i > 0:                                             # relay u decides to drop
            fwd = rng.binomial(alive, 1.0 - eff_drop(adv, u, t, path))
            if wd_obs is not None:                            # upstream watchdog on u
                w = path[i - 1]
                seen = rng.binomial(fwd, prr_t[u, w])         # overhearing success
                wd_obs[w, u, 0] += seen; wd_obs[w, u, 1] += alive
            alive = fwd
        if alive == 0:
            break
        p = prr_t[u, v]
        if energy is not None:
            att = (1 - (1 - p) ** cfg["R"]) / max(p, 1e-6)    # expected attempts
            e_tx = cfg["bits"] * (cfg["Eelec"] + cfg["eps_amp"] * dmat[u, v] ** 2)
            energy[0] += alive * att * (e_tx + cfg["bits"] * cfg["Eelec"])
            if nodeE is not None:
                nodeE[u] += alive * att * e_tx; nodeE[v] += alive * att * cfg["bits"] * cfg["Eelec"]
        alive = rng.binomial(alive, hp_t[u, v])
    return alive


# ----------------------------------------------------------------------------
# proposed estimator: link-compensated penalised binomial tomography
# ----------------------------------------------------------------------------
class Tomography:
    def __init__(self, N, cfg):
        self.N, self.cfg = N, cfg
        self.paths, self.index = [], {}
        self.n, self.k, self.l = [], [], []
        self.theta = np.zeros(N); self.sig = np.full(N, 3.0)

    def add(self, path, n, k, lhat):
        key = tuple(path)
        if key not in self.index:
            self.index[key] = len(self.paths); self.paths.append(key)
            self.n.append(0.0); self.k.append(0.0); self.l.append(lhat)
        j = self.index[key]
        tot = self.n[j] + n
        self.l[j] = (self.l[j] * self.n[j] + lhat * n) / max(tot, 1e-9)
        self.n[j] = tot; self.k[j] += k

    def decay(self, g):
        self.n = [x * g for x in self.n]; self.k = [x * g for x in self.k]

    def incidence(self):
        rows, cols = [], []
        for j, p in enumerate(self.paths):
            for v in p[1:-1]:
                rows.append(j); cols.append(v)
        return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                 shape=(len(self.paths), self.N))

    def fit(self, iters=40):
        if not self.paths:
            return
        A = self.incidence(); n = np.array(self.n); k = np.array(self.k)
        l = np.clip(np.array(self.l), 1e-3, 0.999)
        if not self.cfg["link_comp"]:
            l = np.full_like(l, 0.999)
        lam = self.cfg["lam"]; th = self.theta.copy()

        def obj(th):
            q = np.clip(l * np.exp(-(A @ th)), 1e-9, 1 - 1e-9)
            return -(k * np.log(q) + (n - k) * np.log(1 - q)).sum() + lam * th.sum()

        f = obj(th)
        for _ in range(iters):
            q = np.clip(l * np.exp(-(A @ th)), 1e-9, 1 - 1e-9)
            grad = (A.T @ (k - (n - k) * q / (1 - q))) + lam    # dNLL/dtheta
            hdiag = A.T @ (n * q / (1 - q)) + 1e-3
            step = 1.0
            while True:
                th_new = np.maximum(th - step * grad / hdiag, 0.0)
                f_new = obj(th_new)
                if f_new <= f + 1e-9 or step < 1e-4:
                    break
                step *= 0.5
            if abs(f - f_new) < 1e-6 * (1 + abs(f)):
                th, f = th_new, f_new; break
            th, f = th_new, f_new
        q = np.clip(l * np.exp(-(A @ th)), 1e-9, 1 - 1e-9)
        W = n * q / (1 - q)
        F = (A.T @ sparse.diags(W) @ A).toarray() + 0.05 * np.eye(self.N)
        try:
            cov = np.linalg.inv(F)
            sig = np.sqrt(np.clip(np.diag(cov), 1e-8, None))
        except np.linalg.LinAlgError:
            sig = 1.0 / np.sqrt(np.diag(F))
        self.theta, self.sig = th, np.minimum(sig, 3.0)


# ----------------------------------------------------------------------------
# simulation driver for one method
# ----------------------------------------------------------------------------
METHODS = ["ETX-SP", "WD-Beta", "BRT", "BC-ML", "QL-Route", "Tomo-LS", "LATTICE"]


def run(method, seed, cfg_over=None, model=None, collect=False, timing=False):
    cfg = dict(DEF); cfg.update(cfg_over or {})
    rng = np.random.default_rng(seed)
    xy, dmat, prr = make_topology(cfg, rng)
    adv = make_adversary(cfg, rng, prr)
    N, T, R = cfg["N"], cfg["T"], cfg["R"]
    sim_rng = np.random.default_rng(seed * 7919 + 13)
    cands = candidate_paths(prr, cfg, np.random.default_rng(seed + 101))
    cands0 = {s_: list(v_) for s_, v_ in cands.items()}
    quar = np.zeros(N, bool); qtime = np.full(N, -1)
    nb = (prr > 0)
    # watchdog / recommendation statistics
    wd = np.zeros((N, N, 2))
    # beacon link estimates (EWMA of beacon PRR) and effective sample count
    phat = prr.copy() * 0 + 0.5 * nb; pcnt = np.zeros_like(prr)
    tomo = Tomography(N, cfg)
    logM = np.zeros((N, len(cfg["grid"])))                   # e-process per grid point
    E = np.ones(N)
    # bandit stats for QL-Route
    qs = {s: np.zeros(len(cands[s])) for s in cands}; qn = {s: np.zeros(len(cands[s])) for s in cands}
    # Tomo-LS path stats
    gen = deliv = 0; energy = np.zeros(1); probe_pk = 0; nodeE = np.zeros(N)
    ledger_bytes = 0; rows = []; est_time = 0.0
    e_hist = []; quar_hist = []
    thr = cfg["thr"]

    for t in range(T):
        prr_t = np.clip(prr + sim_rng.normal(0, cfg["fade"], prr.shape), 0, 1) * nb
        hp_t = hop_prob(prr_t, R)
        # beacons -> link estimates committed to the ledger
        bc = sim_rng.binomial(cfg["beacons"], prr_t) / cfg["beacons"]
        phat = np.where(nb, 0.8 * phat + 0.2 * bc, 0.0) if t else np.where(nb, bc, 0.0)
        pcnt = 0.8 * pcnt + cfg["beacons"]
        p_lo = np.clip(phat - cfg["z_link"] * np.sqrt(phat * (1 - phat) / np.maximum(pcnt, 1)), 0.01, 1)
        hp_hat, hp_lo = hop_prob(phat, R), hop_prob(p_lo, R)

        def lprod(p, h):
            return float(np.prod([h[a, b] for a, b in zip(p[:-1], p[1:])]))

        # ------------- trust values used for routing by each method -------------
        if method in ("WD-Beta", "BRT", "BC-ML"):
            trust = node_trust(method, wd, adv, nb, model, cfg, cands, tomo)
        if method == "LATTICE":
            th_r = tomo.theta + 0.5 * tomo.sig
            pi = norm.cdf((tomo.theta - (-math.log(1 - cfg["delta0"]))) / np.maximum(tomo.sig, 1e-6))
            pi[quar] = 0.0; pi[0] = 0.0
        epoch_obs = []
        for s in range(1, N):
            if quar[s]:
                continue
            cl = [p for p in cands[s] if not any(quar[v] for v in p[1:-1])]
            if not cl:
                cands[s] = [p for p in candidate_paths(prr, dict(cfg, K=2), sim_rng,
                                                        banned=set(np.nonzero(quar)[0]))[s]] if True else []
                cl = cands[s]; qs[s] = np.zeros(len(cl)); qn[s] = np.zeros(len(cl))
                if not cl:
                    gen += cfg["n_data"]; continue
            hops = [lprod(p, hp_hat) for p in cl]
            if method == "ETX-SP":
                j = int(np.argmax(hops))
            elif method in ("WD-Beta", "BRT", "BC-ML"):
                sc_ = [math.log(max(h, 1e-9)) + sum(math.log(max(trust[v], 0.05)) for v in p[1:-1])
                       for h, p in zip(hops, cl)]
                j = int(np.argmax(sc_))
            elif method == "QL-Route":
                ii = [k for k, p in enumerate(cands[s]) if p in cl]
                tot = qn[s][ii].sum() + 1
                ucb = [qs[s][k] / max(qn[s][k], 1) + math.sqrt(2 * math.log(tot) / max(qn[s][k], 1e-9))
                       if qn[s][k] > 0 else 9.0 for k in ii]
                j = int(np.argmax(ucb))
            elif method == "Tomo-LS":
                j = int(sim_rng.integers(len(cl)))
            elif method == "LATTICE":
                sc_ = [math.log(max(h, 1e-9)) - sum(th_r[v] for v in p[1:-1]) for h, p in zip(hops, cl)]
                j = int(np.argmax(sc_))
            p = cl[j]
            k = send(p, cfg["n_data"], t, hp_t, prr_t, adv, cfg, sim_rng,
                     wd_obs=wd, energy=energy, dmat=dmat, nodeE=nodeE)
            gen += cfg["n_data"]; deliv += k
            epoch_obs.append((p, cfg["n_data"], k, lprod(p, hp_hat), lprod(p, hp_lo)))
            if method == "QL-Route":
                kk = cands[s].index(p); qs[s][kk] += k / cfg["n_data"]; qn[s][kk] += 1
            # probe plane (proposed only): one packet on the identifiability-maximising path
            if method == "LATTICE" and cfg["n_probe"] > 0:
                if cfg["separate"]:
                    ig = []
                    for pp in cl:
                        rel = pp[1:-1]; val = 0.0
                        for v in rel:
                            other = 1.0
                            for w_ in rel:
                                if w_ != v:
                                    other *= (1 - pi[w_])
                            val += pi[v] * other
                        ig.append(val)
                    pp = cl[int(np.argmax(ig))]
                else:
                    pp = p
                kp = send(pp, cfg["n_probe"], t, hp_t, prr_t, adv, cfg, sim_rng,
                          energy=energy, dmat=dmat, nodeE=nodeE)
                probe_pk += cfg["n_probe"]
                epoch_obs.append((pp, cfg["n_probe"], kp, lprod(pp, hp_hat), lprod(pp, hp_lo)))

        # ------------------- ledger: evidence actually seen by the contract ----------
        obs_eff = []
        for (p, n, k, lh, ll) in epoch_obs:
            if not cfg["ledger"] and method == "LATTICE":
                # unanchored reports travel back through relays: an insider rewrites
                # the sent counter so that its own drops become invisible
                if any(adv["mal"][v] for v in p[1:-1]):
                    n = max(k, int(round(k / max(lh, 1e-3))))
            obs_eff.append((p, n, k, lh, ll))
        if method == "LATTICE":
            ledger_bytes += 80 + 32 + 96 + 9 * len(obs_eff)         # header+root+QC+records
        elif method in ("WD-Beta",):
            ledger_bytes += 0
        elif method in ("BRT", "BC-ML"):
            ledger_bytes += 80 + 32 + 96 + 6 * int(nb.sum())
            if method == "BC-ML":
                ledger_bytes += 9 * len(obs_eff)
        elif method in ("Tomo-LS", "QL-Route"):
            ledger_bytes += 80 + 32 + 96 + 9 * len(obs_eff)

        # ------------------- detection / quarantine ---------------------------------
        if method == "LATTICE":
            t0 = time.perf_counter()
            # (i) e-process update with predictable (previous-epoch) bounds
            th_up = tomo.theta + (cfg["z"] * tomo.sig if cfg["conservative"] else 0.0)
            d0 = cfg["delta0"]; grid = np.array(cfg["grid"])
            for (p, n, k, lh, ll) in obs_eff:
                rel = p[1:-1]
                if not rel:
                    continue
                base = (ll if cfg["link_comp"] else 0.999)
                for v in rel:
                    if quar[v]:
                        continue
                    c = base * math.exp(-sum(th_up[u] for u in rel if u != v))
                    q0 = c * (1 - d0); q1 = c * (1 - grid)
                    llr = k * np.log((1 - grid) / (1 - d0)) + (n - k) * np.log((1 - q1) / max(1 - q0, 1e-12))
                    logM[v] += llr
            E = np.exp(np.clip(logM, -50, 50)).mean(axis=1)
            E[0] = 0.0
            # (ii) tomography refit with forgetting
            tomo.decay(cfg["gamma"])
            for (p, n, k, lh, ll) in obs_eff:
                tomo.add(p, n, k, lh)
            tomo.fit()
            # (iii) e-BH quarantine
            act = np.nonzero(~quar)[0]; act = act[act != 0]
            m = len(act)
            if cfg["ebh"]:
                order = act[np.argsort(-E[act])]
                kstar = 0
                for r in range(1, m + 1):
                    if E[order[r - 1]] >= m / (cfg["alpha"] * r):
                        kstar = r
                rej = order[:kstar]
            else:
                dl = 1 - np.exp(-tomo.theta)
                rej = act[dl[act] > (thr if thr is not None else 0.3)]
            for v in rej:
                quar[v] = True; qtime[v] = t
            est_time += time.perf_counter() - t0
            e_hist.append(E.copy())
        else:
            score = None
            if method == "Tomo-LS":
                for (p, n, k, lh, ll) in obs_eff:
                    tomo.add(p, n, k, lh)
                if t % 2 == 1 or t == T - 1:
                    score = tomo_ls_score(tomo, N)
                    tomo._ls = score
                else:
                    score = getattr(tomo, "_ls", np.zeros(N))
                tau = 0.3 if thr is None else thr
                flag = score > tau
            elif method == "QL-Route":
                score = ql_suspicion(qs, qn, cands, N)
                tau = 0.5 if thr is None else thr
                flag = score > tau
            elif method in ("WD-Beta", "BRT", "BC-ML"):
                for (p, n, k, lh, ll) in obs_eff:
                    tomo.add(p, n, k, lh)              # ledger path records (BC-ML feature)
                tr = node_trust(method, wd, adv, nb, model, cfg, cands, tomo)
                tau = {"WD-Beta": 0.55, "BRT": 0.5, "BC-ML": 0.5}[method] if thr is None else thr
                flag = tr < tau
                if collect:
                    feats = ml_features(wd, adv, nb, tomo, N)
                    for v in range(1, N):
                        rows.append(np.r_[feats[v], float(adv["mal"][v]), t])
            else:
                flag = np.zeros(N, bool)
            if method != "ETX-SP" and t >= 5:
                flag[0] = False
                newq = flag & ~quar
                quar |= newq; qtime[newq] = t
        quar_hist.append(quar.copy())

    mal = adv["mal"].copy()
    # insiders that lie on no candidate route can never relay traffic (dormant);
    # they are excluded from the detection statistics for every method alike
    relay = np.zeros(N, bool)
    for s_ in cands0:
        for p_ in cands0[s_]:
            relay[list(p_[1:-1])] = True
    dormant = mal & ~relay
    ev = np.ones(N, bool); ev[0] = False; ev[dormant] = False
    tp = int((quar & mal & ev).sum()); fp = int((quar & ~mal & ev).sum())
    fn = int((~quar & mal & ev).sum()); tn = int((~quar & ~mal & ev).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    den = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1))
    mcc = (tp * tn - fp * fn) / den
    det = qtime[mal & quar]
    out = dict(method=method, seed=seed, tp=tp, fp=fp, fn=fn, tn=tn, precision=prec,
               recall=rec, f1=f1, mcc=mcc, fdr=fp / max(tp + fp, 1),
               fpr=fp / max(fp + tn, 1), delay=float(det.mean()) if len(det) else float(T),
               pdr=deliv / max(gen, 1), energy_mJ=1e3 * energy[0] / max(deliv, 1),
               ledger_B=ledger_bytes / T, est_ms=1e3 * est_time / T,
               probe_frac=probe_pk / max(gen, 1), dormant=int(dormant.sum()),
               n_mal=int((mal & ev).sum()),
               nodeE_max=float(1e3 * nodeE[1:].max() / T), nodeE_p95=float(1e3 * np.percentile(nodeE[1:], 95) / T),
               nodeE_mean=float(1e3 * nodeE[1:].mean() / T))
    # per-kind recall
    for kd in ("grayhole", "lowrate", "onoff", "blackhole", "scapegoat", "slander"):
        sel = mal & ev & (adv["kind"] == kd)
        if sel.any():
            out["rec_" + kd] = float((quar & sel).sum() / sel.sum())
    # scapegoat victims falsely quarantined
    sv = adv["scape"][adv["scape"] >= 0]
    out["scape_framed"] = float(quar[sv].mean()) if len(sv) else np.nan
    if timing or collect:
        out["_quar_hist"] = np.array(quar_hist); out["_mal"] = mal; out["_ev"] = ev
        out["_theta"] = tomo.theta.copy(); out["_sig"] = tomo.sig.copy()
        out["_ls"] = getattr(tomo, "_ls", None)
        out["_obs"] = np.asarray(tomo.incidence().sum(0)).ravel() > 0 if tomo.paths else np.zeros(N, bool)
        dtrue = adv["drop"].copy(); dtrue[adv["period"] > 0] = adv["drop"][adv["period"] > 0] / 2
        out["_dtrue"] = dtrue
        out["_nodeE"] = 1e3 * nodeE[1:] / T
        out["_E"] = np.array(e_hist) if e_hist else None
        out["_rows"] = np.array(rows) if rows else None
    return out


# ----------------------------------------------------------------------------
# baselines
# ----------------------------------------------------------------------------
def node_trust(method, wd, adv, nb, model, cfg, cands, tomo):
    N = wd.shape[0]
    seen, recv = wd[:, :, 0], wd[:, :, 1]
    if method == "WD-Beta":
        # each node uses its own direct observations; the routing table of the sink
        # aggregates direct beta evidence (no recommendations)
        a = seen.sum(0) + 1; b = (recv - seen).sum(0) + 1
        return a / (a + b)
    if method in ("BRT", "BC-ML"):
        # recommendations: every observer reports a forwarding ratio to the ledger
        ratio = np.where(recv > 0, (seen + 1) / (recv + 2), np.nan)
        if adv["slander"]:
            mal = adv["mal"]
            for w in np.nonzero(mal)[0]:
                obs = recv[w] > 0
                ratio[w, obs & ~mal] = 0.05          # bad-mouthing honest nodes
                ratio[w, obs & mal] = 0.98           # ballot stuffing for colluders
        if method == "BRT":
            # reporter-credibility weighted aggregation (two refinement rounds)
            tr = np.ones(N) * 0.8
            for _ in range(2):
                wgt = np.where(np.isnan(ratio), 0.0, tr[:, None])
                num = np.nansum(np.nan_to_num(ratio) * wgt, axis=0)
                den = wgt.sum(0)
                tr = np.where(den > 0, num / np.maximum(den, 1e-9), 0.8)
            return tr
        feats = ml_features(wd, adv, nb, tomo, N, ratio=ratio)
        if model is None:
            return np.ones(N)
        pr = model.predict_proba(feats)[:, 1]
        return 1.0 - pr
    raise ValueError(method)


def ml_features(wd, adv, nb, tomo, N, ratio=None):
    seen, recv = wd[:, :, 0], wd[:, :, 1]
    if ratio is None:
        ratio = np.where(recv > 0, (seen + 1) / (recv + 2), np.nan)
        if adv["slander"]:
            mal = adv["mal"]
            for w in np.nonzero(mal)[0]:
                obs = recv[w] > 0
                ratio[w, obs & ~mal] = 0.05; ratio[w, obs & mal] = 0.98
    with np.errstate(all="ignore"):
        mean = np.nan_to_num(np.nanmean(ratio, 0), nan=0.8)
        med = np.nan_to_num(np.nanmedian(ratio, 0), nan=0.8)
        sd = np.nan_to_num(np.nanstd(ratio, 0), nan=0.0)
        mn = np.nan_to_num(np.nanmin(ratio, 0), nan=0.8)
    cnt = (~np.isnan(ratio)).sum(0)
    direct = (seen.sum(0) + 1) / (recv.sum(0) + 2)
    # path-delivery feature from ledger path records (normalised by link factor)
    pd = np.zeros(N); pw = np.zeros(N)
    for j, p in enumerate(tomo.paths):
        if tomo.n[j] <= 0:
            continue
        r = (tomo.k[j] / tomo.n[j]) / max(tomo.l[j], 1e-3)
        for v in p[1:-1]:
            pd[v] += tomo.n[j] * min(r, 1.2); pw[v] += tomo.n[j]
    pdel = np.where(pw > 0, pd / np.maximum(pw, 1e-9), 1.0)
    deg = nb.sum(1)
    return np.c_[mean, med, sd, mn, cnt, direct, pdel, np.log1p(pw), deg]


def tomo_ls_score(tomo, N):
    from scipy.optimize import nnls
    if not tomo.paths:
        return np.zeros(N)
    A = tomo.incidence().toarray(); n = np.array(tomo.n); k = np.array(tomo.k)
    l = np.clip(np.array(tomo.l), 1e-3, 1)
    y = -np.log(np.clip((k + 0.5) / (n + 1) / l, 1e-3, 1.0))
    wgt = np.sqrt(n)
    cols = np.nonzero(A.sum(0) > 0)[0]
    x, _ = nnls(A[:, cols] * wgt[:, None], y * wgt, maxiter=2000)
    th = np.zeros(N); th[cols] = x
    return 1 - np.exp(-th)


def ql_suspicion(qs, qn, cands, N):
    num = np.zeros(N); den = np.zeros(N)
    for s in qs:
        for k, p in enumerate(cands[s]):
            if k < len(qn[s]) and qn[s][k] > 0:
                r = qs[s][k] / qn[s][k]
                for v in p[1:-1]:
                    num[v] += qn[s][k] * (1 - r); den[v] += qn[s][k]
    return np.where(den > 3, num / np.maximum(den, 1e-9), 0.0)


def train_bcml(seeds, cfg_over=None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, y = [], []
    for s in seeds:
        o = run("WD-Beta", s, dict(cfg_over or {}, thr=-1.0), collect=True)
        r = o["_rows"]; r = r[r[:, -1] >= 5]
        X.append(r[:, :-2]); y.append(r[:, -2])
    X = np.vstack(X); y = np.concatenate(y)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                         class_weight="balanced", random_state=0)
    clf.fit(X, y)
    return clf
