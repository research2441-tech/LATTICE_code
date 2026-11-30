"""Time-resolved curves, e-process trajectories, consensus latency model, statistics."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, pickle, time, warnings
import numpy as np
from multiprocessing import Pool
from scipy import stats
import lattice as L
warnings.filterwarnings("ignore")
OUT = "results"
FAST = int(os.environ.get("FAST", "0"))
_MODEL = None


def _init():
    global _MODEL
    _MODEL = pickle.load(open(OUT + "/bcml.pkl", "rb"))


def _curve(a):
    m, s, c = a
    o = L.run(m, s, c, model=_MODEL if m == "BC-ML" else None, timing=True)
    q = o["_quar_hist"]; mal = o["_mal"]; ev = o["_ev"]
    nm = max((mal & ev).sum(), 1); nh = max((~mal & ev).sum(), 1)
    rec = (q[:, mal & ev]).sum(1) / nm
    fq = (q[:, ~mal & ev]).sum(1) / nh
    return m, rec.tolist(), fq.tolist()


def curves():
    tuned = json.load(open(OUT + "/tuned.json"))
    seeds = list(range(1000, 1010 if not FAST else 1002))
    jobs = []
    for m in L.METHODS[1:]:
        c = {"thr": tuned[m]} if m in tuned else {}
        jobs += [(m, s, c) for s in seeds]
    with Pool(2, initializer=_init) as p:
        res = p.map(_curve, jobs)
    out = {}
    for m in L.METHODS[1:]:
        r = [x for x in res if x[0] == m]
        out[m] = dict(rec=np.mean([x[1] for x in r], 0).tolist(),
                      rec_sd=np.std([x[1] for x in r], 0).tolist(),
                      fq=np.mean([x[2] for x in r], 0).tolist())
    json.dump(out, open(OUT + "/curves.json", "w"))


def trajectories():
    o = L.run("LATTICE", 1003, {}, timing=True)
    cfg = dict(L.DEF); rng = np.random.default_rng(1003)
    xy, d, prr = L.make_topology(cfg, rng); adv = L.make_adversary(cfg, rng, prr)
    E = o["_E"]; mal = o["_mal"]
    json.dump(dict(logE=np.log10(np.maximum(E, 1e-30)).tolist(), mal=mal.tolist(),
                   kind=[str(k) for k in adv["kind"]], qhist=o["_quar_hist"].astype(int).tolist(),
                   xy=xy.tolist()), open(OUT + "/traj.json", "w"))
    # Ville check: honest nodes whose e-process ever exceeds 1/a
    hits = {a: [] for a in (0.2, 0.1, 0.05, 0.01)}
    for s in range(1000, 1020 if not FAST else 1003):
        o = L.run("LATTICE", s, {"ebh": False, "thr": 9.9}, timing=True)   # no quarantine
        E = o["_E"]; mal = o["_mal"]; hon = ~mal; hon[0] = False
        sup = E[:, hon].max(0)
        for a in hits:
            hits[a].append(float((sup >= 1 / a).mean()))
    json.dump({str(a): v for a, v in hits.items()}, open(OUT + "/ville.json", "w"))


def _est(a):
    m, s = a
    o = L.run(m, s, {}, timing=True)
    keep = o["_obs"].copy(); keep[0] = False
    th = o["_theta"] if m == "LATTICE" else -np.log(np.clip(1 - o["_ls"], 1e-6, 1))
    return dict(method=m, seed=s, dtrue=o["_dtrue"][keep].tolist(), dhat=(1 - np.exp(-th[keep])).tolist(),
                mal=o["_mal"][keep].tolist(), theta=th[keep].tolist(),
                sig=(o["_sig"][keep].tolist() if m == "LATTICE" else None))


def estimates():
    seeds = list(range(1000, 1020 if not FAST else 1002))
    with Pool(2) as p:
        res = p.map(_est, [(m, s) for m in ("LATTICE", "Tomo-LS") for s in seeds])
    json.dump(res, open(OUT + "/estimates.json", "w"))


def _en(a):
    m, s, c = a
    o = L.run(m, s, c, model=_MODEL if m == "BC-ML" else None, timing=True)
    return dict(method=m, seed=s, mcc=o["mcc"], nodeE=o["_nodeE"].tolist(), mx=o["nodeE_max"],
                p95=o["nodeE_p95"], mean=o["nodeE_mean"])


def energy_dist():
    tuned = json.load(open(OUT + "/tuned.json"))
    seeds = list(range(1000, 1020 if not FAST else 1002))
    jobs = [(m, s, {"thr": tuned[m]} if m in tuned else {}) for m in ("ETX-SP", "BC-ML", "Tomo-LS", "LATTICE") for s in seeds]
    with Pool(2, initializer=_init) as p:
        res = p.map(_en, jobs)
    json.dump(res, open(OUT + "/energy.json", "w"))


def consensus(trials=4000, seed=7):
    """Monte-Carlo commit latency and message load of PBFT vs. chained HotStuff
    among m gateway validators (one-way delay lognormal, median 3 ms)."""
    rng = np.random.default_rng(seed)
    t_sig, t_ver, t_agg = 0.05, 0.12, 1.2          # ms, per-operation costs (model inputs)
    rows = []
    for m in [4, 7, 10, 13, 16, 19, 25]:
        f = (m - 1) // 3; q = 2 * f + 1
        lat_p, lat_h = [], []
        for _ in range(trials):
            D = rng.lognormal(np.log(3.0), 0.45, (6, m, m))
            # PBFT: pre-prepare (leader->all), prepare (all->all), commit (all->all)
            t1 = D[0, 0] + t_ver                                   # arrival of pre-prepare
            t2 = np.sort(t1[:, None] + D[1] + t_ver, axis=0)[q - 1] # q-th prepare received
            t3 = np.sort(t2[:, None] + D[2] + t_ver, axis=0)[q - 1]
            lat_p.append(np.median(t3) + t_sig)
            # HotStuff: 3 vote phases to leader + decide broadcast; QC verified once
            tl = 0.0
            for ph in range(3):
                arr = tl + D[3 + ph, 0] + t_ver                    # proposal/QC reaches replicas
                votes = np.sort(arr + D[3 + ph, :, 0] + t_sig)
                tl = votes[q - 1] + t_agg
            lat_h.append(tl + np.median(D[5, 0]) + t_ver)
        msg_p = (m - 1) + 2 * m * (m - 1)
        msg_h = 4 * (m - 1) * 2
        rows.append(dict(m=m, f=f, pbft_ms=float(np.median(lat_p)), pbft_p95=float(np.percentile(lat_p, 95)),
                         hs_ms=float(np.median(lat_h)), hs_p95=float(np.percentile(lat_h, 95)),
                         pbft_msgs=msg_p, hs_msgs=msg_h,
                         pbft_kB=msg_p * 0.18, hs_kB=msg_h * 0.18 + 4 * 0.096))
    json.dump(rows, open(OUT + "/consensus.json", "w"))


def scaling():
    rows = []
    for N in [50, 100, 150, 200, 300]:
        area = 250.0 * np.sqrt(N / 100)
        for s in range(1000, 1003):
            t = time.perf_counter()
            o = L.run("LATTICE", s, {"N": N, "area": float(area), "T": 40})
            rows.append(dict(N=N, est_ms=o["est_ms"], ledger_B=o["ledger_B"],
                             wall_s=time.perf_counter() - t))
    json.dump(rows, open(OUT + "/scaling.json", "w"))


# ------------------------------------------------------------------ statistics
def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None]).sum(); lt = (a[:, None] < b[None]).sum()
    return (gt - lt) / (len(a) * len(b))


def boot_ci(x, B=5000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x)
    bs = rng.choice(x, (B, len(x))).mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def statistics():
    r = json.load(open(OUT + "/E1.json"))
    out = {"pairwise": [], "ci": {}}
    get = lambda m, k: np.array([x[k] for x in sorted(r, key=lambda z: z["seed"]) if x["method"] == m])
    base = get("LATTICE", "mcc")
    for m in L.METHODS:
        out["ci"][m] = {k: boot_ci(get(m, k)) for k in ("mcc", "fdr", "pdr")}
    pv = []
    for m in L.METHODS[:-1]:
        o = get(m, "mcc")
        w = stats.wilcoxon(base, o, alternative="greater", zero_method="wilcox")
        pv.append(w.pvalue)
        out["pairwise"].append(dict(baseline=m, diff=float(np.mean(base - o)),
                                    W=float(w.statistic), p=float(w.pvalue),
                                    delta=float(cliffs_delta(base, o))))
    # Holm correction
    order = np.argsort(pv); k = len(pv); adj = np.zeros(k); run = 0
    for i, j in enumerate(order):
        run = max(run, (k - i) * pv[j]); adj[j] = min(run, 1.0)
    for d, a in zip(out["pairwise"], adj):
        d["p_holm"] = float(a)
    # FDR one-sided test: LATTICE empirical FDR vs nominal 0.05
    f = get("LATTICE", "fdr")
    out["fdr_test"] = dict(mean=float(f.mean()), ci=boot_ci(f),
                           p=float(stats.wilcoxon(f - 0.05, alternative="less").pvalue))
    # Friedman + Nemenyi over blocks = (scenario, seed) of E4 plus E1
    e4 = json.load(open(OUT + "/E4.json"))
    blocks = {}
    for x in e4 + [dict(y, scenario="mixed") for y in r]:
        blocks.setdefault((x["scenario"], x["seed"]), {})[x["method"]] = x["mcc"]
    meths = L.METHODS
    M = np.array([[b[m] for m in meths] for b in blocks.values() if len(b) == len(meths)])
    fr = stats.friedmanchisquare(*M.T)
    ranks = np.array([stats.rankdata(-row) for row in M]).mean(0)
    n, kk = M.shape
    q05 = {7: 2.949}[kk]
    cd = q05 * np.sqrt(kk * (kk + 1) / (6 * n))
    out["friedman"] = dict(chi2=float(fr.statistic), p=float(fr.pvalue), n_blocks=int(n),
                           ranks=dict(zip(meths, ranks.tolist())), cd=float(cd))
    json.dump(out, open(OUT + "/stats.json", "w"), indent=1)


if __name__ == "__main__":
    import sys
    for step in (sys.argv[1:] or ["curves", "trajectories", "consensus", "scaling", "statistics", "estimates", "energy_dist"]):
        t = time.time(); globals()[step](); print(step, round(time.time() - t, 1), flush=True)
