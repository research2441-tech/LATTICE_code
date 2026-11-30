"""Runs every experiment reported in the manuscript and stores raw per-run rows."""
import os
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, sys, time, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np
from multiprocessing import Pool
import lattice as L

OUT = "results"; os.makedirs(OUT, exist_ok=True)
TEST = list(range(1000, 1020))       # 20 test seeds
VAL = list(range(500, 506))          # 6 validation seeds (threshold tuning only)
TRAIN = list(range(300, 312))        # 12 training seeds (BC-ML only)
FAST = int(os.environ.get("FAST", "0"))
if FAST:
    TEST = TEST[:4]; VAL = VAL[:2]; TRAIN = TRAIN[:3]

_MODEL = None


def _init(path):
    global _MODEL
    with open(path, "rb") as f:
        _MODEL = pickle.load(f)


def _job(a):
    m, s, c = a
    o = L.run(m, s, c, model=_MODEL if m == "BC-ML" else None)
    o["cfg"] = json.dumps(c, sort_keys=True)
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
            for k, v in o.items() if not k.startswith("_")}


def pool_map(jobs):
    with Pool(2, initializer=_init, initargs=(OUT + "/bcml.pkl",)) as p:
        return p.map(_job, jobs, chunksize=1)


def save(name, rows):
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump(rows, f)


def main():
    t0 = time.time()
    # ------------------------------------------------------------ BC-ML training
    if not os.path.exists(OUT + "/bcml.pkl"):
        clf = L.train_bcml(TRAIN)
        with open(OUT + "/bcml.pkl", "wb") as f:
            pickle.dump(clf, f)
    print("trained", time.time() - t0, flush=True)

    # ------------------------------------------------------------ threshold tuning
    grids = {"WD-Beta": [0.3, 0.35, 0.4, 0.45, 0.5, 0.55],
             "BRT": [0.2, 0.3, 0.4, 0.5, 0.6],
             "BC-ML": [0.2, 0.3, 0.4, 0.5, 0.6],
             "QL-Route": [0.3, 0.4, 0.5, 0.6, 0.7],
             "Tomo-LS": [0.2, 0.3, 0.4, 0.5, 0.6],
             "LATTICE-noEBH": [0.2, 0.3, 0.4, 0.5, 0.6]}
    if os.path.exists(OUT + "/tuned.json"):
        tuned = json.load(open(OUT + "/tuned.json"))
    else:
        jobs = []
        for m, g in grids.items():
            mm = "LATTICE" if m == "LATTICE-noEBH" else m
            for th in g:
                c = {"thr": th}
                if m == "LATTICE-noEBH":
                    c["ebh"] = False
                jobs += [(mm, s, c) for s in VAL]
        res = pool_map(jobs)
        tuned = {}; tune_rows = []
        for m, g in grids.items():
            best = None
            for th in g:
                sel = [r for r in res if json.loads(r["cfg"]).get("thr") == th and
                       (r["method"] == m or (m == "LATTICE-noEBH" and r["method"] == "LATTICE"
                                             and json.loads(r["cfg"]).get("ebh") is False))]
                sc = np.mean([r["mcc"] for r in sel]); tune_rows.append((m, th, sc))
                if best is None or sc > best[1]:
                    best = (th, sc)
            tuned[m] = best[0]
        json.dump(tuned, open(OUT + "/tuned.json", "w")); save("tuning", tune_rows)
    print("tuned", tuned, time.time() - t0, flush=True)

    def mcfg(m, extra=None):
        c = dict(extra or {})
        if m in tuned and m != "LATTICE":
            c["thr"] = tuned[m]
        return c

    methods = L.METHODS
    # ------------------------------------------------------------ E1 main benchmark
    if not os.path.exists(OUT + "/E1.json"):
        save("E1", pool_map([(m, s, mcfg(m)) for m in methods for s in TEST]))
    print("E1", time.time() - t0, flush=True)

    # ------------------------------------------------------------ E2 ablation
    if not os.path.exists(OUT + "/E2.json"):
        abl = {"Full": {}, "w/o separating probes": {"separate": False},
               "w/o conservative bound": {"z": 0.0},
               "w/o link compensation": {"link_comp": False},
               "w/o e-BH (tuned threshold)": {"ebh": False, "thr": tuned["LATTICE-noEBH"]},
               "w/o ledger anchoring": {"ledger": False}}
        rows = []
        for name, c in abl.items():
            r = pool_map([("LATTICE", s, c) for s in TEST])
            for x in r:
                x["variant"] = name
            rows += r
        save("E2", rows)
    print("E2", time.time() - t0, flush=True)

    S10 = TEST[:10]
    # ------------------------------------------------------------ E3 sensitivity
    if not os.path.exists(OUT + "/E3.json"):
        rows = []
        for a in [0.01, 0.02, 0.05, 0.1, 0.2]:
            for x in pool_map([("LATTICE", s, {"alpha": a}) for s in S10]):
                x["sweep"] = "alpha"; x["val"] = a; rows.append(x)
        for z in [0.0, 0.5, 1.0, 1.5, 2.0]:
            for x in pool_map([("LATTICE", s, {"z": z}) for s in S10]):
                x["sweep"] = "z"; x["val"] = z; rows.append(x)
        for npb in [0, 1, 2, 3]:
            c = {"n_probe": npb} if npb else {"n_probe": 0, "separate": False}
            for x in pool_map([("LATTICE", s, c) for s in S10]):
                x["sweep"] = "n_probe"; x["val"] = npb; rows.append(x)
        for f in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
            for m in ["LATTICE", "Tomo-LS", "BC-ML", "BRT", "WD-Beta", "QL-Route"]:
                for x in pool_map([(m, s, mcfg(m, {"mal_frac": f})) for s in S10]):
                    x["sweep"] = "mal_frac"; x["val"] = f; rows.append(x)
        save("E3", rows)
    print("E3", time.time() - t0, flush=True)

    # ------------------------------------------------------------ E4 robustness by attack
    if not os.path.exists(OUT + "/E4.json"):
        rows = []
        for sc in ["grayhole", "blackhole", "lowrate", "onoff", "slander", "scapegoat"]:
            for x in pool_map([(m, s, mcfg(m, {"scenario": sc})) for m in methods for s in S10]):
                x["scenario"] = sc; rows.append(x)
        save("E4", rows)
    print("E4", time.time() - t0, flush=True)

    # ------------------------------------------------------------ E5 generalisation
    if not os.path.exists(OUT + "/E5.json"):
        rows = []
        for topo, sink in [("uniform", "corner"), ("clustered", "center"), ("corridor", "corner")]:
            for x in pool_map([(m, s, mcfg(m, {"topo": topo, "sink": sink})) for m in methods for s in S10]):
                x["topo"] = f"{topo}/{sink}"; rows.append(x)
        for N in [50, 150, 200]:
            for m in ["LATTICE", "Tomo-LS", "BC-ML", "BRT"]:
                area = 250.0 * np.sqrt(N / 100)
                for x in pool_map([(m, s, mcfg(m, {"N": N, "area": float(area)})) for s in S10]):
                    x["N"] = N; rows.append(x)
        save("E5", rows)
    print("E5", time.time() - t0, flush=True)

    # ------------------------------------------------------------ E9 drop-rate sweep
    if not os.path.exists(OUT + "/E9.json"):
        rows = []
        for d in [0.08, 0.12, 0.16, 0.2, 0.3, 0.45, 0.6, 0.8]:
            for m in ["LATTICE", "Tomo-LS", "BC-ML"]:
                c = mcfg(m, {"scenario": "grayhole", "fixed_drop": d})
                for x in pool_map([(m, s, c) for s in S10]):
                    x["drop"] = d; rows.append(x)
        save("E9", rows)
    print("E9", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
