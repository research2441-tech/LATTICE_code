"""Result figures (grayscale) and table summaries."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 6.6})
R = "results"; OUT = "figs"; os.makedirs(OUT, exist_ok=True)
METH = ["ETX-SP", "WD-Beta", "BRT", "BC-ML", "QL-Route", "Tomo-LS", "LATTICE"]
STY = {"WD-Beta": dict(color="0.55", ls=(0, (1, 1)), marker="v"),
       "BRT": dict(color="0.55", ls=(0, (4, 1.5)), marker="s"),
       "BC-ML": dict(color="0.3", ls=(0, (3, 1, 1, 1)), marker="D"),
       "QL-Route": dict(color="0.45", ls=(0, (6, 2)), marker="^"),
       "Tomo-LS": dict(color="0.2", ls=(0, (2, 1.2)), marker="o"),
       "LATTICE": dict(color="0.0", ls="-", marker="*"),
       "ETX-SP": dict(color="0.7", ls="-", marker="x")}
load = lambda n: json.load(open(f"{R}/{n}.json"))


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# --------------------------------------------------------------- Fig. 3: detection over time
def fig_curves():
    c = load("curves")
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.15))
    t = np.arange(1, len(c["LATTICE"]["rec"]) + 1)
    for m in METH[1:]:
        st = STY[m]
        axs[0].plot(t, c[m]["rec"], color=st["color"], ls=st["ls"], lw=1.1 if m == "LATTICE" else 0.9,
                    marker=st["marker"], markevery=10, ms=3.6, mfc="white" if m != "LATTICE" else "black",
                    mew=0.6, label=m)
        axs[1].plot(t, 100 * np.array(c[m]["fq"]), color=st["color"], ls=st["ls"],
                    lw=1.1 if m == "LATTICE" else 0.9, marker=st["marker"], markevery=10, ms=3.6,
                    mfc="white" if m != "LATTICE" else "black", mew=0.6, label=m)
    lo = np.array(c["LATTICE"]["rec"]) - np.array(c["LATTICE"]["rec_sd"])
    hi = np.array(c["LATTICE"]["rec"]) + np.array(c["LATTICE"]["rec_sd"])
    axs[0].fill_between(t, np.clip(lo, 0, 1), np.clip(hi, 0, 1), color="0.85", lw=0, zorder=0)
    axs[0].set_xlabel("Epoch $t$"); axs[0].set_ylabel("Cumulative recall of insiders")
    axs[0].set_ylim(0, 1.0); axs[0].set_xlim(0, 81)
    axs[1].set_xlabel("Epoch $t$"); axs[1].set_ylabel("Honest nodes quarantined (%)")
    axs[1].set_xlim(0, 81); axs[1].set_ylim(0, None)
    axs[0].set_title("(a)", fontsize=7.5, loc="left"); axs[1].set_title("(b)", fontsize=7.5, loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.10), handlelength=2.6,
               columnspacing=1.4)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig3_curves")


# --------------------------------------------------------------- Fig. 4: main comparison dot plot
def fig_main():
    r = load("E1"); st = load("stats")
    ms = METH[1:]
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.0), sharey=True)
    for ax, k, lab in zip(axs, ["mcc", "fdr", "pdr"], ["MCC", "False discovery rate", "Packet delivery ratio"]):
        for i, m in enumerate(ms):
            v = np.array([x[k] for x in r if x["method"] == m])
            jit = (np.random.default_rng(i).random(len(v)) - 0.5) * 0.28
            ax.scatter(v, i + jit, s=4, color="0.65", lw=0, zorder=1)
            lo, hi = st["ci"][m][k]
            ax.plot([lo, hi], [i, i], color="black", lw=1.0, zorder=2)
            ax.scatter([v.mean()], [i], s=22 if m == "LATTICE" else 16,
                       marker="D", color="black" if m == "LATTICE" else "white", edgecolor="black",
                       lw=0.7, zorder=3)
        ax.set_xlabel(lab); ax.grid(axis="x", color="0.9", lw=0.5); ax.set_axisbelow(True)
        ax.set_ylim(-0.6, len(ms) - 0.4)
    axs[0].set_yticks(range(len(ms))); axs[0].set_yticklabels(ms)
    axs[1].axvline(0.05, color="black", lw=0.6, ls=(0, (2, 2)))
    axs[1].text(0.07, len(ms) - 0.55, "$\\alpha=0.05$", fontsize=6.4, va="top")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig4_main")


# --------------------------------------------------------------- Fig. 5: ablation
def fig_ablation():
    r = load("E2"); vs = list(dict.fromkeys(x["variant"] for x in r))
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.25), sharey=True)
    for ax, k, lab, hatch in zip(axs, ["mcc", "fdr"], ["MCC", "FDR"], ["", "////"]):
        m = [np.mean([x[k] for x in r if x["variant"] == v]) for v in vs]
        s = [np.std([x[k] for x in r if x["variant"] == v]) for v in vs]
        y = np.arange(len(vs))[::-1]
        ax.barh(y, m, xerr=s, height=0.62, color="white", edgecolor="black", lw=0.6, hatch=hatch,
                error_kw=dict(lw=0.6, capsize=1.5))
        ax.set_xlabel(lab); ax.set_xlim(0, 1.05 if k == "mcc" else 0.6)
        for yi, mi in zip(y, m):
            ax.text(mi + (0.03 if k == "mcc" else 0.02) + (s[list(y).index(yi)] if True else 0),
                    yi, f"{mi:.3f}", va="center", fontsize=5.8)
    axs[0].set_yticks(np.arange(len(vs))[::-1]); axs[0].set_yticklabels(vs, fontsize=6.4)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig5_ablation")


# --------------------------------------------------------------- Fig. 6: sensitivity
def fig_sensitivity():
    r = load("E3"); e9 = load("E9")
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.45))
    # (a) empirical FDR vs nominal alpha, plus recall
    a = sorted(set(x["val"] for x in r if x["sweep"] == "alpha"))
    f = [np.mean([x["fdr"] for x in r if x["sweep"] == "alpha" and x["val"] == v]) for v in a]
    rc = [np.mean([x["recall"] for x in r if x["sweep"] == "alpha" and x["val"] == v]) for v in a]
    ax = axs[0]
    ax.plot(a, a, color="0.6", lw=0.8, ls=(0, (2, 2)), label="nominal $\\alpha$")
    ax.plot(a, f, color="black", lw=1.0, marker="o", ms=3.5, mfc="black", label="empirical FDR")
    ax.plot(a, rc, color="black", lw=1.0, marker="s", ms=3.5, mfc="white", ls=(0, (4, 1.5)), label="recall")
    ax.set_xscale("log"); ax.set_xticks(a); ax.set_xticklabels([str(v) for v in a])
    ax.set_xlabel("Target level $\\alpha$"); ax.set_ylabel("Rate"); ax.set_ylim(0, 1.0)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.47), handlelength=2.2)
    ax.set_title("(a)", fontsize=7.5, loc="left")
    # (b) MCC vs insider fraction
    ax = axs[1]
    fr = sorted(set(x["val"] for x in r if x["sweep"] == "mal_frac"))
    for m in ["WD-Beta", "BRT", "BC-ML", "QL-Route", "Tomo-LS", "LATTICE"]:
        y = [np.mean([x["mcc"] for x in r if x["sweep"] == "mal_frac" and x["val"] == v and x["method"] == m]) for v in fr]
        st = STY[m]
        ax.plot(np.array(fr) * 100, y, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.4,
                mfc="white" if m != "LATTICE" else "black", mew=0.6, lw=1.1 if m == "LATTICE" else 0.9, label=m)
    ax.set_xlabel("Insider fraction (%)"); ax.set_ylabel("MCC"); ax.set_ylim(-0.25, 1.0)
    ax.set_title("(b)", fontsize=7.5, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3, fontsize=6.0,
              handlelength=2.4, columnspacing=1.0)
    # (c) recall vs fixed drop probability
    ax = axs[2]
    ds = sorted(set(x["drop"] for x in e9))
    for m in ["BC-ML", "Tomo-LS", "LATTICE"]:
        y = [np.mean([x["recall"] for x in e9 if x["drop"] == d and x["method"] == m]) for d in ds]
        st = STY[m]
        ax.plot(ds, y, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.4,
                mfc="white" if m != "LATTICE" else "black", mew=0.6, lw=1.1 if m == "LATTICE" else 0.9, label=m)
    ax.axvline(0.05, color="0.6", lw=0.7, ls=(0, (2, 2)))
    ax.text(0.065, 0.97, "$\\delta_0$", fontsize=6.6, va="top")
    ax.set_xlabel("Insider drop probability $\\delta$"); ax.set_ylabel("Recall"); ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 0.85)
    ax.legend(loc="lower right", handlelength=2.2)
    ax.set_title("(c)", fontsize=7.5, loc="left")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig6_sensitivity")


# --------------------------------------------------------------- Fig. 7: e-process trajectories
def fig_traj():
    tr = load("traj"); vl = load("ville")
    L = np.array(tr["logE"]); mal = np.array(tr["mal"]); q = np.array(tr["qhist"])
    T, N = L.shape
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.15), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axs[0]
    for v in range(1, N):
        if mal[v]:
            continue
        ax.plot(np.arange(1, T + 1), L[:, v], color="0.72", lw=0.45)
    for v in np.nonzero(mal)[0]:
        y = L[:, v].copy()
        if q[:, v].any():
            tq = int(np.argmax(q[:, v])); y[tq + 1:] = np.nan
        ax.plot(np.arange(1, T + 1), y, color="black", lw=0.9)
    m = N - 1
    ax.axhline(np.log10(m / 0.05), color="black", lw=0.7, ls=(0, (3, 2)))
    ax.text(79, np.log10(m / 0.05) - 0.3, "single-rejection threshold $m/\\alpha$", fontsize=6.3, ha="right", va="top")
    ax.plot([], [], color="0.72", lw=0.8, label="honest nodes")
    ax.plot([], [], color="black", lw=0.9, label="insiders (stopped at quarantine)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.02), fontsize=6.3)
    ax.set_ylim(-6, 9); ax.set_xlim(0, T + 1)
    ax.set_xlabel("Epoch $t$"); ax.set_ylabel("$\\log_{10} E_{v,t}$")
    ax.set_title("(a)", fontsize=7.5, loc="left")
    ax = axs[1]
    al = sorted(float(k) for k in vl)
    emp = [np.mean(vl[str(a)]) for a in al]
    x = np.arange(len(al))
    ax.bar(x - 0.18, al, width=0.34, color="white", edgecolor="black", lw=0.6, label="Ville bound $a$")
    ax.bar(x + 0.18, emp, width=0.34, color="0.35", edgecolor="black", lw=0.6, label="observed")
    ax.set_xticks(x); ax.set_xticklabels([f"{a:g}" for a in al])
    ax.set_xlabel("Level $a$"); ax.set_ylabel("P(sup$_t E_{v,t}\\geq 1/a$), honest")
    ax.legend(loc="upper left", fontsize=6.3); ax.set_ylim(0, 0.25)
    ax.set_title("(b)", fontsize=7.5, loc="left")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig7_eprocess")


# --------------------------------------------------------------- Fig. 8: robustness heatmap
def fig_heat():
    r = load("E4")
    sc = ["grayhole", "blackhole", "lowrate", "onoff", "slander", "scapegoat"]
    ms = METH[1:]
    M = np.array([[np.mean([x["mcc"] for x in r if x["scenario"] == s and x["method"] == m]) for s in sc] for m in ms])
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    im = ax.imshow(M, cmap="Greys", vmin=-0.2, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.2,
                    color="white" if M[i, j] > 0.55 else "black")
    ax.set_xticks(range(len(sc))); ax.set_xticklabels(["Grayhole", "Blackhole", "Low-rate", "On-off", "Slander", "Scapegoat"],
                                                      rotation=25, ha="right", fontsize=6.4)
    ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms, fontsize=6.6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.ax.tick_params(labelsize=6); cb.set_label("MCC", fontsize=6.6)
    cb.outline.set_linewidth(0.5)
    save(fig, "fig8_robustness")


# --------------------------------------------------------------- Fig. 9: critical difference
def fig_cd():
    st = load("stats")["friedman"]
    ranks = st["ranks"]; cd = st["cd"]
    items = sorted(ranks.items(), key=lambda kv: kv[1])
    k = len(items)
    fig, ax = plt.subplots(figsize=(3.45, 1.35))
    ax.set_xlim(0.6, k + 0.4); ax.set_ylim(0.22, 1.36); ax.axis("off")
    ax.plot([1, k], [1.0, 1.0], color="black", lw=0.7)
    for i in range(1, k + 1):
        ax.plot([i, i], [1.0, 1.05], color="black", lw=0.7)
        ax.text(i, 1.08, str(i), ha="center", fontsize=6.6)
    # CD bar
    ax.plot([1, 1 + cd], [1.25, 1.25], color="black", lw=1.0)
    ax.plot([1, 1], [1.22, 1.28], color="black", lw=1.0); ax.plot([1 + cd, 1 + cd], [1.22, 1.28], color="black", lw=1.0)
    ax.text(1 + cd / 2, 1.27, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=6.4)
    left = items[: (k + 1) // 2]; right = items[(k + 1) // 2:]
    for j, (m, rk) in enumerate(left):
        y = 0.82 - j * 0.17
        ax.plot([rk, rk, 0.95], [1.0, y, y], color="black", lw=0.6)
        ax.text(0.92, y, f"{m} ({rk:.2f})", ha="right", va="center", fontsize=6.3)
    for j, (m, rk) in enumerate(right[::-1]):
        y = 0.82 - j * 0.17
        ax.plot([rk, rk, k + 0.05], [1.0, y, y], color="black", lw=0.6)
        ax.text(k + 0.08, y, f"({rk:.2f}) {m}", ha="left", va="center", fontsize=6.3)
    # cliques: groups whose rank span < cd
    srt = [rk for _, rk in items]; cl = []
    for i in range(k):
        j = i
        while j + 1 < k and srt[j + 1] - srt[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cl):
            cl.append((i, j))
    for n_, (i, j) in enumerate(cl):
        y = 0.93 - n_ * 0.05
        ax.plot([srt[i] - 0.03, srt[j] + 0.03], [y, y], color="black", lw=1.6)
    fig.subplots_adjust(left=0.22, right=0.78)
    save(fig, "fig9_cd")


# --------------------------------------------------------------- Fig. 10: ledger and consensus cost
def fig_cost():
    c = load("consensus"); r = load("E1")
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.95), gridspec_kw=dict(width_ratios=[1.05, 1]))
    ax = axs[0]
    m = [x["m"] for x in c]
    ax.plot(m, [x["pbft_msgs"] for x in c], color="black", marker="s", ms=3.2, mfc="white", lw=0.9, ls=(0, (4, 1.5)), label="PBFT")
    ax.plot(m, [x["hs_msgs"] for x in c], color="black", marker="o", ms=3.2, mfc="black", lw=0.9, label="chained BFT")
    ax.set_yscale("log"); ax.set_xlabel("Validators $m$"); ax.set_ylabel("Messages per block")
    ax.legend(loc="upper left", fontsize=6.0); ax.set_title("(a)", fontsize=7.5, loc="left")
    ax = axs[1]
    ms = ["BRT", "BC-ML", "QL-Route", "Tomo-LS", "LATTICE"]
    v = [np.mean([x["ledger_B"] for x in r if x["method"] == k]) / 1024 for k in ms]
    ax.bar(range(len(ms)), v, color=["white"] * 4 + ["0.3"], edgecolor="black", lw=0.6, width=0.62)
    for i, vi in enumerate(v):
        ax.text(i, vi + 0.25, f"{vi:.1f}", ha="center", fontsize=5.8)
    ax.set_xticks(range(len(ms))); ax.set_xticklabels(ms, rotation=35, ha="right", fontsize=6.2)
    ax.set_ylabel("Ledger payload (KiB/epoch)"); ax.set_ylim(0, max(v) * 1.18)
    ax.set_title("(b)", fontsize=7.5, loc="left")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig10_cost")


def fig_est():
    r = load("estimates")
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.85), sharey=True)
    rng = np.random.default_rng(0)
    for ax, m, lab in zip(axs, ["Tomo-LS", "LATTICE"], ["(a) Tomo-LS", "(b) LATTICE"]):
        dt = np.concatenate([x["dtrue"] for x in r if x["method"] == m])
        dh = np.concatenate([x["dhat"] for x in r if x["method"] == m])
        mal = np.concatenate([x["mal"] for x in r if x["method"] == m]).astype(bool)
        jit = rng.normal(0, 0.006, len(dt))
        ax.scatter(dt[~mal] + jit[~mal], dh[~mal], s=3, color="0.6", lw=0, label="honest")
        ax.scatter(dt[mal], dh[mal], s=6, marker="^", facecolor="white", edgecolor="black", lw=0.5, label="insider")
        ax.plot([0, 1], [0, 1], color="black", lw=0.6, ls=(0, (2, 2)))
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("True drop probability"); ax.set_title(lab, fontsize=7.2, loc="left")
    axs[0].set_ylabel("Estimated drop probability")
    axs[1].legend(loc="upper left", fontsize=6.0, handletextpad=0.3, borderaxespad=0.2)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig11_estimates")


def fig_energy():
    r = load("energy")
    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    for m in ["ETX-SP", "BC-ML", "Tomo-LS", "LATTICE"]:
        e = np.sort(np.concatenate([x["nodeE"] for x in r if x["method"] == m]))
        y = 1 - np.arange(1, len(e) + 1) / len(e)
        st = STY[m]
        ax.plot(e, y, color=st["color"], ls=st["ls"], lw=1.1 if m == "LATTICE" else 0.9, label=m)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Energy per node and epoch (mJ)"); ax.set_ylabel("Fraction of nodes above")
    ax.set_ylim(5e-4, 1.2); ax.set_xlim(0.05, 60)
    ax.legend(loc="lower left", fontsize=6.2, handlelength=2.6)
    fig.tight_layout()
    save(fig, "fig12_energy")


def fig_map():
    import lattice as L
    tr = load("traj")
    mal = np.array(tr["mal"]); q = np.array(tr["qhist"])[-1].astype(bool)
    cfg = dict(L.DEF); rng = np.random.default_rng(1003)
    xy, d, prr = L.make_topology(cfg, rng)
    o = L.run("LATTICE", 1003, {}, timing=True); ev = o["_ev"]
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    N = len(xy)
    for i in range(N):
        for j in range(i + 1, N):
            if prr[i, j] > 0.5 and prr[j, i] > 0.5:
                ax.plot(xy[[i, j], 0], xy[[i, j], 1], color="0.88", lw=0.35, zorder=0)
    hon = ~mal; hon[0] = False
    ax.scatter(*xy[hon & ~q].T, s=9, color="0.55", lw=0, zorder=2, label="honest")
    if (hon & q).any():
        ax.scatter(*xy[hon & q].T, s=22, marker="x", color="black", lw=0.8, zorder=3, label="honest, quarantined")
    ax.scatter(*xy[mal & q].T, s=26, marker="^", color="black", zorder=3, label="insider, quarantined")
    ax.scatter(*xy[mal & ~q & ev].T, s=26, marker="^", facecolor="white", edgecolor="black", lw=0.8, zorder=3,
               label="insider, missed")
    ax.scatter(*xy[mal & ~ev].T, s=26, marker="v", facecolor="white", edgecolor="0.5", lw=0.8, zorder=3,
               label="insider, dormant")
    ax.scatter(*xy[0], s=48, marker="s", color="black", zorder=4, label="sink")
    ax.set_aspect("equal"); ax.set_xlim(-5, 255); ax.set_ylim(-5, 255)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.2, handletextpad=0.3,
              columnspacing=1.0)
    fig.tight_layout()
    save(fig, "fig13_map")


ALL = ["fig_curves", "fig_main", "fig_ablation", "fig_sensitivity", "fig_traj", "fig_heat",
       "fig_cd", "fig_cost", "fig_est", "fig_energy", "fig_map"]

if __name__ == "__main__":
    import sys
    for f in (sys.argv[1:] or ALL):
        globals()[f](); print(f)
