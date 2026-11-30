"""Schematic figures (grayscale), drawn in inch coordinates so text fits its boxes.
Fig. 1: system architecture.  Fig. 2: separating probe and per-epoch evidence flow."""
import os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

plt.rcParams.update({"font.family": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix"})
OUT = "figs"; os.makedirs(OUT, exist_ok=True)
LS = 0.128          # line spacing (in)
DASH = (0, (3.2, 2.0))


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, lines=(), fc="white", ls="-", tsize=7.4, lsize=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=fc, ec="black", lw=0.8, ls=ls))
    n = len(lines)
    block = 0.15 + n * LS
    top = y + h / 2 + block / 2
    ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=tsize, fontweight="bold")
    for i, t in enumerate(lines):
        ax.text(x + w / 2, top - 0.16 - i * LS, t, ha="center", va="top", fontsize=lsize)
    return dict(l=x, r=x + w, b=y, t=y + h, cx=x + w / 2, cy=y + h / 2)


def arrow(ax, p, q, ls="-", lw=0.85):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=lw, ls=ls,
                                 color="black", shrinkA=0, shrinkB=0))


def path_arrow(ax, pts, ls="-", lw=0.85):
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color="black", lw=lw, ls=ls, solid_capstyle="butt", dash_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], ls=ls, lw=lw)


def label(ax, x, y, s, ha="center", va="center", size=6.4, rot=0):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, style="italic", rotation=rot)


# ----------------------------------------------------------------------------- Fig. 1
def fig_architecture():
    W, H = 7.2, 3.75
    fig, ax = canvas(W, H)
    S = box(ax, 0.05, 1.20, 1.38, 2.30, "Sensor field", [
        "sources and relays", "(insiders unknown)", "", "per epoch $t$, source $s$:",
        "data on $p_s^{\\star}$", "one probe on $p_s^{\\pi}$", "manifest $(s,p,n)$", "beacon counts"],
        fc="#efefef")
    G = box(ax, 1.98, 1.95, 1.27, 1.12, "Sink and gateways", [
        "signed receipts $(p,k)$", "link estimates $\\hat{h}_{ij}$", "records $r_{p,t}$"])
    Lg = box(ax, 3.80, 1.95, 1.30, 1.12, "Permissioned ledger", [
        "$m$ gateway validators", "chained BFT with QC", "Merkle root of $\\{r_{p,t}\\}$",
        "hash link to block $t-1$"], fc="#efefef")
    # contract frame
    ax.add_patch(FancyBboxPatch((5.52, 0.62), 1.63, 3.08, boxstyle="round,pad=0,rounding_size=0.04",
                                fc="white", ec="black", lw=0.8, ls=DASH))
    ax.text(6.335, 3.63, "Evidence contract", ha="center", va="top", fontsize=7.4, fontweight="bold")
    ax.text(6.335, 3.49, "(deterministic replay)", ha="center", va="top", fontsize=6.4)
    A = box(ax, 5.62, 2.68, 1.43, 0.62, "(A) Path tomography",
            ["link-compensated fit", "$\\rightarrow\\hat{\\theta},\\ \\sigma$"], tsize=7.0)
    B = box(ax, 5.62, 1.78, 1.43, 0.62, "(B) e-process",
            ["$E_{v,t}=E_{v,t-1}\\times$ mixture LR"], tsize=7.0, lsize=6.2)
    C = box(ax, 5.62, 0.82, 1.43, 0.62, "(C) e-BH quarantine",
            ["reject if $E_{v,t}\\geq m_t/(\\alpha k)$"], tsize=7.0, lsize=6.2)
    R = box(ax, 1.98, 0.10, 3.12, 0.66, "Routing controller", [
        "data plane: $p_s^{\\star}$ maximises estimated delivery",
        "probe plane: $p_s^{\\pi}$ maximises separation $S(p)$"], fc="#efefef")
    yf = 2.51
    arrow(ax, (S["r"], yf), (G["l"], yf)); label(ax, 1.705, yf + 0.10, "packets")
    arrow(ax, (G["r"], yf), (Lg["l"], yf)); label(ax, 3.525, yf + 0.10, "records")
    path_arrow(ax, [(Lg["r"], yf), (5.33, yf), (5.33, 2.99), (A["l"], 2.99)])
    label(ax, 5.30, 2.24, "block $t$", ha="center")
    arrow(ax, (5.98, A["b"]), (5.98, B["t"]))
    arrow(ax, (B["cx"], B["b"]), (B["cx"], C["t"]))
    # dashed reverse arrow: bounds from the refit at t are used by the e-process at t+1
    arrow(ax, (6.70, A["b"]), (6.70, B["t"]), ls=DASH)
    label(ax, 6.40, 2.54, "$\\overline{\\theta}$, $t+1$", ha="center", size=6.0)
    # quarantine set to routing controller
    path_arrow(ax, [(C["l"], 1.13), (5.33, 1.13), (5.33, 0.43), (R["r"], 0.43)])
    label(ax, 5.25, 0.80, "$\\mathcal{Q}_t$", ha="right", size=7.0)
    # dashed reverse arrow: updated routes and quarantine pushed back to the field
    path_arrow(ax, [(R["l"], 0.43), (0.74, 0.43), (0.74, S["b"])], ls=DASH)
    label(ax, 1.36, 0.31, "updates for $t+1$", ha="center")
    fig.savefig(f"{OUT}/fig1_architecture.png", dpi=400)
    plt.close(fig)


# ----------------------------------------------------------------------------- Fig. 2
def fig_mechanism():
    W, H = 7.2, 2.55
    fig, ax = canvas(W, H)
    # ---------------- (a)
    P = {"s": (0.30, 1.30), "u": (1.10, 1.92), "w": (1.10, 0.68), "v": (1.95, 1.30), "k": (2.80, 1.30)}
    r = 0.165

    def edge(a, b, ls="-", off=0.0):
        (x1, y1), (x2, y2) = P[a], P[b]
        d = math.hypot(x2 - x1, y2 - y1); ux, uy = (x2 - x1) / d, (y2 - y1) / d
        p = (x1 + ux * (r + 0.02) - uy * off, y1 + uy * (r + 0.02) + ux * off)
        q = (x2 - ux * (r + 0.02) - uy * off, y2 - uy * (r + 0.02) + ux * off)
        arrow(ax, p, q, ls=ls)
    edge("s", "u"); edge("u", "v"); edge("v", "k", off=0.045)
    edge("s", "w", ls=DASH); edge("w", "v", ls=DASH); edge("v", "k", ls=DASH, off=-0.045)
    for k_, (x, y) in P.items():
        fc = {"u": "black", "v": "#b5b5b5"}.get(k_, "white")
        ax.add_patch(Circle((x, y), r, fc=fc, ec="black", lw=0.8))
        ax.text(x, y, {"s": "$s$", "u": "$u$", "w": "$w$", "v": "$v$", "k": "sink"}[k_],
                ha="center", va="center", fontsize=6.4 if k_ == "k" else 8.5,
                color="white" if k_ == "u" else "black")
    ax.text(1.10, 2.13, "insider", ha="center", va="bottom", fontsize=6.6)
    ax.text(1.10, 0.47, "cleared relay", ha="center", va="top", fontsize=6.6)
    ax.text(1.95, 1.52, "honest", ha="center", va="bottom", fontsize=6.6)
    ax.plot([0.10, 0.42], [0.10, 0.10], color="black", lw=0.85)
    ax.text(0.48, 0.10, "data path", va="center", fontsize=6.4)
    ax.plot([1.40, 1.72], [0.10, 0.10], color="black", lw=0.85, ls=DASH)
    ax.text(1.78, 0.10, "separating probe", va="center", fontsize=6.4)
    ax.text(1.55, 2.47, "(a) Separating probe isolates $v$ from $u$", ha="center", va="top", fontsize=7.4)
    # ---------------- (b)
    bw, bh = 1.12, 0.62
    b1 = box(ax, 3.45, 1.40, bw, bh, "Ledger block $t$", ["records $(p,n,k)$"], tsize=7.0, lsize=6.3)
    b2 = box(ax, 4.75, 1.40, bw, bh, "Path LR", ["$\\Lambda_{p,t}(\\delta_g)$, bounds", "from epoch $t-1$"], tsize=7.0, lsize=6.3)
    b3 = box(ax, 6.05, 1.40, bw, bh, "e-process", ["$E_{v,t}$, mixture", "over grid $\\mathcal{G}$"], tsize=7.0, lsize=6.3)
    b4 = box(ax, 6.05, 0.22, bw, bh, "e-BH, level $\\alpha$", ["quarantine $\\mathcal{Q}_t$"], tsize=7.0, lsize=6.3)
    b5 = box(ax, 4.75, 0.22, bw, bh, "Tomography refit", ["$\\hat{\\theta}_t,\\ \\sigma_t$"], tsize=7.0, lsize=6.3)
    arrow(ax, (b1["r"], 1.71), (b2["l"], 1.71))
    arrow(ax, (b2["r"], 1.71), (b3["l"], 1.71))
    arrow(ax, (b3["cx"], b3["b"]), (b4["cx"], b4["t"]))
    path_arrow(ax, [(b1["cx"], b1["b"]), (b1["cx"], 0.53), (b5["l"], 0.53)])
    arrow(ax, (b5["cx"], b5["t"]), (b2["cx"], b2["b"]), ls=DASH)
    ax.text(5.36, 1.12, "$\\overline{\\theta}=\\hat{\\theta}+z\\sigma$", fontsize=6.3, ha="left", va="center")
    ax.text(5.36, 0.98, "used at $t+1$", fontsize=6.3, ha="left", va="center", style="italic")
    ax.text(5.31, 2.47, "(b) Evidence flow inside one epoch", ha="center", va="top", fontsize=7.4)
    fig.savefig(f"{OUT}/fig2_mechanism.png", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    fig_architecture(); fig_mechanism()
