"""
pareto_by_n.py
Figure A1 (EER vs input-tensor size, Pareto frontier) regenerated for n = 1, 8, 16.

Data: the front-end sweep output (Cell 8a, second run, reloaded checkpoints) --
the same run that produced Table A1. No retraining, no re-evaluation: eer_n8 and
eer_n16 were computed in that same evaluation pass alongside eer_n1.
The ONLY thing that changes between the three figures is which EER column is plotted.
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
plt.rcParams["font.family"] = "DejaVu Sans"   # same font as the published Figure A1

# frames, n_mfcc, input_B, eer_n1, eer_n8, eer_n16  (verbatim from sweep_df)
ROWS = [
    (40, 13,  2080, 0.186689, 0.148052, 0.135185),
    (40, 20,  3200, 0.181324, 0.146747, 0.137038),
    (40, 40,  6400, 0.208174, 0.154825, 0.136900),
    (80, 13,  4160, 0.142696, 0.103444, 0.080525),
    (80, 20,  6400, 0.124645, 0.105407, 0.085735),
    (80, 40, 12800, 0.136404, 0.116029, 0.095430),
    (160, 13,  8320, 0.111932, 0.087998, 0.065337),
    (160, 20, 12800, 0.089671, 0.067759, 0.065411),
    (160, 40, 25600, 0.094883, 0.086115, 0.062260),
    (300, 13, 15600, 0.103913, 0.082599, 0.059194),
    (300, 20, 24000, 0.101484, 0.077522, 0.062709),
    (300, 40, 48000, 0.111813, 0.078821, 0.048154),
]
df = pd.DataFrame(ROWS, columns=["frames", "n_mfcc", "input_B",
                                 "eer_n1", "eer_n8", "eer_n16"])
df["input_KB"] = df.input_B / 1024


def pareto(d, ycol):
    """Same rule as the original figure: sort by cost, keep a point only if
    its EER is lower than every cheaper point."""
    front, best = [], 1e9
    for _, r in d.sort_values("input_KB").iterrows():
        if r[ycol] < best:
            front.append(r)
            best = r[ycol]
    return pd.DataFrame(front)


def plot(n):
    ycol = f"eer_n{n}"
    d = df.copy()
    d["y"] = d[ycol] * 100
    front = pareto(d, "y")

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for m, mk in zip([13, 20, 40], ["o", "s", "^"]):
        sub = d[d.n_mfcc == m]
        ax.scatter(sub.input_KB, sub.y, marker=mk, s=70,
                   label=f"{m} coefficients", zorder=3)
    ax.plot(front.input_KB, front.y, "--", color="gray", lw=1.2,
            zorder=2, label="Pareto frontier")
    # label offsets (points). Cosmetic only: keeps labels off the circle and
    # off each other where two points nearly coincide.
    nudge = {"80x13": (12, 6)}
    if n == 16:
        nudge.update({"300x20": (-8, 10), "160x40": (6, -11)})
    for _, r in d.iterrows():
        lab = f"{int(r.frames)}x{int(r.n_mfcc)}"
        ax.annotate(lab, (r.input_KB, r.y), fontsize=7.5,
                    xytext=nudge.get(lab, (4, 4)), textcoords="offset points")
    ref = d[(d.frames == 80) & (d.n_mfcc == 13)].iloc[0]
    ax.scatter([ref.input_KB], [ref.y], s=260, facecolors="none",
               edgecolors="blue", lw=2.2, zorder=4)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("input tensor (KB, float32)")
    ax.set_ylabel(f"EER (%) at n = {n}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.margins(x=0.08)
    fig.tight_layout()
    fig.savefig(f"pareto_n{n}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    on = "80x13" in [f"{int(r.frames)}x{int(r.n_mfcc)}" for _, r in front.iterrows()]
    print(f"n={n:>2}  frontier: " +
          " -> ".join(f"{int(r.frames)}x{int(r.n_mfcc)}({r.y:.2f}%)"
                      for _, r in front.iterrows()) +
          f"   | 80x13 on frontier: {on}")


for n in (1, 8, 16):
    plot(n)
