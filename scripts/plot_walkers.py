"""Plot the trained walkers' fixed-command benchmark (scripts/walker_bench.py) across reward versions.

    .venv/bin/python scripts/plot_walkers.py --bench docs/media/walker_bench.json --out docs/media/walkers.png
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # fixed categorical order (as plot_training.py)
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
STAGES = [("default", "default\nreward"), ("speed", "--reward\nspeed"), ("turn", "--reward\nturn"),
          ("turn_soft", "--reward\nturn_soft")]
ROBOTS = [("figure02_approx", "Figure 02 stand-in"), ("optimus_approx", "Optimus stand-in"), ("agibot_x1", "AgiBot X1")]
PANELS = [  # key, title, y-format, y-limits
    ("top_speed", "Top straight-line speed (m/s)", "{:.2f}", (0, 1.0)),
    ("turn_ratio", "Turn rate reached (share of command)", "{:.0%}", (0, 1.6)),
    ("falls_per_min", "Falls per robot-minute (fixed commands)", "{:.2f}", (0, 1.0)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="docs/media/walker_bench.json")
    ap.add_argument("--out", default="docs/media/walkers.png")
    a = ap.parse_args()
    data = json.load(open(a.bench))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150, facecolor=SURFACE)
    for ax, (key, title, fmt, lim) in zip(axes, PANELS):
        ax.set_facecolor(SURFACE)
        ax.set_title(title, loc="left", color=INK, fontsize=11, pad=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        if key == "turn_ratio":
            ax.axhline(1.0, color=INK2, lw=1, ls=(0, (4, 3)))
            ax.text(-0.1, 1.03, "commanded rate", color=INK2, fontsize=8.5, va="bottom")
        ends = []
        for c, (rid, name) in zip(SERIES, ROBOTS):
            pts = [(i, data[rid][s][key]) for i, (s, _) in enumerate(STAGES) if s in data.get(rid, {})]
            if not pts:
                continue
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):  # dashed where a robot skipped a stage
                ax.plot([x0, x1], [y0, y1], color=c, lw=2, ls="-" if x1 == x0 + 1 else (0, (3, 2)), zorder=3)
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=c, lw=0, marker="o", ms=7, mec=SURFACE, mew=2, zorder=4)
            ax.plot([], [], color=c, lw=2, marker="o", ms=7, mec=SURFACE, mew=2, label=name)
            ends.append([ys[-1], ys[-1], xs[-1]])
        # end labels, pushed apart vertically so they never overlap
        top = ax.get_ylim()[1] if lim[1] is None else lim[1]
        gap = 0.06 * top
        ends.sort()
        for k in range(1, len(ends)):
            ends[k][1] = max(ends[k][1], ends[k - 1][1] + gap)
        for y, ylab, x in ends:
            ax.annotate(fmt.format(y), (x, y), xytext=(x + 0.12, ylab), textcoords="data", va="center", color=INK,
                        fontsize=8.5)
        ax.set_xticks(range(len(STAGES)), [s for _, s in STAGES], fontsize=8.5)
        ax.set_xlim(-0.3, len(STAGES) - 0.4)
        ax.set_ylim(*lim)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _, f=fmt: f.format(v)))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0),
               labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(a.out, facecolor=SURFACE)
    print(f"[plot] -> {a.out}")


if __name__ == "__main__":
    main()
