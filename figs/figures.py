# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib", "numpy", "pandas"]
# ///
"""The figures of the paper, from results/confirm/. From the repository root:

    uv run --no-project figs/figures.py
"""

import pandas as pd
from orx_figstyle import BASELINE, PALETTE, figure_grid, panel_labels, save, use_style

WIDTH = 6.5  # \textwidth with one-inch margins
MODELS = {"first": ("100B, first", PALETTE["blue"], "o"), "second": ("100B, second", PALETTE["cyan"], "s"),
          "third": ("500B", PALETTE["red"], "D")}
SETTINGS = {"rtn4": "4-bit rounding", "mag30": "30% pruning"}
T = pd.concat([pd.read_csv(f"results/confirm/{f}.csv") for f in ("confirm", "after")]).set_index(
    ["bench", "who", "condition", "quantity"])[["value", "lo", "hi"]]


def dot(ax, x, y, row, model, **more):
    _, color, marker = MODELS[model]
    v, lo, hi = row
    ax.plot([lo, hi], [y, y], color=color, lw=1, solid_capstyle="round", zorder=2)
    ax.plot([v], [y], marker, color=color, zorder=3, **more)


def legend(fig, extra=()):
    handles = [fig.axes[0].plot([], [], m, color=c, label=n, ls="-", lw=1)[0] for n, c, m in MODELS.values()]
    fig.legend(handles=[*handles, *extra], loc="outside lower center", ncol=len(handles) + len(extra))


def strength():
    """Share kept of each part of the answers."""
    rows = {"memory kept": "Memorized answers", "own kept": "Own preferences", "unseen kept": "Never-inserted\nquestions",
            "shared kept": "Shared preferences"}
    fig, axes = figure_grid(1, 2, width=WIDTH, ratio=.36, sharey=True, sharex=True)
    for ax, (setting, name) in zip(axes, SETTINGS.items()):
        ax.axvline(1, color=BASELINE, lw=.8, zorder=1)
        for i, q in enumerate(rows):
            for j, m in enumerate(MODELS):
                dot(ax, None, -i - (j - 1) * .24, T.loc[("pooled", m, setting, q)], m)
        ax.set_yticks([-i for i in range(len(rows))], rows.values())
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x"), ax.grid(axis="y", visible=False)
        ax.set_xlim(.4, 1.05)
        ax.set_xlabel(f"Share kept under {name}")
    panel_labels(axes)
    legend(fig)
    save(fig, "figs/strength")


def score():
    """Strength kept against accuracy kept, and why they differ."""
    fig, axes = figure_grid(1, 3, width=WIDTH, ratio=.4, width_ratios=(1.25, 1, 1))
    ax, labels, y = axes[0], [], 0
    ax.axvline(1, color=BASELINE, lw=.8, zorder=1)
    for setting, name in SETTINGS.items():
        for q, what in (("memory kept", "strength"), ("share kept of the accuracy added", "accuracy")):
            for j, m in enumerate(MODELS):
                dot(ax, None, y - (j - 1) * .24, T.loc[("pooled", m, setting, q)], m)
            labels.append((y, f"{name.replace(' rounding', '')},\n{what}"))
            y -= 1
        y -= .4
    ax.set_yticks(*zip(*labels))
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share kept of what\nthe copies added")
    copies = (0, 16, 64, 256)
    for ax, q, scale, label in ((axes[1], "distance lost", 1, "Distance lost at 4 bits (logits)"),
                                (axes[2], "turned wrong", 100, "Right answers turned wrong (%)")):
        for j, (m, (_, color, marker)) in enumerate(MODELS.items()):
            r = scale * T.loc[[("pooled", m, "rtn4", f"{q}, {d} copies") for d in copies]].to_numpy()
            x = [i + (j - 1) * .12 for i in range(len(copies))]
            ax.vlines(x, r[:, 1], r[:, 2], color=color, lw=1)
            ax.plot(x, r[:, 0], marker + "-", color=color, lw=.8)
        ax.set_xticks(range(len(copies)), copies)
        ax.set_xlabel("Copies in training")
        ax.set_ylabel(label)
        ax.set_ylim(0)
    panel_labels(axes)
    legend(fig)
    save(fig, "figs/score")


use_style()
strength()
score()
