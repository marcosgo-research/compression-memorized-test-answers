# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "matplotlib==3.11.2", "numpy==2.6.0", "pandas==3.1.2",
#     # what those three need, as uv 0.11.18 resolved them on 28 December 2026
#     "contourpy==1.4.0", "cycler==0.12.1", "fonttools==4.69.1", "kiwisolver==1.5.1", "packaging==26.4",
#     "pillow==13.0.0", "pyparsing==3.3.4", "python-dateutil==4.0.0", "tzdata==2026.6",
# ]
# ///
"""The figures of the paper, from results/confirm/ and results/written/. From the repository root:

    uv run --no-project --python 3.12 figs/figures.py

The block above pins every package to the version the figures were made with: matplotlib 3.11.2, numpy 2.6.0,
pandas 3.1.2 and what they need. The figures run in an environment of their own, not the project's (pyproject.toml).
"""

import pandas as pd
from orx_figstyle import BASELINE, PALETTE, figure_grid, panel_labels, save, use_style

WIDTH = 6.5  # \textwidth with one-inch margins
MODELS = {"first": ("100B, first", PALETTE["blue"], "o"), "second": ("100B, second", PALETTE["orange"], "s"),
          "third": ("500B", PALETTE["red"], "D")}
SETTINGS = {"rtn4": "4-bit rounding", "mag30": "30% pruning"}
T = pd.concat([pd.read_csv(f"results/confirm/{f}.csv") for f in ("confirm", "after", "checks")]).set_index(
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
    """Where the accuracy the copies add falls less than their strength, and why."""
    fig, axes = figure_grid(1, 3, width=WIDTH, ratio=.4)
    copies = (0, 16, 64, 256)
    panels = (("accuracy kept minus strength kept", 1, "Accuracy kept minus\nstrength kept, at 4 bits"),
              ("distance lost", 1, "Distance lost at 4 bits (logits)"),
              ("turned wrong", 100, "Right answers turned wrong (%)"))
    for k, (ax, (q, scale, label)) in enumerate(zip(axes, panels)):
        shown = copies if k else copies[1:]
        for j, (m, (_, color, marker)) in enumerate(MODELS.items()):
            # A share of nothing means nothing: no point where the copies added no measurable accuracy
            have = [d for d in shown if k or T.loc[("pooled", m, "fp", f"accuracy added clearly above zero, {d} copies"), "value"]]
            r = scale * T.loc[[("pooled", m, "rtn4", f"{q}, {d} copies") for d in have]].to_numpy()
            x = [shown.index(d) + (j - 1) * .12 for d in have]
            ax.vlines(x, r[:, 1], r[:, 2], color=color, lw=1)
            ax.plot(x, r[:, 0], marker + "-", color=color, lw=.8)
        ax.set_xticks(range(len(shown)), shown)
        ax.set_xlim(-.4, len(shown) - .6)
        ax.set_xlabel("Copies in training")
        ax.set_ylabel(label)
        if k:
            ax.set_ylim(0)
        else:
            ax.axhline(0, color=BASELINE, lw=.8, zorder=1)
    panel_labels(axes)
    legend(fig)
    save(fig, "figs/score")


def written():
    """Right answers in PopQA, picked among four or written out, before and after 4-bit rounding."""
    t = pd.read_csv("results/written/written.csv", dtype={"copies": str}).query("quantity == 'accuracy'").set_index(
        ["who", "reading", "condition", "copies"])[["value", "lo", "hi"]].sort_index()
    names = {"first": "1b-100b-perturbed", "second": "1b-100b-testset", "third": "1b-500b-perturbed"}
    ways = {"choice": ("Picked among four", PALETTE["green"], "o"), "starts": ("Written out", PALETTE["purple"], "s")}
    settings = {"fp": ("intact", "-"), "rtn4": ("4 bits", "--")}
    copies = ("0", "16", "64", "256")
    fig, axes = figure_grid(1, 3, width=WIDTH, ratio=.4, sharey=True)
    for k, (ax, (m, name)) in enumerate(zip(axes, names.items())):
        lines = []
        for i, (way, (label, color, marker)) in enumerate(ways.items()):
            for j, (c, (state, line)) in enumerate(settings.items()):
                r = 100 * t.loc[[(name, way, c, d) for d in copies]].to_numpy()
                x = [n + (2 * i + j - 1.5) * .08 for n in range(len(copies))]
                ax.vlines(x, r[:, 1], r[:, 2], color=color, lw=1)
                lines += ax.plot(x, r[:, 0], marker + line, color=color, lw=.8, label=f"{label}, {state}",
                                 markerfacecolor="white" if j else color)
        ax.set_xticks(range(len(copies)), copies)
        ax.set_xlim(-.4, len(copies) - .6)
        ax.set_ylim(0, 103)
        ax.set_xlabel(f"Copies in training\n{MODELS[m][0]}")
        if not k:
            ax.set_ylabel("Right answers in PopQA (%)")
    panel_labels(axes)
    fig.legend(handles=lines, loc="outside lower center", ncol=4)
    save(fig, "figs/written")


use_style()
strength()
score()
written()
