"""Charts used in the notebook and README."""
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#b9b9b9", "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#d0d0d0", "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": INK, "ytick.left": False,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True,
})
SPECIAL = {"carlos-sainz-jr": "Carlos Sainz", "kimi-antonelli": "Kimi Antonelli"}


def name(d):
    return SPECIAL.get(d, d.replace("-", " ").title())


def surname(d):
    return name(d).split()[-1]


def skills(sk):
    sk = sk.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.hlines(sk.index, sk["skill"] - 1.645 * sk["sd"], sk["skill"] + 1.645 * sk["sd"],
              color=GRAY, lw=2)
    ax.plot(sk["skill"], sk.index, "o", color=BLUE, ms=8)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(sk.index, [name(d) for d in sk["driverId"]])
    ax.grid(axis="y", visible=False)
    ax.invert_xaxis()
    ax.set_xlabel("Pace vs average driver, % of lap time (right = faster; bars are 90% intervals)")
    ax.set_title("Qualifying pace with the car removed, 2026 grid")
    return fig


def first_second(f):
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    for r in f.itertuples():
        ham = r.switcher == "lewis-hamilton" and r.year == 2025
        ax.plot([0, 1], [r.year1, r.year2], "-o", ms=5 if not ham else 8, lw=1.2 if not ham else 2.5,
                color=ORANGE if ham else GRAY, zorder=4 if ham else 1)
        if ham:
            ax.annotate("Hamilton at Ferrari", (0, r.year1), (-8, 0), textcoords="offset points",
                        ha="right", va="center")
    mu = [f["year1"].mean(), f["year2"].mean()]
    ax.plot([0, 1], mu, "-o", color=BLUE, lw=3, ms=9, zorder=5)
    ax.annotate(f"Average of {len(f)}", (1, mu[1]), (9, 0), textcoords="offset points", va="center")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlim(-.55, 1.4)
    ax.set_xticks([0, 1], ["First season", "Second season"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Gap to incumbent teammate, %\n(above 0 = switcher slower)")
    ax.set_title("On average, switchers don't close the gap in year two")
    return fig


def backtest_scatter(k):
    fig, ax = plt.subplots(figsize=(6, 5.6))
    lim = .9
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1, ls="--")
    # orient each pair so the predicted-faster driver comes first
    s = np.where(k["pred"] > 0, -1, 1)
    x, y = s * k["pred"], s * k["gap"]
    ax.axhline(0, color=MUTED, lw=1)
    ham = k["a"].eq("charles-leclerc") & k["b"].eq("lewis-hamilton")
    ax.plot(x[~ham], y[~ham], "o", color=BLUE, ms=8, mec="white", mew=1.5)
    ax.plot(x[ham], y[ham], "o", color=ORANGE, ms=10, mec="white", mew=1.5)
    for r, xi, yi in zip(k.itertuples(), x, y):
        if ham[r.Index]:
            ax.annotate("Hamilton /\nLeclerc 2025", (xi, yi), (10, 0), va="center",
                        textcoords="offset points")
    ax.set_xlim(-.5, .13)
    ax.set_ylim(-.8, .8)
    ax.set_xlabel("Predicted gap, % (model's pick vs the other driver)")
    ax.set_ylabel("Actual gap, % (below 0 = model's pick was faster)")
    ax.set_title(f"{len(k)} first-time teammate pairings, predicted in advance")
    return fig


def forecast(fc):
    fc = fc.sort_values("edge").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.hlines(fc.index, fc["edge"] - 1.2816 * fc["sd"], fc["edge"] + 1.2816 * fc["sd"], color=GRAY, lw=2)
    ax.plot(fc["edge"], fc.index, "o", color=BLUE, ms=8)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(fc.index, [f"{surname(r.faster)} over {surname(r.slower)}" for r in fc.itertuples()])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Predicted qualifying advantage, % of lap time (bars are 80% intervals)")
    ax.set_title("2027 teammate forecasts, made before the season")
    return fig
