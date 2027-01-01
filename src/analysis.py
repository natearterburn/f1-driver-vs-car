"""The analyses behind the notebook: backtest, switch tests, and car vs driver split."""
import numpy as np
import pandas as pd
from scipy import stats

from data import driver_status, load_entries, load_qualifying, race_gaps, season_gaps
from model import TeammateModel


def add_status(pairs, status):
    for x in "ab":
        pairs = pairs.merge(status.rename(columns={"driverId": x, "new": f"new_{x}",
                                                   "rookie": f"rookie_{x}"}),
                            on=[x, "team", "year"], how="left", validate="many_to_one")
    return pairs


def build_pairs(first_year=2006):
    q, entries = load_qualifying(first_year=first_year), load_entries()
    status, gaps = driver_status(entries), race_gaps(q)
    return q, entries, status, gaps, add_status(season_gaps(gaps), status)


# --- does the model predict pairings it has never seen? --------------------------------
def backtest(pairs, first=2012):
    """Fit on seasons before t, predict season t, for every t. No future data is used."""
    out = []
    for t in range(first, pairs["year"].max() + 1):
        train, test = pairs[pairs["year"] < t], pairs[pairs["year"] == t]
        mean, sd = TeammateModel().fit(train).predict(test)
        seen = set(train["a"]) | set(train["b"])
        met = set(zip(train["a"], train["b"]))
        last = {}
        for r in train.sort_values("year").itertuples():
            last[r.a], last[r.b] = r.gap / 2, -r.gap / 2
        out.append(test.assign(
            pred=mean, pred_sd=sd,
            last_gap=test["a"].map(last) - test["b"].map(last),
            known=test["a"].isin(seen) & test["b"].isin(seen),
            first_meeting=[k not in met for k in zip(test["a"], test["b"])]))
    return pd.concat(out, ignore_index=True)


def score(bt, n_boot=10000, seed=0):
    preds = {"Teammate model": bt["pred"], "Assume equal": 0 * bt["pred"],
             "Last teammate gap": bt["last_gap"]}
    err = pd.DataFrame({k: (bt["gap"] - v).abs() for k, v in preds.items()})
    idx = np.random.default_rng(seed).integers(0, len(err), (n_boot, len(err)))
    rows = []
    for k in err:
        d = (err[k] - err["Teammate model"]).to_numpy()[idx].mean(1)
        rows.append({"method": k, "MAE": err[k].mean(),
                     "RMSE": np.sqrt(((bt["gap"] - preds[k])**2).mean()),
                     "extra error vs model": err[k].mean() - err["Teammate model"].mean(),
                     "95% low": np.quantile(d, .025), "95% high": np.quantile(d, .975)})
    return pd.DataFrame(rows).set_index("method")


# --- do drivers need a season to settle in? --------------------------------------------
def first_vs_second_year(pairs):
    """Same two drivers, same team, back-to-back seasons, exactly one of them new in year 1.

    Gaps are from the switcher's side: positive = slower than the incumbent teammate.
    """
    nxt = pairs[["year", "team", "a", "b", "gap"]].assign(year=lambda d: d["year"] - 1)
    m = pairs.merge(nxt, on=["year", "team", "a", "b"], suffixes=("", "_y2"))
    m = m[(m["new_a"] != m["new_b"]) & ~m["rookie_a"] & ~m["rookie_b"]]
    sign = np.where(m["new_a"], 1, -1)
    return pd.DataFrame({"year": m["year"], "team": m["team"],
                         "switcher": np.where(m["new_a"], m["a"], m["b"]),
                         "incumbent": np.where(m["new_a"], m["b"], m["a"]),
                         "year1": sign * m["gap"], "year2": sign * m["gap_y2"]}
                        ).reset_index(drop=True)


def mean_ci(x):
    x = np.asarray(x)
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


# --- the original project's question ---------------------------------------------------
def win_changes(entries, race_results, min_races=10):
    """Change in wins per race between a driver's consecutive teams, for every switch."""
    r = race_results.assign(win=race_results["positionNumber"] == 1).merge(
        entries[["raceId", "driverId", "team"]].drop_duplicates(["raceId", "driverId"]),
        on=["raceId", "driverId"]).drop_duplicates(["raceId", "driverId"]).sort_values(["driverId", "year", "round"])
    r["stint"] = (r["team"] != r.groupby("driverId")["team"].shift()).groupby(r["driverId"]).cumsum()
    st = r.groupby(["driverId", "stint"]).agg(team=("team", "first"), start=("year", "min"),
                                              races=("win", "size"), win_rate=("win", "mean"))
    st = st[st["races"] >= min_races].reset_index()
    st["from"] = st.groupby("driverId")["team"].shift()
    st["change"] = st.groupby("driverId")["win_rate"].diff()
    st["career_wins"] = st["driverId"].map(r.groupby("driverId")["win"].sum())
    return st.dropna(subset="change")


# --- car vs driver ---------------------------------------------------------------------
def split_pace(q, pairs, model):
    """Split each driver-season's gap to the front into a driver part and a car part."""
    long = q.melt(["raceId", "year", "driverId", "team"], ["q1Millis", "q2Millis", "q3Millis"],
                  "s", "ms").dropna()
    long["behind"] = 100 * (long["ms"] / long.groupby(["raceId", "s"])["ms"].transform("min") - 1)
    last = long.sort_values("s").groupby(["raceId", "driverId"]).tail(1)
    last = last[last["behind"] <= 7]
    ds = last.groupby(["year", "team", "driverId"])["behind"].agg(["mean", "size"]).reset_index()
    ds = ds[ds["size"] >= 5].rename(columns={"mean": "behind"})
    in_pairs = pd.concat([pairs[["year", "team", x]].set_axis(["year", "team", "driverId"], axis=1)
                          for x in "ab"]).drop_duplicates()
    ds = ds.merge(in_pairs)
    ds["driver"] = model.pace(ds)
    ds["car"] = (ds["behind"] - ds["driver"]).groupby([ds["year"], ds["team"]]).transform("mean")
    for c in ("behind", "driver", "car"):  # compare within a season, not across eras
        ds[c] -= ds.groupby("year")[c].transform("mean")
    return ds


# --- how much do the cleaning choices matter? ------------------------------------------
def sensitivity(gaps, status, cutoffs=(1.0, 1.5, 2.0, 3.0), min_races=(5, 10)):
    rows = []
    for c in cutoffs:
        for n in min_races:
            p = add_status(season_gaps(gaps, c, n), status)
            m = TeammateModel().fit(p)
            bt = backtest(p)
            bt = bt[bt["known"] & bt["first_meeting"]]
            s = score(bt, n_boot=200)["MAE"]
            f = first_vs_second_year(p)
            rows.append({"max gap %": c, "min races": n, "pairings": len(bt),
                         "MAE model": s["Teammate model"], "MAE equal": s["Assume equal"],
                         "MAE last gap": s["Last teammate gap"],
                         "new-team effect": m.beta[0], "se": m.beta_cov[0, 0]**.5,
                         "year 2 - year 1": (f["year2"] - f["year1"]).mean()})
    return pd.DataFrame(rows)
