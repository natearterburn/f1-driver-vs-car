import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis import backtest  # noqa: E402
from data import driver_status, race_gaps  # noqa: E402
from model import TeammateModel  # noqa: E402


def simulate(seed=0, tau=.25, phi=.1, sigma=.5, new=.15, n_drivers=60, years=40, teams=12):
    rng = np.random.default_rng(seed)
    skill, rows = rng.normal(0, tau, n_drivers), []
    for y in range(years):
        d, form = rng.permutation(n_drivers), rng.normal(0, phi, n_drivers)
        for k in range(teams):
            a, b = sorted(d[2 * k:2 * k + 2])
            na, nb = rng.random(2) < .4
            races = (skill[a] + form[a] - skill[b] - form[b] + new * (int(na) - int(nb))
                     + rng.normal(0, sigma, 20))
            rows.append((y, a, b, races.mean(), races.std(ddof=1), 20, na, nb, *(rng.random(2) < .15)))
    cols = ["year", "a", "b", "gap", "sd", "n", "new_a", "new_b", "rookie_a", "rookie_b"]
    return pd.DataFrame(rows, columns=cols), skill


def test_recovers_known_parameters():
    df, skill = simulate()
    m = TeammateModel(fixed=("new",)).fit(df)
    assert abs(m.tau - .25) < .07 and abs(m.phi - .1) < .04 and abs(m.sigma - .5) < .03
    assert abs(m.beta[0] - .15) < 3 * m.beta_cov[0, 0] ** .5
    est = m.skills().set_index("driverId")["skill"]
    assert np.corrcoef(est, skill[est.index])[0, 1] > .9


def test_prediction_flips_with_driver_order():
    df, _ = simulate(1)
    m = TeammateModel(fixed=("new",)).fit(df)
    flip = df.rename(columns={"a": "b", "b": "a", "new_a": "new_b", "new_b": "new_a"})
    assert np.allclose(m.predict(df)[0], -m.predict(flip)[0])


def test_backtest_ignores_the_future():
    df, _ = simulate(2, years=12)
    later = df.copy()
    later.loc[later["year"] > 9, "gap"] += 5
    a, b = backtest(df, first=9), backtest(later, first=9)
    assert np.allclose(a.loc[a["year"] == 9, "pred"], b.loc[b["year"] == 9, "pred"])


def test_gap_uses_last_shared_session():
    q = pd.DataFrame({"raceId": 1, "year": 2020, "round": 1, "team": "t", "driverId": ["a", "b"],
                      "q1Millis": [100.0, 100.0], "q2Millis": [101.0, 100.0], "q3Millis": [90.0, np.nan]})
    g = race_gaps(q).iloc[0]
    assert g["session"] == "q2" and np.isclose(g["gap_pct"], 1.0)


def test_rebrand_is_not_a_switch():
    e = pd.DataFrame({"driverId": "x", "year": [2017, 2018, 2019, 2020], "team": ["a", "a", "b", "b"]})
    s = driver_status(e).set_index("year")
    assert s["rookie"].tolist() == [True, False, False, False]
    assert s["new"].tolist() == [False, False, True, False]
