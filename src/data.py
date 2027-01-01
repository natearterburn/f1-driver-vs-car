"""Load F1DB and build teammate comparisons from qualifying.

Everything in this project rests on one idea: two drivers in the same car, in the
same qualifying session, differ because of the drivers and not because of the car.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FIRST_YEAR = 2006  # first season of Q1/Q2/Q3 knockout qualifying

# Renamed teams are the same team. Without this, a rebrand looks like a team switch.
LINEAGE = {
    "midland": "aston-martin", "spyker": "aston-martin", "force-india": "aston-martin",
    "racing-point": "aston-martin",
    "toro-rosso": "racing-bulls", "alphatauri": "racing-bulls", "rb": "racing-bulls",
    "bmw-sauber": "audi", "sauber": "audi", "alfa-romeo": "audi", "kick-sauber": "audi",
    "renault": "alpine", "lotus-f1": "alpine",
    "honda": "mercedes", "brawn": "mercedes",
    "lotus-racing": "caterham",
    "virgin": "manor", "marussia": "manor",
    # before 2006
    "toleman": "alpine", "benetton": "alpine", "tyrrell": "mercedes", "bar": "mercedes",
    "jordan": "aston-martin", "minardi": "racing-bulls", "stewart": "red-bull",
    "jaguar": "red-bull", "footwork": "arrows", "ligier": "prost",
}


def load_qualifying(raw=RAW, first_year=FIRST_YEAR):
    cols = ["raceId", "year", "round", "driverId", "constructorId",
            "timeMillis", "q1Millis", "q2Millis", "q3Millis"]
    q = pd.read_csv(raw / "f1db-races-qualifying-results.csv", usecols=cols, low_memory=False)
    q = q[q["year"] >= first_year].copy()
    # before 2006 there was one qualifying time per driver; treat it as a single session
    q["q1Millis"] = q["q1Millis"].where(q["year"] >= 2006, q["timeMillis"])
    q["team"] = q["constructorId"].replace(LINEAGE)
    return q


def load_entries(raw=RAW):
    """One row per driver per race they started, used for experience and tenure."""
    r = pd.read_csv(raw / "f1db-races-race-results.csv", low_memory=False,
                    usecols=["raceId", "year", "round", "driverId", "constructorId", "points"])
    r["team"] = r["constructorId"].replace(LINEAGE)
    return r


def driver_status(entries):
    """Label each driver-team-season as rookie, new to the team, or settled.

    rookie   : first season in which the driver started a race
    new      : has raced before, but not for this team in the previous season
    settled  : raced for this team in the previous season
    """
    ds = entries[["driverId", "team", "year"]].drop_duplicates()
    debut = entries.groupby("driverId")["year"].min()
    prev = set(zip(ds["driverId"], ds["team"], ds["year"] + 1))
    ds["rookie"] = ds["year"] == ds["driverId"].map(debut)
    ds["returning"] = [k in prev for k in zip(ds["driverId"], ds["team"], ds["year"])]
    ds["new"] = ~ds["rookie"] & ~ds["returning"]
    return ds.drop(columns="returning").reset_index(drop=True)


def race_gaps(q):
    """Teammate gap at each race, as % of lap time, in the last session both drivers ran.

    Comparing Q3 with Q1 would mix in a faster track, so sessions are always matched.
    gap_pct > 0 means driver a was slower than driver b.
    """
    rows = []
    for (race, year, rnd, team), g in q.groupby(["raceId", "year", "round", "team"]):
        for a, b in combinations(g.sort_values("driverId").to_dict("records"), 2):
            for s in ("q3Millis", "q2Millis", "q1Millis"):
                if a[s] > 0 and b[s] > 0:
                    rows.append((race, year, rnd, team, a["driverId"], b["driverId"], s[:2],
                                 100 * (a[s] - b[s]) / min(a[s], b[s])))
                    break
    return pd.DataFrame(rows, columns=["raceId", "year", "round", "team", "a", "b",
                                       "session", "gap_pct"])


def season_gaps(gaps, max_gap=2.0, min_races=5):
    """Average the race gaps to one row per teammate pair per season.

    Gaps over `max_gap` % (about 1.7 s on an 85 s lap) are crashes, rain or a lap that
    never got finished, not pace, so they are dropped.
    """
    g = gaps[gaps["gap_pct"].abs() <= max_gap]
    out = (g.groupby(["year", "team", "a", "b"])["gap_pct"]
           .agg(gap="mean", sd="std", n="size").reset_index())
    return out[out["n"] >= min_races].reset_index(drop=True)
