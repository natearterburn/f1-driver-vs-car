"""Score the 2027 teammate forecasts against qualifying so far. Run: python src/score_2027.py"""
import io
import sys
import urllib.request
import zipfile

import pandas as pd

YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2027
URL = "https://github.com/f1db/f1db/releases/latest/download/f1db-csv.zip"
# faster driver, slower driver, forecast advantage (% of lap time), forecast sd. Do not edit.
FORECASTS = [
    ("fernando-alonso", "lance-stroll", .4442, .2158),
    ("max-verstappen", "isack-hadjar", .2442, .2434),
    ("pierre-gasly", "franco-colapinto", .2338, .2325),
    ("carlos-sainz-jr", "alexander-albon", .1961, .2226),
    ("lando-norris", "oscar-piastri", .1862, .2231),
    ("george-russell", "kimi-antonelli", .1643, .2362),
    ("valtteri-bottas", "sergio-perez", .1006, .2207),
    ("arvid-lindblad", "liam-lawson", .0795, .2592),
    ("nico-hulkenberg", "gabriel-bortoleto", .0758, .2360),
    ("charles-leclerc", "lewis-hamilton", .0342, .2199),
]

with urllib.request.urlopen(URL) as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
    q = pd.read_csv(z.open("f1db-races-qualifying-results.csv"), low_memory=False)
q = q[q["year"] == YEAR]
if q.empty:
    sys.exit(f"No {YEAR} qualifying data in the latest F1DB release yet.")

rows = []
for fast, slow, edge, sd in FORECASTS:
    m = q[q["driverId"] == fast].merge(q[q["driverId"] == slow], on=["round", "constructorId"])
    gaps = {}
    for r in m.to_dict("records"):
        for s in ("q3Millis", "q2Millis", "q1Millis"):  # last session both drivers ran
            x, y = r[s + "_x"], r[s + "_y"]
            if x > 0 and y > 0:
                gaps[r["round"]] = 100 * (y - x) / min(x, y)
                break
    g = pd.Series(gaps, dtype=float)
    g = g[g.abs() <= 2]  # same rule as the model: bigger gaps are crashes, rain, lost laps
    if g.empty:
        continue
    rows.append({"forecast_faster": fast, "forecast_slower": slow, "forecast_edge": edge,
                 "actual_edge": round(g.mean(), 3), "races": len(g),
                 "latest_round_edge": round(g.get(q["round"].max(), float("nan")), 3),
                 "ahead_so_far": g.mean() > 0,
                 "inside_80pct": abs(g.mean() - edge) < 1.2816 * sd})

out = pd.DataFrame(rows)
out.to_csv(f"results_{YEAR}.csv", index=False)
print(f"{YEAR} through round {q['round'].max()}")
print(out.to_string(index=False))
print(f"Forecast favorite ahead: {out['ahead_so_far'].sum()} of {len(out)}")
print(f"Inside 80% interval: {out['inside_80pct'].sum()} of {len(out)}")
print(f"Mean error, model: {(out['actual_edge'] - out['forecast_edge']).abs().mean():.3f}%"
      f" | assume equal: {out['actual_edge'].abs().mean():.3f}%")
