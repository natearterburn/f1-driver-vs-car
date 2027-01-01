# Driver or car? Predicting what happens when F1 drivers switch teams

Wins and points mostly measure the car. This project takes the car out by comparing **teammates in the same qualifying session**, then uses drivers' moves between teams to compare the whole grid. It covers 4,344 teammate comparisons from 422 race weekends, 2006 to 2026.

![Qualifying pace with the car removed](figures/skills.png)

## What I found

- **The car is about 85% of qualifying pace.** The driver's own share is about 4%, and the rest comes from good drivers ending up in good cars.
- **Past teammate gaps help predict new pairings.** I predicted 49 first-time pairings (2012 to 2026) using only earlier seasons. The model's error was 22% lower than comparing each driver's last teammate gap. It was 12% lower than assuming teammates are equal, but that improvement isn't statistically clear (95% interval includes zero).
- **Settling in isn't a clear pattern.** Across 37 switches, drivers were no closer to the same teammate in year two than in year one (-0.01% of lap time, 95% interval -0.07 to +0.05).
- **Switching doesn't make drivers win more.** It looks that way if you only study the biggest winners. Across the other 385 switches since 1950, the average change was about zero.
- **Hamilton at Ferrari:** using data through 2024, the model expected him to be about even with Leclerc. He was 0.22% slower in 2025, which was inside the 80% range, and 0.03% slower in 2026.

![Predicted vs actual gaps](figures/backtest.png)

## How it works

1. For each race, take the last session (Q3, Q2 or Q1) that both teammates ran, and compute the gap as a percentage of lap time.
2. Average to one gap per pair per season. Renamed teams (such as Force India to Aston Martin) count as the same team.
3. Fit a mixed-effects model: gap = difference in driver skill + difference in season form + new-team and rookie effects + noise. It's written from scratch in NumPy and SciPy, and fit by restricted maximum likelihood.
4. Test it by always fitting on past seasons and predicting the next one.

Tests check that the model recovers known values from simulated data and that the backtest never sees future seasons.

## 2027 forecasts

Made before the season. Full table in [forecasts_2027.csv](forecasts_2027.csv).

![2027 forecasts](figures/forecast_2027.png)

## Run it

```bash
pip install -r requirements.txt
python src/download_data.py
python -m pytest
```

Then open `notebooks/driver_vs_car.ipynb`.

```
notebooks/driver_vs_car.ipynb   the full analysis
src/data.py                     loading, team renames, teammate gaps
src/model.py                    the mixed-effects model
src/analysis.py                 backtest, switch tests, car vs driver split
src/plots.py                    charts
tests/                          simulation and leakage tests
```

## Limits

- Qualifying only. Race pace, tires and strategy aren't measured.
- It assumes teammates have equal cars, which isn't always true.
- Results move with cleaning choices. The model had the lowest error in all eight versions I tried, but its margin over "assume equal" ranged from 2% to 12%.
- Adding 1994 to 2005 data gives a larger new-team penalty (0.09% of lap time, against 0.05% in the main data), so a small cost to switching is possible.

## Background

This is a solo rebuild of a 2024 group project from CSDS 133 at Case Western Reserve University, by Kiefer Lin, Owen Schessler, Oliver Gettinger and me. The question comes from that project. The data, method and code here are new.

Data: [F1DB](https://github.com/f1db/f1db) v2026.23.0 (CC BY 4.0). Related work: [van Kesteren and Bergkamp (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10660124/), who found the car explains about 88% of race results from 2014 to 2021.
