# berlin-bike-counter-anomalies

Finds unusual days in the hourly bicycle counts from Berlin's permanent counting stations.

Berlin has induction-loop counters on about 20 streets and bridges, most of them with one counter per direction. The Senate publishes every hourly value since 2012 as one Excel workbook. This project turns that workbook into a tidy table, fits a model of the traffic each station should see given the hour, weekday, holidays and weather, and flags the station-days where the observed total is far from the expected one.

It answers two questions about the data:

- On which days did cycling across the whole city differ from what the calendar and the weather would predict?
- Which single station-days look like sensor faults or local disruptions?

It is a Python package with a command line interface, a test suite, and a report step that writes PNG charts.

## How it works

```
gesamtdatei-stundenwerte.xlsx        Open-Meteo archive API
(Berlin Senate, one sheet per year)  (hourly temperature, rain, wind)
            |                                   |
         ingest.py                          download.py
   wide sheets -> long table           one CSV in UTC
   (station, timestamp, count)                  |
            |                                   |
            +------------- features.py ---------+
               hour, weekday, day of year, Berlin holiday,
               trend, weather shifted to local time
                              |
                          model.py
      one gradient-boosted model set per station, Poisson loss,
      predictions made out of fold (whole months held out)
                              |
                          detect.py
      daily observed vs expected -> log ratio -> robust z-score
      labels: normal / low / high / outage / incomplete
      -> anomalies.csv, citywide_days.csv
                              |
           +------------------+------------------+
      evaluate.py                           report.py
   holdout accuracy,                    PNG charts
   injection test
```

### Ingest

The workbook is wide (one column per station) and has quirks: station headers carry the commissioning date after the id, missing hours are a mix of empty cells and empty strings, sheets end in rows without a timestamp, and the "Jahresdatei 2012" sheet also contains all of 2013. `ingest.py` handles each of these and `tests/test_ingest.py` has a case for each.

### Expected traffic

`HistGradientBoostingRegressor` from scikit-learn with a Poisson loss, one model per station. Counts are non-negative and noisier when they are larger, which is what the Poisson loss assumes. Trees learn the hour and weekday interaction (commuter peaks exist on weekdays only) without hand-made cross features, and they accept the missing weather value in the hour that the spring clock change skips.

### Out-of-fold predictions

If a model is fitted on the day it later scores, it absorbs part of the anomaly. Every calendar month is assigned to one of five folds, and each month is predicted by a model trained on the other four folds. The model has then never seen the day or its neighbours, but it has seen other months of the same year, so it knows the traffic level of that year.

### Outages

The workbook's legend sheet has a category for periods with no (0) or implausible counts, so a zero can mean a dead sensor. A station-day whose reported hours are all zero is labelled `outage`, is never used for training, and does not get a z-score.

### Scoring

For each station-day: `log((observed + 20) / (expected + 20))`, then a robust z-score per station using the median and the MAD. Days with |z| > 3.5 are flagged `low` or `high`. The median and MAD are used because a mean and standard deviation would be inflated by the anomalies they are meant to find. The +20 keeps quiet stations from producing large ratios out of small absolute errors. Days with fewer than 20 reported hours are labelled `incomplete` and not scored.

### City-wide days

`citywide_days.csv` counts, per date, how many stations were flagged in each direction. One flagged station is often a local matter, such as roadworks or a sensor fault. Many stations flagged in the same direction on one day point to something that affected the whole city.

## How to run

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

bikecounts download    # 18 MB workbook + 4 MB weather CSV, under a minute
bikecounts ingest      # workbook -> data/processed/counts.parquet, 10 to 30 s
bikecounts detect      # fits 5 models per station, 2 to 8 minutes depending on cores and load
bikecounts evaluate    # holdout accuracy and injection test, about 1 minute
bikecounts report      # charts in reports/figures
```

To try it without the full download, run the detector on the sample in `data/sample` (a few seconds):

```bash
bikecounts detect \
  --counts data/sample/counts_sample.parquet \
  --weather data/sample/weather_sample.csv.gz \
  --out-dir /tmp/bike/processed --reports /tmp/bike/reports
bikecounts report --processed /tmp/bike/processed --reports /tmp/bike/reports
```

This writes four of the five charts. The holdout chart needs `metrics.json` from `bikecounts evaluate`, which is not part of the quick run.

`bikecounts report --station 12-PA-SCH --year 2021` picks the station and year for the two example charts. `bikecounts detect --no-weather` fits on calendar features only.

Outputs:

| File | Content |
|---|---|
| `reports/anomalies.csv` | every flagged station-day with observed, expected and z, most extreme first |
| `reports/citywide_days.csv` | per date: stations scored, flagged low, flagged high |
| `reports/metrics.json` | label counts, holdout accuracy, injection test |
| `reports/figures/*.png` | the charts shown below |

## Tests

```bash
pytest -q
```

43 tests, about 11 seconds. They cover the workbook quirks, the clock-change handling of the weather join, the baseline lookup, the z-score arithmetic, and two end-to-end runs: one on synthetic counts with a planted low day, high day and outage, and one on the real sample through the CLI and all five charts. The tests need no network. `.github/workflows/tests.yml` is set up to run them on Python 3.11 and 3.13; that workflow has not run yet because the repository has not been pushed.

## Results

Everything in this section comes from running the five commands above on 19 December 2026, on the full workbook as downloaded that day (2,518,199 hourly rows, 38 station ids, 1 March 2012 to 31 December 2025). The numbers are in `reports/metrics.json`. Model fitting uses a fixed random seed. Two further runs on 20 December, on a fresh download whose files had the same SHA-256 as the first, produced byte-identical `metrics.json`, `anomalies.csv`, `citywide_days.csv` and charts.

### What was flagged

35 of the 38 station ids have at least 365 days of data and were modelled. The other three were skipped.

| Label | Station-days |
|---|---|
| normal | 99,972 |
| low | 2,274 |
| high | 813 |
| outage (all zeros) | 1,777 |
| incomplete (under 20 hours) | 26 |
| total | 104,862 |

3.0% of the 103,059 scored station-days are flagged. Normally distributed residuals would give about 0.05% at this threshold, so the residuals have heavy tails, mostly on the low side.

![Share of stations flagged per day](reports/figures/citywide_days.png)

A selection of the dates with the largest share of stations flagged at once (from `reports/citywide_days.csv`, which lists every date), with the weather for that day taken from the weather file. The low rows are among the eleven highest shares overall, and the two high rows are the two dates with the largest share flagged high:

| Date | Stations flagged | Direction | Weather that day |
|---|---|---|---|
| 8 to 12 and 16 Feb 2021 | 24 of 24 on each day | low | 8 and 9 Feb: -14 to -7 °C with precipitation |
| 23 Jan 2016 (Sat) | 14 of 14 | low | -10.5 to 3.4 °C, 3.8 mm |
| 25 Mar 2016 (Good Friday) | 14 of 14 | low | 3 to 9 °C, 3.2 mm |
| 14 Feb 2025 (Fri) | 34 of 35 | low | -1.9 to 1.2 °C, 2.1 mm |
| 31 Dec 2025 (Wed) | 30 of 33 low, 2 high | low | -3.6 to 2.8 °C, 2.5 mm |
| 26 Jul 2017 (Wed) | 24 of 25 | low | 15 to 17 °C, 11.1 mm |
| 1 Apr 2019 (Mon) | 20 of 26 | high | -1.4 to 10.1 °C, dry |
| 15 Feb 2019 (Fri) | 17 of 25 | high | -2.0 to 11.3 °C, dry |

A reading of these dates:

- Most city-wide low days combine frost with precipitation. The model gets temperature and precipitation but has no snow or ice variable, so it treats those days like cold rain and expects too many cyclists. This is a gap in the features, and the detector is reporting it.
- 31 December and Good Friday appear even though day of year and a holiday flag are features. There are too few such days per station for the model to learn their full effect.
- The two city-wide high days in 2019 are dry weekdays where most stations counted more than expected. A public transport strike would produce that pattern, but neither date has been checked against a source, and nothing in this repository explains them.

The most extreme single station-days in `anomalies.csv` are not traffic events. The top row is station 05-FK-OBB-W on 28 May 2019 with 49 bicycles counted and about 7,500 expected, and station 18-TS-YOR-W has 18 flagged days in 2019 with fewer than 10 bicycles. These look like a counter that was nearly dead but not reporting exact zeros, so the all-zero outage rule missed them.

![Flagged days per station](reports/figures/flags_per_station.png)

Flag rates per station range from 1.4% to 8.4%. Station 03-MI-SAN-O is the highest.

One station and year as an example, the default picked by `bikecounts report` (the station with the largest total count, in its latest year):

![Daily observed and expected counts for one station](reports/figures/station_year.png)

![Hourly profile of the most extreme flagged day in that view](reports/figures/day_profile.png)

### How good is the expected-traffic model

There are no labels saying which days were truly unusual, so accuracy of the detector cannot be measured directly. Two indirect checks were run.

**Holdout forecast.** Train on everything before 1 January 2025, predict all of 2025, pooled over the 33 stations that have at least a year of training data and 30 days of test data (280,616 station-hours, outage days removed). WAPE is the sum of absolute errors divided by the sum of counts.

| Model | Hourly MAE | Hourly WAPE | Daily-total WAPE |
|---|---|---|---|
| Median per month, weekday and hour (baseline) | 24.9 | 27.0% | 23.4% |
| Gradient boosting, calendar features only | 27.4 | 29.8% | 26.4% |
| Gradient boosting, calendar and weather | 23.0 | 25.0% | 20.5% |

![Holdout error by model](reports/figures/holdout_error.png)

Weather is what makes the regression worth having. Without it, gradient boosting is worse than a lookup table of medians. With it, the daily error drops from 23.4% to 20.5%, which is an improvement but not a large one. A year-ahead forecast is also a harder task than the one the detector uses: in detection each month is predicted by models that saw the months around it.

**Injection test (synthetic anomalies on real days).** Each of the 99,972 days labelled normal was scaled by a fixed factor, one at a time, and scored again. The underlying days are real; the anomalies are artificial, and this says nothing about how often such changes happen.

| Daily total multiplied by | 0.3 | 0.5 | 0.7 | 0.85 | 1.15 | 1.3 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|---|---|
| Share flagged | 99.8% | 87.4% | 19.1% | 3.3% | 1.1% | 5.4% | 27.7% | 85.4% |

The detector reliably catches a day that loses half its traffic or doubles it. It misses most changes of 30% or less. That follows from the threshold: the typical MAD of the daily log ratio is about 0.09 to 0.10, so 3.5 robust standard deviations is a log ratio of about 0.5, which is a drop of roughly 40% or a rise of roughly 60%.

## Not run yet

- GitHub Actions workflow. Written, not executed. It needs the repository to be pushed to GitHub.
- Python versions other than 3.13. Everything above ran on Python 3.13.9 on macOS with pandas 3.1, numpy 2.5 and scikit-learn 1.10. The package metadata allows 3.10+ and older pandas, but those were not tested.
- Hyperparameter search. The gradient boosting settings (300 iterations, learning rate 0.1, 31 leaves) are scikit-learn defaults apart from the iteration count. No tuning was run.
- Checking flagged dates against event records. No list of storms, strikes, demonstrations or roadworks was compared with the output. It needs such a list and an hour or two of manual work.

No part of the project needs an API key, a GPU, Docker or a cloud account.

## Limitations

- No ground truth. The 3.5 threshold is a convention from the outlier literature (Iglewicz and Hoaglin), not something tuned on labelled data.
- One weather point for the whole city, from a reanalysis grid and not from a weather station. No snow depth, no ice, no sunshine.
- School holidays, bridge days, demonstrations, roadworks and public transport disruptions are not features. Days affected by them can be flagged, and a reader has to work out why.
- Long disruptions are partly learned as normal. If a station runs low for months, the models trained on the neighbouring months lower their expectation, and the days stop being flagged.
- Near-zero sensor faults are flagged `low` and mixed in with real traffic drops. Only exact all-zero days are separated as outages.
- The workbook marks reconstructed values with cell formatting. The ingest step reads values only, so reconstructed hours are treated like measured ones.
- Station ids are used as published. One site appears to have been renamed between yearly sheets (03-SP-NO-O and 03-SP-NO-W in 2023, 16-SP-NO-O and 16-SP-NO-W from 2024), and the old and new ids are treated as separate stations. The old ids have 40 days of data and are among the three skipped.
- Timestamps are local time with exactly 24 rows per day, so the workbook has already folded the clock changes. The weather for the repeated autumn hour is averaged to match.
- The Senate updates the file once a year. This is a batch analysis, not monitoring.

## Next steps

1. Add snowfall and snow depth from the same weather API and see how many of the frost-day flags disappear.
2. Add Berlin school holidays and the days between Christmas and New Year as features.
3. Separate near-dead sensors from traffic drops, for example by checking whether the hourly shape of the day still looks like the usual profile.
4. Merge renamed station ids using the coordinates in the `Standortdaten` sheet.
5. Compare the city-wide dates with a list of transit strikes and storm warnings to get a first set of labels.

## Data

| Input | Source | Licence |
|---|---|---|
| Hourly bicycle counts, 2012 to 2025 | Senatsverwaltung für Mobilität, Verkehr, Klimaschutz und Umwelt, "Gesamtdatei Stundenwerte" (linked from the Senate's page "Zählstellen und Fahrradbarometer") | Datenlizenz Deutschland Zero 2.0 |
| Hourly temperature, precipitation and wind for 52.52 N, 13.405 E | [Open-Meteo](https://open-meteo.com/) historical weather API | CC BY 4.0 |

Neither source needs a login or an API key. The download URLs are in `src/bikecounts/download.py`. Raw downloads and derived tables live under `data/raw` and `data/processed`, which are git-ignored.

`data/sample/` holds a small real extract for tests and quick runs: station 21-NK-MAY (Maybachufer) for 2023 and 2024 with the matching weather, about 290 kB. It was cut from the sources above by `scripts/make_sample.py` and is otherwise unchanged.

## Licence

Code: MIT, see `LICENSE`. The count data is published by the Berlin Senate under Datenlizenz Deutschland Zero 2.0; the extract in `data/sample` was cut to one station and two years. Weather data by Open-Meteo.com, CC BY 4.0.
