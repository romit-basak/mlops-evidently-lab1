# Evidently Lab 1: weekly model monitoring with alerts and retraining

This lab monitors a deployed model the way it would run in production: one week of new data at a time. A model predicts hourly nitrogen oxide (NOx) concentration from five cheap gas sensors and the weather. Each week, an Evidently report tests the model's error and the sensors' drift, and the run is logged to a local Evidently workspace, so the Evidently UI shows the trends over 38 weeks. When a test starts failing, an alert email goes to a local Mailpit inbox. When the error test fails two weeks in a row, the monitor retrains the model on recent weeks and deploys the new version only if it is clearly better.

It is a rework of the Evidently lab in the course repository ([raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps), `Labs/Data_Labs/Data_Monitoring/Evidently_AI/Lab1.ipynb`). The original makes one drift report on artificially split data. [What I changed](#what-i-changed-from-the-original-lab) lists every difference, and [How it works](#how-it-works) explains the parts.

```
00_download_data.py ──> data/AirQualityUCI.csv
01_train.py         ──> models/v1 + models/registry.json (live version, MAE limit)

02_monitor.py, for each week from 2004-06-30 to 2005-03-30:
    score with the live model and with the original v1
    Evidently Report: MAE test, sensor drift test, row and missing-value counts
    ──> run logged to workspace/ (one point per week in the Evidently UI)
    ──> test started failing?            ──> email to Mailpit
    ──> MAE test failed 2 weeks in a row? ──> retrain on the last 8 weeks
                                             ──> deploy as v2, v3, ... only if MAE is at least 10% lower

evidently ui ──> dashboard at http://localhost:8000     Mailpit inbox at http://localhost:8025
```

![Evidently dashboard after a full run](docs/evidently_dashboard.png)

## Contents

- [The data and the task](#the-data-and-the-task)
- [Requirements](#requirements)
- [Setup](#setup)
- [Running the lab](#running-the-lab)
- [What I changed from the original lab](#what-i-changed-from-the-original-lab)
- [How it works](#how-it-works)
- [Troubleshooting](#troubleshooting)
- [Stopping and cleaning up](#stopping-and-cleaning-up)
- [Repository layout](#repository-layout)

## The data and the task

The data is the UCI [Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality) dataset (CC BY 4.0, DOI [10.24432/C59K5F](https://doi.org/10.24432/C59K5F)): 9,357 hourly readings from a device with five metal-oxide gas sensors, placed on a busy road in an Italian city from March 2004 to April 2005, next to a certified reference analyser. Cite as: S. De Vito, E. Massera, M. Piga, L. Martinotto and G. Di Francia, "On field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario", Sensors and Actuators B: Chemical 129(2), 750-757, 2008.

The model estimates the analyser's NOx reading (`NOx(GT)`, in ppb) from the five sensor responses (`PT08.S1` to `PT08.S5`), temperature, relative humidity and absolute humidity. This is the real use case of such devices: cheap sensors standing in for an expensive analyser. It also degrades over time for real reasons. NOx levels roughly triple from summer to winter, and the sensors age (`PT08.S4` falls from about 1,600 to about 1,050 over the year), so a model fitted in spring stops being accurate.

Cleaning, in [airlab/data.py](airlab/data.py):
- The file uses `;` as separator, `,` as decimal mark, and `-200` for missing values. These become NaN.
- `NMHC(GT)` is dropped, because 90% of it is missing.
- The other analyser columns (`CO(GT)`, `C6H6(GT)`, `NO2(GT)`) are not used as inputs, because they would not be available where the cheap device replaces the analyser.
- A row can be scored when all eight inputs and the NOx reading are present.

The data is cut into weeks from the first timestamp (2004-03-10 18:00):

| Weeks | Dates | Use |
|---|---|---|
| 0 to 11 | 2004-03-10 to 2004-06-02 | train model v1 |
| 12 to 15 | 2004-06-02 to 2004-06-30 | v1's validation error, which sets the MAE limit |
| 16 to 55 | 2004-06-30 to 2005-04-04 | 40 weekly batches seen by the monitor |

The model is a scikit-learn `HistGradientBoostingRegressor`, which handles the remaining missing values itself.

## Requirements

| Tool | Version tested | Notes |
|---|---|---|
| macOS or Linux | macOS 27 on Apple Silicon | Windows with WSL 2 should work (not tested) |
| conda (Miniforge or Anaconda) | conda 25.9 | Creates the Python 3.12 environment. [Install Miniforge](https://github.com/conda-forge/miniforge#install) if you have no conda. |
| Python | 3.12 | Installed by conda in the setup |
| Docker with Compose | Docker 29.10.1, Compose v5.8.0 | Only for Mailpit. [Docker Desktop](https://www.docker.com/products/docker-desktop/) on macOS and Windows, [Docker Engine](https://docs.docker.com/engine/install/) on Linux. |
| git | any | |
| Free ports | 8000, 8025, 1025 | Evidently UI, Mailpit inbox, Mailpit SMTP |
| Internet | | Packages, the dataset (1.5 MB) and the Mailpit image (about 50 MB) |

Python packages, pinned in [requirements.txt](requirements.txt): evidently 0.7.23, pandas 2.3.3, numpy 2.3.5, scipy 1.18.1, scikit-learn 1.9.1, plotly 5.24.1, joblib 1.6.0, pytest 9.2.0.

## Setup

```bash
git clone https://github.com/romit-basak/mlops-evidently-lab1.git
cd mlops-evidently-lab1
conda create -n evidently-lab1 python=3.12 -y
conda activate evidently-lab1
pip install -r requirements.txt
python -c "import evidently; print(evidently.__version__)"
```

The last command prints `0.7.23`. Start Mailpit:

```bash
docker compose up -d
docker compose ps
```

`docker compose ps` shows the `mailpit` service as `Up ... (healthy)` after a few seconds. Its inbox is at http://localhost:8025 and starts empty.

Run every command below from the repository folder with the `evidently-lab1` environment active.

## Running the lab

The four steps take about a minute in total.

### Step 1: download the data

```bash
python 00_download_data.py
```

```
Downloading https://archive.ics.uci.edu/static/public/360/air+quality.zip
Saved .../mlops-evidently-lab1/data/AirQualityUCI.csv (785,065 bytes, sha256 OK)
```

### Step 2: train model v1

```bash
python 01_train.py
```

```
Data: 9,357 hourly rows, 2004-03-10 18:00:00 to 2005-04-04 14:00:00, 56 weeks
Model v1 trained on weeks 0-11 (1,586 rows): train MAE 11.67
Validation on weeks 12-15 (567 rows): MAE 26.49
MAE limit for monitoring: 3.0 x 26.49 = 79.47
```

The limit is saved in `models/registry.json` and stays fixed for the whole run, so every model version is held to the same standard.

### Step 3: monitor the 40 weeks

```bash
python 02_monitor.py --reset
```

It processes the weeks in time order and prints one line per week. The output below is shortened to the first weeks and the first retraining:

```
Monitoring weeks 16-55; MAE limit 79.47; live model v1
  week 16 (2004-06-30) v1: MAE   28.4 [SUCCESS]  sensors drifting 1/5 [SUCCESS]
  ...
  week 22 (2004-08-11) v1: MAE   13.1 [SUCCESS]  sensors drifting 3/5 [FAIL]
    ALERT emailed: Drift warning week 22 (2004-08-11): 3 of 5 sensors drifting
  week 23 (2004-08-18) v1: MAE   17.3 [SUCCESS]  sensors drifting 4/5 [FAIL]
  week 24 (2004-08-25) v1: MAE   70.7 [SUCCESS]  sensors drifting 2/5 [SUCCESS]
  week 25 (2004-09-01): only 21 scorable rows, skipped
  week 26 (2004-09-08) v1: MAE  192.6 [FAIL   ]  sensors drifting 2/5 [SUCCESS]
    ALERT emailed: MAE ALERT week 26 (2004-09-08): MAE 192.6 > limit 79.5 (model v1)
  week 27 (2004-09-15) v1: MAE  157.7 [FAIL   ]  sensors drifting 1/5 [SUCCESS]
    ALERT emailed: Retraining week 27: candidate MAE 95.8 vs live 157.71, deployed as v2
  week 28 (2004-09-22) v2: MAE   75.6 [SUCCESS]  sensors drifting 1/5 [SUCCESS]
  ...
```

and it ends with:

```
38 weekly runs logged to the Evidently workspace in workspace/
15 alerts emailed to http://localhost:8025
Retraining at week 27: live MAE 157.71 vs candidate 95.8 -> deployed (v2)
Retraining at week 33: live MAE 109.33 vs candidate 60.65 -> deployed (v3)
Retraining at week 39: live MAE 99.43 vs candidate 61.72 -> deployed (v4)
Live model now: v4. Next: python 04_summary.py, then evidently ui --workspace workspace
```

Things to notice:
- The sensor drift warning fires in week 22, four weeks before the error test fails. Drift is an early signal here, though a noisy one: it fires again many times later without the error following.
- Weeks 25 and 31 are skipped: the reference analyser was mostly offline, so there is almost nothing to score.
- The script exits with code 1 because alerts fired. It exits with 0 when nothing fired, and 2 when Mailpit cannot be reached.

Open the Mailpit inbox at http://localhost:8025. It holds 15 emails: 7 drift warnings, 5 MAE alerts and 3 retraining reports.

![Mailpit inbox after a full run](docs/mailpit_inbox.png)

Each alert email lists the live model version, its MAE and the limit, the MAE v1 would have had, which sensors drifted, and the path of that week's JSON report. A retraining email shows both models' error on the week that triggered it and the deploy rule.

### Step 4: summary

```bash
python 04_summary.py
```

It prints a row per week (also saved as `reports/summary.md`) and ends with:

```
Weeks monitored: 38 (5,220 scored hours)
MAE test failed: 11 weeks; drift warning: 13 weeks
Overall MAE with retraining: 69.8; if v1 had never been replaced: 161.0
MAE limit: 79.47; live model now: v4

Retraining decisions:
  week 27: live v1 MAE 157.71 vs candidate 95.8 (trained on weeks 19-26) -> deployed as v2
  week 33: live v2 MAE 109.33 vs candidate 60.65 (trained on weeks 25-32) -> deployed as v3
  week 39: live v3 MAE 99.43 vs candidate 61.72 (trained on weeks 31-38) -> deployed as v4
```

Retraining cut the average error from 161.0 to 69.8 ppb compared with never replacing v1.

### Step 5: the Evidently UI

```bash
evidently ui --workspace workspace --port 8000
```

Open http://localhost:8000, click the project "Air quality NOx model" and you see the dashboard shown at the top of this README:

- "MAE per week" has two lines. The frozen v1 line climbs to about 350 in November; the live line drops back each time a retrained model takes over (weeks 27, 33 and 39).
- "Share of gas sensors drifting" shows the drift warning: points at 0.6 or above failed the test.
- "Rows scored per week" shows the analyser outages.
- The "Sensor drift" tab has one chart per sensor.

The Reports tab lists all 38 runs, each dated by its week (2004-06-30 to 2005-03-30) and tagged with the model version (`model:v1` to `model:v4`). View opens that week's full Evidently report, including its test results. Stop the UI with Ctrl+C.

### The deploy safeguard

All three retrainings in the run were deployed. To see the 10% rule reject a candidate, run the same comparison by hand for week 26:

```bash
python 03_retrain.py --week 26
```

```
Candidate trained on weeks 18-25 (887 rows)
Judged on week 26 (69 rows): v1 MAE 192.64, candidate MAE 187.93
Decision: reject (needs candidate MAE < 0.9 x 192.64 = 173.38); the registry was not changed
```

The candidate trained on the summer weeks has not yet seen the September jump in NOx, so it is barely better than v1, and the rule keeps the live model. In the real run this comparison never happened, because week 25 was skipped and the MAE test failed in two consecutive weeks only at week 27. By then the training window included week 26.

### Options

| Command | Effect |
|---|---|
| `python 02_monitor.py --reset` | delete earlier runs, reports and retrained models, and start from week 16 |
| `python 02_monitor.py` (no `--reset`) | refuses to run if the workspace already has runs, so runs are never duplicated |
| `--max-weeks N` | stop after N weekly batches |
| `--no-email` | print alerts instead of emailing them; Mailpit is not needed |
| `--html` | also save a full HTML report per week in `reports/` (about 3.5 MB each) |

### Tests

```bash
python -m pytest -q
```

```
.....                                                                    [100%]
5 passed
```

They check the cleaning, the weekly split, and that retraining never trains on the week it is judged on.

## What I changed from the original lab

| Area | Original lab | This version |
|---|---|---|
| Format | One notebook, no README, no pinned versions (a commented-out `pip install evidently==0.7.0`) | Numbered scripts, a README, pinned requirements, tests |
| Credentials | A live Evidently Cloud API token is hardcoded in the notebook, and `CloudWorkspace` is imported (never used) | No token and no cloud: a local `Workspace` folder and the local `evidently ui` |
| Data | OpenML Adult census data | UCI Air Quality hourly sensor data |
| Drift | Simulated by splitting the rows on `education` | Real drift over a year: seasons and sensor ageing |
| Monitoring | One report comparing two halves of the data | 38 weekly runs in time order, each logged with its own date, so trends appear in the UI |
| Checks | `DataDriftPreset`, read by eye in the HTML | Tests with pass/fail results read in code: an MAE limit and a sensor drift share |
| Dashboard | None | Project dashboard with panels for MAE (live vs frozen v1), drift share, rows scored and per-sensor drift |
| Alerts | None | Emails to a local Mailpit inbox when a test starts failing and for every retraining decision; exit codes for scripting |
| Model | None (drift only) | A model whose error is monitored, with ground truth |
| Retraining | None | Triggered by the MAE test, compared on unseen data, deployed only if 10% better, versioned in `models/` |
| Output size | 4.3 MB of HTML saved inside the notebook | 5 KB JSON per week; HTML only with `--html`; nothing generated is committed |

The original notebook's token is still in the course repository's history, so it should be revoked by its owner.

## How it works

### The weekly report

[airlab/evidently_utils.py](airlab/evidently_utils.py) builds one Evidently report per week:

```python
Report([
    RowCount(),
    DatasetMissingValueCount(),
    MAE(regression_name="live", mean_tests=[lte(mae_limit)]),
    MAE(regression_name="frozen_v1"),
    DriftedColumnsCount(columns=SENSORS, drift_share=0.5, num_method="wasserstein", num_threshold=0.5,
                        share_tests=[lt(0.5)]),
    *[ValueDrift(column=c, method="wasserstein", threshold=0.5) for c in SENSORS],
], tags=[f"model:v{version}"], metadata={"model_version": ..., "week": ...})
```

Each row of a batch carries two predictions: one from the model that is live that week and one from v1. Two `Regression` entries in the `DataDefinition` tell Evidently about both, which is how the dashboard can plot what v1 would have done without retraining.

The two tests are the alert rules:
- The MAE test (`lte(mae_limit)`) fails when the live model's mean absolute error goes above 79.47.
- The drift test (`lt(0.5)` on the share of drifted columns) fails when 3 or more of the 5 gas sensors drift. A sensor drifts when the normalised Wasserstein distance between this week and the reference is 0.5 or more.

Drift is measured on the gas sensors only. Temperature and humidity shift every week with the seasons, so including them would raise the warning almost every week.

The reference data is the period the live model was trained on (weeks 0 to 15 for v1, then each retrained model's own 8 weeks). The report runs with `report.run(current, reference, timestamp=week_start)`. The `timestamp` argument is what places each run at its week on the dashboard's time axis instead of the moment the script ran.

After a run, the monitor reads the outcome in code from `snapshot.tests_results` (status `SUCCESS` or `FAIL`) and the metric values from `snapshot.dict()`, then logs the run with `workspace.add_run(project.id, snapshot, include_data=False)`.

### The dashboard

The project and its panels are created by code at the start of a run, for example:

```python
dashboard.add_panel(line_plot_panel("MAE per week: live model vs frozen v1", [
    PanelMetric(legend="live model", metric="MAE", metric_labels={"regression_name": "live", "value_type": "mean"}),
    PanelMetric(legend="frozen v1", metric="MAE", metric_labels={"regression_name": "frozen_v1", "value_type": "mean"}),
]), tab="Model health")
```

The UI then draws each panel from the metric values stored in every run.

### Alerts

[airlab/alerts.py](airlab/alerts.py) sends plain-text emails with Python's `smtplib` to Mailpit on port 1025 (no login, no TLS). Alerts are edge-triggered: an email is sent when a test changes from passing to failing, not every week it stays failed, so an incident of several bad weeks produces one MAE alert. Each retraining decision also sends an email. Before processing anything, the monitor checks that the mail server answers and stops with exit code 2 if it does not. With `--no-email` the alerts are printed instead.

### Retraining

[airlab/retrain.py](airlab/retrain.py) applies these rules:
- Trigger: the MAE test failed in 2 consecutive scored weeks, and at least 6 weeks have passed since the last deployment.
- Candidate: a new model trained on the 8 weeks before the trigger week.
- Comparison: the live model and the candidate are both scored on the trigger week. Neither was trained on it, so the comparison is fair and nothing leaks.
- Decision: deploy if the candidate's MAE is below 0.9 times the live model's MAE. A deployed model is saved as `models/vN/` and becomes `live` in `models/registry.json`. A rejected candidate is recorded in the registry's history and the live model stays.
- The new model starts scoring from the following week.

### Reproducibility

Everything is deterministic: the data file is checksum-verified, the model uses a fixed `random_state`, and the run dates come from the data. Running `02_monitor.py --reset` twice gives an identical `reports/monitor_log.csv`. With other versions of scikit-learn or Evidently the numbers may differ slightly, so install the pinned versions.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `ERROR: Cannot reach the mail server at localhost:1025` (exit code 2) | Mailpit is not running. Start it with `docker compose up -d`, or add `--no-email`. |
| `The workspace already has monitoring runs` | Add `--reset` to start the monitoring again from week 16. |
| `No model registry found` | Run `python 01_train.py` first. |
| `Bind for 0.0.0.0:8025 failed: port is already allocated` | Choose other ports: `MAILPIT_HTTP_PORT=8026 MAILPIT_SMTP_PORT=1026 docker compose up -d`, then run the monitor with `SMTP_PORT=1026 python 02_monitor.py --reset`. |
| Port 8000 is taken | Use `evidently ui --workspace workspace --port 8001` and open http://localhost:8001. |
| The UI shows no project | Run `02_monitor.py` before `evidently ui`, and start the UI from the repository folder so `--workspace workspace` points to the right place. Restart the UI after a `--reset` run. |
| `Checksum mismatch` while downloading | The download was incomplete or UCI changed the file. Delete `data/` and run `00_download_data.py` again. |
| `Cannot connect to the Docker daemon` | Start Docker Desktop (or `colima start` if you use Colima). |

## Stopping and cleaning up

```bash
docker compose down                      # stop and remove Mailpit (the emails go with it)
rm -rf data workspace models reports     # everything the scripts generated
conda deactivate
conda env remove -n evidently-lab1
```

## Repository layout

```
├── 00_download_data.py      download the dataset and check its checksum (standard library only)
├── 01_train.py              train model v1, write the registry and the MAE limit
├── 02_monitor.py            the weekly monitoring loop: reports, workspace, alerts, retraining
├── 03_retrain.py            run the retraining comparison for one week by hand
├── 04_summary.py            per-week table and totals
├── airlab/
│   ├── config.py            columns, the weekly split, alert and retraining rules, ports
│   ├── data.py              loading, cleaning and weekly batches
│   ├── modeling.py          the model, versioned storage and the registry
│   ├── evidently_utils.py   the weekly report, reading test results, the workspace and dashboard
│   ├── alerts.py            alert emails
│   └── retrain.py           the retraining trigger and the deploy decision
├── tests/test_smoke.py      cleaning, split and leakage checks
├── docker-compose.yaml      Mailpit
├── docs/                    the screenshots used in this README
└── requirements.txt
```

The scripts create `data/`, `models/`, `workspace/` and `reports/`. git ignores all four.
