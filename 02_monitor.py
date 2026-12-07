"""Step 2: monitor the model week by week, June 2004 to April 2005.

For each weekly batch, in time order:
  1. score it with the live model and with the original v1
  2. run an Evidently report (MAE test, sensor drift test, data checks) with
     the batch's own timestamp, and log it to the local workspace
  3. email an alert to Mailpit when a test starts failing
  4. retrain when the MAE test has failed two weeks in a row, and deploy the
     new model only if it beats the live one on that week by at least 10%

Exit code: 0 no alert fired, 1 alerts fired, 2 setup problem (e.g. Mailpit down).

    python 02_monitor.py --reset            # fresh run over all 40 weeks
    python 02_monitor.py --reset --max-weeks 3 --no-email
    python 02_monitor.py --reset --html     # also write an HTML report per week
"""
import argparse
import csv
import shutil
import sys

from airlab import alerts, config, data, evidently_utils as ev, modeling, retrain

LOG_FIELDS = ["week", "batch_start", "model_version", "rows_total", "rows_scored", "outage_share",
              "label_missing_share", "mae", "mae_frozen_v1", "mae_test", "drifted_sensors", "drift_share",
              "drift_test", "drifted_columns", "alerts", "retrain"]


def reference_for(df, registry, version, frozen_v1):
    """The drift reference of a version is the data it was trained on."""
    if version == 1:
        rows = data.scorable(data.weeks(df, range(config.TRAIN_WEEKS.start, config.VALID_WEEKS.stop)))
    else:
        entry = next(h for h in registry["history"] if h.get("version") == version)
        first, last = entry["train_weeks"]
        rows = data.scorable(data.weeks(df, range(first, last + 1)))
    return with_predictions(rows, modeling.load(version), frozen_v1)


def with_predictions(rows, live_model, frozen_v1):
    rows = rows.copy()
    rows[ev.PRED_LIVE] = modeling.predict(live_model, rows)
    rows[ev.PRED_FROZEN] = modeling.predict(frozen_v1, rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reset", action="store_true", help="delete earlier runs, reports and retrained models first")
    parser.add_argument("--max-weeks", type=int, help="stop after this many weekly batches")
    parser.add_argument("--no-email", action="store_true", help="print alerts instead of emailing them")
    parser.add_argument("--html", action="store_true", help="also save a full HTML report per week (about 3.5 MB each)")
    args = parser.parse_args()

    if not config.REGISTRY_PATH.exists():
        sys.exit("No model registry found. Run `python 01_train.py` first.")
    try:
        if not args.no_email:
            alerts.check_smtp()
    except alerts.AlertDeliveryError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)

    if args.reset:
        shutil.rmtree(config.WORKSPACE_DIR, ignore_errors=True)
        shutil.rmtree(config.REPORTS_DIR, ignore_errors=True)
        modeling.reset_to_v1()
    ws = ev.open_workspace()
    if ev.find_project(ws) is not None:
        sys.exit("The workspace already has monitoring runs. Use --reset to start again from week 16.")
    project = ev.create_project(ws)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = data.load()
    registry = modeling.read_registry()
    frozen_v1 = modeling.load(1)
    live_version = registry["live"]
    live_model, reference = modeling.load(live_version), None
    last_deploy_week, failed_streak = config.FIRST_PRODUCTION_WEEK, 0
    state, alert_count, logged = alerts.AlertState(), 0, 0

    def notify(subject, body, alert_type, week):
        nonlocal alert_count
        alert_count += 1
        if args.no_email:
            print(f"    ALERT (not emailed): {subject}")
        else:
            alerts.send(subject, body, alert_type, week)
            print(f"    ALERT emailed: {subject}")

    weeks = range(config.FIRST_PRODUCTION_WEEK, int(df["week"].max()) + 1)
    if args.max_weeks:
        weeks = weeks[:args.max_weeks]

    print(f"Monitoring weeks {weeks.start}-{weeks.stop - 1}; MAE limit {registry['mae_limit']}; live model v{live_version}")
    with config.MONITOR_LOG.open("w", newline="") as log_file:
        log = csv.DictWriter(log_file, fieldnames=LOG_FIELDS)
        log.writeheader()
        for week in weeks:
            batch = data.weeks(df, [week])
            batch_start = batch.index.min()
            summary = data.batch_summary(batch)
            scored = data.scorable(batch)
            if len(scored) < config.MIN_SCORED_ROWS:
                print(f"  week {week} ({batch_start:%Y-%m-%d}): only {len(scored)} scorable rows, skipped")
                log.writerow({"week": week, "batch_start": f"{batch_start:%Y-%m-%d}", **summary, "alerts": "skipped"})
                continue

            if reference is None:
                reference = ev.to_dataset(reference_for(df, registry, live_version, frozen_v1))
            current = ev.to_dataset(with_predictions(scored, live_model, frozen_v1))
            report = ev.build_report(registry["mae_limit"], live_version, week, summary)
            snapshot = report.run(current, reference, timestamp=batch_start.to_pydatetime(), name=f"week-{week:02d}")
            ws.add_run(project.id, snapshot, include_data=False)
            logged += 1

            stem = config.REPORTS_DIR / f"week-{week:02d}"
            snapshot.save_json(str(stem.with_suffix(".json")))
            if args.html:
                snapshot.save_html(str(stem.with_suffix(".html")))

            result = {"week": week, "batch_start": f"{batch_start:%Y-%m-%d}", "model_version": live_version,
                      **summary, **ev.read_results(snapshot)}
            mae_failed, drift_failed = result["mae_test"] == "FAIL", result["drift_test"] == "FAIL"
            print(f"  week {week} ({result['batch_start']}) v{live_version}: MAE {result['mae']:6.1f} "
                  f"[{result['mae_test']:7}]  sensors drifting {result['drifted_sensors']}/5 [{result['drift_test']}]")

            fired = []
            body = alerts.batch_body(result, registry, stem.with_suffix(".json"))
            if state.newly_failing("mae", mae_failed):
                notify(f"MAE ALERT week {week} ({result['batch_start']}): MAE {result['mae']:.1f} > limit "
                       f"{registry['mae_limit']:.1f} (model v{live_version})", body, "mae", week)
                fired.append("mae")
            if state.newly_failing("drift", drift_failed):
                notify(f"Drift warning week {week} ({result['batch_start']}): {result['drifted_sensors']} of 5 "
                       f"sensors drifting", body, "drift", week)
                fired.append("drift")

            failed_streak = failed_streak + 1 if mae_failed else 0
            decision = ""
            if retrain.should_retrain(failed_streak, week, last_deploy_week):
                entry = retrain.retrain_and_decide(df, week, registry)
                decision = entry["decision"]
                if decision == "deployed":
                    live_version, live_model, reference = entry["version"], modeling.load(entry["version"]), None
                    last_deploy_week, failed_streak = week, 0
                    state = alerts.AlertState()     # new model, fresh alert state
                verb = f"deployed as v{entry['version']}" if decision == "deployed" else "rejected, keeping the live model"
                retrain_body = (f"Trigger: MAE test failed {config.RETRAIN_AFTER_FAILED_WEEKS} weeks in a row.\n"
                                f"Candidate trained on weeks {entry['train_weeks'][0]}-{entry['train_weeks'][1]} "
                                f"({entry['train_rows']} rows).\n"
                                f"Both models scored on week {week} ({entry['judged_on_rows']} rows), which neither trained on:\n"
                                f"  live v{entry['old_version']}: MAE {entry['old_mae']}\n"
                                f"  candidate:  MAE {entry['new_mae']}\n"
                                f"Rule: deploy if the candidate's MAE is below {config.DEPLOY_MARGIN} x the live MAE.\n")
                notify(f"Retraining week {week}: candidate MAE {entry['new_mae']} vs live {entry['old_mae']}, {verb}",
                       retrain_body, f"retrain-{decision}", week)
                fired.append(f"retrain-{decision}")

            rounded = {k: round(v, 2) if isinstance(v, float) else v for k, v in result.items()}
            log.writerow({**{k: rounded.get(k) for k in LOG_FIELDS},
                          "drifted_columns": " ".join(result["drifted_columns"]),
                          "alerts": " ".join(fired), "retrain": decision})

    registry = modeling.read_registry()
    print(f"\n{logged} weekly runs logged to the Evidently workspace in {config.WORKSPACE_DIR.name}/")
    print(f"{alert_count} alerts {'printed' if args.no_email else 'emailed to ' + config.MAILPIT_URL}")
    for h in registry["history"][1:]:
        label = f"v{h['version']}" if h["decision"] == "deployed" else "no new version"
        print(f"Retraining at week {h['week']}: live MAE {h['old_mae']} vs candidate {h['new_mae']} -> {h['decision']} ({label})")
    print(f"Live model now: v{registry['live']}. Next: python 04_summary.py, then evidently ui --workspace workspace")
    sys.exit(1 if alert_count else 0)


if __name__ == "__main__":
    main()
