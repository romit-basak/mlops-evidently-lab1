"""Step 4: summarise a monitoring run from reports/monitor_log.csv and the registry.

Prints a per-week table and the totals, and writes the same to reports/summary.md.
"""
import csv

from airlab import config, modeling


def main():
    if not config.MONITOR_LOG.exists():
        raise SystemExit("No monitoring log yet. Run `python 02_monitor.py --reset` first.")
    with config.MONITOR_LOG.open() as f:
        rows = [r for r in csv.DictReader(f) if r["mae"]]
    registry = modeling.read_registry()

    lines = ["| Week | Starts | Model | MAE live | MAE frozen v1 | MAE test | Sensors drifting | Alerts | Retraining |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['week']} | {r['batch_start']} | v{r['model_version']} | {float(r['mae']):.1f} | "
                     f"{float(r['mae_frozen_v1']):.1f} | {r['mae_test']} | {r['drifted_sensors']}/5 | "
                     f"{r['alerts'] or ''} | {r['retrain'] or ''} |")

    scored = sum(int(r["rows_scored"]) for r in rows)
    live = sum(float(r["mae"]) * int(r["rows_scored"]) for r in rows) / scored
    frozen = sum(float(r["mae_frozen_v1"]) * int(r["rows_scored"]) for r in rows) / scored
    totals = [
        "",
        f"Weeks monitored: {len(rows)} ({scored:,} scored hours)",
        f"MAE test failed: {sum(r['mae_test'] == 'FAIL' for r in rows)} weeks; "
        f"drift warning: {sum(r['drift_test'] == 'FAIL' for r in rows)} weeks",
        f"Overall MAE with retraining: {live:.1f}; if v1 had never been replaced: {frozen:.1f}",
        f"MAE limit: {registry['mae_limit']}; live model now: v{registry['live']}",
        "",
        "Retraining decisions:",
    ]
    for h in registry["history"][1:]:
        totals.append(f"  week {h['week']}: live v{h['old_version']} MAE {h['old_mae']} vs candidate {h['new_mae']} "
                      f"(trained on weeks {h['train_weeks'][0]}-{h['train_weeks'][1]}) -> {h['decision']}"
                      + (f" as v{h['version']}" if h["decision"] == "deployed" else ""))

    text = "\n".join(lines + totals)
    print(text)
    (config.REPORTS_DIR / "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
