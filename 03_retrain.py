"""Step 3 (optional): run the retraining comparison for one week by hand.

02_monitor.py retrains on its own when the trigger fires. This script runs the
same comparison for any week you choose, without changing the registry, so you
can see what the decision would have been:

    python 03_retrain.py --week 30
"""
import argparse

from airlab import config, data, modeling


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--week", type=int, required=True, help="the week to judge both models on")
    parser.add_argument("--live", type=int, default=1, help="model version to compare against (default v1)")
    args = parser.parse_args()

    df = data.load()
    window = range(args.week - config.RETRAIN_WINDOW_WEEKS, args.week)
    if window.start < 0 or args.week > df["week"].max():
        raise SystemExit(f"Week must be between {config.RETRAIN_WINDOW_WEEKS} and {df['week'].max()}")
    train = data.scorable(data.weeks(df, window))
    judge = data.scorable(data.weeks(df, [args.week]))

    old_mae = modeling.mae(modeling.load(args.live), judge)
    new_mae = modeling.mae(modeling.fit(train), judge)
    deploy = new_mae < config.DEPLOY_MARGIN * old_mae
    print(f"Candidate trained on weeks {window.start}-{window.stop - 1} ({len(train)} rows)")
    print(f"Judged on week {args.week} ({len(judge)} rows): v{args.live} MAE {old_mae}, candidate MAE {new_mae}")
    print(f"Decision: {'deploy' if deploy else 'reject'} (needs candidate MAE < {config.DEPLOY_MARGIN} x {old_mae} "
          f"= {config.DEPLOY_MARGIN * old_mae:.2f}); the registry was not changed")


if __name__ == "__main__":
    main()
