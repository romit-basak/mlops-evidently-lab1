"""The retraining rule and the deploy decision.

A candidate is trained on the RETRAIN_WINDOW_WEEKS weeks before the trigger
week. Both the live model and the candidate are then scored on the trigger
week itself, which neither has trained on. The candidate replaces the live
model only if its MAE there is at least 10% lower.
"""
from airlab import config, data, modeling


def should_retrain(failed_streak, week, last_deploy_week):
    return (failed_streak >= config.RETRAIN_AFTER_FAILED_WEEKS
            and week - last_deploy_week >= config.RETRAIN_COOLDOWN_WEEKS)


def retrain_and_decide(df, week, registry):
    window = range(week - config.RETRAIN_WINDOW_WEEKS, week)
    train = data.scorable(data.weeks(df, window))
    judge = data.scorable(data.weeks(df, [week]))   # the trigger week: unseen by both models

    old_version = registry["live"]
    old_mae = modeling.mae(modeling.load(old_version), judge)
    candidate = modeling.fit(train)
    new_mae = modeling.mae(candidate, judge)
    deploy = new_mae < config.DEPLOY_MARGIN * old_mae

    entry = {
        "week": week,
        "train_weeks": [window.start, window.stop - 1],
        "train_rows": len(train),
        "judged_on_rows": len(judge),
        "old_version": old_version,
        "old_mae": old_mae,
        "new_mae": new_mae,
        "decision": "deployed" if deploy else "rejected",
    }
    if deploy:
        new_version = max(h.get("version", 0) for h in registry["history"]) + 1
        entry["version"] = new_version
        modeling.save(candidate, new_version, {"version": new_version, **entry})
        registry["live"] = new_version
    registry["history"].append(entry)
    modeling.write_registry(registry)
    return entry
