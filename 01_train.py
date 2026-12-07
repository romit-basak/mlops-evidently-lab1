"""Step 1: train model v1 on the first 12 weeks and register it.

Writes models/v1/ and models/registry.json. The registry records which model
version is live and the fixed MAE limit the monitor tests every week against
(3 x v1's validation MAE).
"""
from airlab import config, data, modeling


def main():
    df = data.load()
    train = data.scorable(data.weeks(df, config.TRAIN_WEEKS))
    valid = data.scorable(data.weeks(df, config.VALID_WEEKS))

    model = modeling.fit(train)
    train_mae, valid_mae = modeling.mae(model, train), modeling.mae(model, valid)
    mae_limit = round(config.MAE_LIMIT_FACTOR * valid_mae, 2)

    modeling.save(model, 1, {
        "version": 1,
        "train_weeks": [config.TRAIN_WEEKS.start, config.TRAIN_WEEKS.stop - 1],
        "train_rows": len(train),
        "train_mae": train_mae,
        "valid_mae": valid_mae,
    })
    modeling.write_registry({
        "live": 1,
        "mae_limit": mae_limit,
        "history": [{"version": 1, "decision": "initial",
                     "train_weeks": [config.TRAIN_WEEKS.start, config.TRAIN_WEEKS.stop - 1],
                     "valid_mae": valid_mae}],
    })

    print(f"Data: {len(df):,} hourly rows, {df.index.min()} to {df.index.max()}, {df['week'].max() + 1} weeks")
    print(f"Model v1 trained on weeks 0-11 ({len(train):,} rows): train MAE {train_mae}")
    print(f"Validation on weeks 12-15 ({len(valid):,} rows): MAE {valid_mae}")
    print(f"MAE limit for monitoring: {config.MAE_LIMIT_FACTOR} x {valid_mae} = {mae_limit}")


if __name__ == "__main__":
    main()
