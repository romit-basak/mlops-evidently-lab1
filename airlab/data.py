"""Loading, cleaning and weekly batching of the Air Quality data."""
import pandas as pd

from airlab import config

DROP = ["NMHC(GT)"]   # 90% missing: the reference analyser stopped reporting after May 2004


def load():
    """Return the cleaned hourly data indexed by timestamp, with a `week` column.

    The raw file uses ";" as separator, "," as decimal mark and -200 for
    missing values, and ends with two empty columns and empty rows.
    """
    raw = pd.read_csv(config.DATA_PATH, sep=";", decimal=",")
    raw = raw.loc[:, ~raw.columns.str.startswith("Unnamed")].dropna(how="all")
    ts = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H.%M.%S")
    df = raw.drop(columns=["Date", "Time", *DROP]).set_index(ts.rename("ts"))
    df = df.mask(df == -200).astype("float64")
    start = df.index.min()
    df["week"] = ((df.index - start) // pd.Timedelta(days=7)).astype(int)
    return df


def scorable(df):
    """Rows that have every feature and a measured target."""
    return df.dropna(subset=config.FEATURES + [config.TARGET])


def weeks(df, week_range):
    return df[df["week"].isin(list(week_range))]


def batch_summary(batch):
    """Counts logged for every weekly batch, before rows are dropped."""
    return {
        "rows_total": int(len(batch)),
        "rows_scored": int(len(scorable(batch))),
        "outage_share": round(float(batch[config.SENSORS].isna().all(axis=1).mean()), 4),
        "label_missing_share": round(float(batch[config.TARGET].isna().mean()), 4),
    }
