"""Checks that need no network and no Evidently: data cleaning, the weekly
split, and that retraining never trains on the week it is judged on.

    python -m pytest -q
"""
import pandas as pd
import pytest

from airlab import config, data, retrain


@pytest.fixture(scope="module")
def df():
    if not config.DATA_PATH.exists():
        pytest.skip("run `python 00_download_data.py` first")
    return data.load()


def test_cleaning(df):
    assert len(df) == 9357
    assert "NMHC(GT)" not in df.columns
    assert not (df[config.FEATURES + [config.TARGET]] == -200).any().any()
    assert df.index.is_monotonic_increasing and df.index.is_unique


def test_weekly_split(df):
    assert df["week"].min() == 0 and df["week"].max() == 55
    assert data.weeks(df, config.TRAIN_WEEKS).index.max() < data.weeks(df, config.VALID_WEEKS).index.min()
    assert data.weeks(df, config.VALID_WEEKS).index.max() < data.weeks(df, [config.FIRST_PRODUCTION_WEEK]).index.min()
    assert (df.groupby("week").size().iloc[:-1] == 168).all()   # every week but the last is complete


def test_scorable_rows_are_complete(df):
    rows = data.scorable(df)
    assert not rows[config.FEATURES + [config.TARGET]].isna().any().any()


def test_retrain_window_excludes_the_judged_week(df):
    week = 30
    window = range(week - config.RETRAIN_WINDOW_WEEKS, week)
    assert week not in window
    train_end = data.weeks(df, window).index.max()
    judge_start = data.weeks(df, [week]).index.min()
    assert train_end < judge_start and judge_start - train_end == pd.Timedelta(hours=1)


def test_retrain_trigger_rules():
    first = config.FIRST_PRODUCTION_WEEK
    assert not retrain.should_retrain(1, first + 10, first)                           # one failed week is not enough
    assert retrain.should_retrain(2, first + config.RETRAIN_COOLDOWN_WEEKS, first)     # two in a row after the cooldown
    assert not retrain.should_retrain(5, first + config.RETRAIN_COOLDOWN_WEEKS - 1, first)  # still in the cooldown
