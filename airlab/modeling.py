"""Model building, scoring, versioned storage and the registry."""
import json
import os
import shutil
import tempfile

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from airlab import config


def build():
    # HistGradientBoosting handles missing values itself, so no imputer is needed
    return Pipeline([("model", HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_depth=4, random_state=0))])


def fit(df):
    return build().fit(df[config.FEATURES], df[config.TARGET])


def predict(model, df):
    return np.clip(model.predict(df[config.FEATURES]), 0, None)


def mae(model, df):
    return round(float(mean_absolute_error(df[config.TARGET], predict(model, df))), 2)


def version_dir(version):
    return config.MODELS_DIR / f"v{version}"


def save(model, version, meta):
    folder = version_dir(version)
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "model.joblib")
    _write_json(folder / "meta.json", meta)


def load(version):
    return joblib.load(version_dir(version) / "model.joblib")


def read_registry():
    return json.loads(config.REGISTRY_PATH.read_text())


def write_registry(registry):
    _write_json(config.REGISTRY_PATH, registry)


def reset_to_v1():
    """Delete every version after v1 and make v1 live again."""
    registry = read_registry()
    for folder in config.MODELS_DIR.glob("v*"):
        if folder.is_dir() and folder.name != "v1":
            shutil.rmtree(folder)
    registry.update({"live": 1, "history": registry["history"][:1]})
    write_registry(registry)
    return registry


def _write_json(path, data):
    # Write to a temporary file and rename, so a crash never leaves half a file
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)
