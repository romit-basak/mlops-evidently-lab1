"""Everything that talks to Evidently: datasets, the weekly report, reading
test results, and the local workspace with its dashboard."""
import warnings

from evidently import DataDefinition, Dataset, Report
from evidently.core.datasets import Regression
from evidently.metrics import MAE, DatasetMissingValueCount, DriftedColumnsCount, RowCount, ValueDrift
from evidently.sdk.models import PanelMetric
from evidently.sdk.panels import counter_panel, line_plot_panel, text_panel
from evidently.tests import lt, lte
from evidently.ui.workspace import Workspace

from airlab import config

# Evidently evaluates R^2 on a single row as a sanity check and sklearn warns about it
warnings.filterwarnings("ignore", message="R\\^2 score is not well-defined")

PRED_LIVE, PRED_FROZEN = "pred_live", "pred_frozen_v1"

DATA_DEFINITION = DataDefinition(
    numerical_columns=config.FEATURES,
    regression=[
        # Two predictions per row: the model that is live this week, and the
        # original v1, so the dashboard shows what retraining bought
        Regression(name="live", target=config.TARGET, prediction=PRED_LIVE),
        Regression(name="frozen_v1", target=config.TARGET, prediction=PRED_FROZEN),
    ],
)


def to_dataset(df):
    return Dataset.from_pandas(df[config.FEATURES + [config.TARGET, PRED_LIVE, PRED_FROZEN]].reset_index(drop=True),
                               data_definition=DATA_DEFINITION)


def build_report(mae_limit, model_version, week, extra_metadata):
    metrics = [
        RowCount(),
        DatasetMissingValueCount(),
        # Critical: the live model's error must stay under the fixed limit
        MAE(regression_name="live", mean_tests=[lte(mae_limit)]),
        MAE(regression_name="frozen_v1"),
        # Warning: fewer than half of the five gas sensors may drift
        DriftedColumnsCount(columns=config.SENSORS, drift_share=config.DRIFT_SHARE,
                            num_method="wasserstein", num_threshold=config.DRIFT_THRESHOLD,
                            share_tests=[lt(config.DRIFT_SHARE)]),
        *[ValueDrift(column=c, method="wasserstein", threshold=config.DRIFT_THRESHOLD) for c in config.SENSORS],
    ]
    metadata = {"model_version": f"v{model_version}", "week": str(week), **{k: str(v) for k, v in extra_metadata.items()}}
    return Report(metrics, tags=[f"model:v{model_version}"], metadata=metadata)


def read_results(snapshot):
    """Pull the numbers and test outcomes the monitor needs out of a run."""
    out = {"drifted_columns": []}
    for m in snapshot.dict()["metrics"]:
        name, value = m["metric_name"], m["value"]
        if name.startswith("MAE(regression_name=live"):
            out["mae"] = value["mean"]
        elif name.startswith("MAE(regression_name=frozen_v1"):
            out["mae_frozen_v1"] = value["mean"]
        elif name.startswith("DriftedColumnsCount"):
            out["drifted_sensors"], out["drift_share"] = int(value["count"]), value["share"]
        elif name.startswith("ValueDrift") and value >= config.DRIFT_THRESHOLD:
            out["drifted_columns"].append(name.split("column=")[1].split(",")[0])
    for t in snapshot.tests_results:
        if t.name.startswith("Mean Absolute Error"):
            out["mae_test"] = t.status.value
        elif t.name.startswith("Share of Drifted Columns"):
            out["drift_test"] = t.status.value
    return out


def open_workspace():
    return Workspace.create(str(config.WORKSPACE_DIR))


def find_project(ws):
    matches = ws.search_project(config.PROJECT_NAME)
    return matches[0] if matches else None


def create_project(ws):
    project = ws.create_project(
        config.PROJECT_NAME,
        description="Weekly monitoring of an NOx(GT) regression model on the UCI Air Quality data, "
                    "June 2004 to April 2005. Each run is one week.",
    )
    _add_panels(project)
    return project


def _add_panels(project):
    dash = project.dashboard
    dash.add_panel(text_panel(
        "How to read this dashboard",
        "One run per week. 'live' is the model in production that week; 'frozen v1' is the first model, never "
        f"replaced. The MAE test fails above the limit in models/registry.json; the drift warning fires when at "
        f"least {int(config.DRIFT_SHARE * 100)}% of the five gas sensors drift."), tab="Model health")
    dash.add_panel(line_plot_panel("MAE per week: live model vs frozen v1", [
        PanelMetric(legend="live model", metric="MAE", metric_labels={"regression_name": "live", "value_type": "mean"}),
        PanelMetric(legend="frozen v1", metric="MAE", metric_labels={"regression_name": "frozen_v1", "value_type": "mean"}),
    ]), tab="Model health")
    dash.add_panel(line_plot_panel("Share of gas sensors drifting", [
        PanelMetric(legend="drift share", metric="DriftedColumnsCount", metric_labels={"value_type": "share"}),
    ], size="half"), tab="Model health")
    dash.add_panel(line_plot_panel("Rows scored per week", [
        PanelMetric(legend="rows", metric="RowCount"),
    ], size="half"), tab="Model health")
    for sensor in config.SENSORS:
        dash.add_panel(line_plot_panel(f"Drift score: {sensor}", [
            PanelMetric(legend=sensor, metric="ValueDrift", metric_labels={"column": sensor}),
        ], size="half"), tab="Sensor drift")
