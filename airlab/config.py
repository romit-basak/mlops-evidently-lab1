"""Paths, column lists, the weekly split and the alert and retraining rules."""
import os
from pathlib import Path

# Evidently 0.7 sends anonymous usage data unless this is set
os.environ.setdefault("DO_NOT_TRACK", "1")

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "AirQualityUCI.csv"
WORKSPACE_DIR = ROOT / "workspace"
MODELS_DIR = ROOT / "models"
REGISTRY_PATH = MODELS_DIR / "registry.json"
REPORTS_DIR = ROOT / "reports"
MONITOR_LOG = REPORTS_DIR / "monitor_log.csv"

PROJECT_NAME = "Air quality NOx model"

SENSORS = ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)"]
WEATHER = ["T", "RH", "AH"]
FEATURES = SENSORS + WEATHER
TARGET = "NOx(GT)"

# Weeks are counted from the first timestamp in the data (2004-03-10 18:00)
TRAIN_WEEKS = range(0, 12)          # 2004-03-10 to 2004-06-02: trains model v1
VALID_WEEKS = range(12, 16)         # 2004-06-02 to 2004-06-30: v1's validation MAE
FIRST_PRODUCTION_WEEK = 16          # from 2004-06-30 on, one monitored batch per week
MIN_SCORED_ROWS = 30                # smaller batches are skipped and logged

# Alert rules
MAE_LIMIT_FACTOR = 3.0              # MAE test fails above 3 x v1's validation MAE
DRIFT_SHARE = 0.5                   # drift warning when at least half of the sensors drift...
DRIFT_THRESHOLD = 0.5               # ...by a normalised Wasserstein distance of 0.5 or more

# Retraining rules
RETRAIN_AFTER_FAILED_WEEKS = 2      # MAE test failed this many weeks in a row
RETRAIN_COOLDOWN_WEEKS = 6          # and at least this long since the last deployment
RETRAIN_WINDOW_WEEKS = 8            # train the candidate on the 8 weeks before the trigger week
DEPLOY_MARGIN = 0.9                 # deploy only if the candidate's MAE is at least 10% lower

# Local services (override with environment variables if a port is taken)
SMTP_HOST = os.getenv("SMTP_HOST", "localhost")
SMTP_PORT = int(os.getenv("SMTP_PORT", "1025"))
MAILPIT_URL = os.getenv("MAILPIT_URL", "http://localhost:8025")
UI_URL = os.getenv("EVIDENTLY_UI_URL", "http://localhost:8000")
ALERT_TO = os.getenv("ALERT_TO", "ml-team@airlab.local")
ALERT_FROM = os.getenv("ALERT_FROM", "monitor@airlab.local")
