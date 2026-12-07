"""Alert emails, sent with smtplib to the local Mailpit server.

Alerts are edge-triggered: an email goes out when a test starts failing, not
for every week it keeps failing, so a long incident produces one MAE alert.
Each retraining decision (deployed or rejected) also sends one email.
"""
import smtplib
import socket
from email.message import EmailMessage

from airlab import config


class AlertDeliveryError(RuntimeError):
    pass


def check_smtp():
    """Fail early, before any batch is processed, if Mailpit is not reachable."""
    try:
        with socket.create_connection((config.SMTP_HOST, config.SMTP_PORT), timeout=3):
            pass
    except OSError as e:
        raise AlertDeliveryError(
            f"Cannot reach the mail server at {config.SMTP_HOST}:{config.SMTP_PORT} ({e}). "
            "Start Mailpit with `docker compose up -d`, or run with --no-email."
        ) from e


def send(subject, body, alert_type, week):
    msg = EmailMessage()
    msg["From"] = config.ALERT_FROM
    msg["To"] = config.ALERT_TO
    msg["Subject"] = f"[airlab] {subject}"
    msg["X-Alert-Type"] = alert_type
    msg["X-Batch-Week"] = str(week)
    msg.set_content(body)
    try:
        with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=5) as smtp:
            smtp.send_message(msg)
    except OSError as e:
        raise AlertDeliveryError(f"Sending '{subject}' failed: {e}") from e


class AlertState:
    """Remembers which tests failed last week, to send only on a new failure."""

    def __init__(self):
        self.failing = {"mae": False, "drift": False}

    def newly_failing(self, name, failed_now):
        new = failed_now and not self.failing[name]
        self.failing[name] = failed_now
        return new


def batch_body(result, registry, report_path):
    lines = [
        f"Week {result['week']} starting {result['batch_start']}",
        f"Live model: v{result['model_version']}",
        "",
        f"MAE (live model): {result['mae']:.1f}   limit {registry['mae_limit']:.1f}   test {result['mae_test']}",
        f"MAE if v1 had never been replaced: {result['mae_frozen_v1']:.1f}",
        f"Sensors drifting: {result['drifted_sensors']} of {len(config.SENSORS)} "
        f"(share {result['drift_share']:.2f}, warning at {config.DRIFT_SHARE})   test {result['drift_test']}",
        f"Drifting sensors: {', '.join(result['drifted_columns']) or 'none'}",
        f"Rows: {result['rows_total']} in the batch, {result['rows_scored']} with all sensors and a measured NOx",
        "",
        f"Report: {report_path}",
        f"Evidently UI: {config.UI_URL}",
    ]
    return "\n".join(lines)
