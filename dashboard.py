"""Render a self-contained HTML copy of the maintenance queue and evaluation."""
import json
from pathlib import Path


def render_dashboard(queue, metrics: dict) -> str:
    fields = [
        "as_of", "assembly_id", "turbine_id", "joint_type", "last_inspection", "due_date",
        "schedule", "maintenance_score", "action", "vibration_ratio", "scada_coverage_pct",
        "last_preload_loss_pct", "high_load_hours_30d",
    ]
    rows = json.loads(queue[fields].to_json(orient="records", date_format="iso"))
    payload = json.dumps({"queue": rows, "metrics": metrics}, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("dashboard_template.html").read_text(encoding="utf-8")
    return template.replace("__PAYLOAD__", payload)
