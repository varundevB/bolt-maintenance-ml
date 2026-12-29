"""Generate, train and score the wind-turbine bolt maintenance demo."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HORIZON = 30
REVIEW_SLOTS = 10
TARGET = "corrective_maintenance_required_next_30d"
OUTCOME = "followup_outcome_next_30d"
JOINTS = {"Tower flange": 180, "Blade root": 210, "Yaw bearing": 240}
SCADA = ["wind_p95_ms", "vibration_ratio", "starts_30d", "high_load_hours_30d"]
NUMERIC = SCADA + [
    "asset_age_years", "last_preload_loss_pct", "scada_coverage_pct",
    "days_since_inspection",
]
IDENTITY = ["as_of", "turbine_id", "assembly_id", "joint_type"]
DATES = ["as_of", "last_inspection", "due_date"]
INPUTS = IDENTITY + DATES[1:] + NUMERIC[:-1]


def simulate(seed: int = 17) -> pd.DataFrame:
    """Create monthly point-in-time snapshots and simulated maintenance outcomes."""
    rng = np.random.default_rng(seed)
    followup_rng = np.random.default_rng(seed + 1)
    origin = pd.Timestamp("2023-01-01")
    snapshots = pd.date_range(origin, periods=36, freq="30D")
    records = []

    for turbine in range(1, 37):
        turbine_id = f"WT-{turbine:02}"
        age = rng.uniform(2, 14)
        site_offset = rng.normal(0, 0.6)
        hidden_condition = rng.normal(0, 0.45)
        conditions = {}
        for joint, interval in JOINTS.items():
            previous = origin - pd.Timedelta(days=int(rng.integers(10, interval + 160)))
            conditions[joint] = (
                previous, rng.uniform(1, 12), rng.random() < 0.045,
                rng.normal(0, 0.28),
            )

        for cycle, as_of in enumerate(snapshots):
            season = np.cos(2 * np.pi * cycle / 12)
            wind = np.clip(rng.normal(13.5 + 2.4 * season + site_offset, 2), 5, 28)
            starts = int(rng.poisson(11 + wind * 0.55))
            load = np.clip(rng.normal(2.0 * wind + 0.9 * max(wind - 11, 0)**2, 22), 0, 350)
            vibration = np.clip(rng.normal(1 + 0.020 * (wind - 12) + 0.010 * age, 0.19), 0.55, 2)
            coverage = np.clip(rng.normal(96, 7), 45, 100)
            missing_scada = coverage < 83 or rng.random() < 0.025

            for joint_index, (joint, interval) in enumerate(JOINTS.items(), start=1):
                previous, preload_loss, missing_log, joint_offset = conditions[joint]
                due = previous + pd.Timedelta(days=interval)
                days_since = (as_of - previous).days
                age_now = age + cycle * 30 / 365.25

                # Fictional outcome mechanism, with hidden factors and randomness.
                log_odds = (
                    -3.2 + 0.12 * (age_now - 7) + 0.005 * (days_since - 100)
                    + 0.13 * (preload_loss - 6) + 0.018 * (load - 55)
                    + 2.8 * (vibration - 1.1) + 0.45 * (joint == "Blade root")
                    + 0.85 * (load > 90 and preload_loss > 9)
                    + hidden_condition + joint_offset
                )
                finding = rng.random() < 1 / (1 + np.exp(-log_odds))
                severity_log_odds = (
                    0.1 + 0.22 * (preload_loss - 6) + 0.015 * (load - 55)
                    + 0.25 * joint_offset
                )
                needs_correction = finding and (
                    followup_rng.random() < 1 / (1 + np.exp(-severity_log_odds))
                )
                outcome = "No issue"
                if needs_correction:
                    outcome = "Corrective work required"
                elif finding:
                    outcome = "Monitor only"
                has_followup = cycle < len(snapshots) - 1
                records.append({
                    "as_of": as_of,
                    "turbine_id": turbine_id,
                    "assembly_id": f"{turbine_id}-{joint_index}",
                    "joint_type": joint,
                    "last_inspection": pd.NaT if missing_log else previous,
                    "due_date": pd.NaT if missing_log else due,
                    "asset_age_years": round(age_now, 2),
                    "last_preload_loss_pct": np.nan if missing_log else round(preload_loss, 2),
                    "scada_coverage_pct": round(coverage, 1),
                    "wind_p95_ms": np.nan if missing_scada else round(wind, 2),
                    "vibration_ratio": np.nan if missing_scada else round(vibration, 3),
                    "starts_30d": np.nan if missing_scada else starts,
                    "high_load_hours_30d": np.nan if missing_scada else round(load, 1),
                    OUTCOME: outcome if has_followup else None,
                    TARGET: int(needs_correction) if has_followup else np.nan,
                })

                # Only update the inspection log for future snapshots.
                if as_of >= due and rng.random() < 0.60:
                    previous = as_of + pd.Timedelta(days=int(rng.integers(1, HORIZON + 1)))
                    preload_loss = np.clip(rng.normal(5.5 + 3 * finding, 3), 0, 23)
                    conditions[joint] = previous, preload_loss, missing_log, joint_offset

    return pd.DataFrame(records).sort_values(["as_of", "assembly_id"]).reset_index(drop=True)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate forecast inputs, then derive as-of features and schedule flags."""
    missing = set(INPUTS) - set(raw)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    frame = raw.copy()
    for col in DATES:
        frame[col] = pd.to_datetime(frame[col], format="%Y-%m-%d", errors="raise")
    for col in NUMERIC[:-1]:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
        if np.isinf(frame[col]).any():
            raise ValueError(f"{col} contains an infinite value.")
    if frame.empty or frame[IDENTITY].isna().any().any():
        raise ValueError("Provide at least one row with a date, turbine, assembly and joint type.")
    if not frame["joint_type"].isin(JOINTS).all():
        raise ValueError(f"Supported joint types: {', '.join(JOINTS)}.")
    if frame.duplicated(["as_of", "assembly_id"]).any():
        raise ValueError("Each assembly can appear only once per snapshot date.")
    if (frame["last_inspection"] > frame["as_of"]).any():
        raise ValueError("A prior inspection cannot be dated after the snapshot.")
    if (frame["due_date"] < frame["last_inspection"]).any():
        raise ValueError("An inspection due date cannot precede the last inspection.")
    if (frame["last_inspection"].isna() & frame["last_preload_loss_pct"].notna()).any():
        raise ValueError("A prior preload measurement requires a last inspection date.")

    frame["days_since_inspection"] = (frame["as_of"] - frame["last_inspection"]).dt.days
    frame["days_to_due"] = (frame["due_date"] - frame["as_of"]).dt.days
    frame["schedule"] = np.select(
        [
            frame["days_to_due"] < 0,
            frame["days_to_due"] == 0,
            frame["last_inspection"].isna() | frame["due_date"].isna(),
        ],
        ["Overdue", "Due today", "Missing record"],
        default="Current",
    )
    return frame


def build_model(estimator):
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), NUMERIC),
        ("joint", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["joint_type"]),
    ])
    return make_pipeline(preprocessing, estimator)


def top_k(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        frame.sort_values([column, "assembly_id"], ascending=[False, True])
        .groupby("as_of", sort=False).head(REVIEW_SLOTS)
    )


def evaluate(frame: pd.DataFrame, score_column: str) -> dict:
    labels = frame[TARGET].astype(int)
    scores = frame[score_column]
    selected = top_k(frame, score_column)
    eligible_counts = frame.groupby("as_of")["assembly_id"].count()
    return {
        "average_precision": round(float(average_precision_score(labels, scores)), 4),
        "roc_auc": round(float(roc_auc_score(labels, scores)), 4),
        "precision_at_10": round(float(selected[TARGET].mean()), 4),
        "recall_at_10": round(float(selected[TARGET].sum() / labels.sum()), 4),
        "maintenance_cases_in_top_10": int(selected[TARGET].sum()),
        "selected_rows": len(selected),
        "snapshots": len(eligible_counts),
    }


def train(history: pd.DataFrame):
    labeled = history.dropna(subset=[TARGET]).copy()
    dates = sorted(labeled["as_of"].unique())
    validation_start, test_start = dates[20], dates[27]
    horizon = pd.Timedelta(days=HORIZON)
    training = labeled[labeled["as_of"] + horizon < validation_start]
    validation = labeled[(labeled["as_of"] >= validation_start)
                         & (labeled["as_of"] + horizon < test_start)
                         & (labeled["schedule"] == "Current")].copy()
    test_fleet = labeled[labeled["as_of"].ge(test_start)].copy()

    candidates = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(
            n_estimators=250, max_depth=7, min_samples_leaf=15, random_state=17, n_jobs=-1
        ),
    }
    models, validation_scores = {}, {}
    for name, estimator in candidates.items():
        model = build_model(estimator)
        model.fit(training, training[TARGET].astype(int))
        validation[name] = model.predict_proba(validation)[:, 1]
        models[name] = model
        validation_scores[name] = evaluate(validation, name)

    winner = max(validation_scores, key=lambda name: validation_scores[name]["average_precision"])
    model = models[winner]
    test_fleet["model_score"] = model.predict_proba(test_fleet)[:, 1]
    testing = test_fleet[test_fleet["schedule"].eq("Current")].copy()
    testing["calendar_score"] = -testing["days_to_due"]
    return model, {
        "model": winner,
        "forecast_days": HORIZON,
        "maintenance_reviews_per_snapshot": REVIEW_SLOTS,
        "training_rows": len(training),
        "validation_current_rows": len(validation),
        "test_current_rows": len(testing),
        "test_maintenance_rate": round(float(testing[TARGET].mean()), 4),
        "fleet_test": {"rows": len(test_fleet), **evaluate(test_fleet, "model_score")},
        "split": {
            name: [subset["as_of"].min().date().isoformat(), subset["as_of"].max().date().isoformat()]
            for name, subset in [("train", training), ("validation", validation), ("test", testing)]
        },
        "validation": validation_scores,
        "test": {"model": evaluate(testing, "model_score"),
                 "calendar_baseline": evaluate(testing, "calendar_score")},
    }


def score(raw: pd.DataFrame, model) -> pd.DataFrame:
    frame = prepare(raw)
    frame["maintenance_score"] = model.predict_proba(frame)[:, 1]
    current = frame["schedule"] == "Current"

    frame["action"] = frame["schedule"].map({
        "Overdue": "Schedule overdue inspection",
        "Due today": "Review due inspection",
        "Missing record": "Verify inspection record",
        "Current": "Keep scheduled inspection",
    })
    reviews = top_k(frame[current], "maintenance_score")
    frame.loc[reviews.index, "action"] = "Review for corrective maintenance"
    frame["priority"] = frame["action"].map({
        "Schedule overdue inspection": 1,
        "Review due inspection": 2,
        "Verify inspection record": 3,
        "Review for corrective maintenance": 4,
        "Keep scheduled inspection": 5,
    })
    return frame.sort_values(
        ["as_of", "priority", "maintenance_score", "days_to_due", "assembly_id"],
        ascending=[True, True, False, True, True],
    )[INPUTS + ["schedule", "days_to_due", "maintenance_score", "action"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Rebuild the synthetic data, model and dashboard")
    demo.add_argument("--out", type=Path, default=Path("demo"))
    predict = commands.add_parser("score", help="Rank rows from a snapshot CSV")
    predict.add_argument("snapshot", type=Path)
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "score":
        model = joblib.load(args.model)
        score(pd.read_csv(args.snapshot, dtype={"turbine_id": str, "assembly_id": str}), model).to_csv(
            args.out, index=False, float_format="%.6f"
        )
        return

    from dashboard import render_dashboard

    args.out.mkdir(parents=True, exist_ok=True)
    raw = simulate()
    history = raw[raw[TARGET].notna()]
    latest = raw[raw[TARGET].isna()].drop(columns=[TARGET, OUTCOME])
    model, metrics = train(prepare(history))
    queue = score(latest, model)
    history.to_csv(args.out / "synthetic_history.csv", index=False)
    latest.to_csv(args.out / "snapshot.csv", index=False)
    queue.to_csv(args.out / "maintenance_queue.csv", index=False, float_format="%.6f")
    joblib.dump(model, args.out / "bolt_model.joblib", compress=3)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (args.out / "bolt_maintenance_dashboard.html").write_text(
        render_dashboard(queue, metrics), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
