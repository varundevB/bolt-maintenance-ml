# Predictive maintenance for wind-turbine bolt assemblies

The model predicts whether a bolt assembly will **require corrective maintenance in the next 30 days**. The project covers tower flanges, blade roots and yaw bearings on 36 simulated turbines. Each row represents one assembly on one snapshot date.

## Try the demo

[Open the live dashboard](https://varundevb.github.io/bolt-maintenance-ml/) or open **demo/bolt_maintenance_dashboard.html** in a browser for offline use. Filter the queue by assembly, joint type or action. Click an assembly ID to inspect its available signals. The sample queue covers 108 assemblies.

To reproduce the model and dashboard with Python 3.10–3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python maintenance.py demo --out demo
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Score an edited copy of the snapshot with the bundled model:

```bash
python maintenance.py score demo/snapshot.csv --model demo/bolt_model.joblib --out maintenance_queue.csv
```

The scorer expects the same column names as **demo/snapshot.csv**. Keep input to one row per assembly per snapshot date. Use ISO dates in YYYY-MM-DD format and blank cells for unknown values. Load only model files you trust. Use the pinned dependency versions with the bundled model.

## What the model predicts

The training target is `corrective_maintenance_required_next_30d`. A row is positive when a simulated follow-up confirms a condition requiring corrective work, such as a prior loss of preload that warrants intervention or bolt damage that warrants replacement. A completed follow-up with no issue or a condition that only needs monitoring is labeled zero. The synthetic training file records all three outcomes. In field data, an assembly without a recorded follow-up may have an unknown outcome.

| Input | Examples | What it represents |
|---|---|---|
| Turbine SCADA summaries | Wind-speed 95th percentile, starts, high-load hours and vibration relative to turbine baseline over the prior 30 days | Operating conditions shared by the assemblies on a turbine |
| Inspection and asset records | Assembly type, age, time since last inspection and prior recorded preload loss | Prior observations and equipment context |
| Inspection schedule | Next scheduled due date and last recorded inspection | Overdue, due today or missing-record status |

The model gives each assembly a ranking score. The planner also sees overdue inspections, inspections due today and incomplete records at the top of the queue. Up to ten additional assemblies that are current on inspections are flagged for maintenance review to illustrate a fixed review budget. Scheduled inspections stay on the calendar.

The fitted preprocessing pipeline imputes numeric gaps using the training medians and adds missingness indicators. The model uses only information available on the snapshot date. Logistic regression and a random forest were compared using average precision on later validation snapshots. Logistic regression scored highest. Each split begins after the prior split's last 30-day label window closes. The final unlabeled snapshot is scored separately. The time splits contain the same simulated turbines.

## Held-out results

Eight later synthetic snapshots yielded 691 observations current on inspections, including 26 that required corrective maintenance in the next 30 days. Both methods ranked the same assemblies using ten review slots per snapshot.

| Metric | Logistic regression | Nearest due date |
|---|---:|---:|
| Average precision | 0.312 | 0.044 |
| Precision among the top 10 per snapshot | 20.0% | 2.5% |
| Corrective-maintenance cases surfaced in 80 review slots | 16 | 2 |
| Recall among current assemblies | 61.5% | 7.7% |

Average precision summarizes the precision–recall curve. The model also achieved 0.332 average precision across all 864 held-out observations including schedule exceptions. The simulated results illustrate the workflow. A field pilot needs matched SCADA histories, assembly IDs and technician-confirmed maintenance outcomes, plus validation across farms. Sampling some lower-scoring assemblies can help estimate how many cases a model-based queue would miss.

The simulation uses fictional intervals and a seeded outcome generator. The displayed scores rank candidates and have not been calibrated for field use. Actual inspection intervals and corrective actions follow the applicable maintenance procedures.

## Interview walkthrough

> I built a model that predicts which wind-turbine bolt assemblies will need corrective maintenance in the next 30 days. I combined recent turbine SCADA data with the inspection history of each assembly. I defined a positive training case as a technician-confirmed issue requiring corrective work. If the technician only recommended monitoring, that was a negative case.
>
> I compared logistic regression and a random forest using a time-based split. In the synthetic test fleet, logistic regression surfaced 16 corrective-maintenance cases in 80 review slots. Ranking by the next scheduled inspection date surfaced two. In a field pilot I’d link work orders and technician findings to assembly IDs, then test the model on new data and assess how many high-priority cases it misses.

## Included files

| Path | Purpose |
|---|---|
| `maintenance.py` | Synthetic data generation, time-based training, evaluation and CSV scoring |
| `dashboard.py`, `dashboard_template.html` | Offline dashboard generation |
| `demo/synthetic_history.csv.gz`, `demo/snapshot.csv` | Compressed labeled historical data and an unlabeled scoring example |
| `demo/bolt_model.joblib` | Fitted scikit-learn pipeline |
| `demo/maintenance_queue.csv`, `demo/metrics.json` | Maintenance scores, queue and held-out evaluation |
| `demo/bolt_maintenance_dashboard.html` | Interactive demo |

[EPRI — Integrated Life Management of Wind Turbine Bolts](https://www.sandia.gov/app/uploads/sites/273/2024/10/SANDIA-Haus-bolts-COMPRESS-1.pdf)
