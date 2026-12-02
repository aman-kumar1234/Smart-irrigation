"""Train and checkpoint five irrigation classifiers using local sensor data."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "iotsensordata.csv"
OUTPUT = ROOT / "trained_models"
STATE_FILE = OUTPUT / "training_state.json"
METRICS_FILE = OUTPUT / "model_metrics.json"
FEATURES = ["Soil Moisture", "Temperature", " Soil Humidity"]
TARGET = "Status"
SEED = 42
MODEL_FILES = {
    "Logistic Regression": "01_logistic_regression.joblib",
    "Decision Tree": "02_decision_tree.joblib",
    "Random Forest": "03_random_forest.joblib",
    "Extra Trees": "04_extra_trees.joblib",
    "Histogram Gradient Boosting": "05_histogram_gradient_boosting.joblib",
}


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp", prefix="write_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def notify(message: str) -> None:
    print(message, flush=True)


def load_training_data() -> tuple[pd.DataFrame, pd.Series]:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Training data not found: {DATA_FILE}")
    frame = pd.read_csv(DATA_FILE)
    missing = [column for column in FEATURES + [TARGET] if column not in frame.columns]
    if missing:
        raise ValueError(f"The dataset is missing required columns: {missing}")
    selected = frame[FEATURES + [TARGET]].copy()
    for column in FEATURES:
        selected[column] = pd.to_numeric(selected[column], errors="coerce")
    selected[TARGET] = selected[TARGET].astype("string").str.strip().str.upper()
    selected = selected.dropna(subset=FEATURES + [TARGET])
    selected = selected[selected[TARGET].isin(["ON", "OFF"])]
    if selected[TARGET].nunique() != 2:
        raise ValueError("The Status target must contain both ON and OFF classes.")
    return selected[FEATURES], selected[TARGET].map({"OFF": 0, "ON": 1}).astype("int8")


def build_models() -> dict:
    # Scaling is used consistently. It is essential for the linear models and harmless for trees.
    return {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]),
        "Decision Tree": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", DecisionTreeClassifier(max_depth=18, min_samples_leaf=4, class_weight="balanced", random_state=SEED)),
        ]),
        "Random Forest": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", RandomForestClassifier(n_estimators=120, max_depth=20, min_samples_leaf=2,
                                                   class_weight="balanced", n_jobs=-1, random_state=SEED)),
        ]),
        "Extra Trees": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", ExtraTreesClassifier(n_estimators=120, max_depth=20, min_samples_leaf=2,
                                                  class_weight="balanced", n_jobs=-1, random_state=SEED)),
        ]),
        "Histogram Gradient Boosting": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=31,
                                                            l2_regularization=1.0, random_state=SEED)),
        ]),
    }


def train(resume: bool = True) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    x, y = load_training_data()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=SEED, stratify=y
    )
    models = build_models()
    saved_metrics: dict = {}
    if resume and METRICS_FILE.exists():
        try:
            saved_metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            saved_metrics = {}
    completed: list[str] = []
    for name in models:
        model_path = OUTPUT / MODEL_FILES[name]
        if resume and model_path.exists() and name in saved_metrics:
            completed.append(name)
    state = {
        "status": "training", "started_at": datetime.now(timezone.utc).isoformat(),
        "rows_used": int(len(x)), "train_rows": int(len(x_train)), "test_rows": int(len(x_test)),
        "features": FEATURES, "completed_models": completed,
        "total_models": len(models), "message": "Resuming saved checkpoints" if completed else "Training started",
    }
    atomic_json(STATE_FILE, state)
    notify(f"Loaded {len(x):,} labeled rows; {len(x_train):,} train / {len(x_test):,} test.")
    notify("Features: " + ", ".join(FEATURES))

    for index, (name, model) in enumerate(models.items(), start=1):
        model_path = OUTPUT / MODEL_FILES[name]
        if name in completed:
            notify(f"[{index}/{len(models)}] Keeping saved checkpoint: {name}")
            continue
        notify(f"[{index}/{len(models)}] Training {name}...")
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        report = classification_report(y_test, prediction, labels=[0, 1], target_names=["OFF", "ON"], output_dict=True, zero_division=0)
        joblib.dump({"model": model, "features": FEATURES, "target_labels": {0: "OFF", 1: "ON"}, "model_name": name}, model_path)
        saved_metrics[name] = {
            "accuracy": float(accuracy_score(y_test, prediction)),
            "precision_on": float(precision_score(y_test, prediction, pos_label=1, zero_division=0)),
            "recall_on": float(recall_score(y_test, prediction, pos_label=1, zero_division=0)),
            "f1_on": float(f1_score(y_test, prediction, pos_label=1, zero_division=0)),
            "classification_report": report,
        }
        atomic_json(METRICS_FILE, saved_metrics)
        completed.append(name)
        state.update({"completed_models": completed, "message": f"Saved {name}"})
        atomic_json(STATE_FILE, state)
        notify(f"Saved checkpoint for {name} to {model_path.name}; test accuracy {saved_metrics[name]['accuracy']:.3f}.")

    best = max(saved_metrics, key=lambda model_name: saved_metrics[model_name]["f1_on"])
    state.update({"status": "complete", "completed_at": datetime.now(timezone.utc).isoformat(),
                  "completed_models": list(models), "best_model": best,
                  "best_f1_on": saved_metrics[best]["f1_on"], "message": "All five classifiers trained successfully."})
    atomic_json(STATE_FILE, state)
    notify(f"TRAINING_COMPLETE best={best} f1_on={saved_metrics[best]['f1_on']:.3f}")


if __name__ == "__main__":
    try:
        train(resume="--restart" not in sys.argv)
    except Exception as error:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        state = {"status": "error", "message": str(error), "traceback": traceback.format_exc(),
                 "updated_at": datetime.now(timezone.utc).isoformat()}
        atomic_json(STATE_FILE, state)
        notify("TRAINING_ERROR " + str(error))
        raise
