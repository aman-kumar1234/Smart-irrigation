"""Desktop interface for offline irrigation prediction and resumable model training."""
from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "trained_models"
STATE_FILE = OUTPUT / "training_state.json"
METRICS_FILE = OUTPUT / "model_metrics.json"
TRAINER = ROOT / "train_model.py"
MODEL_FILES = {
    "Logistic Regression": "01_logistic_regression.joblib",
    "Decision Tree": "02_decision_tree.joblib",
    "Random Forest": "03_random_forest.joblib",
    "Extra Trees": "04_extra_trees.joblib",
    "Histogram Gradient Boosting": "05_histogram_gradient_boosting.joblib",
}


class IrrigationApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Smart Irrigation Prediction")
        self.root.geometry("760x650")
        self.root.minsize(700, 600)
        self.root.configure(bg="#f3f7f5")
        self.events: queue.Queue = queue.Queue()
        self.process: subprocess.Popen | None = None
        self.training_thread: threading.Thread | None = None
        self.model_info: dict | None = None
        self.metrics: dict = {}
        self._build_ui()
        self._load_saved_model()
        self.root.after(150, self._poll_events)
        # If a run was interrupted, restart automatically and skip models with saved checkpoints.
        if self._training_is_incomplete():
            self.root.after(800, lambda: self.start_training(resume=True, automatic=True))
        elif self._training_finished_without_popup():
            self.root.after(500, self._show_saved_success)

    def _build_ui(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#f3f7f5")
        style.configure("TLabel", background="#f3f7f5", foreground="#20332b", font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 21, "bold"), foreground="#176b4d")
        style.configure("Sub.TLabel", font=("Segoe UI", 10), foreground="#53665c")
        style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=8)
        style.configure("Treeview", font=("Segoe UI", 9), rowheight=25)

        outer = ttk.Frame(self.root, padding=22)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="Smart Irrigation Prediction", style="Title.TLabel").pack(anchor="w")
        ttk.Label(outer, text="Predict pump need from local soil sensor readings. Works offline.", style="Sub.TLabel").pack(anchor="w", pady=(3, 16))

        self.status_var = tk.StringVar(value="Checking local models…")
        ttk.Label(outer, textvariable=self.status_var, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 8))
        self.progress = ttk.Progressbar(outer, mode="indeterminate", length=600)
        self.progress.pack(fill="x", pady=(0, 15))

        card = ttk.LabelFrame(outer, text="Sensor readings", padding=14)
        card.pack(fill="x", pady=(0, 12))
        self.inputs: dict[str, ttk.Entry] = {}
        fields = [("Soil moisture", "Soil Moisture", "45"), ("Soil temperature", "Temperature", "23"),
                  ("Soil humidity", " Soil Humidity", "45")]
        for row, (label, key, default) in enumerate(fields):
            ttk.Label(card, text=label + ":").grid(row=row, column=0, sticky="w", padx=(0, 16), pady=6)
            entry = ttk.Entry(card, width=22)
            entry.insert(0, default)
            entry.grid(row=row, column=1, sticky="w", pady=6)
            self.inputs[key] = entry
        ttk.Label(card, text="Dataset units/ranges: moisture 1–90, temperature 0–45, humidity 20–70.", style="Sub.TLabel").grid(row=0, column=2, rowspan=3, sticky="w", padx=18)

        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=2)
        ttk.Label(controls, text="Classifier:").pack(side="left")
        self.model_var = tk.StringVar()
        self.model_choice = ttk.Combobox(controls, textvariable=self.model_var, state="readonly", width=31)
        self.model_choice.pack(side="left", padx=8)
        self.predict_button = ttk.Button(controls, text="Predict irrigation", command=self.predict)
        self.predict_button.pack(side="left", padx=4)

        self.result_var = tk.StringVar(value="Enter the current readings, then select Predict irrigation.")
        ttk.Label(outer, textvariable=self.result_var, font=("Segoe UI", 14, "bold"), foreground="#176b4d", wraplength=700).pack(anchor="w", pady=(16, 16))

        training = ttk.LabelFrame(outer, text="Offline training", padding=12)
        training.pack(fill="x", pady=(0, 12))
        ttk.Label(training, text="Trains five classifiers and saves a checkpoint after each one. If interrupted, reopening this app resumes from the last saved model.", wraplength=690).pack(anchor="w")
        self.train_button = ttk.Button(training, text="Start / resume training", command=lambda: self.start_training(resume=True))
        self.train_button.pack(anchor="w", pady=(9, 0))

        result_frame = ttk.LabelFrame(outer, text="Saved test results", padding=10)
        result_frame.pack(fill="both", expand=True)
        columns = ("model", "accuracy", "precision", "recall", "f1")
        self.results = ttk.Treeview(result_frame, columns=columns, show="headings", height=5)
        for key, title, width in [("model", "Classifier", 245), ("accuracy", "Accuracy", 95), ("precision", "ON precision", 105), ("recall", "ON recall", 100), ("f1", "ON F1", 85)]:
            self.results.heading(key, text=title)
            self.results.column(key, width=width, anchor="w" if key == "model" else "center")
        self.results.pack(fill="both", expand=True)
        ttk.Label(outer, text="Rainfall is not used: it is missing from 97.8% of labeled rows and appears alongside unrelated crop data in the remainder.", style="Sub.TLabel", wraplength=700).pack(anchor="w", pady=(8, 0))

    def _load_saved_model(self) -> None:
        if METRICS_FILE.exists():
            try:
                self.metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.metrics = {}
        self._refresh_metrics()
        choices = []
        for name in self.metrics:
            file = OUTPUT / MODEL_FILES.get(name, "")
            if file.exists():
                choices.append(name)
        self.model_choice["values"] = choices
        if choices:
            best = max(choices, key=lambda name: self.metrics.get(name, {}).get("f1_on", 0))
            self.model_var.set(best)
            self._load_model(best)
            self.status_var.set(f"Ready offline — {len(choices)}/5 classifiers available")
        else:
            self.status_var.set("No trained model found. Start training to build the classifiers.")

    def _refresh_metrics(self) -> None:
        for item in self.results.get_children():
            self.results.delete(item)
        for name, score in self.metrics.items():
            self.results.insert("", "end", values=(name, f"{score['accuracy']:.3f}", f"{score['precision_on']:.3f}", f"{score['recall_on']:.3f}", f"{score['f1_on']:.3f}"))

    def _load_model(self, name: str) -> None:
        path = OUTPUT / MODEL_FILES.get(name, "")
        if path.exists():
            self.model_info = joblib.load(path)

    def _training_finished_without_popup(self) -> bool:
        if not STATE_FILE.exists():
            return False
        try:
            state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            return state.get("status") == "complete" and not state.get("success_popup_shown", False)
        except (OSError, json.JSONDecodeError):
            return False

    def _show_saved_success(self) -> None:
        messagebox.showinfo("Training successful", "Training completed successfully!\n\nAll five classifiers and their metrics were saved locally. Predictions now work offline.")
        try:
            state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            state["success_popup_shown"] = True
            STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
        except (OSError, json.JSONDecodeError):
            pass

    def _training_is_incomplete(self) -> bool:
        if not STATE_FILE.exists():
            return False
        try:
            state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            return state.get("status") == "training" and len(state.get("completed_models", [])) < state.get("total_models", 5)
        except (OSError, json.JSONDecodeError):
            return False

    def start_training(self, resume: bool = True, automatic: bool = False) -> None:
        if self.training_thread and self.training_thread.is_alive():
            return
        if not TRAINER.exists():
            messagebox.showerror("Training unavailable", f"Missing training file:\n{TRAINER}")
            return
        self.train_button.configure(state="disabled")
        self.progress.start(12)
        self.status_var.set("Training locally. Keep this app open; completed model checkpoints are saved after each classifier.")
        self.events.put(("log", "Resuming interrupted training…" if automatic else "Starting offline training…"))
        self.training_thread = threading.Thread(target=self._run_training, args=(resume,), daemon=True)
        self.training_thread.start()

    def _run_training(self, resume: bool) -> None:
        command = [sys.executable, str(TRAINER)]
        if not resume:
            command.append("--restart")
        self.process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.events.put(("log", line.rstrip()))
        code = self.process.wait()
        self.events.put(("finished", code))

    def _poll_events(self) -> None:
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "log":
                    self.status_var.set(value[:180])
                elif kind == "finished":
                    self.progress.stop()
                    self.train_button.configure(state="normal")
                    self._load_saved_model()
                    if value == 0:
                        self.status_var.set("All five classifiers trained and saved. Ready to predict offline.")
                        messagebox.showinfo("Training successful", "Training completed successfully!\n\nAll five classifiers and their metrics were saved locally. Predictions now work offline.")
                    else:
                        self.status_var.set("Training stopped with an error. See the training status file for details.")
                        state = {}
                        try:
                            state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            pass
                        messagebox.showerror("Training error", state.get("message", "Training failed. Check trained_models/training_state.json."))
        except queue.Empty:
            pass
        self.root.after(150, self._poll_events)

    def predict(self) -> None:
        if not self.model_info:
            messagebox.showwarning("Model not ready", "Train the models first, then make a prediction.")
            return
        try:
            values = {name: float(entry.get().strip()) for name, entry in self.inputs.items()}
            limits = {"Soil Moisture": (1, 90), "Temperature": (0, 45), " Soil Humidity": (20, 70)}
            for name, (low, high) in limits.items():
                if not low <= values[name] <= high:
                    raise ValueError(f"{name.strip()} must be between {low} and {high} for the supplied dataset.")
            row = pd.DataFrame([[values[name] for name in self.model_info["features"]]], columns=self.model_info["features"])
            model = self.model_info["model"]
            label = "IRRIGATION NEEDED" if int(model.predict(row)[0]) == 1 else "IRRIGATION NOT NEEDED"
            confidence = float(max(model.predict_proba(row)[0])) if hasattr(model, "predict_proba") else None
            suffix = f" (model confidence: {confidence:.0%})" if confidence is not None else ""
            self.result_var.set(label + suffix)
        except ValueError as error:
            messagebox.showerror("Check sensor readings", str(error))
        except Exception as error:
            messagebox.showerror("Prediction error", str(error))


if __name__ == "__main__":
    window = tk.Tk()
    app = IrrigationApp(window)
    window.mainloop()
