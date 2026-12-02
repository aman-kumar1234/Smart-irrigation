# Smart Irrigation Prediction — project and build guide

## What this project does

This is an offline, desktop machine-learning project. It learns from the labeled `iotsensordata.csv` file and compares five classifiers to predict whether its `Status` label is `ON` (irrigation needed) or `OFF` (irrigation not needed). The app accepts soil moisture, soil temperature, and soil humidity readings. It also reports each model's held-out test metrics.

## Dataset inspection and feature choice

Three data files were present and inspected:

| File | Contents | How it is used |
|---|---|---|
| `iotsensordata.csv` | 100,000 rows; `Status` has 53,650 `ON` and 46,350 `OFF` labels. Soil moisture, temperature, soil humidity, and time are populated for all rows. | Training and testing. Only the three sensor readings are used as model inputs. `Status` is the target. |
| `Edge_IoT_Predictive_Irrigation_Dataset.xlsx` | 960 half-hour rows; temperature, humidity, soil moisture, light, and pump status. Pump status has 932 zeros and 28 ones. | Inspected, but excluded from training: its pump-on class is too rare and this file does not contain rainfall. |
| `livesensor_log1.csv` | 305 live/prediction records, many inference and model diagnostic columns. `gt_needed` is empty in all 305 records. | Inspected, but excluded from supervised training because it has no ground-truth labels. Predictions such as `snn_pred_label` are not ground truth. |

The big CSV's `rainfall` field is populated for only 2,200 of 100,000 rows (97.8% missing), while `N`, `P`, `K`, and `ph` are also mostly absent. Those rainfall readings sit in a small mixed-data segment, so their relationship to the irrigation labels cannot be safely assumed. Rainfall is therefore deliberately excluded from training and from the app input. Do not treat this model as a four-feature model. To include rainfall properly, collect or provide labeled examples where moisture, temperature, humidity, rainfall, and irrigation-needed status all describe the same reading.

The source `Status` label is taken as the dataset's irrigation/pump state: `ON` → needed (1); `OFF` → not needed (0). Verify this interpretation against the original dataset documentation or the sensor owner before using predictions to operate real equipment. These predictions are educational decision support, not direct pump control.

## Algorithms (the five classifiers)

Each classifier gets the same 80% training / 20% test split. The split is stratified, so both `ON` and `OFF` occur in each part. The random seed is fixed at 42 so the comparison is repeatable.

1. **Logistic Regression** — a linear probability-based classifier and a useful baseline.
2. **Decision Tree** — learns a sequence of sensor-value thresholds.
3. **Random Forest** — averages many decision trees to reduce the effect of any one tree.
4. **Extra Trees** — a randomized tree ensemble that offers a second tree-based comparison.
5. **Histogram Gradient Boosting** — builds successive trees that correct earlier classification errors.

The feature scaler is fitted inside each model pipeline on the training split only. The held-out test split is used for final comparison. The app picks the model with the highest test F1 for the `ON` class on first launch; you can select any available classifier.

### Results from the completed run

This run used 100,000 rows: 80,000 for training and 20,000 for held-out evaluation. ON precision, recall, and F1 focus on irrigation-needed cases.

| Classifier | Accuracy | ON precision | ON recall | ON F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.690 | 0.722 | 0.687 | 0.704 |
| Decision Tree | 0.697 | 0.722 | 0.707 | 0.714 |
| Random Forest | 0.735 | 0.745 | 0.770 | 0.757 |
| Extra Trees | 0.739 | 0.749 | 0.772 | 0.760 |
| Histogram Gradient Boosting | 0.746 | 0.750 | 0.789 | 0.769 |

## Files and tools

- `iotsensordata.csv`, `Edge_IoT_Predictive_Irrigation_Dataset.xlsx`, `livesensor_log1.csv` — supplied datasets.
- `train_model.py` — reads and validates the primary CSV, makes the split, trains classifiers, scores them, and saves each finished classifier before starting the next one.
- `app.py` — Tkinter desktop interface for training, showing metrics, and predicting from manually entered readings.
- `START_SMART_IRRIGATION.bat` — Windows double-click launcher.
- `requirements.txt` — Python package list: pandas (table reading), scikit-learn (models and metrics), and joblib (saving/loading models). Tkinter is included with most standard Windows Python installations.
- `trained_models/` — created automatically; holds `.joblib` models and JSON metrics/progress.

## Build and run, step by step

1. Keep the three supplied datasets and project files together in this folder.
2. Install Python 3.10 or newer. Install packages once while internet is available with `python -m pip install -r requirements.txt`. After installation, training and prediction require no internet.
3. Double-click `START_SMART_IRRIGATION.bat`, or run `python app.py` in this folder.
4. Choose **Start / resume training**. The app invokes `train_model.py` locally. No download or internet connection is used by the training code.
5. Wait while the five classifiers train in order. Every completed classifier is written to `trained_models/` along with its metrics. When all five finish, the app shows a **Training successful** popup.
6. If the app or computer stops during training, open the app again. It detects the in-progress state and automatically resumes, skipping any model with a saved checkpoint and metrics. You can also press **Start / resume training** manually.
7. Once training finishes, select a classifier, enter soil moisture, soil temperature, and soil humidity, and press **Predict irrigation**. The prediction and available probability/confidence are shown in the app.
8. Open `trained_models/model_metrics.json` for the complete classification reports and `trained_models/training_state.json` for row counts, state, timestamps, and best-model summary.

The app can make predictions offline after training because it loads the locally saved model. Dependencies must already be installed before going offline.

## What “resume” means

The project checkpoints at the end of each classifier. If shutdown happens while one classifier is fitting, that unfinished classifier will run again after restart; previously completed classifiers are retained. This makes a long run recoverable without pretending scikit-learn can serialize the middle of a normal `.fit()` call. Model and metrics files are local.

## Interpreting evaluation

- **Accuracy** is the fraction of correct predictions across both classes.
- **ON precision** is the fraction of predicted irrigation-needed cases that are `ON` in the held-out labels.
- **ON recall** is the fraction of actual `ON` examples the model catches.
- **ON F1** balances ON precision and recall. The app's initial model choice uses this score.

Metrics come from one randomized held-out split of this supplied dataset. They do not prove performance on other farms, seasons, sensor types, or thresholds. The source labels may reflect the original dataset's pump logic rather than independently measured agronomic need. Collect local verified labels and validate on a later time period before using the model for operational decisions.

## Restart training from scratch

To discard existing checkpoints, close the app, remove the `trained_models` folder, and reopen the app. Alternatively run `python train_model.py --restart`; this refits each classifier and overwrites its checkpoint.
