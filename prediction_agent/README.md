# Prediction Agent: Linear Regression (fill-level forecast)

Part of the Smart Waste Collection multi-agent system (Project 16, Data Mining).
Author of the regression part: Hadil LAOUFI.

## Role
The regression model forecasts the fill level of a bin **10 minutes ahead** and
estimates the **time remaining before the 85 % collection threshold**.
Its output (collection signal) is used by the Decision Agent.

## Data
- File: `digital_twin_time_series_dataset.csv` (Kaggle: *Smart Waste IoT & Computer Vision Dataset*, user `ajithdari`).
- 1,216 records: 304 bins x 4 measurements, every 10 minutes from 08:00 to 08:30 (1 Jan 2026). **The data are simulated.**
- 133 bins fill up (about 5 -> 25 -> 48 -> 68 %); 171 bins are already full (about 89 %) and stay constant.
- Only the **133 filling bins** are used for training.

## Model
- scikit-learn `LinearRegression`.
- Features: `minutes` (time elapsed since the first measurement) and `niveau_initial` (fill level at the first measurement).
- Target: `fill_level`.
- Final coefficients: intercept ~ -0.3, `minutes` ~ **2.12**, `niveau_initial` ~ 1.00,
  so `fill_level ~ niveau_initial + 2.12 x minutes` (about 2.12 points per minute).
- 10-minute forecast: model evaluated at `minutes + 10`, clipped to [0, 100]; the signal is "collect" if the forecast is >= 85 %.
- Time remaining: `(85 - current_fill) / 2.12` minutes (0 if already >= 85 %).

## Results (simulated data)
| Protocol | Test size | MAE | RMSE | R2 |
|---|---|---|---|---|
| Temporal split (train 08:00-08:20, test 08:30) | 133 rows | 1.000 | 1.000 | -0.698 |
| Split by bins (80/20, seed 42) | 27 bins (108 rows) | 0.600 | 0.671 | 0.9992 |

The R2 of the temporal split is negative because all bins have almost the same level at 08:30
(very small variance), not because the error is large (about 1 point).

## Files
- `regression_lineaire (3).ipynb`: preparation, training, evaluation and export of the model.
- `models/modele_regression_lineaire.pkl`: saved final model (joblib), the one loaded by `prediction_agent.py`.
- `modele_regression_lineaire.pkl` (this folder): copy of the same model exported from the notebook.
- `prediction_agent.py`: `PredictionAgent` class that loads the model and returns the forecast and signals.
- `tests/test_prediction.py`: example run.

## Usage
```python
import joblib, pandas as pd

model = joblib.load("prediction_agent/models/modele_regression_lineaire.pkl")
X = pd.DataFrame([{"minutes": 0, "niveau_initial": 50.0}])
print(model.predict(X))            # fill level at t = 0

# forecast 10 minutes ahead
X10 = pd.DataFrame([{"minutes": 10, "niveau_initial": 50.0}])
print(min(100, max(0, model.predict(X10)[0])))   # about 70.9 %
```

## Limitations
- Simulated data, 30 minutes only, 4 measurements per bin: the results do not show accuracy on real bins.
- Observed levels reach about 68 %, so the estimate up to 85 % is an extrapolation.
- A linear model cannot represent sudden changes in waste deposition.
- The 171 bins that are already full were excluded from training.
- Seed 42 is used for the split by bins.

