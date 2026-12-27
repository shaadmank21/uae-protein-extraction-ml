"""Neural network model of protein yield, tested by nested leave-one-out cross-validation.

Small networks are compared inside each training fold, so the held-out run never
influences the choice of network. The final ensemble is then searched with
differential evolution for the best extraction condition.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import differential_evolution
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler

DATA_FILE = Path(__file__).resolve().parent / "experimental_runs.csv"
FEATURES = ["Amplitude (%)", "Time (min)", "Solid_to_Solvent_Ratio"]
TARGET = "Yield (%)"
BOUNDS = [(50, 100), (5, 15), (15, 35)]
SEEDS = [2026, 7, 42, 123, 1001]
GRID = [
    (neurons, activation, alpha)
    for neurons in (2, 3, 4, 5)
    for activation in ("tanh", "logistic", "relu")
    for alpha in (1e-3, 1e-2, 1e-1, 1.0)
]


def fit(X, y, params, seed):
    """Scale with the training data only, then fit one small network."""
    neurons, activation, alpha = params
    x_scaler = MinMaxScaler((-1, 1)).fit(X)
    y_scaler = MinMaxScaler((-1, 1)).fit(y.reshape(-1, 1))
    network = MLPRegressor(hidden_layer_sizes=(neurons,), activation=activation, alpha=alpha, solver="lbfgs", max_iter=5000, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        network.fit(x_scaler.transform(X), y_scaler.transform(y.reshape(-1, 1)).ravel())
    return network, x_scaler, y_scaler


def predict(model, X):
    network, x_scaler, y_scaler = model
    return y_scaler.inverse_transform(network.predict(x_scaler.transform(X)).reshape(-1, 1)).ravel()


def score(X, y, params):
    """Mean and spread of the leave-one-out RMSE over all random starts."""
    errors = []
    for seed in SEEDS:
        predicted = [predict(fit(X[a], y[a], params, seed), X[b])[0] for a, b in LeaveOneOut().split(X)]
        errors.append(np.sqrt(mean_squared_error(y, predicted)))
    return np.mean(errors), np.std(errors, ddof=1)


def select(X, y):
    """Network settings with the lowest inner cross-validation error."""
    scores = Parallel(n_jobs=-1)(delayed(score)(X, y, params) for params in GRID)
    return GRID[min(range(len(GRID)), key=lambda i: scores[i])]


def main():
    if not DATA_FILE.exists():
        sys.exit(f"{DATA_FILE.name} was not found. The experimental data are not public. Columns needed: {FEATURES + [TARGET]}")
    data = pd.read_csv(DATA_FILE)
    X, y = data[FEATURES].to_numpy(float), data[TARGET].to_numpy(float)

    held_out = np.zeros(len(y))
    for train, test in LeaveOneOut().split(X):
        params = select(X[train], y[train])
        held_out[test] = np.mean([predict(fit(X[train], y[train], params, seed), X[test])[0] for seed in SEEDS])
    print("Nested leave-one-out cross-validation")
    print(f"  R2   {r2_score(y, held_out):.4f}")
    print(f"  RMSE {np.sqrt(mean_squared_error(y, held_out)):.4f}")
    print(f"  MAE  {mean_absolute_error(y, held_out):.4f}")

    params = select(X, y)
    ensemble = [fit(X, y, params, seed) for seed in SEEDS]

    def negative_yield(point):
        return -np.mean([predict(model, point.reshape(1, -1))[0] for model in ensemble])

    best = differential_evolution(negative_yield, BOUNDS, seed=2026, maxiter=300, popsize=15, tol=1e-8, polish=True)
    print(f"Final network (neurons, activation, alpha): {params}")
    print("Suggested condition")
    for name, value in zip(FEATURES, best.x):
        print(f"  {name}: {value:.2f}")
    print(f"  Predicted yield: {-best.fun:.2f}%")


if __name__ == "__main__":
    main()
