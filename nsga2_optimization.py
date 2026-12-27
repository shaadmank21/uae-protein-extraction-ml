"""Multi-objective optimisation of protein extraction with NSGA-II.

A cubic spline and ridge regression model predicts the yield. NSGA-II then looks
for conditions with a high yield, a short extraction time and a low solvent ratio.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

DATA_FILE = Path(__file__).resolve().parent / "experimental_runs.csv"
FEATURES = ["Amplitude (%)", "Time (min)", "Solid_to_Solvent_Ratio"]
TARGET = "Yield (%)"
LOWER = np.array([50.0, 5.0, 15.0])
UPPER = np.array([100.0, 15.0, 35.0])
GRID = {"spline__n_knots": [3, 4, 5, 6], "ridge__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}


def fit(X, y):
    """Choose the spline knots and ridge penalty by leave-one-out cross-validation."""
    model = Pipeline(
        [
            ("spline", SplineTransformer(degree=3, knots="uniform", include_bias=False)),
            ("scaler", StandardScaler()),
            ("ridge", Ridge()),
        ]
    )
    search = GridSearchCV(model, GRID, cv=LeaveOneOut(), scoring="neg_mean_squared_error", n_jobs=-1)
    return search.fit(X, y).best_estimator_


class Extraction(Problem):
    """Maximise yield, minimise time, minimise solvent ratio."""

    def __init__(self, model):
        super().__init__(n_var=3, n_obj=3, xl=LOWER, xu=UPPER)
        self.model = model

    def _evaluate(self, x, out, *args, **kwargs):
        out["F"] = np.column_stack([-self.model.predict(x), x[:, 1], x[:, 2]])


def show(title, point, predicted):
    print(title)
    for name, value in zip(FEATURES, point):
        print(f"  {name}: {value:.2f}")
    print(f"  Predicted yield: {predicted:.2f}%")


def main():
    if not DATA_FILE.exists():
        sys.exit(f"{DATA_FILE.name} was not found. The experimental data are not public. Columns needed: {FEATURES + [TARGET]}")
    data = pd.read_csv(DATA_FILE)
    X, y = data[FEATURES].to_numpy(float), data[TARGET].to_numpy(float)

    held_out = np.zeros(len(y))
    for train, test in LeaveOneOut().split(X):
        held_out[test] = fit(X[train], y[train]).predict(X[test])
    print("Nested leave-one-out cross-validation")
    print(f"  R2   {r2_score(y, held_out):.4f}")
    print(f"  RMSE {np.sqrt(mean_squared_error(y, held_out)):.4f}")
    print(f"  MAE  {mean_absolute_error(y, held_out):.4f}")

    algorithm = NSGA2(
        pop_size=300,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.90, eta=20),
        mutation=PM(eta=25),
        eliminate_duplicates=True,
    )
    result = minimize(Extraction(fit(X, y)), algorithm, ("n_gen", 600), seed=42)
    points, predicted = result.X, -result.F[:, 0]
    print(f"Pareto solutions: {len(points)}")

    best = predicted.argmax()
    show("Highest predicted yield", points[best], predicted[best])

    # Least time and solvent among solutions within 1% of the highest yield.
    close = np.flatnonzero(predicted >= 0.99 * predicted.max())
    cost = ((points[close, 1:] - LOWER[1:]) / (UPPER[1:] - LOWER[1:])).sum(axis=1)
    saver = close[cost.argmin()]
    show("Saves time and solvent, within 1% of the highest yield", points[saver], predicted[saver])


if __name__ == "__main__":
    main()
