"""Gaussian process model of protein yield with Bayesian optimisation.

With few runs the likelihood can have more than one maximum, so the model is
fitted from several starting points and every distinct fit is reported.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from botorch.acquisition.monte_carlo import qExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.sampling import SobolQMCNormalSampler
from gpytorch.constraints import GreaterThan
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood

torch.set_default_dtype(torch.double)
torch.manual_seed(0)

DATA_FILE = Path(__file__).resolve().parent / "experimental_runs.csv"
FEATURES = ["Amplitude (%)", "Time (min)", "Solid_to_Solvent_Ratio"]
TARGET = "Yield (%)"
BOUNDS = torch.tensor([[50.0, 5.0, 15.0], [100.0, 15.0, 35.0]])


def fit_all(X, Y):
    """Fit the model from 12 starting points; best likelihood first."""
    fits = []
    for noise in (0.011, 0.05, 0.3):
        for lengthscale in (0.1, 0.3, 1.0, 3.0):
            likelihood = GaussianLikelihood(noise=torch.tensor(0.05), noise_constraint=GreaterThan(1e-2))
            model = SingleTaskGP(X, Y, likelihood=likelihood)
            kernel = getattr(model.covar_module, "base_kernel", model.covar_module)
            kernel.lengthscale = torch.full_like(kernel.lengthscale, lengthscale)
            model.likelihood.noise = noise
            mll = ExactMarginalLogLikelihood(model.likelihood, model)
            try:
                fit_gpytorch_mll(mll)
            except Exception as error:
                print("One starting point failed and was skipped:", error)
                continue
            model.train()
            with torch.no_grad():
                value = mll(model(*model.train_inputs), model.train_targets).item()
            model.eval()
            fits.append((value, model))
    if not fits:
        raise RuntimeError("The model could not be fitted from any starting point.")
    return sorted(fits, key=lambda fit: fit[0], reverse=True)


def main():
    if not DATA_FILE.exists():
        sys.exit(f"{DATA_FILE.name} was not found. The experimental data are not public. Columns needed: {FEATURES + [TARGET]}")
    data = pd.read_csv(DATA_FILE)
    X = (torch.tensor(data[FEATURES].to_numpy(float)) - BOUNDS[0]) / (BOUNDS[1] - BOUNDS[0])
    X = X.clamp(1e-6, 1 - 1e-6)
    y = torch.tensor(data[[TARGET]].to_numpy(float))
    mean, sd = y.mean(), y.std()
    Y = (y - mean) / sd

    held_out = []
    for i in range(len(X)):
        keep = torch.arange(len(X)) != i
        model = fit_all(X[keep], Y[keep])[0][1]
        with torch.no_grad():
            held_out.append((model.posterior(X[i : i + 1]).mean * sd + mean).item())
    residual = y.numpy().ravel() - np.array(held_out)
    total = y.numpy().ravel() - y.mean().item()
    print("Leave-one-out cross-validation")
    print(f"  Q2   {1 - (residual**2).sum() / (total**2).sum():.4f}")
    print(f"  RMSE {np.sqrt((residual**2).mean()):.4f}")

    sampler = SobolQMCNormalSampler(torch.Size([128]), seed=0)
    unit_cube = torch.tensor([[0.0] * 3, [1.0] * 3])
    seen = []
    print("Suggested next experiment, best fit first")
    for value, model in fit_all(X, Y):
        if any(abs(value - other) < 5e-4 for other in seen):
            continue
        seen.append(value)
        improvement = qExpectedImprovement(model, best_f=Y.max().item(), sampler=sampler)
        point, _ = optimize_acqf(improvement, unit_cube, q=1, num_restarts=10, raw_samples=50)
        with torch.no_grad():
            posterior = model.posterior(point)
        condition = (BOUNDS[0] + (BOUNDS[1] - BOUNDS[0]) * point)[0].tolist()
        predicted = (posterior.mean * sd + mean).item()
        spread = (posterior.variance.sqrt() * sd).item()
        print(f"  Log-likelihood per run {value:.4f}")
        for name, setting in zip(FEATURES, condition):
            print(f"    {name}: {setting:.2f}")
        print(f"    Predicted yield: {predicted:.2f}% (95% interval {predicted - 1.96 * spread:.2f} to {predicted + 1.96 * spread:.2f})")


if __name__ == "__main__":
    main()
