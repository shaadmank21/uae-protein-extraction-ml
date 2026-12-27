# UAE protein extraction ML

Machine learning models for ultrasound-assisted extraction (UAE) of protein from sweet potato leaves.

**Question:** which ultrasound amplitude, extraction time and sample-to-solvent ratio give the highest protein yield, when only 17 experiments are available?

## Data

The 17 experimental runs are **not public**. The scripts read them from a private file, `experimental_runs.csv`, which is not in this repository.

- **Inputs:** amplitude (50 to 100%), time (5 to 15 min), sample/solvent ratio (1:15 to 1:35)
- **Output:** protein extraction yield (%)

## Models

| Script | Method | How it is tested |
|---|---|---|
| `ann_model.py` | Neural network with five random starts, then differential evolution to search for the best condition | Nested leave-one-out cross-validation |
| `gp_bayesian_optimization.py` | Gaussian process with Bayesian optimisation to suggest the next experiment | Leave-one-out cross-validation |
| `nsga2_optimization.py` | Spline and ridge regression model with NSGA-II, balancing yield, time and solvent use | Nested leave-one-out cross-validation |

The package versions are in `requirements.txt`.

## Limits

The dataset is small, so every prediction is an estimate and needs to be confirmed by experiment.

## Use of this code

© 2026 Md Shadman Khan. All rights reserved. Please contact me before using this code or requesting the data.
