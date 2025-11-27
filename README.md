# SVM Primal and Dual Formulations – Comparative Implementation

This repository contains a lab/project comparing the training of Support Vector Machines (SVM) using both the **primal** and **dual** optimization formulations with quadratic programming solvers (via AMPL + supported solvers such as CPLEX, Gurobi, or MOSEK).

Two formulations are implemented and benchmarked:
- `run_primal_ampl.py` → Solves the primal SVM problem
- `run_dual_ampl.py`   → Solves the classical dual SVM problem

## Datasets Used

| Dataset                    | # Samples | # Features | Source                               | Generation command                              |
|----------------------------|-----------|------------|--------------------------------------|-------------------------------------------------|
| `data1000.dat`             | 1 000     | 4         | Synthetic (uniform hypercube)        | `gensvmdat data1000.dat 1000 2023723190`           |
| `breast_cancer.dat`        | 569       | 30         | Scikit-learn `load_breast_cancer`    | `sklearn_to_dat.py` after loading with sklearn  |

Both datasets are converted to the exact `.dat` format expected by the AMPL models.

## How to Run the SVM Experiments

```bash
# Primal formulation
python .\run_primal_ampl.py

# Dual formulation
python .\run_dual_ampl.py
```

## Requirements

- Python 3.8+
- AMPL with a working `ampl` executable in your PATH
- A supported QP solver CPLEX
- Python packages:
  ```bash
  pip install amplpy scikit-learn numpy matplotlib
  ```

AMPL + amplpy Setup Guide: Follow the official [AMPL Python API documentation](https://dev.ampl.com/ampl/python/index.html) for detailed installation and activation steps.