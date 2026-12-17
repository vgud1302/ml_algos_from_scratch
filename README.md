# ML Algorithms from Scratch

Core ML algorithms written in NumPy, each benchmarked against
scikit-learn (PyTorch for neural networks).

## Goals

- Understand the mathematics behind each algorithm by implementing it directly.
- Write clean, vectorized code.
- Validate each implementation against a trusted library on the same data split.

## Algorithms

| # | Algorithm | Dataset | Benchmark | Test score (scratch / library) |
|---|---|---|---|---|
| 1 | [Linear Regression](01_linear_regression/) | California Housing | scikit-learn | R²: 0.5757 / 0.5758 |
| 2 | [Logistic Regression](02_logistic_regression/) | student_pass.csv | scikit-learn | F1: 0.8038 / 0.8038 |
## Repository structure

```
ml_algos_from_scratch/
├── 01_linear_regression/
│   ├── linear_reg_scratch.py   # implementation
│   ├── compare.ipynb           # benchmark and plots
│   ├── images/                 # saved figures
│   └── README.md               # method, results and findings
├── 02_logistic_regression/
│   ├── logit_reg_scratch.py    # implementation
│   ├── compare.ipynb           # benchmark and plots
│   ├── student_pass.csv        # synthetic dataset
│   ├── images/                 # saved figures
│   └── README.md               # method, results and findings
├── requirements.txt
├── .gitignore
└── README.md
```

Each algorithm has its own folder with an implementation, a comparison notebook and a write-up.

## Getting started

```bash
git clone https://github.com/vgud1302/ml_algos_from_scratch.git
cd ml_algos_from_scratch
pip install -r requirements.txt
jupyter notebook 01_linear_regression/compare.ipynb
```