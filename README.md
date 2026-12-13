# ML Algorithms from Scratch

Core machine learning algorithms implemented from scratch in NumPy and benchmarked against scikit-learn and PyTorch.

## Goals

- Understand the mathematics behind each algorithm by implementing it directly.
- Write clean, vectorized code.
- Validate each implementation against a trusted library on the same data split.

## Algorithms

| # | Algorithm | Dataset | Benchmark | Test R² (scratch / library) |
|---|---|---|---|---|
| 1 | [Linear Regression](01_linear_regression/) | California Housing | scikit-learn | 0.5757 / 0.5758 |

## Repository structure

```
ml_algos_from_scratch/
├── 01_linear_regression/
│   ├── linear_reg_scratch.py   # implementation
│   ├── compare.ipynb           # benchmark and plots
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