# Linear Regression from Scratch

Linear regression written in NumPy with batch gradient descent, matching scikit-learn on the California Housing dataset (R² 0.5757 vs 0.5758).

## Results

80/20 train-test split, `random_state=42`

| Model | RMSE | R² |
|---|---|---|
| From scratch (lr=0.1, 1000 epochs) | 0.7457 | 0.5757 |
| scikit-learn `LinearRegression` | 0.7456 | 0.5758 |

RMSE is in units of \$100,000.

<p align="center">
  <img src="images/loss_curve.png" alt="Loss curve" width="600">
</p>

## Learning rate vs epochs

The learning rate sets the step size and the number of epochs sets how many steps are taken, so a smaller learning rate needs proportionally more epochs. Runs that stop too early have not reached the minimum yet and score lower.

The loss is convex, so gradient descent converges to the same least-squares solution for any stable learning rate, given enough epochs. A smaller rate just takes longer. Beating this score needs better features or a different model.

## Dataset

California Housing, loaded with `fetch_california_housing`: 20,640 samples and 8 numeric features. The target is the median house value.

## Using the model

```python
from linear_reg_scratch import LinearRegression_scratch

model = LinearRegression_scratch(lr=0.1, epochs=1000)
model.fit(X_train_scaled, y_train)    # scale features first
y_pred = model.predict(X_test_scaled)
```

## How to run

```bash
git clone https://github.com/vgud1302/ml_algos_from_scratch.git
cd ml_algos_from_scratch
pip install -r requirements.txt
jupyter notebook 01_linear_regression/compare.ipynb
```

## Theory

### Model

Each prediction is a weighted sum of the features plus a bias:

$$\hat{y}_i = w_1 x_{i1} + w_2 x_{i2} + \dots + w_n x_{in} + b$$

In matrix form, for all samples at once: $\hat{y} = Xw + b$.

| Symbol | Meaning | Shape |
|---|---|---|
| $X$ | features | (m, n) |
| $y$ | targets | (m,) |
| $w$ | weights | (n,) |
| $b$ | bias | scalar |

Here $m$ is the number of samples and $n$ is the number of features.

### Loss: least squares

The model is trained by minimizing the mean squared error, with a factor of ½ for convenience:

$$J(w, b) = \frac{1}{2m} \sum_{i=1}^{m} (\hat{y}_i - y_i)^2$$

The ½ cancels the 2 that comes from differentiating the square. It changes the value of the loss but not which $w$ and $b$ minimize it.

### Gradients

By the chain rule, with error $e_i = \hat{y}_i - y_i$:

$$\frac{\partial J}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} e_i \, x_{ij} \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} e_i$$

Stacked for all weights, this is one matrix product: $\nabla_w J = \frac{1}{m} X^T e$. In the code it is `X.T @ error / m`.

### Gradient descent

Move both parameters a small step against the gradient, repeatedly:

$$w \leftarrow w - \alpha \nabla_w J \qquad b \leftarrow b - \alpha \frac{\partial J}{\partial b}$$

$\alpha$ is the learning rate. Both gradients are computed before either parameter is updated. One pass over the training set is an epoch. This implementation uses batch gradient descent, so each epoch makes exactly one update.

### Why it converges

The loss is a quadratic function of $w$ and $b$, so it is convex: a single bowl with one minimum and no local minima. With a small enough learning rate, gradient descent always reaches that minimum. If the learning rate is too large, the steps overshoot and the loss grows instead of falling.

### Why features are scaled

Features with very different ranges stretch the bowl into a long narrow valley. Gradient descent then zigzags across the valley, and one learning rate cannot suit every direction, so it converges slowly or diverges. Standardizing each feature to mean 0 and standard deviation 1 makes the bowl rounder.

The mean and standard deviation come from the training set only, and the test set is transformed with the same values. Using test statistics would leak information about unseen data into preprocessing.

### Gradient descent vs the normal equation

The same minimum can be found directly:

$$\theta = (X^T X)^{-1} X^T y$$

where $\theta$ holds $w$ and $b$ (with a column of ones added to $X$). This is what scikit-learn's `LinearRegression` effectively solves, which is why it needs no learning rate or epochs.

| | Gradient descent | Normal equation |
|---|---|---|
| Hyperparameters | learning rate, epochs | none |
| Cost | about O(mn) per epoch | about O(mn² + n³) once |
| Many features | scales well | gets slow |
| Generalizes to | logistic regression, neural networks | linear regression only |

### Metrics

$$\text{RMSE} = \sqrt{\frac{1}{m} \sum_{i=1}^{m} (y_i - \hat{y}_i)^2} \qquad R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$

RMSE is in the units of the target (\$100,000 here). $R^2$ is the share of the target's variance the model explains: 1 is perfect and 0 is no better than always predicting the mean.

## About the code

`linear_reg_scratch.py` contains a single class, `LinearRegression_scratch`, with an interface similar to scikit-learn's.

| Member | Purpose |
|---|---|
| `__init__(lr, epochs)` | stores the hyperparameters and creates empty `w`, `b` and `losses` |
| `fit(X, y)` | initializes `w` to zeros and `b` to 0, then runs the gradient descent loop |
| `predict(X)` | returns `X @ w + b` using the learned parameters |
| `self.w`, `self.b` | learned weights and bias |
| `self.losses` | training loss at every epoch, used for the convergence plot |

The loop inside `fit` runs once per epoch:

1. Compute predictions and the error: `error = X @ w + b - y`
2. Record the loss: `np.sum(error**2) / (2 * m)`
3. Compute the gradients: `dw = X.T @ error / m` and `db = np.sum(error) / m`
4. Update the parameters: `w -= lr * dw` and `b -= lr * db`

Everything inside an epoch is vectorized with NumPy, so there are no Python loops over samples or features. Only the loop over epochs remains, because each update depends on the previous one.

## What I learned

- Features with very different ranges must be scaled for gradient descent to work well.
- The test set is scaled with the training mean and standard deviation, to avoid data leakage.
- Vectorized NumPy replaces loops over samples and features.
- A smaller learning rate needs more epochs to converge.
- Standardization does not remove outliers.

## Project structure

```
01_linear_regression/
├── linear_reg_scratch.py   # the from-scratch model
├── compare.ipynb           # experiments and comparison
├── images/                 # saved plots
└── README.md               # this file
```

| Path | What it does | When to look at it |
|---|---|---|
| `linear_reg_scratch.py` | `LinearRegression_scratch` class with `fit` and `predict`, using only NumPy | To see how gradient descent is implemented |
| `compare.ipynb` | Loads and scales the data, trains both models, compares and plots them | To reproduce the results |
| `images/` | Plots saved by the notebook | For a quick visual summary |

Dependencies are listed in `requirements.txt` in the repository root.

## Suggested Extensions

- Feature engineering, which may improve the model's score. Try log transforms, clipping outliers, and polynomial or interaction features.
- Cross-validation, to get a more reliable score than a single train-test split.
- Add a normal equation solver and compare it with gradient descent.
