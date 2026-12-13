# Linear Regression from Scratch

Linear regression written in NumPy with batch gradient descent, matching scikit-learn on the California Housing dataset (R² 0.5757 vs 0.5758).

## Results

80/20 train-test split, `random_state=42`

| Model | RMSE | R² |
|---|---|---|
| From scratch (lr=0.1, 1000 epochs) | 0.7457 | 0.5757 |
| scikit-learn `LinearRegression` | 0.7456 | 0.5758 |

RMSE is in units of $100,000.

<p align="center">
  <img src="images/loss_curve.png" alt="Loss curve" width="600">
</p>


## Dataset

California Housing, loaded with `fetch_california_housing`: 20,640 samples and 8 numeric features. The target is the median house value.

## How it works

**Prediction**

$$\hat{y} = Xw + b$$

**Loss (half mean squared error)**

$$J(w, b) = \frac{1}{2m} \sum_{i=1}^{m} (\hat{y}_i - y_i)^2$$

**Gradients**

$$\frac{\partial J}{\partial w} = \frac{1}{m} X^T (\hat{y} - y) \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}_i - y_i)$$

**Update**

$$w \leftarrow w - \alpha \frac{\partial J}{\partial w} \qquad b \leftarrow b - \alpha \frac{\partial J}{\partial b}$$

## What I learned

- Features with very different ranges must be scaled for gradient descent to work well.
- The test set is scaled with the training mean and standard deviation, to avoid data leakage.
- Vectorized NumPy replaces loops over samples and features.
- A smaller learning rate needs more epochs to converge.
- Standardization does not remove outliers.


## Project structure

```
├── linear_reg_scratch.py   # the from-scratch model
├── compare.ipynb       # experiments and comparison
├── images/             # saved plots
├── requirements.txt    # dependencies
└── README.md           # project overview
```

| Path | What it does | When to look at it |
|---|---|---|
| `linear_reg_scratch.py` | `LinearRegression_scratch` class with `fit` and `predict`, using only NumPy | To see how gradient descent is implemented |
| `compare.ipynb` | Loads and scales the data, trains both models, compares and plots them | To reproduce the results |
| `images/` | Plots saved by the notebook | For a quick visual summary |
| `requirements.txt` | Libraries needed to run the project | Before running anything |

## Using the model

```python
from linear_reg_scratch import LinearRegression_scratch

model = LinearRegression_scratch(lr=0.1, epochs=1000)
model.fit(X_train_scaled, y_train)    # scale features first
y_pred = model.predict(X_test_scaled)
```

## How to run

```bash
git clone https://github.com/vgud1302/linear-regression-from-scratch.git
cd linear-regression-from-scratch
pip install -r requirements.txt
jupyter notebook compare.ipynb

```

## Suggested Extensions

- Feature Engineering which would improve the model's score further. Try log transforms, clipping outliers, and polynomial or interaction features.
- Cross-Validation to get a more reliable score than a single train_test split
- Add a normal equation solver and compare it with gradient descent.