# Logistic Regression from Scratch

Binary classification with logistic regression written in NumPy: sigmoid, log loss, gradient descent and optional L2 regularization. It matches scikit-learn on every metric (F1 0.8038 for both).

> **New to this?** Read [Theory](#theory) first, then open `compare.ipynb` and run it cell by cell.

## Guide

| Section | What you'll find |
|---|---|
| [Results](#results) | Metrics table, confusion matrices and the convergence plot |
| [Dataset](#dataset) | The data and how it was prepared |
| [Using the model](#using-the-model) | A short code example |
| [How to run](#how-to-run) | Clone, install and open the notebook |
| [Theory](#theory) | [Sigmoid](#from-regression-to-classification), [log loss](#loss-log-loss-binary-cross-entropy), [gradients](#gradients), [gradient descent](#gradient-descent), [L2 regularization](#l2-regularization) and [metrics](#metrics) |
| [About the code](#about-the-code) | The class, its methods and the training loop |
| [Bugs I hit and fixed](#bugs-i-hit-and-fixed) | Mistakes to avoid when writing your own |
| [What I learned](#what-i-learned) | Key takeaways |
| [Try it yourself](#try-it-yourself) | Exercises to extend the project |
| [Project structure](#project-structure) | Files and folders |

**Short on time?** Read [Results](#results), then [About the code](#about-the-code).

## Results

Predicting whether a student passes (1) or fails (0). Both models were trained on the same scaled training split and scored on the same test set. The scratch model uses `lr=0.1`, `epochs=1000`, `lam=1.0`, and scikit-learn uses `C=1.0`.

| Model | Accuracy | Precision | Recall | F1 | Log loss |
|---|---|---|---|---|---|
| From scratch | 0.7950 | 0.8000 | 0.8077 | 0.8038 | 0.4524 |
| scikit-learn `LogisticRegression` | 0.7950 | 0.8000 | 0.8077 | 0.8038 | 0.4531 |

The test set has 200 samples (96 failed / 104 passed). The two models make identical predictions on all 200 of them.

<p align="center">
  <img src="images/confusion_matrices.png" alt="Confusion matrices" width="650">
</p>

**How to read the confusion matrices.** Rows are the actual class and columns are the predicted class. The top-left cell counts failed students correctly predicted to fail (TN), and the bottom-right cell counts passed students correctly predicted to pass (TP). The off-diagonal cells are the mistakes: top-right is a false alarm (predicted pass, actually failed) and bottom-left is a missed pass. Matching matrices for the two models mean the scratch implementation makes the same decisions as scikit-learn.

<p align="center">
  <img src="images/loss_curve.png" alt="Convergence of gradient descent" width="600">
</p>

**How to read the convergence plot.** The solid line is the training loss (log loss plus the L2 penalty) after each epoch of gradient descent. It should fall quickly at first and then flatten as the model approaches the minimum. The dashed line is the loss of scikit-learn's solution, scored with the same objective, so the closer the curve gets to it, the closer the scratch model is to the exact answer. A curve that keeps falling at the end needs more epochs, and one that rises or turns into `nan` means the learning rate is too high.

## Dataset

A synthetic student dataset that I created myself: 1,000 students with 4 numeric features (`hours_studied`, `sleep_hours`, `attendance_pct` and `previous_score`) and a binary target, `passed`. _Add one line on how it was generated, for example the rule or randomness behind `passed`._

The data is saved as `student_pass.csv`, next to the notebook.

Because the data is synthetic, the scores describe how well the models recover the pattern I built in, not how well they would predict real student results.

Preprocessing:
- Stratified train/test split (`stratify=y`), so both sets keep the same pass/fail ratio.
- Features standardized with the **training** mean and standard deviation. The test set uses the same values.
- Labels stay as 0 and 1. They are never scaled.

## Using the model

```python
from logistic_reg_scratch import LogisticRegression_scratch

model = LogisticRegression_scratch(lr=0.1, epochs=1000, lam=1.0)
model.fit(X_train_scaled, y_train)       # scale features first

probabilities = model.predict_prob(X_test_scaled)    # values between 0 and 1
labels = model.predict(X_test_scaled)                # 0 or 1, threshold 0.5
```

## How to run

```bash
git clone https://github.com/vgud1302/ml_algos_from_scratch.git
cd ml_algos_from_scratch
pip install -r requirements.txt
jupyter notebook 02_logistic_regression/compare.ipynb
```

## Theory

### From regression to classification

Linear regression predicts any number. For classification we need a probability between 0 and 1, so the linear score $z = Xw + b$ is passed through the **sigmoid** function:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

<p align="center">
  <img src="images/sigmoid.png" alt="Sigmoid function" width="500">
</p>

**What the sigmoid does.** It is an S-shaped curve that squashes any real number into the range between 0 and 1, which makes it usable as a probability. Large negative scores map to values near 0, large positive scores map to values near 1, and a score of exactly 0 maps to 0.5. For example, $\sigma(-4) \approx 0.02$, $\sigma(0) = 0.5$ and $\sigma(4) \approx 0.98$. The curve is steepest around 0 and flattens at both ends, so the model is most sensitive to changes in the score near the decision boundary.

The output is read as $P(y = 1 \mid x)$. A sample is predicted as class 1 when the probability is at least 0.5, which happens exactly when $z \geq 0$. The decision boundary is therefore the straight line (or plane) $Xw + b = 0$.

### Loss: log loss (binary cross-entropy)

Squared error does not suit probabilities, so the model minimizes log loss:

$$J(w, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y_i \log p_i + (1 - y_i) \log (1 - p_i) \right]$$

where $p_i = \sigma(z_i)$. It punishes confident wrong predictions very heavily: predicting 0.99 for a student who failed costs far more than predicting 0.6. Like the squared error in linear regression, this loss is convex, so gradient descent has a single minimum to find.

### Gradients

With $p = \sigma(z)$ and $\sigma'(z) = p(1 - p)$, the chain rule simplifies to a clean result:

$$\frac{\partial J}{\partial z_i} = \frac{1}{m}(p_i - y_i)$$

and therefore:

$$\frac{\partial J}{\partial w} = \frac{1}{m} X^T (p - y) \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} (p_i - y_i)$$

These have the same form as linear regression's gradients. Only the prediction changed, from $z$ to $\sigma(z)$.

### Gradient descent

$$w \leftarrow w - \alpha \frac{\partial J}{\partial w} \qquad b \leftarrow b - \alpha \frac{\partial J}{\partial b}$$

$\alpha$ is the learning rate. One pass over the training set is an epoch, and this implementation uses batch gradient descent: one update per epoch.

### L2 regularization

The penalty discourages large weights, which reduces overfitting:

$$J_{reg}(w, b) = J(w, b) + \frac{\lambda}{2m} \sum_{j} w_j^2$$

The weight gradient gains one extra term, and the bias is not penalized:

$$\frac{\partial J_{reg}}{\partial w} = \frac{1}{m} X^T (p - y) + \frac{\lambda}{m} w$$

scikit-learn controls the same thing with `C`, where $\lambda = 1 / C$. Its default is `C=1.0`, so `LogisticRegression(C=1.0)` matches `lam=1.0` here. `lam=0` is the plain, unregularized model, which matches `LogisticRegression(penalty=None)`.

### Metrics

Class 1 (passed) is the positive class.

| | Predicted failed | Predicted passed |
|---|---|---|
| **Actually failed** | TN | FP |
| **Actually passed** | FN | TP |

$$\text{Precision} = \frac{TP}{TP + FP} \qquad \text{Recall} = \frac{TP}{TP + FN} \qquad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

- **Precision:** of the students predicted to pass, how many really passed.
- **Recall:** of the students who really passed, how many the model found.
- **F1:** a single score that balances the two. It is more informative than accuracy when the classes are imbalanced.

## About the code

`logistic_reg_scratch.py` has a `sig` helper and a single class, `LogisticRegression_scratch`, with an interface similar to scikit-learn's.

| Member | Purpose |
|---|---|
| `__init__(lr, epochs, lam)` | stores the hyperparameters (`lam=0.0` means no regularization) |
| `fit(X, y)` | initializes `w` and `b` to zero, then runs gradient descent |
| `predict_prob(X)` | returns $\sigma(Xw + b)$, a probability for each sample |
| `predict(X, threshold=0.5)` | returns 0 or 1 by comparing the probability with the threshold |
| `self.w`, `self.b` | learned weights and bias |
| `self.losses` | regularized training loss at every epoch |

The loop in `fit` runs once per epoch:

1. Compute the score and probability: `p = sig(X @ w + b)`
2. Record the loss (log loss plus the L2 penalty).
3. Compute the gradients: `dw = X.T @ (p - y) / m + (lam / m) * w` and `db = np.mean(p - y)`
4. Update: `w -= lr * dw` and `b -= lr * db`

Numerical safety: the input to the sigmoid is clipped to [-500, 500], and probabilities are clipped away from 0 and 1 before taking logarithms.

## Bugs I hit and fixed

Useful if you are writing your own version:

- **Penalty multiplied instead of added.** Writing `gradient * (lam / m) * w` instead of `gradient + (lam / m) * w` makes the gradient exactly zero when `lam=0`, so the model never learns.
- **Dividing by `m` twice.** `np.mean(p - y)` already divides by `m`. Dividing again makes the bias gradient `m` times too small.
- **Missing `np.sum` in the penalty.** `self.w ** 2` is an array, so the loss turned into an array and the loss plot broke.
- **Stale class in Jupyter.** After editing the `.py` file, the notebook kept using the old version until the kernel was restarted, which caused an "unexpected keyword argument" error. `%autoreload 2` avoids it.

## What I learned

- Logistic regression is linear regression plus a sigmoid, with log loss instead of squared error.
- The gradient simplifies to $X^T(p - y) / m$, the same shape as linear regression's.
- Class labels are never scaled, and the split should be stratified.
- With imbalanced classes, precision, recall and F1 say more than accuracy.
- Comparing with scikit-learn only works if both models minimize the same objective: here, matching `C = 1 / lam`.

## Try it yourself

- Change the threshold from 0.5 to 0.3 and see how recall and precision move.
- Plot the decision boundary using two of the features.
- Add an ROC curve and compute the AUC from scratch.
- Extend the model to several classes with softmax.

## Project structure

```
02_logistic_regression/
├── logistic_reg_scratch.py   # the from-scratch model
├── compare.ipynb             # data prep, training, comparison and plots
├── student_pass.csv          # the dataset
├── images/                   # saved plots
└── README.md                 # this file
```

Dependencies are listed in `requirements.txt` in the repository root. Back to the [full list of algorithms](../README.md), or see the previous one: [01 Linear Regression](../01_linear_regression/).