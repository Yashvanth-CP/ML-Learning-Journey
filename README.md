# My ML Learning Journey 🚀

This is where I document my journey learning Machine Learning. I'm taking the DeepLearning.AI course and building from the fundamentals, because I want to understand ML, not just copy code.

**Goal:** build a strong foundation in ML before moving to Deep Learning and Generative AI.

## 📚 Topics Covered

| Topic | What it includes |
|---|---|
| Linear Regression | Cost function, gradient descent, polynomial regression |
| Classification | Sigmoid, log loss, decision boundaries, logistic regression |
| Overfitting and Regularization | L1, L2, reducing overfitting |
| Reinforcement Learning | Basics |

## 📁 What's Inside

| File / Folder | Topic |
|---|---|
| `01_cost_function.py` | Cost function for linear regression |
| `LINEAR_REGRESSION/` | Linear regression and gradient descent |
| `sigmoid_logistic_function.py` | Sigmoid function |
| `Logistic_Regression/` | Logistic regression |
| `classification.py` | Classification on Telco Customer Churn data |
| `overfitting_regularization.py` | Overfitting, L1/L2 regularization |
| `reenforcement.py` | Basic reinforcement learning |
| `*_graphs/` | Output plots |

**Dataset:** Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)

## ▶️ How to Run

```bash
git clone https://github.com/Yashvanth-CP/ML-Learning-Journey.git
cd ML-Learning-Journey
pip install numpy pandas matplotlib scikit-learn scipy
python classification.py
```

## 🎯 Key Concepts

### Linear Regression

The model predicts a number: `f(x) = wx + b`

The cost function measures how wrong the predictions are:

`J(w,b) = (1/2m) Σ (ŷ − y)²`

Gradient descent repeatedly adjusts `w` and `b` to reduce this cost, like walking downhill one step at a time.

### Classification

The model predicts a category (0 or 1). The sigmoid function turns any number into a value between 0 and 1, which we read as a probability. Log loss heavily punishes confident wrong predictions.

**Key insight:** the gradient update has the same form as in linear regression. What changes is the prediction function.

### Overfitting and Regularization

An overfit model memorizes the training data and fails on new data. Regularization adds a penalty to the cost to keep weights small.

- **L2 (Ridge):** shrinks all weights; a good general choice
- **L1 (Lasso):** can make some weights exactly zero, removing less useful features

## ⚠️ Lessons Learned the Hard Way

- Learning rate matters: too small is slow, too large can diverge.
- A high-degree polynomial can look perfect on training data and fail on new data.
- Save the plot before calling `plt.show()`, or the saved image may be blank.
- Always compare training error with test error.
- Don't skip the math. It makes sense once you work through it.

## 🛠️ Tech Stack

Python · NumPy · Pandas · Matplotlib · Scikit-learn · SciPy

## 🎓 Learning Goals

- **Short term:** ML fundamentals and DSA
- **Mid term:** real AI/ML projects
- **Long term:** Deep Learning and Generative AI

## 🔗 Useful Links

- [DeepLearning.AI](https://www.deeplearning.ai)
- [Scikit-learn](https://scikit-learn.org)
- [NumPy Docs](https://numpy.org/doc/)

## 👤 Author

**Yashvanth CP**

**Last updated:** December 2026 · 🟢 Still learning
