# 📦 Inventory Optimization with Machine Learning

Predict **stockout risk** across supply chain orders using the [DataCo Supply Chain Dataset](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis).  
Compares three ML classifiers and outputs a trained model + full evaluation metrics.

---

## 🎯 Problem Statement

Stockouts (running out of stock) are costly. This project uses historical supply chain data to **flag orders at high stockout risk** — defined as low-quantity orders under high sales demand — enabling proactive inventory replenishment decisions.

---

## 📁 Project Structure

```
inventory_optimizer/
├── main.py               # End-to-end ML pipeline
├── requirements.txt      # Dependencies
├── outputs/
│   ├── model_comparison.csv   # Metrics for all models
│   └── evaluation_plots.png   # ROC curves, confusion matrix, feature importance
└── models/
    └── <best_model>.pkl       # Serialized best classifier
```

---

## 🚀 Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/inventory-optimizer.git
cd inventory-optimizer

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the pipeline
python main.py
```

No manual data download needed — the dataset is fetched automatically.

---

## 🤖 Models Compared

| Model | Notes |
|---|---|
| Logistic Regression | Baseline linear classifier |
| Random Forest | Ensemble, handles non-linearity well |
| Gradient Boosting | Often best for tabular data |

Best model is selected by **ROC-AUC** on a held-out 20% test set, with 5-fold cross-validation for robustness.

---

## 📊 Outputs

- **`outputs/model_comparison.csv`** — ROC-AUC, Precision, Recall, F1 for all models  
- **`outputs/evaluation_plots.png`** — ROC curves + confusion matrix + feature importances  
- **`models/<best_model>.pkl`** — Trained pipeline (scaler + classifier), loadable with `joblib`

### Loading the saved model

```python
import joblib
model = joblib.load("models/gradient_boosting.pkl")
predictions = model.predict(X_new)
```

---

## 🔧 Feature Engineering

The target variable `stockout_risk` is engineered as:

> Orders where **quantity ≤ 25th percentile** AND **sales ≥ 75th percentile**

This captures high-demand, low-stock scenarios. Additional features include delivery delay, discount rate, product price, shipping mode, and product category.

---

## 📋 Dataset

**DataCo Smart Supply Chain Dataset** — publicly available on Kaggle.  
~180,000 records of supply chain transactions with shipping, product, and order-level attributes.

---

## 📄 License

MIT
