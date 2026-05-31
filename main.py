"""
Inventory Optimization using Machine Learning
Dataset: DataCo Supply Chain Dataset (Kaggle)
Goal: Predict stockout risk and recommend reorder quantities
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline
import joblib
import warnings
import os

warnings.filterwarnings("ignore")

# ─── Config ───────────────────────────────────────────────────────────────────

DATA_PATH = "data/supply_chain.csv"   # local CSV if you have it
OUTPUT_DIR = "outputs"
MODEL_DIR = "models"
RANDOM_STATE = 42
TARGET_COL = "stockout_risk"  # engineered below

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs("data", exist_ok=True)


# ─── 1. Load Data ─────────────────────────────────────────────────────────────

def _generate_synthetic_data(n: int = 50_000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Generate a realistic synthetic supply chain dataset.
    Mirrors the schema of the DataCo Supply Chain Dataset so the rest of the
    pipeline works identically whether you plug in the real file or not.
    """
    rng = np.random.default_rng(seed)

    categories  = ["Electronics", "Clothing", "Furniture", "Sports", "Books", "Toys"]
    departments = ["Technology", "Apparel", "Home", "Outdoors", "Media", "Games"]
    ship_modes  = ["Standard Class", "Second Class", "First Class", "Same Day"]

    base_price  = rng.uniform(5, 500, n)
    discount    = rng.uniform(0, 0.5, n)
    quantity    = rng.integers(1, 50, n)
    sales       = base_price * quantity * (1 - discount) * rng.uniform(0.8, 1.2, n)
    profit      = sales * rng.uniform(-0.1, 0.3, n)
    sched_days  = rng.integers(2, 7, n)
    real_days   = sched_days + rng.integers(-1, 4, n)

    df = pd.DataFrame({
        "Order_Item_Quantity":         quantity,
        "Order_Item_Total":            sales,
        "Order_Profit_Per_Order":      profit,
        "Sales":                       sales,
        "Order_Item_Discount_Rate":    discount,
        "Order_Item_Product_Price":    base_price,
        "Product_Price":               base_price * rng.uniform(0.9, 1.1, n),
        "Category_Name":               rng.choice(categories, n),
        "Department_Name":             rng.choice(departments, n),
        "Shipping_Mode":               rng.choice(ship_modes, n),
        "Days_for_shipping_(real)":    real_days.clip(1),
        "Days_for_shipment_(scheduled)": sched_days,
        "Late_delivery_risk":          (real_days > sched_days).astype(int),
    })
    return df


def load_data(path: str) -> pd.DataFrame:
    print("📦 Loading dataset...")
    if os.path.exists(path):
        df = pd.read_csv(path, encoding="ISO-8859-1")
        print(f"   Loaded from file: {len(df):,} rows × {df.shape[1]} columns")
    else:
        print("   Local file not found — generating synthetic supply chain data...")
        df = _generate_synthetic_data()
        df.to_csv(path, index=False)
        print(f"   Generated {len(df):,} rows × {df.shape[1]} columns → saved to {path}")
    return df


# ─── 2. Feature Engineering ───────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n🔧 Engineering features...")

    df = df.copy()

    # Rename columns: remove spaces
    df.columns = df.columns.str.strip().str.replace(" ", "_")

    # Select relevant supply chain columns
    keep = [
        "Order_Item_Quantity",
        "Order_Item_Total",
        "Order_Profit_Per_Order",
        "Sales",
        "Order_Item_Discount_Rate",
        "Order_Item_Product_Price",
        "Product_Price",
        "Category_Name",
        "Department_Name",
        "Shipping_Mode",
        "Days_for_shipping_(real)",
        "Days_for_shipment_(scheduled)",
        "Late_delivery_risk",
    ]

    available = [c for c in keep if c in df.columns]
    df = df[available].dropna()

    # Target: stockout risk = items with very low quantity & high demand pressure
    # Use independent percentile thresholds for a ~6% positive rate
    qty_col = "Order_Item_Quantity"
    df["stockout_risk"] = (
        (df[qty_col] <= df[qty_col].quantile(0.30)) &
        (df["Sales"] >= df["Sales"].quantile(0.70))
    ).astype(int)

    print(f"   Stockout risk distribution:\n{df['stockout_risk'].value_counts().to_string()}")

    # Delivery efficiency feature
    if "Days_for_shipping_(real)" in df.columns and "Days_for_shipment_(scheduled)" in df.columns:
        df["delivery_delay"] = (
            df["Days_for_shipping_(real)"] - df["Days_for_shipment_(scheduled)"]
        )

    # Encode categoricals
    cat_cols = ["Category_Name", "Department_Name", "Shipping_Mode"]
    le = LabelEncoder()
    for col in cat_cols:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    return df


# ─── 3. Train / Evaluate Models ───────────────────────────────────────────────

def train_models(df: pd.DataFrame):
    print("\n🤖 Training models...")

    feature_cols = [c for c in df.columns if c != TARGET_COL]
    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(n_estimators=150, random_state=RANDOM_STATE))
        ]),
    }

    results = {}
    for name, model in models.items():
        print(f"   Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")

        results[name] = {
            "model": model,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "roc_auc": roc_auc_score(y_test, y_proba),
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "report": classification_report(y_test, y_pred, output_dict=True),
        }

    return results, X_test, y_test, feature_cols


# ─── 4. Evaluation & Plots ────────────────────────────────────────────────────

def evaluate_and_plot(results: dict, X_test, y_test, feature_cols):
    print("\n📊 Evaluating models...")

    # ── Summary table ──
    summary_rows = []
    for name, r in results.items():
        rep = r["report"]
        summary_rows.append({
            "Model": name,
            "ROC-AUC": round(r["roc_auc"], 4),
            "CV ROC-AUC (mean±std)": f"{r['cv_mean']:.4f} ± {r['cv_std']:.4f}",
            "Precision (1)": round(rep.get("1", rep.get("1.0", {})).get("precision", 0), 4),
            "Recall (1)": round(rep.get("1", rep.get("1.0", {})).get("recall", 0), 4),
            "F1 (1)": round(rep.get("1", rep.get("1.0", {})).get("f1-score", 0), 4),
        })

    summary_df = pd.DataFrame(summary_rows).set_index("Model")
    print("\n" + summary_df.to_string())
    summary_df.to_csv(f"{OUTPUT_DIR}/model_comparison.csv")
    print(f"   Saved → {OUTPUT_DIR}/model_comparison.csv")

    # ── Best model ──
    best_name = max(results, key=lambda n: results[n]["roc_auc"])
    best = results[best_name]
    print(f"\n🏆 Best model: {best_name} (ROC-AUC = {best['roc_auc']:.4f})")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Inventory Stockout Risk — Model Evaluation\nBest: {best_name}", fontsize=14)

    # ROC curves
    ax = axes[0]
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={r['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend(fontsize=8)

    # Confusion matrix (best model)
    ax = axes[1]
    cm = confusion_matrix(y_test, best["y_pred"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Risk", "Stockout Risk"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {best_name}")

    # Feature importance (best model)
    ax = axes[2]
    clf = best["model"].named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = pd.Series(clf.feature_importances_, index=feature_cols)
        importances.nlargest(10).sort_values().plot(kind="barh", ax=ax, color="steelblue")
        ax.set_title("Top 10 Feature Importances")
        ax.set_xlabel("Importance")
    else:
        coef = pd.Series(abs(clf.coef_[0]), index=feature_cols)
        coef.nlargest(10).sort_values().plot(kind="barh", ax=ax, color="steelblue")
        ax.set_title("Top 10 |Coefficients|")

    plt.tight_layout()
    plot_path = f"{OUTPUT_DIR}/evaluation_plots.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"   Saved → {plot_path}")
    plt.close()

    return best_name, best["model"]


# ─── 5. Save Model ────────────────────────────────────────────────────────────

def save_model(model, name: str):
    safe_name = name.lower().replace(" ", "_")
    path = f"{MODEL_DIR}/{safe_name}.pkl"
    joblib.dump(model, path)
    print(f"\n💾 Model saved → {path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df_raw = load_data(DATA_PATH)
    df = engineer_features(df_raw)
    results, X_test, y_test, feature_cols = train_models(df)
    best_name, best_model = evaluate_and_plot(results, X_test, y_test, feature_cols)
    save_model(best_model, best_name)
    print("\n✅ Pipeline complete. Check outputs/ and models/ directories.")
