import pickle
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold

# Load best trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load comparison results
with open("model_results.json", "r") as f:
    model_data = json.load(f)

data = pd.read_csv("data.csv")


def predict_marks(hours, sleep, attendance):
    input_df = pd.DataFrame([[hours, sleep, attendance]], columns=["Hours", "Sleep", "Attendance"])
    return model.predict(input_df)[0]


def get_model_results():
    """Returns the precomputed model comparison results."""
    return model_data["results"], model_data["best"]


def run_model_comparison():
    """Retrain all models live and return results + figures."""
    X = data[["Hours", "Sleep", "Attendance"]]
    y = data["Marks"]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest":     RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
        "SVR":               Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel='rbf', C=10))]),
    }

    results = {}
    for name, m in models.items():
        r2   = cross_val_score(m, X, y, cv=kf, scoring="r2").mean()
        mae  = -cross_val_score(m, X, y, cv=kf, scoring="neg_mean_absolute_error").mean()
        rmse = np.sqrt(-cross_val_score(m, X, y, cv=kf, scoring="neg_mean_squared_error").mean())
        results[name] = {"R2": round(r2, 3), "MAE": round(mae, 2), "RMSE": round(rmse, 2)}

    return results


def plot_graph():
    """Scatter plot of Study Hours vs Marks."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(data["Hours"], data["Marks"], color="steelblue", edgecolors="white", s=60, alpha=0.8)
    ax.set_xlabel("Study Hours")
    ax.set_ylabel("Marks")
    ax.set_title("Study Hours vs Marks")
    ax.grid(True, linestyle="--", alpha=0.4)
    return fig


def plot_comparison(results):
    """Bar chart comparing R2, MAE, RMSE across models."""
    names  = list(results.keys())
    r2     = [results[n]["R2"]   for n in names]
    mae    = [results[n]["MAE"]  for n in names]
    rmse   = [results[n]["RMSE"] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    colors = ["#4CAF50", "#2196F3", "#FF9800", "#9C27B0"]

    for ax, values, title, ylabel in zip(
        axes,
        [r2, mae, rmse],
        ["R² Score (higher = better)", "MAE (lower = better)", "RMSE (lower = better)"],
        ["R²", "MAE", "RMSE"]
    ):
        bars = ax.bar(names, values, color=colors, edgecolor="white")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    str(val), ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    return fig
