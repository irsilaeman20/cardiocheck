"""
CardioCheck: Heart Disease Risk Screening Assistant
train_models.py  -  Steps 1 to 5 of the CCP project.

Run:  python train_models.py
Needs processed.cleveland.data in the same folder.
Produces: figures/*.png, results.json, best_model.joblib
"""
import json
import os
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)  # SVC probability notice in sklearn 1.9

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
DATA_FILE = "processed.cleveland.data"
FIG_DIR = "figures"

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
FEATURES = COLUMNS[:-1]


# ---------------------------------------------------------------- Step 1
def load_data(path=DATA_FILE):
    """Load the raw file, add column names, turn '?' into NaN, binarise target."""
    df = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
    df["target"] = (df["target"] > 0).astype(int)   # 0 = no disease, 1 = disease
    return df


def eda_plots(df):
    """Class-balance bar chart and correlation heatmap."""
    os.makedirs(FIG_DIR, exist_ok=True)

    counts = df["target"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["No disease (0)", "Disease (1)"], counts.values,
                  color=["#4C9A6A", "#C0504D"])
    ax.bar_label(bars)
    ax.set_ylabel("Number of patients")
    ax.set_title("Class balance")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/class_balance.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title("Correlation heatmap")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/correlation_heatmap.png", dpi=200)
    plt.close(fig)


def make_pipeline(model):
    """Imputer + scaler inside the pipeline, so test data never leaks into training."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


# ---------------------------------------------------------------- Step 2
def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "SVM (RBF)": SVC(probability=True, random_state=RANDOM_STATE),
    }


def cross_validate(models, X_train, y_train):
    """5-fold stratified cross-validation on the training set."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    out = {}
    for name, model in models.items():
        scores = cross_val_score(make_pipeline(model), X_train, y_train,
                                 cv=cv, scoring="accuracy")
        rec = cross_val_score(make_pipeline(model), X_train, y_train,
                              cv=cv, scoring="recall")
        out[name] = {"cv_mean": scores.mean(), "cv_std": scores.std(),
                     "cv_recall": rec.mean()}
        print(f"{name:20s} CV accuracy = {scores.mean():.3f} +/- {scores.std():.3f}"
              f"   CV recall = {rec.mean():.3f}")
    return out


def tune_random_forest(X_train, y_train, X_test, y_test):
    """Optional: GridSearchCV on Random Forest, scored on recall.
    The tuned forest is also scored on the test set so it can be compared with the default one."""
    grid = {"model__n_estimators": [100, 200, 300],
            "model__max_depth": [None, 4, 6, 8],
            "model__min_samples_leaf": [1, 3, 5]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(make_pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
                      grid, cv=cv, scoring="recall", n_jobs=-1)
    gs.fit(X_train, y_train)
    print("Best RF params:", gs.best_params_, f"CV recall = {gs.best_score_:.3f}")
    y_pred = gs.best_estimator_.predict(X_test)
    tuned = {"accuracy": accuracy_score(y_test, y_pred),
             "precision": precision_score(y_test, y_pred),
             "recall": recall_score(y_test, y_pred),
             "f1": f1_score(y_test, y_pred),
             "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()}
    print(f"Tuned RF on test set: acc={tuned['accuracy']:.3f} prec={tuned['precision']:.3f} "
          f"rec={tuned['recall']:.3f} f1={tuned['f1']:.3f} cm={tuned['confusion_matrix']}")
    return gs.best_params_, gs.best_score_, tuned


# ---------------------------------------------------------------- Step 3
def plot_feature_importance(rf_pipeline):
    rf = rf_pipeline.named_steps["model"]
    imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 5))
    imp.plot.barh(ax=ax, color="#3B6EA8")
    ax.set_xlabel("Importance (mean decrease in impurity)")
    ax.set_title("Random Forest feature importance")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/feature_importance.png", dpi=200)
    plt.close(fig)
    return imp.sort_values(ascending=False)


# ---------------------------------------------------------------- Steps 4-5
def evaluate(models, X_train, X_test, y_train, y_test):
    """Train on the training set, test on the test set, plot confusion matrices."""
    results, fitted = {}, {}
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.6))
    for ax, (name, model) in zip(axes, models.items()):
        pipe = make_pipeline(model).fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        results[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "confusion_matrix": cm.tolist(),
        }
        fitted[name] = pipe
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
        ax.set_title(name)
        ax.set_xlabel("Predicted disease")
        ax.set_ylabel("Actual disease")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/confusion_matrices.png", dpi=200)
    plt.close(fig)
    return results, fitted


def choose_best(cv_res, test_res):
    """Pick the model with highest test recall; break ties with F1, then CV accuracy.
    Note: the test set is small (61 patients), so this choice is slightly optimistic;
    cross-validation recall (Logistic Regression 0.765 vs Random Forest 0.756) is nearly tied."""
    return max(test_res, key=lambda n: (round(test_res[n]["recall"], 3),
                                        round(test_res[n]["f1"], 3),
                                        cv_res[n]["cv_mean"]))


def main():
    df = load_data()
    print("Shape:", df.shape)
    print("Missing values per column:\n", df.isnull().sum())
    print("Class balance:\n", df["target"].value_counts())
    eda_plots(df)

    X, y = df[FEATURES], df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    models = get_models()
    cv_res = cross_validate(models, X_train, y_train)
    best_params, best_rec, tuned_test = tune_random_forest(X_train, y_train, X_test, y_test)
    test_res, fitted = evaluate(models, X_train, X_test, y_train, y_test)
    importance = plot_feature_importance(fitted["Random Forest"])

    best = choose_best(cv_res, test_res)
    print("\nChosen model:", best)
    for n in models:
        r = test_res[n]
        print(f"{n:20s} acc={r['accuracy']:.3f} prec={r['precision']:.3f} "
              f"rec={r['recall']:.3f} f1={r['f1']:.3f} cm={r['confusion_matrix']}")

    joblib.dump({"pipeline": fitted[best], "name": best,
                 "X_test": X_test, "y_test": y_test,
                 "medians": X.median().to_dict()}, "best_model.joblib")

    summary = {
        "n_rows": int(len(df)),
        "missing": {k: int(v) for k, v in df.isnull().sum().items() if v},
        "class_counts": {str(k): int(v) for k, v in df["target"].value_counts().items()},
        "sex_counts": {str(int(k)): int(v) for k, v in df["sex"].value_counts().items()},
        "cv": cv_res, "test": test_res, "best_model": best,
        "rf_grid": {"params": best_params, "cv_recall": best_rec, "test": tuned_test},
        "importance": importance.to_dict(),
    }
    with open("results.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)


if __name__ == "__main__":
    main()
