"""Train and compare the fraud models, pick a threshold, and save the best one.

Usage:
    python scripts/train_model.py              # train on train.csv, evaluate on val.csv
    python scripts/train_model.py --sample 0.1 # quick run on 10% of the data
    python scripts/train_model.py --final      # also score the test set (only run once)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.paths import GRAPHICS_DIR, MODELS_DIR, REPORTS_DIR, TEST_FILE, TRAIN_FILE, VAL_FILE  # noqa: E402
from model.schema import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET  # noqa: E402

plt.switch_backend("Agg")

# business targets from the project charter
TARGET_RECALL = 0.80
TARGET_PRECISION = 0.50
SEED = 42


def load(path, sample=None):
    df = pd.read_csv(path, usecols=FEATURES + [TARGET])
    if sample:
        df = df.sample(frac=sample, random_state=SEED)
    return df[FEATURES], df[TARGET]


def make_models():
    logreg = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ])),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
    ])

    # same settings as Daniel's notebook (no scaling needed for trees)
    forest = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ])),
        ("clf", RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_leaf=5,
                                       class_weight="balanced", random_state=SEED, n_jobs=-1)),
    ])

    boosting = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ])),
        ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                               class_weight="balanced", random_state=SEED)),
    ])

    return {"logistic_regression": logreg, "random_forest": forest, "gradient_boosting": boosting}


def choose_threshold(y_true, proba):
    """Highest-F1 threshold that meets both targets (best F1 overall if none do)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)

    meets_targets = (recall >= TARGET_RECALL) & (precision >= TARGET_PRECISION)
    if meets_targets.any():
        best = np.argmax(np.where(meets_targets, f1, -1))
    else:
        best = np.argmax(f1)
    return float(thresholds[best])


def scores(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "recall": round(float(recall_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred)), 4),
        "caught_fraud": int(tp),
        "missed_fraud": int(fn),
        "false_alarms": int(fp),
        "correct_legit": int(tn),
    }


def plot_pr_curves(y_val, val_probas, results, best_name, threshold):
    v = results[best_name]["val"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, proba in val_probas.items():
        p, r, _ = precision_recall_curve(y_val, proba)
        ax.plot(r, p, label=f"{name} (PR-AUC {results[name]['val']['pr_auc']:.3f})")
    ax.scatter(v["recall"], v["precision"], color="black", zorder=3, label=f"chosen cutoff {threshold:.3f}")
    ax.axvline(TARGET_RECALL, color="grey", ls="--", lw=1)
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (validation)",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(GRAPHICS_DIR / "pr_curves.png", dpi=150)
    plt.close(fig)


def plot_roc_curves(y_val, val_probas, results, best_name, threshold):
    v = results[best_name]["val"]
    fpr_at_cutoff = v["false_alarms"] / (v["false_alarms"] + v["correct_legit"])
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, proba in val_probas.items():
        fpr, tpr, _ = roc_curve(y_val, proba)
        ax.plot(fpr, tpr, label=f"{name} (ROC-AUC {results[name]['val']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=1, label="random guess")
    ax.scatter(fpr_at_cutoff, v["recall"], color="black", zorder=3, label=f"chosen cutoff {threshold:.3f}")
    ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)",
           title="ROC curves (validation)", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(GRAPHICS_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion(v, best_name, threshold):
    counts = np.array([[v["caught_fraud"], v["missed_fraud"]],
                       [v["false_alarms"], v["correct_legit"]]])
    labels = [["caught", "missed"], ["false alarms", "correctly allowed"]]
    row_share = counts / counts.sum(axis=1, keepdims=True)  # color by row so the fraud row shows up

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            color = "white" if row_share[i, j] > 0.5 else "black"
            ax.text(j, i, f"{counts[i, j]:,}\n{labels[i][j]}\n({row_share[i, j]:.1%} of row)",
                    ha="center", va="center", color=color, fontsize=10)
    ax.set_xticks([0, 1], ["Predicted fraud", "Predicted legit"])
    ax.set_yticks([0, 1], [f"Actual fraud\n({counts[0].sum():,})", f"Actual legit\n({counts[1].sum():,})"])
    ax.set_title(f"Confusion matrix (validation): {best_name}, cutoff {threshold:.3f}")
    fig.tight_layout()
    fig.savefig(GRAPHICS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def feature_importance(model, X_val, y_val):
    """Permutation importance: how much val PR-AUC drops when each feature is shuffled."""
    result = permutation_importance(model, X_val, y_val, scoring="average_precision",
                                    n_repeats=5, random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({
        "feature": X_val.columns,
        "pr_auc_drop": result.importances_mean,
        "std": result.importances_std,
    }).sort_values("pr_auc_drop", ascending=False)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(imp["feature"][::-1], imp["pr_auc_drop"][::-1], xerr=imp["std"][::-1], color="#1F5FA8")
    ax.set(xlabel="Drop in PR-AUC when shuffled", title="Permutation feature importance (validation)")
    fig.tight_layout()
    fig.savefig(GRAPHICS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    return [{"feature": row.feature, "pr_auc_drop": round(float(row.pr_auc_drop), 4),
             "std": round(float(row.std), 4)} for row in imp.itertuples()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=float, help="fraction of rows to use, e.g. 0.1")
    parser.add_argument("--final", action="store_true", help="also score the test set")
    args = parser.parse_args()

    X_train, y_train = load(TRAIN_FILE, args.sample)
    X_val, y_val = load(VAL_FILE, args.sample)
    print(f"train: {len(X_train):,} rows ({y_train.sum():,} fraud) | "
          f"val: {len(X_val):,} rows ({y_val.sum():,} fraud)")

    results, fitted, val_probas = {}, {}, {}
    for name, model in make_models().items():
        start = time.time()
        model.fit(X_train, y_train)
        train_seconds = round(time.time() - start, 1)

        val_proba = model.predict_proba(X_val)[:, 1]
        train_proba = model.predict_proba(X_train)[:, 1]
        threshold = choose_threshold(y_val, val_proba)

        results[name] = {
            "threshold": round(threshold, 4),
            "train": scores(y_train, train_proba, threshold),  # compare to val to check overfitting
            "val": scores(y_val, val_proba, threshold),
            "train_seconds": train_seconds,
        }
        if hasattr(model[-1], "n_iter_"):
            results[name]["trees_used"] = int(np.max(model[-1].n_iter_))
        fitted[name] = model
        val_probas[name] = val_proba

        v, t = results[name]["val"], results[name]["train"]
        print(f"{name:20s} PR-AUC {v['pr_auc']:.3f} (train {t['pr_auc']:.3f}) | "
              f"ROC-AUC {v['roc_auc']:.3f} | threshold {threshold:.3f} -> "
              f"recall {v['recall']:.1%}, precision {v['precision']:.1%} ({train_seconds}s)")

    best_name = max(results, key=lambda n: results[n]["val"]["pr_auc"])
    best = fitted[best_name]
    best.threshold_ = results[best_name]["threshold"]  # the Flask app reads this
    print(f"\nBest on validation: {best_name} (threshold {best.threshold_})")

    summary = {
        "chosen_model": best_name,
        "target_recall": TARGET_RECALL,
        "target_precision": TARGET_PRECISION,
        "sample_fraction": args.sample,
        "models": results,
    }

    for folder in (MODELS_DIR, REPORTS_DIR, GRAPHICS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    print("Computing feature importance...")
    summary["feature_importance"] = feature_importance(best, X_val, y_val)
    print("Top inputs:", ", ".join(f["feature"] for f in summary["feature_importance"][:5]))

    if args.final:
        X_test, y_test = load(TEST_FILE, args.sample)
        summary["test"] = scores(y_test, best.predict_proba(X_test)[:, 1], best.threshold_)
        t = summary["test"]
        print(f"TEST: recall {t['recall']:.1%}, precision {t['precision']:.1%}, PR-AUC {t['pr_auc']:.3f}")

    if not args.sample:
        joblib.dump(best, MODELS_DIR / "fraud_model.joblib", compress=3)
        print(f"Saved {MODELS_DIR / 'fraud_model.joblib'}")
    (REPORTS_DIR / "model_results.json").write_text(json.dumps(summary, indent=2))

    plot_pr_curves(y_val, val_probas, results, best_name, best.threshold_)
    plot_roc_curves(y_val, val_probas, results, best_name, best.threshold_)
    plot_confusion(results[best_name]["val"], best_name, best.threshold_)
    print(f"Wrote model_results.json and charts to {GRAPHICS_DIR}")


if __name__ == "__main__":
    main()
