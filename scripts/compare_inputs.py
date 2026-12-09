"""Check whether the web form can drop inputs the model barely uses.

Retrains gradient boosting without distance_km, gender, and log_city_pop
(one at a time, then in combination) and compares them on the validation split.
The test set is not touched.

Usage:
    python scripts/compare_inputs.py
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config.paths import REPORTS_DIR, TRAIN_FILE, VAL_FILE  # noqa: E402
from model.schema import CATEGORICAL_FEATURES, TARGET  # noqa: E402
from train_model import SEED, choose_threshold, scores  # noqa: E402

# the 13 numeric inputs from Iteration 2, in their original order
NUMERIC_V2 = [
    "amt", "log_amt", "hour", "day_of_week", "is_night", "age", "distance_km", "log_city_pop",
    "secs_since_last_txn", "txn_count_1h", "txn_count_24h", "amt_sum_24h", "amt_to_card_mean",
]
FEATURES_V2 = NUMERIC_V2 + CATEGORICAL_FEATURES

RUNS = {
    "all 15 inputs": [],
    "no distance_km": ["distance_km"],
    "no gender": ["gender"],
    "no log_city_pop": ["log_city_pop"],
    "no distance or city_pop": ["distance_km", "log_city_pop"],
    "no distance, gender, or city_pop": ["distance_km", "gender", "log_city_pop"],
}


def boosting(drop):
    num = [f for f in NUMERIC_V2 if f not in drop]
    cat = [f for f in CATEGORICAL_FEATURES if f not in drop]
    return Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ])),
        ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                               class_weight="balanced", random_state=SEED)),
    ])


def main():
    train = pd.read_csv(TRAIN_FILE, usecols=FEATURES_V2 + [TARGET])
    val = pd.read_csv(VAL_FILE, usecols=FEATURES_V2 + [TARGET])

    results = {}
    for name, drop in RUNS.items():
        start = time.time()
        model = boosting(drop).fit(train[FEATURES_V2], train[TARGET])
        proba = model.predict_proba(val[FEATURES_V2])[:, 1]
        threshold = choose_threshold(val[TARGET], proba)
        results[name] = {"dropped": drop, "threshold": round(threshold, 4),
                         **scores(val[TARGET], proba, threshold)}
        r = results[name]
        print(f"{name:34s} PR-AUC {r['pr_auc']:.4f} | threshold {threshold:.3f} -> "
              f"recall {r['recall']:.1%}, precision {r['precision']:.1%}, "
              f"missed {r['missed_fraud']}, false alarms {r['false_alarms']} ({time.time() - start:.0f}s)")

    out = REPORTS_DIR / "input_comparison.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
