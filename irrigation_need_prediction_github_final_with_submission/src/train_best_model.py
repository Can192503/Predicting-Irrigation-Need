"""Train the final 5-fold CatBoost model and create a submission file.

Usage
-----
python src/train_best_model.py --data-dir .
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from config import CATBOOST_PARAMS, ID_COL, TARGET_COL
from features import build_clean_features, get_categorical_feature_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=".", help="Folder containing train.csv and test.csv")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Folder to save outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")

    label_encoder = LabelEncoder()
    train["target_encoded"] = label_encoder.fit_transform(train[TARGET_COL])

    X = train.drop(columns=[TARGET_COL, "target_encoded", ID_COL])
    y = train["target_encoded"]
    X_test = test.drop(columns=[ID_COL])

    X = build_clean_features(X)
    X_test = build_clean_features(X_test)

    cat_features = get_categorical_feature_indices(X)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_preds = np.zeros(len(X), dtype=int)
    test_preds_proba = np.zeros((len(X_test), len(label_encoder.classes_)))
    fold_scores: list[float] = []

    for fold, (train_idx, valid_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]

        model = CatBoostClassifier(**CATBOOST_PARAMS)
        model.fit(
            X_train,
            y_train,
            cat_features=cat_features,
            eval_set=(X_valid, y_valid),
            use_best_model=True,
        )

        valid_preds = model.predict(X_valid).astype(int).flatten()
        oof_preds[valid_idx] = valid_preds

        score = balanced_accuracy_score(y_valid, valid_preds)
        fold_scores.append(score)
        print(f"Fold {fold} balanced accuracy: {score:.6f}")

        test_preds_proba += model.predict_proba(X_test) / skf.n_splits

    mean_score = float(np.mean(fold_scores))
    std_score = float(np.std(fold_scores))

    print("\nFold scores:", fold_scores)
    print(f"Mean balanced accuracy: {mean_score:.6f}")
    print(f"Std balanced accuracy: {std_score:.6f}")

    cm = confusion_matrix(y, oof_preds)
    cm_df = pd.DataFrame(cm, index=label_encoder.classes_, columns=label_encoder.classes_)
    cm_df.to_csv(output_dir / "confusion_matrix.csv", index=True)

    report = classification_report(y, oof_preds, target_names=label_encoder.classes_)
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    (output_dir / "cv_summary.txt").write_text(
        f"Fold scores: {fold_scores}\nMean BA: {mean_score:.6f}\nStd BA: {std_score:.6f}\n",
        encoding="utf-8",
    )

    test_pred_labels_encoded = np.argmax(test_preds_proba, axis=1)
    test_pred_labels = label_encoder.inverse_transform(test_pred_labels_encoded)

    submission = pd.DataFrame({
        ID_COL: test[ID_COL],
        TARGET_COL: test_pred_labels,
    })
    submission_path = output_dir / "submission_catboost_best.csv"
    submission.to_csv(submission_path, index=False)
    print(f"Submission saved to: {submission_path}")


if __name__ == "__main__":
    main()
