"""Resume-friendly CatBoost seed averaging script.

Usage
-----
python src/seed_averaging_resume.py --data-dir . --n-splits 3 --seeds 42 101
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from config import CATBOOST_PARAMS, ID_COL, TARGET_COL
from features import build_clean_features, get_categorical_feature_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=".")
    parser.add_argument("--output-dir", type=str, default="outputs_seed_avg")
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 777])
    return parser.parse_args()


def seed_file_paths(seed: int, cache_dir: Path) -> dict[str, Path]:
    return {
        "oof": cache_dir / f"oof_proba_seed_{seed}.npy",
        "test": cache_dir / f"test_proba_seed_{seed}.npy",
        "meta": cache_dir / f"meta_seed_{seed}.json",
    }


def is_seed_completed(seed: int, cache_dir: Path) -> bool:
    paths = seed_file_paths(seed, cache_dir)
    return all(path.exists() for path in paths.values())


def load_seed_result(seed: int, cache_dir: Path):
    paths = seed_file_paths(seed, cache_dir)
    oof = np.load(paths["oof"])
    test_proba = np.load(paths["test"])
    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    return oof, test_proba, meta


def save_seed_result(seed: int, oof_proba, test_proba, meta, cache_dir: Path) -> None:
    paths = seed_file_paths(seed, cache_dir)
    np.save(paths["oof"], oof_proba)
    np.save(paths["test"], test_proba)
    paths["meta"].write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    cache_dir = output_dir / f"cache_{args.n_splits}fold"
    cache_dir.mkdir(parents=True, exist_ok=True)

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

    all_seed_scores = []

    for seed in args.seeds:
        if is_seed_completed(seed, cache_dir):
            print(f"Seed {seed} already completed. Skipping.")
            _, _, meta = load_seed_result(seed, cache_dir)
            all_seed_scores.append(meta)
            continue

        print(f"\n========== SEED {seed} ==========")
        skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=seed)

        oof_proba_seed = np.zeros((len(X), len(label_encoder.classes_)))
        test_proba_seed = np.zeros((len(X_test), len(label_encoder.classes_)))
        fold_scores_seed: list[float] = []

        for fold, (train_idx, valid_idx) in enumerate(skf.split(X, y), 1):
            X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
            y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]

            params = dict(CATBOOST_PARAMS)
            params["random_seed"] = seed

            model = CatBoostClassifier(**params)
            model.fit(
                X_train,
                y_train,
                cat_features=cat_features,
                eval_set=(X_valid, y_valid),
                use_best_model=True,
            )

            valid_proba = model.predict_proba(X_valid)
            test_fold_proba = model.predict_proba(X_test)

            oof_proba_seed[valid_idx] = valid_proba
            test_proba_seed += test_fold_proba / args.n_splits

            valid_preds = np.argmax(valid_proba, axis=1)
            fold_score = float(balanced_accuracy_score(y_valid, valid_preds))
            fold_scores_seed.append(fold_score)
            print(f"Seed {seed} Fold {fold} BA: {fold_score:.6f}")

        seed_oof_preds = np.argmax(oof_proba_seed, axis=1)
        seed_oof_score = float(balanced_accuracy_score(y, seed_oof_preds))
        meta = {
            "seed": int(seed),
            "n_splits": int(args.n_splits),
            "mean_fold_ba": float(np.mean(fold_scores_seed)),
            "std_fold_ba": float(np.std(fold_scores_seed)),
            "oof_ba": seed_oof_score,
            "fold_scores": fold_scores_seed,
        }

        save_seed_result(seed, oof_proba_seed, test_proba_seed, meta, cache_dir)
        all_seed_scores.append(meta)

    completed_seeds = []
    loaded_oof = []
    loaded_test = []
    loaded_scores = []

    for seed in args.seeds:
        if is_seed_completed(seed, cache_dir):
            oof_seed, test_seed, meta = load_seed_result(seed, cache_dir)
            completed_seeds.append(seed)
            loaded_oof.append(oof_seed)
            loaded_test.append(test_seed)
            loaded_scores.append(meta)

    seed_scores_df = pd.DataFrame(loaded_scores).sort_values("seed").reset_index(drop=True)
    seed_scores_df.to_csv(output_dir / "seed_scores.csv", index=False)

    avg_oof_proba = np.mean(loaded_oof, axis=0)
    avg_test_proba = np.mean(loaded_test, axis=0)

    avg_oof_preds = np.argmax(avg_oof_proba, axis=1)
    avg_oof_ba = float(balanced_accuracy_score(y, avg_oof_preds))
    print("Completed seeds:", completed_seeds)
    print(f"Seed averaging OOF BA: {avg_oof_ba:.6f}")

    avg_test_preds = np.argmax(avg_test_proba, axis=1)
    avg_test_labels = label_encoder.inverse_transform(avg_test_preds)

    submission = pd.DataFrame({
        ID_COL: test[ID_COL],
        TARGET_COL: avg_test_labels,
    })
    submission_path = output_dir / f"submission_seed_avg_{len(completed_seeds)}seeds_{args.n_splits}fold.csv"
    submission.to_csv(submission_path, index=False)
    print(f"Submission saved to: {submission_path}")


if __name__ == "__main__":
    main()
