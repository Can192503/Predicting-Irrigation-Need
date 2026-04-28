"""Project configuration."""

TARGET_COL = "Irrigation_Need"
ID_COL = "id"

BEST_PUBLIC_SCORE = 0.96653

CATBOOST_PARAMS = {
    "loss_function": "MultiClass",
    "eval_metric": "TotalF1",
    "iterations": 1000,
    "learning_rate": 0.05,
    "depth": 6,
    "random_seed": 42,
    "verbose": 200,
    "auto_class_weights": "Balanced",
}
