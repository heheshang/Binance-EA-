"""Phase2-A: Optuna 超参搜索 — LightGBM 参数优化"""

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)


def default_search_space(trial) -> dict:
    """默认 LightGBM 搜索空间"""
    return {
        "num_leaves": trial.suggest_int("num_leaves", 16, 128),
        "max_depth": trial.suggest_int("max_depth", 4, 15),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 0.95),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 0.95),
        "bagging_freq": trial.suggest_int("bagging_freq", 1, 10),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
        "lambda_l1": trial.suggest_float("lambda_l1", 0.0, 2.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 0.0, 2.0),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.1),
    }


def run_optuna_hpo(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int = 50,
    search_space_fn=None,
    class_weight: str = "balanced",
    n_jobs: int = -1,
    **extra_params,
) -> tuple[dict, dict]:
    """
    Optuna 超参搜索 — 最小化验证集 multi_logloss

    Returns:
        (best_params, trial_results)
        trial_results = {"best_trial": N, "best_logloss": X, "all_trials": [...], "param_history": {...}}
    """
    import optuna

    if search_space_fn is None:
        search_space_fn = default_search_space

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    def objective(trial):
        params = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "boosting_type": "gbdt",
            "verbose": -1,
            "class_weight": class_weight,
            "feature_pre_filter": False,
            "n_jobs": n_jobs,
            "random_state": 42 + trial.number,
            **search_space_fn(trial),
            **extra_params,
        }
        model = lgb.train(
            params,
            train_data,
            valid_sets=[val_data],
            num_boost_round=500,
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
        )
        return model.best_score["valid_0"]["multi_logloss"]

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=20),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    # Re-build best params with fixed objective params
    best_params_full = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "verbose": -1,
        "class_weight": class_weight,
        "feature_pre_filter": False,
        "n_jobs": n_jobs,
        "random_state": 42,
        **best_params,
        **extra_params,
    }

    # Final evaluation on validation set
    final_model = lgb.train(
        best_params_full,
        train_data,
        valid_sets=[val_data],
        num_boost_round=1000,
        callbacks=[lgb.early_stopping(80), lgb.log_evaluation(0)],
    )
    y_pred = np.argmax(final_model.predict(X_val), axis=1)
    val_acc = accuracy_score(y_val, y_pred)

    logger.info(f"\n{'=' * 60}")
    logger.info(f"Optuna HPO 完成! {n_trials} trials")
    logger.info(f"最佳验证集 logloss: {study.best_value:.6f}")
    logger.info(f"最佳验证集准确率: {val_acc:.4f}")
    logger.info(f"最佳参数:")
    for k, v in sorted(best_params.items()):
        logger.info(f"  {k}: {v}")
    logger.info(f"{'=' * 60}")

    trial_results = {
        "best_trial": study.best_trial.number,
        "best_logloss": study.best_value,
        "best_val_accuracy": float(val_acc),
        "all_trials": [
            {"number": t.number, "value": t.value, "params": dict(t.params)}
            for t in study.trials
        ],
    }

    return best_params_full, trial_results


def quick_param_sensitivity(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    base_params: dict,
    param_grid: dict[str, list],
) -> dict:
    """
    快速敏感性分析 — 逐个参数变化，观察 logloss 变化

    Args:
        base_params: 基础参数（包含 objective, metric 等固定项）
        param_grid: {"param_name": [value1, value2, ...]}

    Returns:
        {param_name: [(value, logloss, accuracy), ...]}
    """
    results = {}
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    for param, values in param_grid.items():
        logger.info(f"敏感性分析: {param} = {values}")
        param_results = []
        for v in values:
            params = {**base_params, param: v}
            model = lgb.train(
                params,
                train_data,
                valid_sets=[val_data],
                num_boost_round=500,
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
            )
            loss = model.best_score["valid_0"]["multi_logloss"]
            y_pred = np.argmax(model.predict(X_val), axis=1)
            acc = accuracy_score(y_val, y_pred)
            param_results.append((v, loss, float(acc)))
            logger.info(f"  {param}={v}: logloss={loss:.6f}, acc={acc:.4f}")
        results[param] = param_results

    return results
