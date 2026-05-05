"""Phase2-D: 集成模型 — 多模型投票/平均"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


class EnsemblePredictor:
    """
    集成预测器 — 训练 N 个不同种子的 LightGBM 模型

    支持:
    - 硬投票 (hard): 每个模型投一票，多数胜出
    - 软投票 (soft): 平均概率，取 argmax
    """

    def __init__(
        self,
        n_models: int = 5,
        voting: str = "soft",
        base_params: Optional[dict] = None,
        random_seeds: Optional[list[int]] = None,
    ):
        self.n_models = n_models
        self.voting = voting.lower()
        self.models: list[dict] = []  # [{model, params, seed, accuracy}]

        if random_seeds is None:
            self.random_seeds = [42 + i * 37 for i in range(n_models)]
        else:
            self.random_seeds = random_seeds
            self.n_models = len(random_seeds)

        if base_params is None:
            self.base_params = {
                "objective": "multiclass",
                "num_class": 3,
                "metric": "multi_logloss",
                "boosting_type": "gbdt",
                "verbose": -1,
                "class_weight": "balanced",
                "num_leaves": 63,
                "max_depth": 8,
                "learning_rate": 0.03,
                "feature_fraction": 0.7,
                "bagging_fraction": 0.7,
                "bagging_freq": 5,
                "min_child_samples": 20,
                "lambda_l1": 0.1,
                "lambda_l2": 0.3,
            }
        else:
            self.base_params = {**base_params}

        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(["DOWN", "FLAT", "UP"])

    def train(self, X_train: pd.DataFrame, y_train: np.ndarray,
              X_val: pd.DataFrame, y_val: np.ndarray,
              num_boost_round: int = 800,
              early_stopping_rounds: int = 80) -> list[dict]:
        """训练 N 个模型"""
        from sklearn.metrics import accuracy_score

        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        self.models = []

        for i, seed in enumerate(self.random_seeds):
            params = {**self.base_params, "random_state": seed, "verbose": -1}

            model = lgb.train(
                params,
                train_data,
                valid_sets=[val_data],
                num_boost_round=num_boost_round,
                callbacks=[lgb.early_stopping(early_stopping_rounds), lgb.log_evaluation(0)],
            )

            y_pred = np.argmax(model.predict(X_val), axis=1)
            acc = accuracy_score(y_val, y_pred)

            self.models.append({
                "model": model,
                "seed": seed,
                "val_accuracy": float(acc),
                "best_iteration": model.best_iteration,
            })

            logger.info(f"集成模型 [{i + 1}/{self.n_models}] seed={seed}: "
                         f"val_acc={acc:.4f}, iter={model.best_iteration}")

        val_accs = [m["val_accuracy"] for m in self.models]
        logger.info(f"\n集成训练完成: {self.n_models} 模型, "
                     f"平均验证准确率 {np.mean(val_accs):.4f} ± {np.std(val_accs):.4f}")

        return self.models

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        集成预测

        Returns:
            预测类别索引 (0=DOWN, 1=FLAT, 2=UP)
        """
        if not self.models:
            raise ValueError("模型未训练，请先调用 train()")

        all_probas = []
        for m in self.models:
            proba = m["model"].predict(X)
            all_probas.append(proba)

        avg_proba = np.mean(all_probas, axis=0)

        if self.voting == "hard":
            # 每个模型投票
            votes = np.argmax(all_probas, axis=2)  # (n_models, n_samples)
            predictions = np.apply_along_axis(lambda x: np.bincount(x, minlength=3).argmax(), axis=0, arr=votes)
        else:
            # 软投票（默认）
            predictions = np.argmax(avg_proba, axis=1)

        return predictions

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """返回平均概率 (n_samples, 3)"""
        if not self.models:
            raise ValueError("模型未训练，请先调用 train()")

        all_probas = []
        for m in self.models:
            all_probas.append(m["model"].predict(X))

        return np.mean(all_probas, axis=0)

    def predict_with_confidence(self, X: pd.DataFrame) -> dict:
        """
        完整预测输出

        Returns:
            {
                "predictions": [...],        # 类别名
                "confidences": [...],        # 最高概率
                "up_probas": [...],
                "down_probas": [...],
                "flat_probas": [...],
                "agreement": [...]           # 模型间一致性 (0~1)
            }
        """
        probas = self.predict_proba(X)
        predictions = np.argmax(probas, axis=1)
        confidences = np.max(probas, axis=1)

        # 一致性: 每个模型投票相同的比例
        if self.voting == "hard":
            all_votes = np.argmax([m["model"].predict(X) for m in self.models], axis=2)
            agreement = np.mean(
                all_votes == predictions[np.newaxis, :], axis=0
            )
        else:
            # 对于软投票，计算各模型 argmax 的一致性
            all_votes = np.argmax([m["model"].predict(X) for m in self.models], axis=2)
            agreement = np.mean(
                all_votes == predictions[np.newaxis, :], axis=0
            )

        return {
            "predictions": self.label_encoder.inverse_transform(predictions).tolist(),
            "confidences": confidences.tolist(),
            "up_probas": probas[:, 2].tolist(),
            "down_probas": probas[:, 0].tolist(),
            "flat_probas": probas[:, 1].tolist(),
            "agreement": agreement.tolist(),
        }

    def get_model_info(self) -> dict:
        """返回集成模型信息"""
        return {
            "n_models": len(self.models),
            "voting": self.voting,
            "seeds": self.random_seeds,
            "model_accuracies": [m["val_accuracy"] for m in self.models],
            "mean_accuracy": float(np.mean([m["val_accuracy"] for m in self.models])) if self.models else 0,
        }
