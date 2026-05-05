"""Phase2-C: 时序交叉验证 — 扩展窗口 CV"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score

logger = logging.getLogger(__name__)


class ExpandingWindowCV:
    """
    扩展窗口时序交叉验证

    划分方式:
        Fold 1: train [0:50%], val [50:60%], test [60:100%]
        Fold 2: train [0:60%], val [60:70%], test [70:100%]
        Fold 3: train [0:70%], val [70:80%], test [80:100%]
    """

    def __init__(
        self,
        n_folds: int = 3,
        val_ratio: float = 0.10,
        test_ratio: float = 0.20,
        min_train_ratio: float = 0.50,
    ):
        self.n_folds = n_folds
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.min_train_ratio = min_train_ratio

    def split(self, n_samples: int) -> list[dict]:
        """
        生成 CV fold 划分

        Returns:
            [{"fold": 0, "train": (start, end), "val": (start, end), "test": (start, end)}, ...]
        """
        folds = []
        val_size = int(n_samples * self.val_ratio)
        test_size = int(n_samples * self.test_ratio)

        for i in range(self.n_folds):
            # 渐进式扩展训练集
            train_end_ratio = self.min_train_ratio + i * (1.0 - self.min_train_ratio) / self.n_folds
            train_end = int(n_samples * train_end_ratio)

            val_start = train_end
            val_end = min(val_start + val_size, n_samples)

            test_start = val_end
            test_end = min(test_start + test_size, n_samples)

            if test_end - test_start < 100:
                logger.warning(f"Fold {i}: 测试集太小 ({test_end - test_start})，跳过")
                continue

            folds.append({
                "fold": i,
                "train": (0, train_end),
                "val": (val_start, val_end),
                "test": (test_start, test_end),
            })
            logger.debug(f"Fold {i}: train [0:{train_end}] ({train_end}), "
                         f"val [{val_start}:{val_end}] ({val_end - val_start}), "
                         f"test [{test_start}:{test_end}] ({test_end - test_start})")

        return folds

    def evaluate(
        self,
        X: pd.DataFrame,
        y_encoded: np.ndarray,
        base_params: dict,
        num_boost_round: int = 800,
        early_stopping_rounds: int = 80,
    ) -> dict:
        """
        运行扩展窗口 CV 并返回汇总

        Returns:
            {
                "n_folds": N,
                "fold_results": [
                    {"fold": N, "val_logloss": X, "test_accuracy": X, ...}
                ],
                "mean_test_accuracy": X,
                "std_test_accuracy": X,
                "mean_val_logloss": X,
                "fold_accuracies": [...]
            }
        """
        folds = self.split(len(X))
        if not folds:
            return {"n_folds": 0, "fold_results": [], "mean_test_accuracy": 0, "std_test_accuracy": 0}

        fold_results = []
        params = {**base_params, "verbose": -1}

        for fold_info in folds:
            f = fold_info["fold"]
            tr_s, tr_e = fold_info["train"]
            vl_s, vl_e = fold_info["val"]
            te_s, te_e = fold_info["test"]

            X_tr, y_tr = X.iloc[tr_s:tr_e], y_encoded[tr_s:tr_e]
            X_vl, y_vl = X.iloc[vl_s:vl_e], y_encoded[vl_s:vl_e]
            X_te, y_te = X.iloc[te_s:te_e], y_encoded[te_s:te_e]

            train_data = lgb.Dataset(X_tr, label=y_tr)
            val_data = lgb.Dataset(X_vl, label=y_vl, reference=train_data)

            model = lgb.train(
                params,
                train_data,
                valid_sets=[val_data],
                num_boost_round=num_boost_round,
                callbacks=[lgb.early_stopping(early_stopping_rounds), lgb.log_evaluation(0)],
            )

            val_loss = model.best_score["valid_0"]["multi_logloss"]

            # 测试集评估
            y_pred = np.argmax(model.predict(X_te), axis=1)
            test_acc = accuracy_score(y_te, y_pred)

            fold_results.append({
                "fold": f,
                "train_samples": len(X_tr),
                "val_samples": len(X_vl),
                "test_samples": len(X_te),
                "val_logloss": float(val_loss),
                "test_accuracy": float(test_acc),
                "best_iteration": model.best_iteration,
            })

            logger.info(f"Fold {f}: val_logloss={val_loss:.6f}, test_acc={test_acc:.4f}, "
                         f"best_iter={model.best_iteration}")

        accuracies = [r["test_accuracy"] for r in fold_results]
        mean_acc = float(np.mean(accuracies))
        std_acc = float(np.std(accuracies))

        logger.info(f"\n{'=' * 50}")
        logger.info(f"时序 CV 结果 ({len(fold_results)} folds):")
        logger.info(f"  测试准确率: {mean_acc:.4f} ± {std_acc:.4f}")
        logger.info(f"  各 fold: {[f'{a:.4f}' for a in accuracies]}")
        logger.info(f"{'=' * 50}")

        return {
            "n_folds": len(fold_results),
            "fold_results": fold_results,
            "mean_test_accuracy": mean_acc,
            "std_test_accuracy": std_acc,
            "mean_val_logloss": float(np.mean([r["val_logloss"] for r in fold_results])),
            "fold_accuracies": accuracies,
        }
