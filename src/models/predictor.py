"""AI 价格方向预测模型 (LightGBM v2 — 增强版)"""
import os
import json
import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.features.technical import FeatureEngineer

logger = logging.getLogger(__name__)


class PricePredictor:
    """价格方向预测器 v2 — 支持动态阈值、特征选择、集成预测"""

    def __init__(self, config: dict):
        self.config = config
        self.model_config = config.get("model", {})
        self.lgb_config = self.model_config.get("lightgbm", {})

        self.model: Optional[lgb.Booster] = None
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(["DOWN", "FLAT", "UP"])

        self.feature_engineer = FeatureEngineer(config)

        model_dir = Path("data/models")
        model_dir.mkdir(parents=True, exist_ok=True)

        # 支持多交易对的独立模型
        symbol = config.get("binance", {}).get("symbol", "BTCUSDT")
        self.model_path = model_dir / f"lightgbm_model_{symbol}_v2.pkl"
        self.metadata_path = model_dir / f"model_metadata_{symbol}_v2.json"

        self._feature_names: list[str] = []
        self._train_metrics: dict = {}
        # 记录低重要性特征，可在预测时跳过
        self._low_importance_features: list[str] = []

    def _get_feature_cols(self, df: pd.DataFrame) -> list:
        """获取特征列（排除原始 OHLCV 和目标列）"""
        exclude = {"open", "high", "low", "close", "volume", "target", "target_num"}
        return [c for c in df.columns if c not in exclude]

    def prepare_features_and_target(
        self, df: pd.DataFrame, use_dynamic_threshold: bool = True
    ) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """从原始 K线数据提取特征和标签"""
        df = self.feature_engineer.compute_all(df)
        if df.empty:
            return pd.DataFrame(), None

        lookback = self.model_config.get("lookback_hours", 48)
        if len(df) < lookback + 100:
            logger.warning(f"数据不足({len(df)}), 需要至少 {lookback+100} 条")
            return pd.DataFrame(), None

        # 目标创建
        horizon = self.model_config.get("target_horizon", 4)
        if use_dynamic_threshold:
            threshold = self.model_config.get("threshold_pct", 0.003)
            atr_mult = self.model_config.get("dynamic_threshold_multiplier", 0.5)
            df = FeatureEngineer.create_target_dynamic(
                df, horizon=horizon, atr_multiplier=atr_mult, min_threshold=threshold
            )
        else:
            threshold = self.model_config.get("threshold_pct", 0.005)
            df = FeatureEngineer.create_target(df, horizon=horizon, threshold=threshold)

        feature_cols = self._get_feature_cols(df)
        X = df[feature_cols].copy()
        y = df["target"].copy()

        self._feature_names = feature_cols
        return X, y

    def train(self, df: pd.DataFrame, use_dynamic_threshold: bool = True) -> dict:
        """训练 LightGBM 模型 v2 — 增长序列预测器"""
        logger.info("=" * 60)
        logger.info("开始训练 LightGBM v2 ...")
        logger.info("=" * 60)

        X, y = self.prepare_features_and_target(df, use_dynamic_threshold)
        if X.empty:
            return {"status": "error", "message": "训练数据为空"}

        logger.info(f"特征维度: {X.shape}, 样本数: {len(X)}")
        logger.info(f"特征列表 (前10): {self._feature_names[:10]}...")
        logger.info(f"特征总数: {len(self._feature_names)}")

        y_encoded = self.label_encoder.transform(y)

        # 时序划分（时间序列必须按顺序）
        n = len(X)
        test_size = self.model_config.get("train", {}).get("test_size", 0.15)
        val_size = self.model_config.get("train", {}).get("validation_size", 0.10)
        # 预留中间验证集用于 early stopping

        n_test = int(n * test_size)
        n_val = int(n * val_size)
        n_train = n - n_test - n_val

        # 训练集：最早的数据
        X_train = X.iloc[:n_train]
        y_train = y_encoded[:n_train]

        # 验证集：中间数据（用于早停）
        X_val = X.iloc[n_train:n_train + n_val]
        y_val = y_encoded[n_train:n_train + n_val]

        # 测试集：最新数据（模拟未来）
        X_test = X.iloc[n_train + n_val:]
        y_test = y_encoded[n_train + n_val:]

        logger.info(f"划分: 训练 {len(X_train)} | 验证 {len(X_val)} | 测试 {len(X_test)}")

        # ============ 优化后的 LightGBM 参数 ============
        params = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "boosting_type": "gbdt",
            "num_leaves": self.lgb_config.get("num_leaves", 63),
            "max_depth": self.lgb_config.get("max_depth", 8),
            "learning_rate": self.lgb_config.get("learning_rate", 0.03),
            "feature_fraction": self.lgb_config.get("feature_fraction", 0.7),
            "bagging_fraction": self.lgb_config.get("bagging_fraction", 0.7),
            "bagging_freq": 5,
            "min_child_samples": self.lgb_config.get("min_child_samples", 20),
            "min_child_weight": self.lgb_config.get("min_child_weight", 5.0),
            "lambda_l1": self.lgb_config.get("lambda_l1", 0.1),
            "lambda_l2": self.lgb_config.get("lambda_l2", 0.3),
            "min_split_gain": self.lgb_config.get("min_split_gain", 0.01),
            "verbose": -1,
            "random_state": 42,
            "n_jobs": -1,
            "class_weight": self.lgb_config.get("class_weight", "balanced"),
        }

        logger.info(f"LightGBM 参数: num_leaves={params['num_leaves']}, "
                     f"max_depth={params['max_depth']}, "
                     f"lr={params['learning_rate']}, "
                     f"l1={params['lambda_l1']}, l2={params['lambda_l2']}")

        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        early_stop = self.lgb_config.get("early_stopping_rounds", 80)
        n_estimators = self.lgb_config.get("n_estimators", 800)

        self.model = lgb.train(
            params,
            train_data,
            valid_sets=[val_data],
            num_boost_round=n_estimators,
            callbacks=[
                lgb.early_stopping(early_stop),
                lgb.log_evaluation(100),
            ],
        )

        # ============ 测试集评估 ============
        y_pred_proba = self.model.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)

        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        cr = classification_report(y_test, y_pred, target_names=["DOWN", "FLAT", "UP"])

        logger.info(f"测试集准确率: {accuracy:.4f}")
        logger.info(f"混淆矩阵:\n{cm}")
        logger.info(f"分类报告:\n{cr}")

        # ============ 特征重要性 ============
        importance_df = pd.DataFrame(
            {"feature": self._feature_names, "importance": self.model.feature_importance()}
        ).sort_values("importance", ascending=False)

        logger.info("特征重要性 TOP 15:")
        for i, row in importance_df.head(15).iterrows():
            logger.info(f"  {row['feature']}: {row['importance']}")

        # 标记低重要性特征（< 5% 最大重要性）
        max_imp = importance_df["importance"].max()
        self._low_importance_features = importance_df[
            importance_df["importance"] < max_imp * 0.01
        ]["feature"].tolist()
        if self._low_importance_features:
            logger.info(f"低重要性特征 ({len(self._low_importance_features)} 个) 已标记")

        # 保存特征重要性
        symbol = self.config.get("binance", {}).get("symbol", "BTCUSDT")
        importance_df.to_csv(f"data/models/feature_importance_{symbol}.csv", index=False)

        metrics = {
            "status": "success",
            "accuracy": float(accuracy),
            "accuracy_baseline": max(
                np.mean(y_test == 0), np.mean(y_test == 1), np.mean(y_test == 2)
            ),
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "test_samples": len(X_test),
            "features": len(self._feature_names),
            "low_importance_features": len(self._low_importance_features),
            "best_iteration": self.model.best_iteration,
            "top_features": importance_df.head(15).to_dict("records"),
            "confusion_matrix": cm.tolist(),
            "classification_report": cr,
        }
        self._train_metrics = metrics

        self._save_model()
        logger.info(f"✅ 训练完成！测试准确率: {accuracy:.2%}")
        return metrics

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """预测价格方向"""
        if self.model is None:
            if not self._load_model():
                return df

        df = self.feature_engineer.compute_all(df)

        if not self._feature_names:
            logger.error("特征名列表为空，无法预测")
            return df

        missing = [c for c in self._feature_names if c not in df.columns]
        if missing:
            logger.warning(f"缺失 {len(missing)}/{len(self._feature_names)} 个特征: {missing[:5]}...")
            return df

        X = df[self._feature_names].copy()
        X = X.ffill().fillna(0)

        y_proba = self.model.predict(X)
        y_pred = np.argmax(y_proba, axis=1)

        df["prediction"] = self.label_encoder.inverse_transform(y_pred)
        df["pred_up_proba"] = y_proba[:, 2]
        df["pred_down_proba"] = y_proba[:, 0]
        df["pred_flat_proba"] = y_proba[:, 1]
        df["pred_confidence"] = np.max(y_proba, axis=1)

        # 信号强度（净多概率）
        df["signal_strength"] = df["pred_up_proba"] - df["pred_down_proba"]

        return df

    def predict_latest_signal(
        self, df: pd.DataFrame, threshold: float = 0.55
    ) -> Optional[dict]:
        """获取最新数据的交易信号"""
        df_result = self.predict(df)
        if df_result.empty or "prediction" not in df_result.columns:
            return None

        last = df_result.iloc[-1]
        if last["pred_confidence"] < threshold:
            return {
                "signal": "FLAT",
                "confidence": float(last["pred_confidence"]),
                "up_prob": float(last["pred_up_proba"]),
                "down_prob": float(last["pred_down_proba"]),
                "signal_strength": float(last["signal_strength"]),
                "timestamp": str(df_result.index[-1]),
                "reason": f"置信度 {last['pred_confidence']:.2%} < 阈值 {threshold:.0%}",
            }

        return {
            "signal": last["prediction"],
            "confidence": float(last["pred_confidence"]),
            "up_prob": float(last["pred_up_proba"]),
            "down_prob": float(last["pred_down_proba"]),
            "signal_strength": float(last["signal_strength"]),
            "timestamp": str(df_result.index[-1]),
            "reason": (
                f"AI v2 预测{'上涨' if last['prediction'] == 'UP' else '下跌'}, "
                f"置信度 {last['pred_confidence']:.2%}"
            ),
        }

    def _save_model(self):
        if self.model is None:
            return
        with open(self.model_path, "wb") as f:
            pickle.dump(
                {
                    "model": self.model,
                    "feature_names": self._feature_names,
                    "label_encoder": self.label_encoder,
                    "train_metrics": self._train_metrics,
                    "low_importance_features": self._low_importance_features,
                    "config": self.config,
                },
                f,
            )
        metadata = {
            "saved_at": datetime.now().isoformat(),
            "accuracy": self._train_metrics.get("accuracy"),
            "features": len(self._feature_names),
            "best_iteration": self.model.best_iteration if self.model else None,
            "low_importance_features": len(self._low_importance_features),
        }
        with open(self.metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"模型已保存到 {self.model_path}")

    def _load_model(self) -> bool:
        if not self.model_path.exists():
            # 尝试旧版 v2 无 symbol 路径
            symbol = self.config.get("binance", {}).get("symbol", "BTCUSDT")
            old_path = Path(f"data/models/lightgbm_model_{symbol}_v2.pkl")
            if old_path.exists():
                return self._load_from_path(old_path)
            # 尝试通用旧版
            old_path = Path("data/models/lightgbm_model.pkl")
            if old_path.exists():
                return self._load_from_path(old_path)
            logger.warning(f"模型文件不存在: {self.model_path}")
            return False
        try:
            return self._load_from_path(self.model_path)
        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            return False

    def _load_from_path(self, path: Path) -> bool:
        """从指定路径加载模型"""
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            self.model = data["model"]
            self._feature_names = data.get("feature_names", [])
            self.label_encoder = data.get("label_encoder", self.label_encoder)
            self._train_metrics = data.get("train_metrics", {})
            self._low_importance_features = data.get("low_importance_features", [])
            logger.info(f"已加载模型 {path.name}，准确率: {self._train_metrics.get('accuracy', 'N/A')}")
            return True
        except Exception as e:
            logger.error(f"加载模型 {path} 失败: {e}")
            return False

    def get_model_info(self) -> dict:
        info = {
            "version": "v2",
            "loaded": self.model is not None,
            "model_path": str(self.model_path),
            "features": self._feature_names[:15] if self._feature_names else [],
            "feature_count": len(self._feature_names),
            "low_importance_count": len(self._low_importance_features),
            "train_metrics": self._train_metrics,
        }
        if self.model:
            info["num_trees"] = self.model.num_trees()
        return info
