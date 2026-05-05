"""Phase2 全流程优化脚本 — 对指定交易对运行完整优化流水线"""

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

# 确保项目根目录在路径中
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

logger = logging.getLogger("phase2_optimize")


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_config(config_path: str = "config/config.yaml") -> dict:
    path = Path(config_path)
    if not path.exists():
        logger.error(f"配置文件不存在: {path}")
        sys.exit(1)
    with open(path) as f:
        return yaml.safe_load(f)


async def run_phase2(config: dict, symbol: str, n_hpo_trials: int = 30):
    """Phase2 完整优化流水线"""
    from src.data.binance_data import BinanceDataFetcher
    from src.models.predictor import PricePredictor
    from src.optimization.optuna_hpo import run_optuna_hpo
    from src.optimization.feature_selection import run_feature_selection
    from src.optimization.timeseries_cv import ExpandingWindowCV
    from src.optimization.ensemble import EnsemblePredictor

    config["binance"]["symbol"] = symbol
    config["binance"]["max_klines"] = 20000

    print(f"\n{'=' * 70}")
    print(f"🚀 Phase2 优化流水线 — {symbol}")
    print(f"{'=' * 70}")

    # ============ Step 0: 获取数据 ============
    t0 = time.time()
    print(f"\n📥 [0/5] 获取 {symbol} 20000 K线...")
    async with BinanceDataFetcher(config) as fetcher:
        df = await fetcher.fetch_klines(limit=20000, no_cache=False)
    if df is None or df.empty:
        logger.error("获取数据失败")
        return
    print(f"✅ {len(df)} 条, {str(df.index[0])[:10]} ~ {str(df.index[-1])[:10]} ({time.time()-t0:.1f}s)")

    # ============ Step 1: 基础特征 + 训练 ============
    print(f"\n🧠 [1/5] 基础特征计算 + 模型训练...")
    predictor = PricePredictor(config)
    base_result = predictor.train(df)
    base_acc = base_result.get("accuracy", 0)
    print(f"✅ 基础准确率: {base_acc:.4f}")

    # Load feature importance
    imp_path = Path(f"data/models/feature_importance_{symbol}.csv")
    if imp_path.exists():
        df_importance = pd.read_csv(imp_path)
    else:
        logger.error("特征重要性文件未生成")
        return

    # 获取带特征的数据
    X_full, y_full = predictor.prepare_features_and_target(df)
    if X_full.empty:
        logger.error("特征数据为空")
        return
    y_encoded = predictor.label_encoder.transform(y_full)

    # ============ Step 1.5: 时序划分 ============
    n = len(X_full)
    n_test = int(n * 0.15)
    n_val = int(n * 0.10)
    n_train = n - n_test - n_val
    X_train, yt_train = X_full.iloc[:n_train], y_encoded[:n_train]
    X_val, yt_val = X_full.iloc[n_train:n_train + n_val], y_encoded[n_train:n_train + n_val]
    X_test, yt_test = X_full.iloc[n_train + n_val:], y_encoded[n_train + n_val:]
    print(f"  划分: 训练 {len(X_train)} | 验证 {len(X_val)} | 测试 {len(X_test)}")

    # ============ Step 2: 特征选择 ============
    print(f"\n🔬 [2/5] 特征选择...")
    fs_result = run_feature_selection(X_full, df_importance,
                                      correlation_threshold=0.95,
                                      importance_min_ratio=0.01)
    print(f"✅ {fs_result['original_count']} → {fs_result['after_correlation']} 特征")

    # ============ Step 3: 时序 CV ============
    print(f"\n📊 [3/5] 时序交叉验证 (扩展窗口)...")
    
    # 用基础参数做 CV 基准
    base_params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "verbose": -1,
        "class_weight": "balanced",
        "n_jobs": -1,
        "num_leaves": 63,
        "max_depth": 8,
        "learning_rate": 0.03,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.7,
        "bagging_freq": 5,
        "min_child_samples": 20,
        "lambda_l1": 0.1,
        "lambda_l2": 0.3,
        "random_state": 42,
    }
    
    cv = ExpandingWindowCV(n_folds=3)
    cv_result = cv.evaluate(X_full, y_encoded, base_params)
    print(f"✅ 基准 CV: {cv_result.get('mean_test_accuracy', 0):.4f} ± {cv_result.get('std_test_accuracy', 0):.4f}")

    # ============ Step 4: Optuna HPO ============
    print(f"\n🎯 [4/5] Optuna 超参搜索 ({n_hpo_trials} trials)...")
    best_params, hpo_result = run_optuna_hpo(
        X_train, yt_train,
        X_val, yt_val,
        n_trials=n_hpo_trials,
        class_weight="balanced",
    )
    print(f"✅ 最佳 val_logloss: {hpo_result['best_logloss']:.6f}")
    print(f"✅ 最佳 val_accuracy: {hpo_result.get('best_val_accuracy', 0):.4f}")

    # 用优化后参数重新做 CV
    print(f"\n📊 [4b/5] 优化后 CV...")
    opt_cv_params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "verbose": -1,
        "class_weight": "balanced",
        "n_jobs": -1,
        "random_state": 42,
        **{k: v for k, v in best_params.items() if k not in ("objective", "num_class", "metric", "boosting_type", "verbose", "class_weight", "n_jobs", "random_state")},
    }
    opt_cv_result = cv.evaluate(X_full, y_encoded, opt_cv_params)
    print(f"✅ 优化后 CV: {opt_cv_result.get('mean_test_accuracy', 0):.4f} ± {opt_cv_result.get('std_test_accuracy', 0):.4f}")

    # ============ Step 5: 集成模型 ============
    print(f"\n🤖 [5/5] 集成模型 (5-member ensemble)...")
    ensemble = EnsemblePredictor(
        n_models=5,
        voting="soft",
        base_params=opt_cv_params,
    )
    ensemble.train(X_train, yt_train, X_val, yt_val)
    ensemble_info = ensemble.get_model_info()
    print(f"✅ 集成平均准确率: {ensemble_info['mean_accuracy']:.4f}")

    # 测试集评估
    ensemble_test_probas = ensemble.predict_proba(X_test)
    ensemble_pred = np.argmax(ensemble_test_probas, axis=1)
    from sklearn.metrics import accuracy_score
    ensemble_test_acc = accuracy_score(yt_test, ensemble_pred)
    print(f"✅ 集成测试准确率: {ensemble_test_acc:.4f}")

    # 对比：单一最优种子在测试集上
    single_model = lgb.train(
        opt_cv_params,
        lgb.Dataset(X_train, label=yt_train),
        valid_sets=[lgb.Dataset(X_val, label=yt_val)],
        num_boost_round=800,
        callbacks=[lgb.early_stopping(80), lgb.log_evaluation(0)],
    )
    single_pred = np.argmax(single_model.predict(X_test), axis=1)
    single_test_acc = accuracy_score(yt_test, single_pred)

    # ============ 汇总报告 ============
    print(f"\n{'=' * 70}")
    print(f"📋 Phase2 优化报告 — {symbol}")
    print(f"{'=' * 70}")
    print(f"  {'指标':<25} {'基准':<20} {'优化后':<20}")
    print(f"  {'-'*25} {'-'*20} {'-'*20}")
    print(f"  {'测试准确率':<25} {base_acc:<20.4f} {ensemble_test_acc:<20.4f}")
    print(f"  {'CV 准确率 (mean)':<25} {cv_result['mean_test_accuracy']:<20.4f} {opt_cv_result['mean_test_accuracy']:<20.4f}")
    print(f"  {'CV 准确率 (std)':<25} {cv_result['std_test_accuracy']:<20.4f} {opt_cv_result['std_test_accuracy']:<20.4f}")
    print(f"  {'单一模型测试':<25} {'N/A':<20} {single_test_acc:<20.4f}")
    print(f"  {'集成模型测试':<25} {'N/A':<20} {ensemble_test_acc:<20.4f}")
    print(f"  {'特征数':<25} {fs_result['original_count']:<20} {fs_result['after_correlation']:<20}")
    print(f"  {'总耗时':<25} {time.time() - t0:<20.1f}s")

    # 保存报告
    report = {
        "symbol": symbol,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_time_s": time.time() - t0,
        "data_points": len(df),
        "baseline": {
            "test_accuracy": base_acc,
        },
        "feature_selection": fs_result,
        "cv_baseline": {
            "mean_accuracy": cv_result["mean_test_accuracy"],
            "std_accuracy": cv_result["std_test_accuracy"],
            "fold_accuracies": cv_result["fold_accuracies"],
        },
        "hpo": {
            "n_trials": n_hpo_trials,
            "best_logloss": hpo_result["best_logloss"],
            "best_val_accuracy": hpo_result.get("best_val_accuracy", 0),
            "best_params": best_params,
        },
        "cv_optimized": {
            "mean_accuracy": opt_cv_result["mean_test_accuracy"],
            "std_accuracy": opt_cv_result["std_test_accuracy"],
            "fold_accuracies": opt_cv_result["fold_accuracies"],
        },
        "ensemble": {
            "n_models": ensemble_info["n_models"],
            "mean_val_accuracy": ensemble_info["mean_accuracy"],
            "model_accuracies": ensemble_info["model_accuracies"],
            "test_accuracy": ensemble_test_acc,
        },
        "single_model_test_accuracy": single_test_acc,
        "feature_count": {
            "original": fs_result["original_count"],
            "selected": fs_result["after_correlation"],
        },
    }

    report_dir = Path("data/optimization_reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"phase2_report_{symbol}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n📝 报告已保存: {report_path}")

    # 保存最佳参数到 config 备选
    opt_params_path = report_dir / f"best_params_{symbol}.yaml"
    with open(opt_params_path, "w") as f:
        yaml.dump({"lightgbm": {k: v for k, v in best_params.items()
                                 if k not in ("objective", "num_class", "metric",
                                               "boosting_type", "verbose", "class_weight",
                                               "n_jobs", "random_state")}},
                   f, default_flow_style=False)
    print(f"📝 最佳参数已保存: {opt_params_path}")

    print(f"\n{'=' * 70}")
    print(f"🏁 Phase2 完成! 耗时 {time.time()-t0:.1f}s")
    print(f"{'=' * 70}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Phase2 模型优化流水线")
    parser.add_argument("--symbol", default="BTCUSDT", help="交易对")
    parser.add_argument("--config", default="config/config.yaml", help="配置文件")
    parser.add_argument("--trials", type=int, default=30, help="Optuna trials 数")
    parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()

    setup_logging(args.log_level)
    config = load_config(args.config)
    asyncio.run(run_phase2(config, args.symbol, args.trials))


if __name__ == "__main__":
    main()
