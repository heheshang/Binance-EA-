"""Phase2-B: 特征选择 — 低重要性 + 高相关性去除"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def filter_by_importance(
    df_importance: pd.DataFrame,
    importance_col: str = "importance",
    feature_col: str = "feature",
    min_ratio: float = 0.01,
    min_abs: int = 0,
) -> list[str]:
    """
    按重要性阈值筛选特征

    Args:
        df_importance: 特征重要性表
        importance_col: 重要性列名
        feature_col: 特征名列名
        min_ratio: 保留重要性 > max_importance * min_ratio 的特征
        min_abs: 保留重要性 > min_abs 的特征（绝对阈值）

    Returns:
        保留的特征名列表
    """
    if df_importance.empty:
        return []

    max_imp = df_importance[importance_col].max()
    threshold = max(max_imp * min_ratio, min_abs)

    keep = df_importance[df_importance[importance_col] >= threshold][feature_col].tolist()
    dropped = len(df_importance) - len(keep)

    logger.info(f"重要性过滤: {len(keep)}/{len(df_importance)} 保留 (阈值 {threshold:.1f})")
    if dropped > 0:
        logger.info(f"  丢弃 {dropped} 个低重要性特征: "
                     f"{', '.join(df_importance[~df_importance[feature_col].isin(keep)][feature_col].head(10))}...")
    return keep


def filter_high_correlation(
    df_features: pd.DataFrame,
    features: list[str],
    correlation_threshold: float = 0.95,
    importance_map: Optional[dict[str, float]] = None,
) -> list[str]:
    """
    去除高相关性冗余特征

    对相关性 > threshold 的特征对，保留重要性更高的那个

    Args:
        df_features: 特征数据
        features: 候选特征列表
        correlation_threshold: 相关性阈值
        importance_map: {特征名: 重要性分数} — 用于决定保留哪个

    Returns:
        去冗余后的特征列表
    """
    if len(features) <= 1:
        return features

    # 计算相关性矩阵（取上三角）
    corr = df_features[features].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

    # 找高相关对
    high_corr_pairs = []
    for col in upper.columns:
        for idx, val in upper[col].items():
            if val > correlation_threshold:
                high_corr_pairs.append((idx, col, val))

    if not high_corr_pairs:
        logger.info(f"高相关性对: 无 (阈值 {correlation_threshold})")
        return features

    logger.info(f"高相关性对 ({len(high_corr_pairs)} 对):")
    for a, b, v in high_corr_pairs[:10]:
        logger.info(f"  {a} <-> {b}: {v:.3f}")

    # 对每对，决定保留哪个
    to_drop = set()
    for a, b, _ in high_corr_pairs:
        if a in to_drop or b in to_drop:
            continue
        if importance_map:
            imp_a = importance_map.get(a, 0)
            imp_b = importance_map.get(b, 0)
            if imp_a >= imp_b:
                to_drop.add(b)
            else:
                to_drop.add(a)
        else:
            to_drop.add(b)  # 默认保留第一个

    keep = [f for f in features if f not in to_drop]
    logger.info(f"相关性过滤: {len(keep)}/{len(features)} 保留 (丢弃 {len(to_drop)})")
    return keep


def run_feature_selection(
    df_features: pd.DataFrame,
    df_importance: pd.DataFrame,
    correlation_threshold: float = 0.95,
    importance_min_ratio: float = 0.01,
) -> dict:
    """
    完整特征选择流水线

    Returns:
        {
            "original_count": N,
            "after_importance": N,
            "after_correlation": N,
            "final_features": [...],
            "dropped": [...]
        }
    """
    feature_col = "feature"
    importance_col = "importance"

    original_features = df_importance[feature_col].tolist() if feature_col in df_importance.columns else df_features.columns.tolist()

    # Step 1: 按重要性过滤
    imp_keep = filter_by_importance(df_importance, importance_col, feature_col, min_ratio=importance_min_ratio)

    # Step 2: 高相关性过滤
    importance_map = dict(zip(df_importance[feature_col], df_importance[importance_col]))

    # 确保所有保留的特征都在 df_features 中
    valid_keep = [f for f in imp_keep if f in df_features.columns]
    final_keep = filter_high_correlation(df_features, valid_keep, correlation_threshold, importance_map)

    dropped = [f for f in original_features if f not in final_keep]

    result = {
        "original_count": len(original_features),
        "after_importance": len(imp_keep),
        "after_correlation": len(final_keep),
        "final_features": final_keep,
        "dropped": dropped,
        "dropped_count": len(dropped),
    }

    logger.info(f"\n{'=' * 50}")
    logger.info("特征选择结果:")
    logger.info(f"  原始: {result['original_count']} → "
                 f"重要性: {result['after_importance']} → "
                 f"最终: {result['after_correlation']}")
    logger.info(f"  丢弃: {result['dropped_count']}")
    logger.info(f"{'=' * 50}")

    return result
