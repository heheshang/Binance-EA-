"""高级特征工程 — 50+ 特征：技术指标 + 滞后特征 + 滚动统计 + K线形态 + 波动聚集 + 时序"""
import logging
import numpy as np
import pandas as pd
import ta

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """特征工程：从 K线数据生成 50+ 预测特征"""

    def __init__(self, config: dict):
        self.config = config.get("features", {})

    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算全部特征"""
        if df.empty or len(df) < 200:
            logger.warning("K线数据不足，无法计算特征")
            return df

        import warnings
        warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

        df = df.copy()
        for col in ["open", "high", "low", "close", "volume"]:
            if col not in df.columns:
                raise ValueError(f"缺少必要列: {col}")

        # ============================================
        # 1. 基础价格特征
        # ============================================
        df["high_low"] = df["high"] - df["low"]
        df["close_open"] = df["close"] - df["open"]
        df["close_open_pct"] = df["close_open"] / df["open"]
        df["body_top"] = df[["open", "close"]].max(axis=1)
        df["body_bottom"] = df[["open", "close"]].min(axis=1)
        df["body_size"] = df["body_top"] - df["body_bottom"]
        df["body_size_pct"] = df["body_size"] / df["close"]
        df["upper_wick"] = df["high"] - df["body_top"]
        df["lower_wick"] = df["body_bottom"] - df["low"]
        df["upper_wick_pct"] = df["upper_wick"] / df["close"]
        df["lower_wick_pct"] = df["lower_wick"] / df["close"]

        # ============================================
        # 2. 收益率特征（多种时间尺度 + 滞后）
        # ============================================
        returns_windows = [1, 2, 3, 4, 6, 8, 12, 16, 24, 48]
        for w in returns_windows:
            df[f"ret_{w}h"] = df["close"].pct_change(w)

        # 对数收益率
        log_ret_windows = [1, 4, 24]
        for w in log_ret_windows:
            df[f"log_ret_{w}h"] = np.log(df["close"] / df["close"].shift(w))

        # ============================================
        # 3. 滚动统计特征（均值、标准差、偏度、峰度）
        # ============================================
        roll_windows = [4, 8, 12, 24, 48, 96]
        for w in roll_windows:
            ret = df["close"].pct_change(1)
            df[f"ret_mean_{w}h"] = ret.rolling(w).mean()
            df[f"ret_std_{w}h"] = ret.rolling(w).std()
            df[f"ret_skew_{w}h"] = ret.rolling(w).skew()
            df[f"ret_kurt_{w}h"] = ret.rolling(w).kurt()

        # ============================================
        # 4. 波动聚集特征
        # ============================================
        for w in roll_windows:
            ret = df["close"].pct_change(1)
            df[f"volatility_{w}h"] = ret.rolling(w).std()
            df[f"vol_squared_{w}h"] = (ret ** 2).rolling(w).mean()
            df[f"vol_ratio_{w}h"] = (
                df[f"volatility_{w}h"] / df[f"volatility_{w}h"].rolling(w * 4).mean()
            )

        # ATR 比率
        df["atr_14"] = ta.volatility.average_true_range(df["high"], df["low"], df["close"], window=14)
        df["atr_pct"] = df["atr_14"] / df["close"]
        df["atr_ratio_14"] = df["atr_14"] / df["atr_14"].rolling(50).mean()

        # ============================================
        # 5. 均线系统（多周期 + 偏离度）
        # ============================================
        ma_windows = [5, 10, 20, 30, 50, 100, 200]
        for w in ma_windows:
            df[f"ma_{w}"] = ta.trend.sma_indicator(df["close"], window=w)
            df[f"ma_dist_{w}"] = (df["close"] - df[f"ma_{w}"]) / df[f"ma_{w}"]
            df[f"ma_slope_{w}"] = df[f"ma_{w}"].pct_change(4)

        # EMA
        for w in [8, 21, 55]:
            df[f"ema_{w}"] = ta.trend.ema_indicator(df["close"], window=w)
            df[f"ema_dist_{w}"] = (df["close"] - df[f"ema_{w}"]) / df[f"ema_{w}"]

        # 均线交叉
        df["ma_cross_10_30"] = df["ma_10"] / df["ma_30"]
        df["ma_cross_20_50"] = df["ma_20"] / df["ma_50"]
        df["ma_cross_50_100"] = df["ma_50"] / df["ma_100"]

        # ============================================
        # 6. RSI 系统（多周期 + 背离）
        # ============================================
        for w in [6, 14, 21]:
            df[f"rsi_{w}"] = ta.momentum.rsi(df["close"], window=w)
            df[f"rsi_ma_{w}"] = df[f"rsi_{w}"].rolling(5).mean()
            df[f"rsi_div_{w}"] = df[f"rsi_{w}"] - df[f"rsi_ma_{w}"]

        df["rsi_oversold"] = (df["rsi_14"] < 30).astype(int)
        df["rsi_overbought"] = (df["rsi_14"] > 70).astype(int)

        # ============================================
        # 7. MACD 系统
        # ============================================
        macd = ta.trend.MACD(df["close"])
        df["macd"] = macd.macd()
        df["macd_signal"] = macd.macd_signal()
        df["macd_diff"] = macd.macd_diff()
        df["macd_hist_ratio"] = df["macd_diff"] / (df["macd"].rolling(50).std() + 1e-10)
        df["macd_slope"] = df["macd_diff"].pct_change(4)
        df["macd_cross_signal"] = (df["macd"] > df["macd_signal"]).astype(int).diff()

        # ============================================
        # 8. 布林带系统
        # ============================================
        bb = ta.volatility.BollingerBands(df["close"], window=20, window_dev=2)
        df["bb_high"] = bb.bollinger_hband()
        df["bb_mid"] = bb.bollinger_mavg()
        df["bb_low"] = bb.bollinger_lband()
        df["bb_width"] = (df["bb_high"] - df["bb_low"]) / df["bb_mid"]
        df["bb_position"] = (df["close"] - df["bb_low"]) / (df["bb_high"] - df["bb_low"] + 1e-10)
        df["bb_width_change"] = df["bb_width"].pct_change(4)
        df["bb_break_high"] = (df["close"] > df["bb_high"]).astype(int)
        df["bb_break_low"] = (df["close"] < df["bb_low"]).astype(int)

        # ============================================
        # 9. 成交量特征
        # ============================================
        vol_windows = [5, 10, 20, 50]
        for w in vol_windows:
            df[f"vol_ma_{w}"] = df["volume"].rolling(w).mean()
            df[f"vol_ratio_{w}"] = df["volume"] / (df[f"vol_ma_{w}"] + 1)

        df["vol_change"] = df["volume"].pct_change(1)
        df["vol_std_ratio"] = df["volume"] / (df["volume"].rolling(50).std() + 1)
        df["vol_trend_4h"] = df["volume"].rolling(4).mean() / (df["volume"].rolling(48).mean() + 1)

        # 价量关系
        df["close_vol_corr_8h"] = (df["close"].pct_change(1) * df["volume"]).rolling(8).mean()
        df["close_vol_corr_24h"] = (df["close"].pct_change(1) * df["volume"]).rolling(24).mean()

        # OBV (On-Balance Volume)
        obv = (np.sign(df["close"].diff()) * df["volume"]).cumsum()
        df["obv"] = obv
        df["obv_ma_10"] = obv.rolling(10).mean()
        df["obv_ratio"] = obv / (obv.rolling(10).mean() + 1)
        df["obv_divergence"] = (df["close"].pct_change(10) - obv.pct_change(10)).rank(pct=True)

        # ============================================
        # 10. K线形态特征（增强版）
        # ============================================
        body = df["body_size"]
        upper = df["upper_wick"]
        lower = df["lower_wick"]
        full_range = df["high_low"] + 1e-10

        # Doji
        df["doji"] = (body / full_range < 0.1).astype(int)
        df["doji_long_legged"] = ((body / full_range < 0.15) & (upper / full_range > 0.5) & (lower / full_range > 0.5)).astype(int)

        # Hammer / Shooting Star
        df["hammer"] = ((lower / full_range > 0.6) & (body / full_range < 0.3) & (upper / full_range < 0.1)).astype(int)
        df["shooting_star"] = ((upper / full_range > 0.6) & (body / full_range < 0.3) & (lower / full_range < 0.1)).astype(int)

        # Marubozu (光头光脚)
        df["marubozu"] = ((upper / full_range < 0.05) & (lower / full_range < 0.05) & (body / full_range > 0.8)).astype(int)
        df["marubozu_bull"] = (df["marubozu"] & (df["close"] > df["open"])).astype(int)
        df["marubozu_bear"] = (df["marubozu"] & (df["close"] < df["open"])).astype(int)

        # 连续K线形态（需要shift）
        df["engulfing_bull"] = (
            (df["close"].shift(1) < df["open"].shift(1)) &   # 前一根阴线
            (df["close"] > df["open"]) &                       # 当前阳线
            (df["open"] < df["close"].shift(1)) &              # 当前开盘低于前收盘
            (df["close"] > df["open"].shift(1))                # 当前收盘高于前开盘
        ).astype(int)

        df["engulfing_bear"] = (
            (df["close"].shift(1) > df["open"].shift(1)) &
            (df["close"] < df["open"]) &
            (df["open"] > df["close"].shift(1)) &
            (df["close"] < df["open"].shift(1))
        ).astype(int)

        # ============================================
        # 11. 多周期特征（高阶）
        # ============================================
        # 价格相对于过去N根K线的位置
        for w in [20, 50, 100]:
            rolling_high = df["high"].rolling(w).max()
            rolling_low = df["low"].rolling(w).min()
            df[f"price_pos_{w}h"] = (df["close"] - rolling_low) / (rolling_high - rolling_low + 1e-10)

        # N-period high/low breaking
        for w in [20, 50]:
            df[f"new_high_{w}h"] = (df["high"] == df["high"].rolling(w).max()).astype(int)
            df[f"new_low_{w}h"] = (df["low"] == df["low"].rolling(w).min()).astype(int)

        # 趋势强度
        df["adx_14"] = ta.trend.adx(df["high"], df["low"], df["close"], window=14)
        df["adx_trending"] = (df["adx_14"] > 25).astype(int)

        # 价格加速
        df["acceleration"] = df["ret_4h"] - df["ret_16h"]

        # ============================================
        # 12. 时序特征（周期模式）
        # ============================================
        if isinstance(df.index, pd.DatetimeIndex):
            df["hour"] = df.index.hour
            df["day_of_week"] = df.index.dayofweek
            # 亚洲/欧洲/美洲交易时段
            df["session_asia"] = ((df["hour"] >= 0) & (df["hour"] < 8)).astype(int)
            df["session_europe"] = ((df["hour"] >= 8) & (df["hour"] < 16)).astype(int)
            df["session_america"] = ((df["hour"] >= 16) | (df["hour"] < 0)).astype(int)
            # 周期编码
            df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
            df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
            df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
            df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

        # ============================================
        # 移除 NaN（滚动窗口产生的头部）
        # ============================================
        before = len(df)
        df.dropna(inplace=True)
        after = len(df)
        logger.info(f"特征计算完成: {after}/{before}行 ({after-before}行NaN已移除), "
                     f"特征列: {len([c for c in df.columns if c not in ['open','high','low','close','volume']])}")

        return df

    @staticmethod
    def create_target(df: pd.DataFrame, horizon: int = 4, threshold: float = 0.005) -> pd.DataFrame:
        """创建预测目标：未来 horizon 根K线的方向

        Args:
            horizon: 预测未来多少根K线
            threshold: 涨跌幅阈值（超过此值才算 UP/DOWN）

        Returns:
            带 target / target_num 列的 DataFrame
        """
        df = df.copy()
        future_return = df["close"].shift(-horizon) / df["close"] - 1

        df["target"] = "FLAT"
        df.loc[future_return > threshold, "target"] = "UP"
        df.loc[future_return < -threshold, "target"] = "DOWN"

        target_map = {"UP": 2, "FLAT": 1, "DOWN": 0}
        df["target_num"] = df["target"].map(target_map)

        # 目标分布统计
        counts = df["target"].value_counts()
        logger.info(f"目标分布: UP={counts.get('UP',0)}, FLAT={counts.get('FLAT',0)}, DOWN={counts.get('DOWN',0)}")

        df = df.iloc[:-horizon]
        return df

    @staticmethod
    def create_target_dynamic(
        df: pd.DataFrame,
        horizon: int = 4,
        atr_multiplier: float = 0.5,
        min_threshold: float = 0.002,
    ) -> pd.DataFrame:
        """动态阈值目标工程（基于 ATR 自适应市场波动）

        在低波动市场用较小阈值、高波动市场用较大阈值
        """
        df = df.copy()
        atr = ta.volatility.average_true_range(df["high"], df["low"], df["close"], window=14)
        dynamic_threshold = (atr / df["close"]).rolling(50).mean() * atr_multiplier
        dynamic_threshold = dynamic_threshold.clip(lower=min_threshold, upper=0.02)
        dynamic_threshold = dynamic_threshold.fillna(min_threshold)

        future_return = df["close"].shift(-horizon) / df["close"] - 1

        df["target"] = "FLAT"
        df.loc[future_return > dynamic_threshold, "target"] = "UP"
        df.loc[future_return < -dynamic_threshold, "target"] = "DOWN"

        target_map = {"UP": 2, "FLAT": 1, "DOWN": 0}
        df["target_num"] = df["target"].map(target_map)

        counts = df["target"].value_counts()
        logger.info(f"动态目标分布: UP={counts.get('UP',0)}, FLAT={counts.get('FLAT',0)}, "
                     f"DOWN={counts.get('DOWN',0)}, 阈值范围=[{min_threshold:.3f},0.02]")

        df = df.iloc[:-horizon]
        return df
