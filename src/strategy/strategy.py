"""交易策略 v2 — AI + 传统指标集成 + 市场状态识别"""
import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MarketState:
    """市场状态识别：趋势/震荡/高波动"""

    @staticmethod
    def detect(df: pd.DataFrame) -> dict:
        """检测当前市场状态

        Returns:
            {
                "regime": "trending" | "ranging" | "volatile",
                "adx": float,
                "volatility": float,
                "volatility_percentile": float,
                "trend_strength": float,  # 均线发散度
            }
        """
        close = df["close"]

        # ADX 趋势强度
        adx = df["adx_14"].iloc[-1] if "adx_14" in df.columns else 20

        # 波动率
        recent_vol = close.pct_change().rolling(24).std().iloc[-1]
        hist_vol = close.pct_change().rolling(24).std().rolling(200).mean().iloc[-1]
        vol_ratio = recent_vol / (hist_vol + 1e-10)

        # 均线发散度（趋势一致性）
        if all(f"ma_{w}" in df.columns for w in [20, 50, 100]):
            ma20 = df["ma_20"].iloc[-1]
            ma50 = df["ma_50"].iloc[-1]
            ma100 = df["ma_100"].iloc[-1]
            divergence = abs(ma20 - ma100) / (ma100 + 1e-10)
        else:
            divergence = 0.01

        # 趋势强度
        trend_strength = min(divergence * 100, 1.0)

        # 判断市场状态
        if vol_ratio > 1.5:
            regime = "volatile"
        elif adx > 25 and trend_strength > 0.02:
            regime = "trending"
        else:
            regime = "ranging"

        return {
            "regime": regime,
            "adx": float(adx),
            "volatility_ratio": float(vol_ratio),
            "trend_strength": float(trend_strength),
        }


class TraditionalSignals:
    """传统技术指标信号系统"""

    @staticmethod
    def generate(df: pd.DataFrame) -> dict:
        """生成传统指标信号

        Returns:
            {
                "ma_signal": 1 (bull) | 0 (neutral) | -1 (bear),
                "rsi_signal": int,
                "bb_signal": int,
                "volume_signal": int,
                "ensemble": float,  # -1 ~ 1 的综合信号
            }
        """
        signals = []

        # --- MA 信号 ---
        ma_signal = 0
        if all(f"ma_{w}" in df.columns for w in [10, 30, 50]):
            last = df.iloc[-1]
            ma_signal_score = 0
            # 均线多头排列
            if last["ma_10"] > last["ma_30"] > last["ma_50"]:
                ma_signal_score += 1
                # 价格在均线上方
                if last["close"] > last["ma_10"]:
                    ma_signal_score += 0.5
            # 均线空头排列
            elif last["ma_10"] < last["ma_30"] < last["ma_50"]:
                ma_signal_score -= 1
                if last["close"] < last["ma_10"]:
                    ma_signal_score -= 0.5

            ma_signal = np.clip(ma_signal_score, -1, 1)
        signals.append(("ma", ma_signal, 0.30))

        # --- RSI 信号 ---
        rsi_signal = 0
        if "rsi_14" in df.columns:
            rsi = df["rsi_14"].iloc[-1]
            if rsi < 30:
                rsi_signal = 1  # 超卖看涨
            elif rsi < 40:
                rsi_signal = 0.5
            elif rsi > 70:
                rsi_signal = -1  # 超买看跌
            elif rsi > 60:
                rsi_signal = -0.5
            else:
                rsi_signal = 0
        signals.append(("rsi", rsi_signal, 0.20))

        # --- BB 信号 ---
        bb_signal = 0
        if "bb_position" in df.columns:
            pos = df["bb_position"].iloc[-1]
            if pos < 0.05:
                bb_signal = 1  # 触及下轨看涨
            elif pos < 0.2:
                bb_signal = 0.5
            elif pos > 0.95:
                bb_signal = -1  # 触及上轨看跌
            elif pos > 0.8:
                bb_signal = -0.5
            else:
                bb_signal = 0
        signals.append(("bb", bb_signal, 0.15))

        # --- 成交量信号 ---
        vol_signal = 0
        if "vol_ratio_20" in df.columns:
            vr = df["vol_ratio_20"].iloc[-1]
            # 放量 + 收阳 = 看涨；放量 + 收阴 = 看跌
            if vr > 1.5:
                if df["close_open_pct"].iloc[-1] > 0:
                    vol_signal = 1
                else:
                    vol_signal = -1
            elif vr > 1.2:
                if df["close_open_pct"].iloc[-1] > 0:
                    vol_signal = 0.3
                else:
                    vol_signal = -0.3
        signals.append(("vol", vol_signal, 0.15))

        # --- MACD 信号 ---
        macd_signal = 0
        if "macd_diff" in df.columns and len(df) >= 2:
            curr_macd = df["macd_diff"].iloc[-1]
            prev_macd = df["macd_diff"].iloc[-2]
            if curr_macd > 0 and prev_macd <= 0:
                macd_signal = 1  # MACD 金叉
            elif curr_macd < 0 and prev_macd >= 0:
                macd_signal = -1  # MACD 死叉
            elif curr_macd > 0:
                macd_signal = 0.3
            elif curr_macd < 0:
                macd_signal = -0.3
        signals.append(("macd", macd_signal, 0.20))

        # --- 加权融合 ---
        ensemble = sum(s * w for _, s, w in signals)
        total_weight = sum(w for _, _, w in signals)
        ensemble = ensemble / total_weight if total_weight > 0 else 0

        return {
            "ma_signal": float(ma_signal),
            "rsi_signal": float(rsi_signal),
            "bb_signal": float(bb_signal),
            "volume_signal": float(vol_signal),
            "macd_signal": float(macd_signal),
            "ensemble": float(np.clip(ensemble, -1, 1)),
        }


class Strategy:
    """交易策略 v2 — AI + 传统指标集成"""

    def __init__(self, config: dict):
        self.config = config
        self.strat_cfg = config.get("strategy", {})

        self.prediction_threshold = self.strat_cfg.get("prediction_threshold", 0.55)
        self.position_size = self.strat_cfg.get("position_size_percent", 0.03)
        self.max_positions = self.strat_cfg.get("max_positions", 3)
        self.stop_loss = self.strat_cfg.get("stop_loss_percent", 0.05)
        self.take_profit = self.strat_cfg.get("take_profit_percent", 0.10)
        self.trailing_stop = self.strat_cfg.get("trailing_stop", True)
        self.trailing_activation = self.strat_cfg.get("trailing_activation_percent", 0.03)
        self.max_daily_loss = self.strat_cfg.get("max_daily_loss_percent", 0.08)
        self.max_drawdown = self.strat_cfg.get("max_drawdown_percent", 0.15)

        # 传统信号权重（越高 → 传统信号占比越大）
        self.traditional_weight = self.strat_cfg.get("traditional_weight", 0.25)

    def evaluate_signal(
        self,
        df: pd.DataFrame,
        ai_signal: dict,
        current_positions: int,
        daily_pnl_pct: float,
        current_drawdown: float,
    ) -> dict:
        """综合评估交易信号

        Args:
            df: K线数据（需包含技术指标）
            ai_signal: AI 模型预测信号
            current_positions: 当前持仓数
            daily_pnl_pct: 今日盈亏百分比
            current_drawdown: 当前回撤

        Returns:
            {
                "action": "BUY" | "SELL" | "HOLD",
                "reason": str,
                "position_size": float,
                "confidence": float,
            }
        """
        # ============ 1. 风控检查 ============
        if daily_pnl_pct <= -self.max_daily_loss:
            return {"action": "HOLD", "reason": "达到每日最大亏损", "position_size": 0, "confidence": 0}

        if current_drawdown >= self.max_drawdown:
            return {"action": "HOLD", "reason": "达到最大回撤限制", "position_size": 0, "confidence": 0}

        if current_positions >= self.max_positions:
            return {"action": "HOLD", "reason": f"已达最大持仓 {self.max_positions}", "position_size": 0, "confidence": 0}

        # ============ 2. AI 信号解析 ============
        ai_sig = ai_signal.get("signal", "FLAT")
        ai_conf = ai_signal.get("confidence", 0)
        up_prob = ai_signal.get("up_prob", 0.33)
        down_prob = ai_signal.get("down_prob", 0.33)

        # ============ 3. 市场状态 ============
        market = MarketState.detect(df)
        regime = market["regime"]

        # ============ 4. 传统指标信号 ============
        trad = TraditionalSignals.generate(df)
        trad_ensemble = trad["ensemble"]

        # ============ 5. 集成决策 ============
        # AI 信号转为数值
        ai_num = 0
        if ai_sig == "UP" and ai_conf >= self.prediction_threshold:
            ai_num = ai_conf
        elif ai_sig == "DOWN" and ai_conf >= self.prediction_threshold:
            ai_num = -ai_conf

        # 加权融合
        combined = (
            (1 - self.traditional_weight) * ai_num
            + self.traditional_weight * trad_ensemble
        )

        # 市场状态调整
        if regime == "volatile":
            combined *= 0.5  # 高波动降低仓位
        elif regime == "trending":
            combined *= 1.2  # 趋势行情放大
        # ranging 不调整

        # ============ 6. 动态仓位管理 ============
        base_size = self.position_size
        confidence_factor = abs(combined)
        # 高置信度开更大仓位，低置信度开小仓位
        dynamic_size = base_size * np.clip(confidence_factor * 1.5, 0.3, 1.5)

        # 市场状态调整仓位
        if regime == "volatile":
            dynamic_size *= 0.5
        elif regime == "ranging":
            dynamic_size *= 0.7

        # ============ 7. 最终决策 ============
        min_signal = 0.15  # 最低信号强度（从0.2降到0.15，增加交易频率）

        if combined > min_signal:
            return {
                "action": "BUY",
                "reason": (
                    f"AI={'UP' if ai_num > 0 else 'FLAT'}({ai_conf:.0%}), "
                    f"传统={trad_ensemble:+.2f}, "
                    f"融合={combined:+.2f}, "
                    f"市场={regime}"
                ),
                "position_size": round(dynamic_size, 4),
                "confidence": float(abs(combined)),
            }
        elif combined < -min_signal:
            return {
                "action": "SELL",
                "reason": (
                    f"AI={'DOWN' if ai_num < 0 else 'FLAT'}({ai_conf:.0%}), "
                    f"传统={trad_ensemble:+.2f}, "
                    f"融合={combined:+.2f}, "
                    f"市场={regime}"
                ),
                "position_size": round(dynamic_size, 4),
                "confidence": float(abs(combined)),
            }
        else:
            return {
                "action": "HOLD",
                "reason": (
                    f"信号不足: AI={ai_sig}({ai_conf:.0%}), "
                    f"传统={trad_ensemble:+.2f}, 融合={combined:+.2f}"
                ),
                "position_size": 0,
                "confidence": float(abs(combined)),
            }

    def should_exit(
        self,
        entry_price: float,
        current_price: float,
        highest_price: float,
        direction: str,
    ) -> tuple[bool, str]:
        """判断是否需要平仓

        Returns:
            (should_exit: bool, reason: str)
        """
        if direction == "LONG":
            pnl_pct = (current_price - entry_price) / entry_price

            # 止盈
            if pnl_pct >= self.take_profit:
                return True, f"止盈 ({pnl_pct:.2%})"

            # 止损
            if pnl_pct <= -self.stop_loss:
                return True, f"止损 ({pnl_pct:.2%})"

            # 追踪止损
            if self.trailing_stop and pnl_pct >= self.trailing_activation:
                drawdown = (highest_price - current_price) / highest_price
                trail_stop = self.stop_loss * 0.8
                if drawdown >= trail_stop:
                    return True, f"追踪止损 (-{drawdown:.2%})"

        else:  # SHORT
            pnl_pct = (entry_price - current_price) / entry_price

            if pnl_pct >= self.take_profit:
                return True, f"止盈 ({pnl_pct:.2%})"

            if pnl_pct <= -self.stop_loss:
                return True, f"止损 ({pnl_pct:.2%})"

            if self.trailing_stop and pnl_pct >= self.trailing_activation:
                drawdown = (current_price - highest_price) / highest_price
                trail_stop = self.stop_loss * 0.8
                if drawdown >= trail_stop:
                    return True, f"追踪止损 (-{drawdown:.2%})"

        return False, ""
