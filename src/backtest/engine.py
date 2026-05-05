"""回测引擎 v2 — 支持 AI+传统融合策略 + 市场状态 + 动态仓位"""
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.strategy.strategy import Strategy
from src.models.predictor import PricePredictor

logger = logging.getLogger(__name__)


class TradePosition:
    """持仓信息"""
    def __init__(self, side: str, entry_price: float, quantity: float, entry_time, stop_loss: float, take_profit: float):
        self.side = side
        self.entry_price = entry_price
        self.quantity = quantity
        self.entry_time = entry_time
        self.highest_price = entry_price
        self.stop_loss = stop_loss
        self.take_profit = take_profit


@dataclass
class BacktestResult:
    """回测结果"""
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    total_pnl: float = 0.0
    total_pnl_pct: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0
    final_capital: float = 0.0
    initial_capital: float = 0.0
    trades: list[dict] = field(default_factory=list)
    equity_curve: list[dict] = field(default_factory=list)
    monthly_returns: dict = field(default_factory=dict)


class BacktestEngine:
    """回测引擎 v2"""

    def __init__(self, config: dict):
        self.config = config
        bt_cfg = config.get("backtest", {})
        self.initial_capital = bt_cfg.get("initial_capital", 10000)
        self.trading_fee = bt_cfg.get("trading_fee_percent", 0.001)
        self.slippage = bt_cfg.get("slippage_percent", 0.0005)
        self.start_date = bt_cfg.get("start_date", "2024-01-01")
        self.end_date = bt_cfg.get("end_date", "2025-12-31")

        self.predictor = PricePredictor(config)
        self.strategy = Strategy(config)

    def run(self, df: pd.DataFrame) -> BacktestResult:
        """运行完整回测"""
        logger.info("=" * 60)
        logger.info("开始回测 v2 (AI + 传统指标集成)...")
        logger.info(f"数据范围: {df.index[0]} ~ {df.index[-1]}")
        logger.info(f"数据条数: {len(df)}")

        # 日期过滤
        mask = (df.index >= self.start_date) & (df.index <= self.end_date)
        df = df[mask].copy()
        logger.info(f"过滤后: {len(df)} 条")

        if df.empty:
            logger.error("过滤后无数据")
            return BacktestResult()

        # 获取 AI 预测（包含 50+ 特征）
        logger.info("计算特征和 AI 预测...")
        df = self.predictor.predict(df)
        if df.empty or "prediction" not in df.columns:
            logger.error("预测失败")
            return BacktestResult()

        logger.info(f"预测完成，特征列: {len([c for c in df.columns if c not in ['open','high','low','close','volume']])}")

        # 执行回测
        result = self._simulate(df)
        self._print_summary(result)
        return result

    def _simulate(self, df: pd.DataFrame) -> BacktestResult:
        """核心回测循环 — 逐K线模拟"""
        capital = self.initial_capital
        peak_capital = capital
        result = BacktestResult(initial_capital=self.initial_capital)
        open_positions: list[TradePosition] = []

        equity_curve = []
        trades = []

        # 每日盈亏跟踪（风控用）
        last_date = None
        daily_pnl_pct = 0.0

        # 回测窗口：需要滚动计算特征，用完整 df 但逐行模拟
        for i in range(len(df)):
            row = df.iloc[i]
            timestamp = df.index[i]
            current_price = row["close"]

            # 检查日期变更
            current_date = timestamp.date() if hasattr(timestamp, 'date') else str(timestamp)[:10]
            if last_date is not None and current_date != last_date:
                daily_pnl_pct = 0.0  # 新一天重置
            last_date = current_date

            # ==================== 平仓检查 ====================
            remaining_positions = []
            for pos in open_positions:
                # 更新最高价（用于追踪止损）
                if current_price > pos.highest_price:
                    pos.highest_price = current_price

                should_exit, exit_reason = self.strategy.should_exit(
                    entry_price=pos.entry_price,
                    current_price=current_price,
                    highest_price=pos.highest_price,
                    direction=pos.side,
                )

                if should_exit:
                    pnl, pnl_pct_val = self._close_position(pos, current_price, exit_reason)
                    capital += pnl

                    trade_record = {
                        "entry_time": str(pos.entry_time),
                        "exit_time": str(timestamp),
                        "side": pos.side,
                        "entry_price": round(pos.entry_price, 2),
                        "exit_price": round(current_price, 2),
                        "quantity": round(pos.quantity, 6),
                        "pnl": round(pnl, 2),
                        "pnl_pct": round(pnl_pct_val, 4),
                        "exit_reason": exit_reason,
                    }
                    trades.append(trade_record)

                    if pnl > 0:
                        result.winning_trades += 1
                    else:
                        result.losing_trades += 1

                    daily_pnl_pct += pnl_pct_val
                else:
                    remaining_positions.append(pos)

            open_positions = remaining_positions

            # ==================== 开仓信号 ====================
            if "prediction" in row and "pred_confidence" in row:
                # 构建 AI 信号字典
                ai_signal = {
                    "signal": row["prediction"],
                    "confidence": float(row["pred_confidence"]),
                    "up_prob": float(row.get("pred_up_proba", 0.33)),
                    "down_prob": float(row.get("pred_down_proba", 0.33)),
                }

                # 当前回撤
                current_equity = capital + sum(
                    p.quantity * current_price for p in open_positions
                )
                drawdown = (peak_capital - current_equity) / peak_capital if peak_capital > 0 else 0

                # 策略评估（融合 AI + 传统 + 市场状态 + 风控）
                decision = self.strategy.evaluate_signal(
                    df=df.iloc[max(0, i - 200):i + 1],  # 传入最近 200 根 K 线
                    ai_signal=ai_signal,
                    current_positions=len(open_positions),
                    daily_pnl_pct=daily_pnl_pct,
                    current_drawdown=drawdown,
                )

                if decision["action"] in ("BUY", "SELL") and len(open_positions) < self.strategy.max_positions:
                    # 计算下单量
                    pos_size = capital * decision["position_size"]
                    quantity = pos_size / current_price
                    side = "LONG" if decision["action"] == "BUY" else "SHORT"

                    # 滑点
                    slip = current_price * (1 + self.slippage if side == "LONG" else 1 - self.slippage)

                    stop_loss_price = slip * (1 - self.strategy.stop_loss if side == "LONG" else 1 + self.strategy.stop_loss)
                    take_profit_price = slip * (1 + self.strategy.take_profit if side == "LONG" else 1 - self.strategy.take_profit)

                    pos = TradePosition(
                        side=side,
                        entry_price=slip,
                        quantity=quantity,
                        entry_time=timestamp,
                        stop_loss=stop_loss_price,
                        take_profit=take_profit_price,
                    )
                    open_positions.append(pos)

                    # 扣除手续费
                    fee = quantity * slip * self.trading_fee
                    capital -= fee

                    logger.debug(
                        f"[{timestamp}] {side} @ {slip:.2f}, "
                        f"Qty={quantity:.6f}, $={pos_size:.2f}, "
                        f"SL={stop_loss_price:.2f}, TP={take_profit_price:.2f}, "
                        f"理由: {decision['reason']}"
                    )

            # ==================== 权益曲线 ====================
            position_value = sum(p.quantity * current_price for p in open_positions)
            total_equity = capital + position_value

            # 记录（每日一次）
            if not equity_curve or str(equity_curve[-1]["timestamp"])[:10] != str(timestamp)[:10]:
                equity_curve.append({
                    "timestamp": str(timestamp),
                    "capital": round(capital, 2),
                    "position_value": round(position_value, 2),
                    "total_equity": round(total_equity, 2),
                    "positions": len(open_positions),
                })

            # 更新峰值
            if total_equity > peak_capital:
                peak_capital = total_equity

        # ==================== 回测结束 — 强制平仓 ====================
        if open_positions:
            final_price = df["close"].iloc[-1]
            for pos in open_positions:
                pnl, pnl_pct = self._close_position(pos, final_price, "回测结束平仓")
                capital += pnl
                trades.append({
                    "entry_time": str(pos.entry_time),
                    "exit_time": str(df.index[-1]),
                    "side": pos.side,
                    "entry_price": round(pos.entry_price, 2),
                    "exit_price": round(final_price, 2),
                    "quantity": round(pos.quantity, 6),
                    "pnl": round(pnl, 2),
                    "pnl_pct": round(pnl_pct, 4),
                    "exit_reason": "回测结束平仓",
                })
                if pnl > 0:
                    result.winning_trades += 1
                else:
                    result.losing_trades += 1

        # ==================== 统计计算 ====================
        result.total_trades = len(trades)
        result.trades = trades
        result.final_capital = capital
        result.total_pnl = capital - self.initial_capital
        result.total_pnl_pct = result.total_pnl / self.initial_capital
        result.win_rate = result.winning_trades / result.total_trades if result.total_trades > 0 else 0

        # 盈亏分析
        winning_pnls = [t["pnl"] for t in trades if t["pnl"] > 0]
        losing_pnls = [t["pnl"] for t in trades if t["pnl"] <= 0]
        result.avg_win = np.mean(winning_pnls) if winning_pnls else 0
        result.avg_loss = abs(np.mean(losing_pnls)) if losing_pnls else 0
        total_profit = sum(winning_pnls) if winning_pnls else 0
        total_loss = abs(sum(losing_pnls)) if losing_pnls else 0
        result.profit_factor = total_profit / total_loss if total_loss > 0 else float("inf")

        # 最大回撤
        equity_values = [e["total_equity"] for e in equity_curve]
        running_max = 0
        max_dd = 0.0
        for v in equity_values:
            if v > running_max:
                running_max = v
            dd = (running_max - v) / running_max if running_max > 0 else 0
            max_dd = max(max_dd, dd)
        result.max_drawdown_pct = max_dd

        # 夏普比率 & 索提诺比率
        if len(equity_values) > 1:
            pnl_series = pd.Series(equity_values).pct_change().dropna()
            if len(pnl_series) > 40:
                # 年化（1h K线，每年约 8760 根）
                annual_factor = np.sqrt(8760 / len(pnl_series))
                mean_ret = pnl_series.mean()
                std_ret = pnl_series.std()
                neg_std = pnl_series[pnl_series < 0].std()

                if std_ret > 0:
                    result.sharpe_ratio = mean_ret / std_ret * annual_factor * np.sqrt(len(pnl_series))
                if neg_std > 0:
                    result.sortino_ratio = mean_ret / neg_std * annual_factor * np.sqrt(len(pnl_series))

        result.equity_curve = equity_curve
        return result

    def _close_position(self, pos: TradePosition, exit_price: float, reason: str) -> tuple:
        """平仓计算"""
        if pos.side == "LONG":
            raw_pnl = pos.quantity * (exit_price - pos.entry_price)
        else:
            raw_pnl = pos.quantity * (pos.entry_price - exit_price)

        pnl_pct = raw_pnl / (pos.quantity * pos.entry_price) if pos.quantity * pos.entry_price > 0 else 0
        fee = pos.quantity * exit_price * (self.trading_fee + self.slippage)
        pnl = raw_pnl - fee

        return pnl, pnl_pct

    def _print_summary(self, result: BacktestResult):
        """打印回测摘要"""
        logger.info("=" * 60)
        logger.info("📊  回测结果 v2")
        logger.info("=" * 60)
        logger.info(f"  初始资金:    ${result.initial_capital:,.2f}")
        logger.info(f"  最终资金:    ${result.final_capital:,.2f}")
        logger.info(f"  总收益:      {result.total_pnl_pct:+.2%} (${result.total_pnl:+.2f})")
        logger.info(f"  总交易:      {result.total_trades}")
        logger.info(f"  胜率:        {result.win_rate:.1%}")
        logger.info(f"  收益因子:    {result.profit_factor:.2f}")
        logger.info(f"  平均盈利:    ${result.avg_win:.2f}")
        logger.info(f"  平均亏损:    ${result.avg_loss:.2f}")
        logger.info(f"  最大回撤:    {result.max_drawdown_pct:.2%}")
        logger.info(f"  夏普比率:    {result.sharpe_ratio:.3f}")
        logger.info(f"  索提诺比率:  {result.sortino_ratio:.3f}")
        logger.info("=" * 60)

    def result_to_dataframe(self, result: BacktestResult) -> pd.DataFrame:
        """回测结果转 DataFrame"""
        if not result.equity_curve:
            return pd.DataFrame()
        df = pd.DataFrame(result.equity_curve)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df.set_index("timestamp", inplace=True)
        return df
