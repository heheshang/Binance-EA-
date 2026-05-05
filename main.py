"""Binance AI 量化交易系统 - 主入口

使用方式：
    python main.py --mode backtest    # 回测模式
    python main.py --mode paper       # 模拟交易
    python main.py --mode web         # Web Dashboard
    python main.py --mode train       # 只训练模型
    python main.py --mode optimize    # Phase2 模型优化（Optuna + 特征选择 + 集成）
"""
import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

import yaml

# 确保项目根目录在路径中
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_config(config_path: str = "config/config.yaml") -> dict:
    """加载配置文件"""
    path = Path(config_path)
    if not path.exists():
        logging.warning(f"配置文件不存在: {path}，使用默认配置")
        return {}
    with open(path) as f:
        config = yaml.safe_load(f)
    logging.info(f"配置文件已加载: {path}")
    return config


async def run_backtest(config: dict):
    """运行回测（支持指定交易对）"""
    from src.data.binance_data import BinanceDataFetcher, fetch_and_save
    from src.models.predictor import PricePredictor
    from src.backtest.engine import BacktestEngine

    symbol = config.get("binance", {}).get("symbol", "BTCUSDT")
    logging.info(f"=== 回测模式: {symbol} ===")

    # 获取数据
    async with BinanceDataFetcher(config) as fetcher:
        df = await fetcher.fetch_klines(symbol=symbol)
        if df.empty:
            logging.error(f"获取 {symbol} 数据失败")
            return

    # 训练模型
    predictor = PricePredictor(config)
    train_result = predictor.train(df)
    print(f"\n训练结果: accuracy={train_result.get('accuracy', 'N/A'):.4f}")

    # 运行回测
    engine = BacktestEngine(config)
    result = engine.run(df)

    # 输出摘要
    print("\n" + "=" * 50)
    print("📊 回测结果摘要")
    print("=" * 50)
    print(f"总交易:       {result.total_trades}")
    print(f"胜率:         {result.win_rate:.1%}")
    print(f"总收益:       ${result.total_pnl:+.2f} ({result.total_pnl_pct:+.2%})")
    print(f"初始资金:     ${result.initial_capital:,.2f}")
    print(f"最终资金:     ${result.final_capital:,.2f}")
    print(f"最大回撤:     {result.max_drawdown_pct:.2%}")
    print(f"夏普比率:     {result.sharpe_ratio:.2f}")
    print(f"盈亏比:       {result.profit_factor:.2f}")
    print(f"平均盈利:     ${result.avg_win:+.2f}")
    print(f"平均亏损:     ${result.avg_loss:+.2f}")
    print("=" * 50)

    # 保存结果
    result_df = engine.result_to_dataframe(result)
    if not result_df.empty:
        output_dir = ROOT / "data" / "backtest_results"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"result_{symbol}.csv"
        result_df.to_csv(output_path)
        print(f"\n权益曲线已保存: {output_path}")


async def run_paper_trading(config: dict):
    """模拟交易模式"""
    from src.data.binance_data import BinanceDataFetcher
    from src.models.predictor import PricePredictor
    from src.execution.trader import TradeExecutor

    logging.info("=== 模拟交易模式 ===")
    config["system"]["mode"] = "paper"

    executor = TradeExecutor(config)
    await executor.connect()

    predictor = PricePredictor(config)

    try:
        while True:
            # 获取最新数据
            async with BinanceDataFetcher(config) as fetcher:
                df = await fetcher.fetch_klines(limit=500)
                if df.empty:
                    await asyncio.sleep(60)
                    continue

            # AI 预测
            signal = predictor.predict_latest_signal(df, threshold=0.6)
            if signal and signal["signal"] != "FLAT":
                logging.info(f"信号: {signal['signal']} (置信度 {signal['confidence']:.1%})")

                # 获取账户余额
                balance = await executor.get_balance()
                logging.info(f"账户余额: ${balance['free']:.2f}")

                # 模拟下单（不上真实网络）
                decision = {
                    "action": "BUY" if signal["signal"] == "UP" else "SELL",
                    "side": "LONG" if signal["signal"] == "UP" else "SHORT",
                    "quantity": 0.001,
                    "price": 0,
                    "reason": signal.get("reason", ""),
                }
                logging.info(f"[模拟] {decision['action']} {decision['side']} - {decision['reason']}")

            await asyncio.sleep(60 * 30)  # 30分钟检查一次

    finally:
        await executor.close()


def start_web(config: dict, host: str = "127.0.0.1", port: int = 8888):
    """启动 Web 服务"""
    config["system"]["mode"] = "web"
    from src.web.dashboard import start_web
    start_web(config, host=host, port=port)


async def train_model(config: dict):
    """只训练模型（支持指定交易对）"""
    from src.data.binance_data import BinanceDataFetcher
    from src.models.predictor import PricePredictor

    symbol = config.get("binance", {}).get("symbol", "BTCUSDT")
    logging.info(f"=== 训练模式: {symbol} ===")

    # 获取更多数据用于训练
    config["binance"]["max_klines"] = 20000
    async with BinanceDataFetcher(config) as fetcher:
        df = await fetcher.fetch_klines(symbol=symbol)
        if df.empty:
            logging.error(f"获取 {symbol} 数据失败")
            return

    predictor = PricePredictor(config)
    result = predictor.train(df)

    print(f"\n训练完成 ✅")
    print(f"准确率:    {result.get('accuracy', 'N/A'):.4f}")
    print(f"特征数:    {result.get('features', 0)}")
    print(f"训练样本:  {result.get('train_samples', 0)}")

    if result.get("top_features"):
        print(f"\nTop 10 特征重要性:")
        for i, feat in enumerate(result["top_features"][:10], 1):
            print(f"  {i}. {feat['feature']}: {feat['importance']}")


def main():
    parser = argparse.ArgumentParser(description="Binance AI 量化交易系统")
    parser.add_argument(
        "--mode",
        choices=["backtest", "paper", "web", "train", "optimize"],
        default="web",
        help="运行模式",
    )
    parser.add_argument("--config", default="config/config.yaml", help="配置文件路径")
    parser.add_argument("--symbol", default=None, help="交易对（覆盖配置），如 BTCUSDT")
    parser.add_argument("--host", default="127.0.0.1", help="Web 服务监听地址")
    parser.add_argument("--port", type=int, default=8888, help="Web 服务端口")
    parser.add_argument("--log-level", default="INFO", help="日志级别")
    args = parser.parse_args()

    setup_logging(args.log_level)
    config = load_config(args.config)

    # 命令行覆盖交易对
    if args.symbol:
        config["binance"]["symbol"] = args.symbol

    if args.mode == "backtest":
        asyncio.run(run_backtest(config))
    elif args.mode == "paper":
        asyncio.run(run_paper_trading(config))
    elif args.mode == "web":
        start_web(config, args.host, args.port)
    elif args.mode == "train":
        asyncio.run(train_model(config))
    elif args.mode == "optimize":
        from scripts.phase2_full_optimize import run_phase2
        asyncio.run(run_phase2(config, args.symbol or "BTCUSDT", 30))


if __name__ == "__main__":
    main()
