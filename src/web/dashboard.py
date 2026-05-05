"""FastAPI Web 可视化仪表盘"""
import asyncio
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn

from src.data.binance_data import BinanceDataFetcher
from src.features.technical import FeatureEngineer
from src.backtest.engine import BacktestEngine
from src.models.predictor import PricePredictor

logger = logging.getLogger(__name__)


def create_app(config: dict) -> FastAPI:
    """创建 FastAPI 应用"""
    app = FastAPI(title="Binance AI Quant Dashboard", version="1.0.0")

    templates_dir = Path(__file__).parent / "templates"
    static_dir = Path(__file__).parent / "static"
    templates_dir.mkdir(exist_ok=True)
    static_dir.mkdir(exist_ok=True)

    templates = Jinja2Templates(directory=str(templates_dir))

    @app.on_event("startup")
    async def startup():
        logger.info("Web Dashboard 启动...")

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request):
        return templates.TemplateResponse("index.html", {"request": request})

    @app.get("/api/ticker")
    async def get_ticker():
        """获取最新行情"""
        try:
            from src.execution.trader import TradeExecutor
            executor = TradeExecutor(config)
            await executor.connect()
            ticker = await executor.get_ticker()
            await executor.close()
            return ticker or {"error": "获取行情失败"}
        except Exception as e:
            return {"error": str(e)}

    @app.get("/api/klines")
    async def get_klines(
        symbol: str = Query("BTCUSDT"),
        timeframe: str = Query("1h"),
        limit: int = Query(200),
    ):
        """获取 K线数据"""
        try:
            async with BinanceDataFetcher(config) as fetcher:
                df = await fetcher.fetch_klines(symbol, timeframe, limit)
                if df.empty:
                    return {"error": "无数据"}

                # 计算特征（含指标）
                fe = FeatureEngineer(config)
                df_feat = fe.compute_all(df)

                # 转为前端格式
                data = []
                for idx, row in df_feat.iterrows():
                    point = {
                        "timestamp": idx.isoformat(),
                        "open": float(row.get("open", 0)),
                        "high": float(row.get("high", 0)),
                        "low": float(row.get("low", 0)),
                        "close": float(row.get("close", 0)),
                        "volume": float(row.get("volume", 0)),
                    }
                    # 添加常用指标
                    for col in ["ma_7", "ma_25", "rsi_14", "bb_high", "bb_low", "bb_mid"]:
                        if col in row:
                            point[col] = float(row[col]) if not pd.isna(row[col]) else None
                    data.append(point)

                return {"symbol": symbol, "timeframe": timeframe, "data": data}
        except Exception as e:
            logger.error(f"获取K线失败: {e}")
            return {"error": str(e)}

    @app.get("/api/predict")
    async def predict(
        symbol: str = Query("BTCUSDT"),
        limit: int = Query(500),
    ):
        """获取 AI 预测"""
        try:
            async with BinanceDataFetcher(config) as fetcher:
                df = await fetcher.fetch_klines(symbol, "1h", limit)

            predictor = PricePredictor(config)
            signal = predictor.predict_latest_signal(df, threshold=0.5)

            return {
                "signal": signal,
                "model_info": predictor.get_model_info(),
            }
        except Exception as e:
            return {"error": str(e)}

    @app.get("/api/backtest")
    async def run_backtest(
        symbol: str = Query("BTCUSDT"),
        limit: int = Query(2000),
        initial_capital: float = Query(10000),
    ):
        """运行回测"""
        try:
            # 临时修改配置
            bt_config = dict(config)
            bt_config.setdefault("backtest", {})
            bt_config["backtest"]["initial_capital"] = initial_capital
            bt_config["binance"]["symbol"] = symbol

            async with BinanceDataFetcher(bt_config) as fetcher:
                df = await fetcher.fetch_klines(symbol, "1h", limit)

            # 训练 + 回测
            predictor = PricePredictor(bt_config)
            train_result = predictor.train(df)
            engine = BacktestEngine(bt_config)
            result = engine.run(df)

            return {
                "train_result": train_result,
                "backtest_result": {
                    "total_trades": result.total_trades,
                    "winning_trades": result.winning_trades,
                    "losing_trades": result.losing_trades,
                    "win_rate": f"{result.win_rate:.1%}",
                    "total_pnl": f"{result.total_pnl:.2f}",
                    "total_pnl_pct": f"{result.total_pnl_pct:.2%}",
                    "max_drawdown_pct": f"{result.max_drawdown_pct:.2%}",
                    "sharpe_ratio": f"{result.sharpe_ratio:.2f}",
                    "profit_factor": f"{result.profit_factor:.2f}",
                    "final_capital": f"{result.final_capital:.2f}",
                    "initial_capital": result.initial_capital,
                    "trades": result.trades[-50:] if result.trades else [],
                    "equity_curve": [
                        {"timestamp": str(e["timestamp"]), "equity": e["total_equity"]}
                        for e in result.equity_curve
                    ],
                },
            }
        except Exception as e:
            logger.exception("回测异常")
            return {"error": str(e)}

    return app


def start_web(config: dict, host: str = "127.0.0.1", port: int = 8888):
    """启动 Web 服务"""
    app = create_app(config)
    logger.info(f"启动 Web Dashboard: http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
