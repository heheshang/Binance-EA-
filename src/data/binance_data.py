"""
Binance 现货 K线数据获取模块
支持代理、本地CSV缓存
"""
import os
import csv
import asyncio
import logging
from datetime import datetime, timedelta
from typing import Optional
from pathlib import Path

import pandas as pd
import ccxt.async_support as ccxt_async

logger = logging.getLogger(__name__)

# 常见币种列表（也用于情感分析匹配）
COMMON_SYMBOLS = [
    "BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "DOT", "LINK",
    "MATIC", "UNI", "SHIB", "LTC", "BCH", "ATOM", "ETC", "XLM", "FIL", "NEAR",
    "TRX", "APT", "ARB", "OP", "SUI", "PEPE", "INJ", "TIA", "SEI", "RUNE",
    "FET", "AGIX", "GRT", "AAVE", "MKR", "CRV", "COMP", "SUSHI", "YFI", "SNX",
]


class BinanceDataFetcher:
    """Binance 现货数据获取器（支持代理和缓存）"""

    def __init__(self, config: dict):
        self.config = config
        self.symbol = config.get("binance", {}).get("symbol", "BTCUSDT")
        self.timeframe = config.get("binance", {}).get("timeframe", "1h")
        self.max_klines = config.get("binance", {}).get("max_klines", 2000)
        self.proxy = config.get("binance", {}).get("proxy", "")
        self.csv_dir = Path(config.get("data", {}).get("csv_dir", "data/historical/csv"))
        self.csv_dir.mkdir(parents=True, exist_ok=True)

        # CCXT 配置
        exchange_config = {
            "apiKey": config.get("binance", {}).get("api_key", ""),
            "secret": config.get("binance", {}).get("api_secret", ""),
            "enableRateLimit": True,
            "options": {"defaultType": "spot"},
        }
        # 代理支持
        if self.proxy:
            exchange_config["aiohttp_proxy"] = self.proxy

        self.exchange_config = exchange_config
        self.exchange = None

    def _csv_path(self, symbol: str = None, timeframe: str = None) -> Path:
        return self.csv_dir / f"{symbol or self.symbol}_{timeframe or self.timeframe}.csv"

    async def __aenter__(self):
        try:
            self.exchange = ccxt_async.binance(self.exchange_config)
            await self.exchange.load_markets()
        except Exception as e:
            logger.warning(f"连接 Binance 失败: {e}（将使用缓存数据）")
            self.exchange = None
        return self

    async def __aexit__(self, *args):
        if self.exchange:
            try:
                await self.exchange.close()
            except Exception:
                pass

    def fetch_klines_sync(
        self,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """先用本地缓存，检查条数是否足够"""
        symbol = symbol or self.symbol
        timeframe = timeframe or self.timeframe
        limit = limit or self.max_klines
        csv_path = self._csv_path(symbol, timeframe)
        if csv_path.exists():
            df = pd.read_csv(csv_path, index_col="timestamp", parse_dates=True)
            if len(df) >= limit:
                # 只返回需要的条数
                df = df.iloc[-limit:]
                logger.info(f"从本地缓存加载了 {len(df)} 条 K线数据 ({csv_path})")
                return df
            logger.warning(f"缓存数据不足({len(df)} < {limit})，需要重新获取")
        else:
            logger.info(f"本地无缓存: {csv_path}")
        return pd.DataFrame()

    async def fetch_klines(
        self,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        limit: Optional[int] = None,
        since: Optional[str] = None,
        no_cache: bool = False,
    ) -> pd.DataFrame:
        """获取 K线数据（优先本地缓存，支持分页）"""
        symbol = symbol or self.symbol
        timeframe = timeframe or self.timeframe
        limit = limit or self.max_klines

        # 先尝试本地缓存
        if not no_cache:
            cached = self.fetch_klines_sync(symbol, timeframe, limit)
            if not cached.empty:
                return cached

        # 在线获取
        if self.exchange is None:
            logger.warning("无网络连接，使用本地数据")
            return self.fetch_klines_sync(symbol, timeframe, limit) or pd.DataFrame()

        logger.info(f"获取 {symbol} {timeframe} K线，共 {limit} 条...")

        # Binance 单次最多 1000 条，超过需要分页
        per_page = min(limit, 1000)
        all_ohlcv = []

        if since:
            since_ts = int(datetime.fromisoformat(since).timestamp() * 1000)
        else:
            # 从最早开始
            since_ts = int(
                (datetime.now() - timedelta(hours=limit * self._timeframe_hours(timeframe))).timestamp() * 1000
            )

        try:
            current_since = since_ts
            while len(all_ohlcv) < limit:
                ohlcv = await self.exchange.fetch_ohlcv(
                    symbol, timeframe, since=current_since, limit=per_page
                )
                if not ohlcv:
                    break
                all_ohlcv.extend(ohlcv)
                current_since = ohlcv[-1][0] + 1  # 下一页从最后一条之后开始
                if len(ohlcv) < per_page:
                    break  # 数据已到最新

            # 截取需要的数量
            all_ohlcv = all_ohlcv[:limit]

            df = pd.DataFrame(
                all_ohlcv,
                columns=["timestamp", "open", "high", "low", "close", "volume"],
            )
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            df.set_index("timestamp", inplace=True)
            df.index.name = "timestamp"
            logger.info(f"获取到 {len(df)} 条 K线数据")
            # 保存到缓存
            self.save_to_csv(df, symbol)
            return df
        except Exception as e:
            logger.error(f"获取 K线失败: {e}")
            cached = self.fetch_klines_sync(symbol, timeframe)
            if not cached.empty:
                logger.info(f"回退到本地缓存 ({len(cached)} 条)")
                return cached
            return pd.DataFrame()

    def _timeframe_hours(self, tf: str) -> float:
        units = {"m": 1 / 60, "h": 1, "d": 24, "w": 168}
        num = int(tf[:-1]) if tf[:-1] else 1
        unit = tf[-1]
        return num * units.get(unit, 1)

    def save_to_csv(self, df: pd.DataFrame, symbol: Optional[str] = None):
        symbol = symbol or self.symbol
        filepath = self._csv_path(symbol)
        df.to_csv(filepath)
        logger.info(f"K线数据已缓存到 {filepath}")
        return str(filepath)

    async def get_top_volume_symbols(self, limit: int = 30) -> list[str]:
        if self.exchange is None:
            return []
        try:
            tickers = await self.exchange.fetch_tickers()
            usdt_pairs = {
                k: v for k, v in tickers.items()
                if k.endswith("/USDT") and v.get("quoteVolume")
            }
            sorted_pairs = sorted(
                usdt_pairs.items(), key=lambda x: float(x[1]["quoteVolume"] or 0), reverse=True
            )
            return [pair[0] for pair in sorted_pairs[:limit]]
        except Exception as e:
            logger.error(f"获取交易量排行失败: {e}")
            return []


async def fetch_and_save(config: dict):
    async with BinanceDataFetcher(config) as fetcher:
        df = await fetcher.fetch_klines()
        if not df.empty:
            path = fetcher.save_to_csv(df)
            return path
    return None
