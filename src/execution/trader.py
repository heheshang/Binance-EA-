"""交易执行层：对接 Binance 真实/模拟下单"""
import asyncio
import logging
from decimal import Decimal
from typing import Optional

import ccxt.async_support as ccxt_async

logger = logging.getLogger(__name__)


class TradeExecutor:
    """交易执行器：Binance 现货下单"""

    def __init__(self, config: dict):
        self.config = config
        binance_cfg = config.get("binance", {})
        self.symbol = binance_cfg.get("symbol", "BTCUSDT")
        self.testnet = binance_cfg.get("testnet", True)
        self.mode = config.get("system", {}).get("mode", "backtest")

        self.exchange = None

    async def connect(self):
        """初始化交易所连接"""
        exchange_config = {
            "apiKey": self.config.get("binance", {}).get("api_key", ""),
            "secret": self.config.get("binance", {}).get("api_secret", ""),
            "enableRateLimit": True,
            "options": {"defaultType": "spot"},
        }

        if self.testnet:
            exchange_config["urls"] = {
                "api": {
                    "public": "https://testnet.binance.vision/api/v3",
                    "private": "https://testnet.binance.vision/api/v3",
                }
            }

        self.exchange = ccxt_async.binance(exchange_config)
        await self.exchange.load_markets()
        logger.info(f"交易所连接成功 (testnet={self.testnet})")
        return self

    async def close(self):
        if self.exchange:
            await self.exchange.close()

    async def get_balance(self, currency: str = "USDT") -> dict:
        """获取账户余额"""
        try:
            balance = await self.exchange.fetch_balance()
            free = balance.get("free", {}).get(currency, 0)
            used = balance.get("used", {}).get(currency, 0)
            total = balance.get("total", {}).get(currency, 0)
            return {"free": free, "used": used, "total": total}
        except Exception as e:
            logger.error(f"获取余额失败: {e}")
            return {"free": 0, "used": 0, "total": 0}

    async def get_ticker(self, symbol: Optional[str] = None) -> Optional[dict]:
        """获取最新行情"""
        symbol = symbol or self.symbol
        try:
            ticker = await self.exchange.fetch_ticker(symbol)
            return {
                "symbol": symbol,
                "last": ticker["last"],
                "bid": ticker["bid"],
                "ask": ticker["ask"],
                "volume": ticker["baseVolume"],
                "change_pct": ticker.get("percentage", 0),
            }
        except Exception as e:
            logger.error(f"获取行情失败: {e}")
            return None

    async def place_order(
        self,
        side: str,  # "buy" or "sell"
        quantity: float,
        order_type: str = "market",
        price: Optional[float] = None,
        symbol: Optional[str] = None,
    ) -> Optional[dict]:
        """下单

        Args:
            side: "buy" 或 "sell"
            quantity: 数量（BTC 数量，非 USDT）
            order_type: "market" 或 "limit"
            price: 限价单需要
        """
        if self.mode == "backtest":
            logger.info(f"[模拟] {side.upper()} {quantity} {symbol or self.symbol}")
            return {
                "id": "simulated",
                "symbol": symbol or self.symbol,
                "side": side,
                "amount": quantity,
                "price": price or 0,
                "status": "simulated",
            }

        symbol = symbol or self.symbol
        try:
            # 获取最小交易量等市场规则
            market = self.exchange.market(symbol)
            min_amount = market.get("limits", {}).get("amount", {}).get("min", 0.0001)

            if quantity < min_amount:
                logger.warning(f"数量 {quantity} 小于最小交易量 {min_amount}")
                return None

            # 数量精度处理
            amount_precision = market.get("precision", {}).get("amount", 8)
            quantity = float(Decimal(str(quantity)).quantize(Decimal(f"0.{'0' * amount_precision}")))

            if order_type == "market":
                order = await self.exchange.create_market_order(
                    symbol, side, quantity
                )
            else:
                order = await self.exchange.create_limit_order(
                    symbol, side, quantity, price
                )

            logger.info(f"下单成功: {order['id']} {side} {quantity} {symbol}")
            return order

        except Exception as e:
            logger.error(f"下单失败: {e}")
            return None

    async def cancel_order(self, order_id: str, symbol: Optional[str] = None):
        """取消订单"""
        symbol = symbol or self.symbol
        try:
            result = await self.exchange.cancel_order(order_id, symbol)
            logger.info(f"取消订单: {order_id}")
            return result
        except Exception as e:
            logger.error(f"取消订单失败: {e}")
            return None

    async def get_open_orders(self, symbol: Optional[str] = None) -> list:
        """获取当前挂单"""
        symbol = symbol or self.symbol
        try:
            orders = await self.exchange.fetch_open_orders(symbol)
            return orders
        except Exception as e:
            logger.error(f"获取挂单失败: {e}")
            return []

    async def get_position(self, symbol: Optional[str] = None) -> Optional[dict]:
        """获取持仓信息（现货）"""
        symbol = symbol or self.symbol
        try:
            balance = await self.exchange.fetch_balance()
            base_currency = symbol.replace("/USDT", "")
            free = balance.get("free", {}).get(base_currency, 0)
            used = balance.get("used", {}).get(base_currency, 0)
            total = balance.get("total", {}).get(base_currency, 0)

            if total > 0:
                ticker = await self.get_ticker(symbol)
                avg_price = ticker["last"] if ticker else 0
                return {
                    "symbol": symbol,
                    "quantity": total,
                    "free": free,
                    "avg_price": avg_price / 1.0 if avg_price else 0,  # 简化
                    "value_usdt": total * avg_price if avg_price else 0,
                }
            return None
        except Exception as e:
            logger.error(f"获取持仓失败: {e}")
            return None
