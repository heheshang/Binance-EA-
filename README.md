/# Binance AI 量化交易系统 v2

> 基于 LightGBM 的机器学习驱动加密货币量化交易系统

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-v4-green.svg)
![ccxt](https://img.shields.io/badge/ccxt-v4-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🌟 核心特点


- 🧠 **AI + 传统融合策略**: 80% LightGBM 预测 + 20% 技术指标加权
- 📊 **50+ 工程特征**: 价格形态、均线系统、动量、波动率、成交量、市场周期
- 🔄 **动态自适应**: 基于 ATR 的市场状态识别（趋势/震荡/高波动）
- 🛡️ **多层风控系统**: 止损、止盈、追踪止损、每日亏损限制、最大回撤保护
- 📈 **专业回测框架**: 时序数据划分、滑点手续费模拟、绩效指标计算
- 🌐 **Web 监控面板**: 实时行情、持仓状态、权益曲线可视化

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                    Binance AI Quant v2                   │
├─────────────┬─────────────┬─────────────┬───────────────┤
│  数据层     │  特征层     │  AI模型层   │   策略层      │
│             │             │             │               │
│ • K线获取   │ • 技术指标  │ • LightGBM  │ • 市场状态    │
│ • 代理支持  │ • 滚动统计  │ • 多分类    │ • 传统信号    │
│ • CSV缓存   │ • K线形态   │ • 动态阈值  │ • 融合决策    │
├─────────────┼─────────────┼─────────────┼───────────────┤
│  回测层     │  执行层     │  Web层      │   配置层      │
│             │             │             │               │
│ • 逐K模拟   │ • 模拟交易  │ • Dashboard │ • YAML配置    │
│ • 风控系统  │ • 实盘接口  │ • 实时刷新  │ • 参数调优    │
│ • 绩效统计  │ • 余额查询  │ • 图表展示  │ • 模式切换    │
└─────────────┴─────────────┴─────────────┴───────────────┘
```

## 🚀 快速开始

### 1. 环境安装

```bash
# 克隆项目
git clone <repository-url>
cd Binance-EA

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置 API 密钥

编辑 `config/config.yaml`:

```yaml
binance:
  api_key: "your_api_key_here"
  api_secret: "your_api_secret_here"
  testnet: true  # 建议先用测试网
  symbol: "BTCUSDT"
  timeframe: "1h"
  proxy: ""  # 如需代理: "http://127.0.0.1:7890"
```

### 3. 运行模式

```bash
# 📊 回测模式 (推荐先运行)
python main.py --mode backtest

# 🤖 模拟交易模式 (Paper Trading)
python main.py --mode paper

# 🌐 Web 监控面板 (http://127.0.0.1:8888)
python main.py --mode web

# 🎯 仅训练模型
python main.py --mode train
```

## 📈 特征工程 (50+)

| 类别 | 特征说明 |
|------|---------|
| **价格形态** | K线实体、上下影线、多空吞噬、Doji、Marubozu |
| **均线系统** | MA(5/10/20/30/50/100/200)、EMA(8/21/55)、均线交叉、偏离度 |
| **动量指标** | RSI(6/14/21)、MACD、价格加速度、信号强度 |
| **波动率** | ATR(14)、滚动波动率、波动率比率、布林带宽度 |
| **成交量** | OBV、量价相关性、成交量比率、放量信号 |
| **市场周期** | 小时/星期编码、交易时段（亚洲/欧洲/美洲） |
| **滚动统计** | 收益率均值/标准差/偏度/峰度（多时间窗口） |

## 🧠 AI 预测模型

### 模型参数
```yaml
model:
  type: "lightgbm"
  target: "next_4h_direction"  # 预测未来4小时方向
  threshold_pct: 0.003          # 涨跌阈值
  dynamic_threshold_multiplier: 0.5  # ATR动态阈值

lightgbm:
  num_leaves: 63
  max_depth: 8
  learning_rate: 0.03
  n_estimators: 800
  early_stopping_rounds: 80
  lambda_l1: 0.1
  lambda_l2: 0.3
```

### 数据划分策略
```
时序数据划分 (避免未来信息泄露):
  ├─ 训练集 (最早 75%) → 模型训练
  ├─ 验证集 (中间 10%) → Early Stopping
  └─ 测试集 (最新 15%) → 模拟未来实盘
```

## ⚖️ 融合策略

### 信号计算公式
```
最终信号 = (1 - 传统权重) × AI信号 + 传统权重 × 传统综合信号

其中:
  • AI信号 = UP(+置信度) / DOWN(-置信度) / FLAT(0)
  • 传统综合信号 = 0.3×MA + 0.2×RSI + 0.15×BB + 0.15×VOL + 0.2×MACD
```

### 市场状态自适应
| 市场状态 | 识别条件 | 仓位调整 |
|---------|---------|---------|
| 📈 **Trending** | ADX > 25 + 均线发散 > 2% | × 1.2 |
| ⚖️ **Ranging** | ADX ≤ 25 + 波动率正常 | × 0.7 |
| 🔥 **Volatile** | 波动率 > 1.5×历史均值 | × 0.5 |

## 🛡️ 风控系统

| 风控规则 | 参数 | 说明 |
|---------|------|------|
| **固定止损** | 5% | 入场后立即生效 |
| **止盈目标** | 12% | 达到后全额止盈 |
| **追踪止损** | 4% | 盈利 ≥ 3% 后激活，跟踪最高价回落 |
| **每日最大亏损** | 8% | 达到后当日停止开仓 |
| **最大回撤限制** | 15% | 达到后全局停止交易 |
| **最大持仓数** | 3 | 控制单一标的风险敞口 |
| **动态仓位** | 0.9%~4.5% | 高置信度 → 大仓位，低置信度 → 小仓位 |

## 📊 回测绩效指标

| 指标 | 说明 |
|------|------|
| **总收益率** | 回测期间累计收益百分比 |
| **胜率** | 盈利交易 / 总交易次数 |
| **收益因子** | 总盈利 / 总亏损（>1.5 优秀） |
| **最大回撤** | 权益曲线从峰值到谷值的最大跌幅 |
| **夏普比率** | 超额收益 / 波动率（>1.5 优秀） |
| **索提诺比率** | 超额收益 / 下行波动率（>2 优秀） |
| **平均盈亏比** | 平均盈利 / 平均亏损（>2 优秀） |

## ⚙️ 配置说明

### 主要配置项 (`config/config.yaml`)

```yaml
# 系统配置
system:
  mode: "backtest"  # backtest | paper | live
  log_level: "INFO"

# 策略参数
strategy:
  prediction_threshold: 0.50    # AI置信度门槛
  traditional_weight: 0.20      # 传统信号权重
  position_size_percent: 0.03   # 基准仓位 3%
  stop_loss_percent: 0.05       # 止损 5%
  take_profit_percent: 0.12     # 止盈 12%
  trailing_stop: true
  max_daily_loss_percent: 0.08  # 每日最大亏损 8%
  max_drawdown_percent: 0.15    # 最大回撤 15%

# 回测配置
backtest:
  initial_capital: 10000
  trading_fee_percent: 0.001    # 手续费 0.1%
  slippage_percent: 0.0005      # 滑点 0.05%
```

## 📁 项目结构

```
Binance-EA/
├── main.py                    # 程序入口
├── config/
│   └── config.yaml           # 全局配置
├── src/
│   ├── data/
│   │   └── binance_data.py   # 数据获取模块
│   ├── features/
│   │   └── technical.py      # 特征工程（50+特征）
│   ├── models/
│   │   └── predictor.py      # LightGBM预测模型
│   ├── strategy/
│   │   └── strategy.py       # 融合策略 + 风控
│   ├── backtest/
│   │   └── engine.py         # 回测引擎
│   ├── execution/
│   │   └── trader.py         # 交易执行器
│   └── web/
│       └── dashboard.py      # Web监控面板
├── data/
│   ├── historical/            # 历史K线缓存
│   ├── models/                # 训练好的模型文件
│   └── backtest_results/      # 回测结果输出
├── venv/                      # 虚拟环境
└── README.md
```

## ⚠️ 风险提示

> **重要声明**:
> 1. 本系统仅供学习和研究使用，不构成任何投资建议
> 2. 加密货币交易具有极高风险，可能导致全部资金损失
> 3. 回测结果不代表未来收益，实盘请从小额测试开始
> 4. 建议先在测试网运行足够长时间，验证策略有效性
> 5. 使用本系统产生的任何盈亏，由使用者自行承担

## 📝 使用建议

### 实盘前 Checklist
- [ ] 回测至少 1 年历史数据
- [ ] 不同行情下测试（牛市/熊市/震荡）
- [ ] 模拟盘运行至少 1 个月
- [ ] 验证风控系统正常工作
- [ ] 设置合理的仓位规模
- [ ] 准备好异常情况处理方案

### 优化方向
1. 加入更多币种的多品种策略
2. 集成链上数据、社交媒体情绪
3. 使用 Optuna 进行超参数优化
4. 实现 Walk-Forward 滚动验证
5. 加入资金曲线管理算法

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## ☕ 支持项目

如果这个项目对你有帮助，欢迎请作者喝杯咖啡 ☕

<p align="center">
  <img src="./docs/assets/wechat_pay_qr.jpg" alt="微信支付打赏" width="300">
  <br>
  <em>墨染 (**坤)</em>
</p>

## 📄 License

MIT License

---

**⚠️ 投资有风险，入市需谨慎。请理性投资，控制风险。**
